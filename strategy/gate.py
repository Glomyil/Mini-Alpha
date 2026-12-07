from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from loguru import logger

from backtest.assemble import build_features, rebalance_dates
from backtest.factors import FACTORS
from backtest.metrics import _norm_p ,exec_dates,newey_west_se,nw_lags
from backtest.neutralize import neutralize
from backtest.panel import load_panels
from backtest.weights import build_target_weights 
from config.research_spec import load_spec

REPORTS = Path("reports")
BENCH = ("MKT","SMB","VMG")

#口径常量，用于标注当前基准回归处理参数
DROP_SMALLEST = 0.30   #CH-3处理流程：剔除市值中最小的30%
MIN_NAMES = 100  #每期股票计算的赤字的下限，低于它的就会直接报错
RF_ANNUAL = 0.0  #无风险利率 
MIN_PERIODS = 36 #少于这么多个调仓期不做检验（4年）
SIZE_BREAK = 0.50 #规模：中位数
VALUE_BREAKS = (0.30,0.70) #价值：30/70 分位

def gate_fingerprint() ->str :
    """这个函数实际上负责反应此次因子回归基准的流程中实际上使用的参数的口径，用于报告的使用"""
    return(f"drop={DROP_SMALLEST:.2f}|min_names={MIN_NAMES}"
          f"|rf={RF_ANNUAL:.4f}|min_T={MIN_PERIODS}"
          f"|sz={SIZE_BREAK:.2f}|val={VALUE_BREAKS[0]:.2f}/{VALUE_BREAKS[1]:.2f}")
    
def _rank01(v):
    """这个函数实际上用于的横截面进行排名"""
    out =np.full(v.size,np.nan,dtype="float64")
    idx =np.flatnonzero(np.isfinite(v))
    n = idx.size
    if n == 0:
        return out
    order = np.argsort(v[idx],kind="stable")
    r = np.empty(n,dtype="float64")
    r[order]=np.arange(1, n + 1,dtype="float64")
    out[idx] = r/n
    return out 
 
def eligible_pool(panels, rdates) -> pd.DataFrame:
    """每期当期的float_mv 剔掉最小的 DROP_SMALLEST（CH-3 的壳价值处理）。
    最终构建出来一个可用的根据期限划分好的样本池的截面时间序列，在接下来的流程中根据一期的截面划分为一个2×3的矩阵进行基准回归剥离beta的计算流程
    为什么阈值是30%：因为A 股最小 30% 里混着大量借壳/退市博弈的票：它们的小盘溢价是制度租金，
    这不是风险补偿。不剔就全部沉进 SMB，再通过 SMB 污染每一个因子的 α。这样子我们的结果就会不严谨
    """
    mv = panels["float_mv"].reindex(index=rdates).to_numpy(dtype="float64")
    out = np.zeros(mv.shape, dtype=bool)
    for i in range(mv.shape[0]):
        v = mv[i]
        ok = np.isfinite(v) & (v > 0.0)
        n = int(ok.sum())
        if n < MIN_NAMES:
            raise ValueError(
                f"{rdates[i].date()} 有效市值只有 {n} 只（< {MIN_NAMES}）：池子塌了")
        k = int(np.floor(DROP_SMALLEST * n))
        out[i] = ok & (_rank01(np.where(ok, v, np.nan)) > k / n)
    return pd.DataFrame(out, index=pd.Index(rdates),
                        columns=panels["float_mv"].columns)

def _ep(panels) -> pd.DataFrame:
    """EP = 1 / peTTM。亏损股（peTTM < 0）【保留负值】，如果peTTM == 0 → NaN。
    panel.py:250-252 的注释写「≤0 留 NaN」，但 panel.py:253 的代码并没有做。
    实测 peTTM < 0 占 21.86%，所以这里实际上必须显式表态：
    剔掉负 EP 会让价值腿从「便宜」变成「便宜且盈利」，与 CH-3 的口径会产生不同。
    peTTM == 0 样本内 0 例，但 1/0 = inf 会静默排到最前、吃掉最高价值组，
    所以除零必须显式挡掉。于是在这一步进行预处理
    """
    pe = panels["peTTM"].to_numpy(dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        ep = np.where(pe != 0.0, 1.0 / pe, np.nan)
    ep[~np.isfinite(ep)] = np.nan
    return pd.DataFrame(ep, index=panels["peTTM"].index,
                        columns=panels["peTTM"].columns)                                              
    
def split_groups(panels,rdates,pool)->dict:
    """根据CH3的分类口径进行分组"""
    mv = panels["float_mv"].reindex(index=rdates).to_numpy(dtype="float64")
    ep = _ep(panels).reindex(index=rdates).to_numpy(dtype="float64")
    p = pool.to_numpy()
    lo_brk,hi_brk=VALUE_BREAKS
    keys=("SL","SM","SH","BL","BM","BH")
    out={k: np.zeros(mv.shape,dtype=bool)for k in keys }
    for i in range(mv.shape[0]):
        base = p[i] & np.isfinite(mv[i])&(mv[i]>0.0)
        ok = base & np.isfinite(ep[i])
        small = _rank01(np.where(base, mv[i], np.nan)) <= SIZE_BREAK
        rv = _rank01(np.where(ok, ep[i], np.nan))
        lo, hi = rv <= lo_brk, rv > hi_brk
        mid = ok & ~lo & ~hi
        out["SL"][i] = ok & small & lo
        out["SM"][i] = ok & small & mid
        out["SH"][i] = ok & small & hi
        out["BL"][i] = ok & ~small & lo
        out["BM"][i] = ok & ~small & mid
        out["BH"][i] = ok & ~small & hi
    cols = panels["hfq_open"].columns
    return {k: pd.DataFrame(v, index=pd.Index(rdates), columns=cols)
            for k, v in out.items()}