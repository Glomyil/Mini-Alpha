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
    """根据CH3资产定价模型的分类口径进行分组"""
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

def _window_returns(panels,rdates):
    """调仓日 -> 成交日（下一个交易日），并算 open(T+1) -> open(T'+1) 的逐股窗口收益。

    T 收盘出信号、T+1 开盘建仓、T'+1 开盘平仓。exec_dates 会丢掉末尾没有下一交易日的
    调仓日，所以下游掩码一律按 r 的行数切 [:T]。
    """
    o = panels["hfq_open"]
    d = exec_dates(rdates,o.index)
    px= o.reindex(index=d).to_numpy(dtype="float64")
    return d , px[1:]/px[:-1]-1.0

def _weights_at_T(panels, rdates, T, spec):
    """信号日 T 收盘时的流通市值（元）；等权口径返回 None。"""
    if spec.portfolio_weight != "float_mv":
        return None
    return panels["float_mv"].reindex(index=rdates).to_numpy(dtype="float64")[:T]

def _leg_return(r, member_at_T, can_trade_at_T1, w=None):
    """一条腿的逐期收益。成员资格看 T 日，可交易性看 T+1 日。

    w=None 等权；给了市值矩阵才按市值加权。等权 = SUM(1*r)/SUM(1)，与旧版逐位相同。
    """
    ok = member_at_T & can_trade_at_T1 & np.isfinite(r)
    if w is None:
        ww = ok.astype("float64")
    else:
        ok = ok & np.isfinite(w) & (w > 0.0)
        ww = np.where(ok, w, 0.0)
    den = ww.sum(axis=1)
    if (den <= 0).any():
        bad = np.flatnonzero(den <= 0)
        raise ValueError(f"有 {bad.size} 期出现空腿（首个下标 {int(bad[0])}）："
                         f"池 / 分组 / 加权 / 可交易性有一处口径错了")
    return (np.where(ok, r, 0.0) * ww).sum(axis=1) / den

def benchmark_series(panels, rdates, pool, spec) -> pd.DataFrame:
    """CH-3 基准三条：MKT 单腿、SMB = 小盘三档均值 - 大盘三档均值、VMG = 便宜 - 贵。

    MKT 是单腿不是多空。加权口径由 spec.portfolio_weight 决定，三条基准与目标因子共用同一个 w。
    """
    d, r = _window_returns(panels, rdates)
    T = r.shape[0]
    ct1 = panels["can_trade"].reindex(index=d[:T]).to_numpy(dtype=bool)
    w = _weights_at_T(panels, rdates, T, spec)
    leg = {k: _leg_return(r, v.to_numpy()[:T], ct1, w)
           for k, v in split_groups(panels, rdates, pool).items()}
    mkt = _leg_return(r, pool.to_numpy()[:T], ct1, w)
    smb = (np.mean([leg["SL"], leg["SM"], leg["SH"]], axis=0)
           - np.mean([leg["BL"], leg["BM"], leg["BH"]], axis=0))
    vmg = (np.mean([leg["SH"], leg["BH"]], axis=0)
           - np.mean([leg["SL"], leg["BL"]], axis=0))
    return pd.DataFrame({"MKT": mkt, "SMB": smb, "VMG": vmg},
                        index=pd.Index(d[:T]))


def factor_value(panels, name, rdates, spec):
    """与回测逐位相同的因子面板：声明 -> 计算 -> 定向 -> 中性化（若开）。

    闸门必须吃和 weights 拿到的那一份完全一致的值，否则 alpha 里混的是预处理差异。
    """

    if name not in FACTORS:
        raise KeyError(f"未知因子 {name!r}；FACTORS 里有 {len(FACTORS)} 个")
    fac = FACTORS[name]
    miss = [t for t in fac.get("requires", []) if t not in panels]
    if miss:
        raise KeyError(f"因子 {name} 需要面板里没有的字段: {miss}")
    fval = fac["fn"](build_features(panels, [name]), {}) * fac["sign"]
    if spec.neutralize:
        fval = neutralize(fval, panels, rdates,
                          exposures=spec.neutralize_exposures,
                          mv_floor=spec.neutralize_mv_floor,
                          weight=spec.neutralize_weight,
                          drop_first=spec.neutralize_drop_first)
    return fval

def target_series(panels, rdates, pool, fval, spec) -> pd.Series:
    """这里是实际上就是CH3定价模型的公式的具体构造：y=alpha+b1MKT+b2SMB+b3VMG
    实际上这个公式的原理的中性化的流程的原理类似，都是使用最小二乘法在空间的角度剥离向量偏离
    对应最小残差的情形，然后实际上从已有的结果剥离剩下的结果实际上能够正确地反应一个因子在实际上
    真实含有的alpha实际上还有多少，然后我个人简单推测如果加上按照年度呈现对应的不同时间呈现alpha的
    步骤的话实际上就是可以作为观测因子有效和暴露的一个有效的手段
    """
    d, r = _window_returns(panels, rdates)
    T = r.shape[0]
    ct1 = panels["can_trade"].reindex(index=d[:T]).to_numpy(dtype=bool)
    w = _weights_at_T(panels, rdates, T, spec)
    _, layers = build_target_weights(fval, rdates, panels["can_trade"],
                                    n_layers=spec.n_layers, select=pool,
                                    weight=spec.portfolio_weight,
                                    float_mv=panels["float_mv"])
    lay = layers.to_numpy()[:T]
    top = _leg_return(r, lay == spec.n_layers - 1, ct1, w)
    bot = _leg_return(r, lay == 0, ct1, w)
    return pd.Series(top - bot, index=pd.Index(d[:T]))



def _ols_hac(y, X, lags=None):
    """OLS + Newey-West（Bartlett）HAC 协方差。

    与 metrics.newey_west_se 的三处约定必须一致，否则两张表会自相矛盾：
      ① 归一化用 1/T（不是 1/(T−j)）；
      ② Bartlett 权重是 1 − j/(L+1)；
      ③ 小样本修正 T/(T−k) —— k=1 时正好退化成那边的 T/(T−1)。
      这里实际上就是ols回归的核心算法
    """
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    e = y - X @ beta
    h = X * e[:, None]
    L = nw_lags(n) if lags is None else int(lags)
    S = (h.T @ h) / n
    for j in range(1, L + 1):
        g = (h[j:].T @ h[:-j]) / n
        S += (1.0 - j / (L + 1.0)) * (g + g.T)
    V = n * XtX_inv @ S @ XtX_inv * (n / (n - k))
    sst = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float((e ** 2).sum()) / sst
    r2a = 1.0 - (1.0 - r2) * (n - 1) / (n - k)
    return beta, np.sqrt(np.diag(V)), r2, r2a, L