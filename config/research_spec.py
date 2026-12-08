from __future__ import annotations
import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


CONFIG_DIR = Path(__file__).resolve().parent
ROOT = CONFIG_DIR.parent

TRADING_DAYS = 244
REBALANCE_PERIOD_PER_YEAR = 12
INIT_CASH = 1.0

FEE_BUY = 0.00025
FEE_SELL = 0.00075
SLIPPAGE = 0.0005
N_LAYER = 5
PORTFOLIO_WEIGHT = "equal"     
NEUTRALIZE_ENABLED = False
NEUTRALIZE_EXPOSURES = ("industry", "ln_float_mv")
NEUTRALIZE_MV_FLOOR = 0.0
NEUTRALIZE_WEIGHT = None
NEUTRALIZE_DROP_FIRST = True
# 口径单一来源（ROADMAP §1）：能剥哪些暴露项是【算法能力】，
#   所以定义在 backtest/neutralize.py，这里直接引入。
#   以前两处各写一份白名单，漂移了没人发现（拼错一个字母 ⇒ 校验通过但算法不认）。
from backtest.neutralize import KNOWN_EXPOSURES  # noqa: E402  反向依赖已检查：neutralize 不引入 config

# 股票池是否包含 ST。默认 True（含）= 与历史台账一致；改成 False 才进指纹。
#   为什么默认含：清洗层【故意的】不剔 ST（那是研究口径，不是数据事实），
#   所以「含 ST」才是「未加任何口径」的状态。
INCLUDE_ST = True


@dataclass(frozen=True)
class RunSpec:
    since:     int
    until:     str
    # OOS 切点（2026-11-13）：训练段/验证段的分界日。空 = 未启用。
    #   ⚠️ 它与 split 不同：split 只切【报告分段表】，cut 是【样本集分界】。
    cut:   str
    split:     str
    freq:      str
    borrow_cost: float
    fee_buy:  float
    fee_sell:  float
    slippage:  float
    n_layers:  int
    trading_days: int
    periods_per_year: int
    init_cash: float
    universe: str
    limit_strict: bool
    cfg_hash: str
    neutralize: bool
    neutralize_exposures: tuple
    neutralize_mv_floor: float
    neutralize_weight: object        # None 或 "float_mv"
    neutralize_drop_first: bool
    include_st: bool
    cfg_mtime:  str
    universe_stage1: str = "all"
    universe_stage2: str = "all"
    portfolio_weight: str = "equal"

    def fingerprint(self) -> str:
        parts = [
            f"since={self.since}",
            f"until={self.until}",
            f"split={self.split}",
            f"freq={self.freq}",
            f"borrow_cost={self.borrow_cost}",
            f"fee_buy={self.fee_buy}",
            f"fee_sell={self.fee_sell}",
            f"slippage={self.slippage}",
            f"n_layers={self.n_layers}",
            f"trading_days={self.trading_days}",
            f"periods_per_year={self.periods_per_year}",
            f"init_cash={self.init_cash}",
        ]
        if self.neutralize:
            parts += [
                "neut=1",
                f"neut_exp={','.join(self.neutralize_exposures)}",
                f"neut_mv_floor={self.neutralize_mv_floor}",
                f"neut_w={self.neutralize_weight}",
                f"neut_drop_first={int(self.neutralize_drop_first)}",
            ]
        # 股票池：只在【剔除 ST】时追加一段。默认含 ST ⇒ 指纹不动 ⇒ 历史 hash 继续可比
        if not self.include_st:
            parts.append("exclude_st=1")
        # 样本空间两段（2026-11-12）。归一化规则：
        #   stage1 一旦收窄，stage2 就【不可能宽于它】—— 因子值已 NaN，传不动；
        #   所以 stage1=X 时，stage2=all 与 stage2=X 是同一件事 ⇒ 只能有一个 hash。
        #   ⚠️ 不做这个归一化，两种等价配置会得到两个 hash ⇒ 台账上看起来是两次实验。
        if self.universe_stage1 != "all":
            parts.append(f"est_pool={self.universe_stage1}")
            if self.universe_stage2 not in ("all", self.universe_stage1):
                parts.append(f"inv_pool={self.universe_stage2}")
        elif self.universe_stage2 != "all":
            parts.append(f"inv_pool={self.universe_stage2}")
        # OOS 切点：非空才追加。空 = 未启用 => 默认指纹不变，历史 hash 继续可比
        if self.cut:
            parts.append(f"cut={self.cut}")
            
        if self.portfolio_weight != "equal":
            parts.append(f"pw={self.portfolio_weight}")
        return "|".join(parts)

    def banner(self) -> str:
        return (f"spec:{self.cfg_hash} 区间:{self.since}+ 到 {self.until} "
                f"费率:{self.fee_buy:.5f}/{self.fee_sell:.5f} 滑点:{self.slippage:.4f} "
                f"层数:{self.n_layers} 年化:{self.trading_days}d universe:{self.universe} "
                f"cut:{self.cut or 'off'} "
                f"股票池:{('含ST' if self.include_st else '剔除ST')} "
                # 2026-11-12：两个池分开印（stage1=估暴露，stage2=下注）
                f"池:est={self.universe_stage1}|inv={self.universe_stage2} "
                # ⚠️ 这里必须是 【字符串 + (三元表达式)】，不能把三元放最后：
                #    if/else 的优先级【低于】隐式字符串拼接 ⇒
                #    写成 "...{universe}" f"中性化..." if X else "中性化:关"
                #    实际等于 (整串) if X else "中性化:关"
                #    ⇒ 关闭时 banner 只剩 "中性化:关"，spec hash / 频率 / 费率 全丢
                + (f"中性化:开 暴露:{','.join(self.neutralize_exposures)}"
                   f" 尺度:秩 加权:{self.neutralize_weight or '等权'}"
                   if self.neutralize else "中性化:关")
                + f" 组合加权:{'市值' if self.portfolio_weight == 'float_mv' else '等权'}")


def _yaml_mtime() -> str:
    p = CONFIG_DIR / "application.yml"
    if not p.exists():
        return "-"
    return datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")


# research 节允许出现的键。多一个就算配置写错了（见 _check_research_keys）
_RESEARCH_KEYS = frozenset({
    "since", "split", "fee_buy", "fee_sell", "slippage",
    "n_layers", "trading_days", "init_cash", "freq", "borrow_cost", "neutralize",
    "include_st",
    # 2026-11-12：两个样本空间（点位1 / 点位2）。不在这里登记的话，yml 一写就
    # 报「未知键」⇒ load_spec() 直接抛错（这就是上次 main 跑不起来的原因）。
    "universe_stage1", "universe_stage2", "until", "cut",
    "portfolio_weight",
})
# 注意 periods_per_year 【不在此列】：它由 freq 推出，yml 里不该出现。
# 真写了 ⇒ _check_research_keys 会报「未知键」，强制你去删掉它而不是让它静默覆盖映射表。


# 调仓频率 → 每年调仓次数（单一源头是 freq，N 从这里推）
#   ME / QE 是精确值；W-FRI 用 52 近似（一年 52 周 + 1~2 天，实测 7 年 366 期 = 52.29/年）
#   ⚠️ 只用 pandas ≥ 2.2 的新别名：M / Q 已废弃，会刷 FutureWarning
# 样本空间的允许值。⚠️ 不 import data.index_snapshot（config 不该依赖数据层），
#   两份白名单靠 qa/test_research_spec.py::test_pool_allowlist_matches_data_module 对齐。
INDEX_UNIVERSES: tuple[str, ...] = ("all", "hs300", "zz500", "zz800", "sz50")

_PERIODS_PER_YEAR = {"ME": 12, "QE": 4, "W-FRI": 52}

# 调仓频率 → 报告里印的中文名。和 _PERIODS_PER_YEAR 放一起：频率的「意思」只有这一处说了算。
#   ⚠️ 报告以前把「月频」写成字面量 ⇒ 改 freq 后印「调仓：月频（553 期）」，
#      月频 553 期 = 46 年。数字变了标签没变，这是最典型的误导性 bug。
#   ⚠️ 没有的键【不猜】—— 原样印出代码（PITFALLS #19：默认值不许藏口径）
_FREQ_LABEL = {"ME": "月频", "QE": "季频", "W-FRI": "周频"}


def freq_label(freq) -> str:
    """频率代码 → 报告用的中文名。未知代码原样返回，不静默退回「月频」。"""
    return _FREQ_LABEL.get(str(freq), str(freq))


# 股票池代码 → 报告里印的一句话。和 freq_label 同一个套路：未知代码原样印，不猜。
#   「宇宙 / universe」是硬译，报告里改成「股票池」（券商研报的标准说法）。
_UNIVERSE_LABEL = {
    # ⚠️ 只描述「池子里有什么」，不描述限价细节 —— ST 的 5% 只对【主板】成立，
    #    创业板/科创板 ST 走 20%，写一句笼统的「ST 按 ±5% 限价」会变成错话。
    "all": "全 A（含 ST / 次新股 / 微盘，未剔除）",
}


def universe_label(u) -> str:
    """股票池代码 → 报告用的中文描述。未知代码原样返回。"""
    return _UNIVERSE_LABEL.get(str(u), str(u))


def _check_research_keys(config) -> None:
    """application.yml 的 research 节里出现未知键 => 立刻报错。

    为什么需要这条：_g() 在缺键时会静默回落代码默认，这本身是【设计】
    —— yml 只覆盖想改的那几项，其余用常量。但「键名拼错」也走同一条
    静默路径：把 split 写成 splti，你会得到一个「没有分段节」的报告，
    却以为是自己配成空的了。

    两者的唯一可检测信号：yml 里出现了不认识的键。
    缺键不报（正常），未知键报（拼错）。
    """
    raw = config.get("research") or {}
    unknown = set(raw) - _RESEARCH_KEYS
    if unknown:
        raise KeyError(
            f"application.yml 的 research 节有未知键：{sorted(unknown)}；"
            f"可用的是：{sorted(_RESEARCH_KEYS)}")


_NEUTRALIZE_KEYS = frozenset({"enabled", "exposures", "mv_floor",
                              "weight", "drop_first"})


def _check_neutralize_keys(config) -> None:
    # research.neutralize 下出现未知键 ⇒ 报错。
    # 不加这条：把 exposures 拼成 exposure、weight 拼成 wieght 时，
    # config.get 会静默回落默认值 ⇒ 你以为改了配置其实没改 ⇒ 结论全错。
    raw = (config.get("research") or {}).get("neutralize")
    if raw is None:
        return
    if not isinstance(raw, dict):
        raise KeyError(
            f"research.neutralize 必须是键值对，实际是 {type(raw).__name__}")
    unknown = set(raw) - _NEUTRALIZE_KEYS
    if unknown:
        raise KeyError(
            f"research.neutralize 有未知键：{sorted(unknown)}；"
            f"可用的是：{sorted(_NEUTRALIZE_KEYS)}")
    # enabled 必须是真布尔：yml 写 enabled: yes 会被 YAML 解析成 True ✓，
    # 但写 enabled: "yes" 是字符串 —— bool("yes") 也是 True，会静默当已开启。
    if "enabled" in raw and not isinstance(raw["enabled"], bool):
        raise KeyError(
            f"research.neutralize.enabled 必须是 true/false，"
            f"实际是 {type(raw['enabled']).__name__}: {raw['enabled']!r}")


def load_spec(since: int | None = None, until: str | None = None, **override) -> RunSpec:
    """读一次配置并冻结成 RunSpec。override 仅供测试注入。

    取值优先级：override > application.yml > 代码常量。

    since 的默认值必须是 None 而不是 2016 —— 否则调用方显式传了 2016，
    也会被 yml 的 research.since 静默盖掉；因为参数默认值本身分不出
    「调用方给了 2016」和「调用方没给」。
    """
    from config.config_manager import config

    _check_research_keys(config)
    _check_neutralize_keys(config)

    def _g(key, default):
        v = config.get("research." + key, None)
        return default if v is None else v

    # 调用方显式给了 => 用它；否则看 yml；再否则用代码常量
    _since = since if since is not None else _g("since", 2016)
    _raw_until = until if until is not None else _g("until", "auto")
    _cut = str(_g("cut", "") or "").strip()

    vals = dict(
        since=_since,
        # 2026-11-13：优先级 override > yml > "auto"。
        #   ⚠️ 必须先看 yml —— 只登记了 _RESEARCH_KEYS 却不读，就是又一个
        #   "看起来能控、实际不控"的死字段（PITFALLS #29/#31 同一类）。
        until=("auto" if _raw_until in (None, "", "-") else str(_raw_until)),
        cut=_cut,
        split=_g("split", ""),
        borrow_cost=float(_g("borrow_cost", 0.08)),
        fee_buy=_g("fee_buy", FEE_BUY),
        fee_sell=_g("fee_sell", FEE_SELL),
        slippage=_g("slippage", SLIPPAGE),
        n_layers=_g("n_layers", N_LAYER),
        trading_days=_g("trading_days", TRADING_DAYS),
        init_cash=_g("init_cash", INIT_CASH),
        universe="all",
        limit_strict=False,
        neutralize=bool(_g("neutralize.enabled", NEUTRALIZE_ENABLED)),
        neutralize_exposures=tuple(
            _g("neutralize.exposures", NEUTRALIZE_EXPOSURES)),
        neutralize_mv_floor=float(
            _g("neutralize.mv_floor", NEUTRALIZE_MV_FLOOR)),
        neutralize_weight=_g("neutralize.weight", NEUTRALIZE_WEIGHT),
        neutralize_drop_first=bool(
            _g("neutralize.drop_first", NEUTRALIZE_DROP_FIRST)),
        include_st=bool(_g("include_st", INCLUDE_ST)),
        universe_stage1=str(_g("universe_stage1", "all") or "all"),
        universe_stage2=str(_g("universe_stage2", "all") or "all"),
        portfolio_weight=str(_g("portfolio_weight", PORTFOLIO_WEIGHT) or "equal"),
    )
    vals.update(override)          # ★ 先合并 override，再推 freq / N

    _bad = [e for e in vals["neutralize_exposures"]
            if e not in KNOWN_EXPOSURES]
    if _bad:
        raise ValueError(
            f"neutralize.exposures 含未知项 {_bad}；可用：{sorted(KNOWN_EXPOSURES)}")
    if vals["neutralize_weight"] not in (None, "float_mv"):
        raise ValueError(
            f"neutralize.weight 只能是 null 或 float_mv，实际 {vals['neutralize_weight']!r}")
    if vals["until"] == "@cut":        # until 可引用 cut，避免日期抄两遍
        if not vals["cut"]:
            raise ValueError("until=@cut 但 research.cut 为空")
        vals["until"] = vals["cut"]
    if vals["cut"]:
        try:
            _c = datetime.strptime(vals["cut"], "%Y-%m-%d").date()
        except ValueError as e:
            raise ValueError('cut 不是合法日期（YYYY-MM-DD）: %r' % vals['cut']) from e
        if _c.year < int(vals["since"]):
            raise ValueError('cut=%s 早于 since=%s' % (_c, vals['since']))
    if vals["until"] != "auto":
        _ut = vals["until"]
        try:
            _u = datetime.strptime(_ut, "%Y-%m-%d").date()
        except ValueError as e:
            raise ValueError(f"until 不是合法日期（YYYY-MM-DD）：{_ut!r}") from e
        if _u.year < int(vals["since"]):
            raise ValueError(
                f"until={_u} 早于 since={vals['since']} —— 区间为空")
    for _k in ("universe_stage1", "universe_stage2"):
        if vals[_k] not in INDEX_UNIVERSES:
            raise ValueError(
                f"{_k} 只能是 {INDEX_UNIVERSES} 之一，实际 {vals[_k]!r}")
    if vals["neutralize_mv_floor"] < 0:
        raise ValueError(
            f"neutralize.mv_floor 不能为负，实际 {vals['neutralize_mv_floor']}")
    # 开了中性化却一项都不剥 = 只减横截面均值，不是中性化 ⇒ 在【配置期】就拒，别等跑完才发现
    if vals["neutralize"] and not vals["neutralize_exposures"]:
        raise ValueError(
            "neutralize.enabled=true 但 exposures 为空；"
            "要「不剥」请把 enabled 设为 false")
    if vals["portfolio_weight"] not in ("equal", "float_mv"):
        raise ValueError(
            f"portfolio_weight 只能是 equal 或 float_mv，实际 {vals['portfolio_weight']!r}")

    # ★ freq 是唯一源头，N 由它推。两条硬约束：
    #   ① freq 和 periods_per_year 都【不在】上面的初始 vals 里、也【不从 yml 读】——
    #      yml 一旦有 periods_per_year，它会永远盖住映射表，freq 就不再是源头
    #      （PITFALLS #29「两个来源，一个永远赢」）。
    #   ② 必须在 vals.update(override) 【之后】算，否则 load_spec(freq="QE") 会得到
    #      freq=QE 但 periods_per_year=12（两个字段打架）。
    if "freq" in vals:                      # 只有 override 会把它放进来
        _freq = vals["freq"]
    else:
        _freq = _g("freq", "ME")
    if _freq not in _PERIODS_PER_YEAR:
        raise ValueError(f"未知调仓频率 {_freq!r}，可用：{sorted(_PERIODS_PER_YEAR)}")
    vals["freq"] = _freq
    # N 只认 override 显式给的，否则由 freq 推。用 is None 判，不用 or ——
    # or 会把 0 / "" 这类显式传值静默换成默认（PITFALLS #19 的精神：显式或无，没有"falsy"）。
    _n = vals.get("periods_per_year")
    vals["periods_per_year"] = int(
        _PERIODS_PER_YEAR[_freq] if _n is None else _n)
    mtime = _yaml_mtime()
    probe = RunSpec(**vals, cfg_hash="-", cfg_mtime=mtime)
    digest = hashlib.sha256(
        probe.fingerprint().encode("utf-8")).hexdigest()[:8]
    return RunSpec(**vals, cfg_hash=digest, cfg_mtime=mtime)


def save_snapshot(spec: RunSpec, when: datetime | None = None) -> Path:
    """把参数副本落到 logs/config_snapshot/<时间>_<hash>/。"""
    when = when or datetime.now()
    out = ROOT / "logs" / "config_snapshot" / \
        f"{when:%Y-%m-%d_%H%M}_{spec.cfg_hash}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "spec.txt").write_text(spec.fingerprint() + "\n", encoding="utf-8")
    src = CONFIG_DIR / "application.yml"
    if src.exists():
        (out / "application.yml").write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    return out
