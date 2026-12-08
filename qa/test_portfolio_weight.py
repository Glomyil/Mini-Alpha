"""portfolio_weight 的四条 seam：yaml → spec → 权重 → 报告。

不测 _assign_layers 内部循环（实现细节，重构就该能随便改）。
"""
import numpy as np
import pandas as pd
import pytest

from backtest.report import banner as report_banner
from backtest.weights import build_target_weights
from config.research_spec import load_spec

COLS = ["sh.600000", "sh.600001", "sh.600002"]
IDX = pd.Index([pd.Timestamp("2020-01-31")])


def _inputs(mv=(1.0, 2.0, 3.0)):
    factor = pd.DataFrame([[3.0, 2.0, 1.0]], index=IDX, columns=COLS)
    can_trade = pd.DataFrame([[True, True, True]], index=IDX, columns=COLS)
    float_mv = pd.DataFrame([list(mv)], index=IDX, columns=COLS)
    return factor, list(IDX), can_trade, float_mv


def _weights(weight=None, mv=(1.0, 2.0, 3.0)):
    factor, rdates, can_trade, float_mv = _inputs(mv)
    kw = {} if weight is None else {"weight": weight, "float_mv": float_mv}
    W, _ = build_target_weights(factor, rdates, can_trade, n_layers=1, **kw)
    return W[0].iloc[0].to_numpy()


# ── S1 权重分支：市值加权必须按市值成比例（手算 1:2:3 => 1/6,2/6,3/6）──
def test_s1_value_weight_is_proportional_to_float_mv():
    assert np.allclose(_weights("float_mv"), [1 / 6, 2 / 6, 3 / 6], atol=1e-6)


def test_s1_value_weight_row_sums_to_one():
    assert abs(float(np.sum(_weights("float_mv"))) - 1.0) < 1e-6


def test_s1_equal_weight_stays_untouched():
    assert np.allclose(_weights(), [1 / 3, 1 / 3, 1 / 3], atol=1e-6)


def test_s1_invalid_float_mv_is_dropped_not_poisoning_weights():
    """市值缺失的票必须被排除；若并入权重会让 NaN 灌进引擎。"""
    got = _weights("float_mv", mv=(1.0, 2.0, np.nan))
    assert np.allclose(got, [1 / 3, 2 / 3, 0.0], atol=1e-6)
    assert abs(float(np.sum(got)) - 1.0) < 1e-6


# ── S2 spec + 指纹：默认不入指纹（历史台账可比），非默认入（口径可追溯）──
def test_s2_default_weight_does_not_enter_fingerprint():
    assert "pw=" not in load_spec().fingerprint()


def test_s2_non_default_weight_enters_fingerprint():
    sp = load_spec(portfolio_weight="float_mv")
    assert "pw=float_mv" in sp.fingerprint()
    assert sp.fingerprint() != load_spec().fingerprint()


def test_s2_unknown_weight_is_rejected():
    with pytest.raises(ValueError):
        load_spec(portfolio_weight="mktcap")


# ── S3 yaml 词表必须被权重函数接受（否则默认路径全崩）──
def test_s3_yaml_value_equal_is_accepted_and_equals_default():
    assert np.array_equal(_weights("equal"), _weights())


def test_s3_switching_weight_actually_changes_output():
    """设了 float_mv 却与等权一致 = 断链（静默失效），必须红。"""
    assert not np.array_equal(_weights("equal"), _weights("float_mv"))


def test_s3_unknown_weight_is_rejected_by_builder():
    factor, rdates, can_trade, _ = _inputs()
    with pytest.raises(ValueError):
        build_target_weights(factor, rdates, can_trade, n_layers=1, weight="mktcap")


# ── S4 报告口径：印出来的必须跟实际加权一致 ──
def _meta(**kw):
    base = dict(factor="fin_roe", start="2016-01-29", end="2026-10-29", freq="ME",
                n_rdate=130, universe="all", include_st=False, universe_stage1="all",
                universe_stage2="all", bench_pool="同实际下注范围", val_basis="close",
                trading_days=244, periods_per_year=12, fee_buy=0.00025,
                fee_sell=0.00075, slippage=0.0005, neutralize=False,
                neutralize_exposures=(), stamp="2026-12-08 12:00", portfolio_weight="equal")
    base.update(kw)
    return base


def test_s4_report_banner_prints_equal_weight():
    line = [l for l in report_banner(_meta()).splitlines() if "组合加权" in l][0]
    assert "等权" in line


def test_s4_report_banner_prints_value_weight():
    line = [l for l in report_banner(_meta(portfolio_weight="float_mv")).splitlines()
            if "组合加权" in l][0]
    assert "流通市值" in line


def test_s4_report_banner_does_not_guess_without_spec():
    line = [l for l in report_banner(_meta(portfolio_weight="?")).splitlines()
            if "组合加权" in l][0]
    assert "?" in line
