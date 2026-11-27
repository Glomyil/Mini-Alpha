"""clean_to_disk 双链编排的行为测试。

seam：`run(codes, start, end, out_dir, *, src_dir, fund_src_dir, ...)` —— 唯一对外接口。

全部用**注入的合成源目录**（src_dir / fund_src_dir 就是为这个存在的），
不读 data/storage，测试快且与下载进度无关。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.cleaner import clean_to_disk as C2D
from data.cleaner.base import COLUMN_WHITELIST
from data.cleaner import fundamental_fill as FF
from data.fundamental_merge import TABLES

_IND = [c for cols in TABLES.values() for c in cols]
_VALUATION = ["peTTM", "pbMRQ", "psTTM", "pcfNcfTTM"]


def _write_stock(src, code, n=30, with_valuation=True, with_amount=True):
    """最小可用的 stock_daily（行情链 6 格所需的列）。"""
    src = src / "stock"
    src.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({
        "date": pd.bdate_range("2020-01-02", periods=n),
        "open": 10.0, "high": 10.5, "low": 9.5, "close": 10.0,
        "volume": 1_000_000.0,
        "tradestatus": 1, "isST": 0, "back_adj_factor": 1.0, "turn": 0.5,
    })
    if with_amount:
        df["amount"] = 1.0e7
    if with_valuation:
        for c in _VALUATION:
            df[c] = 1.0
    df.to_parquet(src / f"{code}.parquet", index=False)


def _write_fund(src, code, periods, drop_column=None):
    """39 列事件宽表。periods = [(statDate, pubDate, {指标: 值}), ...]；pubDate=None ⇒ 五表全 NaT。"""
    src = src / "fund"
    src.mkdir(parents=True, exist_ok=True)
    rows = []
    for stat, pub, vals in periods:
        r = {c: np.nan for c in _IND}
        r["statDate"] = pd.Timestamp(stat)
        for t in TABLES:
            r[f"pubDate_{t}"] = pd.NaT if pub is None else pd.Timestamp(pub)
        # pub=None ⇒ 五表全 NaT，但 pubDate_max 仍有效：这样 load_one 能返回，
        # 才测得到「有事件表但一期都摊不出值」这一支
        r["pubDate_max"] = pd.Timestamp("2019-10-31" if pub is None else pub)
        r.update(vals)
        rows.append(r)
    cols = ["statDate"] + [f"pubDate_{t}" for t in TABLES] + ["pubDate_max"] + _IND
    if drop_column:
        cols = [c for c in cols if c != drop_column]
    pd.DataFrame(rows, columns=cols).to_parquet(src / f"{code}.parquet", index=False)


def _run(tmp_path, codes, **kw):
    return C2D.run(codes, "2020-01-01", "2020-12-31",
                   tmp_path / "out", src_dir=tmp_path / "stock",
                   fund_src_dir=tmp_path / "fund", every=0, **kw)


# ── 形状与两类分支的一致性 ─────────────────────────────
def test_output_columns_are_price_chain_plus_fund_columns(tmp_path):
    """有财务的票：列 = 行情链产出 + fundamental_fill 的 43 列。"""
    _write_stock(tmp_path, "sh.600000")
    _write_fund(tmp_path, "sh.600000", [
        ("2019-09-30", "2019-10-31", {"roeAvg": 0.2, "liabilityToAsset": 0.5,
                                      "assetToEquity": 2.0})])
    m = _run(tmp_path, ["sh.600000"])

    out = pd.read_parquet(tmp_path / "out" / "sh.600000.parquet")
    assert m["stocks"] == 1
    for c in FF.output_columns():
        assert c in out.columns, c


def test_both_branches_produce_identical_columns(tmp_path):
    """有财务 / 无财务两类文件，列名与顺序必须完全一致。"""
    _write_stock(tmp_path, "sh.600000")
    _write_stock(tmp_path, "sh.600001")
    _write_fund(tmp_path, "sh.600000", [
        ("2019-09-30", "2019-10-31", {"roeAvg": 0.2})])
    _run(tmp_path, ["sh.600000", "sh.600001"])

    a = pd.read_parquet(tmp_path / "out" / "sh.600000.parquet")
    b = pd.read_parquet(tmp_path / "out" / "sh.600001.parquet")
    assert list(a.columns) == list(b.columns)
    assert list(a.dtypes) == list(b.dtypes)
    assert b[FF.output_columns()].isna().all().all(), "无财务的票，43 列必须全空"


def test_row_count_is_preserved(tmp_path):
    """合并绝不改行数。"""
    _write_stock(tmp_path, "sh.600000", n=40)
    _write_fund(tmp_path, "sh.600000", [
        ("2019-09-30", "2019-10-31", {"roeAvg": 0.2})])
    m = _run(tmp_path, ["sh.600000"])
    out = pd.read_parquet(tmp_path / "out" / "sh.600000.parquet")
    assert len(out) == 40 == m["rows"]
    assert bool(out["date"].is_monotonic_increasing)


# ── 财务三桶 ────────────────────────────────────────────
def test_fund_buckets_are_counted_separately(tmp_path):
    """present / no_file / zero_rows 必须分开计，且加起来等于 stocks。"""
    _write_stock(tmp_path, "sh.600000")                       # 有财务
    _write_stock(tmp_path, "sh.600001")                       # 没事件表
    _write_fund(tmp_path, "sh.600000", [
        ("2019-09-30", "2019-10-31", {"roeAvg": 0.2})])
    m = _run(tmp_path, ["sh.600000", "sh.600001"])

    assert m["fund_present"] == 1
    assert m["fund_absent"] == {"no_file": 1, "zero_rows": 0, "no_values": 0}
    assert m["fund_failed"] == []
    total = (m["fund_present"] + m["fund_absent"]["no_file"]
             + m["fund_absent"]["zero_rows"] + len(m["fund_failed"]))
    assert total == m["stocks"] == 2


def test_fund_file_outside_the_window_counts_as_zero_rows(tmp_path):
    """事件表在，但 pubDate_max 都晚于 end ⇒ zero_rows，不是 no_file。"""
    _write_stock(tmp_path, "sh.600000")
    _write_fund(tmp_path, "sh.600000", [
        ("2025-09-30", "2025-10-31", {"roeAvg": 0.2})])   # 区间外
    m = _run(tmp_path, ["sh.600000"])

    assert m["fund_absent"] == {"no_file": 0, "zero_rows": 1, "no_values": 0}
    assert m["fund_present"] == 0


# ── 可查性 ──────────────────────────────────────────────
def test_stage_added_columns_are_registered(tmp_path):
    """meta["cols"] = 【各环节新增】的列，必须同时含两条链且全部已登记白名单。

    它只覆盖"环节新增列"（19 个），覆盖不到"从上游带进来的穿透列"
    —— 32 个财务指标不归任何环节新增，所以这里永远看不到它们。
    穿透列由 test_all_output_columns_are_registered 负责。
    """
    _write_stock(tmp_path, "sh.600000")
    _write_fund(tmp_path, "sh.600000", [
        ("2019-09-30", "2019-10-31", {"roeAvg": 0.2})])
    m = _run(tmp_path, ["sh.600000"])

    assert "derived" in m["cols"]
    assert "fundamental_fill" in m["cols"]
    produced = {c for v in m["cols"].values() for c in v}
    unregistered = sorted(produced - set(COLUMN_WHITELIST))
    assert not unregistered, f"这些新增列没登记白名单: {unregistered}"


def test_fund_cols_all_nan_only_counts_stocks_with_data(tmp_path):
    """口径：没财务数据的票不能计入 fund_cols_all_nan（否则每列都被淹没）。"""
    _write_stock(tmp_path, "sh.600000")
    _write_stock(tmp_path, "sh.600001")
    _write_fund(tmp_path, "sh.600000", [
        ("2019-09-30", "2019-10-31", {"roeAvg": 0.2,
                                      "netProfit": 1.0})])
    m = _run(tmp_path, ["sh.600000", "sh.600001"])

    assert m["fund_present"] == 1, "只有一只有财务"
    # 有财务那只有 roeAvg/netProfit，其余 30 个指标全空 ⇒ 计数最多 30，绝不含"没数据那票"的票数
    assert max(m["fund_cols_all_nan"].values()) <= 1
    assert "roeAvg" not in m["fund_cols_all_nan"]


def test_source_fingerprint_skips_missing_fund_files(tmp_path):
    """fp_fund 只统计真实存在的文件 —— 缺文件是常态，不能因此崩。"""
    _write_stock(tmp_path, "sh.600000")
    _write_stock(tmp_path, "sh.600001")
    _write_fund(tmp_path, "sh.600000", [
        ("2019-09-30", "2019-10-31", {"roeAvg": 0.2})])
    m = _run(tmp_path, ["sh.600000", "sh.600001"])

    assert m["source_fingerprint"]["files"] == 2      # 两份行情都在
    assert m["source_fingerprint_fund"]["files"] == 1  # 只存在一份财务


# ── 段级守卫 ────────────────────────────────────────────
def test_empty_codes_raises(tmp_path):
    _write_stock(tmp_path, "sh.600000")          # 源目录必须先存在，否则先撞 FileNotFoundError
    with pytest.raises(RuntimeError, match="空清单"):
        _run(tmp_path, [])


def test_missing_source_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        C2D.run(["sh.600000"], "2020-01-01", "2020-12-31",
                tmp_path / "out", src_dir=tmp_path / "nope", every=0)


def test_price_chain_failure_does_not_book_a_fund_bucket(tmp_path):
    """行情链抛错时，这只票【不能】已经记进财务桶。

    否则它同时进 failures 和桶 ⇒ 末尾财务断言误报 ⇒ 全库跑完才崩、meta 不落盘。
    这是 93% 的票（没有财务文件）都会走到的路径。
    """
    _write_stock(tmp_path, "sh.600000", with_amount=False)
    m = _run(tmp_path, ["sh.600000"])

    assert m["stocks"] == 0
    assert len(m["failures"]) == 1
    assert m["fund_absent"] == {"no_file": 0, "zero_rows": 0, "no_values": 0}
    assert m["fund_present"] == 0


def test_fund_with_no_usable_values_is_not_counted_as_present(tmp_path):
    """有事件表但 43 列全 NaN ⇒ 记 no_values，绝不算 present。"""
    _write_stock(tmp_path, "sh.600000")
    _write_fund(tmp_path, "sh.600000", [("2019-09-30", None, {"roeAvg": 0.2})])
    m = _run(tmp_path, ["sh.600000"])

    assert m["fund_present"] == 0
    assert m["fund_absent"]["no_values"] == 1
    assert m["fund_cols_all_nan"] == {}, "没摊出值就不该污染全空列统计"


def test_fund_chain_failure_is_counted_as_failed(tmp_path):
    """财务链抛错 ⇒ 进 fund_failed，且这一票仍然被写出（降级，不连累价量）。"""
    _write_stock(tmp_path, "sh.600000")
    _write_fund(tmp_path, "sh.600000",
                [("2019-09-30", "2019-10-31", {"roeAvg": 0.2})],
                drop_column="assetToEquity")
    m = _run(tmp_path, ["sh.600000"])

    assert m["stocks"] == 1, "降级后仍要写出这一票"
    assert len(m["fund_failed"]) == 1
    assert m["fund_present"] == 0


@pytest.mark.xfail(strict=True, reason="32 个财务指标列待登记 —— 等全库财务数据下完、列名稳定后再补")
def test_all_output_columns_are_registered(tmp_path):
    """产物文件的每一列都必须在 REQUIRED_COLUMNS ∪ COLUMN_WHITELIST 里。

    这条才是"没有未登记列"的完整断言；上面那条只看环节新增列，
    对 32 个从事件表带进来的财务指标完全失明。

    现在 xfail（差 32 列）；白名单补齐后变 XPASS ⇒ strict=True 报错，逼着删掉这个 marker。
    """
    from data.cleaner.base import REQUIRED_COLUMNS

    _write_stock(tmp_path, "sh.600000")
    _write_fund(tmp_path, "sh.600000", [("2019-09-30", "2019-10-31", {"roeAvg": 0.2})])
    _run(tmp_path, ["sh.600000"])

    out = pd.read_parquet(tmp_path / "out" / "sh.600000.parquet")
    registered = set(REQUIRED_COLUMNS) | set(COLUMN_WHITELIST)
    extra = sorted(set(out.columns) - registered)
    assert not extra, f"产物有 {len(extra)} 列没登记白名单: {extra[:6]}…"
