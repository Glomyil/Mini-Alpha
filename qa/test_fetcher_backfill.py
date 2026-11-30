"""backfill_one 的覆盖率守卫。

服务端静默截断时（实测 2,871 行的股票只回来 2,000 行），
close 对齐只在【重叠部分】比，全对；尾部就留成 NaN，而 missing_fields
只看"列在不在/类型对不对" ⇒ 这个洞谁也发现不了，永久静默。
这两条测试锁住"截断必须在写盘前喊"。
"""
from __future__ import annotations

import pandas as pd
import pytest

from data.fetcher import baostock_stock_fetcher as F

_VAL = ["peTTM", "pbMRQ", "psTTM", "pcfNcfTTM"]


def _make_target(tmp_path, n=30):
    """造一个【不含】四个估值列的源文件。"""
    p = tmp_path / "sh.600000.parquet"
    df = pd.DataFrame({
        "date": pd.bdate_range("2020-01-02", periods=n),
        "close": 10.0 + pd.RangeIndex(n) * 0.01,
        "volume": 1_000_000.0,
    })
    df.to_parquet(p, index=False)
    return p, df


def _fetched(df, keep):
    """模拟 fetch_kline：只回来前 keep 行，close 与原文件一致（对齐校验能过）。"""
    out = df.head(keep).copy()
    for c in _VAL:
        out[c] = 1.0
    return out


def test_backfill_refuses_truncated_fetch(tmp_path, monkeypatch):
    """fetch 只回来 18/30 行 ⇒ 必须 raise，且原文件一个字都不能动。"""
    target, df = _make_target(tmp_path, n=30)
    before = pd.read_parquet(target)

    monkeypatch.setattr(F, "fetch_kline", lambda *a, **k: _fetched(df, 18))

    with pytest.raises(RuntimeError, match="缺 12 天"):
        F.backfill_one(None, "sh.600000", target, list(_VAL))

    after = pd.read_parquet(target)
    assert list(after.columns) == list(before.columns), "拒绝写入 ⇒ 不许新增列"
    assert after.equals(before), "拒绝写入 ⇒ 原文件必须原封不动"


def test_backfill_writes_when_fetch_covers_all(tmp_path, monkeypatch):
    """fetch 覆盖全部日期 ⇒ 正常写入，四列都有值。"""
    target, df = _make_target(tmp_path, n=30)

    monkeypatch.setattr(F, "fetch_kline", lambda *a, **k: _fetched(df, 30))

    r = F.backfill_one(None, "sh.600000", target, list(_VAL))

    assert r["status"] == "backfilled"
    out = pd.read_parquet(target)
    assert len(out) == 30
    for c in _VAL:
        assert out[c].notna().all(), c