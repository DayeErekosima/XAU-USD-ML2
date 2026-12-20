"""Phase 1 data-integrity tests.

Unit tests use synthetic data (always run). Real-data tests run if processed files exist.
Run: python -m pytest tests -q   (from eurusd-hybrid-bot/)
"""
from __future__ import annotations

import lzma
import struct

import numpy as np
import pandas as pd
import pytest

from src.config import CFG, PROCESSED_DIR
from src.data.cleaning import clean_candles, resample_mid
from src.data.dukascopy_ticks import decode_bi5, hour_url, ticks_to_m1
from src.data.quality import gap_report


def _raw(n=10, start="2025-03-03 10:00", freq="1min"):
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    base = 1.08 + np.arange(n) * 1e-5
    df = pd.DataFrame(index=idx)
    for side, off in (("bid", 0.0), ("ask", 0.00008)):
        df[f"{side}_o"] = base + off
        df[f"{side}_c"] = base + off + 2e-5
        df[f"{side}_h"] = base + off + 4e-5
        df[f"{side}_l"] = base + off - 2e-5
    df["volume"] = 10
    df["complete"] = True
    return df


def test_clean_removes_and_counts_bad_rows():
    df = _raw(10)
    df.iloc[2, df.columns.get_loc("complete")] = False
    df.iloc[3, df.columns.get_loc("bid_h")] = df["bid_l"].iloc[3] - 1e-4      # inconsistent OHLC
    df.iloc[4, df.columns.get_loc("ask_c")] = df["bid_c"].iloc[4] - 1e-4      # crossed quote
    df.iloc[4, df.columns.get_loc("ask_l")] = df["ask_c"].iloc[4] - 1e-5
    dup = df.iloc[[5]]
    df = pd.concat([df, dup])
    out, log = clean_candles(df)
    assert log["dropped_incomplete"] == 1
    assert log["dropped_duplicates"] == 1
    assert log["dropped_ohlc_inconsistent"] == 1
    assert log["dropped_crossed_quotes"] == 1
    assert len(out) == 7  # 10 rows + 1 duplicate - 4 removed
    assert out.index.is_monotonic_increasing and out.index.is_unique
    assert np.allclose(out["spread_c_pips"], 0.8)
    assert np.allclose(out["mid_c"], (out["bid_c"] + out["ask_c"]) / 2)


def test_saturday_bars_removed():
    df = _raw(3, start="2025-03-08 10:00")  # Saturday
    out, log = clean_candles(df)
    assert log["dropped_saturday"] == 3 and out.empty


def test_resample_matches_manual_ohlc():
    out, _ = clean_candles(_raw(10))
    r = resample_mid(out, 5)
    first = out.iloc[:5]
    assert r["mid_o"].iloc[0] == first["mid_o"].iloc[0]
    assert r["mid_h"].iloc[0] == first["mid_h"].max()
    assert r["mid_l"].iloc[0] == first["mid_l"].min()
    assert r["mid_c"].iloc[0] == first["mid_c"].iloc[-1]


def test_gap_report_classifies_weekend_vs_intraweek():
    a = pd.date_range("2025-03-07 20:50", "2025-03-07 20:59", freq="1min", tz="UTC")   # Fri close
    b = pd.date_range("2025-03-09 22:00", "2025-03-09 22:05", freq="1min", tz="UTC")   # Sun open
    c = pd.date_range("2025-03-10 03:00", "2025-03-10 03:05", freq="1min", tz="UTC")   # Mon intraweek gap
    idx = a.append(b).append(c)
    rep = gap_report(pd.DataFrame(index=idx), 1)
    assert rep["weekend_gaps"] == 1
    assert rep["intraweek_gaps"] == 1
    assert rep["intraweek_gaps_ge_1h"] == 1


def test_dukascopy_url_uses_zero_indexed_month():
    assert hour_url(pd.Timestamp("2025-01-15 07:00", tz="UTC")).endswith("/EURUSD/2025/00/15/07h_ticks.bi5")


def test_bi5_decode_and_m1_build():
    hour = pd.Timestamp("2025-03-03 10:00", tz="UTC")
    recs = [(1_000, 108_010, 108_002, 1.0, 1.5), (30_000, 108_020, 108_011, 1.0, 1.0), (61_000, 108_030, 108_021, 2.0, 2.0)]
    blob = lzma.compress(b"".join(struct.pack(">IIIff", *r) for r in recs), format=lzma.FORMAT_ALONE)
    t = decode_bi5(blob, hour)
    assert len(t) == 3
    assert t.index[0] == hour + pd.Timedelta(milliseconds=1000)
    assert abs(t["ask"].iloc[0] - 1.08010) < 1e-12 and abs(t["bid"].iloc[0] - 1.08002) < 1e-12
    m1 = ticks_to_m1(t)
    assert len(m1) == 2
    assert abs(m1["bid_h"].iloc[0] - 1.08011) < 1e-12 and abs(m1["ask_c"].iloc[0] - 1.08020) < 1e-12


# ---------------- Real-data checks (skip if Phase 1 data not yet processed) ----------------
REAL = {tf: PROCESSED_DIR / f"eurusd_{tf}.pkl" for tf in CFG.timeframes}


@pytest.mark.parametrize("tf", list(CFG.timeframes))
def test_real_processed_integrity(tf):
    p = REAL[tf]
    if not p.exists():
        pytest.skip(f"{p.name} not built yet")
    df = pd.read_pickle(p)
    assert str(df.index.tz) == "UTC"
    assert df.index.is_monotonic_increasing and df.index.is_unique
    assert (df.index.dayofweek != 5).all()
    assert (df["ask_c"] >= df["bid_c"]).all()
    for s in ("bid", "ask"):
        assert (df[f"{s}_h"] >= df[[f"{s}_o", f"{s}_c"]].max(axis=1)).all()
        assert (df[f"{s}_l"] <= df[[f"{s}_o", f"{s}_c"]].min(axis=1)).all()
    # bar open timestamps are aligned to the timeframe grid
    m = CFG.tf_minutes[tf]
    mins = df.index.hour * 60 + df.index.minute
    assert (mins % m == 0).all() and (df.index.second == 0).all()
    assert not df[["bid_c", "ask_c", "mid_c"]].isna().any().any()
