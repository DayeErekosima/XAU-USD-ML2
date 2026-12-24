"""EUR/USD 1H Bullish Break of Structure (BOS) Backtest (2010-2026, 2020-2026, 2025-2026).

Exact Rules (strictly causal, zero ML, zero look-ahead, 1.0p spread + 0.2p/side slip):
  - H1 closes decisively above a confirmed swing high (close > sh + 0.05*ATR, open <= sh -> no wick-only breaks).
  - Breakout candle has a substantial body (body/range >= 60%, body >= 1.0*ATR & >= 1.2*med20).
  - Close near candle high (top 25% of range).
  - Each confirmed swing high can only trigger ONCE (first clean break).

Tests:
  A. Standalone 1H BOS (4L/4R swing high) — Market vs 35% / 50% Pullback Retest
  B. Major 1H BOS (6L/6R swing high) — Market vs Pullback Retest
  C. 1H BOS + 4H Bull Trend (EMA20 > EMA50, continuation)
  D. End-of-Trend 1H BOS (CHoCH after >=2 Prior Lower Lows)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.zones.h4_sr_engine import detect_swing_points
from src.zones.test_eurusd_bull_engulfing_retest import fmt, sim_market, sim_retest


ROOT = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR")
EU_DATA = ROOT / "eurusd-predictor" / "data"


def build_bos_mask(df: pd.DataFrame, left: int, right: int, atr: np.ndarray, body: np.ndarray, rng: np.ndarray, med_b: np.ndarray, strict_big: bool = False) -> np.ndarray:
    o = df["open"].values
    h = df["high"].values
    c = df["close"].values
    swings = detect_swing_points(df, left=left, right=right)
    sh = swings[swings["swing_type"] == "resistance"].sort_values("confirmed_idx").reset_index(drop=True)
    conf_idx = sh["confirmed_idx"].values
    sh_px = sh["wick_extreme"].values

    mask = np.zeros(len(df), dtype=bool)
    ptr = -1
    broken_ptr = -1
    for i in range(50, len(df) - 2):
        while ptr + 1 < len(conf_idx) and conf_idx[ptr + 1] <= i:
            ptr += 1
        if ptr < 0 or ptr == broken_ptr:
            continue
        lvl = float(sh_px[ptr])
        # Decisive body close above confirmed swing high (no wick-only breaks!)
        if c[i] > lvl + 0.05 * atr[i]:
            broken_ptr = ptr  # Consume this swing high whether candle is big or not
            is_sub = (c[i] > o[i]) and (o[i] <= lvl) and ((body[i] / rng[i]) >= 0.60) and (((h[i] - c[i]) / rng[i]) <= 0.25)
            if strict_big:
                is_sub = is_sub and (body[i] >= 1.0 * atr[i]) and (body[i] >= 1.2 * med_b[i])
            else:
                is_sub = is_sub and (body[i] >= 0.8 * atr[i])
            if is_sub:
                mask[i] = True
    return mask


def main() -> None:
    eu4 = pd.read_pickle(EU_DATA / "eurusd_4h.pkl").sort_index()
    eu1 = pd.read_pickle(EU_DATA / "eurusd_1h.pkl").sort_index()
    eu1_s = eu1[eu1.index >= "2010-01-01"][["open", "high", "low", "close"]].astype(float) * 1000.0

    o, h, l, c = eu1_s["open"].values, eu1_s["high"].values, eu1_s["low"].values, eu1_s["close"].values
    p_c = np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - p_c), np.abs(l - p_c)))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    med_b = pd.Series(body).rolling(20).median().shift(1).values

    c4 = eu4["close"].astype(float)
    h4_bull_s = (c4.ewm(span=20, adjust=False).mean() > c4.ewm(span=50, adjust=False).mean()).astype(int)
    h4_bull_s.index = eu4.index + pd.Timedelta(hours=4)
    h4_bull = h4_bull_s.reindex(eu1_s.index, method="ffill").fillna(0).values > 0.5

    # Causal >=2 Prior Lower Lows
    sw = detect_swing_points(eu1_s, left=4, right=4)
    sl_df = sw[sw["swing_type"] == "support"].sort_values("confirmed_idx").reset_index(drop=True)
    in_ll2 = np.zeros(len(eu1_s), dtype=bool)
    c_idx, s_px = sl_df["confirmed_idx"].values, sl_df["wick_extreme"].values
    ptr = -1
    for i in range(len(eu1_s)):
        while ptr + 1 < len(c_idx) and c_idx[ptr + 1] <= i:
            ptr += 1
        if ptr >= 2 and s_px[ptr - 2] > s_px[ptr - 1] > s_px[ptr]:
            in_ll2[i] = True

    bos4 = build_bos_mask(eu1_s, 4, 4, atr, body, rng, med_b, strict_big=False)
    bos4_big = build_bos_mask(eu1_s, 4, 4, atr, body, rng, med_b, strict_big=True)
    bos6 = build_bos_mask(eu1_s, 6, 6, atr, body, rng, med_b, strict_big=False)
    bos6_big = build_bos_mask(eu1_s, 6, 6, atr, body, rng, med_b, strict_big=True)

    setups = [
        ("A1. 1H Bullish BOS (4L/4R, Substantial Body)",       bos4),
        ("A2. 1H Bullish BOS (4L/4R, Big >=1.0 ATR & 1.2x)",   bos4_big),
        ("B1. Major 1H Bullish BOS (6L/6R, Substantial Body)", bos6),
        ("B2. Major 1H Bullish BOS (6L/6R, Big >=1.0 ATR)",    bos6_big),
        ("C1. 1H BOS (4L/4R) + 4H Bull Trend (Continuation)",  bos4 & h4_bull),
        ("C2. Major 1H BOS (6L/6R) + 4H Bull Trend",           bos6 & h4_bull),
        ("D1. End-of-Trend BOS (>=2 Lower Lows -> 4L/4R BOS)", bos4 & in_ll2),
        ("D2. End-of-Trend Major BOS (>=2 LL -> 6L/6R BOS)",   bos6 & in_ll2),
    ]

    for label, fn in [
        ("1. IMMEDIATE MARKET ENTRY (SL 0.25%, 50% @ +0.70R + BE, TP 2.5R, Max 72h)", lambda m: sim_market(eu1_s, m)),
        ("2. 50% PULLBACK RETEST LIMIT (4h Wait, No Same-Bar TP, Same SL/TP)",        lambda m: sim_retest(eu1_s, m, retrace=0.50)),
    ]:
        print("\n" + "=" * 112)
        print(label)
        print("=" * 112)
        for name, mask in setups:
            tdf = fn(mask)
            print(f"  {name}")
            print(f"    16Y: {fmt(tdf)} | 7Y (20-26): {fmt(tdf[tdf.year>=2020])} | 2Y (25-26): {fmt(tdf[tdf.year>=2025])}")


if __name__ == "__main__":
    main()
