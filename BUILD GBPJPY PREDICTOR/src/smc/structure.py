"""Strictly causal ICT / Smart Money Concepts (SMC) primitives:
  - Causal Swing Highs/Lows (confirmed ONLY after R right-side bars close -> ZERO look-ahead!)
  - Market Structure (BOS / CHoCH / Protected High & Low)
  - Liquidity Levels (PDH/PDL, Asia Hi/Lo, Swing Highs/Lows) & Liquidity Sweeps
  - Displacement (D1 body/ATR, D2 range/ATR, D3 close location)
  - 3-Candle Fair Value Gaps (FVG)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.indicators import atr


def causal_swings(high: np.ndarray, low: np.ndarray, left: int = 3, right: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Returns (last_swing_high, last_swing_low) arrays strictly causal:
    a pivot at bar p is ONLY confirmed at bar i = p + right!"""
    n = len(high)
    sh = np.full(n, np.nan)
    sl = np.full(n, np.nan)
    cur_h = np.nan
    cur_l = np.nan
    for i in range(left + right, n):
        p = i - right
        # Check if p is strictly highest high / lowest low in [p - left, p + right]
        if high[p] >= np.max(high[p - left : p + right + 1]):
            cur_h = high[p]
        if low[p] <= np.min(low[p - left : p + right + 1]):
            cur_l = low[p]
        sh[i] = cur_h
        sl[i] = cur_l
    return sh, sl


def market_structure(df: pd.DataFrame, left: int = 3, right: int = 2) -> pd.DataFrame:
    """Computes strictly causal Swing High/Low, BOS (+1/-1), and Structural Bias (+1/-1/0)."""
    h, l, c = df["high"].values, df["low"].values, df["close"].values
    sh, sl = causal_swings(h, l, left, right)
    n = len(df)
    bias = np.zeros(n, dtype=np.int8)
    bos = np.zeros(n, dtype=np.int8)
    cur_bias = 0
    last_broken_sh = np.nan
    last_broken_sl = np.nan

    for i in range(left + right, n):
        if np.isfinite(sh[i]) and c[i] > sh[i] and sh[i] != last_broken_sh:
            bos[i] = 1
            cur_bias = 1
            last_broken_sh = sh[i]
        elif np.isfinite(sl[i]) and c[i] < sl[i] and sl[i] != last_broken_sl:
            bos[i] = -1
            cur_bias = -1
            last_broken_sl = sl[i]
        bias[i] = cur_bias

    out = pd.DataFrame(
        {"swing_h": sh, "swing_l": sl, "bos": bos, "struct_bias": bias},
        index=df.index,
    )
    return out


def displacement_features(df: pd.DataFrame) -> pd.DataFrame:
    """D1 = |C-O|/ATR14, D2 = (H-L)/ATR14, D3 = (C-L)/(H-L)."""
    o, h, l, c = df["open"].values, df["high"].values, df["low"].values, df["close"].values
    a = atr(df["high"], df["low"], df["close"], 14).values
    a_safe = np.where(a > 1e-9, a, np.nan)
    rng = np.where((h - l) > 1e-9, h - l, np.nan)
    d1 = np.abs(c - o) / a_safe
    d2 = (h - l) / a_safe
    d3 = (c - l) / rng
    bull_disp = (c > o) & (d1 >= 1.0) & (d3 >= 0.65)
    bear_disp = (c < o) & (d1 >= 1.0) & (d3 <= 0.35)
    return pd.DataFrame(
        {
            "atr14": a,
            "disp_d1": d1,
            "disp_d2": d2,
            "disp_d3": d3,
            "disp_dir": np.where(bull_disp, 1, np.where(bear_disp, -1, 0)).astype(np.int8),
        },
        index=df.index,
    )


def fair_value_gaps(df: pd.DataFrame) -> pd.DataFrame:
    """3-candle causal FVG at bar i:
      Bullish FVG: high[i-2] < low[i] -> zone [high[i-2], low[i]]
      Bearish FVG: low[i-2] > high[i] -> zone [high[i], low[i-2]]
    """
    h, l = df["high"].values, df["low"].values
    h2 = np.roll(h, 2)
    l2 = np.roll(l, 2)
    bull = h2 < l
    bear = l2 > h
    bull[:2] = bear[:2] = False
    fvg_dir = np.where(bull, 1, np.where(bear, -1, 0)).astype(np.int8)
    fvg_lo = np.where(bull, h2, np.where(bear, h, np.nan))
    fvg_hi = np.where(bull, l, np.where(bear, l2, np.nan))
    return pd.DataFrame({"fvg_dir": fvg_dir, "fvg_lo": fvg_lo, "fvg_hi": fvg_hi}, index=df.index)


def liquidity_levels_daily_asia(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal PDH/PDL (previous UTC day) and Asian High/Low (00:00-06:59 UTC, exposed >=07:00 UTC)."""
    idx = df.index
    day = idx.normalize()
    daily = pd.DataFrame({"dh": df["high"].groupby(day).max(), "dl": df["low"].groupby(day).min()})
    pdh = day.map(daily["dh"].shift(1)).values
    pdl = day.map(daily["dl"].shift(1)).values

    asia = df[idx.hour < 7]
    ad = asia.index.normalize()
    ah_map = asia["high"].groupby(ad).max()
    al_map = asia["low"].groupby(ad).min()
    asia_h = np.where(idx.hour >= 7, day.map(ah_map), np.nan)
    asia_l = np.where(idx.hour >= 7, day.map(al_map), np.nan)
    return pd.DataFrame({"pdh": pdh, "pdl": pdl, "asia_h": asia_h, "asia_l": asia_l}, index=idx)
