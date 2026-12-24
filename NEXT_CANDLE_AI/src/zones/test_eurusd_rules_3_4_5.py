"""EUR/USD 1H Bullish Rules #3, #4, #5 & All Combinations (2010-2026, 2020-2026, 2025-2026).

Exact Rules (strictly causal, zero ML, zero look-ahead, 1.0p spread + 0.2p/side slip):
  - Rule 3 (Bullish Displacement):
      close > open, body/range > 0.60, range > 1.2 * ATR(14), close in upper 20% ((high-close)/range <= 0.20).
  - Rule 4 (Higher-High / Higher-Low Structure):
      Confirmed HH (last 4L/4R swing high > prev) AND confirmed HL (last 4L/4R swing low > prev),
      AND price has NOT closed below the latest confirmed HL since it formed (plus close > EMA50).
  - Rule 5 (Displacement-Created Bullish FVG Retest):
      3-candle bullish imbalance (High[k-2] < Low[k], gap >= 0.15*ATR) created by upward displacement
      (middle candle k-1 satisfies Rule 3), price retraces into [High[k-2], Low[k]] within 24h,
      and prints bullish rejection/continuation (close > open, close >= fvg_low, upper 50% close).

Tests R3, R4, R5 separately and every combination (SL 0.25%, 50% @ +0.70R + BE, TP 2.5R, Max 72h).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.zones.h4_sr_engine import detect_swing_points
from src.zones.test_eurusd_bull_engulfing_retest import fmt, sim_market, sim_retest


ROOT = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR")
EU_DATA = ROOT / "eurusd-predictor" / "data"


def main() -> None:
    eu1 = pd.read_pickle(EU_DATA / "eurusd_1h.pkl").sort_index()
    eu1_s = eu1[eu1.index >= "2010-01-01"][["open", "high", "low", "close"]].astype(float) * 1000.0

    o, h, l, c = eu1_s["open"].values, eu1_s["high"].values, eu1_s["low"].values, eu1_s["close"].values
    p_c = np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - p_c), np.abs(l - p_c)))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values
    ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().values
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)

    # --- RULE 3: Bullish Displacement ---
    r3_disp = (c > o) & ((body / rng) > 0.60) & (rng > 1.2 * atr) & (((h - c) / rng) <= 0.20)
    r3_disp[:50] = False

    # --- RULE 4: Confirmed HH / HL Structure (no bearish break of latest HL) ---
    sw = detect_swing_points(eu1_s, left=4, right=4)
    sh_df = sw[sw["swing_type"] == "resistance"].sort_values("confirmed_idx").reset_index(drop=True)
    sl_df = sw[sw["swing_type"] == "support"].sort_values("confirmed_idx").reset_index(drop=True)

    sh_c, sh_p = sh_df["confirmed_idx"].values, sh_df["wick_extreme"].values
    sl_c, sl_p = sl_df["confirmed_idx"].values, sl_df["wick_extreme"].values

    r4_hhhl = np.zeros(len(eu1_s), dtype=bool)
    p_h, p_l = -1, -1
    hl_intact = False
    cur_hl_px = np.nan
    for i in range(50, len(eu1_s)):
        while p_h + 1 < len(sh_c) and sh_c[p_h + 1] <= i:
            p_h += 1
        while p_l + 1 < len(sl_c) and sl_c[p_l + 1] <= i:
            p_l += 1
            cur_hl_px = float(sl_p[p_l])
            hl_intact = True

        if hl_intact and np.isfinite(cur_hl_px) and c[i] < cur_hl_px:
            hl_intact = False  # Bearish break of latest HL!

        has_hh = (p_h >= 1) and (sh_p[p_h] > sh_p[p_h - 1])
        has_hl = (p_l >= 1) and (sl_p[p_l] > sl_p[p_l - 1])
        if has_hh and has_hl and hl_intact and c[i] > ema50[i]:
            r4_hhhl[i] = True

    # --- RULE 5: Displacement-Created Bullish FVG Retest + Rejection/Continuation ---
    r5_fvg = np.zeros(len(eu1_s), dtype=bool)
    r5_fvg_first_touch = np.zeros(len(eu1_s), dtype=bool)
    # Active FVGs: (created_idx, fvg_low, fvg_high, touched_yet)
    active_fvgs: list[list] = []
    for i in range(50, len(eu1_s)):
        bull_rej = (c[i] > o[i]) and (((c[i] - l[i]) / rng[i]) >= 0.50)
        kept = []
        for fvg in active_fvgs:
            ci, flo, fhi, was_touched = fvg
            if (i - ci) > 24:
                continue
            if l[i] <= fhi and c[i] >= flo:
                if bull_rej:
                    r5_fvg[i] = True
                    if not was_touched:
                        r5_fvg_first_touch[i] = True
                fvg[3] = True
            if c[i] >= flo:
                kept.append(fvg)
        active_fvgs = kept

        # Newly formed Bullish FVG created by upward displacement on middle candle (i-1)
        if r3_disp[i - 1] and h[i - 2] < l[i] and (l[i] - h[i - 2]) >= 0.15 * atr[i]:
            active_fvgs.append([i, float(h[i - 2]), float(l[i]), False])

    tests = [
        ("1A. Rule 3 ONLY: Bullish Displacement (Market)",                 r3_disp,                      "mkt"),
        ("1B. Rule 3 ONLY: Bullish Displacement (50% Pullback Retest)",    r3_disp,                      "ret"),
        ("2.  Rule 4 ONLY: Confirmed HH/HL Uptrend (Green Bar)",           r4_hhhl & (c > o),            "mkt"),
        ("3A. Rule 5 ONLY: Displacement FVG Retest (All Touches)",         r5_fvg,                       "mkt"),
        ("3B. Rule 5 ONLY: Displacement FVG Retest (First Touch Only)",    r5_fvg_first_touch,           "mkt"),
        ("4A. Rule 3 + Rule 4: Displacement in HH/HL Uptrend (Market)",    r3_disp & r4_hhhl,            "mkt"),
        ("4B. Rule 3 + Rule 4: Displacement in HH/HL Uptrend (50% Ret)",   r3_disp & r4_hhhl,            "ret"),
        ("5A. Rule 4 + Rule 5: HH/HL Uptrend + Disp FVG Retest (All)",     r4_hhhl & r5_fvg,             "mkt"),
        ("5B. Rule 4 + Rule 5: HH/HL Uptrend + Disp FVG (First Touch)",    r4_hhhl & r5_fvg_first_touch, "mkt"),
        ("6.  Rule 3 + Rule 5: Disp FVG Retest -> Displacement Candle",    r3_disp & r5_fvg,             "mkt"),
        ("7.  ALL THREE (R3 + R4 + R5): HH/HL + Disp FVG + Disp Candle",   r3_disp & r4_hhhl & r5_fvg,   "mkt"),
    ]

    print("=" * 114)
    print("EUR/USD 1H BULLISH RULES #3 (Displacement), #4 (HH/HL), #5 (Disp FVG) — SL 0.25%, 50%@+0.70R+BE, TP 2.5R")
    print("=" * 114)
    for name, mask, mode in tests:
        tdf = sim_market(eu1_s, mask) if mode == "mkt" else sim_retest(eu1_s, mask, retrace=0.50)
        print(f"  {name}")
        print(f"    16Y: {fmt(tdf)} | 7Y (20-26): {fmt(tdf[tdf.year>=2020])} | 2Y (25-26): {fmt(tdf[tdf.year>=2025])}")


if __name__ == "__main__":
    main()
