"""EUR/USD Bullish (BUY) End-of-Trend Detection:
  Previous Lower Lows (Downtrend) followed by an Inverse Head & Shoulders Breakout!

Strictly causal, zero ML, zero look-ahead, realistic EUR/USD friction (1.0 pip spread + 0.2 pip/side slip).
OHLC scaled x1000.0 so 1.0 pip = 0.10 scaled (half-spread=0.05, slip=0.02, be_buf=0.02).

Tests on BOTH 1H and 4H EUR/USD across 16 years (2010-2026), 2020-2026, and 2025-2026:
  - Baseline: Any Inverse H&S (no prior lower-low requirement)
  - Rule 1:   >=1 Prior Lower Low before LS (PrevSwingLow > LS > Head, then RS > Head)
  - Rule 2:   >=2 Prior Lower Lows before LS (LL0 > LL1 > LS > Head, then RS > Head)
  - Rule 3:   Downtrend Exhaustion (LS < prior 30-bar low OR H4 EMA20 < EMA50) + Inverse H&S
  - Compares SL = Right Shoulder vs SL = Head vs SL = 0.25% fixed, with 50% Partial @ +0.70R + BE & TP 2.5R!
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.zones.h4_sr_engine import calculate_atr, detect_swing_points
from src.zones.inverse_head_and_shoulders import IHSConfig, detect_inverse_head_and_shoulders


ROOT = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR")
EU_DATA = ROOT / "eurusd-predictor" / "data"


def detect_end_of_trend_ihs(
    df: pd.DataFrame,
    *,
    min_prior_ll: int = 1,
    cfg: IHSConfig | None = None,
) -> pd.DataFrame:
    """Detect strictly causal Inverse H&S preceded by `min_prior_ll` confirmed Lower Lows."""
    cfg = cfg or IHSConfig(swing_left=4, swing_right=4, max_breakout_wait=48)
    ihs = detect_inverse_head_and_shoulders(df, cfg)
    if ihs.empty:
        return ihs

    swings = detect_swing_points(df, left=cfg.swing_left, right=cfg.swing_right)
    sl = swings[swings["swing_type"] == "support"].sort_values("bar_idx").reset_index(drop=True)
    sl_idx = sl["bar_idx"].values
    sl_px = sl["wick_extreme"].values

    # Map bar_idx -> position in swing-lows array
    pos_map = {int(idx): pos for pos, idx in enumerate(sl_idx)}

    kept = []
    for _, row in ihs.iterrows():
        ls_i = int(row["ls_idx"])
        pos = pos_map.get(ls_i)
        if pos is None or pos < min_prior_ll:
            continue

        # Check consecutive lower lows leading into LS -> Head:
        # e.g. for min_prior_ll=1: sl_px[pos-1] > sl_px[pos] (LS) > Head
        # for min_prior_ll=2: sl_px[pos-2] > sl_px[pos-1] > sl_px[pos] (LS) > Head
        ok_ll = True
        for step in range(min_prior_ll):
            older_low = float(sl_px[pos - 1 - step])
            newer_low = float(sl_px[pos - step])
            if not (older_low > newer_low):
                ok_ll = False
                break
        if ok_ll:
            kept.append(row)

    return pd.DataFrame(kept).reset_index(drop=True) if kept else pd.DataFrame()


def sim_ihs_buy(
    df: pd.DataFrame,
    patterns: pd.DataFrame,
    *,
    sl_mode: str = "rs",        # "rs" | "head" | "pct25"
    partial_r: float = 0.70,
    tp_rr: float = 2.50,
    max_hold: int = 72,
    h4_bear_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    if patterns.empty:
        return pd.DataFrame()
    o = df["open"].values.astype(float)
    h = df["high"].values.astype(float)
    l = df["low"].values.astype(float)
    c = df["close"].values.astype(float)
    ts = df.index
    ho, slip, be_buf = 0.05, 0.02, 0.02
    n = len(df) - 2

    rows = []
    next_ok = 0
    for _, p in patterns.iterrows():
        bi = int(p["break_idx"])
        if bi < next_ok or bi >= n:
            continue
        if h4_bear_mask is not None and not h4_bear_mask[bi]:
            continue

        entry = o[bi + 1] + ho + slip
        atr_b = float(p["atr_at_break"])
        if sl_mode == "rs":
            sd = entry - (float(p["rs_price"]) - 0.20 * atr_b)
        elif sl_mode == "head":
            sd = entry - (float(p["head_price"]) - 0.20 * atr_b)
        else:
            sd = entry * 0.0025

        if not np.isfinite(sd) or sd < 0.15 or sd > entry * 0.025:
            continue

        sl = entry - sd
        tp = entry + tp_rr * sd
        p_px = entry + partial_r * sd
        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        ej = min(n, bi + 1 + max_hold)
        ep = None
        for j in range(bi + 1, ej + 1):
            blo, bhi = l[j] - ho, h[j] - ho
            if blo <= cur_sl:
                ep = cur_sl - slip; ej = j; break
            if bhi >= tp:
                ep = tp; ej = j; break
            if not p_done and bhi >= p_px:
                real_r += 0.5 * partial_r; rem = 0.5; p_done = True; cur_sl = entry + be_buf
        if ep is None:
            ep = c[ej] - ho - slip

        r_val = real_r + rem * ((ep - entry) / sd)
        rows.append({"year": int(ts[bi].year), "r": r_val, "hold_bars": int(ej - (bi + 1) + 1)})
        next_ok = ej + 1
    return pd.DataFrame(rows)


def fmt(g: pd.DataFrame, bar_h: float = 1.0) -> str:
    if g.empty:
        return "n=  0"
    wr = (g["r"] > 0).mean() * 100.0
    gp, gl = g[g["r"] > 0]["r"].sum(), -g[g["r"] <= 0]["r"].sum()
    pf = gp / gl if gl > 0 else 99.0
    eq = g["r"].cumsum().values
    dd = float(np.max(np.maximum.accumulate(np.insert(eq, 0, 0.0)) - np.insert(eq, 0, 0.0)))
    tag = " [PASS >=60%]" if wr >= 60.0 and pf >= 1.10 else ""
    return f"n={len(g):3d} WR={wr:5.1f}% PF={pf:4.2f} Net={g['r'].sum():+6.1f}R DD={dd:4.1f}R Hold={g['hold_bars'].mean()*bar_h:4.1f}h{tag}"


def main() -> None:
    eu4 = pd.read_pickle(EU_DATA / "eurusd_4h.pkl").sort_index()
    eu1 = pd.read_pickle(EU_DATA / "eurusd_1h.pkl").sort_index()
    eu4_s = eu4[eu4.index >= "2010-01-01"][["open", "high", "low", "close"]].astype(float) * 1000.0
    eu1_s = eu1[eu1.index >= "2010-01-01"][["open", "high", "low", "close"]].astype(float) * 1000.0

    # Causal H4 Bear Trend (EMA20 < EMA50) to identify true downtrends on 1H
    c4 = eu4["close"].astype(float)
    h4_bear_s = (c4.ewm(span=20, adjust=False).mean() < c4.ewm(span=50, adjust=False).mean()).astype(int)
    h4_bear_s.index = eu4.index + pd.Timedelta(hours=4)
    h4_bear_1h = h4_bear_s.reindex(eu1_s.index, method="ffill").fillna(0).values > 0.5

    # Detect patterns on 1H
    p0 = detect_inverse_head_and_shoulders(eu1_s, IHSConfig(4, 4, max_breakout_wait=48))
    p1 = detect_end_of_trend_ihs(eu1_s, min_prior_ll=1)
    p2 = detect_end_of_trend_ihs(eu1_s, min_prior_ll=2)

    print("=" * 115)
    print("EUR/USD 1H END-OF-TREND BUY: PRIOR LOWER LOWS + INVERSE HEAD & SHOULDERS (1.0p spread + 0.2p/side slip)")
    print("=" * 115)
    tests_1h = [
        ("0. Baseline: Any 1H Inverse H&S (SL=RS)",                      p0, "rs",    0.70, None),
        ("1A. >=1 Prior Lower Low + 1H Inverse H&S (SL=RS)",             p1, "rs",    0.70, None),
        ("1B. >=1 Prior Lower Low + 1H Inverse H&S (SL=Head)",           p1, "head",  0.70, None),
        ("1C. >=1 Prior Lower Low + 1H Inverse H&S (SL=0.25% fixed)",    p1, "pct25", 0.70, None),
        ("2A. >=2 Prior Lower Lows + 1H Inverse H&S (SL=RS)",            p2, "rs",    0.70, None),
        ("2B. >=2 Prior Lower Lows + 1H Inverse H&S (SL=Head)",          p2, "head",  0.70, None),
        ("2C. >=2 Prior Lower Lows + 1H Inverse H&S (SL=0.25% fixed)",   p2, "pct25", 0.70, None),
        ("3A. >=1 Prior LL + H4 Bear Trend + 1H IHS (SL=RS)",            p1, "rs",    0.70, h4_bear_1h),
        ("3B. >=1 Prior LL + H4 Bear Trend + 1H IHS (SL=Head)",          p1, "head",  0.70, h4_bear_1h),
        ("3C. >=1 Prior LL + H4 Bear Trend + 1H IHS (SL=0.25% fixed)",   p1, "pct25", 0.70, h4_bear_1h),
    ]
    for name, pat, slm, pr, mask in tests_1h:
        tdf = sim_ihs_buy(eu1_s, pat, sl_mode=slm, partial_r=pr, tp_rr=2.5, max_hold=72, h4_bear_mask=mask)
        print(f"\n  {name}")
        print(f"    16Y (2010-2026): {fmt(tdf, 1.0)}")
        print(f"    7Y  (2020-2026): {fmt(tdf[tdf.year >= 2020], 1.0)}")
        print(f"    2Y  (2025-2026): {fmt(tdf[tdf.year >= 2025], 1.0)}")

    # Also test on 4H EUR/USD!
    p4_0 = detect_inverse_head_and_shoulders(eu4_s, IHSConfig(4, 4, max_breakout_wait=24))
    p4_1 = detect_end_of_trend_ihs(eu4_s, min_prior_ll=1, cfg=IHSConfig(4, 4, max_breakout_wait=24))
    p4_2 = detect_end_of_trend_ihs(eu4_s, min_prior_ll=2, cfg=IHSConfig(4, 4, max_breakout_wait=24))
    print("\n" + "=" * 115)
    print("EUR/USD 4H END-OF-TREND BUY: PRIOR LOWER LOWS + 4H INVERSE HEAD & SHOULDERS")
    print("=" * 115)
    for name, pat, slm in [
        ("4H-0. Any 4H Inverse H&S (SL=RS)",                  p4_0, "rs"),
        ("4H-1. >=1 Prior Lower Low + 4H Inverse H&S (SL=RS)", p4_1, "rs"),
        ("4H-2. >=1 Prior Lower Low + 4H Inverse H&S (SL=Head)", p4_1, "head"),
        ("4H-3. >=2 Prior Lower Lows + 4H Inverse H&S (SL=RS)", p4_2, "rs"),
    ]:
        tdf = sim_ihs_buy(eu4_s, pat, sl_mode=slm, partial_r=0.70, tp_rr=2.5, max_hold=36)
        print(f"\n  {name}")
        print(f"    16Y (2010-2026): {fmt(tdf, 4.0)}")
        print(f"    7Y  (2020-2026): {fmt(tdf[tdf.year >= 2020], 4.0)}")
        print(f"    2Y  (2025-2026): {fmt(tdf[tdf.year >= 2025], 4.0)}")


if __name__ == "__main__":
    main()
