"""EUR/USD 1H Sell-Side Liquidity Sweep (BUY) Backtest (2010-2026, 2020-2026, 2025-2026).

Exact Rules (strictly causal, zero ML, zero look-ahead, 1.0p spread + 0.2p/side slip):
  - Price takes out a previous confirmed H1 swing low (low < swing_low - 0.05*ATR).
  - Candle closes back above that swing low (close > swing_low).
  - Strong lower-wick rejection (lower_wick / range >= 0.45 and lower_wick >= 0.50*ATR).
  - Tests:
      1. Standalone 1H Sell-Side Sweep (Any close vs Green close)
      2. Sell-Side Sweep AT Active 4H Support Zone (within 0.25*ATR_4H)
      3. Sell-Side Sweep + 4H Bull Trend (EMA20 > EMA50)
      4. Sell-Side Sweep + End-of-Trend (>=2 Prior Lower Lows)
      5. Major (6L/6R) 1H Swing Low Sweep (Standalone & @ Active 4H Support)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.zones.h4_sr_engine import ZoneConfig, detect_h4_zones_at, detect_swing_points
from src.zones.test_eurusd_bull_engulfing_retest import fmt, sim_market


ROOT = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR")
EU_DATA = ROOT / "eurusd-predictor" / "data"


def build_sweep_mask(df: pd.DataFrame, left: int, right: int, atr: np.ndarray, lw: np.ndarray, rng: np.ndarray) -> np.ndarray:
    l = df["low"].values
    c = df["close"].values
    swings = detect_swing_points(df, left=left, right=right)
    sl = swings[swings["swing_type"] == "support"].sort_values("confirmed_idx").reset_index(drop=True)
    conf_idx = sl["confirmed_idx"].values
    sl_px = sl["wick_extreme"].values

    mask = np.zeros(len(df), dtype=bool)
    active_lows: list[tuple[int, float]] = []  # (confirmed_idx, price)
    ptr = 0
    for i in range(50, len(df) - 2):
        while ptr < len(conf_idx) and conf_idx[ptr] <= i:
            active_lows.append((int(conf_idx[ptr]), float(sl_px[ptr])))
            ptr += 1
        # Keep only unswept lows from the last 120 hours (5 days)
        active_lows = [(ci, px) for (ci, px) in active_lows if (i - ci) <= 120]
        if not active_lows:
            continue

        strong_wick = ((lw[i] / rng[i]) >= 0.45) and (lw[i] >= 0.50 * atr[i])
        remaining = []
        swept_reclaimed = False
        for ci, px in active_lows:
            if l[i] < px - 0.05 * atr[i]:
                # Level was taken out on bar i (consume it either way!)
                if c[i] > px and strong_wick:
                    swept_reclaimed = True
            else:
                remaining.append((ci, px))
        active_lows = remaining
        if swept_reclaimed:
            mask[i] = True
    return mask


def main() -> None:
    eu4 = pd.read_pickle(EU_DATA / "eurusd_4h.pkl").sort_index()
    eu1 = pd.read_pickle(EU_DATA / "eurusd_1h.pkl").sort_index()
    eu4_s = eu4[["open", "high", "low", "close"]].astype(float) * 1000.0
    eu1_s = eu1[eu1.index >= "2010-01-01"][["open", "high", "low", "close"]].astype(float) * 1000.0

    o, h, l, c = eu1_s["open"].values, eu1_s["high"].values, eu1_s["low"].values, eu1_s["close"].values
    ts = eu1_s.index
    p_c = np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - p_c), np.abs(l - p_c)))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values
    rng = np.maximum(h - l, 1e-6)
    lw = np.minimum(o, c) - l
    green = c > o

    c4 = eu4["close"].astype(float)
    h4_bull_s = (c4.ewm(span=20, adjust=False).mean() > c4.ewm(span=50, adjust=False).mean()).astype(int)
    h4_bull_s.index = eu4.index + pd.Timedelta(hours=4)
    h4_bull = h4_bull_s.reindex(ts, method="ffill").fillna(0).values > 0.5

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

    # Build causal 4H Support Zone schedule (step=24 H4 bars, 2010-2026)
    print("Building causal EUR/USD 4H Support Zone schedule (2010-2026)...")
    cfg = ZoneConfig(swing_left=6, swing_right=6, cluster_eps_atr=0.35, max_cluster_width_atr=0.70, lookback_bars=1000)
    start_h4 = max(cfg.lookback_bars, int(np.searchsorted(eu4_s.index, pd.Timestamp("2010-01-01", tz="UTC"))) - 24)
    st, sz, sa = [], [], []
    for t in range(start_h4, len(eu4_s), 24):
        zdf, _, win = detect_h4_zones_at(eu4_s, as_of_idx=t, cfg=cfg)
        st.append(eu4_s.index[t] + pd.Timedelta(hours=4))
        sz.append(zdf)
        sa.append(float(win["atr_14"].iloc[-1]))

    at_h4_sup = np.zeros(len(eu1_s), dtype=bool)
    sp = 0
    for i in range(50, len(eu1_s)):
        while sp + 1 < len(st) and st[sp + 1] <= ts[i]:
            sp += 1
        if st[sp] > ts[i] or sz[sp].empty or not np.isfinite(sa[sp]):
            continue
        tol = 0.25 * sa[sp]
        for _, z in sz[sp].iterrows():
            if z["status"] == "active" and z["zone_type"] == "support":
                if l[i] <= float(z["zone_high"]) + tol and h[i] >= float(z["zone_low"]) - tol:
                    at_h4_sup[i] = True
                    break

    sw4 = build_sweep_mask(eu1_s, 4, 4, atr, lw, rng)
    sw6 = build_sweep_mask(eu1_s, 6, 6, atr, lw, rng)

    tests = [
        ("1A. 1H Sell-Side Sweep (4L/4R, Any Close)",                sw4),
        ("1B. 1H Sell-Side Sweep (4L/4R, Green Close)",              sw4 & green),
        ("2A. 1H Sell-Side Sweep @ Active 4H Support (Any Close)",   sw4 & at_h4_sup),
        ("2B. 1H Sell-Side Sweep @ Active 4H Support (Green Close)", sw4 & at_h4_sup & green),
        ("3A. 1H Sell-Side Sweep + 4H Bull Trend (Any Close)",       sw4 & h4_bull),
        ("3B. 1H Sell-Side Sweep + 4H Bull Trend (Green Close)",     sw4 & h4_bull & green),
        ("4A. 1H Sell-Side Sweep + >=2 Prior Lower Lows (Any)",      sw4 & in_ll2),
        ("4B. 1H Sell-Side Sweep + >=2 Prior Lower Lows (Green)",    sw4 & in_ll2 & green),
        ("5A. Major 1H Sweep (6L/6R, Any Close)",                    sw6),
        ("5B. Major 1H Sweep (6L/6R) @ Active 4H Support",           sw6 & at_h4_sup),
        ("5C. Major 1H Sweep (6L/6R) + >=2 Prior Lower Lows",        sw6 & in_ll2),
    ]

    print("\n" + "=" * 112)
    print("EUR/USD 1H SELL-SIDE LIQUIDITY SWEEP BUY (SL 0.25%, 50% @ +0.70R + BE, TP 2.5R, Max 72h)")
    print("=" * 112)
    for name, mask in tests:
        tdf = sim_market(eu1_s, mask, sl_pct=0.25, part_r=0.70, tp_rr=2.5, max_hold=72)
        print(f"  {name}")
        print(f"    16Y: {fmt(tdf)} | 7Y (20-26): {fmt(tdf[tdf.year>=2020])} | 2Y (25-26): {fmt(tdf[tdf.year>=2025])}")


if __name__ == "__main__":
    main()
