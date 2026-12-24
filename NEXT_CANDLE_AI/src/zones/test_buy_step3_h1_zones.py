"""Step 3 (Gold BUY — One Rule at a Time): Same Support Zone Engine on 1H Chart (2020-2026).

Strictly causal, zero ML, realistic Gold friction ($0.35 spread + $0.15/side slip).
Uses the exact same S&R zone calculation (6-left/6-right swings, 0.35*ATR clustering, 0.70*ATR max width, >=3 swings)
applied directly to 1H candles (500-bar rolling lookback, updated daily every 24h) to capture 5x-8x more intraday floors!

Short targeted intraday moves: SL 0.40%, 50% Partial @ +0.25% + BE, Full TP +0.60%, max hold 24h.
Strict no-same-bar-TP on 35% pullback limit entries.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATASETS_DIR
from src.zones.h4_sr_engine import ZoneConfig, detect_h4_zones_at
from src.zones.test_buy_step2_support_zone import fmt, sim_limit, sim_market


def build_h1_zone_schedule(df1: pd.DataFrame, start_ts: pd.Timestamp, step_h1: int = 24):
    cfg = ZoneConfig(swing_left=6, swing_right=6, cluster_eps_atr=0.35, max_cluster_width_atr=0.70, lookback_bars=500)
    start_idx = max(cfg.lookback_bars, int(np.searchsorted(df1.index, start_ts)) - step_h1)
    times, zones, atrs = [], [], []
    for t in range(start_idx, len(df1), step_h1):
        zdf, _, win = detect_h4_zones_at(df1, as_of_idx=t, cfg=cfg)
        # Strictly available AFTER bar t closes (+1 hour)
        times.append(df1.index[t] + pd.Timedelta(hours=1))
        zones.append(zdf)
        atrs.append(float(win["atr_14"].iloc[-1]))
    return times, zones, atrs


def main() -> None:
    raw = DATASETS_DIR.parent / "raw"
    df4 = pd.read_pickle(raw / "xauusd_4h.pkl").sort_index()
    df1 = pd.read_pickle(raw / "xauusd_1h.pkl").sort_index()
    df1 = df1[df1.index >= "2019-10-01"].copy()

    o, h, l, c = df1["open"].values.astype(float), df1["high"].values.astype(float), df1["low"].values.astype(float), df1["close"].values.astype(float)
    ts = df1.index
    p_o, p_l, p_c = np.roll(o, 1), np.roll(l, 1), np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - p_c), np.abs(l - p_c)))
    atr1 = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    med_b = pd.Series(body).rolling(20).median().shift(1).values
    low12 = pd.Series(l).rolling(12).min().shift(1).values

    c4 = df4["close"].astype(float)
    h4_bull_s = (c4.ewm(span=20, adjust=False).mean() > c4.ewm(span=50, adjust=False).mean()).astype(int)
    h4_bull_s.index = df4.index + pd.Timedelta(hours=4)
    h4_bull = h4_bull_s.reindex(df1.index, method="ffill").fillna(0).values > 0.5

    base_be = (p_c < p_o) & (c > o) & (o <= p_c + 0.15) & (c >= p_o)
    solid_be = base_be & ((body / rng) >= 0.60) & (((h - c) / rng) <= 0.25)
    solid_be[:50] = False

    big_15 = solid_be & (body >= 1.5 * med_b) & (body >= 1.0 * atr1)
    big_20 = solid_be & (body >= 2.0 * med_b) & (body >= 1.2 * atr1)
    big_25 = solid_be & (body >= 2.5 * med_b) & (body >= 1.5 * atr1)
    sweep12 = (np.minimum(l, p_l) < low12) & (c > low12)

    print("Building strictly causal 1H S&R zone schedule (2020-2026, updated every 24h)...")
    sched_times, sched_zones, sched_atrs = build_h1_zone_schedule(df1, pd.Timestamp("2020-01-01", tz="UTC"), step_h1=24)

    at_sup = np.zeros(len(df1), dtype=bool)
    at_any_zone = np.zeros(len(df1), dtype=bool)
    res_break = np.zeros(len(df1), dtype=bool)
    s_ptr = 0
    for i in range(50, len(df1) - 2):
        t_cur = ts[i]
        if t_cur.year < 2020:
            continue
        while s_ptr + 1 < len(sched_times) and sched_times[s_ptr + 1] <= t_cur:
            s_ptr += 1
        if sched_times[s_ptr] > t_cur:
            continue
        zdf, atr_z = sched_zones[s_ptr], sched_atrs[s_ptr]
        if zdf.empty or not np.isfinite(atr_z):
            continue
        tol = 0.25 * atr_z
        for _, z in zdf.iterrows():
            if z["status"] != "active":
                continue
            z_lo, z_hi = float(z["zone_low"]), float(z["zone_high"])
            touches = (l[i] <= z_hi + tol) and (h[i] >= z_lo - tol)
            if touches:
                at_any_zone[i] = True
                if z["zone_type"] == "support":
                    at_sup[i] = True
                if z["zone_type"] == "resistance" and c[i] > (z_hi + 0.10 * atr1[i]):
                    res_break[i] = True

    combos = [
        ("1. Solid BE @ Active 1H Support",                       solid_be & at_sup),
        ("2. Big BE (>=1.5x) @ Active 1H Support",                big_15 & at_sup),
        ("3. Really Big BE (>=2.0x) @ Active 1H Support",         big_20 & at_sup),
        ("4. Huge BE (>=2.5x) @ Active 1H Support",               big_25 & at_sup),
        ("5. Big BE (>=1.5x) @ Active 1H Support + H4 Bull",      big_15 & at_sup & h4_bull),
        ("6. Big BE (>=1.5x) @ Any Active 1H Zone + H4 Bull",     big_15 & at_any_zone & h4_bull),
        ("7. Big BE (>=1.5x) + 12h Low Sweep @ Active 1H Sup",    big_15 & at_sup & sweep12),
        ("8. Big BE (>=1.5x) Breaking Active 1H Resistance",      big_15 & res_break),
        ("9. Solid BE Breaking Active 1H Resistance",             solid_be & res_break),
        ("10. Solid BE Breaking 1H Res + H4 Bull Trend",          solid_be & res_break & h4_bull),
    ]

    print("\n=== 1H ZONES | 35% PULLBACK LIMIT ENTRY (4h Wait, No Same-Bar TP) | 2020-2026 | SL 0.40%, 50% @ +0.25%+BE, TP +0.60% ===")
    for name, mask in combos:
        tdf = sim_limit(df1, mask, retrace=0.35)
        print(f"  {name:52s} | 20-26: {fmt(tdf[tdf.year>=2020])} | 25-26: {fmt(tdf[tdf.year>=2025])}")

    print("\n=== 1H ZONES | MARKET ENTRY (Next Candle Open) | 2020-2026 | Same Short Target ===")
    for name, mask in combos:
        tdf = sim_market(df1, mask)
        print(f"  {name:52s} | 20-26: {fmt(tdf[tdf.year>=2020])} | 25-26: {fmt(tdf[tdf.year>=2025])}")


if __name__ == "__main__":
    main()
