"""Gold BUY Rule: Repeated Downward Long Rejection Wicks (4-8 Wicks) at Active Support Zones on 15m & 30m (2020-2026).

Strictly causal, zero ML, realistic Gold friction ($0.35 spread + $0.15/side slip).
Concept: Price visits an Active Support Zone (1H or 4H) and prints repeated long lower wicks
(sellers keep trying to break the floor and buyers absorb every push).

A "downward rejecting long wick" bar at an Active Support Zone:
  - Touches the support zone: low <= zone_high + 0.25*ATR_zone and high >= zone_low - 0.25*ATR_zone
  - Rejects downward: lower_wick / range >= 0.40 AND lower_wick >= 0.35 * ATR_bar
  - Holds the floor: close >= zone_low - 0.05 * ATR_zone

Tests rolling window counts of >=3, >=4, >=5, >=6 downward rejecting wicks (within last 16 bars)
on BOTH 15m and 30m timeframes, using:
  1. Fast Short Target: SL 0.40%, 50% Partial @ +0.25% + BE, Full TP +0.60%, max hold 24h
  2. Wick-Wall Tight SL: SL = lowest wick of the cluster - 0.20*ATR, 50% @ +0.70R + BE, TP 2.0R, max hold 24h
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATASETS_DIR
from src.zones.h4_sr_engine import ZoneConfig, detect_h4_zones_at
from src.zones.test_8_sell_setups import build_h4_schedule


def build_h1_schedule(df1: pd.DataFrame, start_ts: pd.Timestamp, step_h1: int = 24):
    cfg = ZoneConfig(swing_left=6, swing_right=6, cluster_eps_atr=0.35, max_cluster_width_atr=0.70, lookback_bars=500)
    start_idx = max(cfg.lookback_bars, int(np.searchsorted(df1.index, start_ts)) - step_h1)
    times, zones, atrs = [], [], []
    for t in range(start_idx, len(df1), step_h1):
        zdf, _, win = detect_h4_zones_at(df1, as_of_idx=t, cfg=cfg)
        times.append(df1.index[t] + pd.Timedelta(hours=1))
        zones.append(zdf)
        atrs.append(float(win["atr_14"].iloc[-1]))
    return times, zones, atrs


def sim_buy(
    df: pd.DataFrame,
    sig: np.ndarray,
    sl_dists: np.ndarray | None = None,
    *,
    sl_pct: float = 0.40,
    tp_pct: float = 0.60,
    part_pct: float = 0.25,
    rr_part: float = 0.70,
    rr_tp: float = 2.00,
    max_hold_bars: int = 48,
) -> pd.DataFrame:
    o = df["open"].values.astype(float)
    h = df["high"].values.astype(float)
    l = df["low"].values.astype(float)
    c = df["close"].values.astype(float)
    ts = df.index
    ho, slip, be_buf = 0.175, 0.15, 0.20

    rows = []
    i, n = 50, len(df) - 2
    while i < n:
        if not sig[i]:
            i += 1
            continue
        entry = o[i + 1] + ho + slip
        if sl_dists is not None:
            sd = float(sl_dists[i])
            if not np.isfinite(sd) or sd < 2.0:
                i += 1
                continue
            pd_d = rr_part * sd
            td = rr_tp * sd
        else:
            sd = entry * (sl_pct / 100.0)
            pd_d = entry * (part_pct / 100.0)
            td = entry * (tp_pct / 100.0)

        sl, tp, p_px = entry - sd, entry + td, entry + pd_d
        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        ej = min(n, i + 1 + max_hold_bars)
        ep = None
        for j in range(i + 1, ej + 1):
            bid_lo, bid_hi = l[j] - ho, h[j] - ho
            if bid_lo <= cur_sl:
                ep = cur_sl - slip
                ej = j
                break
            if bid_hi >= tp:
                ep = tp
                ej = j
                break
            if not p_done and bid_hi >= p_px:
                real_r += 0.5 * (pd_d / sd)
                rem = 0.5
                p_done = True
                cur_sl = entry + be_buf
        if ep is None:
            ep = c[ej] - ho - slip
        rows.append({"year": int(ts[i].year), "r": real_r + rem * ((ep - entry) / sd), "hold_bars": int(ej - (i + 1) + 1)})
        i = ej + 1
    return pd.DataFrame(rows)


def fmt(g: pd.DataFrame, bar_hours: float) -> str:
    if g.empty:
        return "n=  0"
    wr = (g["r"] > 0).mean() * 100.0
    gp, gl = g[g["r"] > 0]["r"].sum(), -g[g["r"] <= 0]["r"].sum()
    pf = gp / gl if gl > 0 else 99.0
    eq = g["r"].cumsum().values
    dd = float(np.max(np.maximum.accumulate(np.insert(eq, 0, 0.0)) - np.insert(eq, 0, 0.0)))
    tag = " [PASS >=60%]" if wr >= 60.0 and pf >= 1.10 else ""
    return f"n={len(g):3d} WR={wr:5.1f}% PF={pf:4.2f} Net={g['r'].sum():+6.1f}R DD={dd:4.1f}R Hold={g['hold_bars'].mean() * bar_hours:4.1f}h{tag}"


def evaluate_tf(
    label: str,
    df: pd.DataFrame,
    bar_minutes: int,
    sched_times,
    sched_zones,
    sched_atrs,
    window_bars: int = 16,
) -> None:
    o = df["open"].values.astype(float)
    h = df["high"].values.astype(float)
    l = df["low"].values.astype(float)
    c = df["close"].values.astype(float)
    ts = df.index
    p_c = np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - p_c), np.abs(l - p_c)))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values
    rng = np.maximum(h - l, 1e-6)
    lower_wick = np.minimum(o, c) - l

    # Flag every bar that prints a long downward rejection wick at an active support zone
    is_wick_bar = np.zeros(len(df), dtype=np.int32)
    s_ptr = 0
    for i in range(50, len(df) - 2):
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

        # Must be a real downward rejection wick
        if not ((lower_wick[i] / rng[i]) >= 0.40 and lower_wick[i] >= 0.35 * atr[i]):
            continue

        tol = 0.25 * atr_z
        for _, z in zdf.iterrows():
            if z["status"] != "active" or z["zone_type"] != "support":
                continue
            z_lo, z_hi = float(z["zone_low"]), float(z["zone_high"])
            if (l[i] <= z_hi + tol) and (h[i] >= z_lo - tol) and (c[i] >= z_lo - 0.05 * atr_z):
                is_wick_bar[i] = 1
                break

    wick_cnt = pd.Series(is_wick_bar).rolling(window_bars).sum().fillna(0).values
    roll_low = pd.Series(l).rolling(window_bars).min().values
    green_close = c > o

    # Cluster SL distance = entry - (lowest wick in cluster - 0.20*ATR)
    sl_wall = (np.roll(o, -1) + 0.175 + 0.15) - (roll_low - 0.20 * atr)

    bh = bar_minutes / 60.0
    max_hold = int(24 / bh)

    print("\n" + "=" * 115)
    print(f"{label} (Rolling {window_bars}-bar window = {window_bars * bh:.1f}h) | 2020-2026 & 2025-2026")
    print("=" * 115)

    for min_w in (3, 4, 5, 6):
        # Fire on the bar where the min_w-th rejection wick completes (and optionally is green)
        m_any = (is_wick_bar == 1) & (wick_cnt >= min_w)
        m_grn = (is_wick_bar == 1) & (wick_cnt >= min_w) & green_close
        t_any = sim_buy(df, m_any, max_hold_bars=max_hold)
        t_grn = sim_buy(df, m_grn, max_hold_bars=max_hold)
        t_wall = sim_buy(df, m_grn, sl_dists=sl_wall, max_hold_bars=max_hold)
        print(f"  >={min_w} Wicks (Any Close)   | Fast 0.40% SL | 20-26: {fmt(t_any[t_any.year>=2020], bh)} | 25-26: {fmt(t_any[t_any.year>=2025], bh)}")
        print(f"  >={min_w} Wicks (Green Close) | Fast 0.40% SL | 20-26: {fmt(t_grn[t_grn.year>=2020], bh)} | 25-26: {fmt(t_grn[t_grn.year>=2025], bh)}")
        print(f"  >={min_w} Wicks (Green Close) | Wick-Wall SL  | 20-26: {fmt(t_wall[t_wall.year>=2020], bh)} | 25-26: {fmt(t_wall[t_wall.year>=2025], bh)}")


def main() -> None:
    raw = DATASETS_DIR.parent / "raw"
    df4 = pd.read_pickle(raw / "xauusd_4h.pkl").sort_index()
    df1 = pd.read_pickle(raw / "xauusd_1h.pkl").sort_index()
    df1 = df1[df1.index >= "2019-10-01"].copy()

    df15 = pd.read_pickle(raw / "xauusd_15m.pkl").sort_index()
    df15 = df15[df15.index >= "2019-10-01"].copy()
    df30 = (
        df15.resample("30min")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
    )

    print("Building causal 1H & 4H Support Zone schedules (2020-2026)...")
    h1_sched = build_h1_schedule(df1, pd.Timestamp("2020-01-01", tz="UTC"), step_h1=24)
    h4_sched = build_h4_schedule(df4, pd.Timestamp("2020-01-01", tz="UTC"), step_h4=18)

    evaluate_tf("15m WICKS AT ACTIVE 1H SUPPORT ZONES", df15, 15, *h1_sched, window_bars=20)
    evaluate_tf("15m WICKS AT ACTIVE 4H SUPPORT ZONES", df15, 15, *h4_sched, window_bars=20)
    evaluate_tf("30m WICKS AT ACTIVE 1H SUPPORT ZONES", df30, 30, *h1_sched, window_bars=16)
    evaluate_tf("30m WICKS AT ACTIVE 4H SUPPORT ZONES", df30, 30, *h4_sched, window_bars=16)


if __name__ == "__main__":
    main()
