"""Ablation Study: Adding 3 Extra Lower-Timeframe Rules (Individually & in Combinations)
to the Winning 4-Rule Bear Setup (1H BE @ Active H4 Zone | SL 0.60% | 50% Partial @ 0.60%+BE | TP 1.50%).

Extra Rules tested on 2020-2026 (7 Years, 164,759 real 15m Gold bars):
  - R1: M15 rallies into the H4 zone (prior 8x M15 bars = 2H net rally into zone high)
  - R2: Local swing-low break (M15 proxy for M5: close below prior 4-bar local swing low within 2H)
  - R3: Bearish confirmation candle (solid red M15 candle closing below previous M15 low before entry)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATASETS_DIR
from src.zones.test_8_sell_setups import _touch_zone, build_h4_schedule, compute_1h_indicators


def main() -> None:
    raw = DATASETS_DIR.parent / "raw"
    df4 = pd.read_pickle(raw / "xauusd_4h.pkl").sort_index()
    df1 = pd.read_pickle(raw / "xauusd_1h.pkl").sort_index()
    df15 = pd.read_pickle(raw / "xauusd_15m.pkl").sort_index()

    # Restrict 1H to 2020-2026 where M15 exists
    df1 = df1[df1.index >= df15.index[0]].copy()
    ind1 = compute_1h_indicators(df1, df4)
    sched_times, sched_zones, sched_atrs = build_h4_schedule(df4, df1.index[0], step_h4=18)

    # Pre-extract M15 arrays
    o15 = df15["open"].values.astype(float)
    h15 = df15["high"].values.astype(float)
    l15 = df15["low"].values.astype(float)
    c15 = df15["close"].values.astype(float)
    ts15 = df15.index
    rng15 = np.maximum(h15 - l15, 1e-6)
    body15 = np.abs(c15 - o15)
    # Local 4-bar swing low (strictly prior 4 bars)
    loc_low15 = pd.Series(l15).rolling(4).min().shift(1).values
    # Bearish confirmation candle on M15: solid red body (>=55% of range) closing below prior bar's low
    bear_conf15 = (c15 < o15) & ((body15 / rng15) >= 0.55) & (c15 < np.roll(l15, 1))

    # Collect all Base 1H Bearish Engulfing @ Active H4 Zone signals (with M15 bar index at 1H close)
    o1, ts1 = ind1["o"], ind1["ts"]
    base_events = []
    s_ptr = 0
    for i in range(50, len(o1) - 2):
        if not ind1["be"][i]:
            continue
        t_cur = ts1[i]
        while s_ptr + 1 < len(sched_times) and sched_times[s_ptr + 1] <= t_cur:
            s_ptr += 1
        if sched_times[s_ptr] > t_cur:
            continue
        zdf, atr4 = sched_zones[s_ptr], sched_atrs[s_ptr]
        if zdf.empty or not np.isfinite(atr4):
            continue
        tol = 0.20 * atr4
        matched = False
        for _, z in zdf.iterrows():
            if z["status"] == "active" and _touch_zone(i, ind1, z, tol):
                matched = True
                break
        if not matched:
            continue

        # Exact M15 index right after the 1H engulfing candle closes (ts1[i] + 1h)
        close_ts = ts1[i] + pd.Timedelta(hours=1)
        m_idx = int(np.searchsorted(ts15, close_ts))
        if m_idx < 20 or m_idx >= len(o15) - 300:
            continue

        # Check R1: M15 rallied into the zone over the 2-3 hours BEFORE the engulfing peak
        # (M15 close at peak bar m_idx - 4 > M15 open 8 bars earlier, i.e., rising into resistance)
        rally_start = max(0, m_idx - 12)
        rally_peak = max(0, m_idx - 4)
        r1_ok = bool(np.max(h15[rally_peak : m_idx + 1]) > c15[rally_start] and c15[rally_peak] > o15[rally_start])

        base_events.append({
            "year": int(ts1[i].year),
            "m_idx": m_idx,
            "r1_ok": r1_ok,
        })

    print(f"Found {len(base_events)} Base 1H BE @ Active H4 Zone events on 2020-2026 M15 data\n")

    def simulate(use_r1: bool, use_r2: bool, use_r3: bool, sl_pct=0.60, tp_pct=1.50, max_hold_m15=288) -> pd.DataFrame:
        ho, slip = 0.175, 0.15
        trades = []
        next_m = 0
        for ev in base_events:
            m0 = ev["m_idx"]
            if m0 < next_m:
                continue
            if use_r1 and not ev["r1_ok"]:
                continue

            entry_m = m0
            if use_r2 or use_r3:
                found = None
                broken_at = None
                # Search up to next 8 M15 bars (2 hours) for R2 (swing low break) and/or R3 (confirmation close)
                for k in range(m0, min(len(o15) - 2, m0 + 8)):
                    if use_r2 and broken_at is None:
                        if c15[k] < loc_low15[k]:
                            broken_at = k
                            if not use_r3:
                                found = k + 1
                                break
                    elif use_r2 and use_r3 and broken_at is not None:
                        if k > broken_at and bear_conf15[k]:
                            found = k + 1
                            break
                    elif (not use_r2) and use_r3:
                        if bear_conf15[k]:
                            found = k + 1
                            break
                if found is None:
                    continue
                entry_m = found

            entry = o15[entry_m] - ho - slip
            sd = entry * (sl_pct / 100.0)
            td = entry * (tp_pct / 100.0)
            sl, tp = entry + sd, entry - td
            p_px = entry - 1.0 * sd
            p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
            exit_j = min(len(o15) - 1, entry_m + max_hold_m15)
            exit_px = None
            for j in range(entry_m, exit_j + 1):
                if (h15[j] + ho) >= cur_sl:
                    exit_px = cur_sl + slip; exit_j = j; break
                if (l15[j] + ho) <= tp:
                    exit_px = tp; exit_j = j; break
                if not p_done and (l15[j] + ho) <= p_px:
                    real_r += 0.5; rem = 0.5; p_done = True; cur_sl = entry - 0.20
            if exit_px is None:
                exit_px = c15[exit_j] + ho + slip
            tot_r = real_r + rem * ((entry - exit_px) / sd)
            trades.append({"year": ev["year"], "r": tot_r})
            next_m = exit_j + 1
        return pd.DataFrame(trades)

    def fmt(g: pd.DataFrame) -> str:
        if g.empty:
            return "n=  0"
        wr = (g["r"] > 0).mean() * 100
        gp, gl = g[g["r"] > 0]["r"].sum(), -g[g["r"] <= 0]["r"].sum()
        pf = gp / gl if gl > 0 else 99.0
        eq = g["r"].cumsum().values
        dd = np.max(np.maximum.accumulate(np.insert(eq, 0, 0)) - np.insert(eq, 0, 0))
        return f"n={len(g):3d} WR={wr:5.1f}% PF={pf:4.2f} Net={g['r'].sum():+6.1f}R DD={dd:4.1f}R"

    combos = [
        ("0. BASE (No extra rules)",            False, False, False),
        ("1. + R1 (M15 rallies into zone)",     True,  False, False),
        ("2. + R2 (Local swing-low break)",     False, True,  False),
        ("3. + R3 (Bearish confirmation close)",False, False, True),
        ("4. + R1 + R2",                        True,  True,  False),
        ("5. + R1 + R3",                        True,  False, True),
        ("6. + R2 + R3",                        False, True,  True),
        ("7. + R1 + R2 + R3 (ALL 3)",           True,  True,  True),
    ]

    print("=== ABLATION: 3 EXTRA RULES ON WINNING BEAR SETUP (SL 0.60% | 50% Partial @ 0.60%+BE | TP 1.50%) ===\n")
    for label, r1, r2, r3 in combos:
        tdf = simulate(r1, r2, r3)
        g20 = tdf[tdf["year"] <= 2024] if not tdf.empty else tdf
        g25 = tdf[tdf["year"] >= 2025] if not tdf.empty else tdf
        print(f"  {label:38s} | 20-24: {fmt(g20)} | 25-26: {fmt(g25)} | 7Y ALL: {fmt(tdf)}")


if __name__ == "__main__":
    main()
