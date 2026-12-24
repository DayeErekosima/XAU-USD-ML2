"""Empirical Percentage Move Distribution (MFE / MAE) & Refined %-Based SL/TP for Bearish Engulfing @ Active H4 Zone."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATASETS_DIR
from src.zones.test_8_sell_setups import _touch_zone, build_h4_schedule, compute_1h_indicators


def main() -> None:
    raw = DATASETS_DIR.parent / "raw"
    df4 = pd.read_pickle(raw / "xauusd_4h.pkl").sort_index()
    df1 = pd.read_pickle(raw / "xauusd_1h.pkl").sort_index()
    ind = compute_1h_indicators(df1, df4)
    sched_times, sched_zones, sched_atrs = build_h4_schedule(df4, df1.index[0], step_h4=18)

    o, h, l, c, ts = ind["o"], ind["h"], ind["l"], ind["c"], ind["ts"]

    events = []
    s_ptr = 0
    for i in range(50, len(o) - 75):
        if not ind["be"][i]:
            continue
        t_cur = ts[i]
        while s_ptr + 1 < len(sched_times) and sched_times[s_ptr + 1] <= t_cur:
            s_ptr += 1
        if sched_times[s_ptr] > t_cur:
            continue
        zdf, atr4 = sched_zones[s_ptr], sched_atrs[s_ptr]
        if zdf.empty or not np.isfinite(atr4):
            continue
        tol = 0.20 * atr4
        hit = False
        for _, z in zdf.iterrows():
            if z["status"] == "active" and _touch_zone(i, ind, z, tol):
                hit = True
                break
        if not hit:
            continue
        entry = o[i + 1]
        row = {"i": i, "year": ts[i].year, "entry": entry}
        for hrs in (4, 6, 12, 24, 48, 72):
            min_l = np.min(l[i + 1 : i + 1 + hrs])
            max_h = np.max(h[i + 1 : i + 1 + hrs])
            row[f"dn_{hrs}h"] = max(0.0, (entry - min_l) / entry * 100.0)
            row[f"up_{hrs}h"] = max(0.0, (max_h - entry) / entry * 100.0)
        events.append(row)

    edf = pd.DataFrame(events)
    tr = edf[edf["year"] <= 2024]
    te = edf[edf["year"] >= 2025]
    print(f"Total 1H Bearish Engulfing @ Active H4 Zone events: {len(edf)} (2010-2024={len(tr)}, 2025-2026={len(te)})\n")

    print("=== 2010-2024 CALIBRATION DISTRIBUTION (% OF ENTRY PRICE) ===")
    print("Window | Drop 80% of time (P20)     | Median Drop (P50) | Avg Drop | Avg Up  | Up P50 | Up P70 | Up P80")
    for hrs in (4, 6, 12, 24, 48, 72):
        dn, up = tr[f"dn_{hrs}h"].values, tr[f"up_{hrs}h"].values
        p20 = np.quantile(dn, 0.20)
        p50 = np.quantile(dn, 0.50)
        print(
            f"  {hrs:2d}H  | {p20:6.3f}% (~${p20*36:5.1f} @3600) | "
            f"{p50:6.3f}% (~${p50*36:5.1f}) | {dn.mean():6.3f}%  | {up.mean():6.3f}% | "
            f"{np.quantile(up,0.50):5.3f}% | {np.quantile(up,0.70):5.3f}% | {np.quantile(up,0.80):5.3f}%"
        )

    print("\n=== UNSEEN 2025-2026 DISTRIBUTION (% OF ENTRY PRICE) ===")
    print("Window | Drop 80% of time (P20)     | Median Drop (P50) | Avg Drop | Avg Up  | Up P50 | Up P70 | Up P80")
    for hrs in (4, 6, 12, 24, 48, 72):
        dn, up = te[f"dn_{hrs}h"].values, te[f"up_{hrs}h"].values
        p20 = np.quantile(dn, 0.20)
        p50 = np.quantile(dn, 0.50)
        print(
            f"  {hrs:2d}H  | {p20:6.3f}% (~${p20*36:5.1f} @3600) | "
            f"{p50:6.3f}% (~${p50*36:5.1f}) | {dn.mean():6.3f}%  | {up.mean():6.3f}% | "
            f"{np.quantile(up,0.50):5.3f}% | {np.quantile(up,0.70):5.3f}% | {np.quantile(up,0.80):5.3f}%"
        )

    def bt_pct(sl_pct: float, tp_pct: float, use_partial_be: bool = False, max_hold: int = 72) -> pd.DataFrame:
        ho, slip = 0.175, 0.15
        trades = []
        next_i = 0
        for _, ev in edf.iterrows():
            i = int(ev["i"])
            if i < next_i:
                continue
            entry = o[i + 1] - ho - slip
            sd = entry * (sl_pct / 100.0)
            td = entry * (tp_pct / 100.0)
            sl, tp = entry + sd, entry - td
            p_px = entry - 1.0 * sd
            p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
            exit_j = min(len(o) - 1, i + 1 + max_hold)
            exit_px = None
            for j in range(i + 1, exit_j + 1):
                if (h[j] + ho) >= cur_sl:
                    exit_px = cur_sl + slip; exit_j = j; break
                if (l[j] + ho) <= tp:
                    exit_px = tp; exit_j = j; break
                if use_partial_be and not p_done and (l[j] + ho) <= p_px:
                    real_r += 0.5; rem = 0.5; p_done = True; cur_sl = entry - 0.20
            if exit_px is None:
                exit_px = c[exit_j] + ho + slip
            tot_r = real_r + rem * ((entry - exit_px) / sd)
            trades.append({"year": int(ev["year"]), "r": tot_r})
            next_i = exit_j + 1
        return pd.DataFrame(trades)

    def fmt(g: pd.DataFrame) -> str:
        if g.empty:
            return "n=0"
        wr = (g["r"] > 0).mean() * 100
        gp, gl = g[g["r"] > 0]["r"].sum(), -g[g["r"] <= 0]["r"].sum()
        pf = gp / gl if gl > 0 else 99.0
        eq = g["r"].cumsum().values
        dd = np.max(np.maximum.accumulate(np.insert(eq, 0, 0)) - np.insert(eq, 0, 0))
        return f"n={len(g):3d} WR={wr:5.1f}% PF={pf:4.2f} Net={g['r'].sum():+6.1f}R DD={dd:4.1f}R"

    print("\n=== REFINED PERCENTAGE SL / TP BACKTEST (YOUR EXACT SIMPLE SETUP, BEAR ONLY) ===")
    configs = [
        ("1. High-WR 80%-Drop TP: SL 0.60% / TP 0.45%", 0.60, 0.45, False),
        ("2. Balanced 1:1.33:     SL 0.60% / TP 0.80%", 0.60, 0.80, False),
        ("3. Clean 1:1.5:         SL 0.60% / TP 0.90%", 0.60, 0.90, False),
        ("4. Wide 1:1.5:          SL 0.80% / TP 1.20%", 0.80, 1.20, False),
        ("5. Wide 1:2 + Part/BE:  SL 0.80% / TP 1.60%", 0.80, 1.60, True),
        ("6. Swing 1:2 + Part/BE: SL 1.00% / TP 2.00%", 1.00, 2.00, True),
        ("7. Tight 1:2 + Part/BE: SL 0.50% / TP 1.00%", 0.50, 1.00, True),
        ("8. Tight 1:2.5+Part/BE: SL 0.60% / TP 1.50%", 0.60, 1.50, True),
    ]
    for label, sp, tp, pbe in configs:
        tdf = bt_pct(sp, tp, use_partial_be=pbe)
        print(f"  {label:46s} | 10-24: {fmt(tdf[tdf.year<=2024])} | 25-26: {fmt(tdf[tdf.year>=2025])} | 16Y: {fmt(tdf)}")


if __name__ == "__main__":
    main()
