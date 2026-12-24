"""Strictly-Causal 2020-2026 Backtest: 6 EUR/USD SELL Patterns + Filters & Combination.

Patterns tested on EUR/USD 1H (2020-2026 & 2025-2026, 1.2 pip = 0.00012 spread+slippage):
  1. Bear Flag
  2. Double Top (Classic & Liquidity Sweep H2 > H1)
  3. Descending Triangle
  4. Head & Shoulders
  5. Rising Wedge
  6. Resistance Sweep & Rejection -> Next Candle Breaks Rejection Low
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR/NEXT_CANDLE_AI")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "zones"))
import test_gbpjpy_6_sell_patterns as gj_sell

EU_DIR = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR/eurusd-predictor/data")
COST_EU = 0.00012  # 1.2 pips realistic EUR/USD spread + slippage round-trip


def load_eu() -> tuple[pd.DataFrame, pd.DataFrame]:
    df1 = pd.read_pickle(EU_DIR / "eurusd_1h.pkl")
    df4 = pd.read_pickle(EU_DIR / "eurusd_4h.pkl")
    for df in (df1, df4):
        df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    return df1.sort_index(), df4.sort_index()


def simulate_eu_short(
    df1: pd.DataFrame, mask: np.ndarray, start_year: int,
    sl_pct: float = 0.0025, tp1_pct: float = 0.00175, tp2_pct: float = 0.00625, max_hold: int = 72
) -> dict:
    o, h, l, c = df1["open"].values, df1["high"].values, df1["low"].values, df1["close"].values
    ts = df1.index
    n = len(df1)
    trades_r: list[float] = []
    busy_until = -1

    for i in range(n - 2):
        if i <= busy_until or not mask[i] or ts[i].year < start_year:
            continue
        entry_idx = i + 1
        entry = o[entry_idx]
        sl_dist = entry * sl_pct
        if sl_dist <= 0:
            continue
        sl = entry + sl_dist
        tp1 = entry - entry * tp1_pct
        tp2 = entry - entry * tp2_pct
        cost_r = COST_EU / sl_dist

        half_closed = False
        cur_sl = sl
        exit_idx = min(n - 1, entry_idx + max_hold)
        pnl_r = 0.0

        for j in range(entry_idx, exit_idx + 1):
            if h[j] >= cur_sl:
                pnl_r = (0.5 * ((entry - tp1) / sl_dist) if half_closed else -1.0) - cost_r
                exit_idx = j
                break
            if not half_closed and l[j] <= tp1:
                half_closed = True
                cur_sl = entry
            if l[j] <= tp2:
                pnl_r = 0.5 * ((entry - tp1) / sl_dist) + 0.5 * ((entry - tp2) / sl_dist) - cost_r
                exit_idx = j
                break
        else:
            rem_r = (entry - c[exit_idx]) / sl_dist
            pnl_r = (0.5 * ((entry - tp1) / sl_dist) + 0.5 * rem_r if half_closed else rem_r) - cost_r

        trades_r.append(pnl_r)
        busy_until = exit_idx

    arr = np.array(trades_r, dtype=float)
    if len(arr) == 0:
        return {"n": 0, "wr": 0.0, "pf": 0.0, "net_r": 0.0, "dd": 0.0}
    wins, losses = arr[arr > 0], arr[arr <= 0]
    gp, gl = float(wins.sum()), float(abs(losses.sum()))
    pf = gp / gl if gl > 0 else (99.0 if gp > 0 else 0.0)
    eq = np.cumsum(arr)
    peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    dd = float(np.max(peak - eq))
    return {"n": len(arr), "wr": len(wins) / len(arr) * 100.0, "pf": pf, "net_r": float(arr.sum()), "dd": dd}


def main() -> None:
    df1, df4 = load_eu()
    # Restrict to 2019+ for fast scan
    df1 = df1[df1.index >= "2019-06-01"].copy()
    df4 = df4[df4.index >= "2019-01-01"].copy()
    print(f"Loaded EUR/USD 1H: {df1.index[0]} -> {df1.index[-1]} ({len(df1)} bars)")

    h4_bear = gj_sell.build_h4_bear(df1, df4)
    pats, lh_ll = gj_sell.detect_gbpjpy_sells(df1)

    print("\n=== EUR/USD 6 SELL Patterns — (0.25% SL / +0.70R BE / 2.5R TP / 72h) ===")
    print("%-44s | %-40s | %-30s | Verdict" % ("Pattern", "2020-2026 (7Y)", "2025-2026 (2Y)"))
    print("-" * 130)

    passers: list[tuple[str, np.ndarray]] = []
    for name, m in pats.items():
        for tag, fm in [("All", m), ("+4H EMA Bear", m & h4_bear), ("+4H EMA + LH/LL", m & h4_bear & lh_ll)]:
            r7 = simulate_eu_short(df1, fm, 2020)
            r2 = simulate_eu_short(df1, fm, 2025)
            p7 = r7["n"] >= 15 and r7["wr"] >= 60.0 and r7["pf"] > 1.05
            p2 = r2["n"] >= 5 and r2["wr"] >= 60.0 and r2["pf"] > 1.05
            v = "PASS BOTH" if (p7 and p2) else ("PASS 7Y" if p7 else ("PASS 2Y" if p2 else "FAIL"))
            s7 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR | DD %4.1fR" % (r7["n"], r7["wr"], r7["pf"], r7["net_r"], r7["dd"])
            s2 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR" % (r2["n"], r2["wr"], r2["pf"], r2["net_r"])
            print("%-44s | %-40s | %-30s | %s" % (f"{name} ({tag})", s7, s2, v))
            if v == "PASS BOTH":
                passers.append((f"{name} ({tag})", fm))

    if passers:
        combo = np.zeros(len(df1), dtype=bool)
        for _, fm in passers:
            combo |= fm
        r7 = simulate_eu_short(df1, combo, 2020)
        r2 = simulate_eu_short(df1, combo, 2025)
        print("-" * 130)
        s7 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR | DD %4.1fR" % (r7["n"], r7["wr"], r7["pf"], r7["net_r"], r7["dd"])
        s2 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR" % (r2["n"], r2["wr"], r2["pf"], r2["net_r"])
        print("%-44s | %-40s | %-30s | PASSING COMBO" % ("PASSING EUR/USD SELL COMBO", s7, s2))


if __name__ == "__main__":
    main()
