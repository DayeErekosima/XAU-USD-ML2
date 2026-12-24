"""16-Year (2010-2026) Strictly Causal Test of H4 Resistance Zone Rejection Rules #12, #14, #15 on Gold (1H).

Rules (SELL only, zero ML, $0.35 spread + $0.15/side slip):
  - R12 (First-Touch Rejection): First visit to a fresh Active H4 Resistance zone after confirmation, bearish close.
  - R14 (Wick Rejection):        Candle wick penetrates Active H4 Resistance zone (high >= zone_low),
                                 closes back below zone_low with upper_wick / range >= 0.40.
  - R15 (Body Rejection):        Candle body enters Active H4 Resistance zone (open >= zone_low),
                                 closes decisively below zone_low (solid red body >= 55% range, bottom 25% close).
Tests each rule separately + combinations, evaluated against strict >= 60% Win Rate bar!
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATASETS_DIR
from src.zones.test_8_sell_setups import build_h4_schedule, compute_1h_indicators


def main() -> None:
    raw = DATASETS_DIR.parent / "raw"
    df4 = pd.read_pickle(raw / "xauusd_4h.pkl").sort_index()
    df1 = pd.read_pickle(raw / "xauusd_1h.pkl").sort_index()
    ind = compute_1h_indicators(df1, df4)
    sched_times, sched_zones, sched_atrs = build_h4_schedule(df4, df1.index[0], step_h4=18)

    o, h, l, c, ts = ind["o"], ind["h"], ind["l"], ind["c"], ind["ts"]
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    upper_wick = h - np.maximum(o, c)

    # Precompute masks for R12, R14, R15 on every 1H bar (strictly causal!)
    m_r12 = np.zeros(len(df1), dtype=bool)
    m_r14 = np.zeros(len(df1), dtype=bool)
    m_r15 = np.zeros(len(df1), dtype=bool)
    m_r12_r14 = np.zeros(len(df1), dtype=bool)
    m_r12_r15 = np.zeros(len(df1), dtype=bool)
    m_r14_or_r15 = np.zeros(len(df1), dtype=bool)
    m_r12_and_either = np.zeros(len(df1), dtype=bool)

    touched_zones: set[tuple[str, float]] = set()  # track fresh zones already visited
    s_ptr = 0

    for i in range(50, len(df1) - 2):
        t_cur = ts[i]
        while s_ptr + 1 < len(sched_times) and sched_times[s_ptr + 1] <= t_cur:
            s_ptr += 1
        if sched_times[s_ptr] > t_cur:
            continue
        zdf, atr4 = sched_zones[s_ptr], sched_atrs[s_ptr]
        if zdf.empty or not np.isfinite(atr4):
            continue

        for _, z in zdf.iterrows():
            if z["zone_type"] != "resistance" or z["status"] != "active":
                continue
            z_lo, z_hi = float(z["zone_low"]), float(z["zone_high"])
            # Check if bar i touches this resistance zone
            if not (h[i] >= z_lo and l[i] <= z_hi):
                continue

            # Identify zone uniquely by its first_detected timestamp + rounded zone_low
            z_key = (str(z["first_detected"]), round(z_lo, 0))
            is_first_touch = z_key not in touched_zones
            touched_zones.add(z_key)

            is_bear = c[i] < o[i] and c[i] < z_hi
            is_r12 = is_first_touch and is_bear
            is_r14 = (h[i] >= z_lo) and (c[i] < z_lo) and ((upper_wick[i] / rng[i]) >= 0.40)
            is_r15 = (o[i] >= z_lo) and (c[i] < z_lo) and (c[i] < o[i]) and ((body[i] / rng[i]) >= 0.55) and (((c[i] - l[i]) / rng[i]) <= 0.25)

            if is_r12: m_r12[i] = True
            if is_r14: m_r14[i] = True
            if is_r15: m_r15[i] = True
            if is_r12 and is_r14: m_r12_r14[i] = True
            if is_r12 and is_r15: m_r12_r15[i] = True
            if is_r14 or is_r15: m_r14_or_r15[i] = True
            if is_r12 and (is_r14 or is_r15): m_r12_and_either[i] = True

    def sim(sig: np.ndarray, sl_pct=0.60, partial_r=1.0, tp_rr=2.5, max_hold=72) -> pd.DataFrame:
        ho, slip = 0.175, 0.15
        rows = []
        i, n = 50, len(df1) - 2
        while i < n:
            if not sig[i]:
                i += 1
                continue
            entry = o[i + 1] - ho - slip
            sd = entry * (sl_pct / 100.0)
            sl, tp, p_px = entry + sd, entry - tp_rr * sd, entry - partial_r * sd
            p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
            ej = min(n, i + 1 + max_hold)
            ep = None
            for j in range(i + 1, ej + 1):
                if (h[j] + ho) >= cur_sl:
                    ep = cur_sl + slip; ej = j; break
                if (l[j] + ho) <= tp:
                    ep = tp; ej = j; break
                if not p_done and (l[j] + ho) <= p_px:
                    real_r += 0.5 * partial_r; rem = 0.5; p_done = True; cur_sl = entry - 0.20
            if ep is None:
                ep = c[ej] + ho + slip
            rows.append({"year": int(ts[i].year), "r": real_r + rem * ((entry - ep) / sd)})
            i = ej + 1
        return pd.DataFrame(rows)

    def fmt(g: pd.DataFrame) -> str:
        if g.empty:
            return "n=  0"
        wr = (g["r"] > 0).mean() * 100
        gp, gl = g[g["r"] > 0]["r"].sum(), -g[g["r"] <= 0]["r"].sum()
        pf = gp / gl if gl > 0 else 99.0
        eq = g["r"].cumsum().values
        dd = np.max(np.maximum.accumulate(np.insert(eq, 0, 0)) - np.insert(eq, 0, 0))
        tag = " [PASS >=60%]" if wr >= 60.0 and pf >= 1.10 else ""
        return f"n={len(g):3d} WR={wr:5.1f}% PF={pf:4.2f} Net={g['r'].sum():+6.1f}R DD={dd:4.1f}R{tag}"

    combos = [
        ("1. R12 ONLY: First-Touch Rejection",                  m_r12),
        ("2. R14 ONLY: Wick Rejection (upper wick >= 40%)",     m_r14),
        ("3. R15 ONLY: Body Rejection (body in, close below)",  m_r15),
        ("4. R12 + R14: First-Touch + Wick Rejection",          m_r12_r14),
        ("5. R12 + R15: First-Touch + Body Rejection",          m_r12_r15),
        ("6. R14 OR R15: Either Wick or Body Rejection",        m_r14_or_r15),
        ("7. R12 + (R14 OR R15): First-Touch + Wick/Body Rej",  m_r12_and_either),
    ]

    for risk_lbl, pr, trr in [
        ("STANDARD: SL 0.60% | 50% Partial @ +1.0R + BE | TP 2.5R", 1.0, 2.5),
        ("HIGH-WR : SL 0.60% | 50% Partial @ +0.70R + BE | TP 2.0R", 0.70, 2.0),
    ]:
        print(f"=== {risk_lbl} ===\n")
        for lbl, sig in combos:
            tdf = sim(sig, sl_pct=0.60, partial_r=pr, tp_rr=trr)
            g_pre = tdf[tdf["year"] <= 2024] if not tdf.empty else tdf
            g_25 = tdf[tdf["year"] >= 2025] if not tdf.empty else tdf
            print(f"  {lbl:52s}")
            print(f"    Pre-25: {fmt(g_pre)} | 25-26: {fmt(g_25)} | ALL 16Y: {fmt(tdf)}")
        print()


if __name__ == "__main__":
    main()
