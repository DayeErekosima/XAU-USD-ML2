"""Strictly-Causal 2020-2026 Backtest: 6 GBP/JPY BUY Patterns + GBP/JPY Filters & Combination.

Patterns tested on GBP/JPY 1H (2020-2026 & 2025-2026, 3.5 pip = 0.035 JPY spread+slippage):
  1. Bull Flag (Priority 1)
  2. Double Bottom with Liquidity Sweep (Priority 1) + Classic W
  3. Ascending Triangle (Priority 2)
  4. Inverse Head & Shoulders
  5. Falling Wedge
  6. Support Sweep & Reclaim -> Next Candle Breaks Rejection High (Priority 1)

Filters tested per pattern:
  - All Trends
  - + 4H EMA20 > EMA50 (EMA alignment)
  - + 4H EMA20 > EMA50 + 1H HH/HL Bullish Structure
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR/NEXT_CANDLE_AI")
sys.path.insert(0, str(ROOT))
from src.zones.inverse_head_and_shoulders import IHSConfig, detect_inverse_head_and_shoulders

GJ_DIR = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR/gbpjpy-predictor/data")
COST_JPY = 0.035  # 3.5 pips realistic GBP/JPY spread + slippage round-trip


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    df1 = pd.read_pickle(GJ_DIR / "gbpjpy_1h.pkl")
    df4 = pd.read_pickle(GJ_DIR / "gbpjpy_4h.pkl")
    for df in (df1, df4):
        df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    return df1.sort_index(), df4.sort_index()


def atr14(df: pd.DataFrame) -> np.ndarray:
    h, l, c = df["high"].values.astype(float), df["low"].values.astype(float), df["close"].values.astype(float)
    pc = np.roll(c, 1); pc[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values


def build_h4_bull(df1: pd.DataFrame, df4: pd.DataFrame) -> np.ndarray:
    c4 = df4["close"].astype(float)
    bull4 = (c4.ewm(span=20, adjust=False).mean() > c4.ewm(span=50, adjust=False).mean()).astype(float).shift(1)
    return bull4.reindex(df1.index, method="ffill").fillna(0.0).values > 0.5


def detect_gbpjpy_buys(df1: pd.DataFrame) -> tuple[dict[str, np.ndarray], np.ndarray]:
    n = len(df1)
    o = df1["open"].values.astype(float)
    h = df1["high"].values.astype(float)
    l = df1["low"].values.astype(float)
    c = df1["close"].values.astype(float)
    atr = atr14(df1)
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    lw = np.minimum(o, c) - l
    green_50 = (c > o) & ((body / rng) >= 0.50)
    solid_green = (c > o) & ((body / rng) >= 0.55) & (((h - c) / rng) <= 0.30)

    m_flag = np.zeros(n, dtype=bool)
    m_db_sweep = np.zeros(n, dtype=bool)
    m_db_all = np.zeros(n, dtype=bool)
    m_asc = np.zeros(n, dtype=bool)
    m_ihs = np.zeros(n, dtype=bool)
    m_wedge = np.zeros(n, dtype=bool)
    m_sweep_reclaim = np.zeros(n, dtype=bool)
    hh_hl = np.zeros(n, dtype=bool)

    # Pattern 4: Inverse H&S
    ihs_df = detect_inverse_head_and_shoulders(df1, IHSConfig(swing_left=4, swing_right=4, max_breakout_wait=48))
    if not ihs_df.empty:
        for bi in ihs_df["break_idx"].astype(int).values:
            if 0 <= bi < n:
                m_ihs[bi] = True

    sh3: list[tuple[int, float]] = []
    sl3: list[tuple[int, float]] = []
    sl4: list[tuple[int, float]] = []
    pending_w: list[tuple[int, int, float, float, float, int, bool]] = []

    last_asc = -99
    last_flag = -99
    last_wedge = -99
    pending_rej_high: tuple[int, float] | None = None  # (bar_idx, rejection_high) for Pattern 6

    for i in range(25, n):
        a = atr[i]
        if not np.isfinite(a) or a <= 0:
            continue

        # Confirm 3L/3R swings
        s3 = i - 3
        if s3 >= 3:
            hv = h[s3]
            if hv >= np.max(h[s3 - 3 : s3]) and hv > np.max(h[s3 + 1 : s3 + 4]):
                sh3.append((s3, float(hv)))
                if len(sh3) > 25:
                    sh3 = sh3[-25:]
            lv = l[s3]
            if lv <= np.min(l[s3 - 3 : s3]) and lv < np.min(l[s3 + 1 : s3 + 4]):
                sl3.append((s3, float(lv)))
                if len(sl3) > 25:
                    sl3 = sl3[-25:]

        # HH/HL bullish structure filter
        if len(sh3) >= 2 and len(sl3) >= 2:
            if sh3[-1][1] > sh3[-2][1] and sl3[-1][1] > sl3[-2][1]:
                hh_hl[i] = True

        # Confirm 4L/4R swing low for Double Bottom & Support Sweep
        s4 = i - 4
        if s4 >= 4:
            lv4 = l[s4]
            if lv4 <= np.min(l[s4 - 4 : s4]) and lv4 < np.min(l[s4 + 1 : s4 + 5]):
                for l1_i, l1_p in reversed(sl4):
                    gap = s4 - l1_i
                    if gap < 6:
                        continue
                    if gap > 72:
                        break
                    if abs(lv4 - l1_p) <= 0.50 * a:
                        neck = float(np.max(h[l1_i : s4 + 1]))
                        if (neck - min(l1_p, lv4)) >= 0.80 * a and float(np.min(l[l1_i : s4 + 1])) >= min(l1_p, lv4) - 0.20 * a:
                            # Swept if lv4 < l1_p and closed back above l1_p
                            swept = bool(lv4 < l1_p and c[s4] > l1_p)
                            pending_w.append((l1_i, s4, l1_p, float(lv4), neck, i + 36, swept))
                            break
                sl4.append((s4, float(lv4)))
                if len(sl4) > 25:
                    sl4 = sl4[-25:]

        # --- Pattern 6: Support Sweep & Reclaim -> Next candle breaks rejection high ---
        if pending_rej_high is not None:
            rej_i, rej_hi = pending_rej_high
            if i == rej_i + 1 and c[i] > rej_hi and c[i] > o[i]:
                m_sweep_reclaim[i] = True
            pending_rej_high = None

        if sl4:
            # Check if current candle sweeps an established prior 4L/4R support low and closes back above it
            for sup_i, sup_px in reversed(sl4):
                if (i - sup_i) > 96:
                    break
                if l[i] < sup_px - 0.05 * a and c[i] > sup_px and (lw[i] / rng[i]) >= 0.40:
                    pending_rej_high = (i, float(h[i]))
                    break

        # --- Pattern 2: Double Bottom (Classic & Liquidity Sweep) ---
        still_w = []
        for item in pending_w:
            l1_i, l2_i, p1, p2, neck, exp, swept = item
            if i > exp or l[i] < min(p1, p2) - 0.20 * a:
                continue
            if c[i] > neck + 0.05 * a and c[i - 1] <= neck + 0.05 * a and solid_green[i]:
                m_db_all[i] = True
                if swept:
                    m_db_sweep[i] = True
                continue
            still_w.append(item)
        pending_w = still_w

        # --- Pattern 3: Ascending Triangle ---
        if (i - last_asc) >= 8 and green_50[i] and len(sh3) >= 2 and len(sl3) >= 2:
            h1_i, h1_p = sh3[-2]
            h2_i, h2_p = sh3[-1]
            l1_i, l1_p = sl3[-2]
            l2_i, l2_p = sl3[-1]
            span = i - min(h1_i, l1_i)
            if 12 <= span <= 72 and (i - h2_i) <= 24 and (i - l2_i) <= 24:
                res = max(h1_p, h2_p)
                if abs(h2_p - h1_p) <= 0.35 * a and l2_p > l1_p + 0.30 * a and l2_i > l1_i and (res - l1_p) >= 1.0 * a and (res - l2_p) <= 0.72 * (res - l1_p):
                    if c[i] > res + 0.05 * a and c[i - 1] <= res + 0.05 * a:
                        m_asc[i] = True
                        last_asc = i

        # --- Pattern 5: Falling Wedge ---
        if (i - last_wedge) >= 8 and green_50[i] and len(sh3) >= 2 and len(sl3) >= 2:
            h1_i, h1_p = sh3[-2]
            h2_i, h2_p = sh3[-1]
            l1_i, l1_p = sl3[-2]
            l2_i, l2_p = sl3[-1]
            span = i - min(h1_i, l1_i)
            if 12 <= span <= 65 and h2_i > h1_i and l2_i > l1_i and (i - h2_i) <= 18 and (i - l2_i) <= 18:
                s_hi = (h2_p - h1_p) / (h2_i - h1_i)
                s_lo = (l2_p - l1_p) / (l2_i - l1_i)
                if s_hi < 0 and s_lo < 0 and s_hi < s_lo * 1.15:
                    u_now = h2_p + s_hi * (i - h2_i)
                    u_prev = h2_p + s_hi * (i - 1 - h2_i)
                    w_start_h = h1_p - (l1_p + s_lo * (h1_i - l1_i))
                    w_now_h = u_now - (l2_p + s_lo * (i - l2_i))
                    if w_start_h >= 1.0 * a and 0.15 * a <= w_now_h <= 0.75 * w_start_h:
                        if c[i] > u_now + 0.05 * a and c[i - 1] <= u_prev + 0.05 * a:
                            m_wedge[i] = True
                            last_wedge = i

        # --- Pattern 1: Bull Flag ---
        if (i - last_flag) >= 8 and green_50[i]:
            found_flag = False
            for flen in (5, 7, 10, 14):
                f_start = i - flen
                if f_start < 12:
                    continue
                p_start = max(0, f_start - 7)
                pole_lo = float(np.min(l[p_start : f_start + 1]))
                pole_hi = float(np.max(h[p_start : f_start + 1]))
                pole_h = pole_hi - pole_lo
                if pole_h < 2.5 * a:
                    continue
                if h[f_start] < pole_lo + 0.70 * pole_h and c[f_start] < pole_lo + 0.65 * pole_h:
                    continue
                fh = h[f_start:i]
                fl = l[f_start:i]
                if float(np.min(fl)) < pole_hi - 0.50 * pole_h or float(np.max(fh)) > pole_hi + 0.25 * a:
                    continue
                xs = np.arange(len(fh), dtype=float)
                if float(np.polyfit(xs, fh, 1)[0]) > 0.05 * a:
                    continue
                if float(np.mean(rng[f_start:i])) > 0.85 * float(np.mean(rng[p_start : f_start + 1])):
                    continue
                ub = float(np.max(fh[-min(4, len(fh)):]))
                if c[i] > ub + 0.05 * a and c[i - 1] <= ub + 0.05 * a:
                    found_flag = True
                    break
            if found_flag:
                m_flag[i] = True
                last_flag = i

    return {
        "B1_BullFlag": m_flag,
        "B2A_DoubleBottom_Sweep": m_db_sweep,
        "B2B_DoubleBottom_All": m_db_all,
        "B3_AscTriangle": m_asc,
        "B4_InvHS": m_ihs,
        "B5_FallingWedge": m_wedge,
        "B6_SupportSweep_Reclaim": m_sweep_reclaim,
    }, hh_hl


@dataclass
class ExitSpec:
    name: str
    sl_pct: float
    tp1_pct: float
    tp2_pct: float
    max_hold: int


def simulate(df1: pd.DataFrame, mask: np.ndarray, ex: ExitSpec, start_year: int) -> dict:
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
        sl_dist = entry * ex.sl_pct
        if sl_dist <= 0:
            continue
        sl = entry - sl_dist
        tp1 = entry + entry * ex.tp1_pct
        tp2 = entry + entry * ex.tp2_pct
        cost_r = COST_JPY / sl_dist

        half_closed = False
        cur_sl = sl
        exit_idx = min(n - 1, entry_idx + ex.max_hold)
        pnl_r = 0.0

        for j in range(entry_idx, exit_idx + 1):
            if l[j] <= cur_sl:
                pnl_r = (0.5 * ((tp1 - entry) / sl_dist) if half_closed else -1.0) - cost_r
                exit_idx = j
                break
            if not half_closed and h[j] >= tp1:
                half_closed = True
                cur_sl = entry
            if h[j] >= tp2:
                pnl_r = 0.5 * ((tp1 - entry) / sl_dist) + 0.5 * ((tp2 - entry) / sl_dist) - cost_r
                exit_idx = j
                break
        else:
            rem_r = (c[exit_idx] - entry) / sl_dist
            pnl_r = (0.5 * ((tp1 - entry) / sl_dist) + 0.5 * rem_r if half_closed else rem_r) - cost_r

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
    df1, df4 = load_data()
    print(f"Loaded GBP/JPY 1H: {df1.index[0]} -> {df1.index[-1]} ({len(df1)} bars)")
    h4_bull = build_h4_bull(df1, df4)
    pats, hh_hl = detect_gbpjpy_buys(df1)

    ex = ExitSpec("GJ BUY (0.45% SL / +0.315% BE / +0.90% TP / 48h)", 0.0045, 0.00315, 0.0090, 48)
    print(f"\n=== GBP/JPY 6 BUY Patterns — {ex.name} ===")
    print("%-44s | %-40s | %-30s | Verdict" % ("Pattern", "2020-2026 (7Y)", "2025-2026 (2Y)"))
    print("-" * 130)

    passers: list[tuple[str, np.ndarray]] = []
    for name, m in pats.items():
        for tag, fm in [("All", m), ("+4H EMA Bull", m & h4_bull), ("+4H EMA + HH/HL", m & h4_bull & hh_hl)]:
            r7 = simulate(df1, fm, ex, 2020)
            r2 = simulate(df1, fm, ex, 2025)
            p7 = r7["n"] >= 15 and r7["wr"] >= 60.0 and r7["pf"] > 1.05
            p2 = r2["n"] >= 5 and r2["wr"] >= 60.0 and r2["pf"] > 1.05
            v = "PASS BOTH" if (p7 and p2) else ("PASS 7Y" if p7 else ("PASS 2Y" if p2 else "FAIL"))
            s7 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR | DD %4.1fR" % (r7["n"], r7["wr"], r7["pf"], r7["net_r"], r7["dd"])
            s2 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR" % (r2["n"], r2["wr"], r2["pf"], r2["net_r"])
            print("%-44s | %-40s | %-30s | %s" % (f"{name} ({tag})", s7, s2, v))
            if v == "PASS BOTH":
                passers.append((f"{name} ({tag})", fm))

    all_6 = pats["B1_BullFlag"] | pats["B2B_DoubleBottom_All"] | pats["B3_AscTriangle"] | pats["B4_InvHS"] | pats["B5_FallingWedge"] | pats["B6_SupportSweep_Reclaim"]
    for label, cm in [("ALL 6 BUYs COMBINED (All)", all_6), ("ALL 6 BUYs COMBINED (+4H EMA Bull)", all_6 & h4_bull)]:
        r7 = simulate(df1, cm, ex, 2020)
        r2 = simulate(df1, cm, ex, 2025)
        s7 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR | DD %4.1fR" % (r7["n"], r7["wr"], r7["pf"], r7["net_r"], r7["dd"])
        s2 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR" % (r2["n"], r2["wr"], r2["pf"], r2["net_r"])
        print("-" * 130)
        print("%-44s | %-40s | %-30s" % (label, s7, s2))

    if passers:
        combo = np.zeros(len(df1), dtype=bool)
        for _, fm in passers:
            combo |= fm
        r7 = simulate(df1, combo, ex, 2020)
        r2 = simulate(df1, combo, ex, 2025)
        s7 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR | DD %4.1fR" % (r7["n"], r7["wr"], r7["pf"], r7["net_r"], r7["dd"])
        s2 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR" % (r2["n"], r2["wr"], r2["pf"], r2["net_r"])
        print("%-44s | %-40s | %-30s | PASSING COMBO" % ("PASSING RULES ONLY COMBO", s7, s2))


if __name__ == "__main__":
    main()
