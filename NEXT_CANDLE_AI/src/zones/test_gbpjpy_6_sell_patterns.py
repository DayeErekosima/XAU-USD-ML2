"""Strictly-Causal 2020-2026 Backtest: 6 GBP/JPY SELL Patterns + GBP/JPY Filters & Combination.

Patterns tested on GBP/JPY 1H (2020-2026 & 2025-2026, 3.5 pip = 0.035 JPY spread+slippage):
  1. Bear Flag (Priority 1)
  2. Double Top with Liquidity Sweep (Priority 1) + Classic M
  3. Descending Triangle (Priority 2)
  4. Head & Shoulders
  5. Rising Wedge
  6. Resistance Sweep & Rejection -> Next Candle Breaks Rejection Low (Priority 1)

Filters tested per pattern (all with Late-NY short pause 17:00-23:59 UTC):
  - No Late-NY (All Trends)
  - + 4H EMA20 < EMA50 (EMA alignment)
  - + 4H EMA20 < EMA50 + 1H LH/LL Bearish Structure
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR/NEXT_CANDLE_AI")
sys.path.insert(0, str(ROOT))
from src.zones.head_and_shoulders import HSConfig, detect_head_and_shoulders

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


def build_h4_bear(df1: pd.DataFrame, df4: pd.DataFrame) -> np.ndarray:
    c4 = df4["close"].astype(float)
    bear4 = (c4.ewm(span=20, adjust=False).mean() < c4.ewm(span=50, adjust=False).mean()).astype(float).shift(1)
    return bear4.reindex(df1.index, method="ffill").fillna(0.0).values > 0.5


def detect_gbpjpy_sells(df1: pd.DataFrame) -> tuple[dict[str, np.ndarray], np.ndarray]:
    n = len(df1)
    o = df1["open"].values.astype(float)
    h = df1["high"].values.astype(float)
    l = df1["low"].values.astype(float)
    c = df1["close"].values.astype(float)
    atr = atr14(df1)
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    uw = h - np.maximum(o, c)
    red_50 = (c < o) & ((body / rng) >= 0.50)
    solid_red = (c < o) & ((body / rng) >= 0.55) & (((c - l) / rng) <= 0.30)

    m_flag = np.zeros(n, dtype=bool)
    m_dt_sweep = np.zeros(n, dtype=bool)
    m_dt_all = np.zeros(n, dtype=bool)
    m_desc = np.zeros(n, dtype=bool)
    m_hs = np.zeros(n, dtype=bool)
    m_wedge = np.zeros(n, dtype=bool)
    m_sweep_rej = np.zeros(n, dtype=bool)
    lh_ll = np.zeros(n, dtype=bool)

    # Pattern 4: Head & Shoulders
    hs_df = detect_head_and_shoulders(df1, HSConfig(swing_left=4, swing_right=4))
    if not hs_df.empty:
        for bi in hs_df["break_idx"].astype(int).values:
            if 0 <= bi < n:
                m_hs[bi] = True

    sh3: list[tuple[int, float]] = []
    sl3: list[tuple[int, float]] = []
    sh4: list[tuple[int, float]] = []
    pending_m: list[tuple[int, int, float, float, float, int, bool]] = []

    last_desc = -99
    last_flag = -99
    last_wedge = -99
    pending_rej_low: tuple[int, float] | None = None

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

        # LH/LL bearish structure filter
        if len(sh3) >= 2 and len(sl3) >= 2:
            if sh3[-1][1] < sh3[-2][1] and sl3[-1][1] < sl3[-2][1]:
                lh_ll[i] = True

        # Confirm 4L/4R swing high for Double Top & Resistance Sweep
        s4 = i - 4
        if s4 >= 4:
            hv4 = h[s4]
            if hv4 >= np.max(h[s4 - 4 : s4]) and hv4 > np.max(h[s4 + 1 : s4 + 5]):
                for h1_i, h1_p in reversed(sh4):
                    gap = s4 - h1_i
                    if gap < 6:
                        continue
                    if gap > 72:
                        break
                    if abs(hv4 - h1_p) <= 0.50 * a:
                        neck = float(np.min(l[h1_i : s4 + 1]))
                        if (max(h1_p, hv4) - neck) >= 0.80 * a and float(np.max(h[h1_i : s4 + 1])) <= max(h1_p, hv4) + 0.20 * a:
                            swept = bool(hv4 > h1_p and c[s4] < h1_p)
                            pending_m.append((h1_i, s4, h1_p, float(hv4), neck, i + 36, swept))
                            break
                sh4.append((s4, float(hv4)))
                if len(sh4) > 25:
                    sh4 = sh4[-25:]

        # --- Pattern 6: Resistance Sweep & Rejection -> Next candle breaks rejection low ---
        if pending_rej_low is not None:
            rej_i, rej_lo = pending_rej_low
            if i == rej_i + 1 and c[i] < rej_lo and c[i] < o[i]:
                m_sweep_rej[i] = True
            pending_rej_low = None

        if sh4:
            for res_i, res_px in reversed(sh4):
                if (i - res_i) > 96:
                    break
                if h[i] > res_px + 0.05 * a and c[i] < res_px and (uw[i] / rng[i]) >= 0.40:
                    pending_rej_low = (i, float(l[i]))
                    break

        # --- Pattern 2: Double Top (Classic & Liquidity Sweep) ---
        still_m = []
        for item in pending_m:
            h1_i, h2_i, p1, p2, neck, exp, swept = item
            if i > exp or h[i] > max(p1, p2) + 0.20 * a:
                continue
            if c[i] < neck - 0.05 * a and c[i - 1] >= neck - 0.05 * a and solid_red[i]:
                m_dt_all[i] = True
                if swept:
                    m_dt_sweep[i] = True
                continue
            still_m.append(item)
        pending_m = still_m

        # --- Pattern 3: Descending Triangle ---
        if (i - last_desc) >= 8 and red_50[i] and len(sh3) >= 2 and len(sl3) >= 2:
            h1_i, h1_p = sh3[-2]
            h2_i, h2_p = sh3[-1]
            l1_i, l1_p = sl3[-2]
            l2_i, l2_p = sl3[-1]
            span = i - min(h1_i, l1_i)
            if 12 <= span <= 72 and (i - h2_i) <= 24 and (i - l2_i) <= 24:
                sup = min(l1_p, l2_p)
                if abs(l2_p - l1_p) <= 0.35 * a and h2_p < h1_p - 0.30 * a and h2_i > h1_i and (h1_p - sup) >= 1.0 * a and (h2_p - sup) <= 0.72 * (h1_p - sup):
                    if c[i] < sup - 0.05 * a and c[i - 1] >= sup - 0.05 * a:
                        m_desc[i] = True
                        last_desc = i

        # --- Pattern 5: Rising Wedge ---
        if (i - last_wedge) >= 8 and red_50[i] and len(sh3) >= 2 and len(sl3) >= 2:
            h1_i, h1_p = sh3[-2]
            h2_i, h2_p = sh3[-1]
            l1_i, l1_p = sl3[-2]
            l2_i, l2_p = sl3[-1]
            span = i - min(h1_i, l1_i)
            if 12 <= span <= 65 and h2_i > h1_i and l2_i > l1_i and (i - h2_i) <= 18 and (i - l2_i) <= 18:
                s_hi = (h2_p - h1_p) / (h2_i - h1_i)
                s_lo = (l2_p - l1_p) / (l2_i - l1_i)
                if s_hi > 0 and s_lo > 0 and s_lo > s_hi * 1.15:
                    l_now = l2_p + s_lo * (i - l2_i)
                    l_prev = l2_p + s_lo * (i - 1 - l2_i)
                    w_start_h = (h1_p + s_hi * (l1_i - h1_i)) - l1_p
                    w_now_h = (h2_p + s_hi * (i - h2_i)) - l_now
                    if w_start_h >= 1.0 * a and 0.15 * a <= w_now_h <= 0.75 * w_start_h:
                        if c[i] < l_now - 0.05 * a and c[i - 1] >= l_prev - 0.05 * a:
                            m_wedge[i] = True
                            last_wedge = i

        # --- Pattern 1: Bear Flag ---
        if (i - last_flag) >= 8 and red_50[i]:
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
                if l[f_start] > pole_lo + 0.30 * pole_h and c[f_start] > pole_lo + 0.35 * pole_h:
                    continue
                fh = h[f_start:i]
                fl = l[f_start:i]
                if float(np.max(fh)) > pole_lo + 0.50 * pole_h or float(np.min(fl)) < pole_lo - 0.25 * a:
                    continue
                xs = np.arange(len(fl), dtype=float)
                if float(np.polyfit(xs, fl, 1)[0]) < -0.05 * a:
                    continue
                if float(np.mean(rng[f_start:i])) > 0.85 * float(np.mean(rng[p_start : f_start + 1])):
                    continue
                lb = float(np.min(fl[-min(4, len(fl)):]))
                if c[i] < lb - 0.05 * a and c[i - 1] >= lb - 0.05 * a:
                    found_flag = True
                    break
            if found_flag:
                m_flag[i] = True
                last_flag = i

    return {
        "S1_BearFlag": m_flag,
        "S2A_DoubleTop_Sweep": m_dt_sweep,
        "S2B_DoubleTop_All": m_dt_all,
        "S3_DescTriangle": m_desc,
        "S4_HeadShoulders": m_hs,
        "S5_RisingWedge": m_wedge,
        "S6_ResSweep_Rejection": m_sweep_rej,
    }, lh_ll


@dataclass
class ExitSpec:
    name: str
    sl_pct: float
    tp1_pct: float
    tp2_pct: float
    max_hold: int


def simulate_short(df1: pd.DataFrame, mask: np.ndarray, ex: ExitSpec, start_year: int) -> dict:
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
        sl = entry + sl_dist
        tp1 = entry - entry * ex.tp1_pct
        tp2 = entry - entry * ex.tp2_pct
        cost_r = COST_JPY / sl_dist

        half_closed = False
        cur_sl = sl
        exit_idx = min(n - 1, entry_idx + ex.max_hold)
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
    df1, df4 = load_data()
    h4_bear = build_h4_bear(df1, df4)
    entry_hr = (df1.index + pd.Timedelta(hours=1)).hour
    no_late_ny = ~((entry_hr >= 17) & (entry_hr <= 23))
    pats, lh_ll = detect_gbpjpy_sells(df1)

    ex = ExitSpec("GJ SELL (0.45% SL / +0.315% BE / +1.125% TP / 72h)", 0.0045, 0.00315, 0.01125, 72)
    print(f"\n=== GBP/JPY 6 SELL Patterns — {ex.name} ===")
    print("%-46s | %-40s | %-30s | Verdict" % ("Pattern", "2020-2026 (7Y)", "2025-2026 (2Y)"))
    print("-" * 132)

    passers: list[tuple[str, np.ndarray]] = []
    for name, m in pats.items():
        for tag, fm in [
            ("NoLateNY", m & no_late_ny),
            ("+4H EMA Bear", m & h4_bear & no_late_ny),
            ("+4H EMA + LH/LL", m & h4_bear & lh_ll & no_late_ny),
        ]:
            r7 = simulate_short(df1, fm, ex, 2020)
            r2 = simulate_short(df1, fm, ex, 2025)
            p7 = r7["n"] >= 15 and r7["wr"] >= 60.0 and r7["pf"] > 1.05
            p2 = r2["n"] >= 5 and r2["wr"] >= 60.0 and r2["pf"] > 1.05
            v = "PASS BOTH" if (p7 and p2) else ("PASS 7Y" if p7 else ("PASS 2Y" if p2 else "FAIL"))
            s7 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR | DD %4.1fR" % (r7["n"], r7["wr"], r7["pf"], r7["net_r"], r7["dd"])
            s2 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR" % (r2["n"], r2["wr"], r2["pf"], r2["net_r"])
            print("%-46s | %-40s | %-30s | %s" % (f"{name} ({tag})", s7, s2, v))
            if v == "PASS BOTH":
                passers.append((f"{name} ({tag})", fm))

    all_6 = pats["S1_BearFlag"] | pats["S2B_DoubleTop_All"] | pats["S3_DescTriangle"] | pats["S4_HeadShoulders"] | pats["S5_RisingWedge"] | pats["S6_ResSweep_Rejection"]
    print("-" * 132)
    for label, cm in [("ALL 6 SELLs COMBINED (NoLateNY)", all_6 & no_late_ny), ("ALL 6 SELLs COMBINED (+4H EMA Bear)", all_6 & h4_bear & no_late_ny)]:
        r7 = simulate_short(df1, cm, ex, 2020)
        r2 = simulate_short(df1, cm, ex, 2025)
        s7 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR | DD %4.1fR" % (r7["n"], r7["wr"], r7["pf"], r7["net_r"], r7["dd"])
        s2 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR" % (r2["n"], r2["wr"], r2["pf"], r2["net_r"])
        print("%-46s | %-40s | %-30s" % (label, s7, s2))

    if passers:
        combo = np.zeros(len(df1), dtype=bool)
        for _, fm in passers:
            combo |= fm
        r7 = simulate_short(df1, combo, ex, 2020)
        r2 = simulate_short(df1, combo, ex, 2025)
        s7 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR | DD %4.1fR" % (r7["n"], r7["wr"], r7["pf"], r7["net_r"], r7["dd"])
        s2 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR" % (r2["n"], r2["wr"], r2["pf"], r2["net_r"])
        print("%-46s | %-40s | %-30s | PASSING COMBO" % ("PASSING SELL RULES ONLY COMBO", s7, s2))


if __name__ == "__main__":
    main()
