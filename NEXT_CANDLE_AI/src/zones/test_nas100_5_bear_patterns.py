"""Strictly-Causal 2020-2026 Backtest: 5 Mathematically Encoded Bearish Chart Patterns on NAS100 1H.

Patterns encoded (zero look-ahead, 2.0 pt spread+slippage, non-overlapping):
  1. Descending Triangle (flat support + lower highs -> breakdown)
  2. Bear Flag (strong >=2.5 ATR drop + tight <=50% upward/flat consolidation -> lower-line breakdown)
  3. Head & Shoulders (3 peaks LS-H-RS -> neckline breakdown)
  4. Double Top / M Pattern (classic & liquidity-sweep H2 > H1 -> neckline breakdown)
  5. Rising Wedge (higher highs + higher lows, converging slopes s_lo > 1.15 * s_hi > 0 -> lower-line breakdown)

Tested separately (All Trends, +4H Bear Trend, +Late-NY Short Block) AND in combination.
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

RAW_DIR = ROOT / "data" / "raw"
COST_PTS = 2.0


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    df1 = pd.read_pickle(RAW_DIR / "nas100_1h.pkl")
    df4 = pd.read_pickle(RAW_DIR / "nas100_4h.pkl")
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


def detect_all_5_bear_patterns(df1: pd.DataFrame) -> dict[str, np.ndarray]:
    n = len(df1)
    o = df1["open"].values.astype(float)
    h = df1["high"].values.astype(float)
    l = df1["low"].values.astype(float)
    c = df1["close"].values.astype(float)
    atr = atr14(df1)
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    red_50 = (c < o) & ((body / rng) >= 0.50)
    solid_red = (c < o) & ((body / rng) >= 0.55) & (((c - l) / rng) <= 0.30)

    m_desc = np.zeros(n, dtype=bool)
    m_flag = np.zeros(n, dtype=bool)
    m_hs = np.zeros(n, dtype=bool)
    m_m_all = np.zeros(n, dtype=bool)
    m_m_sweep = np.zeros(n, dtype=bool)
    m_wedge = np.zeros(n, dtype=bool)

    # --- Pattern 3: Head & Shoulders (strictly causal) ---
    hs_df = detect_head_and_shoulders(df1, HSConfig(swing_left=4, swing_right=4))
    if not hs_df.empty:
        for bi in hs_df["break_idx"].astype(int).values:
            if 0 <= bi < n:
                m_hs[bi] = True

    sh3: list[tuple[int, float]] = []
    sl3: list[tuple[int, float]] = []
    sh4: list[tuple[int, float]] = []
    pending_m: list[tuple[int, int, float, float, float, int, bool]] = []  # (h1,h2,p1,p2,neck,exp,swept)

    last_desc = -99
    last_flag = -99
    last_wedge = -99

    for i in range(25, n):
        a = atr[i]
        if not np.isfinite(a) or a <= 0:
            continue

        # Confirm 3L/3R swing at s3 = i - 3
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

        # Confirm 4L/4R swing high at s4 = i - 4 for Double Top (M)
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
                            pending_m.append((h1_i, s4, h1_p, float(hv4), neck, i + 36, bool(hv4 > h1_p)))
                            break
                sh4.append((s4, float(hv4)))
                if len(sh4) > 25:
                    sh4 = sh4[-25:]

        # --- Pattern 4: Double Top (M) Neckline Breakdown ---
        still_m = []
        for item in pending_m:
            h1_i, h2_i, p1, p2, neck, exp, swept = item
            if i > exp or h[i] > max(p1, p2) + 0.20 * a:
                continue
            if c[i] < neck - 0.05 * a and c[i - 1] >= neck - 0.05 * a and solid_red[i]:
                m_m_all[i] = True
                if swept:
                    m_m_sweep[i] = True
                continue
            still_m.append(item)
        pending_m = still_m

        # --- Pattern 1: Descending Triangle ---
        if (i - last_desc) >= 8 and red_50[i] and len(sh3) >= 2 and len(sl3) >= 2:
            h1_i, h1_p = sh3[-2]
            h2_i, h2_p = sh3[-1]
            l1_i, l1_p = sl3[-2]
            l2_i, l2_p = sl3[-1]
            span = i - min(h1_i, l1_i)
            if 12 <= span <= 72 and (i - h2_i) <= 24 and (i - l2_i) <= 24:
                sup = min(l1_p, l2_p)
                flat_sup = abs(l2_p - l1_p) <= 0.35 * a
                falling_highs = (h2_p < h1_p - 0.30 * a) and (h2_i > h1_i)
                height = h1_p - sup
                converging = (height >= 1.0 * a) and ((h2_p - sup) <= 0.72 * height)
                if flat_sup and falling_highs and converging:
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
            if 12 <= span <= 65 and (h2_i > h1_i) and (l2_i > l1_i) and (i - h2_i) <= 18 and (i - l2_i) <= 18:
                s_hi = (h2_p - h1_p) / (h2_i - h1_i)
                s_lo = (l2_p - l1_p) / (l2_i - l1_i)
                # Higher highs & higher lows, lower line steeper than upper line (converging!)
                if s_hi > 0 and s_lo > 0 and s_lo > s_hi * 1.15:
                    l_now = l2_p + s_lo * (i - l2_i)
                    l_prev = l2_p + s_lo * (i - 1 - l2_i)
                    h_at_l1 = h1_p + s_hi * (l1_i - h1_i)
                    h_now = h2_p + s_hi * (i - h2_i)
                    w_start_h = h_at_l1 - l1_p
                    w_now_h = h_now - l_now
                    if w_start_h >= 1.0 * a and 0.15 * a <= w_now_h <= 0.75 * w_start_h:
                        if c[i] < l_now - 0.05 * a and c[i - 1] >= l_prev - 0.05 * a:
                            m_wedge[i] = True
                            last_wedge = i

        # --- Pattern 2: Bear Flag ---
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
                # Pole must end near its low (downward impulse)
                if l[f_start] > pole_lo + 0.30 * pole_h and c[f_start] > pole_lo + 0.35 * pole_h:
                    continue
                fh = h[f_start:i]
                fl = l[f_start:i]
                flag_lo = float(np.min(fl))
                flag_hi = float(np.max(fh))
                # Tight bounce <= 50% of flagpole, doesn't drop far below pole_lo
                if flag_hi > pole_lo + 0.50 * pole_h or flag_lo < pole_lo - 0.25 * a:
                    continue
                xs = np.arange(len(fl), dtype=float)
                slope = float(np.polyfit(xs, fl, 1)[0])
                if slope < -0.05 * a:
                    continue
                pole_rng = float(np.mean(rng[p_start : f_start + 1]))
                flag_rng = float(np.mean(rng[f_start:i]))
                if flag_rng > 0.85 * pole_rng:
                    continue
                lower_bound = float(np.min(fl[-min(4, len(fl)):]))
                if c[i] < lower_bound - 0.05 * a and c[i - 1] >= lower_bound - 0.05 * a:
                    found_flag = True
                    break
            if found_flag:
                m_flag[i] = True
                last_flag = i

    return {
        "S1_DescTriangle": m_desc,
        "S2_BearFlag": m_flag,
        "S3_HeadShoulders": m_hs,
        "S4A_DoubleTop_All": m_m_all,
        "S4B_DoubleTop_Sweep": m_m_sweep,
        "S5_RisingWedge": m_wedge,
    }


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
        cost_r = COST_PTS / sl_dist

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
    # Late-NY short block mask (entry hour = bar hour + 1 not in 17..23 UTC)
    entry_hr = (df1.index + pd.Timedelta(hours=1)).hour
    no_late_ny = ~((entry_hr >= 17) & (entry_hr <= 23))

    pats = detect_all_5_bear_patterns(df1)

    tests: list[tuple[str, np.ndarray]] = []
    for name, m in pats.items():
        tests.append((f"{name} (All)", m))
        tests.append((f"{name} (+NoLateNY)", m & no_late_ny))
        tests.append((f"{name} (+4HBear+NoLateNY)", m & h4_bear & no_late_ny))

    all_5 = pats["S1_DescTriangle"] | pats["S2_BearFlag"] | pats["S3_HeadShoulders"] | pats["S4A_DoubleTop_All"] | pats["S5_RisingWedge"]
    tests.append(("ALL 5 BEAR COMBINED (All)", all_5))
    tests.append(("ALL 5 BEAR COMBINED (+NoLateNY)", all_5 & no_late_ny))

    ex = ExitSpec("SELL (0.60% SL / +0.42% BE / +1.50% TP / 72h)", 0.0060, 0.0042, 0.0150, 72)
    print(f"\n=== NAS100 5 Bearish Chart Patterns — {ex.name} ===")
    print("%-44s | %-40s | %-30s | Verdict" % ("Pattern", "2020-2026 (7Y)", "2025-2026 (2Y)"))
    print("-" * 130)
    for label, m in tests:
        r7 = simulate_short(df1, m, ex, 2020)
        r2 = simulate_short(df1, m, ex, 2025)
        p7 = r7["n"] >= 15 and r7["wr"] >= 60.0 and r7["pf"] > 1.05
        p2 = r2["n"] >= 5 and r2["wr"] >= 60.0 and r2["pf"] > 1.05
        v = "PASS BOTH" if (p7 and p2) else ("PASS 7Y" if p7 else ("PASS 2Y" if p2 else "FAIL"))
        s7 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR | DD %4.1fR" % (r7["n"], r7["wr"], r7["pf"], r7["net_r"], r7["dd"])
        s2 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR" % (r2["n"], r2["wr"], r2["pf"], r2["net_r"])
        print("%-44s | %-40s | %-30s | %s" % (label, s7, s2, v))


if __name__ == "__main__":
    main()
