"""Strictly-Causal 2020-2026 Backtest: 6 EUR/USD Mean-Reversion SELL Rules + Combination.

Tests all 6 mean-reversion SELL setups on EUR/USD 1H (2020-2026 & 2025-2026, 1.2 pip cost):
  MR1: Failed Upside Breakout (sweep above 1H swing high -> close back below -> break rejection low)
  MR2: Upper Bollinger Band (20,2) Rejection (close outside -> close back inside + RSI>=65)
  MR3: Double Top with Bearish Confirmation (3L/3R double top -> close below neckline)
  MR4: Bearish RSI(14) Divergence (higher price high + lower RSI high -> break nearby low)
  MR5: Bearish Engulfing at Overextended Level (>= +1.5 SD above 20 SMA or prior swing high)
  MR6: Overextension (> +2.0 SD above 20 SMA) + Bearish Structure Break -> Return to 20 SMA

Tested under TWO realistic mean-reversion exits:
  A) Dynamic Mean-Reversion Exit: SL = max(swing/candle extreme + 0.10*ATR, 0.20%), TP = 1H 20-SMA (with 50% @ halfway + BE), 24h cap
  B) Fixed Fast MR Exit: SL = 0.25%, 50% @ +0.15% (+0.60R) + BE, TP = +0.35% (+1.40R), 24h cap
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

EU_DIR = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR/eurusd-predictor/data")
COST_EU = 0.00012  # 1.2 pips round-trip


def load_eu() -> tuple[pd.DataFrame, pd.DataFrame]:
    df1 = pd.read_pickle(EU_DIR / "eurusd_1h.pkl")
    df4 = pd.read_pickle(EU_DIR / "eurusd_4h.pkl")
    for df in (df1, df4):
        df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    df1 = df1[df1.index >= "2019-06-01"].sort_index()
    df4 = df4[df4.index >= "2019-01-01"].sort_index()
    return df1, df4


def indicators(df: pd.DataFrame) -> dict[str, np.ndarray]:
    o = df["open"].values.astype(float)
    h = df["high"].values.astype(float)
    l = df["low"].values.astype(float)
    c = df["close"].values.astype(float)
    pc = np.roll(c, 1); pc[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values

    cs = pd.Series(c)
    sma20 = cs.rolling(20).mean().values
    std20 = cs.rolling(20).std(ddof=0).values
    bb_up = sma20 + 2.0 * std20

    delta = cs.diff()
    up = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    dn = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = up / dn.replace(0.0, np.nan)
    rsi = (100.0 - 100.0 / (1.0 + rs)).fillna(50.0).values
    return {"o": o, "h": h, "l": l, "c": c, "atr": atr, "sma20": sma20, "std20": std20, "bb_up": bb_up, "rsi": rsi}


def build_h4_bear(df1: pd.DataFrame, df4: pd.DataFrame) -> np.ndarray:
    c4 = df4["close"].astype(float)
    bear4 = (c4.ewm(span=20, adjust=False).mean() < c4.ewm(span=50, adjust=False).mean()).astype(float).shift(1)
    return bear4.reindex(df1.index, method="ffill").fillna(0.0).values > 0.5


def detect_mr_sells(df1: pd.DataFrame, ind: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    atr, sma20, std20, bb_up, rsi = ind["atr"], ind["sma20"], ind["std20"], ind["bb_up"], ind["rsi"]
    po, pc = np.roll(o, 1), np.roll(c, 1)
    rng = np.maximum(h - l, 1e-6)
    n = len(df1)

    m1 = np.zeros(n, dtype=bool)
    m2 = np.zeros(n, dtype=bool)
    m3 = np.zeros(n, dtype=bool)
    m4 = np.zeros(n, dtype=bool)
    m5 = np.zeros(n, dtype=bool)
    m6 = np.zeros(n, dtype=bool)

    sh3: list[tuple[int, float, float]] = []  # (idx, price, rsi_at_idx)
    sl3: list[tuple[int, float]] = []
    sh4: list[tuple[int, float]] = []

    pending_mr1_low: tuple[int, float] | None = None
    pending_dt: list[tuple[int, int, float, float, float, int]] = []
    pending_div_exp = -1
    pending_div_low = 0.0

    for i in range(30, n):
        a = atr[i]
        if not np.isfinite(a) or a <= 0 or not np.isfinite(sma20[i]) or not np.isfinite(std20[i]) or std20[i] <= 0:
            continue

        # Confirm 3L/3R swings
        s3 = i - 3
        if s3 >= 3:
            hv3 = h[s3]
            if hv3 >= np.max(h[s3 - 3 : s3]) and hv3 > np.max(h[s3 + 1 : s3 + 4]):
                # Check MR3 Double Top & MR4 Bearish RSI Divergence against previous 3L/3R swing high
                if sh3:
                    p_idx, p_px, p_rsi = sh3[-1]
                    gap = s3 - p_idx
                    if 5 <= gap <= 48:
                        # MR3: Double Top
                        if abs(hv3 - p_px) <= 0.40 * a:
                            neck = float(np.min(l[p_idx : s3 + 1]))
                            if (max(p_px, hv3) - neck) >= 0.70 * a:
                                pending_dt.append((p_idx, s3, p_px, float(hv3), neck, i + 24))
                        # MR4: Bearish RSI Divergence (higher price high, lower RSI high, RSI was >= 60)
                        if hv3 > p_px + 0.05 * a and rsi[s3] < p_rsi - 2.0 and p_rsi >= 60.0:
                            pending_div_exp = i + 12
                            pending_div_low = float(np.min(l[s3 : i + 1]))
                sh3.append((s3, float(hv3), float(rsi[s3])))
                if len(sh3) > 25:
                    sh3 = sh3[-25:]
            lv3 = l[s3]
            if lv3 <= np.min(l[s3 - 3 : s3]) and lv3 < np.min(l[s3 + 1 : s3 + 4]):
                sl3.append((s3, float(lv3)))
                if len(sl3) > 25:
                    sl3 = sl3[-25:]

        # Confirm 4L/4R swing highs for MR1 Failed Upside Breakout
        s4 = i - 4
        if s4 >= 4:
            hv4 = h[s4]
            if hv4 >= np.max(h[s4 - 4 : s4]) and hv4 > np.max(h[s4 + 1 : s4 + 5]):
                sh4.append((s4, float(hv4)))
                if len(sh4) > 25:
                    sh4 = sh4[-25:]

        # --- MR1: Failed Upside Breakout -> Next bar breaks rejection low ---
        if pending_mr1_low is not None:
            rej_i, rej_lo = pending_mr1_low
            if i == rej_i + 1 and c[i] < rej_lo and c[i] < o[i]:
                m1[i] = True
            pending_mr1_low = None

        if sh4 and c[i] < o[i]:
            for r_i, r_px in reversed(sh4):
                if (i - r_i) > 72:
                    break
                # Either current bar swept above resistance and closed back below, OR prev bar closed above and current closed back below
                swept_now = (h[i] > r_px + 0.03 * a) and (c[i] < r_px)
                failed_prev = (c[i - 1] > r_px) and (c[i] < r_px)
                if swept_now or failed_prev:
                    pending_mr1_low = (i, float(l[i]))
                    break

        # --- MR2: Upper Bollinger Band (20,2) Rejection + RSI >= 65 ---
        if c[i - 1] > bb_up[i - 1] and c[i] < bb_up[i] and c[i] < o[i]:
            if rsi[i - 1] >= 65.0 and rsi[i] < rsi[i - 1]:
                m2[i] = True

        # --- MR3: Double Top Neckline Break ---
        still_dt = []
        for item in pending_dt:
            p1_i, p2_i, p1, p2, neck, exp = item
            if i > exp or h[i] > max(p1, p2) + 0.20 * a:
                continue
            if c[i] < neck and c[i - 1] >= neck and c[i] < o[i]:
                m3[i] = True
                continue
            still_dt.append(item)
        pending_dt = still_dt

        # --- MR4: Bearish RSI Divergence -> Break nearby higher low ---
        if i <= pending_div_exp:
            if c[i] < pending_div_low and c[i] < o[i]:
                m4[i] = True
                pending_div_exp = -1

        # --- MR5: Bearish Engulfing at Overextended Level ---
        is_be = (pc[i] > po[i]) and (c[i] < o[i]) and (o[i] >= pc[i] - 0.00005) and (c[i] <= po[i]) and (((c[i] - l[i]) / rng[i]) <= 0.30)
        if is_be:
            z_hi = (max(h[i], h[i - 1]) - sma20[i]) / std20[i]
            near_res = any(abs(h[i] - r_px) <= 0.30 * a for r_i, r_px in sh4[-8:] if (i - r_i) <= 72)
            if z_hi >= 1.5 or (z_hi >= 1.0 and near_res):
                m5[i] = True

        # --- MR6: Overextension (> +2.0 SD above 20 SMA) + Bearish Structure Break ---
        z_recent = max((h[k] - sma20[k]) / std20[k] for k in range(i - 2, i + 1) if std20[k] > 0)
        if z_recent >= 2.0 and c[i] < o[i] and c[i] < l[i - 1] and c[i] > sma20[i]:
            m6[i] = True

    return {
        "MR1_FailedBreakout": m1,
        "MR2_UpperBB_Rejection": m2,
        "MR3_DoubleTop_MR": m3,
        "MR4_BearishRSI_Div": m4,
        "MR5_Overext_BearEng": m5,
        "MR6_ZScore2SD_Revert": m6,
    }


def sim_fixed_mr(df1: pd.DataFrame, mask: np.ndarray, start_year: int, sl_p: float = 0.0025, tp1_p: float = 0.0015, tp2_p: float = 0.0035, mh: int = 24) -> dict:
    o, h, l, c = df1["open"].values, df1["high"].values, df1["low"].values, df1["close"].values
    ts = df1.index
    n = len(df1)
    trades = []
    busy = -1
    for i in range(n - 2):
        if i <= busy or not mask[i] or ts[i].year < start_year:
            continue
        eidx, ent = i + 1, o[i + 1]
        sd = ent * sl_p
        sl, tp1, tp2, cr = ent + sd, ent - ent * tp1_p, ent - ent * tp2_p, COST_EU / sd
        half, csl, exi, pr = False, sl, min(n - 1, eidx + mh), 0.0
        for j in range(eidx, exi + 1):
            if h[j] >= csl:
                pr = (0.5 * (tp1_p / sl_p) if half else -1.0) - cr; exi = j; break
            if not half and l[j] <= tp1:
                half, csl = True, ent
            if l[j] <= tp2:
                pr = 0.5 * (tp1_p / sl_p) + 0.5 * (tp2_p / sl_p) - cr; exi = j; break
        else:
            rr = (ent - c[exi]) / sd
            pr = (0.5 * (tp1_p / sl_p) + 0.5 * rr if half else rr) - cr
        trades.append(pr)
        busy = exi
    arr = np.array(trades, dtype=float)
    if len(arr) == 0:
        return dict(n=0, wr=0.0, pf=0.0, net=0.0, dd=0.0)
    w, lo = arr[arr > 0], arr[arr <= 0]
    pf = float(w.sum()) / float(abs(lo.sum())) if len(lo) else 99.0
    eq = np.cumsum(arr)
    dd = float(np.max(np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:] - eq))
    return dict(n=len(arr), wr=len(w) / len(arr) * 100.0, pf=pf, net=float(arr.sum()), dd=dd)


def sim_sma20_target(df1: pd.DataFrame, ind: dict[str, np.ndarray], mask: np.ndarray, start_year: int) -> dict:
    """Target = 1H 20-period SMA; SL = recent 3-bar high + 0.10*ATR (min 0.20%, max 0.50%)."""
    o, h, l, c, atr, sma20 = ind["o"], ind["h"], ind["l"], ind["c"], ind["atr"], ind["sma20"]
    ts = df1.index
    n = len(df1)
    trades = []
    busy = -1
    for i in range(n - 2):
        if i <= busy or not mask[i] or ts[i].year < start_year:
            continue
        eidx, ent = i + 1, o[i + 1]
        tp = float(sma20[i])
        if not np.isfinite(tp) or tp >= ent - 0.0005:  # need at least 5 pips to mean
            continue
        raw_sl = float(np.max(h[max(0, i - 2) : i + 1])) + 0.10 * float(atr[i])
        sd = max(ent * 0.0020, min(ent * 0.0050, raw_sl - ent))
        sl = ent + sd
        cr = COST_EU / sd
        exi, pr = min(n - 1, eidx + 24), 0.0
        for j in range(eidx, exi + 1):
            if h[j] >= sl:
                pr = -1.0 - cr; exi = j; break
            if l[j] <= tp:
                pr = ((ent - tp) / sd) - cr; exi = j; break
        else:
            pr = ((ent - c[exi]) / sd) - cr
        trades.append(pr)
        busy = exi
    arr = np.array(trades, dtype=float)
    if len(arr) == 0:
        return dict(n=0, wr=0.0, pf=0.0, net=0.0, dd=0.0)
    w, lo = arr[arr > 0], arr[arr <= 0]
    pf = float(w.sum()) / float(abs(lo.sum())) if len(lo) else 99.0
    eq = np.cumsum(arr)
    dd = float(np.max(np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:] - eq))
    return dict(n=len(arr), wr=len(w) / len(arr) * 100.0, pf=pf, net=float(arr.sum()), dd=dd)


def main() -> None:
    df1, df4 = load_eu()
    ind = indicators(df1)
    h4_bear = build_h4_bear(df1, df4)
    pats = detect_mr_sells(df1, ind)

    for mode_name, runner in [
        ("FAST MR EXIT (0.25% SL / +0.15% BE / +0.35% TP / 24h)", lambda m, y: sim_fixed_mr(df1, m, y)),
        ("DYNAMIC 20-SMA TARGET (SL above sweep high / TP = 1H SMA20 / 24h)", lambda m, y: sim_sma20_target(df1, ind, m, y)),
    ]:
        print(f"\n=== EUR/USD 6 Mean-Reversion SELLs — {mode_name} ===")
        print("%-42s | %-40s | %-30s | Verdict" % ("Rule", "2020-2026 (7Y)", "2025-2026 (2Y)"))
        print("-" * 128)
        passers = []
        for name, m in pats.items():
            for tag, fm in [("All", m), ("+4H Bear", m & h4_bear)]:
                r7 = runner(fm, 2020)
                r2 = runner(fm, 2025)
                p7 = r7["n"] >= 15 and r7["wr"] >= 60.0 and r7["pf"] > 1.05
                p2 = r2["n"] >= 5 and r2["wr"] >= 60.0 and r2["pf"] > 1.05
                v = "PASS BOTH" if (p7 and p2) else ("PASS 7Y" if p7 else ("PASS 2Y" if p2 else "FAIL"))
                s7 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR | DD %4.1fR" % (r7["n"], r7["wr"], r7["pf"], r7["net"], r7["dd"])
                s2 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR" % (r2["n"], r2["wr"], r2["pf"], r2["net"])
                print("%-42s | %-40s | %-30s | %s" % (f"{name} ({tag})", s7, s2, v))
                if v == "PASS BOTH":
                    passers.append((f"{name} ({tag})", fm))

        # Test combinations: All 6, Priority 1s (MR1+MR2+MR3+MR6), and Passers Only
        all6 = pats["MR1_FailedBreakout"] | pats["MR2_UpperBB_Rejection"] | pats["MR3_DoubleTop_MR"] | pats["MR4_BearishRSI_Div"] | pats["MR5_Overext_BearEng"] | pats["MR6_ZScore2SD_Revert"]
        p1 = pats["MR1_FailedBreakout"] | pats["MR2_UpperBB_Rejection"] | pats["MR3_DoubleTop_MR"] | pats["MR6_ZScore2SD_Revert"]
        print("-" * 128)
        for lbl, cm in [("COMBO: Priority 1s (MR1+2+3+6, +4H Bear)", p1 & h4_bear), ("COMBO: All 6 (+4H Bear)", all6 & h4_bear)]:
            r7, r2 = runner(cm, 2020), runner(cm, 2025)
            s7 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR | DD %4.1fR" % (r7["n"], r7["wr"], r7["pf"], r7["net"], r7["dd"])
            s2 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR" % (r2["n"], r2["wr"], r2["pf"], r2["net"])
            print("%-42s | %-40s | %-30s" % (lbl, s7, s2))
        if passers:
            c_p = np.zeros(len(df1), dtype=bool)
            for _, fm in passers:
                c_p |= fm
            r7, r2 = runner(c_p, 2020), runner(c_p, 2025)
            s7 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR | DD %4.1fR" % (r7["n"], r7["wr"], r7["pf"], r7["net"], r7["dd"])
            s2 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR" % (r2["n"], r2["wr"], r2["pf"], r2["net"])
            print("%-42s | %-40s | %-30s | PASSERS COMBO" % ("PASSING RULES ONLY COMBO", s7, s2))


if __name__ == "__main__":
    main()
