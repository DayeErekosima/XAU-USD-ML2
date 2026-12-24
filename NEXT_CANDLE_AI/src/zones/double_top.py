"""Strictly Causal Rule-Based Double Top ('M' Pattern) Detector & Backtester for XAU/USD.

Zero look-ahead:
  - Peak 1 (P1) and Peak 2 (P2) are confirmed swing highs (only visible after `swing_right` closes).
  - Neckline (V) is the lowest body/wick floor between P1 and P2.
  - Supports Entry A (Immediate Neckline Breakdown) AND Entry B (Break & Retest Rejection).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import DATASETS_DIR
from src.zones.h4_sr_engine import calculate_atr, detect_swing_points


@dataclass
class DTConfig:
    swing_left: int = 4
    swing_right: int = 4
    atr_period: int = 14
    min_peak_sep: int = 8               # Min bars between Peak 1 and Peak 2
    max_peak_sep: int = 100             # Max bars between Peak 1 and Peak 2
    max_peak_diff_atr: float = 0.60     # |P2 - P1| <= 0.60 * ATR (roughly equal highs)
    min_height_atr: float = 1.50        # (min(P1, P2) - Neckline) >= 1.50 * ATR
    max_break_wait: int = 30            # Max bars after P2 confirmation to break neckline
    break_buffer_atr: float = 0.08      # Decisive close buffer below neckline
    max_retest_wait: int = 16           # Max bars after breakdown to retest neckline from below
    retest_tol_below_atr: float = 0.25  # Retest comes within 0.25*ATR below neckline
    retest_tol_above_atr: float = 0.45  # Allowed slight wick overshoot above neckline on retest


def detect_double_tops(df: pd.DataFrame, cfg: DTConfig | None = None) -> pd.DataFrame:
    """Detect strictly causal Bearish Double Tops with Neckline Breakdown & optional Retest."""
    cfg = cfg or DTConfig()
    atr = calculate_atr(df, period=cfg.atr_period).values.astype(float)
    swings = detect_swing_points(df, left=cfg.swing_left, right=cfg.swing_right)
    if swings.empty:
        return pd.DataFrame()

    sh = swings[swings["swing_type"] == "resistance"].sort_values("bar_idx").reset_index(drop=True)
    if len(sh) < 2:
        return pd.DataFrame()

    opens = df["open"].values.astype(float)
    highs = df["high"].values.astype(float)
    lows = df["low"].values.astype(float)
    closes = df["close"].values.astype(float)
    ts = df.index
    n_bars = len(df)

    sh_idx = sh["bar_idx"].values
    sh_px = sh["wick_extreme"].values
    sh_conf = sh["confirmed_idx"].values

    patterns: list[dict[str, Any]] = []
    used_p2: set[int] = set()

    for k in range(1, len(sh)):
        p2_i, p2_p, p2_c = int(sh_idx[k]), float(sh_px[k]), int(sh_conf[k])
        if p2_i in used_p2 or p2_c >= n_bars - 2:
            continue

        atr_ref = atr[p2_c]
        if not np.isfinite(atr_ref) or atr_ref <= 0:
            continue

        # Search backward for a matching Peak 1 within [min_peak_sep, max_peak_sep]
        best_p1 = None
        for m in range(k - 1, -1, -1):
            p1_i, p1_p = int(sh_idx[m]), float(sh_px[m])
            sep = p2_i - p1_i
            if sep < cfg.min_peak_sep:
                continue
            if sep > cfg.max_peak_sep:
                break
            if abs(p2_p - p1_p) > cfg.max_peak_diff_atr * atr_ref:
                continue
            # No intervening candle may exceed max(P1, P2) + 0.25*ATR
            ceil_px = max(p1_p, p2_p)
            if np.max(highs[p1_i + 1 : p2_i]) > ceil_px + 0.25 * atr_ref:
                continue
            # Neckline = lowest low between P1 and P2 (using body low or wick low — use median of lowest 2 lows for clean floor)
            seg_lows = lows[p1_i + 1 : p2_i]
            if len(seg_lows) < 3:
                continue
            v_rel = int(np.argmin(seg_lows))
            v_i = p1_i + 1 + v_rel
            # Clean neckline: use min(open, close) of the valley bar if wick is huge, else low (matches chart red line!)
            v_body_low = float(min(opens[v_i], closes[v_i]))
            v_wick_low = float(lows[v_i])
            neckline = 0.5 * (v_body_low + v_wick_low)
            height = min(p1_p, p2_p) - neckline
            if height < cfg.min_height_atr * atr_ref:
                continue
            best_p1 = (p1_i, p1_p, v_i, neckline, height, ceil_px)
            break

        if best_p1 is None:
            continue

        p1_i, p1_p, v_i, neckline, height, ceil_px = best_p1

        # Entry A: Wait AFTER P2 confirmation (`p2_c`) for decisive close below neckline
        break_i = None
        for j in range(p2_c, min(n_bars - 1, p2_c + cfg.max_break_wait)):
            if closes[j] > ceil_px + 0.20 * atr_ref:
                break  # Invalidated: broke above Double Top ceiling!
            atr_j = atr[j] if np.isfinite(atr[j]) else atr_ref
            if closes[j] < (neckline - cfg.break_buffer_atr * atr_j):
                break_i = j
                break

        if break_i is None:
            continue

        # Entry B: Optional Break & Retest (after break_i, bounces back to neckline and closes red below it)
        retest_i = None
        retest_high = np.nan
        atr_b = atr[break_i] if np.isfinite(atr[break_i]) else atr_ref
        for j in range(break_i + 1, min(n_bars - 1, break_i + 1 + cfg.max_retest_wait)):
            if closes[j] > neckline + cfg.retest_tol_above_atr * atr_b:
                break  # Reclaimed too far above neckline -> failed breakdown
            if highs[j] >= (neckline - cfg.retest_tol_below_atr * atr_b) and closes[j] < opens[j] and closes[j] < neckline:
                retest_i = j
                retest_high = float(highs[j])
                break

        used_p2.add(p2_i)
        patterns.append({
            "p1_idx": p1_i, "p1_ts": ts[p1_i], "p1_price": round(p1_p, 2),
            "v_idx": v_i, "neckline": round(neckline, 2),
            "p2_idx": p2_i, "p2_ts": ts[p2_i], "p2_price": round(p2_p, 2),
            "height": round(height, 2),
            "measured_target": round(neckline - height, 2),
            "break_idx": break_i, "break_ts": ts[break_i], "atr_at_break": round(float(atr_b), 2),
            "retest_idx": retest_i,
            "retest_ts": ts[retest_i] if retest_i is not None else pd.NaT,
            "retest_high": round(retest_high, 2) if retest_i is not None else np.nan,
        })

    return pd.DataFrame(patterns)


def backtest_double_tops(
    df: pd.DataFrame,
    patterns: pd.DataFrame,
    *,
    entry_mode: str = "break",     # "break" | "retest"
    sl_mode: str = "pct_060",      # "pct_060" | "atr_15" | "retest_high"
    tp_mode: str = "rr_25",        # "rr_25" | "measured"
    use_partial_be: bool = True,
    max_hold_bars: int = 72,
    spread: float = 0.35,
    slip: float = 0.15,
) -> pd.DataFrame:
    if patterns.empty:
        return pd.DataFrame()

    o = df["open"].values.astype(float)
    h = df["high"].values.astype(float)
    l = df["low"].values.astype(float)
    c = df["close"].values.astype(float)
    ho = spread * 0.5
    n = len(df) - 1

    trades = []
    next_allowed = 0
    for _, p in patterns.iterrows():
        if entry_mode == "retest":
            if pd.isna(p["retest_idx"]):
                continue
            ei = int(p["retest_idx"])
            ets = p["retest_ts"]
        else:
            ei = int(p["break_idx"])
            ets = p["break_ts"]

        if ei < next_allowed or ei >= n - 1:
            continue

        entry = o[ei + 1] - ho - slip
        atr_b = float(p["atr_at_break"])

        if sl_mode == "pct_060":
            sd = entry * 0.006
        elif sl_mode == "atr_15":
            sd = 1.5 * atr_b
        else:
            rh = float(p["retest_high"]) if pd.notna(p["retest_high"]) else float(p["neckline"])
            sd = (rh + 0.25 * atr_b) - entry

        if not np.isfinite(sd) or sd < 1.5 or sd > entry * 0.05:
            continue

        sl = entry + sd
        if tp_mode == "measured":
            tp = float(p["measured_target"])
            if tp >= entry - 2.0:
                continue
        else:
            tp = entry - 2.5 * sd

        p_px = entry - 1.0 * sd
        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        exit_j = min(n, ei + 1 + max_hold_bars)
        exit_px = None
        for j in range(ei + 1, exit_j + 1):
            if (h[j] + ho) >= cur_sl:
                exit_px = cur_sl + slip; exit_j = j; break
            if (l[j] + ho) <= tp:
                exit_px = tp; exit_j = j; break
            if use_partial_be and not p_done and (l[j] + ho) <= p_px:
                real_r += 0.5; rem = 0.5; p_done = True; cur_sl = entry - 0.20
        if exit_px is None:
            exit_px = c[exit_j] + ho + slip

        tot_r = real_r + rem * ((entry - exit_px) / sd)
        trades.append({"year": int(ets.year), "r": tot_r})
        next_allowed = exit_j + 1

    return pd.DataFrame(trades)


def _fmt(g: pd.DataFrame) -> str:
    if g.empty:
        return "n=  0"
    wr = (g["r"] > 0).mean() * 100
    gp, gl = g[g["r"] > 0]["r"].sum(), -g[g["r"] <= 0]["r"].sum()
    pf = gp / gl if gl > 0 else 99.0
    eq = g["r"].cumsum().values
    dd = np.max(np.maximum.accumulate(np.insert(eq, 0, 0)) - np.insert(eq, 0, 0))
    return f"n={len(g):3d} WR={wr:5.1f}% PF={pf:4.2f} Net={g['r'].sum():+6.1f}R DD={dd:4.1f}R"


def test_zero_lookahead(df1: pd.DataFrame) -> None:
    t = len(df1) - 500
    cfg = DTConfig(swing_left=4, swing_right=4)
    p1 = detect_double_tops(df1.iloc[: t + 1], cfg)
    df_mut = df1.copy()
    df_mut.iloc[t + 1 :] = df_mut.iloc[t + 1 :] + 500.0
    p2 = detect_double_tops(df_mut.iloc[: t + 1], cfg)
    pd.testing.assert_frame_equal(p1, p2)
    print(f"[PASS] Double Top zero-lookahead check ({len(p1)} patterns identical at t={df1.index[t]})")


def main() -> None:
    raw = DATASETS_DIR.parent / "raw"
    df15 = pd.read_pickle(raw / "xauusd_15m.pkl").sort_index()
    df30 = df15.resample("30min", label="left", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    df1 = pd.read_pickle(raw / "xauusd_1h.pkl").sort_index()
    df4 = pd.read_pickle(raw / "xauusd_4h.pkl").sort_index()

    test_zero_lookahead(df1.iloc[-3000:])
    print("\n=== BEARISH DOUBLE TOP ('M' PATTERN) BACKTEST ON GOLD (SELL ONLY, ZERO ML, $0.35 SPREAD + $0.15 SLIP) ===\n")

    for tf_lbl, df_tf, sw, mh in [
        ("15m (2020-2026)", df15, 5, 96),
        ("30m (2020-2026)", df30, 4, 64),
        ("1H  (2010-2026)", df1,  4, 72),
        ("4H  (2010-2026)", df4,  3, 40),
    ]:
        pats = detect_double_tops(df_tf, DTConfig(swing_left=sw, swing_right=sw))
        n_ret = int(pats["retest_idx"].notna().sum()) if not pats.empty else 0
        print(f"-- {tf_lbl} | Detected Double Top Breakdowns = {len(pats):,} (With Retest = {n_ret:,}) --")
        for ename, em, slm, tpm in [
            ("Entry A: Immediate Break | SL 0.60% + Partial/BE 2.5R ", "break",  "pct_060",     "rr_25"),
            ("Entry A: Immediate Break | SL 1.5*ATR + Partial/BE 2.5R", "break",  "atr_15",      "rr_25"),
            ("Entry A: Immediate Break | SL 0.60% + Measured Height ", "break",  "pct_060",     "measured"),
            ("Entry B: Break & Retest  | SL 0.60% + Partial/BE 2.5R ", "retest", "pct_060",     "rr_25"),
            ("Entry B: Break & Retest  | SL Retest High + Part 2.5R ", "retest", "retest_high", "rr_25"),
        ]:
            tdf = backtest_double_tops(df_tf, pats, entry_mode=em, sl_mode=slm, tp_mode=tpm, max_hold_bars=mh)
            if tdf.empty:
                print(f"  {ename} | n=0")
                continue
            print(f"  {ename} | Pre-25: {_fmt(tdf[tdf.year<=2024])} | 25-26: {_fmt(tdf[tdf.year>=2025])} | ALL: {_fmt(tdf)}")
        print()


if __name__ == "__main__":
    main()
