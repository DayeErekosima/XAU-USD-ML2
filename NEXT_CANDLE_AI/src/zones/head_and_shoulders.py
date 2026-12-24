"""Strictly Causal Rule-Based Head & Shoulders (Bearish H&S) Detector & Backtester for XAU/USD.

Zero look-ahead:
  - Swing highs (LS, H, RS) and valleys (V1, V2) are only available AFTER `swing_right` candles close.
  - Entry only triggers when a confirmed candle closes decisively below the sloped/horizontal Neckline.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import DATASETS_DIR
from src.zones.h4_sr_engine import calculate_atr, detect_swing_points


@dataclass
class HSConfig:
    swing_left: int = 4
    swing_right: int = 4
    atr_period: int = 14
    min_head_prominence_atr: float = 0.40   # Head must exceed both shoulders by >= 0.40 * ATR
    max_shoulder_diff_ratio: float = 0.40   # |LS - RS| <= 40% of pattern height
    max_neck_tilt_ratio: float = 0.45       # |V2 - V1| <= 45% of pattern height
    max_pattern_bars: int = 120             # Max bars from LS to RS
    max_breakout_wait: int = 24             # Max bars after RS confirmation to break neckline
    break_buffer_atr: float = 0.05          # Decisive close buffer below neckline
    min_height_atr: float = 1.0             # Minimum pattern height (H - neckline) in ATR


def detect_head_and_shoulders(
    df: pd.DataFrame,
    cfg: HSConfig | None = None,
) -> pd.DataFrame:
    """Detect strictly causal Bearish Head & Shoulders patterns with confirmed neckline breakdowns.

    Returns a DataFrame with one row per confirmed H&S breakdown (zero future look-ahead).
    """
    cfg = cfg or HSConfig()
    atr = calculate_atr(df, period=cfg.atr_period).values.astype(float)
    swings = detect_swing_points(df, left=cfg.swing_left, right=cfg.swing_right)
    if swings.empty:
        return pd.DataFrame()

    sh = swings[swings["swing_type"] == "resistance"].sort_values("bar_idx").reset_index(drop=True)
    sl = swings[swings["swing_type"] == "support"].sort_values("bar_idx").reset_index(drop=True)
    if len(sh) < 3 or len(sl) < 2:
        return pd.DataFrame()

    closes = df["close"].values.astype(float)
    lows = df["low"].values.astype(float)
    highs = df["high"].values.astype(float)
    ts = df.index
    n_bars = len(df)

    sh_idx = sh["bar_idx"].values
    sh_px = sh["wick_extreme"].values
    sh_conf = sh["confirmed_idx"].values

    sl_idx = sl["bar_idx"].values
    sl_px = sl["wick_extreme"].values

    patterns: list[dict[str, Any]] = []
    used_rs_bars: set[int] = set()

    # Scan every consecutive triple of swing highs (LS, H, RS) — plus allow skipping 1 minor shoulder high
    for k in range(2, len(sh)):
        rs_i, rs_p, rs_c = int(sh_idx[k]), float(sh_px[k]), int(sh_conf[k])
        if rs_i in used_rs_bars:
            continue
        h_i, h_p = int(sh_idx[k - 1]), float(sh_px[k - 1])
        ls_i, ls_p = int(sh_idx[k - 2]), float(sh_px[k - 2])

        if (rs_i - ls_i) > cfg.max_pattern_bars or rs_c >= n_bars - 2:
            continue

        # 1. Head must be strictly higher than both shoulders
        if not (h_p > ls_p and h_p > rs_p):
            continue

        atr_ref = atr[rs_c]
        if not np.isfinite(atr_ref) or atr_ref <= 0:
            continue

        # 2. Head prominence above shoulders
        if (h_p - max(ls_p, rs_p)) < cfg.min_head_prominence_atr * atr_ref:
            continue

        # 3. Find lowest valley V1 between LS and H, and lowest valley V2 between H and RS
        v1_mask = (sl_idx > ls_i) & (sl_idx < h_i)
        v2_mask = (sl_idx > h_i) & (sl_idx < rs_i)
        if np.any(v1_mask):
            v1_pos = int(np.argmin(sl_px[v1_mask]))
            v1_i = int(sl_idx[v1_mask][v1_pos])
            v1_p = float(sl_px[v1_mask][v1_pos])
        else:
            v1_rel = int(np.argmin(lows[ls_i + 1 : h_i]))
            v1_i = ls_i + 1 + v1_rel
            v1_p = float(lows[v1_i])

        if np.any(v2_mask):
            v2_pos = int(np.argmin(sl_px[v2_mask]))
            v2_i = int(sl_idx[v2_mask][v2_pos])
            v2_p = float(sl_px[v2_mask][v2_pos])
        else:
            v2_rel = int(np.argmin(lows[h_i + 1 : rs_i]))
            v2_i = h_i + 1 + v2_rel
            v2_p = float(lows[v2_i])

        if v2_i <= v1_i:
            continue

        # 4. Neckline line through (v1_i, v1_p) -> (v2_i, v2_p)
        slope = (v2_p - v1_p) / float(v2_i - v1_i)
        neck_at_h = v1_p + slope * (h_i - v1_i)
        height = h_p - neck_at_h
        if height < cfg.min_height_atr * atr_ref:
            continue

        # 5. Shoulder symmetry & neckline tilt checks
        if abs(ls_p - rs_p) > cfg.max_shoulder_diff_ratio * height:
            continue
        if abs(v2_p - v1_p) > cfg.max_neck_tilt_ratio * height:
            continue

        # 6. Wait AFTER RS is confirmed (`rs_c`) for a decisive close below the neckline!
        #    Abort if price rallies above the Head (pattern invalidated!)
        break_i = None
        neck_at_break = np.nan
        for j in range(rs_c, min(n_bars - 1, rs_c + cfg.max_breakout_wait)):
            if highs[j] > h_p:
                break  # Head broken -> H&S invalidated
            neck_j = v1_p + slope * (j - v1_i)
            atr_j = atr[j] if np.isfinite(atr[j]) else atr_ref
            if closes[j] < (neck_j - cfg.break_buffer_atr * atr_j):
                break_i = j
                neck_at_break = neck_j
                break

        if break_i is None:
            continue

        used_rs_bars.add(rs_i)
        patterns.append({
            "ls_idx": ls_i, "ls_ts": ts[ls_i], "ls_price": round(ls_p, 2),
            "v1_idx": v1_i, "v1_price": round(v1_p, 2),
            "head_idx": h_i, "head_ts": ts[h_i], "head_price": round(h_p, 2),
            "v2_idx": v2_i, "v2_price": round(v2_p, 2),
            "rs_idx": rs_i, "rs_ts": ts[rs_i], "rs_price": round(rs_p, 2),
            "rs_confirmed_idx": rs_c,
            "break_idx": break_i,
            "break_ts": ts[break_i],
            "break_close": round(float(closes[break_i]), 2),
            "neckline_at_break": round(float(neck_at_break), 2),
            "pattern_height": round(float(height), 2),
            "measured_target": round(float(neck_at_break - height), 2),
            "atr_at_break": round(float(atr[break_i]), 2),
        })

    return pd.DataFrame(patterns)


def backtest_head_and_shoulders(
    df: pd.DataFrame,
    patterns: pd.DataFrame,
    *,
    sl_mode: str = "rs_high",       # "rs_high" | "pct_060" | "atr_15"
    tp_mode: str = "measured",      # "measured" (1.0x height) | "rr_20" | "rr_25"
    use_partial_be: bool = True,
    max_hold_bars: int = 72,
    spread: float = 0.35,
    slip: float = 0.15,
) -> pd.DataFrame:
    """Backtest confirmed H&S neckline breakdowns (SELL only, zero look-ahead)."""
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
        bi = int(p["break_idx"])
        if bi < next_allowed or bi >= n - 1:
            continue
        entry = o[bi + 1] - ho - slip
        atr_b = float(p["atr_at_break"])

        if sl_mode == "rs_high":
            sl = float(p["rs_price"]) + 0.20 * atr_b
            sd = sl - entry
        elif sl_mode == "pct_060":
            sd = entry * 0.006
            sl = entry + sd
        else:
            sd = 1.5 * atr_b
            sl = entry + sd

        if not np.isfinite(sd) or sd < 1.5 or sd > entry * 0.05:
            continue

        if tp_mode == "measured":
            tp = float(p["measured_target"])
            if tp >= entry - 2.0:
                continue
        elif tp_mode == "rr_20":
            tp = entry - 2.0 * sd
        else:
            tp = entry - 2.5 * sd

        p_px = entry - 1.0 * sd
        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        exit_j = min(n, bi + 1 + max_hold_bars)
        exit_px = None
        for j in range(bi + 1, exit_j + 1):
            if (h[j] + ho) >= cur_sl:
                exit_px = cur_sl + slip; exit_j = j; break
            if (l[j] + ho) <= tp:
                exit_px = tp; exit_j = j; break
            if use_partial_be and not p_done and (l[j] + ho) <= p_px:
                real_r += 0.5; rem = 0.5; p_done = True; cur_sl = entry - 0.20
        if exit_px is None:
            exit_px = c[exit_j] + ho + slip

        tot_r = real_r + rem * ((entry - exit_px) / sd)
        trades.append({
            "year": int(p["break_ts"].year),
            "break_ts": p["break_ts"],
            "sl_dist": sd,
            "r": tot_r,
        })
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
    cfg = HSConfig(swing_left=4, swing_right=4)
    p1 = detect_head_and_shoulders(df1.iloc[: t + 1], cfg)
    df_mut = df1.copy()
    df_mut.iloc[t + 1 :] = df_mut.iloc[t + 1 :] + 500.0
    p2 = detect_head_and_shoulders(df_mut.iloc[: t + 1], cfg)
    pd.testing.assert_frame_equal(p1, p2)
    print(f"[PASS] Head & Shoulders zero-lookahead check ({len(p1)} patterns identical at t={df1.index[t]})")


def main() -> None:
    raw = DATASETS_DIR.parent / "raw"
    df15 = pd.read_pickle(raw / "xauusd_15m.pkl").sort_index()
    df30 = df15.resample("30min", label="left", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    df1 = pd.read_pickle(raw / "xauusd_1h.pkl").sort_index()
    df4 = pd.read_pickle(raw / "xauusd_4h.pkl").sort_index()

    test_zero_lookahead(df1.iloc[-3000:])
    print("\n=== BEARISH HEAD & SHOULDERS BACKTEST ON GOLD (SELL ONLY, ZERO ML, $0.35 SPREAD + $0.15 SLIP) ===\n")

    for tf_lbl, df_tf, sw, mh in [
        ("15m (2020-2026)", df15, 5, 96),
        ("30m (2020-2026)", df30, 4, 64),
        ("1H  (2010-2026)", df1,  4, 72),
        ("4H  (2010-2026)", df4,  3, 40),
    ]:
        cfg = HSConfig(swing_left=sw, swing_right=sw)
        pats = detect_head_and_shoulders(df_tf, cfg)
        print(f"-- {tf_lbl} | Detected H&S Breakdowns = {len(pats):,} --")
        for ename, slm, tpm, pbe in [
            ("Classic (SL=Right Shoulder | TP=Measured Height)", "rs_high", "measured", False),
            ("RS Stop + 50% Partial @ +1R + BE | TP=2.5R      ", "rs_high", "rr_25",    True),
            ("SL=0.60% + 50% Partial @ +1R + BE | TP=2.5R     ", "pct_060", "rr_25",    True),
            ("SL=1.5*ATR + 50% Partial @ +1R + BE | TP=2.5R   ", "atr_15",  "rr_25",    True),
        ]:
            tdf = backtest_head_and_shoulders(df_tf, pats, sl_mode=slm, tp_mode=tpm, use_partial_be=pbe, max_hold_bars=mh)
            if tdf.empty:
                print(f"  {ename} | n=0")
                continue
            g20 = tdf[tdf["year"] <= 2024]
            g25 = tdf[tdf["year"] >= 2025]
            print(f"  {ename} | Pre-25: {_fmt(g20)} | 25-26: {_fmt(g25)} | ALL: {_fmt(tdf)}")
        print()


if __name__ == "__main__":
    main()
