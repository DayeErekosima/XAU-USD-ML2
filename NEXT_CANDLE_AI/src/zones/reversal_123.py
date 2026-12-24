"""Strictly Causal Rule-Based 1-2-3 Bearish Reversal (Lower High Breakdown / MSS) Detector for XAU/USD.

Pattern (Zero Look-Ahead):
  - Point 1 (P1): Confirmed swing high.
  - Point 2 (P2): Confirmed swing low after P1 (drop >= min_drop_atr * ATR).
  - Point 3 (P3): Confirmed swing high after P2, strictly LOWER than P1 (retraces 25%-85% of P1->P2).
  - Trigger: After P3 confirms, a candle closes decisively below P2 (aborted if price breaks above P1).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import DATASETS_DIR
from src.zones.h4_sr_engine import calculate_atr, detect_swing_points


@dataclass
class Rev123Config:
    swing_left: int = 4
    swing_right: int = 4
    atr_period: int = 14
    min_drop_atr: float = 1.20        # P1 - P2 >= 1.20 * ATR
    min_lh_gap_atr: float = 0.15      # P3 must be at least 0.15 * ATR below P1
    min_retrace: float = 0.25         # P3 bounces at least 25% of P1->P2 drop
    max_retrace: float = 0.85         # P3 bounces at most 85% of P1->P2 drop
    max_pattern_bars: int = 80        # Max bars from P1 to P3
    max_break_wait: int = 24          # Max bars after P3 confirmation to close below P2
    break_buffer_atr: float = 0.08    # Decisive close buffer below P2


def detect_123_reversals(df: pd.DataFrame, cfg: Rev123Config | None = None) -> pd.DataFrame:
    """Detect strictly causal 1-2-3 Bearish Reversals with confirmed Point-2 breakdown."""
    cfg = cfg or Rev123Config()
    atr = calculate_atr(df, period=cfg.atr_period).values.astype(float)
    swings = detect_swing_points(df, left=cfg.swing_left, right=cfg.swing_right)
    if swings.empty:
        return pd.DataFrame()

    sh = swings[swings["swing_type"] == "resistance"].sort_values("bar_idx").reset_index(drop=True)
    sl = swings[swings["swing_type"] == "support"].sort_values("bar_idx").reset_index(drop=True)
    if len(sh) < 2 or len(sl) < 1:
        return pd.DataFrame()

    highs = df["high"].values.astype(float)
    lows = df["low"].values.astype(float)
    closes = df["close"].values.astype(float)
    ts = df.index
    n_bars = len(df)

    sh_idx, sh_px, sh_conf = sh["bar_idx"].values, sh["wick_extreme"].values, sh["confirmed_idx"].values
    sl_idx, sl_px = sl["bar_idx"].values, sl["wick_extreme"].values

    patterns: list[dict[str, Any]] = []
    used_p3: set[int] = set()

    for k in range(1, len(sh)):
        p3_i, p3_p, p3_c = int(sh_idx[k]), float(sh_px[k]), int(sh_conf[k])
        if p3_i in used_p3 or p3_c >= n_bars - 2:
            continue
        p1_i, p1_p = int(sh_idx[k - 1]), float(sh_px[k - 1])
        if (p3_i - p1_i) > cfg.max_pattern_bars or (p3_i - p1_i) < 4:
            continue

        atr_ref = atr[p3_c]
        if not np.isfinite(atr_ref) or atr_ref <= 0:
            continue

        # Lower High check: P3 strictly below P1
        if p3_p > (p1_p - cfg.min_lh_gap_atr * atr_ref):
            continue

        # Point 2: lowest swing low (or bar low) between P1 and P3
        v_mask = (sl_idx > p1_i) & (sl_idx < p3_i)
        if np.any(v_mask):
            vp = int(np.argmin(sl_px[v_mask]))
            p2_i = int(sl_idx[v_mask][vp])
            p2_p = float(sl_px[v_mask][vp])
        else:
            v_rel = int(np.argmin(lows[p1_i + 1 : p3_i]))
            p2_i = p1_i + 1 + v_rel
            p2_p = float(lows[p2_i])

        drop = p1_p - p2_p
        if drop < cfg.min_drop_atr * atr_ref:
            continue

        retrace = (p3_p - p2_p) / drop
        if not (cfg.min_retrace <= retrace <= cfg.max_retrace):
            continue

        # Check if P1 came after a sharp prior rally (10-bar gain >= 1.5 * ATR, matching screenshot)
        prior_rally = False
        if p1_i >= 10:
            prior_gain = p1_p - float(np.min(lows[p1_i - 10 : p1_i]))
            prior_rally = prior_gain >= 1.5 * atr_ref

        # Trigger: after P3 confirms (`p3_c`), wait for decisive close below P2
        break_i = None
        for j in range(p3_c, min(n_bars - 1, p3_c + cfg.max_break_wait)):
            if highs[j] > p1_p:
                break  # Invalidated: price broke above Point 1!
            atr_j = atr[j] if np.isfinite(atr[j]) else atr_ref
            if closes[j] < (p2_p - cfg.break_buffer_atr * atr_j):
                break_i = j
                break

        if break_i is None:
            continue

        used_p3.add(p3_i)
        patterns.append({
            "p1_idx": p1_i, "p1_price": round(p1_p, 2),
            "p2_idx": p2_i, "p2_price": round(p2_p, 2),
            "p3_idx": p3_i, "p3_price": round(p3_p, 2),
            "break_idx": break_i, "break_ts": ts[break_i],
            "atr_at_break": round(float(atr[break_i]), 2),
            "prior_rally": prior_rally,
        })

    return pd.DataFrame(patterns)


def backtest_123(
    df: pd.DataFrame,
    patterns: pd.DataFrame,
    *,
    sl_mode: str = "p3_high",     # "p3_high" | "pct_060" | "atr_15"
    only_prior_rally: bool = False,
    tp_rr: float = 2.5,
    max_hold: int = 72,
    spread: float = 0.35,
    slip: float = 0.15,
) -> pd.DataFrame:
    if patterns.empty:
        return pd.DataFrame()
    pats = patterns[patterns["prior_rally"]] if only_prior_rally else patterns
    if pats.empty:
        return pd.DataFrame()

    o = df["open"].values.astype(float)
    h = df["high"].values.astype(float)
    l = df["low"].values.astype(float)
    c = df["close"].values.astype(float)
    ho = spread * 0.5
    n = len(df) - 1

    trades = []
    next_allowed = 0
    for _, p in pats.iterrows():
        bi = int(p["break_idx"])
        if bi < next_allowed or bi >= n - 1:
            continue
        entry = o[bi + 1] - ho - slip
        atr_b = float(p["atr_at_break"])
        if sl_mode == "p3_high":
            sd = (float(p["p3_price"]) + 0.20 * atr_b) - entry
        elif sl_mode == "pct_060":
            sd = entry * 0.006
        else:
            sd = 1.5 * atr_b

        if not np.isfinite(sd) or sd < 1.5 or sd > entry * 0.05:
            continue

        sl, tp, p_px = entry + sd, entry - tp_rr * sd, entry - sd
        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        ej = min(n, bi + 1 + max_hold)
        ep = None
        for j in range(bi + 1, ej + 1):
            if (h[j] + ho) >= cur_sl:
                ep = cur_sl + slip; ej = j; break
            if (l[j] + ho) <= tp:
                ep = tp; ej = j; break
            if not p_done and (l[j] + ho) <= p_px:
                real_r += 0.5; rem = 0.5; p_done = True; cur_sl = entry - 0.20
        if ep is None:
            ep = c[ej] + ho + slip

        trades.append({"year": int(p["break_ts"].year), "r": real_r + rem * ((entry - ep) / sd)})
        next_allowed = ej + 1
    return pd.DataFrame(trades)


def _fmt(g: pd.DataFrame) -> str:
    if g.empty:
        return "n=  0"
    wr = (g["r"] > 0).mean() * 100
    gp, gl = g[g["r"] > 0]["r"].sum(), -g[g["r"] <= 0]["r"].sum()
    pf = gp / gl if gl > 0 else 99.0
    eq = g["r"].cumsum().values
    dd = np.max(np.maximum.accumulate(np.insert(eq, 0, 0)) - np.insert(eq, 0, 0))
    return f"n={len(g):4d} WR={wr:5.1f}% PF={pf:4.2f} Net={g['r'].sum():+7.1f}R DD={dd:5.1f}R"


def test_zero_lookahead(df1: pd.DataFrame) -> None:
    t = len(df1) - 500
    cfg = Rev123Config(swing_left=4, swing_right=4)
    p1 = detect_123_reversals(df1.iloc[: t + 1], cfg)
    df_mut = df1.copy()
    df_mut.iloc[t + 1 :] = df_mut.iloc[t + 1 :] + 500.0
    p2 = detect_123_reversals(df_mut.iloc[: t + 1], cfg)
    pd.testing.assert_frame_equal(p1, p2)
    print(f"[PASS] 1-2-3 Reversal zero-lookahead check ({len(p1)} patterns identical at t={df1.index[t]})")


def main() -> None:
    raw = DATASETS_DIR.parent / "raw"
    df15 = pd.read_pickle(raw / "xauusd_15m.pkl").sort_index()
    df30 = df15.resample("30min", label="left", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    df1 = pd.read_pickle(raw / "xauusd_1h.pkl").sort_index()
    df4 = pd.read_pickle(raw / "xauusd_4h.pkl").sort_index()

    test_zero_lookahead(df1.iloc[-3000:])
    print("\n=== 1-2-3 BEARISH REVERSAL (LOWER-HIGH BREAKDOWN) ON GOLD (SELL ONLY, ZERO ML, 50% Partial+BE, TP 2.5R) ===\n")

    for tf_lbl, df_tf, sw, mh in [
        ("30m (2020-2026)", df30, 4, 64),
        ("1H  (2010-2026)", df1,  4, 72),
        ("4H  (2010-2026)", df4,  3, 40),
    ]:
        pats = detect_123_reversals(df_tf, Rev123Config(swing_left=sw, swing_right=sw))
        print(f"-- {tf_lbl} | Detected 1-2-3 Breakdowns = {len(pats):,} --")
        for ename, slm, pr in [
            ("All 1-2-3 | SL = Point 3 (Lower High)     ", "p3_high", False),
            ("All 1-2-3 | SL = 0.60%                    ", "pct_060", False),
            ("All 1-2-3 | SL = 1.5*ATR                  ", "atr_15",  False),
            ("After Sharp Rally Only | SL = Point 3     ", "p3_high", True),
            ("After Sharp Rally Only | SL = 0.60%       ", "pct_060", True),
        ]:
            tdf = backtest_123(df_tf, pats, sl_mode=slm, only_prior_rally=pr, max_hold=mh)
            if tdf.empty:
                print(f"  {ename} | n=0")
                continue
            print(f"  {ename} | Pre-25: {_fmt(tdf[tdf.year<=2024])} | 25-26: {_fmt(tdf[tdf.year>=2025])} | ALL: {_fmt(tdf)}")
        print()


if __name__ == "__main__":
    main()
