"""Strictly Causal Rule-Based Inverse Head & Shoulders (Bullish IHS) Detector for XAU/USD.

Zero look-ahead:
  - Swing lows (LS, H, RS) and peaks (P1, P2) are only available AFTER `swing_right` candles close.
  - Entry only triggers when a confirmed candle closes decisively above the sloped/horizontal Neckline.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.zones.h4_sr_engine import calculate_atr, detect_swing_points


@dataclass
class IHSConfig:
    swing_left: int = 4
    swing_right: int = 4
    atr_period: int = 14
    min_head_prominence_atr: float = 0.40   # Head must be lower than both shoulders by >= 0.40 * ATR
    max_shoulder_diff_ratio: float = 0.40   # |LS - RS| <= 40% of pattern height
    max_neck_tilt_ratio: float = 0.45       # |P2 - P1| <= 45% of pattern height
    max_pattern_bars: int = 120             # Max bars from LS to RS
    max_breakout_wait: int = 48             # Max bars after RS confirmation to break neckline
    break_buffer_atr: float = 0.05          # Decisive close buffer above neckline
    min_height_atr: float = 1.0             # Minimum pattern height (neckline - H) in ATR


def detect_inverse_head_and_shoulders(
    df: pd.DataFrame,
    cfg: IHSConfig | None = None,
) -> pd.DataFrame:
    """Detect strictly causal Bullish Inverse Head & Shoulders patterns with confirmed neckline breakouts."""
    cfg = cfg or IHSConfig()
    atr = calculate_atr(df, period=cfg.atr_period).values.astype(float)
    swings = detect_swing_points(df, left=cfg.swing_left, right=cfg.swing_right)
    if swings.empty:
        return pd.DataFrame()

    sl = swings[swings["swing_type"] == "support"].sort_values("bar_idx").reset_index(drop=True)
    sh = swings[swings["swing_type"] == "resistance"].sort_values("bar_idx").reset_index(drop=True)
    if len(sl) < 3 or len(sh) < 2:
        return pd.DataFrame()

    closes = df["close"].values.astype(float)
    lows = df["low"].values.astype(float)
    highs = df["high"].values.astype(float)
    ts = df.index
    n_bars = len(df)

    sl_idx = sl["bar_idx"].values
    sl_px = sl["wick_extreme"].values
    sl_conf = sl["confirmed_idx"].values

    sh_idx = sh["bar_idx"].values
    sh_px = sh["wick_extreme"].values

    patterns: list[dict[str, Any]] = []
    used_rs_bars: set[int] = set()

    for k in range(2, len(sl)):
        rs_i, rs_p, rs_c = int(sl_idx[k]), float(sl_px[k]), int(sl_conf[k])
        if rs_i in used_rs_bars:
            continue
        h_i, h_p = int(sl_idx[k - 1]), float(sl_px[k - 1])
        ls_i, ls_p = int(sl_idx[k - 2]), float(sl_px[k - 2])

        if (rs_i - ls_i) > cfg.max_pattern_bars or rs_c >= n_bars - 2:
            continue

        # 1. Head must be strictly lower than both shoulders
        if not (h_p < ls_p and h_p < rs_p):
            continue

        atr_ref = atr[rs_c]
        if not np.isfinite(atr_ref) or atr_ref <= 0:
            continue

        # 2. Head prominence below shoulders
        if (min(ls_p, rs_p) - h_p) < cfg.min_head_prominence_atr * atr_ref:
            continue

        # 3. Highest peak P1 between LS and H, and highest peak P2 between H and RS
        p1_mask = (sh_idx > ls_i) & (sh_idx < h_i)
        p2_mask = (sh_idx > h_i) & (sh_idx < rs_i)
        if np.any(p1_mask):
            p1_pos = int(np.argmax(sh_px[p1_mask]))
            p1_i = int(sh_idx[p1_mask][p1_pos])
            p1_p = float(sh_px[p1_mask][p1_pos])
        else:
            p1_rel = int(np.argmax(highs[ls_i + 1 : h_i]))
            p1_i = ls_i + 1 + p1_rel
            p1_p = float(highs[p1_i])

        if np.any(p2_mask):
            p2_pos = int(np.argmax(sh_px[p2_mask]))
            p2_i = int(sh_idx[p2_mask][p2_pos])
            p2_p = float(sh_px[p2_mask][p2_pos])
        else:
            p2_rel = int(np.argmax(highs[h_i + 1 : rs_i]))
            p2_i = h_i + 1 + p2_rel
            p2_p = float(highs[p2_i])

        if p2_i <= p1_i:
            continue

        # 4. Neckline line through (p1_i, p1_p) -> (p2_i, p2_p)
        slope = (p2_p - p1_p) / float(p2_i - p1_i)
        neck_at_h = p1_p + slope * (h_i - p1_i)
        height = neck_at_h - h_p
        if height < cfg.min_height_atr * atr_ref:
            continue

        # 5. Shoulder symmetry & neckline tilt checks
        if abs(ls_p - rs_p) > cfg.max_shoulder_diff_ratio * height:
            continue
        if abs(p2_p - p1_p) > cfg.max_neck_tilt_ratio * height:
            continue

        # 6. Wait AFTER RS is confirmed (`rs_c`) for a decisive close above the neckline!
        #    Abort if price falls below the Head (pattern invalidated).
        break_i = None
        neck_at_break = np.nan
        for j in range(rs_c, min(n_bars - 1, rs_c + cfg.max_breakout_wait)):
            if lows[j] < h_p:
                break
            neck_j = p1_p + slope * (j - p1_i)
            atr_j = atr[j] if np.isfinite(atr[j]) else atr_ref
            if closes[j] > (neck_j + cfg.break_buffer_atr * atr_j):
                break_i = j
                neck_at_break = neck_j
                break

        if break_i is None:
            continue

        used_rs_bars.add(rs_i)
        atr_b = float(atr[break_i]) if np.isfinite(atr[break_i]) else atr_ref
        patterns.append({
            "ls_idx": ls_i, "ls_ts": ts[ls_i], "ls_price": round(ls_p, 2),
            "p1_idx": p1_i, "p1_price": round(p1_p, 2),
            "head_idx": h_i, "head_ts": ts[h_i], "head_price": round(h_p, 2),
            "p2_idx": p2_i, "p2_price": round(p2_p, 2),
            "rs_idx": rs_i, "rs_ts": ts[rs_i], "rs_price": round(rs_p, 2),
            "rs_confirmed_idx": rs_c,
            "break_idx": break_i,
            "break_ts": ts[break_i],
            "break_close": round(float(closes[break_i]), 2),
            "neckline_at_break": round(float(neck_at_break), 2),
            "pattern_height": round(float(height), 2),
            "measured_target": round(float(neck_at_break + height), 2),
            "atr_at_break": round(atr_b, 2),
            "chase_atr": round(float((closes[break_i] - neck_at_break) / max(atr_b, 1e-6)), 3),
        })

    return pd.DataFrame(patterns)
