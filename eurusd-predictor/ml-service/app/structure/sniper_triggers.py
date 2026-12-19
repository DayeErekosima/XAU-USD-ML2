from __future__ import annotations

from typing import Any, Literal
import pandas as pd


def evaluate_15m_sniper_triggers(
    df_15m: pd.DataFrame,
    ind_15m: pd.DataFrame,
    *,
    bias_direction: Literal["BULLISH", "BEARISH", "NEUTRAL"],
    bar_idx: int = -1,
) -> dict[str, Any]:
    """
    Scale-invariant Stage-2 15m Sniper Trigger for EUR/USD:
      - Requires 15m Session VWAP Pullback in the 1H ML direction.
      - Flags `confluence_boost = True` when a 2-Candle Engulfing Rejection fires on the same VWAP bar.
    """
    n = len(df_15m)
    pos = n + bar_idx if bar_idx < 0 else bar_idx
    if bias_direction == "NEUTRAL" or pos < 25 or pos >= n:
        return {
            "triggered": False,
            "primary_trigger": None,
            "triggers_fired": [],
            "confluence_boost": False,
            "sl_anchor_price": None,
            "sl_anchor_label": None,
            "reason": "Waiting for 1H directional bias.",
        }

    o = float(df_15m["open"].iloc[pos])
    h = float(df_15m["high"].iloc[pos])
    l = float(df_15m["low"].iloc[pos])
    c = float(df_15m["close"].iloc[pos])
    po = float(df_15m["open"].iloc[pos - 1])
    pc = float(df_15m["close"].iloc[pos - 1])
    body = abs(c - o)
    bull = c > o
    bear = c < o

    atr_val = float(ind_15m["atr_14"].iloc[pos]) if pd.notna(ind_15m["atr_14"].iloc[pos]) else max(h - l, 0.0005)
    atr_safe = max(atr_val, 0.0002)
    vwap_val = float(ind_15m["session_vwap"].iloc[pos]) if pd.notna(ind_15m["session_vwap"].iloc[pos]) else None

    vwap_hit = False
    engulf_hit = False
    sl_anchor: float | None = None

    if bias_direction == "BULLISH":
        if vwap_val is not None and l <= vwap_val + 0.35 * atr_safe and c > vwap_val and bull:
            vwap_hit = True
            sl_anchor = min(l, vwap_val - 0.25 * atr_safe)
        if pc < po and bull and c > po and o <= pc and body >= 0.35 * atr_safe:
            engulf_hit = True
    else:
        if vwap_val is not None and h >= vwap_val - 0.35 * atr_safe and c < vwap_val and bear:
            vwap_hit = True
            sl_anchor = max(h, vwap_val + 0.25 * atr_safe)
        if pc > po and bear and c < po and o >= pc and body >= 0.35 * atr_safe:
            engulf_hit = True

    if not vwap_hit:
        return {
            "triggered": False,
            "primary_trigger": None,
            "triggers_fired": [],
            "confluence_boost": False,
            "sl_anchor_price": None,
            "sl_anchor_label": None,
            "reason": f"1H Bias {bias_direction} active — waiting for 15m Session VWAP Pullback.",
        }

    boost = bool(vwap_hit and engulf_hit)
    label = "15m Session VWAP Pullback + Engulfing" if boost else "15m Session VWAP Pullback"
    return {
        "triggered": True,
        "primary_trigger": label,
        "triggers_fired": ["VWAP_PULLBACK", "ENGULFING"] if boost else ["VWAP_PULLBACK"],
        "confluence_boost": boost,
        "sl_anchor_price": round(float(sl_anchor), 5) if sl_anchor is not None else None,
        "sl_anchor_label": f"VWAP pullback {float(sl_anchor):.5f}" if sl_anchor is not None else None,
        "reason": f"{label} confirmed in {bias_direction} 1H direction.",
    }


def evaluate_trend_continuation_ema9(
    df_15m: pd.DataFrame,
    ind_15m: pd.DataFrame,
    *,
    trend_direction: Literal["BULLISH", "BEARISH"],
    bar_idx: int = -1,
) -> dict[str, Any]:
    """Scale-invariant Path-2 Trend-Continuation 15m EMA-9 Pullback for EUR/USD."""
    n = len(df_15m)
    pos = n + bar_idx if bar_idx < 0 else bar_idx
    if pos < 15 or pos >= n or pd.isna(ind_15m["ema_9"].iloc[pos]):
        return {"triggered": False, "primary_trigger": None, "sl_anchor_price": None, "sl_anchor_label": None}

    o = float(df_15m["open"].iloc[pos])
    h = float(df_15m["high"].iloc[pos])
    l = float(df_15m["low"].iloc[pos])
    c = float(df_15m["close"].iloc[pos])
    body = abs(c - o)
    atr_val = float(ind_15m["atr_14"].iloc[pos]) if pd.notna(ind_15m["atr_14"].iloc[pos]) else max(h - l, 0.0005)
    atr_safe = max(atr_val, 0.0002)
    ema9 = float(ind_15m["ema_9"].iloc[pos])

    if trend_direction == "BULLISH":
        if l <= ema9 + 0.35 * atr_safe and c > ema9 and c > o and body >= 0.35 * atr_safe:
            anc = round(min(l, ema9 - 0.25 * atr_safe), 5)
            return {
                "triggered": True,
                "primary_trigger": "Trend-Continuation 15m EMA-9 Pullback",
                "sl_anchor_price": anc,
                "sl_anchor_label": f"Below 15m EMA-9 {anc:.5f}",
            }
    else:
        if h >= ema9 - 0.35 * atr_safe and c < ema9 and c < o and body >= 0.35 * atr_safe:
            anc = round(max(h, ema9 + 0.25 * atr_safe), 5)
            return {
                "triggered": True,
                "primary_trigger": "Trend-Continuation 15m EMA-9 Pullback",
                "sl_anchor_price": anc,
                "sl_anchor_label": f"Above 15m EMA-9 {anc:.5f}",
            }
    return {"triggered": False, "primary_trigger": None, "sl_anchor_price": None, "sl_anchor_label": None}
