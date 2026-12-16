from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd


DEFAULT_SNIPER_TRIGGERS: frozenset[str] = frozenset({"VWAP_PULLBACK"})


def evaluate_15m_sniper_triggers(
    df_15m: pd.DataFrame,
    ind_15m: pd.DataFrame,
    *,
    bias_direction: Literal["BULLISH", "BEARISH", "NEUTRAL"],
    bar_idx: int = -1,
    allowed_triggers: frozenset[str] | set[str] | None = None,
) -> dict[str, Any]:
    """
    Strictly causal (zero look-ahead) Stage-2 15m Institutional Execution Trigger engine.
    Evaluates at `bar_idx` (default latest completed 15m candle) ONLY in the direction of `bias_direction`:
      1. Liquidity Sweep (Stop Hunt)
      2. Fair Value Gap (FVG) Retracement
      3. Session VWAP Pullback
      4. 15m Market Structure Shift (MSS)
    Also applies an anti-chase RSI filter so we never buy overbought tops or sell oversold bottoms.
    """
    n = len(df_15m)
    pos = n + bar_idx if bar_idx < 0 else bar_idx
    if bias_direction == "NEUTRAL" or pos < 25 or pos >= n:
        return {
            "triggered": False,
            "primary_trigger": None,
            "triggers_fired": [],
            "anti_chase_ok": False,
            "rsi_14": None,
            "sl_anchor_price": None,
            "sl_anchor_label": None,
            "reason": "Waiting for 1H directional bias.",
        }

    o = float(df_15m["open"].iloc[pos])
    h = float(df_15m["high"].iloc[pos])
    l = float(df_15m["low"].iloc[pos])
    c = float(df_15m["close"].iloc[pos])
    body = abs(c - o)
    bull_candle = c > o
    bear_candle = c < o

    atr_val = float(ind_15m["atr_14"].iloc[pos]) if "atr_14" in ind_15m and pd.notna(ind_15m["atr_14"].iloc[pos]) else max(h - l, 1.5)
    atr_safe = max(atr_val, 1.0)
    rsi_val = float(ind_15m["rsi_14"].iloc[pos]) if "rsi_14" in ind_15m and pd.notna(ind_15m["rsi_14"].iloc[pos]) else 50.0
    vwap_val = float(ind_15m["session_vwap"].iloc[pos]) if "session_vwap" in ind_15m and pd.notna(ind_15m["session_vwap"].iloc[pos]) else None
    ema9_val = float(ind_15m["ema_9"].iloc[pos]) if "ema_9" in ind_15m and pd.notna(ind_15m["ema_9"].iloc[pos]) else None

    # RSI anti-chase filter removed per technical audit (hard RSI cutoffs block valid strong-trend entries)
    anti_chase_ok = True

    # Prior 16 completed bars (strictly < pos)
    win_start = max(0, pos - 16)
    prev_highs = df_15m["high"].iloc[win_start:pos].to_numpy(dtype=float)
    prev_lows = df_15m["low"].iloc[win_start:pos].to_numpy(dtype=float)
    prior_swing_low = float(np.min(prev_lows))
    prior_swing_high = float(np.max(prev_highs))

    # Recent micro-structure (last 6 bars strictly < pos) for MSS
    micro_start = max(0, pos - 6)
    micro_high = float(df_15m["high"].iloc[micro_start:pos].max())
    micro_low = float(df_15m["low"].iloc[micro_start:pos].min())

    fired: list[dict[str, Any]] = []

    if bias_direction == "BULLISH":
        lower_wick = min(o, c) - l
        prev_high = float(df_15m["high"].iloc[pos - 1])
        # 1. Liquidity Sweep + Displacement Confirmation (Stop Hunt below swing low, strong bullish reclaim/engulf)
        if (
            l < prior_swing_low
            and c > prior_swing_low
            and bull_candle
            and lower_wick >= 0.45 * atr_safe
            and (body >= 0.40 * atr_safe or c > prev_high)
        ):
            fired.append({
                "key": "LIQUIDITY_SWEEP",
                "label": "15m Liquidity Sweep + Displacement",
                "sl_anchor": l,
                "sl_label": f"Below 15m sweep low ${l:.2f}",
            })

        # 2. Bullish Fair Value Gap (FVG) Retracement (3-candle imbalance in last 16 bars: bar[j-2].high < bar[j].low)
        fvg_hit = None
        for j in range(pos - 1, max(win_start + 2, 2), -1):
            gap_bottom = float(df_15m["high"].iloc[j - 2])
            gap_top = float(df_15m["low"].iloc[j])
            if gap_top - gap_bottom >= 0.25 * atr_safe:
                # Current bar retraced into the bullish FVG and held/closed bullish
                if l <= gap_top and c >= gap_bottom and bull_candle:
                    fvg_hit = (gap_bottom, gap_top)
                    break
        if fvg_hit is not None:
            fired.append({
                "key": "FVG_RETRACEMENT",
                "label": "15m Bullish FVG Retracement",
                "sl_anchor": min(l, fvg_hit[0]),
                "sl_label": f"Below 15m FVG ${fvg_hit[0]:.2f}",
            })

        # 2b. Bullish Two-Candle Engulfing Rejection
        prev_open = float(df_15m["open"].iloc[pos - 1])
        prev_close = float(df_15m["close"].iloc[pos - 1])
        prev_low_bar = float(df_15m["low"].iloc[pos - 1])
        if prev_close < prev_open and bull_candle and c > prev_open and o <= prev_close and body >= 0.35 * atr_safe:
            fired.append({
                "key": "ENGULFING",
                "label": "15m Bullish Engulfing Rejection",
                "sl_anchor": min(l, prev_low_bar),
                "sl_label": f"Below 15m engulfing low ${min(l, prev_low_bar):.2f}",
            })

        # 3. Session VWAP Pullback (dips into/near VWAP and closes bullish above VWAP)
        if vwap_val is not None:
            if l <= vwap_val + 0.35 * atr_safe and c > vwap_val and bull_candle:
                fired.append({
                    "key": "VWAP_PULLBACK",
                    "label": "15m Session VWAP Pullback",
                    "sl_anchor": min(l, vwap_val - 0.25 * atr_safe),
                    "sl_label": f"Below 15m VWAP pullback ${min(l, vwap_val):.2f}",
                })

        # 3b. EMA-9 Pullback (clean momentum pullback into 15m EMA 9 and bullish reclaim)
        if ema9_val is not None:
            if l <= ema9_val + 0.25 * atr_safe and c > ema9_val and bull_candle:
                fired.append({
                    "key": "EMA9_PULLBACK",
                    "label": "15m EMA-9 Pullback",
                    "sl_anchor": min(l, ema9_val - 0.25 * atr_safe),
                    "sl_label": f"Below 15m EMA-9 pullback ${min(l, ema9_val):.2f}",
                })

        # 4. 15m Market Structure Shift (MSS): strong displacement close above recent 6-bar high
        if c > micro_high and bull_candle and body >= 0.45 * atr_safe:
            fired.append({
                "key": "MSS_SHIFT",
                "label": "15m Bullish Market Structure Shift (MSS)",
                "sl_anchor": min(l, micro_low),
                "sl_label": f"Below 15m MSS swing low ${min(l, micro_low):.2f}",
            })
    else:
        upper_wick = h - max(o, c)
        prev_low = float(df_15m["low"].iloc[pos - 1])
        # 1. Bearish Liquidity Sweep + Displacement Confirmation (Stop Hunt above swing high, strong bearish reclaim)
        if (
            h > prior_swing_high
            and c < prior_swing_high
            and bear_candle
            and upper_wick >= 0.45 * atr_safe
            and (body >= 0.40 * atr_safe or c < prev_low)
        ):
            fired.append({
                "key": "LIQUIDITY_SWEEP",
                "label": "15m Liquidity Sweep + Displacement",
                "sl_anchor": h,
                "sl_label": f"Above 15m sweep high ${h:.2f}",
            })

        # 2. Bearish Fair Value Gap (FVG) Retracement (bar[j-2].low > bar[j].high)
        fvg_hit = None
        for j in range(pos - 1, max(win_start + 2, 2), -1):
            gap_top = float(df_15m["low"].iloc[j - 2])
            gap_bottom = float(df_15m["high"].iloc[j])
            if gap_top - gap_bottom >= 0.25 * atr_safe:
                if h >= gap_bottom and c <= gap_top and bear_candle:
                    fvg_hit = (gap_bottom, gap_top)
                    break
        if fvg_hit is not None:
            fired.append({
                "key": "FVG_RETRACEMENT",
                "label": "15m Bearish FVG Retracement",
                "sl_anchor": max(h, fvg_hit[1]),
                "sl_label": f"Above 15m FVG ${fvg_hit[1]:.2f}",
            })

        # 2b. Bearish Two-Candle Engulfing Rejection
        prev_open = float(df_15m["open"].iloc[pos - 1])
        prev_close = float(df_15m["close"].iloc[pos - 1])
        prev_high_bar = float(df_15m["high"].iloc[pos - 1])
        if prev_close > prev_open and bear_candle and c < prev_open and o >= prev_close and body >= 0.35 * atr_safe:
            fired.append({
                "key": "ENGULFING",
                "label": "15m Bearish Engulfing Rejection",
                "sl_anchor": max(h, prev_high_bar),
                "sl_label": f"Above 15m engulfing high ${max(h, prev_high_bar):.2f}",
            })

        # 3. Session VWAP Pullback (rallies into/near VWAP and closes bearish below VWAP)
        if vwap_val is not None:
            if h >= vwap_val - 0.35 * atr_safe and c < vwap_val and bear_candle:
                fired.append({
                    "key": "VWAP_PULLBACK",
                    "label": "15m Session VWAP Pullback",
                    "sl_anchor": max(h, vwap_val + 0.25 * atr_safe),
                    "sl_label": f"Above 15m VWAP pullback ${max(h, vwap_val):.2f}",
                })

        # 3b. EMA-9 Pullback (clean momentum pullback into 15m EMA 9 and bearish reject)
        if ema9_val is not None:
            if h >= ema9_val - 0.25 * atr_safe and c < ema9_val and bear_candle:
                fired.append({
                    "key": "EMA9_PULLBACK",
                    "label": "15m EMA-9 Pullback",
                    "sl_anchor": max(h, ema9_val + 0.25 * atr_safe),
                    "sl_label": f"Above 15m EMA-9 pullback ${max(h, ema9_val):.2f}",
                })

        # 4. 15m Bearish Market Structure Shift (MSS): strong displacement close below recent 6-bar low
        if c < micro_low and bear_candle and body >= 0.45 * atr_safe:
            fired.append({
                "key": "MSS_SHIFT",
                "label": "15m Bearish Market Structure Shift (MSS)",
                "sl_anchor": max(h, micro_high),
                "sl_label": f"Above 15m MSS swing high ${max(h, micro_high):.2f}",
            })

    has_engulfing = any(f["key"] == "ENGULFING" for f in fired)
    active_set = DEFAULT_SNIPER_TRIGGERS if allowed_triggers is None else allowed_triggers
    fired = [f for f in fired if f["key"] in active_set]
    triggered = anti_chase_ok and len(fired) > 0
    primary = fired[0] if fired else None

    # Confluence boost: VWAP required, and if 2-candle Engulfing fires on the same VWAP bar, boost confidence & size
    confluence_boost = bool(
        triggered and has_engulfing and any(f["key"] == "VWAP_PULLBACK" for f in fired)
    )
    triggers_keys = [f["key"] for f in fired]
    if confluence_boost and "ENGULFING" not in triggers_keys:
        triggers_keys.append("ENGULFING")
    primary_label = (
        "15m Session VWAP Pullback + Engulfing"
        if confluence_boost
        else (primary["label"] if primary else None)
    )

    if not anti_chase_ok:
        reason = f"Anti-chase filter active (15m RSI {rsi_val:.1f} overextended for {bias_direction})."
    elif primary is not None:
        reason = f"{primary_label} confirmed in {bias_direction} 1H direction."
    else:
        reason = f"1H Bias {bias_direction} active — waiting for 15m Session VWAP Pullback."

    return {
        "triggered": triggered,
        "primary_trigger": primary_label,
        "triggers_fired": triggers_keys,
        "confluence_boost": confluence_boost,
        "anti_chase_ok": anti_chase_ok,
        "rsi_14": round(rsi_val, 1),
        "sl_anchor_price": round(float(primary["sl_anchor"]), 2) if primary else None,
        "sl_anchor_label": primary["sl_label"] if primary else None,
        "reason": reason,
    }


def evaluate_trend_continuation_ema9(
    df_15m: pd.DataFrame,
    ind_15m: pd.DataFrame,
    *,
    trend_direction: Literal["BULLISH", "BEARISH"],
    bar_idx: int = -1,
) -> dict[str, Any]:
    """
    Strictly causal Trend-Continuation 15m EMA-9 Pullback trigger.
    Only intended when 4H and 15m Regime are both TRENDING in `trend_direction`
    and the 1H ML model is not actively opposing.
    """
    n = len(df_15m)
    pos = n + bar_idx if bar_idx < 0 else bar_idx
    if pos < 15 or pos >= n or "ema_9" not in ind_15m or pd.isna(ind_15m["ema_9"].iloc[pos]):
        return {"triggered": False, "primary_trigger": None, "sl_anchor_price": None, "sl_anchor_label": None}

    o = float(df_15m["open"].iloc[pos])
    h = float(df_15m["high"].iloc[pos])
    l = float(df_15m["low"].iloc[pos])
    c = float(df_15m["close"].iloc[pos])
    body = abs(c - o)
    atr_val = float(ind_15m["atr_14"].iloc[pos]) if "atr_14" in ind_15m and pd.notna(ind_15m["atr_14"].iloc[pos]) else max(h - l, 1.5)
    atr_safe = max(atr_val, 1.0)
    ema9 = float(ind_15m["ema_9"].iloc[pos])

    if trend_direction == "BULLISH":
        if l <= ema9 + 0.35 * atr_safe and c > ema9 and c > o and body >= 0.35 * atr_safe:
            anc = round(min(l, ema9 - 0.25 * atr_safe), 2)
            return {
                "triggered": True,
                "primary_trigger": "Trend-Continuation 15m EMA-9 Pullback",
                "sl_anchor_price": anc,
                "sl_anchor_label": f"Below 15m EMA-9 pullback ${anc:.2f}",
            }
    else:
        if h >= ema9 - 0.35 * atr_safe and c < ema9 and c < o and body >= 0.35 * atr_safe:
            anc = round(max(h, ema9 + 0.25 * atr_safe), 2)
            return {
                "triggered": True,
                "primary_trigger": "Trend-Continuation 15m EMA-9 Pullback",
                "sl_anchor_price": anc,
                "sl_anchor_label": f"Above 15m EMA-9 pullback ${anc:.2f}",
            }
    return {"triggered": False, "primary_trigger": None, "sl_anchor_price": None, "sl_anchor_label": None}
