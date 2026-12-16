from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.indicators.engine import compute_indicators


def _single_tf_trend_score(df: pd.DataFrame, timeframe: str) -> dict[str, Any]:
    if df.empty or len(df) < 25:
        return {
            "timeframe": timeframe,
            "score": 0.0,
            "direction": "NEUTRAL",
            "as_of_candle": None,
            "available_at": None,
            "components": {},
        }

    ind, _ = compute_indicators(df, timeframe=timeframe)
    last = ind.iloc[-1]
    close = float(df["close"].iloc[-1])
    atr = float(last["atr_14"]) if pd.notna(last.get("atr_14")) and last["atr_14"] > 0 else 1.0

    # 1) EMA stack alignment (-1 .. +1)
    ema_checks = []
    for fast, slow in (("ema_9", "ema_20"), ("ema_20", "ema_50"), ("ema_50", "ema_100")):
        if pd.notna(last.get(fast)) and pd.notna(last.get(slow)):
            ema_checks.append(1.0 if last[fast] > last[slow] else -1.0)
    ema_score = float(np.mean(ema_checks)) if ema_checks else 0.0

    # 2) EMA20 slope normalised by ATR
    if "ema_20" in ind and len(ind) >= 6 and pd.notna(ind["ema_20"].iloc[-1]) and pd.notna(ind["ema_20"].iloc[-6]):
        slope = float((ind["ema_20"].iloc[-1] - ind["ema_20"].iloc[-6]) / (5.0 * atr))
        slope_score = float(np.tanh(slope * 3.0))
    else:
        slope_score = 0.0

    # 3) ADX + DI direction
    if pd.notna(last.get("adx_14")) and pd.notna(last.get("plus_di_14")) and pd.notna(last.get("minus_di_14")):
        adx_weight = min(1.0, float(last["adx_14"]) / 35.0)
        di_dir = 1.0 if last["plus_di_14"] > last["minus_di_14"] else -1.0
        adx_score = adx_weight * di_dir
    else:
        adx_score = 0.0

    # 4) Supertrend direction
    st_score = float(last["supertrend_dir"]) if pd.notna(last.get("supertrend_dir")) else 0.0

    score = float(np.clip(0.35 * ema_score + 0.25 * slope_score + 0.20 * adx_score + 0.20 * st_score, -1.0, 1.0))
    direction = "BULLISH" if score >= 0.20 else ("BEARISH" if score <= -0.20 else "NEUTRAL")
    as_of = df.index[-1].isoformat().replace("+00:00", "Z")
    avail = df["available_at"].iloc[-1].isoformat().replace("+00:00", "Z") if "available_at" in df.columns else as_of

    return {
        "timeframe": timeframe,
        "score": round(score, 3),
        "direction": direction,
        "close": round(close, 3),
        "as_of_candle": as_of,
        "available_at": avail,
        "components": {
            "ema_stack": round(ema_score, 3),
            "ema_slope": round(slope_score, 3),
            "adx_di": round(adx_score, 3),
            "supertrend": round(st_score, 3),
        },
    }


def compute_mtf_alignment(
    df_15m: pd.DataFrame,
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame,
    df_1d: pd.DataFrame,
) -> dict[str, Any]:
    """
    4-Timeframe Institutional Context (15m, 1h, 4h, 1d Daily).
    Strictly filters higher-timeframe frames so ONLY bars with `available_at <= close(latest 15m)` are included!
    """
    if df_15m.empty:
        return {"alignment": "MIXED", "timeframes": {}, "daily_trend": "NEUTRAL", "hourly_trend": "NEUTRAL"}

    as_of_close = df_15m["available_at"].iloc[-1]

    def _completed_only(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty or "available_at" not in df.columns:
            return df
        return df[df["available_at"] <= as_of_close]

    t15 = _single_tf_trend_score(df_15m, "15min")
    t1h = _single_tf_trend_score(_completed_only(df_1h), "1h")
    t4h = _single_tf_trend_score(_completed_only(df_4h), "4h")
    t1d = _single_tf_trend_score(_completed_only(df_1d), "1d")

    composite = 0.20 * t15["score"] + 0.30 * t1h["score"] + 0.25 * t4h["score"] + 0.25 * t1d["score"]
    if composite >= 0.50:
        alignment = "STRONG_BULLISH"
    elif composite >= 0.18:
        alignment = "WEAK_BULLISH"
    elif composite <= -0.50:
        alignment = "STRONG_BEARISH"
    elif composite <= -0.18:
        alignment = "WEAK_BEARISH"
    else:
        alignment = "MIXED"

    countertrend_15m = (t15["direction"] == "BULLISH" and t4h["direction"] == "BEARISH") or (
        t15["direction"] == "BEARISH" and t4h["direction"] == "BULLISH"
    )
    countertrend_1h = (t1h["direction"] == "BULLISH" and t1d["direction"] == "BEARISH") or (
        t1h["direction"] == "BEARISH" and t1d["direction"] == "BULLISH"
    )

    return {
        "as_of_candle": t15["as_of_candle"],
        "available_at": t15["available_at"],
        "composite_score": round(composite, 3),
        "alignment": alignment,
        "daily_trend": t1d["direction"],
        "hourly_trend": t1h["direction"],
        "countertrend_15m": bool(countertrend_15m),
        "countertrend_1h": bool(countertrend_1h),
        "timeframes": {
            "15min": t15,
            "1h": t1h,
            "4h": t4h,
            "1d": t1d,
        },
    }
