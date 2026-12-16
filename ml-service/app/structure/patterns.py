from __future__ import annotations

from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

from app.data.candles import TIMEFRAME_DELTA


def detect_candlestick_patterns(
    df: pd.DataFrame,
    atr: pd.Series,
    *,
    timeframe: str = "15min",
) -> list[dict[str, Any]]:
    """
    Vectorised, strictly causal candlestick pattern detection.
    Each pattern's `available_at` equals the close timestamp of the final candle in the pattern.
    """
    if df.empty or len(df) < 3:
        return []

    o = df["open"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    a = atr.to_numpy(dtype=float)
    idx = df.index
    delta: timedelta = TIMEFRAME_DELTA.get(timeframe, timedelta(minutes=15))

    rng = np.maximum(h - l, 1e-9)
    body = np.abs(c - o)
    body_ratio = body / rng
    upper_wick = h - np.maximum(o, c)
    lower_wick = np.minimum(o, c) - l
    bull = c > o
    bear = c < o

    events: list[dict[str, Any]] = []

    def add(i: int, name: str, direction: str, strength: float) -> None:
        ts = idx[i]
        avail = ts + delta
        events.append(
            {
                "as_of_candle": ts.isoformat().replace("+00:00", "Z"),
                "available_at": avail.isoformat().replace("+00:00", "Z"),
                "pattern": name,
                "direction": direction,
                "strength": round(float(np.clip(strength, 0.0, 1.0)), 3),
            }
        )

    for i in range(2, len(df)):
        atr_i = a[i] if not np.isnan(a[i]) and a[i] > 0 else rng[i]

        # Doji
        if body_ratio[i] <= 0.12 and rng[i] >= 0.35 * atr_i:
            add(i, "DOJI", "NEUTRAL", 1.0 - body_ratio[i] / 0.12)

        # Hammer / Bullish Pin Bar
        if lower_wick[i] >= 2.0 * np.maximum(body[i], 0.05 * rng[i]) and upper_wick[i] <= 0.25 * rng[i] and rng[i] >= 0.5 * atr_i:
            name = "BULLISH_PIN_BAR" if lower_wick[i] / rng[i] >= 0.65 else "HAMMER"
            add(i, name, "BULLISH", min(1.0, (lower_wick[i] / rng[i]) * (rng[i] / atr_i)))

        # Shooting Star / Bearish Pin Bar
        if upper_wick[i] >= 2.0 * np.maximum(body[i], 0.05 * rng[i]) and lower_wick[i] <= 0.25 * rng[i] and rng[i] >= 0.5 * atr_i:
            name = "BEARISH_PIN_BAR" if upper_wick[i] / rng[i] >= 0.65 else "SHOOTING_STAR"
            add(i, name, "BEARISH", min(1.0, (upper_wick[i] / rng[i]) * (rng[i] / atr_i)))

        # Inside Bar
        if h[i] <= h[i - 1] and l[i] >= l[i - 1] and rng[i - 1] > 0:
            add(i, "INSIDE_BAR", "NEUTRAL", 1.0 - (rng[i] / rng[i - 1]))

        # Bullish Engulfing
        if bear[i - 1] and bull[i] and o[i] <= c[i - 1] and c[i] >= o[i - 1] and body[i] > body[i - 1]:
            add(i, "BULLISH_ENGULFING", "BULLISH", min(1.0, body[i] / max(atr_i, 1e-6)))

        # Bearish Engulfing
        if bull[i - 1] and bear[i] and o[i] >= c[i - 1] and c[i] <= o[i - 1] and body[i] > body[i - 1]:
            add(i, "BEARISH_ENGULFING", "BEARISH", min(1.0, body[i] / max(atr_i, 1e-6)))

        # Morning Star (3-bar)
        if (
            bear[i - 2]
            and body_ratio[i - 2] >= 0.45
            and body_ratio[i - 1] <= 0.30
            and bull[i]
            and c[i] >= (o[i - 2] + c[i - 2]) / 2.0
        ):
            add(i, "MORNING_STAR", "BULLISH", min(1.0, body[i] / max(atr_i, 1e-6)))

        # Evening Star (3-bar)
        if (
            bull[i - 2]
            and body_ratio[i - 2] >= 0.45
            and body_ratio[i - 1] <= 0.30
            and bear[i]
            and c[i] <= (o[i - 2] + c[i - 2]) / 2.0
        ):
            add(i, "EVENING_STAR", "BEARISH", min(1.0, body[i] / max(atr_i, 1e-6)))

    return events
