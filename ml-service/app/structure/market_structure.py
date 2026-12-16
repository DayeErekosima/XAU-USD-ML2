from __future__ import annotations

from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

from app.data.candles import TIMEFRAME_DELTA


def detect_confirmed_swings(
    df: pd.DataFrame,
    *,
    timeframe: str = "15min",
    left: int = 3,
    right: int = 3,
) -> list[dict[str, Any]]:
    """
    Fractal swing detector with explicit confirmation lag.
    A swing at bar `i` is ONLY known after `i + right` closes -> `available_at = close(i + right)`.
    Guarantees zero look-ahead when filtered by `available_at <= t`.
    """
    n = len(df)
    if n < left + right + 1:
        return []

    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    idx = df.index
    delta: timedelta = TIMEFRAME_DELTA.get(timeframe, timedelta(minutes=15))

    swings: list[dict[str, Any]] = []
    last_high: float | None = None
    last_low: float | None = None

    for i in range(left, n - right):
        win_h = highs[i - left : i + right + 1]
        win_l = lows[i - left : i + right + 1]
        confirm_ts = idx[i + right] + delta

        if highs[i] == np.max(win_h) and np.sum(win_h == highs[i]) == 1:
            label = "HH" if (last_high is None or highs[i] > last_high) else "LH"
            last_high = float(highs[i])
            swings.append(
                {
                    "type": "HIGH",
                    "label": label,
                    "price": round(float(highs[i]), 3),
                    "as_of_candle": idx[i].isoformat().replace("+00:00", "Z"),
                    "available_at": confirm_ts.isoformat().replace("+00:00", "Z"),
                }
            )
        if lows[i] == np.min(win_l) and np.sum(win_l == lows[i]) == 1:
            label = "HL" if (last_low is None or lows[i] > last_low) else "LL"
            last_low = float(lows[i])
            swings.append(
                {
                    "type": "LOW",
                    "label": label,
                    "price": round(float(lows[i]), 3),
                    "as_of_candle": idx[i].isoformat().replace("+00:00", "Z"),
                    "available_at": confirm_ts.isoformat().replace("+00:00", "Z"),
                }
            )

    return swings


def analyze_structure_and_levels(
    df: pd.DataFrame,
    indicators: pd.DataFrame,
    *,
    timeframe: str = "15min",
    df_1d: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """
    Computes strictly causal market structure (UPTREND/DOWNTREND/RANGE, BOS/CHoCH),
    S/R clusters, PDH/PDL, dynamic S/R, supply/demand zones, psychological levels, and breakouts.
    """
    if df.empty:
        return {
            "structure_state": "RANGE",
            "swings": [],
            "nearest_support": None,
            "nearest_resistance": None,
            "zones": [],
            "psychological_levels": [],
            "pdh_pdl": None,
            "breakouts": [],
        }

    swings = detect_confirmed_swings(df, timeframe=timeframe, left=3, right=3)
    last_price = float(df["close"].iloc[-1])
    atr_val = float(indicators["atr_14"].iloc[-1]) if "atr_14" in indicators and pd.notna(indicators["atr_14"].iloc[-1]) else max(1.0, last_price * 0.001)
    as_of_iso = df.index[-1].isoformat().replace("+00:00", "Z")
    avail_iso = (df.index[-1] + TIMEFRAME_DELTA.get(timeframe, timedelta(minutes=15))).isoformat().replace("+00:00", "Z")

    # Structure state from last 2 confirmed highs & lows
    recent_highs = [s for s in swings if s["type"] == "HIGH"][-2:]
    recent_lows = [s for s in swings if s["type"] == "LOW"][-2:]
    if recent_highs and recent_lows:
        h_lbl = recent_highs[-1]["label"]
        l_lbl = recent_lows[-1]["label"]
        if h_lbl == "HH" and l_lbl == "HL":
            structure_state = "UPTREND"
        elif h_lbl == "LH" and l_lbl == "LL":
            structure_state = "DOWNTREND"
        else:
            structure_state = "RANGE"
    else:
        structure_state = "RANGE"

    # Cluster swing prices into S/R zones (tolerance = 0.6 * ATR)
    tol = max(0.5, 0.6 * atr_val)
    clusters: list[dict[str, Any]] = []
    for s in swings[-60:]:
        placed = False
        for cl in clusters:
            if abs(cl["level"] - s["price"]) <= tol:
                cl["touches"] += 1
                cl["level"] = round((cl["level"] * (cl["touches"] - 1) + s["price"]) / cl["touches"], 2)
                cl["last_touch"] = s["as_of_candle"]
                cl["available_at"] = max(cl["available_at"], s["available_at"])
                placed = True
                break
        if not placed:
            clusters.append(
                {
                    "level": round(s["price"], 2),
                    "touches": 1,
                    "kind": "RESISTANCE" if s["price"] > last_price else "SUPPORT",
                    "last_touch": s["as_of_candle"],
                    "available_at": s["available_at"],
                }
            )

    for cl in clusters:
        cl["kind"] = "RESISTANCE" if cl["level"] >= last_price else "SUPPORT"
        cl["distance_usd"] = round(cl["level"] - last_price, 2)
        cl["distance_atr"] = round((cl["level"] - last_price) / max(atr_val, 1e-6), 2)

    supports = sorted([c for c in clusters if c["level"] < last_price], key=lambda x: last_price - x["level"])
    resistances = sorted([c for c in clusters if c["level"] >= last_price], key=lambda x: x["level"] - last_price)

    # Previous Day High / Low (PDH / PDL) from strictly completed 1d bars with available_at <= avail_iso
    pdh_pdl = None
    if df_1d is not None and not df_1d.empty:
        completed_1d = df_1d[df_1d["available_at"] <= pd.Timestamp(avail_iso)]
        if not completed_1d.empty:
            prev_day = completed_1d.iloc[-1]
            pdh_pdl = {
                "pdh": round(float(prev_day["high"]), 2),
                "pdl": round(float(prev_day["low"]), 2),
                "pdc": round(float(prev_day["close"]), 2),
                "as_of_day": completed_1d.index[-1].isoformat().replace("+00:00", "Z"),
                "available_at": prev_day["available_at"].isoformat().replace("+00:00", "Z"),
            }

    # Supply/Demand zones (base bar preceding an impulsive > 1.8*ATR move)
    zones: list[dict[str, Any]] = []
    if len(df) >= 20:
        tail = df.iloc[-120:]
        tail_atr = indicators["atr_14"].reindex(tail.index).fillna(atr_val)
        c_arr = tail["close"].to_numpy(dtype=float)
        o_arr = tail["open"].to_numpy(dtype=float)
        h_arr = tail["high"].to_numpy(dtype=float)
        l_arr = tail["low"].to_numpy(dtype=float)
        a_arr = tail_atr.to_numpy(dtype=float)
        for i in range(1, len(tail)):
            move = c_arr[i] - o_arr[i]
            if abs(move) >= 1.8 * max(a_arr[i], 0.5):
                z_low = float(min(o_arr[i - 1], c_arr[i - 1], l_arr[i - 1]))
                z_high = float(max(o_arr[i - 1], c_arr[i - 1], h_arr[i - 1]))
                z_type = "DEMAND" if move > 0 else "SUPPLY"
                # Check if subsequent completed bars tested/broke zone
                future_c = c_arr[i + 1 :]
                status = "FRESH"
                if len(future_c) > 0:
                    if z_type == "DEMAND" and np.any(future_c < z_low):
                        status = "BROKEN"
                    elif z_type == "SUPPLY" and np.any(future_c > z_high):
                        status = "BROKEN"
                    elif np.any((future_c >= z_low) & (future_c <= z_high)):
                        status = "TESTED"
                zones.append(
                    {
                        "type": z_type,
                        "low": round(z_low, 2),
                        "high": round(z_high, 2),
                        "status": status,
                        "as_of_candle": tail.index[i].isoformat().replace("+00:00", "Z"),
                        "available_at": (tail.index[i] + TIMEFRAME_DELTA.get(timeframe, timedelta(minutes=15))).isoformat().replace("+00:00", "Z"),
                    }
                )

    # Psychological round numbers within ±3 ATR
    psych: list[dict[str, Any]] = []
    step = 10.0 if atr_val >= 3.0 else 5.0
    low_bound = np.floor((last_price - 3.0 * atr_val) / step) * step
    high_bound = np.ceil((last_price + 3.0 * atr_val) / step) * step
    lvl = low_bound
    while lvl <= high_bound:
        weight = 1.0 if lvl % 100 == 0 else (0.8 if lvl % 50 == 0 else (0.6 if lvl % 25 == 0 else 0.4))
        psych.append({"level": round(float(lvl), 2), "weight": weight, "distance_usd": round(float(lvl - last_price), 2)})
        lvl += step

    # Breakout / False breakout detection on latest bar against nearest S/R
    breakouts: list[dict[str, Any]] = []
    if len(df) >= 3 and resistances and supports:
        res_lvl = resistances[0]["level"]
        sup_lvl = supports[0]["level"]
        c_now = float(df["close"].iloc[-1])
        c_prev = float(df["close"].iloc[-2])
        if c_prev <= res_lvl and c_now > res_lvl + 0.25 * atr_val:
            breakouts.append({"type": "BULLISH_BREAKOUT", "level": res_lvl, "as_of_candle": as_of_iso, "available_at": avail_iso})
        elif c_prev >= sup_lvl and c_now < sup_lvl - 0.25 * atr_val:
            breakouts.append({"type": "BEARISH_BREAKOUT", "level": sup_lvl, "as_of_candle": as_of_iso, "available_at": avail_iso})

    return {
        "as_of_candle": as_of_iso,
        "available_at": avail_iso,
        "structure_state": structure_state,
        "swings": swings[-20:],
        "nearest_support": supports[0] if supports else None,
        "nearest_resistance": resistances[0] if resistances else None,
        "sr_levels": (supports[:4] + resistances[:4]),
        "zones": [z for z in zones if z["status"] != "BROKEN"][-8:],
        "psychological_levels": psych,
        "pdh_pdl": pdh_pdl,
        "breakouts": breakouts,
    }
