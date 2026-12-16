from __future__ import annotations

from typing import Any, Literal

import pandas as pd
from fastapi import APIRouter, Depends, Query

from app.config import get_settings
from app.data.candles import load_candles
from app.envelope import ok_response
from app.indicators.engine import compute_indicators
from app.security import require_service_token
from app.structure.market_structure import analyze_structure_and_levels
from app.structure.mtf import compute_mtf_alignment
from app.structure.patterns import detect_candlestick_patterns
from app.structure.regime import classify_market_regime, regime_summary_at_latest

router = APIRouter(prefix="/v1/analysis", tags=["analysis"], dependencies=[Depends(require_service_token)])


def _map_struct_trend(state: str) -> str:
    if state == "UPTREND":
        return "BULLISH"
    if state == "DOWNTREND":
        return "BEARISH"
    if state == "RANGE":
        return "RANGING"
    return "UNKNOWN"


def _map_alignment(raw: str) -> str:
    if raw == "WEAK_BULLISH":
        return "BULLISH"
    if raw == "WEAK_BEARISH":
        return "BEARISH"
    if raw in ("STRONG_BULLISH", "BULLISH", "MIXED", "BEARISH", "STRONG_BEARISH"):
        return raw
    return "UNKNOWN"


def _clean_num(v: Any) -> float | None:
    if v is None or pd.isna(v):
        return None
    f = float(v)
    return None if (f != f or abs(f) == float("inf")) else round(f, 4)


@router.get("/mtf")
def get_mtf():
    settings = get_settings()
    df_15m = load_candles("15min", limit=260)
    df_1h = load_candles("1h", limit=260)
    df_4h = load_candles("4h", limit=260)
    df_1d = load_candles("1d", limit=260)
    raw = compute_mtf_alignment(df_15m, df_1h, df_4h, df_1d)

    tf_frames = {"15min": df_15m, "1h": df_1h, "4h": df_4h, "1d": df_1d}
    tf_array = []
    for tf_name in ("15min", "1h", "4h", "1d"):
        t_info = raw.get("timeframes", {}).get(tf_name, {})
        df_tf = tf_frames[tf_name]
        rsi_val, adx_val, st_str = None, None, None
        if not df_tf.empty:
            ind_tf, _ = compute_indicators(df_tf.iloc[-120:], timeframe=tf_name, assumed_spread_usd=settings.ASSUMED_SPREAD_USD)
            last = ind_tf.iloc[-1]
            rsi_val = _clean_num(last.get("rsi_14"))
            adx_val = _clean_num(last.get("adx_14"))
            st_dir = _clean_num(last.get("supertrend_dir"))
            st_str = "BULLISH" if st_dir == 1.0 else ("BEARISH" if st_dir == -1.0 else None)
        tf_array.append(
            {
                "timeframe": tf_name,
                "trend_score": t_info.get("score"),
                "bias": t_info.get("direction", "UNKNOWN"),
                "ema_alignment": t_info.get("direction", "NEUTRAL"),
                "rsi_14": rsi_val,
                "adx_14": adx_val,
                "supertrend": st_str,
                "regime": None,
                "as_of_candle": t_info.get("as_of_candle"),
            }
        )

    countertrend = bool(raw.get("countertrend_15m") or raw.get("countertrend_1h"))
    return ok_response(
        {
            "as_of_candle": raw.get("as_of_candle"),
            "overall_alignment": _map_alignment(str(raw.get("alignment", "UNKNOWN"))),
            "alignment_score": raw.get("composite_score"),
            "daily_bias": raw.get("daily_trend", "UNKNOWN"),
            "countertrend_alert": countertrend,
            "countertrend_message": "Short-term intraday trend opposes higher-timeframe bias." if countertrend else None,
            "timeframes": tf_array,
        },
        as_of=raw.get("as_of_candle"),
    )


@router.get("/structure")
def get_structure(timeframe: Literal["15min", "1h", "4h", "1d"] = Query(default="15min")):
    settings = get_settings()
    df = load_candles(timeframe, limit=300)
    df_1d = load_candles("1d", limit=30) if timeframe != "1d" else df
    ind, _ = compute_indicators(df, timeframe=timeframe, assumed_spread_usd=settings.ASSUMED_SPREAD_USD)
    struct = analyze_structure_and_levels(df, ind, timeframe=timeframe, df_1d=df_1d)
    swings = [
        {"timestamp": s["as_of_candle"], "price": float(s["price"]), "kind": s["label"]}
        for s in struct.get("swings", [])
    ]
    breaks = [
        {
            "timestamp": b["as_of_candle"],
            "kind": "BOS",
            "direction": "BULLISH" if "BULLISH" in b["type"] else "BEARISH",
            "level": float(b["level"]),
        }
        for b in struct.get("breakouts", [])
    ]
    return ok_response(
        {
            "timeframe": timeframe,
            "as_of_candle": struct.get("as_of_candle"),
            "trend": _map_struct_trend(str(struct.get("structure_state", "RANGE"))),
            "swings": swings,
            "breaks": breaks,
        },
        as_of=struct.get("as_of_candle"),
    )


@router.get("/levels")
def get_levels(timeframe: Literal["15min", "1h", "4h", "1d"] = Query(default="15min")):
    settings = get_settings()
    df = load_candles(timeframe, limit=300)
    df_1d = load_candles("1d", limit=30) if timeframe != "1d" else df
    ind, _ = compute_indicators(df, timeframe=timeframe, assumed_spread_usd=settings.ASSUMED_SPREAD_USD)
    struct = analyze_structure_and_levels(df, ind, timeframe=timeframe, df_1d=df_1d)
    pdh_pdl = struct.get("pdh_pdl") or {}
    levels = [
        {
            "kind": lvl["kind"],
            "price": float(lvl["level"]),
            "touches": int(lvl.get("touches", 1)),
            "timeframe": timeframe,
        }
        for lvl in struct.get("sr_levels", [])
    ]
    if pdh_pdl.get("pdh") is not None:
        levels.append({"kind": "PDH", "price": float(pdh_pdl["pdh"]), "timeframe": "1d", "label": "PDH"})
    if pdh_pdl.get("pdl") is not None:
        levels.append({"kind": "PDL", "price": float(pdh_pdl["pdl"]), "timeframe": "1d", "label": "PDL"})
    zones = [
        {
            "kind": z["type"],
            "low": float(z["low"]),
            "high": float(z["high"]),
            "created_at": z["as_of_candle"],
            "mitigated": z.get("status") != "FRESH",
        }
        for z in struct.get("zones", [])
    ]
    return ok_response(
        {
            "timeframe": timeframe,
            "as_of_candle": struct.get("as_of_candle"),
            "pdh": pdh_pdl.get("pdh"),
            "pdl": pdh_pdl.get("pdl"),
            "levels": levels,
            "zones": zones,
        },
        as_of=struct.get("as_of_candle"),
    )


@router.get("/patterns")
def get_patterns(
    timeframe: Literal["15min", "1h", "4h", "1d"] = Query(default="15min"),
    limit: int = Query(default=200, ge=20, le=1000),
):
    settings = get_settings()
    df = load_candles(timeframe, limit=limit)
    ind, _ = compute_indicators(df, timeframe=timeframe, assumed_spread_usd=settings.ASSUMED_SPREAD_USD)
    raw_patterns = detect_candlestick_patterns(df, ind["atr_14"], timeframe=timeframe)
    formatted = [
        {
            "timestamp": p["as_of_candle"],
            "timeframe": timeframe,
            "pattern": p["pattern"],
            "direction": p["direction"],
            "strength": p["strength"],
        }
        for p in raw_patterns[-30:]
    ]
    as_of = df.index[-1].isoformat().replace("+00:00", "Z") if not df.empty else None
    return ok_response({"timeframe": timeframe, "patterns": formatted}, as_of=as_of)


@router.get("/regime/series")
def get_regime_series(
    timeframe: Literal["15min", "1h", "4h", "1d"] = Query(default="15min"),
    limit: int = Query(default=200, ge=30, le=1000),
):
    settings = get_settings()
    df = load_candles(timeframe, limit=limit, warmup_bars=220)
    ind, _ = compute_indicators(df, timeframe=timeframe, assumed_spread_usd=settings.ASSUMED_SPREAD_USD)
    reg_df = classify_market_regime(df, ind).iloc[-limit:]
    rows = [
        {
            "timestamp": ts.isoformat().replace("+00:00", "Z"),
            "regime": str(r["primary_regime"]),
            "volatility_state": "HIGH" if (pd.notna(r["vol_percentile"]) and float(r["vol_percentile"]) >= 80) else "NORMAL",
            "trend_strength": _clean_num(ind.loc[ts, "adx_14"]) if ts in ind.index else None,
        }
        for ts, r in reg_df.iterrows()
    ]
    return ok_response(
        {
            "timeframe": timeframe,
            "current_regime": rows[-1]["regime"] if rows else None,
            "series": rows,
        },
        as_of=rows[-1]["timestamp"] if rows else None,
    )


@router.get("/snapshot")
def get_analysis_snapshot(timeframe: Literal["15min", "1h"] = Query(default="15min")):
    settings = get_settings()
    df = load_candles(timeframe, limit=300, warmup_bars=220)
    df_1d = load_candles("1d", limit=30)
    ind, _ = compute_indicators(df, timeframe=timeframe, assumed_spread_usd=settings.ASSUMED_SPREAD_USD)
    struct = analyze_structure_and_levels(df.iloc[-300:], ind.iloc[-300:], timeframe=timeframe, df_1d=df_1d)
    reg = regime_summary_at_latest(classify_market_regime(df, ind))
    last = ind.iloc[-1]
    ind_values = {col: _clean_num(last[col]) for col in ind.columns}
    vol_type = "tick" if ("volume_type" in df.columns and (df["volume_type"] == "tick").any()) else "none"
    struct_trend = _map_struct_trend(str(struct.get("structure_state", "RANGE")))
    ema9, ema20 = ind_values.get("ema_9"), ind_values.get("ema_20")
    trend_bias = "BULLISH" if (ema9 and ema20 and ema9 > ema20) else ("BEARISH" if (ema9 and ema20 and ema9 < ema20) else "NEUTRAL")
    as_of = df.index[-1].isoformat().replace("+00:00", "Z") if not df.empty else None

    return ok_response(
        {
            "timeframe": timeframe,
            "as_of_candle": as_of,
            "regime": reg["primary"],
            "volatility_regime": f"{reg['vol_percentile']}th pct" if reg.get("vol_percentile") is not None else None,
            "trend_bias": trend_bias,
            "indicators": ind_values,
            "volume_type": vol_type,
            "structure_trend": struct_trend,
            "nearest_support": struct["nearest_support"]["level"] if struct.get("nearest_support") else None,
            "nearest_resistance": struct["nearest_resistance"]["level"] if struct.get("nearest_resistance") else None,
        },
        as_of=as_of,
    )
