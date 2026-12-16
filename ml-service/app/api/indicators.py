from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

import pandas as pd
from fastapi import APIRouter, Depends, Query

from app.config import get_settings
from app.data.candles import load_candles
from app.envelope import ok_response
from app.indicators.engine import INDICATOR_CATALOG, compute_indicators
from app.security import require_service_token

router = APIRouter(prefix="/v1/indicators", tags=["indicators"], dependencies=[Depends(require_service_token)])


def _clean_float(v: Any) -> float | None:
    if v is None or pd.isna(v):
        return None
    f = float(v)
    return None if (f != f or abs(f) == float("inf")) else round(f, 6)


@router.get("/catalog")
def get_catalog():
    items = [
        {
            "name": s.name,
            "category": s.category,
            "params": s.params,
            "warmup_bars": s.warmup_bars,
            "output_columns": list(s.output_columns),
            "requires_volume": s.requires_volume,
        }
        for s in INDICATOR_CATALOG
    ]
    return ok_response({"indicators": items})


@router.get("/latest")
def get_latest_indicators(
    timeframe: Literal["15min", "1h", "4h", "1d"] = Query(default="15min"),
):
    settings = get_settings()
    df = load_candles(timeframe, limit=300)
    if df.empty:
        return ok_response(
            {"timeframe": timeframe, "as_of_candle": None, "values": {}, "availability": {}},
            data_status="UNAVAILABLE",
            notes=["No completed candles found for requested timeframe."],
        )

    ind, availability = compute_indicators(
        df, timeframe=timeframe, assumed_spread_usd=settings.ASSUMED_SPREAD_USD
    )
    last_row = ind.iloc[-1]
    values = {col: _clean_float(last_row[col]) for col in ind.columns}
    as_of = df.index[-1].isoformat().replace("+00:00", "Z")
    avail_at = df["available_at"].iloc[-1].isoformat().replace("+00:00", "Z")
    vol_type = "tick" if ("volume_type" in df.columns and (df["volume_type"] == "tick").any()) else "none"

    return ok_response(
        {
            "timeframe": timeframe,
            "as_of_candle": as_of,
            "available_at": avail_at,
            "close": _clean_float(df["close"].iloc[-1]),
            "volume_type": vol_type,
            "values": values,
            "availability": availability,
        },
        as_of=as_of,
    )


@router.get("/series")
def get_indicator_series(
    timeframe: Literal["15min", "1h", "4h", "1d"] = Query(default="15min"),
    names: str = Query(default="ema_9,ema_20,rsi_14"),
    start: datetime | None = Query(default=None),
    end: datetime | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=2000),
):
    settings = get_settings()
    requested = [n.strip() for n in names.split(",") if n.strip()]
    df = load_candles(timeframe, start=start, end=end, limit=limit, warmup_bars=220)
    if df.empty:
        return ok_response({"timeframe": timeframe, "timestamps": [], "series": {}}, data_status="UNAVAILABLE")

    ind, availability = compute_indicators(
        df, timeframe=timeframe, assumed_spread_usd=settings.ASSUMED_SPREAD_USD
    )
    if start is not None:
        ind = ind[ind.index >= pd.Timestamp(start, tz="UTC") if pd.Timestamp(start).tzinfo is None else pd.Timestamp(start)]
    if len(ind) > limit:
        ind = ind.iloc[-limit:]

    valid_cols = [c for c in requested if c in ind.columns]
    timestamps = [ts.isoformat().replace("+00:00", "Z") for ts in ind.index]
    series = {col: [_clean_float(v) for v in ind[col].tolist()] for col in valid_cols}
    points = [
        {
            "timestamp": timestamps[i],
            "values": {col: series[col][i] for col in valid_cols},
        }
        for i in range(len(timestamps))
    ]

    return ok_response(
        {
            "timeframe": timeframe,
            "names": valid_cols,
            "points": points,
            "timestamps": timestamps,
            "series": series,
            "availability": availability,
        },
        as_of=timestamps[-1] if timestamps else None,
    )
