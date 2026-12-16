from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Literal

import numpy as np
import pandas as pd
from sqlalchemy import text

from app.data.calendar import trading_day_open_utc
from app.db import get_engine

Timeframe = Literal["15min", "1h", "4h", "1d"]

TIMEFRAME_DELTA: dict[str, timedelta] = {
    "15min": timedelta(minutes=15),
    "1h": timedelta(hours=1),
    "4h": timedelta(hours=4),
    "1d": timedelta(hours=24),
}


def aggregate_candles(
    df_15m: pd.DataFrame,
    target_tf: Literal["1h", "4h", "1d"],
    as_of_utc: datetime | None = None,
) -> pd.DataFrame:
    """
    Deterministically aggregates completed 15min candles into 1h, 4h (UTC-aligned) or 1d (17:00 NY aligned).
    STRICT NO-LOOK-AHEAD: only buckets whose end timestamp <= as_of_utc are returned!
    """
    if df_15m.empty:
        return pd.DataFrame(
            columns=["open", "high", "low", "close", "spread_close", "volume", "volume_type", "constituents", "partial", "available_at"]
        )

    df = df_15m.sort_index().copy()
    if as_of_utc is None:
        as_of_utc = df.index[-1].to_pydatetime() + timedelta(minutes=15)

    if target_tf in ("1h", "4h"):
        freq = "1h" if target_tf == "1h" else "4h"
        expected_bars = 4 if target_tf == "1h" else 16
        delta = TIMEFRAME_DELTA[target_tf]
        bucket = df.index.floor(freq)
    else:
        expected_bars = 92
        delta = timedelta(hours=24)
        bucket = pd.DatetimeIndex([trading_day_open_utc(ts.to_pydatetime()) for ts in df.index])

    df["_bucket"] = bucket
    grouped = df.groupby("_bucket", sort=True)

    rows = []
    for b_ts, grp in grouped:
        b_dt = pd.Timestamp(b_ts).tz_convert(timezone.utc).to_pydatetime()
        bucket_end = b_dt + delta
        if bucket_end > as_of_utc:
            # Exclude currently forming higher-timeframe bucket!
            continue
        has_vol = grp["volume"].notna().any()
        vol_sum = float(grp["volume"].dropna().sum()) if has_vol else np.nan
        vol_type = "tick" if has_vol else "none"
        spread_vals = grp["spread_close"].dropna()
        spread_close = float(spread_vals.iloc[-1]) if len(spread_vals) > 0 else np.nan
        rows.append(
            {
                "timestamp": pd.Timestamp(b_dt),
                "open": float(grp["open"].iloc[0]),
                "high": float(grp["high"].max()),
                "low": float(grp["low"].min()),
                "close": float(grp["close"].iloc[-1]),
                "spread_close": spread_close,
                "volume": vol_sum,
                "volume_type": vol_type,
                "constituents": int(len(grp)),
                "partial": bool(len(grp) < expected_bars),
                "available_at": pd.Timestamp(bucket_end),
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=["open", "high", "low", "close", "spread_close", "volume", "volume_type", "constituents", "partial", "available_at"]
        )

    out = pd.DataFrame(rows).set_index("timestamp")
    out.index = pd.DatetimeIndex(out.index, tz="UTC")
    return out


def load_stored_candles(
    stored_tf: Literal["15min", "1d"],
    *,
    start: datetime | None = None,
    end: datetime | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    engine = get_engine()
    if engine is None:
        raise RuntimeError("DATABASE_URL is not configured.")

    clauses = ["symbol = 'XAU/USD'", "timeframe = :tf"]
    params: dict[str, object] = {"tf": stored_tf}
    if start is not None:
        clauses.append("timestamp >= :start")
        params["start"] = start
    if end is not None:
        clauses.append("timestamp <= :end")
        params["end"] = end

    where_sql = " AND ".join(clauses)
    if limit is not None:
        sql = f"""
            SELECT timestamp, open, high, low, close, spread_close, volume, volume_type
            FROM (
                SELECT timestamp, open, high, low, close, spread_close, volume, volume_type
                FROM market_candles
                WHERE {where_sql}
                ORDER BY timestamp DESC
                LIMIT :limit
            ) sub
            ORDER BY timestamp ASC
        """
        params["limit"] = int(limit)
    else:
        sql = f"""
            SELECT timestamp, open, high, low, close, spread_close, volume, volume_type
            FROM market_candles
            WHERE {where_sql}
            ORDER BY timestamp ASC
        """

    with engine.connect() as conn:
        rows = conn.execute(text(sql), params).mappings().all()

    if not rows:
        return pd.DataFrame(
            columns=["open", "high", "low", "close", "spread_close", "volume", "volume_type", "available_at"]
        )

    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    for col in ("open", "high", "low", "close", "spread_close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.set_index("timestamp").sort_index()
    # Re-validate OHLC integrity
    valid_mask = (
        (df["open"] > 0)
        & (df["high"] >= df[["open", "close"]].max(axis=1))
        & (df["low"] <= df[["open", "close"]].min(axis=1))
        & (df["high"] >= df["low"])
    )
    df = df.loc[valid_mask].copy()
    delta = TIMEFRAME_DELTA[stored_tf]
    df["available_at"] = df.index + delta
    return df


def load_candles(
    timeframe: Timeframe,
    *,
    start: datetime | None = None,
    end: datetime | None = None,
    limit: int | None = None,
    warmup_bars: int = 0,
) -> pd.DataFrame:
    """Loads completed candles for any of 15min, 1h, 4h, 1d with optional warmup padding."""
    total_limit = (limit + warmup_bars) if limit is not None else None
    padded_start = start
    if start is not None and warmup_bars > 0:
        # Pad conservatively for weekends (multiply by 1.6)
        padded_start = start - TIMEFRAME_DELTA[timeframe] * int(warmup_bars * 1.6 + 10)

    if timeframe in ("15min", "1d"):
        return load_stored_candles(timeframe, start=padded_start, end=end, limit=total_limit)

    mult = 4 if timeframe == "1h" else 16
    raw_limit = (total_limit * mult + 16) if total_limit is not None else None
    df_15m = load_stored_candles("15min", start=padded_start, end=end, limit=raw_limit)
    as_of = end if end is not None else (df_15m.index[-1].to_pydatetime() + timedelta(minutes=15) if not df_15m.empty else None)
    agg = aggregate_candles(df_15m, timeframe, as_of_utc=as_of)
    if total_limit is not None and len(agg) > total_limit:
        agg = agg.iloc[-total_limit:]
    return agg
