from __future__ import annotations

from typing import Literal
import pandas as pd

from app.data.oanda_backfill import backfill_timeframe, parquet_path


def load_candles(
    tf: Literal["15min", "1h", "4h", "1d"],
    *,
    limit: int | None = None,
    refresh_live: bool = False,
) -> pd.DataFrame:
    path = parquet_path(tf)
    if refresh_live or not path.exists():
        df = backfill_timeframe(tf, incremental=True)
    else:
        df = pd.read_pickle(path)
    if df.empty:
        return df
    if limit is not None and len(df) > limit:
        return df.iloc[-limit:].copy()
    return df.copy()
