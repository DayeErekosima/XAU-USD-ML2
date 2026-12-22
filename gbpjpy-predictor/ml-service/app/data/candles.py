from __future__ import annotations

from typing import Literal

import pandas as pd

from app.data.oanda_backfill import backfill_timeframe, candle_path


def load_candles(
    tf: Literal["15min", "1h", "4h", "1d"],
    *,
    limit: int | None = None,
    refresh_live: bool = False,
) -> pd.DataFrame:
    p = candle_path(tf)
    if refresh_live or not p.exists():
        df = backfill_timeframe(tf, incremental=True)
    else:
        df = pd.read_pickle(p)
    if limit is not None and len(df) > limit:
        df = df.iloc[-limit:].copy()
    return df
