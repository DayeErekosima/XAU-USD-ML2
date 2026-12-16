# Test-only deterministic synthetic OHLCV fixtures (NEVER imported by runtime code)
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def synthetic_15m_df() -> pd.DataFrame:
    """350 synthetic 15min XAU/USD-like bars with tick volume for unit & no-look-ahead tests."""
    rng = np.random.default_rng(42)
    n = 450
    start = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
    idx = pd.DatetimeIndex([start + timedelta(minutes=15 * i) for i in range(n)], tz="UTC")
    rets = rng.normal(0.0001, 0.0012, size=n)
    close = 2650.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[2650.0], close[:-1]])
    spread_w = rng.uniform(0.5, 2.5, size=n)
    high = np.maximum(open_, close) + spread_w
    low = np.minimum(open_, close) - rng.uniform(0.5, 2.5, size=n)
    vol = rng.integers(80, 900, size=n).astype(float)
    df = pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "spread_close": rng.uniform(0.2, 0.5, size=n),
            "volume": vol,
            "volume_type": "tick",
            "available_at": idx + timedelta(minutes=15),
        },
        index=idx,
    )
    return df
