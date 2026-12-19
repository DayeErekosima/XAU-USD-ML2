from __future__ import annotations

import numpy as np
import pandas as pd


def classify_market_regime(df: pd.DataFrame, ind: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal market regime classifier for EUR/USD (scale-invariant)."""
    ret = df["close"].pct_change().fillna(0.0)
    ewma_vol = ret.ewm(span=20, adjust=False).std().fillna(0.0) * 100.0
    vol_pct_rank = ewma_vol.rolling(200, min_periods=30).rank(pct=True).fillna(0.5) * 100.0

    adx = ind["adx_14"].fillna(20.0).to_numpy(dtype=float)
    e20 = ind["ema_20"].to_numpy(dtype=float)
    e50 = ind["ema_50"].to_numpy(dtype=float)
    vp = vol_pct_rank.to_numpy(dtype=float)

    primaries: list[str] = []
    for i in range(len(df)):
        if adx[i] >= 25.0 and e20[i] > e50[i]:
            primaries.append("TRENDING_BULLISH")
        elif adx[i] >= 25.0 and e20[i] < e50[i]:
            primaries.append("TRENDING_BEARISH")
        elif vp[i] >= 88.0:
            primaries.append("HIGH_VOLATILITY")
        elif vp[i] <= 18.0:
            primaries.append("LOW_VOLATILITY")
        else:
            primaries.append("SIDEWAYS")

    return pd.DataFrame(
        {
            "primary_regime": primaries,
            "ewma_vol_pct": ewma_vol.round(4),
            "vol_percentile": vol_pct_rank.round(1),
        },
        index=df.index,
    )
