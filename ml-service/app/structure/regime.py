from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def classify_market_regime(
    df: pd.DataFrame,
    indicators: pd.DataFrame,
) -> pd.DataFrame:
    """
    Strictly causal rule-based + EWMA volatility clustering regime classifier.
    Uses past-only rolling quantiles so truncating future bars NEVER alters past regimes.
    """
    if df.empty:
        return pd.DataFrame(index=df.index, columns=["primary_regime", "secondary_labels", "ewma_vol_pct", "vol_percentile"])

    close = df["close"].astype(float)
    log_ret = np.log(close / close.shift(1))
    ewma_vol = log_ret.ewm(span=32, adjust=False, min_periods=16).std() * 100.0

    atr_pct = indicators["atr_pct"] if "atr_pct" in indicators else pd.Series(np.nan, index=df.index)
    adx = indicators["adx_14"] if "adx_14" in indicators else pd.Series(np.nan, index=df.index)
    ema20 = indicators["ema_20"] if "ema_20" in indicators else close
    ema50 = indicators["ema_50"] if "ema_50" in indicators else close
    rsi = indicators["rsi_14"] if "rsi_14" in indicators else pd.Series(50.0, index=df.index)
    bb_bw = indicators["bb_bandwidth"] if "bb_bandwidth" in indicators else pd.Series(np.nan, index=df.index)

    # Past-only rolling percentile of ATR% over last 200 bars
    vol_pct_rank = atr_pct.rolling(200, min_periods=30).apply(
        lambda x: float(np.mean(x <= x[-1])) * 100.0, raw=True
    )
    bw_pct_rank = bb_bw.rolling(200, min_periods=30).apply(
        lambda x: float(np.mean(x <= x[-1])) * 100.0, raw=True
    )

    primaries: list[str] = []
    secondaries: list[list[str]] = []

    for i in range(len(df)):
        adx_i = float(adx.iloc[i]) if pd.notna(adx.iloc[i]) else 0.0
        vp_i = float(vol_pct_rank.iloc[i]) if pd.notna(vol_pct_rank.iloc[i]) else 50.0
        bw_i = float(bw_pct_rank.iloc[i]) if pd.notna(bw_pct_rank.iloc[i]) else 50.0
        rsi_i = float(rsi.iloc[i]) if pd.notna(rsi.iloc[i]) else 50.0
        e20_i = float(ema20.iloc[i]) if pd.notna(ema20.iloc[i]) else float(close.iloc[i])
        e50_i = float(ema50.iloc[i]) if pd.notna(ema50.iloc[i]) else float(close.iloc[i])

        labels: list[str] = []
        if vp_i >= 85.0:
            labels.append("HIGH_VOLATILITY")
        elif vp_i <= 20.0:
            labels.append("LOW_VOLATILITY")

        if bw_i >= 85.0 and adx_i >= 22.0:
            labels.append("BREAKOUT")

        if adx_i >= 25.0 and e20_i > e50_i:
            primary = "TRENDING_BULLISH"
        elif adx_i >= 25.0 and e20_i < e50_i:
            primary = "TRENDING_BEARISH"
        elif vp_i >= 88.0:
            primary = "HIGH_VOLATILITY"
        elif vp_i <= 18.0:
            primary = "LOW_VOLATILITY"
        else:
            primary = "SIDEWAYS"

        if (primary == "TRENDING_BULLISH" and rsi_i >= 75.0) or (primary == "TRENDING_BEARISH" and rsi_i <= 25.0):
            labels.append("POTENTIAL_REVERSAL")

        primaries.append(primary)
        secondaries.append([l for l in labels if l != primary])

    return pd.DataFrame(
        {
            "primary_regime": primaries,
            "secondary_labels": secondaries,
            "ewma_vol_pct": ewma_vol.round(4),
            "vol_percentile": vol_pct_rank.round(1),
        },
        index=df.index,
    )


def regime_summary_at_latest(regime_df: pd.DataFrame) -> dict[str, Any]:
    if regime_df.empty:
        return {"primary": "SIDEWAYS", "secondary": [], "ewma_vol_pct": None, "vol_percentile": None}
    row = regime_df.iloc[-1]
    return {
        "as_of_candle": regime_df.index[-1].isoformat().replace("+00:00", "Z"),
        "primary": str(row["primary_regime"]),
        "secondary": list(row["secondary_labels"]),
        "ewma_vol_pct": None if pd.isna(row["ewma_vol_pct"]) else float(row["ewma_vol_pct"]),
        "vol_percentile": None if pd.isna(row["vol_percentile"]) else float(row["vol_percentile"]),
    }
