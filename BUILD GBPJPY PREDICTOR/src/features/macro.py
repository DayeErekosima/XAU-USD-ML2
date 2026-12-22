"""Strictly D-1 lagged stationary Macro Carry & Risk-Sentiment features for GBP/JPY.

Every daily fundamental row dated D 00:00 UTC is exposed ONLY at D + 1 day 00:00 UTC
(`avail_time = index + 1 day`), preventing any same-day close look-ahead into H1 candles.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.indicators import rolling_zscore


def build_daily_macro_features(fund_df: pd.DataFrame) -> pd.DataFrame:
    f = fund_df.sort_index().ffill()
    mf = pd.DataFrame(index=f.index)
    mf["avail_time"] = f.index + pd.Timedelta(days=1)

    # Stationary rolling z-scores and 20-day percentage returns (regime-invariant across years)
    mf["us10y_chg20_z"] = rolling_zscore(f["us_10y"] - f["us_10y"].shift(20), 252)
    mf["vix_z"] = rolling_zscore(f["vix"], 252)
    mf["vix_chg10"] = f["vix"].pct_change(10)
    mf["sp500_ret20"] = f["sp500"].pct_change(20)
    mf["nk_ret20"] = f["nikkei225"].pct_change(20)
    mf["hyg_ret20"] = f["hyg"].pct_change(20)
    mf["eq_uk_jp_ret20"] = f["eq_ratio_uk_jp"].pct_change(20)
    mf["cot_diff_z"] = rolling_zscore(f["cot_gbp_minus_jpy"], 252)

    # Composite Carry / Risk-On Compass:
    # Rising US 10Y yields + rising S&P 500 + falling VIX => JPY weakness => bullish GBP/JPY (+1)
    carry_score = (
        np.sign(f["us_10y"] - f["us_10y"].shift(20))
        + np.sign(f["sp500"].pct_change(20))
        - np.sign(f["vix"] - f["vix"].shift(20))
    )
    mf["carry_bias"] = np.where(carry_score >= 1, 1, np.where(carry_score <= -1, -1, 0)).astype(np.int8)
    return mf
