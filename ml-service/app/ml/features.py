from __future__ import annotations

import hashlib
import json
from typing import Literal

import numpy as np
import pandas as pd

from app.data.candles import TIMEFRAME_DELTA
from app.indicators.engine import compute_indicators
from app.structure.regime import classify_market_regime

Horizon = Literal["15min", "1h", "1d"]

FEATURE_VERSION = "v2.0-optionA"


def build_feature_matrix(
    df: pd.DataFrame,
    *,
    horizon: Horizon,
    assumed_spread_usd: float = 0.30,
    df_1d_context: pd.DataFrame | None = None,
    df_4h_context: pd.DataFrame | None = None,
    include_h4: bool = False,
) -> tuple[pd.DataFrame, str]:
    """
    Strictly causal feature matrix indexed by completed candle OPEN time `t`.
    Every feature uses ONLY information available at `close(t)` (zero look-ahead).
    """
    if df.empty:
        return pd.DataFrame(index=df.index), "empty"

    ind, _ = compute_indicators(df, timeframe=horizon, assumed_spread_usd=assumed_spread_usd)
    reg = classify_market_regime(df, ind)

    o = df["open"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)
    atr = ind["atr_14"].replace(0, np.nan)
    rng = (h - l).replace(0, np.nan)

    X = pd.DataFrame(index=df.index)

    # 1. Log returns & lagged returns
    log_r = np.log(c / c.shift(1))
    X["ret_1"] = log_r
    for lag in (2, 3, 4, 6, 8, 12):
        X[f"ret_lag_{lag}"] = log_r.shift(lag - 1)
    for win in (4, 8, 16, 32):
        X[f"ret_sum_{win}"] = log_r.rolling(win, min_periods=win).sum()
        X[f"vol_std_{win}"] = log_r.rolling(win, min_periods=win).std()

    # 2. Candle anatomy
    X["body_ratio"] = (c - o) / rng
    X["abs_body_ratio"] = (c - o).abs() / rng
    X["upper_wick_ratio"] = (h - np.maximum(o, c)) / rng
    X["lower_wick_ratio"] = (np.minimum(o, c) - l) / rng
    X["clv"] = ((c - l) - (h - c)) / rng
    X["range_atr"] = (h - l) / atr

    # 3. Trend & distance to moving averages in ATR units
    for ma in ("ema_9", "ema_20", "ema_50", "ema_100", "ema_200", "sma_20", "sma_50"):
        X[f"dist_{ma}_atr"] = (c - ind[ma]) / atr
    X["ema_9_20_diff_atr"] = (ind["ema_9"] - ind["ema_20"]) / atr
    X["ema_20_50_diff_atr"] = (ind["ema_20"] - ind["ema_50"]) / atr
    X["ema_20_slope_atr"] = (ind["ema_20"] - ind["ema_20"].shift(4)) / atr
    X["macd_line_atr"] = ind["macd_line"] / atr
    X["macd_hist_atr"] = ind["macd_hist"] / atr
    X["adx_14"] = ind["adx_14"]
    X["di_diff"] = ind["plus_di_14"] - ind["minus_di_14"]
    X["supertrend_dir"] = ind["supertrend_dir"]

    # 4. Momentum & Volatility
    X["rsi_14"] = ind["rsi_14"]
    X["stoch_rsi_k"] = ind["stoch_rsi_k"]
    X["williams_r_14"] = ind["williams_r_14"]
    X["roc_10"] = ind["roc_10"]
    X["bb_pct_b"] = ind["bb_pct_b"]
    X["bb_bandwidth"] = ind["bb_bandwidth"]
    X["atr_pct"] = ind["atr_pct"]
    X["spread_to_atr"] = ind["spread_to_atr"]
    X["keltner_pos"] = (c - ind["keltner_mid"]) / (ind["keltner_upper"] - ind["keltner_lower"]).replace(0, np.nan)

    # 5. Tick Volume & Session VWAP (NaN-safe when absent)
    X["rvol_20"] = ind["rvol_20"]
    X["vol_spike"] = ind["vol_spike"]
    X["vwap_dist_atr"] = ind["vwap_dist_atr"]
    X["obv_ema_diff"] = (ind["obv"] - ind["obv_ema_20"]) / ind["vol_sma_20"].replace(0, np.nan)

    # 6. Rolling causal swing-distance proxies (past-only max/min -> zero look-ahead!)
    for w in (16, 48, 96):
        hh = h.rolling(w, min_periods=w).max()
        ll = l.rolling(w, min_periods=w).min()
        X[f"dist_hh{w}_atr"] = (hh - c) / atr
        X[f"dist_ll{w}_atr"] = (c - ll) / atr
        X[f"pos_range_{w}"] = (c - ll) / (hh - ll).replace(0, np.nan)

    # 7. Regime & Volatility clustering
    X["ewma_vol_pct"] = reg["ewma_vol_pct"]
    X["vol_percentile"] = reg["vol_percentile"]
    X["regime_bull"] = (reg["primary_regime"] == "TRENDING_BULLISH").astype(float)
    X["regime_bear"] = (reg["primary_regime"] == "TRENDING_BEARISH").astype(float)
    X["regime_high_vol"] = (reg["primary_regime"] == "HIGH_VOLATILITY").astype(float)
    X["regime_sideways"] = (reg["primary_regime"] == "SIDEWAYS").astype(float)

    # 8. Cyclical time & session features
    hours = df.index.hour + df.index.minute / 60.0
    dow = df.index.dayofweek
    X["hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0)
    X["hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0)
    X["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    X["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    # Gap-awareness (hours since previous bar)
    dt_hours = df.index.to_series().diff().dt.total_seconds().div(3600.0).fillna(0.25)
    X["hours_since_prev_bar"] = dt_hours.clip(upper=72.0)

    # 9. Strictly causal as-of Daily (1D) context for intraday horizons (15min / 1h)
    if horizon in ("15min", "1h") and df_1d_context is not None and not df_1d_context.empty:
        d1_ind, _ = compute_indicators(df_1d_context, timeframe="1d", assumed_spread_usd=assumed_spread_usd)
        d1_feat = pd.DataFrame(
            {
                "available_at": df_1d_context["available_at"],
                "d1_close": df_1d_context["close"].astype(float),
                "d1_pdh": df_1d_context["high"].astype(float),
                "d1_pdl": df_1d_context["low"].astype(float),
                "d1_rsi_14": d1_ind["rsi_14"],
                "d1_adx_14": d1_ind["adx_14"],
                "d1_ema_stack": (
                    (d1_ind["ema_9"] > d1_ind["ema_20"]).astype(float)
                    + (d1_ind["ema_20"] > d1_ind["ema_50"]).astype(float)
                    - 1.0
                ),
            }
        ).sort_values("available_at")
        bar_close = pd.DataFrame({"bar_close": df["available_at"]}, index=df.index).reset_index()
        merged = pd.merge_asof(
            bar_close.sort_values("bar_close"),
            d1_feat,
            left_on="bar_close",
            right_on="available_at",
            direction="backward",
        ).set_index("timestamp").reindex(df.index)
        X["d1_dist_pdh_atr"] = (merged["d1_pdh"] - c) / atr
        X["d1_dist_pdl_atr"] = (c - merged["d1_pdl"]) / atr
        X["d1_rsi_14"] = merged["d1_rsi_14"]
        X["d1_adx_14"] = merged["d1_adx_14"]
        X["d1_ema_stack"] = merged["d1_ema_stack"]
    else:
        for col in ("d1_dist_pdh_atr", "d1_dist_pdl_atr", "d1_rsi_14", "d1_adx_14", "d1_ema_stack"):
            X[col] = np.nan

    # 10. Phase 3: Strictly causal as-of H4 context for 1H/15m (only completed H4 bars with available_at <= bar_close)
    if include_h4 and horizon in ("15min", "1h"):
        h4_cols = (
            "h4_ema_20_50_diff_atr",
            "h4_dist_ema_20_atr",
            "h4_rsi_14",
            "h4_adx_14",
            "h4_pos_range_24",
            "h4_regime_sideways",
        )
        if df_4h_context is not None and not df_4h_context.empty:
            h4_ind, _ = compute_indicators(df_4h_context, timeframe="4h", assumed_spread_usd=assumed_spread_usd)
            h4_reg = classify_market_regime(df_4h_context, h4_ind)
            h4_c = df_4h_context["close"].astype(float)
            h4_h = df_4h_context["high"].astype(float)
            h4_l = df_4h_context["low"].astype(float)
            h4_atr = h4_ind["atr_14"].replace(0, np.nan)
            h4_hh24 = h4_h.rolling(24, min_periods=24).max()
            h4_ll24 = h4_l.rolling(24, min_periods=24).min()
            h4_feat = pd.DataFrame(
                {
                    "available_at": df_4h_context["available_at"],
                    "h4_ema_20_50_diff_atr": (h4_ind["ema_20"] - h4_ind["ema_50"]) / h4_atr,
                    "h4_dist_ema_20_atr": (h4_c - h4_ind["ema_20"]) / h4_atr,
                    "h4_rsi_14": h4_ind["rsi_14"],
                    "h4_adx_14": h4_ind["adx_14"],
                    "h4_pos_range_24": (h4_c - h4_ll24) / (h4_hh24 - h4_ll24).replace(0, np.nan),
                    "h4_regime_sideways": (h4_reg["primary_regime"] == "SIDEWAYS").astype(float),
                }
            ).sort_values("available_at")
            bar_close = pd.DataFrame({"bar_close": df["available_at"]}, index=df.index).reset_index()
            merged_h4 = pd.merge_asof(
                bar_close.sort_values("bar_close"),
                h4_feat,
                left_on="bar_close",
                right_on="available_at",
                direction="backward",
            ).set_index("timestamp").reindex(df.index)
            for col in h4_cols:
                X[col] = merged_h4[col]
        else:
            for col in h4_cols:
                X[col] = np.nan

    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    feat_ver = "v2.1-h4-context" if include_h4 else FEATURE_VERSION
    schema_payload = json.dumps({"version": feat_ver, "horizon": horizon, "cols": list(X.columns)})
    schema_hash = hashlib.sha256(schema_payload.encode("utf-8")).hexdigest()[:16]
    return X, schema_hash


def build_labels(
    df: pd.DataFrame,
    *,
    horizon: Horizon,
    assumed_spread_usd: float = 0.30,
    assumed_slippage_usd: float = 0.10,
    atr_k: float = 0.25,
) -> pd.DataFrame:
    """
    Cost-aware 3-class directional labels:
      0 = DOWN (r_usd < -theta_t)
      1 = NEUTRAL (|r_usd| <= theta_t)
      2 = UP (r_usd > theta_t)
    Drops samples where the next bar is across a market closure / missing gap!
    """
    ind, _ = compute_indicators(df, timeframe=horizon, assumed_spread_usd=assumed_spread_usd)
    atr14 = ind["atr_14"].astype(float)
    close = df["close"].astype(float)
    next_close = close.shift(-1)
    next_ts = df.index.to_series().shift(-1)
    expected_delta = TIMEFRAME_DELTA[horizon]
    # Allow slight tolerance for 1d (DST transitions can be 23h or 25h; weekends Fri->Sun)
    max_gap = expected_delta * 1.1 if horizon in ("15min", "1h") else pd.Timedelta(days=4)
    contiguous = (next_ts - df.index.to_series()) <= max_gap

    r_usd = next_close - close
    spread = (
        df["spread_close"].astype(float).fillna(assumed_spread_usd)
        if "spread_close" in df.columns
        else pd.Series(assumed_spread_usd, index=df.index)
    )
    cost_rt = spread + 2.0 * assumed_slippage_usd
    theta = np.maximum(cost_rt, atr_k * atr14)

    y_class = pd.Series(1, index=df.index, dtype="float64")
    y_class = y_class.where(~(r_usd > theta), 2.0)
    y_class = y_class.where(~(r_usd < -theta), 0.0)
    y_class = y_class.where(contiguous & next_close.notna() & atr14.notna(), np.nan)

    return pd.DataFrame(
        {
            "y_class": y_class,
            "r_usd": r_usd.where(y_class.notna(), np.nan),
            "theta_usd": theta,
            "atr_14": atr14,
            "ref_close": close,
            "actual_next_close": next_close,
        },
        index=df.index,
    )
