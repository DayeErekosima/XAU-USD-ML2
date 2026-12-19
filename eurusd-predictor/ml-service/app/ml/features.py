from __future__ import annotations

import hashlib
import numpy as np
import pandas as pd

from app.indicators.engine import compute_indicators


def build_feature_matrix(
    df: pd.DataFrame,
    *,
    df_4h_context: pd.DataFrame | None = None,
    df_1d_context: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, str]:
    """
    Strictly causal, 100% scale-invariant feature matrix for EUR/USD (zero look-ahead).
    All price differences are normalized by ATR or expressed as log returns so features
    remain stationary across 24 years (2002–2026) of EUR/USD history!
    """
    ind = compute_indicators(df)
    c = df["close"].astype(float)
    o = df["open"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    atr = ind["atr_14"].replace(0.0, np.nan)
    rng = (h - l).replace(0.0, np.nan)

    X = pd.DataFrame(index=df.index)
    # Log returns across horizons
    for k in (1, 2, 3, 6, 12, 24):
        X[f"log_ret_{k}"] = np.log(c / c.shift(k))
    # ATR-normalized trend & mean-reversion distances
    X["dist_ema9_atr"] = (c - ind["ema_9"]) / atr
    X["dist_ema20_atr"] = (c - ind["ema_20"]) / atr
    X["dist_ema50_atr"] = (c - ind["ema_50"]) / atr
    X["dist_ema200_atr"] = (c - ind["ema_200"]) / atr
    X["ema_9_20_diff_atr"] = (ind["ema_9"] - ind["ema_20"]) / atr
    X["ema_20_50_diff_atr"] = (ind["ema_20"] - ind["ema_50"]) / atr
    X["dist_vwap_atr"] = (c - ind["session_vwap"]) / atr

    # Candle microstructure (wicks, body, range position)
    X["body_ratio"] = (c - o) / rng
    X["upper_wick_ratio"] = (h - np.maximum(o, c)) / rng
    X["lower_wick_ratio"] = (np.minimum(o, c) - l) / rng
    X["range_atr"] = rng / atr
    roll_hi = h.rolling(24).max()
    roll_lo = l.rolling(24).min()
    X["pos_in_24_range"] = (c - roll_lo) / (roll_hi - roll_lo).replace(0.0, np.nan)

    # Momentum, Volatility & Volume
    X["rsi_14"] = (ind["rsi_14"] - 50.0) / 50.0
    X["adx_14"] = ind["adx_14"] / 100.0
    X["macd_hist_atr"] = ind["macd_hist"] / atr
    X["bb_pct_b"] = ind["bb_pct_b"]
    X["bb_width"] = ind["bb_width"]
    X["atr_pct"] = ind["atr_pct"]
    X["vol_ratio"] = np.log1p(ind["vol_ratio"].clip(lower=0.0, upper=20.0))

    # Cyclical session/time features (UTC)
    hr = df.index.hour + df.index.minute / 60.0
    dow = df.index.dayofweek
    X["sin_hour"] = np.sin(2.0 * np.pi * hr / 24.0)
    X["cos_hour"] = np.cos(2.0 * np.pi * hr / 24.0)
    X["sin_dow"] = np.sin(2.0 * np.pi * dow / 5.0)
    X["cos_dow"] = np.cos(2.0 * np.pi * dow / 5.0)

    # Strictly causal 4H context via merge_asof on completed 4H available_at = timestamp + 4h
    if df_4h_context is not None and not df_4h_context.empty:
        i4 = compute_indicators(df_4h_context)
        a4 = i4["atr_14"].replace(0.0, np.nan)
        c4 = df_4h_context["close"].astype(float)
        hi24 = df_4h_context["high"].rolling(24).max()
        lo24 = df_4h_context["low"].rolling(24).min()
        f4 = pd.DataFrame({
            "available_at": df_4h_context.index + pd.Timedelta(hours=4),
            "h4_ema_20_50_diff_atr": ((i4["ema_20"] - i4["ema_50"]) / a4).to_numpy(),
            "h4_dist_ema_20_atr": ((c4 - i4["ema_20"]) / a4).to_numpy(),
            "h4_rsi_14": ((i4["rsi_14"] - 50.0) / 50.0).to_numpy(),
            "h4_adx_14": (i4["adx_14"] / 100.0).to_numpy(),
            "h4_pos_range_24": ((c4 - lo24) / (hi24 - lo24).replace(0.0, np.nan)).to_numpy(),
            "h4_regime_sideways": (i4["adx_14"] < 25.0).astype(float).to_numpy(),
        }).sort_values("available_at")
        left = pd.DataFrame({"ts": df.index}).sort_values("ts")
        merged = pd.merge_asof(left, f4, left_on="ts", right_on="available_at", direction="backward")
        merged = merged.set_index("ts").reindex(df.index)
        for col in ("h4_ema_20_50_diff_atr", "h4_dist_ema_20_atr", "h4_rsi_14", "h4_adx_14", "h4_pos_range_24", "h4_regime_sideways"):
            X[col] = merged[col].to_numpy()

    # Strictly causal 1D context via merge_asof on completed 1D available_at = timestamp + 1d
    if df_1d_context is not None and not df_1d_context.empty:
        i1 = compute_indicators(df_1d_context)
        a1 = i1["atr_14"].replace(0.0, np.nan)
        c1 = df_1d_context["close"].astype(float)
        f1 = pd.DataFrame({
            "available_at": df_1d_context.index + pd.Timedelta(days=1),
            "d1_ema_20_50_diff_atr": ((i1["ema_20"] - i1["ema_50"]) / a1).to_numpy(),
            "d1_dist_ema_20_atr": ((c1 - i1["ema_20"]) / a1).to_numpy(),
            "d1_rsi_14": ((i1["rsi_14"] - 50.0) / 50.0).to_numpy(),
        }).sort_values("available_at")
        left = pd.DataFrame({"ts": df.index}).sort_values("ts")
        merged = pd.merge_asof(left, f1, left_on="ts", right_on="available_at", direction="backward")
        merged = merged.set_index("ts").reindex(df.index)
        for col in ("d1_ema_20_50_diff_atr", "d1_dist_ema_20_atr", "d1_rsi_14"):
            X[col] = merged[col].to_numpy()

    X = X.replace([np.inf, -np.inf], np.nan)
    schema_hash = hashlib.sha256(",".join(X.columns).encode()).hexdigest()[:16]
    return X, schema_hash


def build_labels(
    df: pd.DataFrame,
    *,
    cost_price: float = 0.00015,
    atr_k: float = 0.25,
) -> pd.DataFrame:
    """3-class directional label (0=DOWN, 1=NEUTRAL, 2=UP) + continuous next-bar return in price & pips."""
    ind = compute_indicators(df)
    c = df["close"].astype(float)
    r_price = c.shift(-1) - c
    deadband = np.maximum(cost_price, atr_k * ind["atr_14"].fillna(0.0005))
    y = np.where(r_price > deadband, 2, np.where(r_price < -deadband, 0, 1)).astype(float)
    y[r_price.isna()] = np.nan
    return pd.DataFrame(
        {"y_class": y, "r_price": r_price, "r_pips": r_price / 0.0001},
        index=df.index,
    )
