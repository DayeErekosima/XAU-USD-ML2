"""Causal feature pipeline: merges H1 candles with D-1 macro features and builds the 17-feature ML matrix."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.indicators import adx, atr, ema, rsi
from src.features.macro import build_daily_macro_features

FEATURE_COLS: list[str] = [
    "side",
    "ema20_dist",
    "ema50_dist",
    "ema200_dist",
    "adx14",
    "rsi14",
    "atr_ratio",
    "ret6_atr",
    "ret20_atr",
    "us10y_chg20_z_s",
    "vix_z",
    "vix_chg10_s",
    "sp500_ret20_s",
    "nk_ret20_s",
    "hyg_ret20_s",
    "eq_uk_jp_ret20_s",
    "cot_diff_z_s",
]


def build_feature_dataframe(h1_raw: pd.DataFrame, fund_raw: pd.DataFrame, breakout_lookback: int = 20) -> pd.DataFrame:
    """Produces the full H1 + D-1 Macro DataFrame with zero look-ahead."""
    df = h1_raw.sort_index()
    df = df[df["high"] > df["low"]].copy()
    mf = build_daily_macro_features(fund_raw)

    # An H1 bar opened at t closes at t + 1h -> may only see macro rows with avail_time <= t + 1h
    left = pd.DataFrame({"_t": df.index, "decision_time": df.index + pd.Timedelta(hours=1)})
    merged = pd.merge_asof(
        left,
        mf.reset_index(drop=True).sort_values("avail_time"),
        left_on="decision_time",
        right_on="avail_time",
        direction="backward",
    ).set_index("_t")
    for col in mf.columns:
        if col != "avail_time":
            df[col] = merged[col].values
    df["carry_bias"] = df["carry_bias"].fillna(0).astype(np.int8)

    h, l, c = df["high"], df["low"], df["close"]
    df["ema20"] = ema(c, 20)
    df["ema50"] = ema(c, 50)
    df["ema200"] = ema(c, 200)
    df["atr14"] = atr(h, l, c, 14)
    df["adx14"] = adx(h, l, c, 14)
    df["rsi14"] = rsi(c, 14)
    df["atr_ratio"] = df["atr14"] / df["atr14"].rolling(120, min_periods=40).median()
    # Strictly prior-N-bar high/low (shift(1) excludes current bar)
    df["hh20"] = h.rolling(breakout_lookback).max().shift(1)
    df["ll20"] = l.rolling(breakout_lookback).min().shift(1)
    df["ret6_atr"] = (c - c.shift(6)) / df["atr14"].replace(0, np.nan)
    df["ret20_atr"] = (c - c.shift(20)) / df["atr14"].replace(0, np.nan)
    return df


def extract_ml_matrix(df: pd.DataFrame, idx_arr: np.ndarray, side_arr: np.ndarray) -> pd.DataFrame:
    """Extracts the 17-column feature matrix at candidate signal indices.
    Directional features are signed by trade side (+1 long / -1 short) so one model learns both directions.
    """
    s = side_arr.astype(np.float64)
    a = np.where(df["atr14"].values[idx_arr] > 1e-9, df["atr14"].values[idx_arr], np.nan)
    c = df["close"].values[idx_arr]
    return pd.DataFrame(
        {
            "side": s,
            "ema20_dist": s * (c - df["ema20"].values[idx_arr]) / a,
            "ema50_dist": s * (c - df["ema50"].values[idx_arr]) / a,
            "ema200_dist": s * (c - df["ema200"].values[idx_arr]) / a,
            "adx14": df["adx14"].values[idx_arr],
            "rsi14": df["rsi14"].values[idx_arr],
            "atr_ratio": df["atr_ratio"].values[idx_arr],
            "ret6_atr": s * df["ret6_atr"].values[idx_arr],
            "ret20_atr": s * df["ret20_atr"].values[idx_arr],
            "us10y_chg20_z_s": s * df["us10y_chg20_z"].values[idx_arr],
            "vix_z": df["vix_z"].values[idx_arr],
            "vix_chg10_s": s * df["vix_chg10"].values[idx_arr],
            "sp500_ret20_s": s * df["sp500_ret20"].values[idx_arr],
            "nk_ret20_s": s * df["nk_ret20"].values[idx_arr],
            "hyg_ret20_s": s * df["hyg_ret20"].values[idx_arr],
            "eq_uk_jp_ret20_s": s * df["eq_uk_jp_ret20"].values[idx_arr],
            "cot_diff_z_s": s * df["cot_diff_z"].values[idx_arr],
        },
        index=df.index[idx_arr],
    )[FEATURE_COLS]
