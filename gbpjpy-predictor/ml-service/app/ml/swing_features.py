"""Ground-up native GBP/JPY Macro-Swing Feature Matrix (Zero Gold/EUR Carry-Over)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def clean_daily_candles(df_1d: pd.DataFrame) -> pd.DataFrame:
    df = df_1d[df_1d["high"] > df_1d["low"]].copy()
    df["ny_date"] = (df.index + pd.Timedelta(hours=3)).normalize()
    df = df[df["ny_date"].dt.dayofweek < 5].copy()
    return df[~df["ny_date"].duplicated(keep="last")].sort_index()


def _zscore(s: pd.Series, window: int = 252, min_periods: int = 90) -> pd.Series:
    m = s.rolling(window, min_periods=min_periods).mean()
    sd = s.rolling(window, min_periods=min_periods).std().replace(0.0, np.nan)
    return ((s - m) / sd).clip(-5.0, 5.0)


CORE_GBPJPY_FEATURES: list[str] = [
    "us10y_chg20",
    "vix_level",
    "vix_chg5",
    "sp500_chg20",
    "hyg_chg20",
    "nikkei_chg20",
    "eq_uk_jp_chg20",
    "brent_chg20",
    "cot_gj_spread",
    "cot_gj_z1y",
    "cot_jpy_z1y",
    "ret_5d_atr",
    "ret_20d_atr",
    "atr_pct",
    "vol_ratio_20_60",
    "month_sin",
    "month_cos",
]


def build_core_gbpjpy_dataset(
    df_1d_raw: pd.DataFrame,
    fund_daily: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = clean_daily_candles(df_1d_raw)
    c, h, l = df["close"].astype(float), df["high"].astype(float), df["low"].astype(float)
    f = fund_daily.reindex(df["ny_date"], method="ffill")
    f.index = df.index

    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=7).mean().replace(0.0, np.nan)
    df["atr_14"] = atr14

    X = pd.DataFrame(index=df.index)
    if "us_10y" in f:
        X["us10y_chg20"] = f["us_10y"].diff(20)
    if "vix" in f:
        X["vix_level"] = f["vix"]
        X["vix_chg5"] = f["vix"].pct_change(5)
    if "sp500" in f:
        X["sp500_chg20"] = f["sp500"].pct_change(20)
    if "hyg" in f:
        X["hyg_chg20"] = f["hyg"].pct_change(20)
    if "nikkei225" in f:
        X["nikkei_chg20"] = f["nikkei225"].pct_change(20)
    if "eq_ratio_uk_jp" in f:
        X["eq_uk_jp_chg20"] = f["eq_ratio_uk_jp"].pct_change(20)
    if "brent" in f:
        X["brent_chg20"] = f["brent"].pct_change(20)
    if "cot_gbp_minus_jpy" in f:
        X["cot_gj_spread"] = f["cot_gbp_minus_jpy"]
        X["cot_gj_z1y"] = _zscore(f["cot_gbp_minus_jpy"])
    if "jpy_cot_spec_net_pct" in f:
        X["cot_jpy_z1y"] = _zscore(f["jpy_cot_spec_net_pct"])

    X["ret_5d_atr"] = ((c - c.shift(5)) / (atr14 * np.sqrt(5))).clip(-5.0, 5.0)
    X["ret_20d_atr"] = ((c - c.shift(20)) / (atr14 * np.sqrt(20))).clip(-5.0, 5.0)
    lr = np.log(c / prev_c)
    X["atr_pct"] = atr14 / c
    X["vol_ratio_20_60"] = (lr.rolling(20).std() / lr.rolling(60).std().replace(0.0, np.nan)).clip(0.3, 3.0)
    mo = df["ny_date"].dt.month.astype(float)
    X["month_sin"] = np.sin(2.0 * np.pi * mo / 12.0)
    X["month_cos"] = np.cos(2.0 * np.pi * mo / 12.0)

    cols = [col for col in CORE_GBPJPY_FEATURES if col in X.columns]
    return df, X[cols].copy()
