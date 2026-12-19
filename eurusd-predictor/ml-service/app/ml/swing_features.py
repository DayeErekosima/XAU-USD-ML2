"""Ground-up native EUR/USD Swing Feature Matrix (Zero Gold Carry-Over).

Built strictly from Steps 1 & 2 empirical findings on EUR/USD:
  - Block A: Macro Fundamentals (ECB/US yields, Inflation diff, CFTC COT, Brent Terms-of-Trade,
             STOXX50/S&P500 Equity Flow, VIX/HYG Risk)
  - Block B: Mean-Reversion & Supply/Demand Zones (Z20/Z60 stretch, 5d/20d S&D zone distance,
             false-breakout sweep flags, .XX00 big-figure proximity)
  - Block C: Smooth Cyclical Seasonality (month & day-of-year sin/cos)
  - Block D: Volatility & Mean-Reversion/Trend Regime (ATR%, vol expansion ratio, rolling VR(5))

All features are strictly causal (zero look-ahead) and clean OANDA's zero-range/weekend daily bars.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def clean_daily_candles(df_1d: pd.DataFrame) -> pd.DataFrame:
    """Strip OANDA zero-range / weekend rollover bars and attach NY-aligned trading date."""
    df = df_1d.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("df_1d must have a DatetimeIndex")
    df = df[df["high"] > df["low"]].copy()
    # OANDA daily candles open at 21:00/22:00 UTC of the prior calendar day; +3h maps cleanly to NY trading date
    ny_date = (df.index + pd.Timedelta(hours=3)).normalize()
    df["ny_date"] = ny_date
    # Drop Saturday (5) and Sunday (6) stray bars if any
    df = df[df["ny_date"].dt.dayofweek < 5].copy()
    df = df[~df["ny_date"].duplicated(keep="last")].sort_index()
    return df


def _zscore(s: pd.Series, window: int = 252, min_periods: int = 90) -> pd.Series:
    m = s.rolling(window, min_periods=min_periods).mean()
    sd = s.rolling(window, min_periods=min_periods).std().replace(0.0, np.nan)
    return ((s - m) / sd).clip(-5.0, 5.0)


def build_eurusd_swing_features(
    df_1d_raw: pd.DataFrame,
    fund_daily: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (clean_price_df, feature_df) aligned on identical DatetimeIndex (zero look-ahead)."""
    df = clean_daily_candles(df_1d_raw)
    c = df["close"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)

    # Align already-lagged daily fundamentals onto each bar's NY trading date
    f_aligned = fund_daily.reindex(df["ny_date"], method="ffill")
    f_aligned.index = df.index

    # Core volatility yardstick (14-day ATR)
    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=7).mean().replace(0.0, np.nan)

    X = pd.DataFrame(index=df.index)

    # ------------------------------------------------------------------
    # BLOCK A: MACRO FUNDAMENTALS (Strictly Lagged)
    # ------------------------------------------------------------------
    if "spread_2y_eu_us" in f_aligned:
        s = f_aligned["spread_2y_eu_us"]
        X["spread_2y_level"] = s
        X["spread_2y_chg_5d"] = s.diff(5)
        X["spread_2y_chg_20d"] = s.diff(20)
        X["spread_2y_z1y"] = _zscore(s, 252)

    if "spread_10y_eu_us" in f_aligned:
        s = f_aligned["spread_10y_eu_us"]
        X["spread_10y_level"] = s
        X["spread_10y_chg_20d"] = s.diff(20)
        X["spread_10y_z1y"] = _zscore(s, 252)

    if "curve_slope_diff_eu_us" in f_aligned:
        X["curve_slope_diff"] = f_aligned["curve_slope_diff_eu_us"]

    if "policy_rate_diff_eu_us" in f_aligned:
        X["policy_rate_diff"] = f_aligned["policy_rate_diff_eu_us"]

    if "us_real_10y" in f_aligned:
        X["us_real_10y_chg_20d"] = f_aligned["us_real_10y"].diff(20)

    if "inflation_diff_eu_us" in f_aligned:
        s = f_aligned["inflation_diff_eu_us"]
        X["inflation_diff_eu_us"] = s
        X["inflation_diff_z1y"] = _zscore(s, 252)

    if "cot_spec_net_pct_oi" in f_aligned:
        s = f_aligned["cot_spec_net_pct_oi"]
        X["cot_spec_net_pct"] = s
        X["cot_spec_z1y"] = _zscore(s, 252)
        X["cot_spec_chg_20d"] = s.diff(20)

    if "brent" in f_aligned:
        b = f_aligned["brent"]
        X["brent_chg_20d"] = b.pct_change(20)
        X["brent_z1y"] = _zscore(b.pct_change(20), 252)

    if "eq_ratio_eu_us" in f_aligned:
        eq = f_aligned["eq_ratio_eu_us"]
        X["eq_ratio_chg_20d"] = eq.pct_change(20)
        X["eq_ratio_z1y"] = _zscore(eq.pct_change(20), 252)

    if "vix" in f_aligned:
        v = f_aligned["vix"]
        X["vix_level"] = v
        X["vix_z1y"] = _zscore(v, 252)

    if "hyg" in f_aligned:
        X["hyg_chg_20d"] = f_aligned["hyg"].pct_change(20)

    # ------------------------------------------------------------------
    # BLOCK B: MEAN-REVERSION, STRETCH & SUPPLY/DEMAND ZONES
    # ------------------------------------------------------------------
    ma20 = c.rolling(20).mean()
    sd20 = c.rolling(20).std().replace(0.0, np.nan)
    ma60 = c.rolling(60).mean()
    sd60 = c.rolling(60).std().replace(0.0, np.nan)

    X["z20"] = ((c - ma20) / sd20).clip(-4.5, 4.5)
    X["z60"] = ((c - ma60) / sd60).clip(-4.5, 4.5)
    X["ret_1d_atr"] = ((c - c.shift(1)) / atr14).clip(-5.0, 5.0)
    X["ret_5d_atr"] = ((c - c.shift(5)) / (atr14 * np.sqrt(5))).clip(-5.0, 5.0)
    X["ret_20d_atr"] = ((c - c.shift(20)) / (atr14 * np.sqrt(20))).clip(-5.0, 5.0)

    # 5-day & 20-day Supply/Demand zone distances (strictly shifted by 1 bar)
    hi5 = h.rolling(5).max().shift(1)
    lo5 = l.rolling(5).min().shift(1)
    hi20 = h.rolling(20).max().shift(1)
    lo20 = l.rolling(20).min().shift(1)

    X["dist_5d_hi_atr"] = ((c - hi5) / atr14).clip(-5.0, 5.0)
    X["dist_5d_lo_atr"] = ((c - lo5) / atr14).clip(-5.0, 5.0)
    X["dist_20d_hi_atr"] = ((c - hi20) / atr14).clip(-6.0, 6.0)
    X["dist_20d_lo_atr"] = ((c - lo20) / atr14).clip(-6.0, 6.0)

    # False-breakout / liquidity sweep flags at 5-day S/D zones
    X["sweep_5d_hi"] = ((h > hi5) & (c < hi5)).astype(float)
    X["sweep_5d_lo"] = ((l < lo5) & (c > lo5)).astype(float)

    # Signed distance to nearest .XX00 psychological big figure (in ATRs)
    big00 = np.round(c / 0.0100) * 0.0100
    X["dist_big00_atr"] = ((c - big00) / atr14).clip(-2.0, 2.0)

    # ------------------------------------------------------------------
    # BLOCK C: SMOOTH CYCLICAL SEASONALITY
    # ------------------------------------------------------------------
    mo = df["ny_date"].dt.month.astype(float)
    doy = df["ny_date"].dt.dayofyear.astype(float)
    X["month_sin"] = np.sin(2.0 * np.pi * mo / 12.0)
    X["month_cos"] = np.cos(2.0 * np.pi * mo / 12.0)
    X["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    X["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)

    # ------------------------------------------------------------------
    # BLOCK D: VOLATILITY & MEAN-REVERSION / TREND REGIME
    # ------------------------------------------------------------------
    lr = np.log(c / c.shift(1))
    vol20 = lr.rolling(20).std()
    vol60 = lr.rolling(60).std().replace(0.0, np.nan)
    X["atr_pct"] = atr14 / c
    X["vol_ratio_20_60"] = (vol20 / vol60).clip(0.3, 3.0)

    # Rolling 60-day Variance Ratio VR(5): < 1.0 = mean-reverting regime, > 1.0 = trending regime
    lr5 = lr.rolling(5).sum()
    v1 = lr.rolling(60).var().replace(0.0, np.nan)
    v5 = lr5.rolling(60).var()
    X["vr5_60d"] = (v5 / (5.0 * v1)).clip(0.2, 2.5)

    df["atr_14"] = atr14
    return df, X


# Pruned 18-feature zero-collinearity set validated in Step 3 (2005–2017 vs 2018–2026)
CORE_EURUSD_FEATURES: list[str] = [
    # Era-stable Macro Fundamentals (9)
    "inflation_diff_eu_us",
    "cot_spec_z1y",
    "cot_spec_net_pct",
    "spread_2y_z1y",
    "spread_2y_chg_5d",
    "spread_2y_chg_20d",
    "spread_10y_z1y",
    "curve_slope_diff",
    "eq_ratio_chg_20d",
    # Modern-Era Macro & Energy/Risk Drivers (3)
    "brent_chg_20d",
    "vix_level",
    "us_real_10y_chg_20d",
    # Mean-Reversion Stretch (1 — de-duplicated from dist_5d_hi/lo)
    "ret_5d_atr",
    # Smooth Cyclical Seasonality (2)
    "month_sin",
    "month_cos",
    # Volatility & Mean-Reversion/Trend Regime (3)
    "atr_pct",
    "vol_ratio_20_60",
    "vr5_60d",
]


def build_core_eurusd_dataset(
    df_1d_raw: pd.DataFrame,
    fund_daily: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the pruned 18-feature native EUR/USD Swing matrix (zero collinearity, zero look-ahead)."""
    df, X_all = build_eurusd_swing_features(df_1d_raw, fund_daily)
    cols = [c for c in CORE_EURUSD_FEATURES if c in X_all.columns]
    return df, X_all[cols].copy()
