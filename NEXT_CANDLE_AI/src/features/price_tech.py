"""High-dimensional, strictly causal technical, volatility, microstructure & cyclical time features (~65 features).
Every feature at bar t uses ONLY data at or before bar t close, normalized to be scale-invariant across price regimes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()


def _atr(h: pd.Series, l: pd.Series, c: pd.Series, n: int) -> pd.Series:
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / n, adjust=False).mean()


def _rsi(c: pd.Series, n: int) -> pd.Series:
    d = c.diff()
    g = d.clip(lower=0).ewm(alpha=1.0 / n, adjust=False).mean()
    lo = (-d.clip(upper=0)).ewm(alpha=1.0 / n, adjust=False).mean()
    return 100.0 - 100.0 / (1.0 + g / lo.replace(0, np.nan))


def _adx_di(h: pd.Series, l: pd.Series, c: pd.Series, n: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=h.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=h.index)
    a = _atr(h, l, c, n).replace(0, np.nan)
    pdi = 100.0 * pdm.ewm(alpha=1.0 / n, adjust=False).mean() / a
    mdi = 100.0 * mdm.ewm(alpha=1.0 / n, adjust=False).mean() / a
    dx = 100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / n, adjust=False).mean(), pdi, mdi


def _consecutive_streak(cond: np.ndarray) -> np.ndarray:
    out = np.zeros(len(cond), dtype=np.float32)
    run = 0
    for i, flag in enumerate(cond):
        run = run + 1 if flag else 0
        out[i] = run
    return out


def compute_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """Computes ~65 strictly causal, stationary features from OHLCV candles."""
    o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"].astype(float)
    eps = 1e-9
    atr7 = _atr(h, l, c, 7)
    atr14 = _atr(h, l, c, 14)
    atr28 = _atr(h, l, c, 28)
    a14 = atr14.replace(0, np.nan)
    rng = (h - l).replace(0, np.nan)
    log_c = np.log(c.clip(lower=eps))

    feats: dict[str, pd.Series | np.ndarray] = {}

    # --- Group 1: Multi-horizon log returns & candle anatomy (15) ---
    for k in (1, 2, 3, 5, 8, 12, 24):
        feats[f"log_ret_{k}"] = log_c - log_c.shift(k)
    feats["body_ratio"] = (c - o).abs() / rng
    feats["signed_body_atr"] = (c - o) / a14
    feats["upper_wick_ratio"] = (h - np.maximum(o, c)) / rng
    feats["lower_wick_ratio"] = (np.minimum(o, c) - l) / rng
    feats["clv"] = (c - l) / rng
    feats["range_atr"] = (h - l) / a14
    feats["gap_atr"] = (o - c.shift(1)) / a14
    feats["up_streak"] = _consecutive_streak((c > o).values)
    feats["dn_streak"] = _consecutive_streak((c < o).values)

    # --- Group 2: Trend & Moving Averages (14) ---
    e9, e20, e50, e100, e200 = _ema(c, 9), _ema(c, 20), _ema(c, 50), _ema(c, 100), _ema(c, 200)
    feats["ema9_dist_atr"] = (c - e9) / a14
    feats["ema20_dist_atr"] = (c - e20) / a14
    feats["ema50_dist_atr"] = (c - e50) / a14
    feats["ema100_dist_atr"] = (c - e100) / a14
    feats["ema200_dist_atr"] = (c - e200) / a14
    feats["ema9_20_sep_atr"] = (e9 - e20) / a14
    feats["ema20_50_sep_atr"] = (e20 - e50) / a14
    feats["ema50_200_sep_atr"] = (e50 - e200) / a14
    feats["ema20_slope3_atr"] = (e20 - e20.shift(3)) / a14
    feats["ema50_slope5_atr"] = (e50 - e50.shift(5)) / a14
    adx14, pdi14, mdi14 = _adx_di(h, l, c, 14)
    feats["adx14"] = adx14 / 100.0
    feats["plus_di14"] = pdi14 / 100.0
    feats["minus_di14"] = mdi14 / 100.0
    feats["di_diff"] = (pdi14 - mdi14) / 100.0

    # --- Group 3: Momentum & Oscillators (12) ---
    rsi7, rsi14, rsi28 = _rsi(c, 7), _rsi(c, 14), _rsi(c, 28)
    feats["rsi7"] = rsi7 / 100.0
    feats["rsi14"] = rsi14 / 100.0
    feats["rsi28"] = rsi28 / 100.0
    feats["rsi14_slope3"] = (rsi14 - rsi14.shift(3)) / 100.0
    ll14, hh14 = l.rolling(14).min(), h.rolling(14).max()
    stoch_k = (c - ll14) / (hh14 - ll14).replace(0, np.nan)
    feats["stoch_k"] = stoch_k
    feats["stoch_d"] = stoch_k.rolling(3).mean()
    macd = _ema(c, 12) - _ema(c, 26)
    macd_sig = _ema(macd, 9)
    feats["macd_atr"] = macd / a14
    feats["macd_hist_atr"] = (macd - macd_sig) / a14
    tp = (h + l + c) / 3.0
    tp_ma = tp.rolling(20).mean()
    tp_mad = (tp - tp_ma).abs().rolling(20).mean().replace(0, np.nan)
    feats["cci20"] = ((tp - tp_ma) / (0.015 * tp_mad)).clip(-400, 400) / 100.0
    feats["willr14"] = (hh14 - c) / (hh14 - ll14).replace(0, np.nan)
    # RSI-weighted rejection wick interaction features
    feats["bull_wick_rsi_score"] = feats["lower_wick_ratio"] * (1.0 - feats["rsi14"])
    feats["bear_wick_rsi_score"] = feats["upper_wick_ratio"] * feats["rsi14"]

    # --- Group 4: Volatility & Realized Risk (11) ---
    feats["atr7_pct"] = atr7 / c.clip(lower=eps)
    feats["atr14_pct"] = atr14 / c.clip(lower=eps)
    feats["atr28_pct"] = atr28 / c.clip(lower=eps)
    feats["atr_ratio_7_28"] = atr7 / atr28.replace(0, np.nan)
    feats["atr_ratio_med"] = atr14 / atr14.rolling(120, min_periods=40).median().replace(0, np.nan)
    # Parkinson & Garman-Klass realized volatility (14-bar)
    hl_log2 = (np.log((h / l.clip(lower=eps)).clip(lower=eps))) ** 2
    co_log2 = (np.log((c / o.clip(lower=eps)).clip(lower=eps))) ** 2
    feats["parkinson_vol14"] = np.sqrt((hl_log2.rolling(14).mean() / (4.0 * np.log(2.0))).clip(lower=0))
    gk_term = 0.5 * hl_log2 - (2.0 * np.log(2.0) - 1.0) * co_log2
    feats["gk_vol14"] = np.sqrt(gk_term.rolling(14).mean().clip(lower=0))
    bb_mid = c.rolling(20).mean()
    bb_sd = c.rolling(20).std(ddof=0)
    feats["bb_width"] = (4.0 * bb_sd) / bb_mid.replace(0, np.nan)
    feats["bb_pct_b"] = (c - (bb_mid - 2.0 * bb_sd)) / (4.0 * bb_sd).replace(0, np.nan)
    feats["keltner_pos"] = (c - e20) / (2.0 * a14)
    feats["vol_pctile100"] = atr14.rolling(100, min_periods=30).rank(pct=True)

    # --- Group 5: Market Structure, Liquidity & Volume Flow (11) ---
    feats["dist_hh20_atr"] = (h.rolling(20).max().shift(1) - c) / a14
    feats["dist_ll20_atr"] = (c - l.rolling(20).min().shift(1)) / a14
    feats["dist_hh50_atr"] = (h.rolling(50).max().shift(1) - c) / a14
    feats["dist_ll50_atr"] = (c - l.rolling(50).min().shift(1)) / a14
    day = df.index.normalize()
    daily = pd.DataFrame({"dh": h.groupby(day).max(), "dl": l.groupby(day).min()})
    feats["dist_pdh_atr"] = (day.map(daily["dh"].shift(1)) - c) / a14
    feats["dist_pdl_atr"] = (c - day.map(daily["dl"].shift(1))) / a14
    # Strictly causal intraday/daily VWAP
    vol_pos = v.clip(lower=1.0)
    vwap = (tp * vol_pos).groupby(day).cumsum() / vol_pos.groupby(day).cumsum()
    feats["vwap_dist_atr"] = (c - vwap) / a14
    vol_mu20 = v.rolling(20).mean()
    vol_sd20 = v.rolling(20).std(ddof=0).replace(0, np.nan)
    feats["vol_z20"] = ((v - vol_mu20) / vol_sd20).clip(-5, 5)
    feats["vol_ratio_5_20"] = (v.rolling(5).mean() / vol_mu20.replace(0, np.nan)).clip(0, 5)
    sv = np.sign(c - o) * v
    feats["signed_vol_5"] = sv.rolling(5).sum() / v.rolling(5).sum().replace(0, np.nan)
    feats["signed_vol_20"] = sv.rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)

    # --- Group 6: Cyclical Time & Session Encodings (7) ---
    hr = df.index.hour + df.index.minute / 60.0
    dow = df.index.dayofweek
    feats["hour_sin"] = np.sin(2.0 * np.pi * hr / 24.0)
    feats["hour_cos"] = np.cos(2.0 * np.pi * hr / 24.0)
    feats["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
    feats["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)
    feats["is_asia"] = ((hr >= 0) & (hr < 7)).astype(np.float32)
    feats["is_london"] = ((hr >= 7) & (hr < 13)).astype(np.float32)
    feats["is_ny"] = ((hr >= 13) & (hr < 20)).astype(np.float32)

    return pd.DataFrame(feats, index=df.index).astype(np.float32)
