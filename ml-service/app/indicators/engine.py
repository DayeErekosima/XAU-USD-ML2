from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from app.data.calendar import (
    BARS_PER_YEAR_1D,
    BARS_PER_YEAR_1H,
    BARS_PER_YEAR_4H,
    BARS_PER_YEAR_15M,
    trading_session_label,
)

BARS_PER_YEAR_MAP = {
    "15min": BARS_PER_YEAR_15M,
    "1h": BARS_PER_YEAR_1H,
    "4h": BARS_PER_YEAR_4H,
    "1d": BARS_PER_YEAR_1D,
}


@dataclass(frozen=True)
class IndicatorSpec:
    name: str
    category: str
    params: dict[str, Any]
    warmup_bars: int
    output_columns: tuple[str, ...]
    requires_volume: bool = False


INDICATOR_CATALOG: tuple[IndicatorSpec, ...] = (
    IndicatorSpec("ema_9", "trend", {"period": 9}, 9, ("ema_9",)),
    IndicatorSpec("ema_20", "trend", {"period": 20}, 20, ("ema_20",)),
    IndicatorSpec("ema_50", "trend", {"period": 50}, 50, ("ema_50",)),
    IndicatorSpec("ema_100", "trend", {"period": 100}, 100, ("ema_100",)),
    IndicatorSpec("ema_200", "trend", {"period": 200}, 200, ("ema_200",)),
    IndicatorSpec("sma_20", "trend", {"period": 20}, 20, ("sma_20",)),
    IndicatorSpec("sma_50", "trend", {"period": 50}, 50, ("sma_50",)),
    IndicatorSpec("sma_200", "trend", {"period": 200}, 200, ("sma_200",)),
    IndicatorSpec("macd", "trend", {"fast": 12, "slow": 26, "signal": 9}, 35, ("macd_line", "macd_signal", "macd_hist")),
    IndicatorSpec("adx", "trend", {"period": 14}, 28, ("adx_14", "plus_di_14", "minus_di_14")),
    IndicatorSpec("supertrend", "trend", {"period": 10, "multiplier": 3.0}, 14, ("supertrend", "supertrend_dir")),
    IndicatorSpec("rsi_14", "momentum", {"period": 14}, 15, ("rsi_14",)),
    IndicatorSpec("stoch_rsi", "momentum", {"rsi": 14, "stoch": 14, "k": 3, "d": 3}, 32, ("stoch_rsi_k", "stoch_rsi_d")),
    IndicatorSpec("williams_r", "momentum", {"period": 14}, 14, ("williams_r_14",)),
    IndicatorSpec("roc_10", "momentum", {"period": 10}, 10, ("roc_10",)),
    IndicatorSpec("momentum_10", "momentum", {"period": 10}, 10, ("momentum_10",)),
    IndicatorSpec("bollinger", "volatility", {"period": 20, "std": 2.0}, 20, ("bb_upper", "bb_mid", "bb_lower", "bb_pct_b", "bb_bandwidth")),
    IndicatorSpec("atr_14", "volatility", {"period": 14}, 14, ("atr_14", "atr_pct")),
    IndicatorSpec("keltner", "volatility", {"ema": 20, "atr": 10, "mult": 2.0}, 20, ("keltner_upper", "keltner_mid", "keltner_lower")),
    IndicatorSpec("hist_vol", "volatility", {"window": 96}, 96, ("hist_vol_96",)),
    IndicatorSpec("spread_atr", "volatility", {}, 14, ("spread_to_atr",)),
    IndicatorSpec("volume_ma", "volume", {"period": 20}, 20, ("vol_sma_20", "rvol_20", "vol_spike"), requires_volume=True),
    IndicatorSpec("obv", "volume", {"ema": 20}, 20, ("obv", "obv_ema_20", "vol_price_div"), requires_volume=True),
    IndicatorSpec("session_vwap", "volume", {"reset": "18:00 NY"}, 1, ("session_vwap", "vwap_dist_atr"), requires_volume=True),
)


def _wilder_rma(series: pd.Series, period: int) -> pd.Series:
    """Strictly causal Wilder's RMA (alpha = 1/period, seeded after period observations)."""
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def _compute_supertrend(df: pd.DataFrame, period: int = 10, mult: float = 3.0) -> tuple[pd.Series, pd.Series]:
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    n = len(df)
    tr = np.empty(n, dtype=float)
    tr[0] = high[0] - low[0]
    if n > 1:
        tr[1:] = np.maximum.reduce([
            high[1:] - low[1:],
            np.abs(high[1:] - close[:-1]),
            np.abs(low[1:] - close[:-1]),
        ])
    atr = _wilder_rma(pd.Series(tr, index=df.index), period).to_numpy(dtype=float)
    hl2 = (high + low) / 2.0
    upper_basic = hl2 + mult * atr
    lower_basic = hl2 - mult * atr

    upper = np.full(n, np.nan, dtype=float)
    lower = np.full(n, np.nan, dtype=float)
    st = np.full(n, np.nan, dtype=float)
    direction = np.full(n, np.nan, dtype=float)

    for i in range(n):
        if np.isnan(atr[i]):
            continue
        if i == 0 or np.isnan(upper[i - 1]):
            upper[i] = upper_basic[i]
            lower[i] = lower_basic[i]
            direction[i] = 1.0 if close[i] >= hl2[i] else -1.0
            st[i] = lower[i] if direction[i] == 1.0 else upper[i]
            continue

        upper[i] = (
            upper_basic[i]
            if (upper_basic[i] < upper[i - 1] or close[i - 1] > upper[i - 1])
            else upper[i - 1]
        )
        lower[i] = (
            lower_basic[i]
            if (lower_basic[i] > lower[i - 1] or close[i - 1] < lower[i - 1])
            else lower[i - 1]
        )

        if direction[i - 1] == 1.0:
            direction[i] = -1.0 if close[i] < lower[i] else 1.0
        else:
            direction[i] = 1.0 if close[i] > upper[i] else -1.0

        st[i] = lower[i] if direction[i] == 1.0 else upper[i]

    return pd.Series(st, index=df.index), pd.Series(direction, index=df.index)


def compute_indicators(
    df: pd.DataFrame,
    *,
    timeframe: str = "15min",
    assumed_spread_usd: float = 0.30,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """
    Computes all registered Trend, Momentum, Volatility, and Tick-Volume indicators.
    Strictly causal (passes truncation no-look-ahead test). Warm-up periods stay NaN.
    """
    if df.empty:
        return pd.DataFrame(index=df.index), {spec.name: "UNAVAILABLE_NO_DATA" for spec in INDICATOR_CATALOG}

    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    prev_close = close.shift(1)

    out = pd.DataFrame(index=df.index)

    # --- Trend ---
    for p in (9, 20, 50, 100, 200):
        out[f"ema_{p}"] = close.ewm(span=p, adjust=False, min_periods=p).mean()
    for p in (20, 50, 200):
        out[f"sma_{p}"] = close.rolling(p, min_periods=p).mean()

    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    out["macd_line"] = ema12 - ema26
    out["macd_signal"] = out["macd_line"].ewm(span=9, adjust=False, min_periods=9).mean()
    out["macd_hist"] = out["macd_line"] - out["macd_signal"]

    # True Range & ATR(14) Wilder
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr14 = _wilder_rma(tr, 14)
    out["atr_14"] = atr14
    out["atr_pct"] = (atr14 / close) * 100.0

    # ADX(14) Wilder
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_di = 100.0 * _wilder_rma(pd.Series(plus_dm, index=df.index), 14) / atr14.replace(0, np.nan)
    minus_di = 100.0 * _wilder_rma(pd.Series(minus_dm, index=df.index), 14) / atr14.replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    out["plus_di_14"] = plus_di
    out["minus_di_14"] = minus_di
    out["adx_14"] = _wilder_rma(dx, 14)

    # Supertrend(10, 3)
    out["supertrend"], out["supertrend_dir"] = _compute_supertrend(df, period=10, mult=3.0)

    # --- Momentum ---
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = _wilder_rma(gain, 14)
    avg_loss = _wilder_rma(loss, 14)
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0, np.where(avg_gain > 0, 100.0, 50.0))
    rsi = rsi.where(avg_gain.notna() & avg_loss.notna(), np.nan)
    out["rsi_14"] = rsi

    rsi_min = rsi.rolling(14, min_periods=14).min()
    rsi_max = rsi.rolling(14, min_periods=14).max()
    stoch_raw = (rsi - rsi_min) / (rsi_max - rsi_min).replace(0, np.nan)
    out["stoch_rsi_k"] = stoch_raw.rolling(3, min_periods=3).mean() * 100.0
    out["stoch_rsi_d"] = out["stoch_rsi_k"].rolling(3, min_periods=3).mean()

    hh14 = high.rolling(14, min_periods=14).max()
    ll14 = low.rolling(14, min_periods=14).min()
    out["williams_r_14"] = -100.0 * (hh14 - close) / (hh14 - ll14).replace(0, np.nan)
    out["roc_10"] = ((close - close.shift(10)) / close.shift(10).replace(0, np.nan)) * 100.0
    out["momentum_10"] = close - close.shift(10)
    tp_cci = (high + low + close) / 3.0
    tp_sma20 = tp_cci.rolling(20, min_periods=20).mean()
    tp_mad20 = tp_cci.rolling(20, min_periods=20).apply(lambda x: float(np.mean(np.abs(x - np.mean(x)))), raw=True)
    out["cci_20"] = (tp_cci - tp_sma20) / (0.015 * tp_mad20).replace(0, np.nan)
    out["close"] = close

    # --- Volatility ---
    bb_mid = out["sma_20"]
    bb_std = close.rolling(20, min_periods=20).std(ddof=0)
    out["bb_mid"] = bb_mid
    out["bb_upper"] = bb_mid + 2.0 * bb_std
    out["bb_lower"] = bb_mid - 2.0 * bb_std
    bb_span = (out["bb_upper"] - out["bb_lower"]).replace(0, np.nan)
    out["bb_pct_b"] = (close - out["bb_lower"]) / bb_span
    out["bb_bandwidth"] = bb_span / bb_mid.replace(0, np.nan)

    atr10 = _wilder_rma(tr, 10)
    out["keltner_mid"] = out["ema_20"]
    out["keltner_upper"] = out["ema_20"] + 2.0 * atr10
    out["keltner_lower"] = out["ema_20"] - 2.0 * atr10

    log_ret = np.log(close / prev_close)
    ann_factor = np.sqrt(BARS_PER_YEAR_MAP.get(timeframe, BARS_PER_YEAR_15M))
    out["hist_vol_96"] = log_ret.rolling(96, min_periods=96).std(ddof=1) * ann_factor * 100.0

    spread_series = (
        df["spread_close"].astype(float).fillna(assumed_spread_usd)
        if "spread_close" in df.columns
        else pd.Series(assumed_spread_usd, index=df.index)
    )
    out["spread_to_atr"] = spread_series / atr14.replace(0, np.nan)

    # --- Tick Volume (only when real volume exists; never fabricate zeros!) ---
    has_volume = (
        "volume" in df.columns
        and df["volume"].notna().any()
        and ("volume_type" not in df.columns or (df["volume_type"] == "tick").any())
    )
    availability: dict[str, str] = {}
    for spec in INDICATOR_CATALOG:
        if spec.requires_volume and not has_volume:
            availability[spec.name] = "UNAVAILABLE_NO_VOLUME"
        else:
            availability[spec.name] = "AVAILABLE"

    if has_volume:
        vol = df["volume"].astype(float)
        vol_sma = vol.rolling(20, min_periods=20).mean()
        out["vol_sma_20"] = vol_sma
        out["rvol_20"] = vol / vol_sma.replace(0, np.nan)
        out["vol_spike"] = (out["rvol_20"] > 2.0).astype(float).where(out["rvol_20"].notna(), np.nan)

        sign = np.sign(close.diff().fillna(0.0))
        obv = (sign * vol.fillna(0.0)).cumsum()
        out["obv"] = obv
        out["obv_ema_20"] = obv.ewm(span=20, adjust=False, min_periods=20).mean()
        # Volume-price divergence: 5-bar price slope sign vs 5-bar OBV slope sign (-1 bearish div, +1 bullish div, 0 aligned)
        p_slope = np.sign(close - close.shift(5))
        o_slope = np.sign(obv - obv.shift(5))
        out["vol_price_div"] = np.where((p_slope > 0) & (o_slope < 0), -1.0, np.where((p_slope < 0) & (o_slope > 0), 1.0, 0.0))
        out.loc[close.shift(5).isna(), "vol_price_div"] = np.nan

        # Session VWAP resetting at 18:00 America/New_York daily session open (strictly causal cumsum per session)
        tp = (high + low + close) / 3.0
        sessions = pd.Series(
            [trading_session_label(ts.to_pydatetime()) for ts in df.index],
            index=df.index,
        )
        tpv = (tp * vol.fillna(0.0)).groupby(sessions, sort=False).cumsum()
        cv = vol.fillna(0.0).groupby(sessions, sort=False).cumsum()
        out["session_vwap"] = tpv / cv.replace(0, np.nan)
        out["vwap_dist_atr"] = (close - out["session_vwap"]) / atr14.replace(0, np.nan)
    else:
        for col in ("vol_sma_20", "rvol_20", "vol_spike", "obv", "obv_ema_20", "vol_price_div", "session_vwap", "vwap_dist_atr"):
            out[col] = np.nan

    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    return out, availability
