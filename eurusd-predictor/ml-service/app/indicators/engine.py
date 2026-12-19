from __future__ import annotations

import numpy as np
import pandas as pd


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal, scale-invariant technical indicators for EUR/USD (5-decimal FX)."""
    o = df["open"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)
    v = df["volume"].astype(float).clip(lower=1.0)

    out = pd.DataFrame(index=df.index)
    out["ema_9"] = c.ewm(span=9, adjust=False).mean()
    out["ema_20"] = c.ewm(span=20, adjust=False).mean()
    out["ema_50"] = c.ewm(span=50, adjust=False).mean()
    out["ema_200"] = c.ewm(span=200, adjust=False).mean()

    prev_c = c.shift(1)
    tr = pd.concat([(h - l).abs(), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    out["atr_14"] = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    out["atr_pct"] = (out["atr_14"] / c.replace(0, np.nan)) * 100.0

    # Wilder RSI 14
    delta = c.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    out["rsi_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # MACD (12, 26, 9)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    sig = macd.ewm(span=9, adjust=False).mean()
    out["macd_hist"] = macd - sig

    # ADX 14
    up_move = h.diff()
    dn_move = -l.diff()
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    atr_s = out["atr_14"].replace(0.0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1.0 / 14.0, adjust=False).mean() / atr_s
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1.0 / 14.0, adjust=False).mean() / atr_s
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    out["adx_14"] = dx.ewm(alpha=1.0 / 14.0, adjust=False).mean().fillna(20.0)

    # Bollinger %B & Bandwidth (20, 2)
    ma20 = c.rolling(20).mean()
    sd20 = c.rolling(20).std()
    bb_up = ma20 + 2.0 * sd20
    bb_lo = ma20 - 2.0 * sd20
    out["bb_pct_b"] = (c - bb_lo) / (bb_up - bb_lo).replace(0.0, np.nan)
    out["bb_width"] = (bb_up - bb_lo) / ma20.replace(0.0, np.nan)

    # Daily UTC Session VWAP (strictly causal cumulative within each UTC trading day)
    typical = (h + l + c) / 3.0
    day_key = df.index.floor("D")
    pv_cum = (typical * v).groupby(day_key).cumsum()
    v_cum = v.groupby(day_key).cumsum()
    out["session_vwap"] = pv_cum / v_cum.replace(0.0, np.nan)

    # Relative tick volume
    out["vol_ratio"] = v / v.rolling(20).mean().replace(0.0, np.nan)
    return out
