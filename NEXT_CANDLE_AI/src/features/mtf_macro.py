"""Strictly causal Higher-Timeframe (HTF) context and D-1 lagged Global Macro features."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import TF_MINUTES
from src.features.price_tech import _adx_di, _atr, _ema, _rsi


def _roll_z(s: pd.Series, w: int = 252) -> pd.Series:
    mu = s.rolling(w, min_periods=60).mean()
    sd = s.rolling(w, min_periods=60).std().replace(0, np.nan)
    return ((s - mu) / sd).clip(-5, 5)


def attach_htf_context(base_df: pd.DataFrame, htf_df: pd.DataFrame, base_tf: str, htf_tf: str, prefix: str) -> pd.DataFrame:
    """Causally merges completed higher-TF bars: visible ONLY when (htf_open + htf_min) <= (base_open + base_min)."""
    h, l, c = htf_df["high"], htf_df["low"], htf_df["close"]
    a14 = _atr(h, l, c, 14).replace(0, np.nan)
    adx14, _, _ = _adx_di(h, l, c, 14)
    ctx = pd.DataFrame({
        f"{prefix}_avail": htf_df.index + pd.Timedelta(minutes=TF_MINUTES[htf_tf]),
        f"{prefix}_ema20_dist": ((c - _ema(c, 20)) / a14).values,
        f"{prefix}_ema50_dist": ((c - _ema(c, 50)) / a14).values,
        f"{prefix}_adx14": (adx14 / 100.0).values,
        f"{prefix}_rsi14": (_rsi(c, 14) / 100.0).values,
        f"{prefix}_atr_ratio": (a14 / a14.rolling(100, min_periods=30).median().replace(0, np.nan)).values,
        f"{prefix}_log_ret5": (np.log(c / c.shift(5).clip(lower=1e-9))).values,
    }).sort_values(f"{prefix}_avail")

    left = pd.DataFrame({"_t": base_df.index, "dec_t": base_df.index + pd.Timedelta(minutes=TF_MINUTES[base_tf])})
    mg = pd.merge_asof(left, ctx, left_on="dec_t", right_on=f"{prefix}_avail", direction="backward").set_index("_t")
    cols = [col for col in ctx.columns if col != f"{prefix}_avail"]
    return mg[cols].astype(np.float32)


def attach_macro_context(base_df: pd.DataFrame, macro_df: pd.DataFrame, base_tf: str) -> pd.DataFrame:
    """Causally merges D-1 lagged global macro features (avail_time = date + 1 day UTC)."""
    f = macro_df.sort_index().ffill()
    mf = pd.DataFrame({"macro_avail": f.index + pd.Timedelta(days=1)}, index=f.index)
    if "vix" in f.columns:
        mf["macro_vix_z"] = _roll_z(f["vix"])
        mf["macro_vix_ret5"] = f["vix"].pct_change(5).clip(-1, 1)
    if "us_10y" in f.columns:
        mf["macro_us10y_chg20_z"] = _roll_z(f["us_10y"] - f["us_10y"].shift(20))
    if "us_2y_proxy" in f.columns:
        mf["macro_us2y_chg20_z"] = _roll_z(f["us_2y_proxy"] - f["us_2y_proxy"].shift(20))
    if "dxy" in f.columns:
        mf["macro_dxy_ret20"] = f["dxy"].pct_change(20).clip(-0.5, 0.5)
    if "sp500" in f.columns:
        mf["macro_sp500_ret20"] = f["sp500"].pct_change(20).clip(-0.5, 0.5)
    if "brent" in f.columns:
        mf["macro_brent_ret20"] = f["brent"].pct_change(20).clip(-0.5, 0.5)
    if "hyg" in f.columns:
        mf["macro_hyg_ret20"] = f["hyg"].pct_change(20).clip(-0.5, 0.5)

    left = pd.DataFrame({"_t": base_df.index, "dec_t": base_df.index + pd.Timedelta(minutes=TF_MINUTES[base_tf])})
    mg = pd.merge_asof(
        left,
        mf.reset_index(drop=True).sort_values("macro_avail"),
        left_on="dec_t",
        right_on="macro_avail",
        direction="backward",
    ).set_index("_t")
    cols = [col for col in mf.columns if col != "macro_avail"]
    return mg[cols].astype(np.float32)
