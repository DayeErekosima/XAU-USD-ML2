"""Raw -> processed candle cleaning. Every removal is counted and reported; nothing is silently dropped.

Processed schema (UTC DatetimeIndex, left-labelled bar open time):
    bid_o..bid_c, ask_o..ask_c, mid_o..mid_c, spread_o_pips, spread_c_pips, volume, is_flat
"""
from __future__ import annotations

import pandas as pd

from src.config import CFG, PROCESSED_DIR

SIDES = ("o", "h", "l", "c")


def processed_path(tf: str):
    return PROCESSED_DIR / f"eurusd_{tf}.pkl"


def clean_candles(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    log: dict[str, int] = {"raw_rows": int(len(raw))}
    df = raw.copy()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")

    n = len(df); df = df[df["complete"]]; log["dropped_incomplete"] = n - len(df)
    n = len(df); df = df[~df.index.duplicated(keep="last")].sort_index(); log["dropped_duplicates"] = n - len(df)
    n = len(df); df = df[df.index.dayofweek != 5]; log["dropped_saturday"] = n - len(df)

    # OHLC consistency per side
    bad = pd.Series(False, index=df.index)
    for s in ("bid", "ask"):
        hi = df[[f"{s}_o", f"{s}_c"]].max(axis=1)
        lo = df[[f"{s}_o", f"{s}_c"]].min(axis=1)
        bad |= (df[f"{s}_h"] < hi) | (df[f"{s}_l"] > lo) | (df[f"{s}_h"] < df[f"{s}_l"])
    log["dropped_ohlc_inconsistent"] = int(bad.sum())
    df = df[~bad]

    # Crossed quotes (ask < bid at close) are physically invalid
    crossed = df["ask_c"] < df["bid_c"]
    log["dropped_crossed_quotes"] = int(crossed.sum())
    df = df[~crossed]

    for s in SIDES:
        df[f"mid_{s}"] = (df[f"bid_{s}"] + df[f"ask_{s}"]) / 2.0
    df["spread_o_pips"] = (df["ask_o"] - df["bid_o"]) / CFG.pip_size
    df["spread_c_pips"] = (df["ask_c"] - df["bid_c"]) / CFG.pip_size
    df["is_flat"] = df["mid_h"] == df["mid_l"]  # flagged, not dropped
    log["flagged_flat_bars"] = int(df["is_flat"].sum())
    log["processed_rows"] = int(len(df))
    return df.drop(columns=["complete"]), log


def build_processed(tf: str, raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df, log = clean_candles(raw)
    df.to_pickle(processed_path(tf))
    return df, log


def resample_mid(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Aggregate lower-TF mid candles to a higher TF (left-labelled, closed-left), dropping empty bins."""
    rule = f"{minutes}min"
    g = df.resample(rule, label="left", closed="left")
    out = pd.DataFrame(
        {
            "mid_o": g["mid_o"].first(),
            "mid_h": g["mid_h"].max(),
            "mid_l": g["mid_l"].min(),
            "mid_c": g["mid_c"].last(),
            "n": g["mid_c"].count(),
        }
    )
    return out[out["n"] > 0]
