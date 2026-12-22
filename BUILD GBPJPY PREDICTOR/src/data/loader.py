"""Data loading and basic integrity validation for GBP/JPY 1H candles and daily fundamentals."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import FUNDAMENTALS_PATH, H1_DATA_PATH


def load_h1_candles(path: Path = H1_DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing 1H candle archive: {path}")
    df = pd.read_pickle(path)
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("H1 dataset must have a UTC DatetimeIndex")
    df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    # Strip flat weekend/holiday placeholder bars
    df = df[df["high"] > df["low"]].copy()
    return df


def load_daily_fundamentals(path: Path = FUNDAMENTALS_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing daily fundamentals archive: {path}")
    df = pd.read_pickle(path)
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Fundamentals dataset must have a UTC DatetimeIndex")
    df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df
