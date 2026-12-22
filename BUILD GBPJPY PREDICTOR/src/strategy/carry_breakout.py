"""Primary rule-based signal generator: GBP/JPY 1H Carry-Aligned Breakout (GJ_H1_CARRY_BO).

Rules (evaluated at H1 bar i close -> fills on H1 bar i+1 open):
  - LONG (+1):  D-1 Carry Bias == +1 AND close > prior 20h High AND ADX(14) >= 20
  - SHORT (-1): D-1 Carry Bias == -1 AND close < prior 20h Low  AND ADX(14) >= 20
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import StrategyConfig


def generate_signals(df: pd.DataFrame, cfg: StrategyConfig = StrategyConfig()) -> np.ndarray:
    cb = df["carry_bias"].values
    close = df["close"].values
    hh = df["hh20"].values
    ll = df["ll20"].values
    adx_val = df["adx14"].values

    long_cond = (cb == 1) & (close > hh) & (adx_val >= cfg.adx_min)
    short_cond = (cb == -1) & (close < ll) & (adx_val >= cfg.adx_min)
    return np.where(long_cond, 1, np.where(short_cond, -1, 0)).astype(np.int8)
