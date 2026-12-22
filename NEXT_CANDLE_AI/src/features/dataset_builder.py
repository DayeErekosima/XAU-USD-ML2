"""Builds the ready-to-train High-Dimensional Time-Series Dataset with exact 1-row-shifted targets:

  Row t:   price_now = close[t]  |  target_next_close = close[t+1]
  Row t+1: price_now = close[t+1]|  target_next_close = close[t+2] (or NaN on the latest live bar!)

Outputs:
  data/datasets/{short_name}_{tf}_dataset.pkl   (fast local reload)
  data/datasets/{short_name}_{tf}_dataset.csv.gz (portable upload for Google Colab!)
  data/datasets/{short_name}_{tf}_schema.json    (exact feature list & metadata)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATASETS_DIR, INSTRUMENTS
from src.data.autofill_candles import raw_candle_path
from src.data.autofill_macro import MACRO_PATH
from src.features.mtf_macro import attach_htf_context, attach_macro_context
from src.features.price_tech import compute_price_features


def build_next_candle_dataset(
    symbol: str = "XAU_USD",
    tf: str = "4h",
    *,
    candles_df: pd.DataFrame | None = None,
    htf_dfs: dict[str, pd.DataFrame] | None = None,
    macro_df: pd.DataFrame | None = None,
    save: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    spec = INSTRUMENTS[symbol]
    if candles_df is None:
        p = raw_candle_path(symbol, tf)
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}. Run `python -m src.data.autofill_candles {symbol}` first.")
        candles_df = pd.read_pickle(p)

    df = candles_df.sort_index()
    df = df[df["high"] > df["low"]].copy()

    # 1. Granular base-TF technical features (~65)
    parts = [compute_price_features(df)]

    # 2. Strictly closed Higher-TF context
    htf_plan = {"4h": [("1d", "d1")], "15m": [("1h", "h1"), ("4h", "h4")], "1h": [("4h", "h4"), ("1d", "d1")]}
    for h_tf, pref in htf_plan.get(tf, []):
        h_df = htf_dfs.get(h_tf) if htf_dfs else None
        if h_df is None:
            hp = raw_candle_path(symbol, h_tf)
            if hp.exists():
                h_df = pd.read_pickle(hp)
        if h_df is not None and not h_df.empty:
            h_df = h_df[h_df["high"] > h_df["low"]].sort_index()
            parts.append(attach_htf_context(df, h_df, tf, h_tf, pref))

    # 3. Strictly D-1 lagged global macro context
    if macro_df is None and MACRO_PATH.exists():
        macro_df = pd.read_pickle(MACRO_PATH)
    if macro_df is not None and not macro_df.empty:
        parts.append(attach_macro_context(df, macro_df, tf))

    X = pd.concat(parts, axis=1)
    # Replace infinities & drop initial indicator warmup rows (first 200 bars)
    X = X.replace([np.inf, -np.inf], np.nan)
    feature_cols = list(X.columns)

    # 4. Exact 1-row shifted targets (price_now -> next candle close/high/low/direction)
    out = pd.DataFrame(index=df.index)
    out["price_now"] = df["close"].astype(np.float64)
    out["target_next_close"] = df["close"].shift(-1).astype(np.float64)
    out["target_next_log_ret"] = np.log(df["close"].shift(-1) / df["close"]).astype(np.float32)
    out["target_next_high_ret"] = np.log(df["high"].shift(-1) / df["close"]).astype(np.float32)
    out["target_next_low_ret"] = np.log(df["low"].shift(-1) / df["close"]).astype(np.float32)
    out["target_next_dir"] = np.where(df["close"].shift(-1).isna(), np.nan, (df["close"].shift(-1) > df["close"]).astype(np.float32))

    full = pd.concat([out, X], axis=1).iloc[200:].copy()
    # Forward-fill any rare isolated NaNs in features (strictly causal) then fill remaining leading NaNs with 0
    full[feature_cols] = full[feature_cols].ffill().fillna(0.0)

    if save:
        stem = f"{spec.short_name}_{tf}_dataset"
        full.to_pickle(DATASETS_DIR / f"{stem}.pkl")
        full.to_csv(DATASETS_DIR / f"{stem}.csv.gz", compression="gzip")
        schema = {
            "symbol": symbol,
            "timeframe": tf,
            "rows": int(len(full)),
            "start_utc": str(full.index[0]),
            "end_utc": str(full.index[-1]),
            "num_features": len(feature_cols),
            "feature_cols": feature_cols,
            "target_cols": ["target_next_close", "target_next_log_ret", "target_next_high_ret", "target_next_low_ret", "target_next_dir"],
        }
        (DATASETS_DIR / f"{stem}_schema.json").write_text(json.dumps(schema, indent=2))
        print(f"[DATASET] {symbol} {tf}: {len(full):,} rows x {len(feature_cols)} features -> {stem}.csv.gz", flush=True)
    return full, feature_cols


if __name__ == "__main__":
    sym = sys.argv[1] if len(sys.argv) > 1 else "XAU_USD"
    tfs = sys.argv[2:] if len(sys.argv) > 2 else ["4h", "15m"]
    for tf in tfs:
        build_next_candle_dataset(sym, tf)
