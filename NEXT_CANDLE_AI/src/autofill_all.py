"""One-command autofill pipeline: updates OANDA candles + Global Macro + builds Colab-ready datasets.

Usage:
    python -m src.autofill_all XAU_USD 4h 15m
    python -m src.autofill_all GBP_JPY 4h 15m
    python -m src.autofill_all EUR_USD 4h 15m
"""
from __future__ import annotations

import sys

from src.data.autofill_candles import autofill_instrument
from src.data.autofill_macro import autofill_macro
from src.features.dataset_builder import build_next_candle_dataset


def main() -> None:
    symbol = sys.argv[1] if len(sys.argv) > 1 else "XAU_USD"
    tfs = sys.argv[2:] if len(sys.argv) > 2 else ["4h", "15m"]
    print(f"=== AUTOFILLING {symbol} ({', '.join(tfs)}) + GLOBAL MACRO ===", flush=True)
    autofill_instrument(symbol)
    autofill_macro()
    for tf in tfs:
        build_next_candle_dataset(symbol, tf, save=True)
    print("\nAll datasets ready in data/datasets/ (upload *.csv.gz to Google Colab!)", flush=True)


if __name__ == "__main__":
    main()
