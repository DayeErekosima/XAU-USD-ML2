"""Universal configuration for NEXT_CANDLE_AI (XAU_USD, GBP_JPY, EUR_USD across 4h and 15m)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DATASETS_DIR = DATA_DIR / "datasets"

for _d in (RAW_DIR, DATASETS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str          # OANDA instrument name
    short_name: str      # File prefix (e.g. xauusd)
    pip_size: float
    decimals: int
    default_start_4h: str
    default_start_15m: str


INSTRUMENTS: dict[str, InstrumentSpec] = {
    "XAU_USD": InstrumentSpec("XAU_USD", "xauusd", 0.10, 2, "2010-01-01T00:00:00Z", "2020-01-01T00:00:00Z"),
    "GBP_JPY": InstrumentSpec("GBP_JPY", "gbpjpy", 0.01, 3, "2010-01-01T00:00:00Z", "2020-01-01T00:00:00Z"),
    "EUR_USD": InstrumentSpec("EUR_USD", "eurusd", 0.0001, 5, "2010-01-01T00:00:00Z", "2020-01-01T00:00:00Z"),
}

GRANULARITY_MAP: dict[str, str] = {
    "1d": "D",
    "4h": "H4",
    "1h": "H1",
    "15m": "M15",
}

TF_MINUTES: dict[str, int] = {"1d": 1440, "4h": 240, "1h": 60, "15m": 15}


def resolve_oanda_token() -> str | None:
    tok = os.environ.get("OANDA_API_TOKEN")
    if tok:
        return tok.strip()
    for cand in (PROJECT_ROOT / ".env", PROJECT_ROOT.parent / "aurum" / ".env"):
        if not cand.exists():
            continue
        for line in cand.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("OANDA_API_TOKEN") and "=" in line:
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None
