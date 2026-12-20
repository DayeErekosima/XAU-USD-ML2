"""Central configuration for the EUR/USD Hybrid Intraday Bot (Phase 1: data infrastructure).

This app is fully independent of AURUM (Gold), eurusd-predictor (macro swing) and gbpjpy-predictor.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
TICKS_DIR = DATA_DIR / "ticks"
REPORTS_DIR = PROJECT_ROOT / "reports"

for _d in (RAW_DIR, PROCESSED_DIR, TICKS_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class DataConfig:
    instrument_oanda: str = "EUR_USD"
    instrument_dukascopy: str = "EURUSD"
    pip_size: float = 0.0001
    # OANDA granularities we collect. M1 = scalping research line, M5 = main entry TF.
    timeframes: tuple[str, ...] = ("M1", "M5", "M15", "H1")
    history_start: str = "2016-01-01T00:00:00Z"
    # Chronological research splits (fixed up front; test period is never used for design).
    train_end: str = "2022-12-31"
    val_end: str = "2024-12-31"
    tf_minutes: dict[str, int] = field(
        default_factory=lambda: {"M1": 1, "M5": 5, "M15": 15, "H1": 60}
    )


CFG = DataConfig()


def resolve_oanda_token() -> str | None:
    """Reads OANDA Practice token from this app's .env or the sibling aurum/.env. Never logs secrets."""
    import os

    tok = os.environ.get("OANDA_API_TOKEN")
    if tok:
        return tok.strip()
    for candidate in (PROJECT_ROOT / ".env", PROJECT_ROOT.parent / "aurum" / ".env"):
        if not candidate.exists():
            continue
        for line in candidate.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("OANDA_API_TOKEN") and "=" in line:
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None
