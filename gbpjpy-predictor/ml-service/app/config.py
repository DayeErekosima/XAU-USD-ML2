from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACT_DIR = ROOT_DIR / "artifacts"
DB_PATH = DATA_DIR / "gbpjpy_predictions.db"
GOLD_ENV_PATH = PROJECT_ROOT.parent / "aurum" / ".env"


def _read_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def resolve_oanda_credentials() -> tuple[Optional[str], Optional[str]]:
    token = os.getenv("OANDA_API_TOKEN")
    account = os.getenv("OANDA_ACCOUNT_ID")
    if token and account:
        return token, account
    for candidate in (PROJECT_ROOT / ".env", GOLD_ENV_PATH):
        env_map = _read_env_file(candidate)
        token = token or env_map.get("OANDA_API_TOKEN")
        account = account or env_map.get("OANDA_ACCOUNT_ID")
    return token, account


class Settings(BaseModel):
    SYMBOL: str = "GBP/JPY"
    OANDA_INSTRUMENT: str = "GBP_JPY"
    PIP_SIZE: float = 0.01  # 1 pip = 0.01 for JPY crosses
    ASSUMED_SPREAD_PRICE: float = 0.025  # 2.5 pips OANDA typical GBP/JPY spread
    ASSUMED_SLIPPAGE_PRICE: float = 0.005  # 0.5 pip each way
    SKIP_NY_ROLLOVER_UTC: bool = True


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
