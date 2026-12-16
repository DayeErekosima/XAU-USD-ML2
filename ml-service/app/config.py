from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

ML_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ML_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ENV: str = "development"
    APP_VERSION: str = "0.2.0"
    LOG_LEVEL: str = "INFO"
    PORT: int = 8001
    DATABASE_URL: str | None = None
    SERVICE_TOKEN: str | None = None
    MODEL_ARTIFACT_URI: str = "./artifacts/models"
    ASSUMED_SPREAD_USD: float = 0.30
    ASSUMED_SLIPPAGE_USD: float = 0.10


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
