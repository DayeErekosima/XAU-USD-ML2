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
    EVENT_RISK_BEFORE_MIN: int = 30
    EVENT_RISK_AFTER_MIN: int = 15
    EVENT_RISK_STALE_HOURS: int = 24
    EVENT_RISK_FAIL_CLOSED: bool = False
    # Phase 2 & 3 centralized execution & timing parameters (identical across backtest & live)
    # Demo testing: 0.53 (~7 trades/wk); Production deployment: set MIN_HOURLY_DIRECTIONAL_PROB=0.56 in .env
    MIN_HOURLY_DIRECTIONAL_PROB: float = 0.53
    MIN_EXPECTED_MOVE_USD: float = 4.0
    MAX_TARGET_DISTANCE_USD: float | None = None
    TRADING_SESSION_START_HOUR_UTC: int = 7   # London Open (07:00 UTC)
    TRADING_SESSION_END_HOUR_UTC: int = 19    # 3 hours before NY Close (19:00 UTC)
    ENFORCE_15M_EMA9_ANTI_FIGHT: bool = True
    ENABLE_LIVE_DXY_MACRO_FILTER: bool = True
    OANDA_API_TOKEN: str | None = None
    OANDA_ACCOUNT_ID: str | None = None
    MAX_NEUTRAL_PROB: float = 0.55
    ENTRY_EXPIRY_MAX_MINUTE: int = 30
    MIN_REMAINING_MOVE_ATR_1H: float = 0.40
    MAX_SPREAD_TO_SL_RATIO: float = 0.25
    MAX_COST_TO_REWARD_RATIO: float = 0.15
    SKIP_SIDEWAYS: bool = False
    SKIP_LOW_VOLATILITY: bool = False
    SIDEWAYS_RISK_MULTIPLIER: float = 0.25
    SKIP_MTF_COUNTERTREND: bool = True
    H4_DISAGREEMENT_PROB_PENALTY: float = 0.02
    EV_OPPORTUNITY_THRESHOLD_R: float = 0.15
    MIN_NET_RR: float = 1.50


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
