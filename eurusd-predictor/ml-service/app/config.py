from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

ML_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = ML_ROOT.parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACT_DIR = ML_ROOT / "artifacts" / "models"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ML_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    SYMBOL: str = "EUR/USD"
    OANDA_INSTRUMENT: str = "EUR_USD"
    PIP_SIZE: float = 0.0001
    PRICE_DECIMALS: int = 5
    PORT: int = 8002
    OANDA_API_TOKEN: str | None = None
    OANDA_ACCOUNT_ID: str | None = None

    # Realistic OANDA EUR_USD execution costs (1.2 pips spread + 0.3 pips slippage = 1.5 pips round-trip)
    ASSUMED_SPREAD_PRICE: float = 0.00012
    ASSUMED_SLIPPAGE_PRICE: float = 0.00003

    # Proven AURUM PROD P1+P2 parameters (adapted to EUR/USD pip/ATR scale)
    MIN_HOURLY_DIRECTIONAL_PROB: float = 0.56
    MIN_EXPECTED_MOVE_ATR_15M: float = 0.60   # Scale-invariant equivalent of $4 min move on Gold
    MIN_EXPECTED_MOVE_PIPS: float = 5.0       # Minimum 5 pips expected move (worth clearing 1.5 pip cost)
    MAX_DISAGREEMENT: float = 0.35
    SKIP_SIDEWAYS: bool = True
    SKIP_LOW_VOLATILITY: bool = True
    SKIP_MTF_COUNTERTREND: bool = True
    SKIP_NY_ROLLOVER_UTC: bool = True         # 21:45–23:15 UTC rollover halt
    ENFORCE_15M_EMA9_ANTI_FIGHT: bool = True
    ENABLE_LIVE_MACRO_FILTER: bool = True


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def resolve_oanda_credentials() -> tuple[str | None, str | None]:
    """Reads OANDA Practice credentials from eurusd-predictor/.env or sibling aurum/.env (never logs secrets)."""
    s = get_settings()
    tok, acct = s.OANDA_API_TOKEN, s.OANDA_ACCOUNT_ID
    if tok and acct:
        return tok.strip(), acct.strip()
    for candidate in (PROJECT_ROOT / ".env", PROJECT_ROOT.parent / "aurum" / ".env"):
        if candidate.exists():
            try:
                vals: dict[str, str] = {}
                for line in candidate.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    vals[k.strip()] = v.strip().strip('"').strip("'")
                tok = tok or vals.get("OANDA_API_TOKEN")
                acct = acct or vals.get("OANDA_ACCOUNT_ID")
                if tok and acct:
                    return tok.strip(), acct.strip()
            except Exception:
                continue
    return tok, acct
