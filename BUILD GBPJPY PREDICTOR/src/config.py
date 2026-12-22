"""Central configuration for BUILD GBPJPY PREDICTOR (paths, strategy, risk, and split dates)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

H1_DATA_PATH = DATA_DIR / "gbpjpy_1h.pkl"
FUNDAMENTALS_PATH = DATA_DIR / "gbpjpy_fundamentals_daily.pkl"

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

PIP_SIZE: float = 0.01  # 1 pip on GBP/JPY = 0.01 JPY
DEFAULT_USD_PER_PIP_PER_LOT: float = 6.67  # ~1,000 JPY / 150 USDJPY


@dataclass(frozen=True)
class SplitConfig:
    """Fixed chronological experiment boundaries (2025-2026 stays locked until final evaluation)."""
    train_start: str = "2016-01-01"
    oof_years: tuple[int, ...] = (2019, 2020, 2021, 2022, 2023, 2024)
    oos_start: str = "2025-01-01"


@dataclass(frozen=True)
class StrategyConfig:
    adx_min: float = 20.0
    breakout_lookback: int = 20
    sl_atr: float = 3.0
    tp_atr: float = 2.1
    max_hold_bars: int = 48        # 48 hours max hold
    spread_pips: float = 1.8       # IG / Capital.com typical London/NY GBP/JPY spread
    slippage_pips: float = 0.2     # per side (2.2p total round-trip cost)


@dataclass(frozen=True)
class RiskConfig:
    initial_capital: float = 10_000.0
    sizing_mode: str = "pct_risk"        # "pct_risk" or "fixed_lot"
    risk_pct_per_trade: float = 0.25     # 0.25% equity risk per trade
    fixed_lot: float = 0.10
    max_open_positions: int = 1
    max_daily_loss_pct: float = 1.0
    max_weekly_loss_pct: float = 3.0
    max_drawdown_pct: float = 15.0
    max_consecutive_losses: int = 3
    pause_hours_after_streak: int = 24
    min_sl_pips: float = 10.0
    min_lots: float = 0.01
    max_lots: float = 5.0
    usd_per_pip_per_lot: float = DEFAULT_USD_PER_PIP_PER_LOT
