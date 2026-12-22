"""Independent Risk & Position-Sizing Engine (cannot be overridden by the ML model).

Enforces:
  - Fixed percentage risk (0.25% default) floored down to 0.01 lot increments
  - Estimated spread + slippage included inside the stop-loss denominator
  - Daily loss limit (1.0%), weekly loss limit (3.0%), max drawdown kill-switch (15.0%)
  - 24-hour trading pause after 3 consecutive losing trades
  - Max 1 concurrent open position, martingale strictly disabled
"""
from __future__ import annotations

import math

from src.config import RiskConfig


def validate_and_size(
    *,
    cfg: RiskConfig,
    equity: float,
    peak_equity: float,
    daily_pnl: float,
    day_start_equity: float,
    weekly_pnl: float,
    week_start_equity: float,
    open_positions: int,
    sl_pips: float,
    est_cost_pips: float,
    paused_until_ts,
    now_ts,
) -> tuple[bool, float, str]:
    """Returns (allowed, lots, rejection_reason)."""
    if open_positions >= cfg.max_open_positions:
        return False, 0.0, "MAX_OPEN_POSITIONS"
    if paused_until_ts is not None and now_ts < paused_until_ts:
        return False, 0.0, "CONSECUTIVE_LOSS_PAUSE"
    if sl_pips < cfg.min_sl_pips:
        return False, 0.0, "SL_TOO_TIGHT"

    dd_pct = ((peak_equity - equity) / peak_equity * 100.0) if peak_equity > 0 else 100.0
    if dd_pct >= cfg.max_drawdown_pct:
        return False, 0.0, "MAX_DRAWDOWN_BREACHED"
    daily_loss_pct = (-daily_pnl / day_start_equity * 100.0) if day_start_equity > 0 else 0.0
    if daily_loss_pct >= cfg.max_daily_loss_pct:
        return False, 0.0, "MAX_DAILY_LOSS_BREACHED"
    weekly_loss_pct = (-weekly_pnl / week_start_equity * 100.0) if week_start_equity > 0 else 0.0
    if weekly_loss_pct >= cfg.max_weekly_loss_pct:
        return False, 0.0, "MAX_WEEKLY_LOSS_BREACHED"

    if cfg.sizing_mode == "fixed_lot":
        raw_lots = cfg.fixed_lot
    elif cfg.sizing_mode == "pct_risk":
        risk_usd = equity * (cfg.risk_pct_per_trade / 100.0)
        eff_stop_pips = sl_pips + est_cost_pips
        raw_lots = risk_usd / (eff_stop_pips * cfg.usd_per_pip_per_lot)
    else:
        raise ValueError(f"Unsupported sizing_mode: {cfg.sizing_mode}")

    lots = math.floor(raw_lots * 100.0) / 100.0
    if lots < cfg.min_lots:
        return False, 0.0, "BELOW_MIN_LOT"
    return True, min(cfg.max_lots, lots), "OK"
