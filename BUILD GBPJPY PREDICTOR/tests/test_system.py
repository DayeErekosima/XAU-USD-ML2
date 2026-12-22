"""Automated verification suite: zero look-ahead, D-1 macro lag, risk limits, conservative SL tie-break."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtesting.simulator import run_portfolio_backtest
from src.config import RiskConfig, StrategyConfig
from src.features.pipeline import FEATURE_COLS, build_feature_dataframe, extract_ml_matrix
from src.risk.risk_engine import validate_and_size
from src.strategy.carry_breakout import generate_signals


def _synthetic_data(n_h1: int = 400):
    rng = np.random.default_rng(11)
    idx = pd.date_range("2024-02-01 00:00", periods=n_h1, freq="1h", tz="UTC")
    c = 190.0 + np.cumsum(rng.normal(0, 0.15, n_h1))
    o = np.roll(c, 1); o[0] = 190.0
    h = np.maximum(o, c) + rng.uniform(0.05, 0.25, n_h1)
    l = np.minimum(o, c) - rng.uniform(0.05, 0.25, n_h1)
    h1 = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": 500}, index=idx)

    d_idx = pd.date_range("2023-01-01", "2024-03-01", freq="1D", tz="UTC")
    nd = len(d_idx)
    fund = pd.DataFrame({
        "us_10y": 4.0 + np.cumsum(rng.normal(0, 0.02, nd)),
        "vix": 15.0 + np.abs(np.cumsum(rng.normal(0, 0.3, nd))),
        "sp500": 4500.0 + np.cumsum(rng.normal(0, 15.0, nd)),
        "nikkei225": 33000.0 + np.cumsum(rng.normal(0, 120.0, nd)),
        "hyg": 75.0 + np.cumsum(rng.normal(0, 0.2, nd)),
        "eq_ratio_uk_jp": 0.23 + np.cumsum(rng.normal(0, 0.001, nd)),
        "cot_gbp_minus_jpy": np.cumsum(rng.normal(0, 0.02, nd)),
    }, index=d_idx)
    return h1, fund


def test_zero_lookahead_future_candles_and_same_day_macro():
    h1_1, fund_1 = _synthetic_data(400)
    h1_2, fund_2 = h1_1.copy(), fund_1.copy()
    k = 300
    t_k = h1_1.index[k]
    h1_2.iloc[k + 1 :, h1_2.columns.get_loc("close")] += 10.0
    h1_2.iloc[k + 1 :, h1_2.columns.get_loc("high")] += 10.0
    h1_2.iloc[k + 1 :, h1_2.columns.get_loc("low")] -= 10.0
    # Mutate macro on the SAME day as t_k and all future days -> must NOT leak into bar k!
    fund_2.loc[fund_2.index >= t_k.normalize(), "us_10y"] += 5.0

    d1 = build_feature_dataframe(h1_1, fund_1)
    d2 = build_feature_dataframe(h1_2, fund_2)
    pd.testing.assert_frame_equal(d1.iloc[: k + 1], d2.iloc[: k + 1])

    s1, s2 = generate_signals(d1), generate_signals(d2)
    assert np.array_equal(s1[: k + 1], s2[: k + 1])
    X1 = extract_ml_matrix(d1, np.arange(250, k + 1), np.ones(k + 1 - 250, dtype=np.int8))
    X2 = extract_ml_matrix(d2, np.arange(250, k + 1), np.ones(k + 1 - 250, dtype=np.int8))
    assert list(X1.columns) == FEATURE_COLS
    pd.testing.assert_frame_equal(X1, X2)


def test_risk_engine_caps_pause_and_floor_sizing():
    cfg = RiskConfig(initial_capital=10_000.0, risk_pct_per_trade=0.25, max_daily_loss_pct=1.0, max_weekly_loss_pct=3.0)
    now = pd.Timestamp("2025-02-03 10:00", tz="UTC")
    ok, _, rej = validate_and_size(cfg=cfg, equity=9890, peak_equity=10000, daily_pnl=-110, day_start_equity=10000,
                                   weekly_pnl=-110, week_start_equity=10000, open_positions=0, sl_pips=30,
                                   est_cost_pips=2.2, paused_until_ts=None, now_ts=now)
    assert not ok and rej == "MAX_DAILY_LOSS_BREACHED"

    ok, _, rej = validate_and_size(cfg=cfg, equity=9650, peak_equity=10000, daily_pnl=0, day_start_equity=9650,
                                   weekly_pnl=-350, week_start_equity=10000, open_positions=0, sl_pips=30,
                                   est_cost_pips=2.2, paused_until_ts=None, now_ts=now)
    assert not ok and rej == "MAX_WEEKLY_LOSS_BREACHED"

    ok, _, rej = validate_and_size(cfg=cfg, equity=9950, peak_equity=10000, daily_pnl=0, day_start_equity=9950,
                                   weekly_pnl=-50, week_start_equity=10000, open_positions=0, sl_pips=30,
                                   est_cost_pips=2.2, paused_until_ts=now + pd.Timedelta(hours=12), now_ts=now)
    assert not ok and rej == "CONSECUTIVE_LOSS_PAUSE"

    ok, lots, rej = validate_and_size(cfg=cfg, equity=10000, peak_equity=10000, daily_pnl=0, day_start_equity=10000,
                                      weekly_pnl=0, week_start_equity=10000, open_positions=0, sl_pips=30,
                                      est_cost_pips=2.2, paused_until_ts=None, now_ts=now)
    assert ok and rej == "OK" and lots == 0.11


def test_conservative_sl_tiebreak():
    h1, fund = _synthetic_data(230)
    df = build_feature_dataframe(h1, fund)
    df.iloc[223, df.columns.get_loc("high")] += 10.0
    df.iloc[223, df.columns.get_loc("low")] -= 10.0
    sides = np.zeros(len(df), dtype=np.int8)
    sides[221] = 1
    res = run_portfolio_backtest(df, sides, StrategyConfig(spread_pips=1.8, slippage_pips=0.2), RiskConfig(sizing_mode="fixed_lot", fixed_lot=0.10))
    assert len(res["trades"]) == 1 and res["trades"][0]["reason"] == "SL"
