"""Phase 3 & 4 Verification Tests: Execution, Bid/Ask, Margin, P&L, Drawdown & Reproducibility."""

from __future__ import annotations

import pandas as pd

from app.backtest_engine.event_engine import (
    ExecutionConfig,
    RiskConfig,
    _bid_ask,
    classify_session,
    run_event_driven_backtest,
)


def test_bid_ask_and_rollover_spread() -> None:
    bid, ask, sp = _bid_ask(1.10000, 1.2, "LONDON", 2.5)
    assert round((ask - bid) * 10000.0, 2) == 1.2
    assert bid < 1.10000 < ask

    bid_r, ask_r, sp_r = _bid_ask(1.10000, 1.2, "ROLLOVER", 2.5)
    assert round(sp_r, 2) == 3.0
    assert round((ask_r - bid_r) * 10000.0, 2) == 3.0


def test_session_classification() -> None:
    assert classify_session(pd.Timestamp("2025-05-01 03:00:00", tz="UTC")) == "ASIA"
    assert classify_session(pd.Timestamp("2025-05-01 09:00:00", tz="UTC")) == "LONDON"
    assert classify_session(pd.Timestamp("2025-05-01 13:00:00", tz="UTC")) == "NY_OVERLAP"
    assert classify_session(pd.Timestamp("2025-05-01 22:00:00", tz="UTC")) == "ROLLOVER"


def test_reproducibility_and_accounting_invariants() -> None:
    r1 = run_event_driven_backtest(
        model_id="acclaimed_backtest",
        start_date="2025-01-01",
        end_date="2025-06-30",
        exec_cfg=ExecutionConfig(spread_pips=1.2, slippage_pips=0.3),
        risk_cfg=RiskConfig(initial_capital=10000.0, risk_pct_per_trade=1.0),
        include_full_frames=False,
    )
    r2 = run_event_driven_backtest(
        model_id="acclaimed_backtest",
        start_date="2025-01-01",
        end_date="2025-06-30",
        exec_cfg=ExecutionConfig(spread_pips=1.2, slippage_pips=0.3),
        risk_cfg=RiskConfig(initial_capital=10000.0, risk_pct_per_trade=1.0),
        include_full_frames=False,
    )
    # Exact reproducibility
    assert r1["analytics"]["profitability"] == r2["analytics"]["profitability"]
    assert len(r1["trades"]) == len(r2["trades"])
    assert len(r1["decisions"]) == len(r2["decisions"])

    # Data integrity
    assert r1["data_audit"]["duplicate_timestamps"] == 0
    assert r1["data_audit"]["null_ohlc"] == 0

    # Accounting invariant: initial_capital + sum(net_pnl) == final closed balance
    sum_pnl = sum(t["net_pnl_usd"] for t in r1["trades"])
    if r1["trades"]:
        assert abs((10000.0 + sum_pnl) - r1["trades"][-1]["balance_after"]) < 0.15

    # Every bar has a recorded decision (including HOLDs)
    assert len(r1["decisions"]) == r1["data_audit"]["bars"]
    assert r1["decisions_summary"]["hold_or_rejected"] > 0

    # Equity & margin invariants on every step
    for eq in r1["equity_curve"]:
        assert abs((eq["balance"] + eq["unrealized_pnl"]) - eq["equity"]) < 0.05
        assert abs((eq["equity"] - eq["used_margin"]) - eq["free_margin"]) < 0.05
        assert eq["drawdown_pct"] >= 0.0
