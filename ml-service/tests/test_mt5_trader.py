from __future__ import annotations

from app.execution.mt5_trader import ExnessMt5DemoTrader, calculate_mt5_lot_size


def test_exness_usd_micro_lot_sizing():
    # Exness XAUUSDm: 1.00 lot = 100 oz, tick_size = 0.01, tick_value = $1.00 per 0.01 move
    # $1,000 account, 1% risk = $10 budget, $5.00 SL + $0.25 spread = $5.25 -> 1 lot risks $525 -> 0.01 lot risks $5.25 <= $10
    res = calculate_mt5_lot_size(
        account_equity=1000.0,
        risk_pct=1.0,
        risk_multiplier=1.0,
        sl_distance_price=5.0,
        trade_tick_size=0.01,
        trade_tick_value=1.0,
        volume_min=0.01,
        volume_step=0.01,
        estimated_spread_price=0.25,
    )
    assert res.ok is True
    assert res.lots == 0.01
    assert res.estimated_loss_at_sl_acct_ccy <= res.risk_budget_acct_ccy


def test_exness_gbp_quarter_size_scaling():
    # GBP account: 1.00 lot tick_value = £0.78 per $0.01 move; £10,000 equity, 2% risk, 0.25x sideways = £50 budget
    res = calculate_mt5_lot_size(
        account_equity=10000.0,
        risk_pct=2.0,
        risk_multiplier=0.25,
        sl_distance_price=6.0,
        trade_tick_size=0.01,
        trade_tick_value=0.78,
        volume_min=0.01,
        volume_step=0.01,
        estimated_spread_price=0.25,
    )
    assert res.ok is True
    assert res.risk_budget_acct_ccy == 50.0
    assert res.lots == 0.10
    assert res.estimated_loss_at_sl_acct_ccy <= 50.0


def test_exness_small_account_rejects_oversized_min_lot():
    # $50 account, 1% risk = $0.50 budget — 0.01 lot on $5 SL risks $5.25, must safely refuse
    res = calculate_mt5_lot_size(
        account_equity=50.0,
        risk_pct=1.0,
        risk_multiplier=1.0,
        sl_distance_price=5.0,
        trade_tick_size=0.01,
        trade_tick_value=1.0,
        volume_min=0.01,
        volume_step=0.01,
        estimated_spread_price=0.25,
    )
    assert res.ok is False
    assert res.lots == 0.0


def test_mt5_reserve_trader_defaults_to_demo_only_and_disabled():
    trader = ExnessMt5DemoTrader()
    assert trader.demo_only is True
    assert trader.enabled is False
