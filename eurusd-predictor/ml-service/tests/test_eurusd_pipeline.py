from __future__ import annotations

import numpy as np
import pandas as pd

from app.data.macro_intraday import compute_usd_ex_eur_index, evaluate_eurusd_macro_gate
from app.ml.decision import build_eurusd_two_stage_decision


def test_usd_ex_eur_index_computes_cleanly():
    idx = pd.date_range("2026-12-16T08:00:00Z", periods=3, freq="15min")
    ser = compute_usd_ex_eur_index({
        "USD_JPY": pd.Series([153.0, 153.5, 154.0], index=idx),
        "GBP_USD": pd.Series([1.27, 1.268, 1.265], index=idx),
        "USD_CAD": pd.Series([1.42, 1.422, 1.425], index=idx),
        "USD_SEK": pd.Series([10.95, 10.98, 11.00], index=idx),
        "USD_CHF": pd.Series([0.89, 0.892, 0.895], index=idx),
    })
    assert len(ser) == 3
    assert float(ser.iloc[-1]) > float(ser.iloc[0])  # Broad USD strengthened


def test_eurusd_macro_gate_blocks_buy_into_usd_yield_surge():
    res = evaluate_eurusd_macro_gate(
        side="BUY",
        macro_snapshot={
            "available": True,
            "usd_ret_1h_pct": 0.20,
            "usd_above_ema9": True,
            "us10y_ret_1h_pct": 0.50,
        },
    )
    assert res["blocked"] is True


def test_eurusd_decision_builds_5_decimal_pip_setup():
    out = build_eurusd_two_stage_decision(
        reference_price=1.05250,
        atr_15m=0.00080,
        atr_1h=0.00160,
        hourly_probs=np.array([0.20, 0.25, 0.55]),  # 73.3% bullish cond
        hourly_expected_move_price=0.00120,
        hourly_conformal_q80_price=0.00180,
        hourly_disagreement=0.02,
        sniper_15m={
            "triggered": True,
            "primary_trigger": "15m Session VWAP Pullback",
            "triggers_fired": ["VWAP_PULLBACK"],
            "confluence_boost": False,
            "sl_anchor_price": 1.05180,
            "reason": "Confirmed",
        },
        regime="TRENDING_BULLISH",
        h4_direction="BULLISH",
        daily_direction="BULLISH",
    )
    assert out["decision"] == "BUY"
    assert out["trade_setup"] is not None
    assert out["trade_setup"]["stop_loss"] < 1.05250
    assert out["trade_setup"]["take_profit_1"] > 1.05250
    assert out["trade_setup"]["risk_multiplier"] == 1.0
