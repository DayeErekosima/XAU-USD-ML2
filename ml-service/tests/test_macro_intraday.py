from __future__ import annotations

import pandas as pd

from app.data.macro_intraday import (
    compute_ice_dxy_series,
    evaluate_intraday_macro_confirmation,
)


def test_ice_dxy_formula_produces_realistic_index():
    idx = pd.date_range("2026-12-16T08:00:00Z", periods=3, freq="15min")
    dxy = compute_ice_dxy_series({
        "EUR_USD": pd.Series([1.05, 1.05, 1.05], index=idx),
        "USD_JPY": pd.Series([153.0, 153.0, 153.0], index=idx),
        "GBP_USD": pd.Series([1.27, 1.27, 1.27], index=idx),
        "USD_CAD": pd.Series([1.42, 1.42, 1.42], index=idx),
        "USD_SEK": pd.Series([10.95, 10.95, 10.95], index=idx),
        "USD_CHF": pd.Series([0.89, 0.89, 0.89], index=idx),
    })
    assert len(dxy) == 3
    assert 100.0 < float(dxy.iloc[-1]) < 112.0


def test_macro_filter_blocks_gold_buy_when_dxy_and_us10y_surge():
    snap = {
        "available": True,
        "feed_status": "LIVE",
        "dxy": 106.8,
        "dxy_ret_1h_pct": 0.22,
        "dxy_above_ema9": True,
        "us10y_ret_1h_pct": 0.65,
    }
    res = evaluate_intraday_macro_confirmation(side="BUY", macro_snapshot=snap)
    assert res["blocked"] is True
    assert "REJECTED_MACRO_HEADWIND" in res["reason"]


def test_macro_filter_allows_gold_sell_with_dxy_us10y_tailwind():
    snap = {
        "available": True,
        "feed_status": "LIVE",
        "dxy": 106.8,
        "dxy_ret_1h_pct": 0.22,
        "dxy_above_ema9": True,
        "us10y_ret_1h_pct": 0.65,
    }
    res = evaluate_intraday_macro_confirmation(side="SELL", macro_snapshot=snap)
    assert res["blocked"] is False
    assert res["tailwind"] is True


def test_macro_filter_fails_open_when_offline():
    res = evaluate_intraday_macro_confirmation(side="BUY", macro_snapshot={"available": False})
    assert res["blocked"] is False
