from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import numpy as np
import pandas as pd

from app.api.models import _infer_single_horizon
from app.api.predictions import compute_evaluation_window
from app.data.events import evaluate_event_risk_from_rows
from app.ml.decision import build_two_stage_decision


def _make_15m_df(n: int = 80) -> pd.DataFrame:
    idx = pd.date_range("2026-12-15 00:00:00+00:00", periods=n, freq="15min")
    base = 3700.0 + np.linspace(0, 12.0, n)
    return pd.DataFrame(
        {
            "open": base - 0.5,
            "high": base + 1.5,
            "low": base - 1.5,
            "close": base + 0.5,
            "spread_close": np.full(n, 0.30),
            "volume": np.full(n, 500.0),
            "volume_type": ["tick"] * n,
            "available_at": idx + pd.Timedelta(minutes=15),
        },
        index=idx,
    )


def test_step_1_1_two_stage_runs_without_15min_champion():
    """Step 1.1: Two-Stage 15m execution MUST work with zero 15min ML model registered."""
    df_15m = _make_15m_df(80)
    hourly_fc = {
        "horizon": "1h",
        "model_status": "TRAINED",
        "probabilities": {"down": 0.25, "neutral": 0.35, "up": 0.40},
        "expected_move_usd": 0.25,
        "conformal_q80_usd": 13.0,
        "disagreement": 0.02,
        "atr_14": 9.5,
        "ensemble_version": "v20261215_1946",
        "feature_schema_hash": "abc123",
        "per_model": {"lgbm": {"weight": 0.51}},
    }

    with (
        patch("app.api.models.registry_cache.get", return_value=None) as mock_get,
        patch("app.api.models.load_candles", return_value=df_15m),
        patch(
            "app.api.models.check_event_risk_window",
            return_value={"in_risk_window": False, "feed_status": "OK", "blocking_event": None, "reason": "Clear"},
        ),
    ):
        res = _infer_single_horizon("15min", df_1d=pd.DataFrame(), hourly_forecast=hourly_fc)

    assert res["model_status"] == "TRAINED"
    assert res["direction"] == "BULLISH"
    assert res["ensemble_version"] == "v20261215_1946"
    assert mock_get.call_count == 0  # Never even queried 15min model cache!


def test_step_1_3_event_risk_lockout_and_fail_safe():
    """Step 1.3: High-impact USD events lock out trading; unconfigured/stale feeds report honestly."""
    now = datetime(2026, 12, 16, 13, 15, tzinfo=timezone.utc)
    fetched = now - timedelta(minutes=20)

    # 1. High-impact US CPI in +15 min -> BLOCKED
    res_block = evaluate_event_risk_from_rows(
        [{"country": "US", "event": "US CPI YoY", "impact": "high", "scheduled_at": now + timedelta(minutes=15)}],
        now_utc=now,
        last_fetched_at=fetched,
        before_min=30,
        after_min=15,
    )
    assert res_block["in_risk_window"] is True
    assert res_block["feed_status"] == "OK"
    assert res_block["blocking_event"]["event"] == "US CPI YoY"

    # 2. High-impact event outside window (+60 min) -> CLEAR
    res_clear = evaluate_event_risk_from_rows(
        [{"country": "US", "event": "FOMC", "impact": "high", "scheduled_at": now + timedelta(minutes=60)}],
        now_utc=now,
        last_fetched_at=fetched,
        before_min=30,
        after_min=15,
    )
    assert res_clear["in_risk_window"] is False
    assert res_clear["feed_status"] == "OK"

    # 3. Medium-impact event inside window -> CLEAR
    res_med = evaluate_event_risk_from_rows(
        [{"country": "US", "event": "MBA Mortgage Apps", "impact": "medium", "scheduled_at": now + timedelta(minutes=5)}],
        now_utc=now,
        last_fetched_at=fetched,
    )
    assert res_med["in_risk_window"] is False

    # 4. Unconfigured feed (last_fetched_at=None) -> honest NOT_CONFIGURED, respects fail_closed
    res_unconf_open = evaluate_event_risk_from_rows([], now_utc=now, last_fetched_at=None, fail_closed=False)
    assert res_unconf_open["feed_status"] == "NOT_CONFIGURED"
    assert res_unconf_open["in_risk_window"] is False
    assert "INACTIVE" in res_unconf_open["reason"]

    res_unconf_closed = evaluate_event_risk_from_rows([], now_utc=now, last_fetched_at=None, fail_closed=True)
    assert res_unconf_closed["in_risk_window"] is True

    # 5. Stale feed (> 24h) -> honest STALE
    res_stale = evaluate_event_risk_from_rows(
        [], now_utc=now, last_fetched_at=now - timedelta(hours=30), stale_hours=24, fail_closed=True
    )
    assert res_stale["feed_status"] == "STALE"
    assert res_stale["in_risk_window"] is True

    # 6. Decision engine blocks trade when event_risk_state is active
    dec = build_two_stage_decision(
        reference_price=3710.0,
        atr_15m=4.0,
        atr_1h=10.0,
        hourly_probs=np.array([0.20, 0.30, 0.50]),
        hourly_expected_move_usd=0.30,
        hourly_conformal_q80_usd=13.0,
        hourly_disagreement=0.02,
        sniper_15m={"triggered": True, "primary_trigger": "15m Session VWAP Pullback", "triggers_fired": ["VWAP_PULLBACK"], "sl_anchor_price": 3706.0, "sl_anchor_label": "VWAP"},
        regime="TRENDING_BULLISH",
        event_risk_state=res_block,
    )
    assert dec["decision"] == "NO_TRADE"
    assert any(g["name"] == "event_risk_lockout" and not g["passed"] for g in dec["gates"])


def test_step_1_4_evaluation_horizon_for_two_stage_and_1h():
    """Step 1.4: Two-Stage 15m signals must NOT be evaluated after 15 minutes; they grade at +60min."""
    ref = datetime(2026, 12, 16, 14, 0, tzinfo=timezone.utc)
    tts_15m = ref + timedelta(minutes=15)
    tts_1h = ref + timedelta(hours=1)

    tf_ts, ts_ts = compute_evaluation_window(
        horizon="15min",
        pipeline_version="two-stage-1h-15m-v3",
        reference_candle_ts=ref,
        target_candle_ts=tts_15m,
    )
    assert tf_ts == "15min"
    assert ts_ts == ref + timedelta(minutes=60)
    assert ts_ts != tts_15m

    tf_1h, ts_1h = compute_evaluation_window(
        horizon="1h",
        pipeline_version="two-stage-1h-15m-v3",
        reference_candle_ts=ref,
        target_candle_ts=tts_1h,
    )
    assert tf_1h == "1h"
    assert ts_1h == tts_1h
