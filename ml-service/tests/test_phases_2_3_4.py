from __future__ import annotations

import numpy as np
import pandas as pd

from app.data.candles import aggregate_candles
from app.ml.decision import build_two_stage_decision
from app.ml.features import build_feature_matrix
from app.ml.opportunity_audit import (
    classify_ex_ante_opportunity,
    compute_calibration_report,
    compute_trade_mae_mfe,
)


def _synthetic_15m(n: int = 800) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    idx = pd.date_range("2026-10-01 00:00:00+00:00", periods=n, freq="15min")
    steps = rng.normal(0.05, 1.8, size=n)
    close = 3650.0 + np.cumsum(steps)
    open_ = np.roll(close, 1)
    open_[0] = 3650.0
    high = np.maximum(open_, close) + rng.uniform(0.2, 2.0, size=n)
    low = np.minimum(open_, close) - rng.uniform(0.2, 2.0, size=n)
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "spread_close": np.full(n, 0.30),
            "volume": rng.uniform(100, 900, size=n),
            "volume_type": ["tick"] * n,
            "available_at": idx + pd.Timedelta(minutes=15),
        },
        index=idx,
    )


def test_phase2_neutral_guard_expiry_remaining_move_and_spread():
    """Phase 2: Verify all 4 new execution guards reject cleanly with structured codes."""
    sniper = {
        "triggered": True,
        "primary_trigger": "15m Session VWAP Pullback",
        "triggers_fired": ["VWAP_PULLBACK"],
        "sl_anchor_price": 3706.0,
        "sl_anchor_label": "VWAP",
    }

    # 1. High neutral probability (p_neutral=0.80, even though p_dir=60%!) -> REJECTED_HIGH_NEUTRAL_PROBABILITY
    d_neut = build_two_stage_decision(
        reference_price=3710.0,
        atr_15m=4.0,
        atr_1h=10.0,
        hourly_probs=np.array([0.08, 0.80, 0.12]),
        hourly_expected_move_usd=0.2,
        hourly_conformal_q80_usd=13.0,
        hourly_disagreement=0.01,
        sniper_15m=sniper,
        regime="TRENDING_BULLISH",
        max_neutral_prob=0.55,
    )
    assert d_neut["decision"] == "NO_TRADE"
    assert "REJECTED_HIGH_NEUTRAL_PROBABILITY" in d_neut["rejection_codes"]

    # 2. Entry expired at :45 (> :30) -> REJECTED_ENTRY_EXPIRED
    d_exp = build_two_stage_decision(
        reference_price=3710.0,
        atr_15m=4.0,
        atr_1h=10.0,
        hourly_probs=np.array([0.22, 0.35, 0.43]),
        hourly_expected_move_usd=0.2,
        hourly_conformal_q80_usd=13.0,
        hourly_disagreement=0.01,
        sniper_15m=sniper,
        regime="TRENDING_BULLISH",
        h1_reference_price=3709.0,
        m15_bar_minute=45,
        entry_expiry_max_minute=30,
    )
    assert d_exp["decision"] == "NO_TRADE"
    assert "REJECTED_ENTRY_EXPIRED" in d_exp["rejection_codes"]

    # 3. Remaining move exhausted (price already rallied $10 of $12 anchored target -> only $2 < 0.4*10=$4 left)
    d_rem = build_two_stage_decision(
        reference_price=3720.0,
        atr_15m=4.0,
        atr_1h=10.0,
        hourly_probs=np.array([0.22, 0.35, 0.43]),
        hourly_expected_move_usd=0.2,
        hourly_conformal_q80_usd=13.0,
        hourly_disagreement=0.01,
        sniper_15m=sniper,
        regime="TRENDING_BULLISH",
        h1_reference_price=3710.0,
        m15_bar_minute=15,
        min_remaining_move_atr_1h=0.40,
    )
    assert d_rem["decision"] == "NO_TRADE"
    assert "REJECTED_INSUFFICIENT_REMAINING_MOVE" in d_rem["rejection_codes"]
    assert d_rem["execution_context"]["original_target"] == 3722.0
    assert d_rem["execution_context"]["remaining_move_usd"] == 2.0

    # 4. Excessive spread ($2.00 spread on $4.60 SL = 43% > 25%) -> REJECTED_EXCESSIVE_SPREAD
    d_spd = build_two_stage_decision(
        reference_price=3710.0,
        atr_15m=4.0,
        atr_1h=10.0,
        hourly_probs=np.array([0.22, 0.35, 0.43]),
        hourly_expected_move_usd=0.2,
        hourly_conformal_q80_usd=13.0,
        hourly_disagreement=0.01,
        sniper_15m=sniper,
        regime="TRENDING_BULLISH",
        live_spread_usd=2.0,
        max_spread_to_sl_ratio=0.25,
    )
    assert d_spd["decision"] == "NO_TRADE"
    assert "REJECTED_EXCESSIVE_SPREAD" in d_spd["rejection_codes"]


def test_phase3_h4_features_strictly_causal_no_lookahead():
    """Phase 3: Mutating future 15m candles inside a forming 4H bar MUST NOT alter any prior 1H feature row."""
    df_15m = _synthetic_15m(800)
    df_1h = aggregate_candles(df_15m, "1h")
    df_4h = aggregate_candles(df_15m, "4h")

    X_base, hash_base = build_feature_matrix(df_1h, horizon="1h", df_4h_context=df_4h, include_h4=True)
    for col in ("h4_ema_20_50_diff_atr", "h4_dist_ema_20_atr", "h4_rsi_14", "h4_adx_14", "h4_pos_range_24", "h4_regime_sideways"):
        assert col in X_base.columns

    # Corrupt the last 16 15m bars (4 hours) drastically
    df_15m_mut = df_15m.copy()
    df_15m_mut.iloc[-16:, df_15m_mut.columns.get_loc("close")] += 500.0
    df_15m_mut.iloc[-16:, df_15m_mut.columns.get_loc("high")] += 500.0
    df_1h_mut = aggregate_candles(df_15m_mut, "1h")
    df_4h_mut = aggregate_candles(df_15m_mut, "4h")

    X_mut, hash_mut = build_feature_matrix(df_1h_mut, horizon="1h", df_4h_context=df_4h_mut, include_h4=True)
    assert hash_base == hash_mut
    # Every 1H bar strictly before the mutated 4H window must be bit-for-bit identical!
    cutoff = len(df_1h) - 5
    pd.testing.assert_frame_equal(X_base.iloc[:cutoff], X_mut.iloc[:cutoff])


def test_phase4_opportunity_mae_mfe_and_calibration():
    """Phase 4 & 5: Verify MAE/MFE math, ex-ante opportunity classification, and calibration ECE."""
    idx = pd.date_range("2026-12-15 00:00:00+00:00", periods=12, freq="15min")
    df = pd.DataFrame(
        {
            "open": [100, 100, 101, 104, 108, 107, 106, 105, 104, 103, 102, 101],
            "high": [101, 102, 105, 109, 110, 108, 107, 106, 105, 104, 103, 102],
            "low":  [99,  99,  100, 103, 106, 105, 104, 103, 102, 101, 100, 99],
            "close":[100, 101, 104, 108, 107, 106, 105, 104, 103, 102, 101, 100],
        },
        index=idx,
    )
    assert classify_ex_ante_opportunity(df, pos=0, atr_15m=4.0, fav_atr_mult=1.8, adv_atr_mult=1.0, horizon_bars=8) == "BULLISH"
    mm = compute_trade_mae_mfe(df, entry_pos=0, exit_pos=5, direction="BUY", entry_price=100.0, sl_dist=5.0, atr_15m=4.0)
    assert mm["mfe_usd"] == 10.0
    assert mm["mae_usd"] == 1.0
    assert mm["mfe_r"] == 2.0
    assert mm["reached_1_0r"] is True
    assert mm["reached_1_8r"] is True

    cal = compute_calibration_report(
        np.array([0, 1, 2, 2, 0, 1]),
        np.array([[0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6], [0.1, 0.2, 0.7], [0.7, 0.2, 0.1], [0.2, 0.6, 0.2]]),
    )
    assert cal["n_samples"] == 6
    assert "p_neutral" in cal["classes"]
    assert cal["conditional_dir"]["n_non_neutral"] == 4
