from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from app.ml.decision import build_decision_and_setup, jensen_shannon_disagreement
from app.ml.features import build_feature_matrix, build_labels
from app.ml.metrics import make_walk_forward_folds
from app.ml.tcn_gru_model import CausalConv1dBlock, TcnGruNet


def test_features_no_lookahead(synthetic_15m_df: pd.DataFrame) -> None:
    full_X, full_hash = build_feature_matrix(synthetic_15m_df, horizon="15min")
    for cut in (180, 260, 380):
        sub_X, sub_hash = build_feature_matrix(synthetic_15m_df.iloc[:cut], horizon="15min")
        assert sub_hash == full_hash
        pd.testing.assert_frame_equal(sub_X, full_X.iloc[:cut], check_exact=False, rtol=1e-8, atol=1e-8)


def test_tcn_strictly_causal() -> None:
    """Perturbing future timesteps > t MUST NOT alter CausalConv1dBlock output at step <= t."""
    torch.manual_seed(7)
    block = CausalConv1dBlock(8, 12, kernel_size=3, dilation=4, dropout=0.0).eval()
    x1 = torch.randn(2, 8, 32)
    x2 = x1.clone()
    x2[:, :, 20:] = x2[:, :, 20:] + 50.0  # Massive future shock after step 19
    with torch.no_grad():
        y1 = block(x1)
        y2 = block(x2)
    torch.testing.assert_close(y1[:, :, :20], y2[:, :, :20], rtol=1e-6, atol=1e-6)

    net = TcnGruNet(n_features=8, hidden=16, dropout=0.0).eval()
    logits, mv = net(torch.randn(3, 24, 8))
    assert logits.shape == (3, 3)
    assert mv.shape == (3,)


def test_walkforward_chronological_and_decision_gates(synthetic_15m_df: pd.DataFrame) -> None:
    labels = build_labels(synthetic_15m_df, horizon="15min")
    assert labels["y_class"].dropna().isin([0.0, 1.0, 2.0]).all()

    folds = make_walk_forward_folds(1000, n_folds=3, embargo=4)
    for f in folds:
        assert f.train_idx.max() + 4 <= f.val_idx.min()
        assert f.val_idx.max() + 4 <= f.test_idx.min()

    # High-confidence aligned 15m + 1H + 1D -> BUY with valid SL < entry < TP1 < TP2 < TP3
    buy = build_decision_and_setup(
        horizon="15min",
        reference_price=3700.0,
        atr_14=5.0,
        probs=np.array([0.12, 0.16, 0.72]),
        expected_move_usd=4.5,
        conformal_q80_usd=6.0,
        disagreement=0.04,
        live_spread_usd=0.35,
        spread_is_assumed=False,
        slippage_usd=0.10,
        regime="TRENDING_BULLISH",
        nearest_support=3695.0,
        nearest_resistance=3715.0,
        hourly_forecast={"direction": "BULLISH", "confidence_score": 72.0},
        daily_forecast={"direction": "BULLISH"},
    )
    assert buy["decision"] == "BUY"
    assert buy["confluence"]["state"] == "FULL_15M_1H_1D_ALIGNMENT"
    ts = buy["trade_setup"]
    assert ts["stop_loss"] < ts["entry_price"] < ts["take_profit_1"] < ts["take_profit_2"] < ts["take_profit_3"]

    # 50/50 coin flip (< 60% directional odds) -> NO_TRADE
    blocked = build_decision_and_setup(
        horizon="15min",
        reference_price=3700.0,
        atr_14=5.0,
        probs=np.array([0.29, 0.40, 0.31]),
        expected_move_usd=0.2,
        conformal_q80_usd=6.0,
        disagreement=0.05,
        live_spread_usd=0.35,
        spread_is_assumed=False,
        slippage_usd=0.10,
        regime="SIDEWAYS",
        nearest_support=3695.0,
        nearest_resistance=3715.0,
        hourly_forecast={"direction": "BEARISH", "confidence_score": 75.0},
        daily_forecast={"direction": "BEARISH"},
    )
    assert blocked["decision"] == "NO_TRADE"
    assert blocked["trade_setup"] is None

    # Strong directional odds (>= 60%) but expected move < $2.50 -> NO_TRADE
    small_move = build_decision_and_setup(
        horizon="15min",
        reference_price=3700.0,
        atr_14=5.0,
        probs=np.array([0.12, 0.16, 0.72]),
        expected_move_usd=1.80,
        conformal_q80_usd=6.0,
        disagreement=0.04,
        live_spread_usd=0.35,
        spread_is_assumed=False,
        slippage_usd=0.10,
        regime="TRENDING_BULLISH",
        nearest_support=3695.0,
        nearest_resistance=3715.0,
        hourly_forecast={"direction": "BULLISH", "confidence_score": 72.0},
        daily_forecast={"direction": "BULLISH"},
    )
    assert small_move["decision"] == "NO_TRADE"
    assert any(g["name"] == "min_expected_move_usd" and not g["passed"] for g in small_move["gates"])
    assert jensen_shannon_disagreement([np.array([0.8, 0.1, 0.1]), np.array([0.1, 0.1, 0.8])]) > 0.3
