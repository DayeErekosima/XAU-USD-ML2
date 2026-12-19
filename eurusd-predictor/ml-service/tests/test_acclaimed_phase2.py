"""Phase 2 Verification Tests: Model Separation, Pre-2025 Isolation & Zero Look-Ahead."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from app.backtest_engine.model_registry import (
    BACKTEST_DIR,
    ORIGINAL_DIR,
    ORIGINAL_EXPECTED_SHA256,
    load_model_instance,
    sha256_file,
)
from app.backtest_engine.point_in_time import PointInTimeDataFeed
from app.data.candles import load_candles
from app.data.fundamentals import load_fundamentals
from app.ml.macro_swing_engine import predict_macro_prob


def test_acclaimed_original_untouched_sha256() -> None:
    orig_meta = json.loads((ORIGINAL_DIR / "manifest.json").read_text(encoding="utf-8"))
    tcn_sha = sha256_file(Path(orig_meta["tcn_gru_path"]))
    tab_sha = sha256_file(Path(orig_meta["tabular_path"]))
    assert tcn_sha == ORIGINAL_EXPECTED_SHA256["tcn_gru_macro.pt"]
    assert tab_sha == ORIGINAL_EXPECTED_SHA256["tabular_macro.pkl"]


def test_two_models_same_architecture_independent_weights() -> None:
    orig = load_model_instance("acclaimed_original")
    bt = load_model_instance("acclaimed_backtest")

    # Identical architecture, feature names, and config
    assert orig["feature_names"] == bt["feature_names"]
    assert orig["config"] == bt["config"]
    orig_params = sum(p.numel() for p in orig["tcn_gru"].parameters())
    bt_params = sum(p.numel() for p in bt["tcn_gru"].parameters())
    assert orig_params == bt_params == 22689

    # Completely independent weight files & learned parameters
    orig_meta = json.loads((ORIGINAL_DIR / "manifest.json").read_text(encoding="utf-8"))
    bt_meta = json.loads((BACKTEST_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert orig_meta["sha256"]["tcn_gru_macro.pt"] != bt_meta["sha256"]["tcn_gru_macro.pt"]
    assert orig_meta["sha256"]["tabular_macro.pkl"] != bt_meta["sha256"]["tabular_macro.pkl"]

    diffs = [
        float((p1.detach() - p2.detach()).abs().max().item())
        for p1, p2 in zip(orig["tcn_gru"].parameters(), bt["tcn_gru"].parameters())
    ]
    assert max(diffs) > 0.01, "Model weights should be independently learned, not copied!"

    # Independent scaler statistics (pre-2025 vs full history)
    assert not np.allclose(orig["scaler"].mean_, bt["scaler"].mean_, atol=1e-5)


def test_backtest_training_boundary_strictly_pre_2025() -> None:
    bt_meta = json.loads((BACKTEST_DIR / "manifest.json").read_text(encoding="utf-8"))
    m = bt_meta["metrics"]
    assert m["cutoff_date"] == "2024-12-31"
    assert pd.Timestamp(m["train_end"]) < pd.Timestamp(m["val_start"])
    assert pd.Timestamp(m["val_end"]) <= pd.Timestamp("2024-12-31")
    assert pd.Timestamp(m["last_label_completion_date"]) <= pd.Timestamp("2024-12-31")


def test_future_candle_perturbation_zero_leakage() -> None:
    """Mutating future candles & fundamentals strictly after T must NEVER alter predictions at T."""
    df_1d = load_candles("1d")
    df_4h = load_candles("4h")
    df_1h = load_candles("1h")
    fund = load_fundamentals()
    bt = load_model_instance("acclaimed_backtest")

    t_check = pd.Timestamp("2025-06-16 16:00:00", tz="UTC")

    feed_clean = PointInTimeDataFeed(df_1d=df_1d, df_4h=df_4h, df_1h=df_1h, df_15m=None, fundamentals=fund)
    _, X_clean = feed_clean.build_observation_as_of(t_check, bt["feature_names"])
    p_clean = predict_macro_prob(bt, X_clean)

    # Corrupt ALL candles & fundamentals that close/arrive strictly AFTER t_check
    df_1d_mut = df_1d.copy()
    df_1d_mut.loc[(df_1d_mut.index + pd.Timedelta(hours=24)) > t_check, ["open", "high", "low", "close"]] = 99.99999
    df_4h_mut = df_4h.copy()
    df_4h_mut.loc[(df_4h_mut.index + pd.Timedelta(hours=4)) > t_check, ["open", "high", "low", "close"]] = 99.99999
    fund_mut = fund.copy()
    fund_mut.loc[fund_mut.index > t_check] = 99999.0

    feed_mut = PointInTimeDataFeed(df_1d=df_1d_mut, df_4h=df_4h_mut, df_1h=df_1h, df_15m=None, fundamentals=fund_mut)
    _, X_mut = feed_mut.build_observation_as_of(t_check, bt["feature_names"])
    p_mut = predict_macro_prob(bt, X_mut)

    assert np.allclose(X_clean.fillna(0.0).to_numpy(), X_mut.fillna(0.0).to_numpy(), atol=0.0)
    assert p_clean["p_tcn_gru"] == p_mut["p_tcn_gru"]
    assert p_clean["p_tabular"] == p_mut["p_tabular"]


def test_higher_timeframe_close_alignment() -> None:
    """An H4 bar opening at 12:00 UTC must NOT be exposed at 15:45 UTC, and MUST be exposed at 16:00 UTC."""
    df_4h = load_candles("4h")
    df_1d = load_candles("1d")
    df_1h = load_candles("1h")
    fund = load_fundamentals()
    feed = PointInTimeDataFeed(df_1d=df_1d, df_4h=df_4h, df_1h=df_1h, df_15m=None, fundamentals=fund)

    # Pick a known H4 bar in 2025 (OANDA H4 bars align to NY close: 22/02/06/10/14/18 UTC)
    h4_2025 = df_4h.loc["2025-03-01":"2025-03-10"]
    bar_t = h4_2025.index[0]

    vis_before = feed.get_completed_candles("4h", bar_t + pd.Timedelta(hours=3, minutes=45))
    vis_at_close = feed.get_completed_candles("4h", bar_t + pd.Timedelta(hours=4))
    assert bar_t not in vis_before.index
    assert bar_t in vis_at_close.index
