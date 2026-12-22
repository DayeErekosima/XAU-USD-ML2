"""Automated verification for NEXT_CANDLE_AI:
  1. Exact 1-row target shift (row t target_next_close == row t+1 price_now; last row is NaN)
  2. Zero look-ahead perturbation test (mutating future candles & same-day macro never alters bar <= k features)
  3. TemporalTransformerNet parameter count (~5.3M params) & forward/loss sanity check
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.features.dataset_builder import build_next_candle_dataset
from src.models.temporal_transformer import MultiTaskNextCandleLoss, TemporalTransformerNet, count_parameters


def _synth_ohlcv(n: int = 350, freq: str = "4h"):
    rng = np.random.default_rng(42)
    idx = pd.date_range("2024-01-01", periods=n, freq=freq, tz="UTC")
    c = 2500.0 + np.cumsum(rng.normal(0, 6.0, n))
    o = np.roll(c, 1); o[0] = 2500.0
    h = np.maximum(o, c) + rng.uniform(1.0, 8.0, n)
    l = np.minimum(o, c) - rng.uniform(1.0, 8.0, n)
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": rng.integers(500, 3000, n)}, index=idx)


def _synth_macro():
    rng = np.random.default_rng(7)
    idx = pd.date_range("2023-01-01", "2024-06-01", freq="1D", tz="UTC")
    n = len(idx)
    return pd.DataFrame({
        "us_10y": 4.0 + np.cumsum(rng.normal(0, 0.02, n)),
        "us_2y_proxy": 4.2 + np.cumsum(rng.normal(0, 0.02, n)),
        "vix": 15.0 + np.abs(np.cumsum(rng.normal(0, 0.3, n))),
        "dxy": 103.0 + np.cumsum(rng.normal(0, 0.2, n)),
        "sp500": 4800.0 + np.cumsum(rng.normal(0, 15.0, n)),
        "brent": 80.0 + np.cumsum(rng.normal(0, 0.6, n)),
        "hyg": 76.0 + np.cumsum(rng.normal(0, 0.2, n)),
    }, index=idx)


def test_exact_one_row_target_shift():
    c4 = _synth_ohlcv(320, "4h")
    c1d = _synth_ohlcv(100, "1D")
    mac = _synth_macro()
    ds, fcols = build_next_candle_dataset("XAU_USD", "4h", candles_df=c4, htf_dfs={"1d": c1d}, macro_df=mac, save=False)

    assert len(fcols) >= 75, f"Expected >=75 rich features, got {len(fcols)}"
    # Row i target_next_close MUST equal Row i+1 price_now!
    np.testing.assert_allclose(ds["target_next_close"].iloc[:-1].values, ds["price_now"].iloc[1:].values)
    # Final live row has NaN target (ready for live forecast!)
    assert pd.isna(ds["target_next_close"].iloc[-1])
    # Reconstructing price from log_ret matches target_next_close exactly
    recon = ds["price_now"].iloc[:-1].values * np.exp(ds["target_next_log_ret"].iloc[:-1].values)
    np.testing.assert_allclose(recon, ds["target_next_close"].iloc[:-1].values, rtol=1e-5)


def test_zero_lookahead_features():
    c4_1 = _synth_ohlcv(320, "4h")
    c1d_1 = _synth_ohlcv(100, "1D")
    mac_1 = _synth_macro()

    c4_2, c1d_2, mac_2 = c4_1.copy(), c1d_1.copy(), mac_1.copy()
    k = 270
    t_k = c4_1.index[k]
    c4_2.iloc[k + 1 :, c4_2.columns.get_loc("close")] += 200.0
    c4_2.iloc[k + 1 :, c4_2.columns.get_loc("high")] += 200.0
    c4_2.iloc[k + 1 :, c4_2.columns.get_loc("low")] -= 200.0
    mac_2.loc[mac_2.index >= t_k.normalize(), "vix"] += 50.0

    ds1, fcols = build_next_candle_dataset("XAU_USD", "4h", candles_df=c4_1, htf_dfs={"1d": c1d_1}, macro_df=mac_1, save=False)
    ds2, _ = build_next_candle_dataset("XAU_USD", "4h", candles_df=c4_2, htf_dfs={"1d": c1d_2}, macro_df=mac_2, save=False)

    # Compare all feature columns up through t_k (exact zero-tolerance equality)
    pd.testing.assert_frame_equal(ds1.loc[:t_k, fcols], ds2.loc[:t_k, fcols])


def test_transformer_5m_params_and_forward():
    model = TemporalTransformerNet(num_features=80, seq_len=64, d_model=256, nhead=8, num_layers=6, dim_feedforward=1024)
    n_params = count_parameters(model)
    assert 5_000_000 <= n_params <= 6_500_000, f"Expected ~5-6M params, got {n_params:,}"

    x = torch.randn(4, 64, 80)
    out = model(x)
    assert out["log_ret"].shape == (4,)
    assert (out["high_ret"] >= 0).all() and (out["low_ret"] <= 0).all()

    loss_fn = MultiTaskNextCandleLoss()
    targets = {
        "log_ret": torch.randn(4) * 0.003,
        "high_ret": torch.abs(torch.randn(4) * 0.005),
        "low_ret": -torch.abs(torch.randn(4) * 0.005),
        "dir": torch.randint(0, 2, (4,)).float(),
    }
    loss = loss_fn(out, targets)
    assert torch.isfinite(loss)
    loss.backward()
