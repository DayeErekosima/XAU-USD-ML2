"""Validation, Anti-Leakage Tests, Sensitivity Study & OOS Quality Audit for H4 S/R Zone Engine."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATASETS_DIR
from src.zones.h4_sr_engine import (
    ZoneConfig,
    calculate_candle_features,
    cluster_swing_points,
    detect_h4_zones_at,
    detect_swing_points,
    plot_zones,
)


def load_h4() -> pd.DataFrame:
    return pd.read_pickle(DATASETS_DIR.parent / "raw" / "xauusd_4h.pkl").sort_index()


def test_candle_features_and_wilder_atr(df_h4: pd.DataFrame) -> None:
    feats = calculate_candle_features(df_h4.iloc[-100:], atr_period=14)
    assert np.allclose(feats["body"], np.abs(feats["close"] - feats["open"]))
    assert np.all(feats["upper_wick"] >= -1e-9)
    assert np.all(feats["lower_wick"] >= -1e-9)
    assert feats["atr_14"].iloc[:13].isna().all()
    assert feats["atr_14"].iloc[13:].notna().all()
    print("[PASS] test_candle_features_and_wilder_atr")


def test_swing_confirmation_delay_no_lookahead() -> None:
    """A peak at bar 10 with right=6 MUST NOT appear when sliced to bar 15, and MUST appear at bar 16."""
    idx = pd.date_range("2026-01-01", periods=25, freq="4h", tz="UTC")
    prices = np.array([100, 101, 102, 103, 104, 105, 106, 107, 108, 109,
                       120,  # bar 10 = clear swing high!
                       109, 108, 107, 106, 105, 104, 103, 102, 101, 100, 101, 102, 103, 104], dtype=float)
    df = pd.DataFrame({"open": prices - 0.5, "high": prices + 0.5, "low": prices - 1.0, "close": prices}, index=idx)

    sw_before = detect_swing_points(df.iloc[:16], left=6, right=6)  # bars 0..15 -> only 5 bars right of bar 10!
    assert sw_before.empty or not (sw_before["bar_idx"] == 10).any(), "Look-ahead leak: bar 10 confirmed too early!"

    sw_at = detect_swing_points(df.iloc[:17], left=6, right=6)      # bars 0..16 -> 6 bars right of bar 10!
    assert (sw_at["bar_idx"] == 10).any(), "Bar 10 should confirm at bar 16!"
    row = sw_at[sw_at["bar_idx"] == 10].iloc[0]
    assert int(row["confirmed_idx"]) == 16
    print("[PASS] test_swing_confirmation_delay_no_lookahead (bar 10 invisible at 15, confirmed at 16)")


def test_zero_future_data_leakage(df_h4: pd.DataFrame) -> None:
    """Mutating ALL candles after decision bar `t` must yield bit-for-bit identical zones at `t`."""
    t = len(df_h4) - 200
    cfg = ZoneConfig(swing_left=6, swing_right=6, lookback_bars=400)
    z_orig, _, _ = detect_h4_zones_at(df_h4, as_of_idx=t, cfg=cfg)

    df_mut = df_h4.copy()
    df_mut.iloc[t + 1 :] = df_mut.iloc[t + 1 :] + 750.0  # Extreme future corruption
    z_mut, _, _ = detect_h4_zones_at(df_mut, as_of_idx=t, cfg=cfg)

    pd.testing.assert_frame_equal(z_orig, z_mut)
    print(f"[PASS] test_zero_future_data_leakage (bit-for-bit identical across {len(z_orig)} zones at t={df_h4.index[t]})")


def test_no_chain_clustering_width_cap() -> None:
    """Even with evenly spaced points spaced by 0.20*ATR (a chain!), cluster width must stay <= 0.50*ATR."""
    atr = 20.0
    # 10 points spaced by $4 (= 0.20*ATR): naive single-link clustering would chain all 10 into a $36 (1.8*ATR) zone!
    pts = pd.DataFrame({
        "bar_idx": np.arange(10),
        "confirmed_idx": np.arange(10) + 6,
        "confirmed_ts": pd.date_range("2026-01-01", periods=10, freq="4h", tz="UTC"),
        "wick_extreme": 3600.0 + np.arange(10) * 4.0,
        "body_boundary": 3598.0 + np.arange(10) * 4.0,
    })
    clusters = cluster_swing_points(pts, atr_ref=atr, eps_atr=0.25, max_width_atr=0.50, min_points=3)
    assert len(clusters) >= 1
    for cl in clusters:
        width = cl["wick_extreme"].max() - cl["wick_extreme"].min()
        assert width <= 0.50 * atr + 1e-9, f"Chain clustering violated width cap: {width} > {0.50*atr}"
    print(f"[PASS] test_no_chain_clustering_width_cap ({len(clusters)} clusters, max width <= 0.50*ATR)")


def run_sensitivity_and_oos_audit(df_h4: pd.DataFrame) -> None:
    print("\n=== SENSITIVITY STUDY ON REAL XAU/USD H4 (LATEST 400 BARS) ===")
    for lb in (6, 7, 8):
        for eps in (0.20, 0.25, 0.35):
            cfg = ZoneConfig(swing_left=lb, swing_right=lb, cluster_eps_atr=eps, max_cluster_width_atr=max(0.50, eps * 2.0), lookback_bars=400)
            zdf, _, _ = detect_h4_zones_at(df_h4, as_of_idx=len(df_h4) - 1, cfg=cfg)
            n_tot = len(zdf)
            n_act = int((zdf["status"] == "active").sum()) if n_tot else 0
            avg_sc = float(zdf["zone_score"].mean()) if n_tot else 0.0
            avg_rej = float(zdf["rejection_strength"].mean()) if n_tot else 0.0
            print(f"  Lookback={lb}/{lb} | eps={eps:.2f}*ATR | Zones={n_tot:2d} (Active={n_act:2d}) | AvgScore={avg_sc:5.1f} | AvgRej={avg_rej:+.2f} ATR")

    # Unseen Historical OOS Zone Reaction Audit (2025-2026): strictly causal snapshots every 60 H4 bars (~10 days)
    print("\n=== UNSEEN 2025-2026 OOS ZONE REACTION AUDIT (STRICT POINT-IN-TIME) ===")
    df_feats = calculate_candle_features(df_h4, atr_period=14)
    start_i = int(np.searchsorted(df_h4.index, pd.Timestamp("2025-01-02", tz="UTC")))
    cfg_eval = ZoneConfig(swing_left=6, swing_right=6, cluster_eps_atr=0.25, max_cluster_width_atr=0.50, lookback_bars=400)

    reactions_sup, reactions_res = [], []
    high_score_rejs = []
    # Re-detect zones every 30 H4 bars (5 days) causally, then test forward touches in the next 30 unseen bars!
    for t in range(start_i, len(df_h4) - 35, 30):
        zdf, _, _ = detect_h4_zones_at(df_h4, as_of_idx=t, cfg=cfg_eval)
        if zdf.empty:
            continue
        active_z = zdf[zdf["status"].isin(["active", "weakened"])]
        fwd = df_feats.iloc[t + 1 : t + 31]
        for _, z in active_z.iterrows():
            h, l, c, atr = fwd["high"].values, fwd["low"].values, fwd["close"].values, fwd["atr_14"].values
            touch_idx = np.where((h >= z["zone_low"]) & (l <= z["zone_high"]))[0]
            if len(touch_idx) == 0:
                continue
            k = int(touch_idx[0])  # First unseen touch only!
            if k + 3 >= len(fwd) or not np.isfinite(atr[k]) or atr[k] <= 0:
                continue
            if z["zone_type"] == "resistance":
                rej = (h[k] - c[k + 3]) / atr[k]
                reactions_res.append(rej)
            else:
                rej = (c[k + 3] - l[k]) / atr[k]
                reactions_sup.append(rej)
            if z["zone_score"] >= 65.0:
                high_score_rejs.append(rej)

    for lbl, arr in [
        ("Active/Weakened SUPPORT (first unseen touch, 3-bar reaction)", reactions_sup),
        ("Active/Weakened RESISTANCE (first unseen touch, 3-bar reaction)", reactions_res),
        ("HIGH-SCORE ZONES (Score >= 65, BOTH)", high_score_rejs),
    ]:
        if arr:
            a = np.array(arr)
            print(f"  {lbl:64s} | n={len(a):3d} | BounceRate(>0)={(a>0).mean()*100:5.1f}% | MedianRej={np.median(a):+.2f} ATR | MeanRej={np.mean(a):+.2f} ATR")


def main() -> None:
    df_h4 = load_h4()
    test_candle_features_and_wilder_atr(df_h4)
    test_swing_confirmation_delay_no_lookahead()
    test_zero_future_data_leakage(df_h4)
    test_no_chain_clustering_width_cap()

    run_sensitivity_and_oos_audit(df_h4)

    # Export latest zones table + interactive Plotly HTML chart
    cfg = ZoneConfig(swing_left=6, swing_right=6, cluster_eps_atr=0.25, max_cluster_width_atr=0.50, lookback_bars=400)
    zdf, swings, window = detect_h4_zones_at(df_h4, as_of_idx=len(df_h4) - 1, cfg=cfg)
    chart_path = DATASETS_DIR / "h4_sr_zones_latest.html"
    plot_zones(window.iloc[-250:], zdf, swings[swings["swing_ts"] >= window.index[-250]], out_html=chart_path)

    print(f"\n=== LATEST XAU/USD H4 ZONES AS OF {df_h4.index[-1]} (Price=${df_h4['close'].iloc[-1]:.2f}, ATR14=${window['atr_14'].iloc[-1]:.2f}) ===")
    cols = ["zone_id", "zone_type", "zone_low", "zone_high", "width", "swing_count", "wick_consistency", "body_overlap", "close_density", "rejection_strength", "zone_score", "interaction_count", "status"]
    if not zdf.empty:
        print(zdf[cols].to_string(index=False))
    print(f"\nSaved interactive Plotly chart -> {chart_path}")


if __name__ == "__main__":
    main()
