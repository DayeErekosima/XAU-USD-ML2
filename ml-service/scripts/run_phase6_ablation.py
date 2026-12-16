from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.config import get_settings
from app.data.candles import aggregate_candles, load_candles
from app.indicators.engine import compute_indicators
from app.ml.backtest import _walk_forward_1h_predict
from app.ml.features import build_feature_matrix, build_labels
from app.ml.metrics import evaluate_predictions
from app.ml.opportunity_audit import (
    compute_calibration_report,
    run_ablation_and_opportunity_audit,
)
from app.structure.regime import classify_market_regime


def _prepare_walk_forward_cache(*, days: int, include_h4: bool) -> dict[str, Any]:
    s = get_settings()
    warmup_15m, warmup_1h = 260, 260
    target_15m = max(96, int(days * 96))
    target_1h = max(48, int(days * 24) + 12)

    df_15m_all = load_candles("15min")
    df_15m = df_15m_all.iloc[-(target_15m + warmup_15m) :].copy()
    df_1h = aggregate_candles(df_15m_all, "1h")
    df_1d = load_candles("1d")
    df_4h = aggregate_candles(df_15m_all, "4h") if include_h4 else None

    X_1h, schema_hash = build_feature_matrix(
        df_1h,
        horizon="1h",
        assumed_spread_usd=s.ASSUMED_SPREAD_USD,
        df_1d_context=df_1d,
        df_4h_context=df_4h,
        include_h4=include_h4,
    )
    labels_1h = build_labels(
        df_1h,
        horizon="1h",
        assumed_spread_usd=s.ASSUMED_SPREAD_USD,
        assumed_slippage_usd=s.ASSUMED_SLIPPAGE_USD,
        atr_k=0.25,
    )
    ind_1h, _ = compute_indicators(df_1h, timeframe="1h", assumed_spread_usd=s.ASSUMED_SPREAD_USD)
    h_start = max(warmup_1h, len(df_1h) - target_1h)
    eval_1h_idx = np.asarray(
        [i for i in range(h_start, len(df_1h) - 1) if pd.notna(labels_1h["y_class"].iloc[i]) and pd.notna(ind_1h["atr_14"].iloc[i])],
        dtype=int,
    )
    h_probs, h_moves, _ = _walk_forward_1h_predict(X_1h, labels_1h, eval_1h_idx)
    y_true = labels_1h["y_class"].iloc[eval_1h_idx].to_numpy(dtype=int)
    r_true = labels_1h["r_usd"].iloc[eval_1h_idx].to_numpy(dtype=float)
    ml_oos = evaluate_predictions(y_true, h_probs, r_true, h_moves)
    cal = compute_calibration_report(y_true, h_probs)
    h_close_times = (df_1h.index[eval_1h_idx] + pd.Timedelta(hours=1)).asi8

    h4_dir_by_1h = None
    if include_h4 and "h4_ema_20_50_diff_atr" in X_1h.columns:
        vals = X_1h["h4_ema_20_50_diff_atr"].iloc[eval_1h_idx].to_numpy(dtype=float)
        h4_dir_by_1h = [
            "BULLISH" if (not np.isnan(v) and v > 0.15) else ("BEARISH" if (not np.isnan(v) and v < -0.15) else "NEUTRAL")
            for v in vals
        ]

    ind_15m, _ = compute_indicators(df_15m, timeframe="15min", assumed_spread_usd=s.ASSUMED_SPREAD_USD)
    reg_15m = classify_market_regime(df_15m, ind_15m)
    return {
        "schema_hash": schema_hash,
        "n_features": int(X_1h.shape[1]),
        "df_15m": df_15m,
        "df_1h": df_1h,
        "ind_15m": ind_15m,
        "ind_1h": ind_1h,
        "reg_15m": reg_15m,
        "eval_1h_idx": eval_1h_idx,
        "h_probs": h_probs,
        "h_moves": h_moves,
        "h_close_times": h_close_times,
        "h4_dir_by_1h": h4_dir_by_1h,
        "calibration": cal,
        "ml_oos": ml_oos,
    }


def main() -> None:
    days = 180
    print(f"Preparing {days}-day 6-fold expanding-window Walk-Forward caches (H1-only vs H4+H1)...", flush=True)
    cache_h1 = _prepare_walk_forward_cache(days=days, include_h4=False)
    cache_h4 = _prepare_walk_forward_cache(days=days, include_h4=True)

    experiments = [
        ("A_Baseline_54", cache_h1, False, {"min_hourly_directional_prob": 0.54}, False),
        ("A2_Baseline_56", cache_h1, False, {"min_hourly_directional_prob": 0.56}, False),
        (
            "B_Staleness_Expiry",
            cache_h1,
            False,
            {"min_hourly_directional_prob": 0.54, "entry_expiry_max_minute": 30, "min_remaining_move_atr_1h": 0.40},
            False,
        ),
        (
            "C_Plus_NeutralGuard",
            cache_h1,
            False,
            {
                "min_hourly_directional_prob": 0.54,
                "entry_expiry_max_minute": 30,
                "min_remaining_move_atr_1h": 0.40,
                "max_neutral_prob": 0.55,
            },
            False,
        ),
        (
            "D_Plus_SpreadFilter",
            cache_h1,
            False,
            {
                "min_hourly_directional_prob": 0.54,
                "entry_expiry_max_minute": 30,
                "min_remaining_move_atr_1h": 0.40,
                "max_neutral_prob": 0.55,
                "max_spread_to_sl_ratio": 0.25,
                "max_cost_to_reward_ratio": 0.15,
            },
            False,
        ),
        (
            "E_Plus_H4_Features",
            cache_h4,
            True,
            {
                "min_hourly_directional_prob": 0.54,
                "entry_expiry_max_minute": 30,
                "min_remaining_move_atr_1h": 0.40,
                "max_neutral_prob": 0.55,
                "max_spread_to_sl_ratio": 0.25,
                "max_cost_to_reward_ratio": 0.15,
                "h4_disagreement_prob_penalty": 0.02,
            },
            False,
        ),
        (
            "F_Plus_SkipLowVol",
            cache_h4,
            True,
            {
                "min_hourly_directional_prob": 0.54,
                "entry_expiry_max_minute": 30,
                "min_remaining_move_atr_1h": 0.40,
                "max_neutral_prob": 0.55,
                "max_spread_to_sl_ratio": 0.25,
                "max_cost_to_reward_ratio": 0.15,
                "h4_disagreement_prob_penalty": 0.02,
                "skip_low_volatility": True,
            },
            False,
        ),
        (
            "G_Continuous_EV_Score",
            cache_h4,
            True,
            {
                "entry_expiry_max_minute": 30,
                "min_remaining_move_atr_1h": 0.40,
                "max_neutral_prob": 0.55,
                "max_spread_to_sl_ratio": 0.25,
                "max_cost_to_reward_ratio": 0.15,
                "skip_low_volatility": True,
                "use_ev_score_gate": True,
                "ev_threshold_r": 0.15,
                "min_net_rr": 1.50,
            },
            False,
        ),
        (
            "E_With_Breakeven_1R",
            cache_h4,
            True,
            {
                "min_hourly_directional_prob": 0.54,
                "entry_expiry_max_minute": 30,
                "min_remaining_move_atr_1h": 0.40,
                "max_neutral_prob": 0.55,
                "max_spread_to_sl_ratio": 0.25,
                "max_cost_to_reward_ratio": 0.15,
                "h4_disagreement_prob_penalty": 0.02,
            },
            True,
        ),
    ]

    results: dict[str, Any] = {}
    print(f"\n{'Experiment':24} {'Trd':>4} {'WR%':>6} {'PF':>5} {'Net$':>9} {'MaxDD%':>7} {'AvgR':>6} {'Shp':>5} {'MFE_R':>6} {'MAE_R':>6}")
    for name, cache, has_h4, kw, be1r in experiments:
        res = run_ablation_and_opportunity_audit(
            days=days,
            include_h4_features=has_h4,
            decision_kwargs=kw,
            breakeven_at_1r=be1r,
            precomputed=cache,
        )
        results[name] = res
        print(
            f"{name:24} {res['total_trades']:4d} {res['win_rate_pct']:5.1f}% {res['profit_factor']:5.2f} "
            f"{res['net_pnl_usd']:+9.0f} {res['max_drawdown_pct']:6.1f}% {res['avg_r']:+6.3f} "
            f"{res['sharpe_ratio']:5.2f} {res['mae_mfe_summary']['mean_mfe_r']:6.2f} {res['mae_mfe_summary']['mean_mae_r']:6.2f}",
            flush=True,
        )

    out_path = Path("reports/phase6_ablation_180d.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "h1_only_ml_oos": cache_h1["ml_oos"],
                "h4_plus_h1_ml_oos": cache_h4["ml_oos"],
                "h1_only_calibration": cache_h1["calibration"],
                "h4_plus_h1_calibration": cache_h4["calibration"],
                "experiments": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved complete Phase 4/5/6 ablation report to {out_path}")


if __name__ == "__main__":
    main()
