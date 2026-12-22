"""Single Locked Out-of-Sample Evaluation Runner (2025-01-01 -> latest) + Spread Stress Test."""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from src.backtesting.simulator import run_portfolio_backtest, simulate_sequential_events
from src.config import ARTIFACTS_DIR, RiskConfig, SplitConfig, StrategyConfig
from src.data.loader import load_daily_fundamentals, load_h1_candles
from src.features.pipeline import build_feature_dataframe, extract_ml_matrix
from src.models.trainer import predict_calibrated, train_frozen_model
from src.strategy.carry_breakout import generate_signals


def main() -> dict:
    t0 = time.time()
    scfg = StrategyConfig()
    rcfg = RiskConfig()
    splits = SplitConfig()

    df = build_feature_dataframe(load_h1_candles(), load_daily_fundamentals(), scfg.breakout_lookback)
    artifact = train_frozen_model(df, scfg, rcfg, splits)

    oos_ts = pd.Timestamp(splits.oos_start, tz="UTC")
    warm_idx = max(0, df.index.searchsorted(oos_ts) - 220)
    df_oos = df.iloc[warm_idx:].copy()

    sides_oos = generate_signals(df_oos, scfg)
    sides_oos = np.where(df_oos.index >= oos_ts, sides_oos, 0).astype(np.int8)

    sig_pos = np.flatnonzero(sides_oos != 0)
    X_sig = extract_ml_matrix(df_oos, sig_pos, sides_oos[sig_pos])
    prob_gate = np.zeros(len(df_oos), dtype=float)
    prob_gate[sig_pos] = predict_calibrated(artifact, X_sig)

    # Classification diagnostics on sequential OOS events
    ev_oos = simulate_sequential_events(df_oos, sides_oos, scfg)
    X_ev = extract_ml_matrix(df_oos, ev_oos["idx"].values, ev_oos["side"].values)
    p_ev = predict_calibrated(artifact, X_ev)

    thr50 = artifact["thresholds"]["top_50"]
    thr30 = artifact["thresholds"]["top_30"]

    stress = {}
    for sp in (1.8, 2.5, 3.5):
        s_cfg = StrategyConfig(spread_pips=sp, slippage_pips=0.2)
        stress[f"top50_spread_{sp}p"] = run_portfolio_backtest(df_oos, sides_oos, s_cfg, rcfg, prob_gate, thr50)["metrics"]
        stress[f"top30_spread_{sp}p"] = run_portfolio_backtest(df_oos, sides_oos, s_cfg, rcfg, prob_gate, thr30)["metrics"]

    report = {
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "train_period": artifact["train_period"],
        "oos_period": f"{oos_ts.date()} -> {df_oos.index[-1].date()}",
        "train_events": artifact["train_events"],
        "oof_validation": {
            "auc": artifact["oof_auc"],
            "fold_aucs": artifact["oof_fold_aucs"],
            "platt_coef": artifact["platt_coef"],
            "thresholds": artifact["thresholds"],
        },
        "oos_classification": {
            "events": int(len(ev_oos)),
            "auc": round(float(roc_auc_score(ev_oos["y"].values, p_ev)), 4),
            "logloss": round(float(log_loss(ev_oos["y"].values, p_ev)), 4),
            "brier": round(float(brier_score_loss(ev_oos["y"].values, p_ev)), 4),
        },
        "oos_portfolio": {
            "rules_only": run_portfolio_backtest(df_oos, sides_oos, scfg, rcfg)["metrics"],
            "lgbm_top50": run_portfolio_backtest(df_oos, sides_oos, scfg, rcfg, prob_gate, thr50)["metrics"],
            "lgbm_top30": run_portfolio_backtest(df_oos, sides_oos, scfg, rcfg, prob_gate, thr30)["metrics"],
        },
        "spread_stress": stress,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out = ARTIFACTS_DIR / "oos_2025_2026_report.json"
    out.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    return report


if __name__ == "__main__":
    main()
