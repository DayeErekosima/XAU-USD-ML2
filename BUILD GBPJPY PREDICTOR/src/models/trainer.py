"""Purged Expanding Walk-Forward LightGBM Trainer & Platt Calibrator (strictly pre-2025)."""
from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from src.backtesting.simulator import simulate_sequential_events
from src.config import ARTIFACTS_DIR, RiskConfig, SplitConfig, StrategyConfig
from src.features.pipeline import FEATURE_COLS, extract_ml_matrix
from src.strategy.carry_breakout import generate_signals

warnings.filterwarnings("ignore", category=FutureWarning)


def make_lgbm_pipeline() -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("clf", lgb.LGBMClassifier(
            n_estimators=150,
            max_depth=3,
            num_leaves=7,
            learning_rate=0.03,
            subsample=0.75,
            subsample_freq=1,
            colsample_bytree=0.70,
            min_child_samples=25,
            reg_lambda=8.0,
            random_state=42,
            n_jobs=1,
            verbose=-1,
        )),
    ])


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p)).reshape(-1, 1)


def predict_calibrated(artifact: dict, X: pd.DataFrame) -> np.ndarray:
    p_raw = artifact["model"].predict_proba(X[artifact["features"]])[:, 1]
    return artifact["calibrator"].predict_proba(_logit(p_raw))[:, 1]


def train_frozen_model(
    df: pd.DataFrame,
    scfg: StrategyConfig = StrategyConfig(),
    rcfg: RiskConfig = RiskConfig(),
    splits: SplitConfig = SplitConfig(),
    save_path: Path = ARTIFACTS_DIR / "gbpjpy_h1_champion.joblib",
) -> dict:
    """Trains LightGBM + multi-year OOF Platt calibrator strictly on data < splits.oos_start."""
    start_ts = pd.Timestamp(splits.train_start, tz="UTC")
    oos_ts = pd.Timestamp(splits.oos_start, tz="UTC")
    df_pre = df[(df.index >= start_ts) & (df.index < oos_ts)].copy()

    sides_pre = generate_signals(df_pre, scfg)
    ev_pre = simulate_sequential_events(df_pre, sides_pre, scfg)
    # Purge any trade whose exit spills into the OOS test period
    ev_pre = ev_pre[ev_pre["exit_time"] < oos_ts]

    X_pre = extract_ml_matrix(df_pre, ev_pre["idx"].values, ev_pre["side"].values)
    y_pre = ev_pre["y"].values

    oof_p, oof_y = [], []
    fold_aucs: dict[str, float] = {}
    for yr in splits.oof_years:
        a0 = pd.Timestamp(f"{yr}-01-01", tz="UTC")
        a1 = pd.Timestamp(f"{yr + 1}-01-01", tz="UTC")
        tr = (X_pre.index < a0) & (ev_pre["exit_time"] < a0)
        te = (X_pre.index >= a0) & (X_pre.index < a1)
        if tr.sum() < 80 or te.sum() < 20:
            continue
        m = make_lgbm_pipeline()
        m.fit(X_pre[tr], y_pre[tr])
        p = m.predict_proba(X_pre[te])[:, 1]
        oof_p.append(p)
        oof_y.append(y_pre[te])
        fold_aucs[str(yr)] = round(float(roc_auc_score(y_pre[te], p)), 4)

    op, oy = np.concatenate(oof_p), np.concatenate(oof_y)
    oof_auc = round(float(roc_auc_score(oy, op)), 4)
    cal = LogisticRegression(C=1.0, solver="lbfgs")
    cal.fit(_logit(op), oy)
    op_cal = cal.predict_proba(_logit(op))[:, 1]

    final_model = make_lgbm_pipeline()
    final_model.fit(X_pre, y_pre)

    artifact = {
        "model": final_model,
        "calibrator": cal,
        "features": FEATURE_COLS,
        "strategy_cfg": scfg.__dict__,
        "risk_cfg": rcfg.__dict__,
        "train_period": f"{splits.train_start} -> {splits.oos_start} (purged)",
        "train_events": int(len(X_pre)),
        "oof_auc": oof_auc,
        "oof_fold_aucs": fold_aucs,
        "platt_coef": round(float(cal.coef_[0][0]), 4),
        "thresholds": {
            "top_70": round(float(np.quantile(op_cal, 0.30)), 4),
            "top_50": round(float(np.quantile(op_cal, 0.50)), 4),
            "top_30": round(float(np.quantile(op_cal, 0.70)), 4),
        },
    }
    joblib.dump(artifact, save_path)
    return artifact
