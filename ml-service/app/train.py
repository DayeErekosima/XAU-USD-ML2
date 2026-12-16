from __future__ import annotations

import argparse
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text

from app.config import get_settings
from app.data.candles import load_candles
from app.db import get_engine, run_ml_migrations
from app.ml.decision import compute_conformal_q80, fit_ensemble_weights
from app.ml.features import Horizon, build_feature_matrix, build_labels
from app.ml.lgbm_model import LGBMHorizonModel
from app.ml.metrics import compute_baselines, evaluate_predictions, make_walk_forward_folds
from app.ml.registry import (
    get_artifact_dir,
    register_ensemble_and_promote,
    register_model_and_promote,
)
from app.ml.tcn_gru_model import TcnGruHorizonModel


def train_horizon(
    horizon: Horizon,
    *,
    df_1d: pd.DataFrame,
    version_tag: str,
    promote: bool = True,
    holdout_start: str | None = "2026-12-01",
) -> dict[str, Any]:
    settings = get_settings()
    print(f"\n=== Training Option A [{horizon}] ===")
    df = df_1d.copy() if horizon == "1d" else load_candles(horizon)
    print(f"Loaded {len(df):,} completed {horizon} candles ({df.index[0]} -> {df.index[-1]})")

    X_raw, schema_hash = build_feature_matrix(
        df,
        horizon=horizon,
        assumed_spread_usd=settings.ASSUMED_SPREAD_USD,
        df_1d_context=df_1d if horizon != "1d" else None,
    )
    labels = build_labels(
        df,
        horizon=horizon,
        assumed_spread_usd=settings.ASSUMED_SPREAD_USD,
        assumed_slippage_usd=settings.ASSUMED_SLIPPAGE_USD,
        atr_k=0.25,
    )

    # Drop warm-up & unlabelled rows (closures/gaps)
    valid = labels["y_class"].notna() & X_raw["ema_50" if "ema_50" in X_raw else "dist_ema_50_atr"].notna()
    X = X_raw.loc[valid].copy()
    y = labels.loc[valid, "y_class"].to_numpy(dtype=int)
    r = labels.loc[valid, "r_usd"].to_numpy(dtype=float)

    # Keep only columns that aren't 100% NaN
    feature_names = [c for c in X.columns if X[c].notna().any()]
    X = X[feature_names]

    # Holdout split: reserve `holdout_start` (default 2026-12-01) onwards strictly for unseen live/test evaluation.
    # Train & walk-forward validate strictly on data BEFORE `holdout_start`.
    if holdout_start:
        cutoff = pd.Timestamp(holdout_start, tz="UTC")
        train_pool_mask = X.index < cutoff
        n_holdout = int((~train_pool_mask).sum())
        if int(train_pool_mask.sum()) >= 500:
            X_pool = X.loc[train_pool_mask]
            y_pool = y[train_pool_mask]
            r_pool = r[train_pool_mask]
            print(f"[{horizon}] Reserved {n_holdout:,} bars (>= {holdout_start}) strictly for unseen test; training pool = {len(X_pool):,} bars ({X_pool.index[0]} -> {X_pool.index[-1]})")
            X, y, r = X_pool, y_pool, r_pool

    class_dist = {int(k): round(float(np.mean(y == k)), 3) for k in (0, 1, 2)}
    print(f"Usable samples: {len(X):,} | Features: {len(feature_names)} | Class balance (DOWN/NEUT/UP): {class_dist}")

    folds = make_walk_forward_folds(len(X), n_folds=3, val_frac=0.12, test_frac=0.12, embargo=4 if horizon == "15min" else 2)
    train_tcn = horizon in ("15min", "1h")
    seq_len = 48 if horizon == "15min" else 32

    oof_lgbm_p, oof_lgbm_r, oof_y, oof_r = [], [], [], []
    oof_tcn_p, oof_tcn_r = [], []
    val_ll_lgbm, val_ll_tcn = [], []
    val_res_ens = []
    baseline_test_X, baseline_train_y, baseline_test_y, baseline_test_r = [], [], [], []

    for fold in folds:
        # LightGBM
        lgbm = LGBMHorizonModel(feature_names=feature_names, seed=42 + fold.fold_id)
        lgbm.fit(X.iloc[fold.train_idx], y[fold.train_idx], r[fold.train_idx], X.iloc[fold.val_idx], y[fold.val_idx], r[fold.val_idx])
        vp_l, vr_l = lgbm.predict(X.iloc[fold.val_idx])
        tp_l, tr_l = lgbm.predict(X.iloc[fold.test_idx])
        val_ll_lgbm.append(evaluate_predictions(y[fold.val_idx], vp_l, r[fold.val_idx], vr_l)["log_loss"])

        oof_lgbm_p.append(tp_l)
        oof_lgbm_r.append(tr_l)
        oof_y.append(y[fold.test_idx])
        oof_r.append(r[fold.test_idx])
        baseline_test_X.append(X.iloc[fold.test_idx])
        baseline_train_y.append(y[fold.train_idx])
        baseline_test_y.append(y[fold.test_idx])
        baseline_test_r.append(r[fold.test_idx])

        if train_tcn:
            print(f"  Fold {fold.fold_id}: training TCN-GRU ({len(fold.train_idx):,} train / {len(fold.val_idx):,} val)...", flush=True)
            tcn = TcnGruHorizonModel(feature_names=feature_names, seq_len=seq_len, hidden=32, seed=42 + fold.fold_id)
            tcn.fit(X, y, r, fold.train_idx, fold.val_idx, epochs=6, batch_size=512)
            vp_t, vr_t, pos_v = tcn.predict_indices(X, fold.val_idx)
            tp_t, tr_t, pos_t = tcn.predict_indices(X, fold.test_idx)
            val_ll_tcn.append(evaluate_predictions(y[pos_v], vp_t, r[pos_v], vr_t)["log_loss"])
            oof_tcn_p.append(tp_t)
            oof_tcn_r.append(tr_t)
            val_res_ens.append(np.abs(r[pos_v] - 0.5 * (vr_l[-len(pos_v):] + vr_t)))
        else:
            val_res_ens.append(np.abs(r[fold.val_idx] - vr_l))

    y_oos = np.concatenate(oof_y)
    r_oos = np.concatenate(oof_r)
    lgbm_p_oos = np.concatenate(oof_lgbm_p)
    lgbm_r_oos = np.concatenate(oof_lgbm_r)

    lgbm_oos = evaluate_predictions(y_oos, lgbm_p_oos, r_oos, lgbm_r_oos)
    baselines = compute_baselines(pd.concat(baseline_test_X), baseline_train_y[-1], y_oos, r_oos)

    tcn_oos: dict[str, Any] | None = None
    if train_tcn:
        tcn_p_oos = np.concatenate(oof_tcn_p)
        tcn_r_oos = np.concatenate(oof_tcn_r)
        tcn_oos = evaluate_predictions(y_oos, tcn_p_oos, r_oos, tcn_r_oos)
        weights = fit_ensemble_weights(
            {"lgbm": float(np.mean(val_ll_lgbm)), "tcn_gru": float(np.mean(val_ll_tcn))}
        )
        ens_p_oos = weights["lgbm"] * lgbm_p_oos + weights["tcn_gru"] * tcn_p_oos
        ens_r_oos = weights["lgbm"] * lgbm_r_oos + weights["tcn_gru"] * tcn_r_oos
        ens_oos = evaluate_predictions(y_oos, ens_p_oos, r_oos, ens_r_oos)
    else:
        weights = {"lgbm": 1.0}
        ens_oos = lgbm_oos

    conformal_q80 = compute_conformal_q80(np.concatenate(val_res_ens))

    # --- Final Production Fit on pre-holdout pool: 94% train / 6% early-stop calibration ---
    split = int(len(X) * 0.94)
    tr_idx = np.arange(0, split)
    va_idx = np.arange(split, len(X))
    art_dir = get_artifact_dir() / horizon

    final_lgbm = LGBMHorizonModel(feature_names=feature_names, seed=42)
    final_lgbm.fit(X.iloc[tr_idx], y[tr_idx], r[tr_idx], X.iloc[va_idx], y[va_idx], r[va_idx])
    lgbm_path = art_dir / f"lgbm_{version_tag}.pkl"
    lgbm_sha = final_lgbm.save(lgbm_path)

    lgbm_id = register_model_and_promote(
        horizon=horizon,
        model_key="lgbm",
        version=version_tag,
        feature_schema_hash=schema_hash,
        train_start=X.index[tr_idx[0]].to_pydatetime(),
        train_end=X.index[tr_idx[-1]].to_pydatetime(),
        val_start=X.index[va_idx[0]].to_pydatetime(),
        val_end=X.index[va_idx[-1]].to_pydatetime(),
        oos_metrics=lgbm_oos,
        baseline_comparison=baselines,
        feature_importance=final_lgbm.feature_importance(20),
        artifact_uri=str(lgbm_path),
        artifact_sha256=lgbm_sha,
        promote=promote,
    )
    members = [{"model_id": lgbm_id, "model_key": "lgbm", "weight": weights["lgbm"]}]

    if train_tcn and tcn_oos is not None:
        print(f"  Final production fit: TCN-GRU ({len(tr_idx):,} train / {len(va_idx):,} val)...", flush=True)
        final_tcn = TcnGruHorizonModel(feature_names=feature_names, seq_len=seq_len, hidden=32, seed=42)
        final_tcn.fit(X, y, r, tr_idx, va_idx, epochs=8, batch_size=512)
        tcn_path = art_dir / f"tcn_gru_{version_tag}.pt"
        tcn_sha = final_tcn.save(tcn_path)
        tcn_id = register_model_and_promote(
            horizon=horizon,
            model_key="tcn_gru",
            version=version_tag,
            feature_schema_hash=schema_hash,
            train_start=X.index[tr_idx[0]].to_pydatetime(),
            train_end=X.index[tr_idx[-1]].to_pydatetime(),
            val_start=X.index[va_idx[0]].to_pydatetime(),
            val_end=X.index[va_idx[-1]].to_pydatetime(),
            oos_metrics=tcn_oos,
            baseline_comparison=baselines,
            feature_importance=None,
            artifact_uri=str(tcn_path),
            artifact_sha256=tcn_sha,
            promote=promote,
        )
        members.append({"model_id": tcn_id, "model_key": "tcn_gru", "weight": weights["tcn_gru"]})

    ens_id = register_ensemble_and_promote(
        horizon=horizon,
        version=version_tag,
        method="oof_exp_logloss" if train_tcn else "single_lgbm",
        members=members,
        conformal_q80_usd=conformal_q80,
        feature_schema_hash=schema_hash,
        oos_metrics=ens_oos,
        promote=promote,
    )

    engine = get_engine()
    if engine is not None:
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO ml_experiments (id, horizon, kind, feature_schema_hash, config, metrics, baseline_comparison)
                    VALUES (:id, :h, 'option_a_walkforward', :fsh, CAST(:cfg AS jsonb), CAST(:m AS jsonb), CAST(:bc AS jsonb))
                    """
                ),
                {
                    "id": str(uuid.uuid4()),
                    "h": horizon,
                    "fsh": schema_hash,
                    "cfg": json.dumps({"version": version_tag, "weights": weights, "conformal_q80": conformal_q80}),
                    "m": json.dumps({"ensemble": ens_oos, "lgbm": lgbm_oos, "tcn_gru": tcn_oos}),
                    "bc": json.dumps(baselines),
                },
            )

    summary = {
        "horizon": horizon,
        "ensemble_id": ens_id,
        "member_model_ids": [m["model_id"] for m in members],
        "weights": weights,
        "conformal_q80_usd": conformal_q80,
        "ensemble_oos": ens_oos,
        "lgbm_oos": lgbm_oos,
        "tcn_gru_oos": tcn_oos,
        "baselines": baselines,
        "top_features": final_lgbm.feature_importance(8),
    }
    print(f"[{horizon}] Ensemble OOS: dir_acc={ens_oos['directional_accuracy']} (cov={ens_oos['directional_coverage']}), hi_conf_dir_acc={ens_oos['high_conf_dir_accuracy']} (cov={ens_oos['high_conf_coverage']}), bal_acc={ens_oos['balanced_accuracy']}, log_loss={ens_oos['log_loss']}, MAE=${ens_oos['mae_usd']}, q80=${conformal_q80}")
    print(f"[{horizon}] Baselines: prev_candle dir_acc={baselines['prev_candle']['directional_accuracy']}, ema_cross dir_acc={baselines['ema_crossover']['directional_accuracy']}, prior log_loss={baselines['train_prior']['log_loss']}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AURUM Option A models (1D LGBM, 1H TCN-GRU + LGBM)")
    parser.add_argument("--horizons", default="1d,1h")
    parser.add_argument("--holdout-start", default="2026-12-01")
    args = parser.parse_args()

    run_ml_migrations()
    version_tag = datetime.now(timezone.utc).strftime("v%Y%m%d_%H%M")
    df_1d = load_candles("1d")
    results = {}
    holdout = args.holdout_start if args.holdout_start and args.holdout_start.lower() != "none" else None
    for h in [x.strip() for x in args.horizons.split(",") if x.strip()]:
        results[h] = train_horizon(h, df_1d=df_1d, version_tag=version_tag, holdout_start=holdout)  # type: ignore[arg-type]

    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)
    report_path = reports_dir / f"option_a_training_{version_tag}.json"
    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full training report to {report_path}")


if __name__ == "__main__":
    main()
