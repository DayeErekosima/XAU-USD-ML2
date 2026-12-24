"""Train 4 Independent Calibrated 3-Model Ensembles for Gold (XAU/USD): 15m, 30m, 1h, 4h.

Strictly chronological, zero-leakage validation:
  - Train : 2020-01-01 -> 2024-06-30
  - Val   : 2024-07-01 -> 2024-12-31 (ensemble blending + Platt probability calibration)
  - Test  : 2025-01-01 -> 2026-12-22 (100% unseen 2-year out-of-sample evaluation!)

Models per timeframe & direction (BUY / SELL):
  1. LightGBM (regularized shallow trees)
  2. XGBoost  (hist, L1/L2 regularized)
  3. HistGradientBoosting (complementary sklearn gradient boosting)

Saves:
  - Models      : NEXT_CANDLE_AI/models/gold_ml_v2/ensemble_{tf}.joblib
  - OOS Signals : NEXT_CANDLE_AI/data/gold_ml_v2/oos_2025_2026_predictions_{tf}.csv
"""
from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR")
DATA_DIR = ROOT / "NEXT_CANDLE_AI" / "data" / "gold_ml_v2"
MODEL_DIR = ROOT / "NEXT_CANDLE_AI" / "models" / "gold_ml_v2"

DROP_COLS = {"timestamp", "close", "atr_14", "target_bull", "target_bear", "target_dir"}


def fit_side_ensemble(
    X_tr: pd.DataFrame, y_tr: np.ndarray,
    X_va: pd.DataFrame, y_va: np.ndarray,
    X_te: pd.DataFrame,
    seed: int = 42,
) -> dict:
    m_lgb = lgb.LGBMClassifier(
        n_estimators=450,
        learning_rate=0.025,
        num_leaves=15,
        max_depth=4,
        min_child_samples=60,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    m_lgb.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )

    m_xgb = xgb.XGBClassifier(
        n_estimators=450,
        learning_rate=0.025,
        max_depth=4,
        min_child_weight=40,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=5.0,
        tree_method="hist",
        eval_metric="logloss",
        early_stopping_rounds=40,
        random_state=seed + 1,
        n_jobs=-1,
    )
    m_xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

    m_hgb = HistGradientBoostingClassifier(
        max_iter=350,
        learning_rate=0.025,
        max_depth=4,
        min_samples_leaf=60,
        l2_regularization=5.0,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=seed + 2,
    )
    m_hgb.fit(X_tr, y_tr)

    p_va_lgb = m_lgb.predict_proba(X_va)[:, 1]
    p_va_xgb = m_xgb.predict_proba(X_va)[:, 1]
    p_va_hgb = m_hgb.predict_proba(X_va)[:, 1]

    # Simple grid search for best validation log-loss blend weights
    best_w = (0.4, 0.4, 0.2)
    best_ll = 999.0
    for w1 in (0.2, 0.3, 0.4, 0.5):
        for w2 in (0.2, 0.3, 0.4, 0.5):
            w3 = round(1.0 - w1 - w2, 2)
            if w3 < 0.0:
                continue
            blend = w1 * p_va_lgb + w2 * p_va_xgb + w3 * p_va_hgb
            ll = log_loss(y_va, np.clip(blend, 1e-6, 1 - 1e-6))
            if ll < best_ll:
                best_ll = ll
                best_w = (w1, w2, w3)

    w1, w2, w3 = best_w
    va_raw = w1 * p_va_lgb + w2 * p_va_xgb + w3 * p_va_hgb

    # Platt calibration on validation set
    cal = LogisticRegression(C=1.0)
    cal.fit(va_raw.reshape(-1, 1), y_va)

    te_raw = (
        w1 * m_lgb.predict_proba(X_te)[:, 1]
        + w2 * m_xgb.predict_proba(X_te)[:, 1]
        + w3 * m_hgb.predict_proba(X_te)[:, 1]
    )
    p_te = cal.predict_proba(te_raw.reshape(-1, 1))[:, 1]

    # Feature importance (average of normalized LGB & XGB gain/importance)
    fi_lgb = m_lgb.feature_importances_.astype(float)
    fi_xgb = m_xgb.feature_importances_.astype(float)
    fi_lgb = fi_lgb / max(fi_lgb.sum(), 1.0)
    fi_xgb = fi_xgb / max(fi_xgb.sum(), 1.0)
    fi = pd.Series(0.5 * fi_lgb + 0.5 * fi_xgb, index=X_tr.columns).sort_values(ascending=False)

    return {
        "lgb": m_lgb, "xgb": m_xgb, "hgb": m_hgb, "cal": cal, "weights": best_w,
        "p_te": p_te, "fi": fi,
    }


def report_thresholds(label: str, y_true: np.ndarray, probs: np.ndarray, rule_flag: np.ndarray) -> None:
    auc = roc_auc_score(y_true, probs)
    base = y_true.mean() * 100.0
    print(f"    [{label}] OOS 2025-2026 AUC={auc:.4f} (Base rate={base:.1f}%)")
    for thr in (0.50, 0.55, 0.60, 0.65):
        m = probs >= thr
        n = int(m.sum())
        if n == 0:
            continue
        wr = y_true[m].mean() * 100.0
        # At 1.25R TP / 1.00R SL: PF = (wins * 1.25) / losses
        wins = int(y_true[m].sum())
        losses = n - wins
        pf = (wins * 1.25) / losses if losses > 0 else 99.0
        m_rule = m & (rule_flag >= 1)
        rn = int(m_rule.sum())
        rwr = f" | +Rule: n={rn:4d} WR={y_true[m_rule].mean()*100:5.1f}%" if rn >= 10 else ""
        print(f"      P >= {int(thr*100)}% : n={n:5d} | WR={wr:5.1f}% | Est PF={pf:4.2f}{rwr}")


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print("=====================================================================================================")
    print("  GOLD (XAU/USD) RULE-INFORMED MULTI-TIMEFRAME ML ENSEMBLE TRAINING (OOS TEST: 2025-2026)")
    print("=====================================================================================================")

    oos_frames: dict[str, pd.DataFrame] = {}

    for tf in ("4h", "1h", "30m", "15m"):
        csv_path = DATA_DIR / f"gold_ml_{tf}.csv"
        df = pd.read_csv(csv_path, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
        feature_cols = [c for c in df.columns if c not in DROP_COLS]
        X = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

        m_tr = df.index < "2024-07-01"
        m_va = (df.index >= "2024-07-01") & (df.index < "2025-01-01")
        m_te = df.index >= "2025-01-01"

        X_tr, X_va, X_te = X[m_tr], X[m_va], X[m_te]
        yb_tr, yb_va, yb_te = df.loc[m_tr, "target_bull"].values, df.loc[m_va, "target_bull"].values, df.loc[m_te, "target_bull"].values
        ys_tr, ys_va, ys_te = df.loc[m_tr, "target_bear"].values, df.loc[m_va, "target_bear"].values, df.loc[m_te, "target_bear"].values

        print(f"\n--- [{tf.upper()}] Train={len(X_tr):,} | Val={len(X_va):,} | OOS Test (25-26)={len(X_te):,} | Features={len(feature_cols)} ---", flush=True)
        bull_res = fit_side_ensemble(X_tr, yb_tr, X_va, yb_va, X_te, seed=42)
        bear_res = fit_side_ensemble(X_tr, ys_tr, X_va, ys_va, X_te, seed=142)

        rb_te = df.loc[m_te, "rule_bull_score"].values
        rs_te = df.loc[m_te, "rule_bear_score"].values
        report_thresholds(f"{tf.upper()} BUY ", yb_te, bull_res["p_te"], rb_te)
        report_thresholds(f"{tf.upper()} SELL", ys_te, bear_res["p_te"], rs_te)

        # Top 6 features combined
        top_fi = (0.5 * bull_res["fi"] + 0.5 * bear_res["fi"]).sort_values(ascending=False).head(6)
        top_str = ", ".join(f"{k} ({v*100:.1f}%)" for k, v in top_fi.items())
        print(f"    Top Features: {top_str}", flush=True)

        # Save trained bundle
        bundle = {
            "timeframe": tf,
            "feature_cols": feature_cols,
            "bull": {k: bull_res[k] for k in ("lgb", "xgb", "hgb", "cal", "weights")},
            "bear": {k: bear_res[k] for k in ("lgb", "xgb", "hgb", "cal", "weights")},
        }
        joblib.dump(bundle, MODEL_DIR / f"ensemble_{tf}.joblib")

        # Save OOS predictions CSV
        oos = pd.DataFrame({
            "close": df.loc[m_te, "close"].values,
            "p_bull": np.round(bull_res["p_te"], 4),
            "p_bear": np.round(bear_res["p_te"], 4),
            "rule_bull_score": rb_te,
            "rule_bear_score": rs_te,
            "target_bull": yb_te,
            "target_bear": ys_te,
        }, index=df.index[m_te])
        oos.to_csv(DATA_DIR / f"oos_2025_2026_predictions_{tf}.csv", index_label="timestamp")
        oos_frames[tf] = oos

    # Multi-Timeframe Alignment Check (on 1H bars: when 1H + 4H + 30m + 15m agree!)
    print("\n=====================================================================================================")
    print("  MULTI-TIMEFRAME ENSEMBLE AGREEMENT CHECK (UNSEEN 2025-2026, EVALUATED ON 1H BARS)")
    print("=====================================================================================================")
    o1 = oos_frames["1h"].copy()
    o4 = oos_frames["4h"][["p_bull", "p_bear"]].copy()
    o4.index = o4.index + pd.Timedelta(hours=4)
    o30 = oos_frames["30m"][["p_bull", "p_bear"]].copy()
    o30.index = o30.index + pd.Timedelta(minutes=30)
    o15 = oos_frames["15m"][["p_bull", "p_bear"]].copy()
    o15.index = o15.index + pd.Timedelta(minutes=15)

    o1["p4_bull"] = o4["p_bull"].reindex(o1.index, method="ffill")
    o1["p4_bear"] = o4["p_bear"].reindex(o1.index, method="ffill")
    o1["p30_bull"] = o30["p_bull"].reindex(o1.index, method="ffill")
    o1["p30_bear"] = o30["p_bear"].reindex(o1.index, method="ffill")
    o1["p15_bull"] = o15["p_bull"].reindex(o1.index, method="ffill")
    o1["p15_bear"] = o15["p_bear"].reindex(o1.index, method="ffill")
    o1 = o1.dropna()

    for thr in (0.52, 0.55, 0.58):
        b_agree = (o1["p_bull"] >= thr) & (o1["p4_bull"] >= thr) & (o1["p30_bull"] >= thr) & (o1["p15_bull"] >= thr)
        s_agree = (o1["p_bear"] >= thr) & (o1["p4_bear"] >= thr) & (o1["p30_bear"] >= thr) & (o1["p15_bear"] >= thr)
        bn, sn = int(b_agree.sum()), int(s_agree.sum())
        bwr = o1.loc[b_agree, "target_bull"].mean() * 100 if bn else 0.0
        swr = o1.loc[s_agree, "target_bear"].mean() * 100 if sn else 0.0
        print(f"  ALL 4 TFs Agree >= {int(thr*100)}% | BUY: n={bn:4d} WR={bwr:5.1f}% | SELL: n={sn:4d} WR={swr:5.1f}%")


if __name__ == "__main__":
    main()
