from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss


@dataclass(frozen=True)
class WalkForwardFold:
    fold_id: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def make_walk_forward_folds(
    n_samples: int,
    *,
    n_folds: int = 4,
    val_frac: float = 0.12,
    test_frac: float = 0.12,
    embargo: int = 4,
) -> list[WalkForwardFold]:
    """Chronological expanding-window walk-forward splits with embargo gap. Zero shuffling."""
    test_len = max(60, int(n_samples * test_frac))
    val_len = max(60, int(n_samples * val_frac))
    min_train = max(200, n_samples - (n_folds * test_len + val_len + 2 * embargo))

    folds: list[WalkForwardFold] = []
    for f in range(n_folds):
        train_end = min_train + f * test_len
        val_start = train_end + embargo
        val_end = val_start + val_len
        test_start = val_end + embargo
        test_end = min(n_samples, test_start + test_len)
        if test_end - test_start < 40 or train_end < 150:
            continue
        folds.append(
            WalkForwardFold(
                fold_id=f + 1,
                train_idx=np.arange(0, train_end),
                val_idx=np.arange(val_start, val_end),
                test_idx=np.arange(test_start, test_end),
            )
        )
    return folds


def evaluate_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    r_true: np.ndarray,
    r_pred: np.ndarray,
) -> dict[str, Any]:
    """Honest out-of-sample metrics separating directional accuracy, coverage, calibration, and price MAE/RMSE."""
    y_true = y_true.astype(int)
    probs = np.clip(probs, 1e-6, 1.0 - 1e-6)
    probs = probs / probs.sum(axis=1, keepdims=True)
    y_pred = np.argmax(probs, axis=1)

    acc = float(np.mean(y_pred == y_true))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    ll = float(log_loss(y_true, probs, labels=[0, 1, 2]))

    # Multiclass Brier score
    onehot = np.eye(3)[y_true]
    brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))

    # Directional accuracy strictly on non-neutral predictions vs non-neutral actuals
    non_neutral_pred = y_pred != 1
    both_dir = non_neutral_pred & (y_true != 1)
    dir_acc = float(np.mean(y_pred[both_dir] == y_true[both_dir])) if np.any(both_dir) else None
    coverage = float(np.mean(non_neutral_pred))

    # High-confidence (>55% directional prob) accuracy
    max_dir_p = np.maximum(probs[:, 0], probs[:, 2])
    hi_mask = (max_dir_p >= 0.55) & non_neutral_pred & (y_true != 1)
    hi_dir_acc = float(np.mean(y_pred[hi_mask] == y_true[hi_mask])) if np.sum(hi_mask) >= 10 else None
    hi_coverage = float(np.mean((max_dir_p >= 0.55) & non_neutral_pred))

    mae = float(np.mean(np.abs(r_true - r_pred)))
    rmse = float(np.sqrt(np.mean((r_true - r_pred) ** 2)))

    return {
        "n_samples": int(len(y_true)),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "log_loss": round(ll, 4),
        "brier_score": round(brier, 4),
        "directional_accuracy": round(dir_acc, 4) if dir_acc is not None else None,
        "directional_coverage": round(coverage, 4),
        "high_conf_dir_accuracy": round(hi_dir_acc, 4) if hi_dir_acc is not None else None,
        "high_conf_coverage": round(hi_coverage, 4),
        "mae_usd": round(mae, 4),
        "rmse_usd": round(rmse, 4),
    }


def compute_baselines(
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    r_test: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Simple transparent baselines every ML model must be compared against on identical folds."""
    n = len(y_test)
    zeros_r = np.zeros(n)

    # 1. Previous candle direction
    prev_ret = X_test["ret_1"].fillna(0.0).to_numpy()
    p_prev = np.zeros((n, 3))
    p_prev[prev_ret < 0, 0] = 0.8
    p_prev[prev_ret < 0, 1] = 0.1
    p_prev[prev_ret < 0, 2] = 0.1
    p_prev[prev_ret > 0, 2] = 0.8
    p_prev[prev_ret > 0, 1] = 0.1
    p_prev[prev_ret > 0, 0] = 0.1
    p_prev[prev_ret == 0, :] = [0.2, 0.6, 0.2]

    # 2. EMA 9/20 crossover
    ema_diff = X_test["ema_9_20_diff_atr"].fillna(0.0).to_numpy()
    p_ema = np.zeros((n, 3))
    p_ema[ema_diff > 0, :] = [0.15, 0.15, 0.70]
    p_ema[ema_diff < 0, :] = [0.70, 0.15, 0.15]
    p_ema[ema_diff == 0, :] = [0.2, 0.6, 0.2]

    # 3. Empirical train class prior
    counts = np.bincount(y_train.astype(int), minlength=3).astype(float)
    prior = counts / max(counts.sum(), 1.0)
    p_prior = np.tile(prior, (n, 1))

    return {
        "prev_candle": evaluate_predictions(y_test, p_prev, r_test, zeros_r),
        "ema_crossover": evaluate_predictions(y_test, p_ema, r_test, zeros_r),
        "train_prior": evaluate_predictions(y_test, p_prior, r_test, zeros_r),
    }
