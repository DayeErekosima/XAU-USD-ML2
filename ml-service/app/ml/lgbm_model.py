from __future__ import annotations

import hashlib
import pickle
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=1, keepdims=True)


class LGBMHorizonModel:
    """LightGBM 3-class calibrated classifier + Huber move regressor."""

    def __init__(self, feature_names: list[str], seed: int = 42) -> None:
        self.feature_names = feature_names
        self.seed = seed
        self.clf: lgb.LGBMClassifier | None = None
        self.reg: lgb.LGBMRegressor | None = None
        self.temperature: float = 1.0

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        r_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
        r_val: np.ndarray,
    ) -> None:
        Xt = X_train[self.feature_names]
        Xv = X_val[self.feature_names]

        self.clf = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            class_weight="balanced",
            n_estimators=500,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=40,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=self.seed,
            n_jobs=1,
            verbose=-1,
        )
        self.clf.fit(
            Xt,
            y_train.astype(int),
            eval_set=[(Xv, y_val.astype(int))],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )

        # Temperature calibration strictly on validation set (never test!)
        val_raw = self.clf.predict(Xv, raw_score=True)
        val_raw = np.asarray(val_raw, dtype=float)
        yv = y_val.astype(int)

        def nll(temp: float) -> float:
            p = _softmax(val_raw / max(temp, 0.1))
            p = np.clip(p, 1e-7, 1.0)
            return float(-np.mean(np.log(p[np.arange(len(yv)), yv])))

        opt = minimize_scalar(nll, bounds=(0.25, 4.0), method="bounded")
        self.temperature = float(opt.x) if opt.success else 1.0

        self.reg = lgb.LGBMRegressor(
            objective="huber",
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=40,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=self.seed,
            n_jobs=1,
            verbose=-1,
        )
        self.reg.fit(
            Xt,
            r_train.astype(float),
            eval_set=[(Xv, r_val.astype(float))],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        assert self.clf is not None and self.reg is not None
        Xf = X[self.feature_names]
        raw = np.asarray(self.clf.predict(Xf, raw_score=True), dtype=float)
        probs = _softmax(raw / self.temperature)
        moves = np.asarray(self.reg.predict(Xf), dtype=float)
        return probs, moves

    def feature_importance(self, top_k: int = 20) -> list[dict[str, Any]]:
        if self.clf is None:
            return []
        imp = self.clf.booster_.feature_importance(importance_type="gain")
        total = float(np.sum(imp)) or 1.0
        pairs = sorted(
            zip(self.feature_names, imp), key=lambda x: x[1], reverse=True
        )[:top_k]
        return [{"feature": name, "gain_share": round(float(val / total), 4)} for name, val in pairs]

    def save(self, path: Path) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "feature_names": self.feature_names,
            "seed": self.seed,
            "clf": self.clf,
            "reg": self.reg,
            "temperature": self.temperature,
        }
        data = pickle.dumps(payload)
        path.write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    @classmethod
    def load(cls, path: Path, expected_sha256: str | None = None) -> "LGBMHorizonModel":
        data = path.read_bytes()
        if expected_sha256 and hashlib.sha256(data).hexdigest() != expected_sha256:
            raise ValueError(f"Artifact SHA-256 mismatch for {path}")
        payload = pickle.loads(data)
        obj = cls(feature_names=payload["feature_names"], seed=payload["seed"])
        obj.clf = payload["clf"]
        obj.reg = payload["reg"]
        obj.temperature = float(payload.get("temperature", 1.0))
        return obj
