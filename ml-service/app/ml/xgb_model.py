from __future__ import annotations

import hashlib
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize_scalar


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=1, keepdims=True)


class XGBHorizonModel:
    """XGBoost 3-class temperature-calibrated classifier + pseudo-Huber move regressor."""

    def __init__(self, feature_names: list[str], seed: int = 42) -> None:
        self.feature_names = feature_names
        self.seed = seed
        self.clf: xgb.XGBClassifier | None = None
        self.reg: xgb.XGBRegressor | None = None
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
        yt = y_train.astype(int)
        yv = y_val.astype(int)

        # Balanced class sample weights matching LightGBM class_weight="balanced"
        counts = np.bincount(yt, minlength=3).astype(float)
        cw = counts.sum() / np.maximum(3.0 * counts, 1.0)
        sw = cw[yt]

        self.clf = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            n_estimators=500,
            learning_rate=0.03,
            max_depth=5,
            min_child_weight=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=self.seed,
            n_jobs=1,
            eval_metric="mlogloss",
            early_stopping_rounds=40,
            tree_method="hist",
        )
        self.clf.fit(Xt, yt, sample_weight=sw, eval_set=[(Xv, yv)], verbose=False)

        # Temperature calibration strictly on validation set
        val_raw = np.asarray(self.clf.predict(Xv, output_margin=True), dtype=float)

        def nll(temp: float) -> float:
            p = _softmax(val_raw / max(temp, 0.1))
            p = np.clip(p, 1e-7, 1.0)
            return float(-np.mean(np.log(p[np.arange(len(yv)), yv])))

        opt = minimize_scalar(nll, bounds=(0.25, 4.0), method="bounded")
        self.temperature = float(opt.x) if opt.success else 1.0

        self.reg = xgb.XGBRegressor(
            objective="reg:pseudohubererror",
            n_estimators=400,
            learning_rate=0.03,
            max_depth=5,
            min_child_weight=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=self.seed,
            n_jobs=1,
            early_stopping_rounds=40,
            tree_method="hist",
        )
        self.reg.fit(Xt, r_train.astype(float), eval_set=[(Xv, r_val.astype(float))], verbose=False)

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        assert self.clf is not None and self.reg is not None
        Xf = X[self.feature_names]
        raw = np.asarray(self.clf.predict(Xf, output_margin=True), dtype=float)
        probs = _softmax(raw / self.temperature)
        moves = np.asarray(self.reg.predict(Xf), dtype=float)
        return probs, moves

    def feature_importance(self, top_k: int = 20) -> list[dict[str, Any]]:
        if self.clf is None:
            return []
        imp = self.clf.feature_importances_
        total = float(np.sum(imp)) or 1.0
        pairs = sorted(zip(self.feature_names, imp), key=lambda x: x[1], reverse=True)[:top_k]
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
    def load(cls, path: Path, expected_sha256: str | None = None) -> "XGBHorizonModel":
        data = path.read_bytes()
        if expected_sha256 and hashlib.sha256(data).hexdigest() != expected_sha256:
            raise ValueError(f"Artifact SHA-256 mismatch for {path}")
        payload = pickle.loads(data)
        obj = cls(feature_names=payload["feature_names"], seed=payload["seed"])
        obj.clf = payload["clf"]
        obj.reg = payload["reg"]
        obj.temperature = float(payload.get("temperature", 1.0))
        return obj
