from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    logits = np.asarray(logits, dtype=float)
    y_true = np.asarray(y_true, dtype=int)

    def nll(temp: float) -> float:
        scaled = logits / max(temp, 0.05)
        scaled = scaled - scaled.max(axis=1, keepdims=True)
        ex = np.exp(scaled)
        p = ex / ex.sum(axis=1, keepdims=True)
        p = np.clip(p[np.arange(len(y_true)), y_true], 1e-9, 1.0)
        return float(-np.mean(np.log(p)))

    res = minimize_scalar(nll, bounds=(0.3, 5.0), method="bounded")
    return float(res.x) if res.success else 1.0


def softmax_temp(logits: np.ndarray, temp: float) -> np.ndarray:
    scaled = np.asarray(logits, dtype=float) / max(temp, 0.05)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    ex = np.exp(scaled)
    return ex / ex.sum(axis=1, keepdims=True)


class LGBMHorizonModel:
    """Calibrated LightGBM 3-class classifier + pip-move regressor for EUR/USD."""

    def __init__(self, feature_names: list[str]) -> None:
        self.feature_names = list(feature_names)
        self.clf: lgb.LGBMClassifier | None = None
        self.reg: lgb.LGBMRegressor | None = None
        self.temperature: float = 1.0
        self.medians: dict[str, float] = {}

    def _prep(self, X: pd.DataFrame, fit: bool = False) -> np.ndarray:
        df = X[self.feature_names].copy()
        if fit:
            self.medians = {c: float(df[c].median()) if df[c].notna().any() else 0.0 for c in self.feature_names}
        for c in self.feature_names:
            df[c] = df[c].fillna(self.medians.get(c, 0.0))
        return df.to_numpy(dtype=np.float32)

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        r_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
        r_val: np.ndarray,
    ) -> dict[str, float]:
        Xt = self._prep(X_train, fit=True)
        Xv = self._prep(X_val, fit=False)
        self.clf = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.8,
            subsample=0.8,
            min_child_samples=80,
            reg_lambda=2.0,
            random_state=42,
            n_jobs=1,
            verbose=-1,
        )
        self.clf.fit(
            Xt, y_train.astype(int),
            eval_set=[(Xv, y_val.astype(int))],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        raw_val = self.clf.predict(Xv, raw_score=True)
        self.temperature = fit_temperature(raw_val, y_val.astype(int))

        self.reg = lgb.LGBMRegressor(
            objective="huber",
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=31,
            colsample_bytree=0.8,
            subsample=0.8,
            min_child_samples=80,
            reg_lambda=2.0,
            random_state=42,
            n_jobs=1,
            verbose=-1,
        )
        self.reg.fit(
            Xt, r_train.astype(float),
            eval_set=[(Xv, r_val.astype(float))],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )

        p_val, m_val = self.predict(X_val)
        ll = float(-np.mean(np.log(np.clip(p_val[np.arange(len(y_val)), y_val.astype(int)], 1e-9, 1.0))))
        mae_pips = float(np.mean(np.abs(m_val - r_val)) / 0.0001)
        return {"val_log_loss": round(ll, 4), "val_mae_pips": round(mae_pips, 2), "temperature": round(self.temperature, 3)}

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        assert self.clf is not None and self.reg is not None
        Xa = self._prep(X, fit=False)
        raw = self.clf.predict(Xa, raw_score=True)
        probs = softmax_temp(raw, self.temperature)
        moves = self.reg.predict(Xa).astype(float)
        return probs, moves

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> "LGBMHorizonModel":
        with path.open("rb") as f:
            return pickle.load(f)


class _TcnGruNet(nn.Module):
    def __init__(self, n_features: int, hidden: int = 48) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(n_features, hidden, kernel_size=3, padding=2, dilation=1)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=4, dilation=2)
        self.act = nn.GELU()
        self.drop = nn.Dropout(0.2)
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)
        self.head_cls = nn.Linear(hidden, 3)
        self.head_reg = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, F)
        h = x.transpose(1, 2)
        h = self.drop(self.act(self.conv1(h)[:, :, : x.size(1)]))
        h = self.drop(self.act(self.conv2(h)[:, :, : x.size(1)]))
        h = h.transpose(1, 2)
        out, _ = self.gru(h)
        last = out[:, -1, :]
        return self.head_cls(last), self.head_reg(last).squeeze(-1)


class TcnGruHorizonModel:
    """Calibrated PyTorch TCN-GRU sequence model for EUR/USD 1H forecasting."""

    def __init__(self, feature_names: list[str], seq_len: int = 32) -> None:
        self.feature_names = list(feature_names)
        self.seq_len = int(seq_len)
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.temperature: float = 1.0
        self.state_dict: dict[str, Any] | None = None

    def _scale(self, X: pd.DataFrame, fit: bool = False) -> np.ndarray:
        arr = X[self.feature_names].to_numpy(dtype=np.float32)
        if fit:
            self.mean = np.nanmean(arr, axis=0)
            self.mean = np.where(np.isnan(self.mean), 0.0, self.mean)
            self.std = np.nanstd(arr, axis=0)
            self.std = np.where((np.isnan(self.std)) | (self.std < 1e-6), 1.0, self.std)
        assert self.mean is not None and self.std is not None
        arr = np.where(np.isnan(arr), self.mean, arr)
        return np.clip((arr - self.mean) / self.std, -6.0, 6.0).astype(np.float32)

    def _make_windows(self, arr: np.ndarray, idx: np.ndarray) -> np.ndarray:
        T = self.seq_len
        out = np.zeros((len(idx), T, arr.shape[1]), dtype=np.float32)
        for k, pos in enumerate(idx):
            start = pos - T + 1
            if start >= 0:
                out[k] = arr[start : pos + 1]
            else:
                pad = -start
                out[k, pad:] = arr[0 : pos + 1]
        return out

    def fit(
        self,
        X_full: pd.DataFrame,
        y_full: np.ndarray,
        r_full: np.ndarray,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        *,
        epochs: int = 10,
        batch_size: int = 256,
    ) -> dict[str, float]:
        torch.manual_seed(42)
        # Fit scaler strictly on train_idx (zero leakage!)
        self._scale(X_full.iloc[train_idx], fit=True)
        arr = self._scale(X_full, fit=False)

        # Cap training windows to latest 45,000 bars so CPU training finishes cleanly in ~25s
        if len(train_idx) > 45000:
            train_idx = train_idx[-45000:]

        Xt = self._make_windows(arr, train_idx)
        yt = y_full[train_idx].astype(np.int64)
        rt = (r_full[train_idx] / 0.0001).astype(np.float32)  # scale to pips for smooth Huber loss

        Xv = self._make_windows(arr, val_idx)
        yv = y_full[val_idx].astype(np.int64)

        net = _TcnGruNet(len(self.feature_names), hidden=48)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
        ce = nn.CrossEntropyLoss()
        huber = nn.HuberLoss(delta=10.0)

        best_loss = 1e9
        best_state = None
        for _ in range(epochs):
            net.train()
            perm = np.random.permutation(len(Xt))
            for s0 in range(0, len(Xt), batch_size):
                b = perm[s0 : s0 + batch_size]
                bx = torch.from_numpy(Xt[b])
                by = torch.from_numpy(yt[b])
                br = torch.from_numpy(rt[b])
                opt.zero_grad()
                logits, pred_pips = net(bx)
                loss = ce(logits, by) + 0.02 * huber(pred_pips, br)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()

            net.eval()
            with torch.no_grad():
                v_logits, _ = net(torch.from_numpy(Xv))
                v_loss = float(ce(v_logits, torch.from_numpy(yv)).item())
                if v_loss < best_loss:
                    best_loss = v_loss
                    best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}

        assert best_state is not None
        net.load_state_dict(best_state)
        self.state_dict = best_state

        net.eval()
        with torch.no_grad():
            v_logits_np, v_pips_np = net(torch.from_numpy(Xv))
            v_logits_np = v_logits_np.numpy()
            v_moves_price = v_pips_np.numpy() * 0.0001
        self.temperature = fit_temperature(v_logits_np, yv)
        p_val = softmax_temp(v_logits_np, self.temperature)
        ll = float(-np.mean(np.log(np.clip(p_val[np.arange(len(yv)), yv], 1e-9, 1.0))))
        mae_pips = float(np.mean(np.abs(v_moves_price - r_full[val_idx])) / 0.0001)
        return {"val_log_loss": round(ll, 4), "val_mae_pips": round(mae_pips, 2), "temperature": round(self.temperature, 3)}

    def predict_indices(self, X_full: pd.DataFrame, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.state_dict is not None
        arr = self._scale(X_full, fit=False)
        Xw = self._make_windows(arr, idx)
        net = _TcnGruNet(len(self.feature_names), hidden=48)
        net.load_state_dict(self.state_dict)
        net.eval()
        probs_list, moves_list = [], []
        with torch.no_grad():
            for s0 in range(0, len(Xw), 512):
                logits, pips = net(torch.from_numpy(Xw[s0 : s0 + 512]))
                probs_list.append(softmax_temp(logits.numpy(), self.temperature))
                moves_list.append(pips.numpy() * 0.0001)
        return np.vstack(probs_list), np.concatenate(moves_list)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> "TcnGruHorizonModel":
        with path.open("rb") as f:
            return pickle.load(f)
