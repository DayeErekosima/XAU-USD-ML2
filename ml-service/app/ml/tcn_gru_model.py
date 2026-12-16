from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar
from sklearn.preprocessing import RobustScaler


def select_train_device() -> torch.device:
    # CUDA GPU when available; on macOS Apple Silicon, multi-core CPU outperforms MPS on compact GRU sequences.
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class CausalConv1dBlock(nn.Module):
    """Strictly causal dilated 1D residual block (left-padding ONLY -> zero future leakage)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, dilation=dilation)
        self.act2 = nn.GELU()
        self.drop2 = nn.Dropout(dropout)
        self.residual = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        h = nn.functional.pad(x, (self.pad, 0))
        h = self.drop1(self.act1(self.conv1(h)))
        h = nn.functional.pad(h, (self.pad, 0))
        h = self.drop2(self.act2(self.conv2(h)))
        return h + self.residual(x)


class TcnGruNet(nn.Module):
    """Option A Hybrid: Multi-scale Causal TCN feature extractor -> 2-layer GRU -> 3-class + move heads."""

    def __init__(self, n_features: int, hidden: int = 48, dropout: float = 0.2) -> None:
        super().__init__()
        self.tcn = nn.Sequential(
            CausalConv1dBlock(n_features, hidden, kernel_size=3, dilation=1, dropout=dropout),
            CausalConv1dBlock(hidden, hidden, kernel_size=3, dilation=2, dropout=dropout),
            CausalConv1dBlock(hidden, hidden, kernel_size=3, dilation=4, dropout=dropout),
        )
        self.gru = nn.GRU(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.norm = nn.LayerNorm(hidden)
        self.cls_head = nn.Linear(hidden, 3)
        self.reg_head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, L, F) -> TCN expects (B, F, L)
        h = self.tcn(x.transpose(1, 2)).transpose(1, 2)
        gru_out, _ = self.gru(h)
        last = self.norm(gru_out[:, -1, :])
        return self.cls_head(last), self.reg_head(last).squeeze(-1)


def build_sequences(
    X_scaled: np.ndarray,
    indices: np.ndarray,
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Builds (N, seq_len, F) causal windows ending at each index i >= seq_len - 1."""
    valid_pos = [int(i) for i in indices if i >= seq_len - 1]
    if not valid_pos:
        return np.empty((0, seq_len, X_scaled.shape[1]), dtype=np.float32), np.array([], dtype=int)
    seqs = np.stack([X_scaled[i - seq_len + 1 : i + 1] for i in valid_pos], axis=0).astype(np.float32)
    return seqs, np.array(valid_pos, dtype=int)


class TcnGruHorizonModel:
    """Trainable & warm-startable TCN-GRU Hybrid model with train-only scaling and CPU-portable artifacts."""

    def __init__(self, feature_names: list[str], seq_len: int = 48, hidden: int = 48, seed: int = 42) -> None:
        self.feature_names = feature_names
        self.seq_len = seq_len
        self.hidden = hidden
        self.seed = seed
        self.scaler = RobustScaler()
        self.fill_medians: np.ndarray | None = None
        self.net = TcnGruNet(len(feature_names), hidden=hidden)
        self.temperature: float = 1.0

    def _transform(self, X: pd.DataFrame, fit: bool = False) -> np.ndarray:
        arr = X[self.feature_names].to_numpy(dtype=np.float32)
        if fit:
            med = np.nanmedian(arr, axis=0)
            med = np.where(np.isnan(med), 0.0, med)
            self.fill_medians = med.astype(np.float32)
        assert self.fill_medians is not None
        inds = np.where(np.isnan(arr))
        if len(inds[0]) > 0:
            arr = arr.copy()
            arr[inds] = np.take(self.fill_medians, inds[1])
        scaled = self.scaler.fit_transform(arr) if fit else self.scaler.transform(arr)
        return np.clip(scaled, -8.0, 8.0).astype(np.float32)

    def fit(
        self,
        X_all: pd.DataFrame,
        y_all: np.ndarray,
        r_all: np.ndarray,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        *,
        epochs: int = 12,
        batch_size: int = 256,
        lr: float = 1.5e-3,
        warm_start: bool = False,
    ) -> None:
        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        device = select_train_device()

        # Fit scaler STRICTLY on train_idx only (zero leakage!)
        self._transform(X_all.iloc[train_idx], fit=True)
        X_scaled = self._transform(X_all, fit=False)

        X_tr_seq, pos_tr = build_sequences(X_scaled, train_idx, self.seq_len)
        X_va_seq, pos_va = build_sequences(X_scaled, val_idx, self.seq_len)
        y_tr = y_all[pos_tr].astype(np.int64)
        r_tr = r_all[pos_tr].astype(np.float32)
        y_va = y_all[pos_va].astype(np.int64)
        r_va = r_all[pos_va].astype(np.float32)

        if not warm_start:
            self.net = TcnGruNet(len(self.feature_names), hidden=self.hidden)
        self.net.to(device)

        counts = np.bincount(y_tr, minlength=3).astype(np.float32)
        weights = counts.sum() / np.maximum(3.0 * counts, 1.0)
        ce_loss = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
        huber_loss = nn.HuberLoss()
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-3)

        best_val = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        patience = 4
        stale = 0

        for _epoch in range(epochs):
            self.net.train()
            perm = np.random.permutation(len(X_tr_seq))
            for start in range(0, len(perm), batch_size):
                b = perm[start : start + batch_size]
                xb = torch.from_numpy(X_tr_seq[b]).to(device)
                yb = torch.from_numpy(y_tr[b]).to(device)
                rb = torch.from_numpy(r_tr[b]).to(device)
                opt.zero_grad()
                logits, r_hat = self.net(xb)
                loss = ce_loss(logits, yb) + 0.05 * huber_loss(r_hat, rb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()

            # Validation check
            self.net.eval()
            val_logits_list = []
            with torch.no_grad():
                for start in range(0, len(X_va_seq), batch_size):
                    xb = torch.from_numpy(X_va_seq[start : start + batch_size]).to(device)
                    lg, _ = self.net(xb)
                    val_logits_list.append(lg.cpu())
            val_logits = torch.cat(val_logits_list, dim=0)
            val_nll = float(nn.functional.cross_entropy(val_logits, torch.from_numpy(y_va)).item())
            if val_nll < best_val:
                best_val = val_nll
                best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break

        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.to(torch.device("cpu"))
        self.net.eval()

        # Temperature calibration on validation logits
        val_logits_np = self._raw_predict_seqs(X_va_seq)[0]

        def nll(temp: float) -> float:
            s = val_logits_np / max(temp, 0.1)
            s = s - np.max(s, axis=1, keepdims=True)
            p = np.exp(s) / np.sum(np.exp(s), axis=1, keepdims=True)
            p = np.clip(p, 1e-7, 1.0)
            return float(-np.mean(np.log(p[np.arange(len(y_va)), y_va])))

        cal = minimize_scalar(nll, bounds=(0.25, 4.0), method="bounded")
        self.temperature = float(cal.x) if cal.success else 1.0

    def _raw_predict_seqs(self, seqs: np.ndarray, batch_size: int = 512) -> tuple[np.ndarray, np.ndarray]:
        self.net.eval()
        logits_out, moves_out = [], []
        with torch.no_grad():
            for start in range(0, len(seqs), batch_size):
                xb = torch.from_numpy(seqs[start : start + batch_size])
                lg, mv = self.net(xb)
                logits_out.append(lg.numpy())
                moves_out.append(mv.numpy())
        return np.concatenate(logits_out, axis=0), np.concatenate(moves_out, axis=0)

    def predict_indices(self, X_all: pd.DataFrame, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X_scaled = self._transform(X_all, fit=False)
        seqs, valid_pos = build_sequences(X_scaled, indices, self.seq_len)
        if len(seqs) == 0:
            return np.empty((0, 3)), np.empty((0,)), valid_pos
        raw_logits, moves = self._raw_predict_seqs(seqs)
        s = raw_logits / self.temperature
        s = s - np.max(s, axis=1, keepdims=True)
        probs = np.exp(s) / np.sum(np.exp(s), axis=1, keepdims=True)
        return probs, moves, valid_pos

    def predict_latest(self, X_recent: pd.DataFrame) -> tuple[np.ndarray, float]:
        if len(X_recent) < self.seq_len:
            raise ValueError(f"Need at least {self.seq_len} bars for TCN-GRU inference.")
        idx = np.array([len(X_recent) - 1])
        probs, moves, _ = self.predict_indices(X_recent, idx)
        return probs[0], float(moves[0])

    def save(self, path: Path) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        torch.save(
            {
                "feature_names": self.feature_names,
                "seq_len": self.seq_len,
                "hidden": self.hidden,
                "seed": self.seed,
                "scaler": self.scaler,
                "fill_medians": self.fill_medians,
                "state_dict": {k: v.cpu() for k, v in self.net.state_dict().items()},
                "temperature": self.temperature,
            },
            buf,
        )
        data = buf.getvalue()
        path.write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    @classmethod
    def load(cls, path: Path, expected_sha256: str | None = None) -> "TcnGruHorizonModel":
        data = path.read_bytes()
        if expected_sha256 and hashlib.sha256(data).hexdigest() != expected_sha256:
            raise ValueError(f"Artifact SHA-256 mismatch for {path}")
        payload = torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
        obj = cls(
            feature_names=payload["feature_names"],
            seq_len=int(payload["seq_len"]),
            hidden=int(payload["hidden"]),
            seed=int(payload["seed"]),
        )
        obj.scaler = payload["scaler"]
        obj.fill_medians = payload["fill_medians"]
        obj.net.load_state_dict(payload["state_dict"])
        obj.net.eval()
        obj.temperature = float(payload.get("temperature", 1.0))
        return obj
