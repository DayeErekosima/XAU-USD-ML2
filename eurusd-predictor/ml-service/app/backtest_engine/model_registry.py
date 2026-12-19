"""Model Registry & Independent Trainer for Acclaimed Original vs. Acclaimed Backtest.

Enforces strict two-model separation:
  - models/acclaimed_original/ : Read-only reference to existing untouched champion weights.
  - models/acclaimed_backtest/ : Independently initialized & trained strictly on <= 2024-12-31.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import time
import warnings
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

warnings.filterwarnings("ignore")

# Import torch before lightgbm to avoid macOS OpenMP conflicts
import torch
import torch.nn as nn
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

from app.config import ARTIFACT_DIR, ML_ROOT
from app.data.candles import load_candles
from app.data.fundamentals import load_fundamentals
from app.ml.macro_swing_engine import (
    MacroGateConfig,
    TcnGruMacroNet,
    load_macro_bundle,
    make_macro_sequences,
    save_macro_bundle,
)
from app.ml.swing_features import build_core_eurusd_dataset

MODELS_ROOT = ML_ROOT / "models"
ORIGINAL_DIR = MODELS_ROOT / "acclaimed_original"
BACKTEST_DIR = MODELS_ROOT / "acclaimed_backtest"

# Recorded baseline SHA-256 of Acclaimed Original (macro_v20261219_111614)
ORIGINAL_EXPECTED_SHA256 = {
    "tcn_gru_macro.pt": "4267873b79d8c25f85412458f5c21c2d1a3f116fa51f5e2ae0a307ee86dc0164",
    "tabular_macro.pkl": "cf6596deeb3216ece429e08ae6af08384ad09e1e6e58dc364a0a7157fb6dde64",
}

PROVENANCE_DISCLOSURE = (
    "Parameter-Level Strictly Out-of-Sample (Acclaimed Backtest weights, scaler, and validation "
    "use zero data after 2024-12-31, with last 20-day target completing <= 2024-12-31). "
    "Research-Selection Disclosure: Selection of TCN-GRU, 18 features, and 5-Gate rules as the "
    "Acclaimed architecture was informed by earlier 2018-2026 feature/walk-forward research."
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def register_acclaimed_original_reference() -> Path:
    """Create read-only reference manifest under models/acclaimed_original/ without touching original weights."""
    src_manifest_path = ARTIFACT_DIR / "macro_champion_manifest.json"
    if not src_manifest_path.exists():
        raise FileNotFoundError(f"Acclaimed Original manifest missing: {src_manifest_path}")
    src_meta = json.loads(src_manifest_path.read_text(encoding="utf-8"))
    tcn_path = Path(src_meta["tcn_gru_path"])
    tab_path = Path(src_meta["tabular_path"])

    ORIGINAL_DIR.mkdir(parents=True, exist_ok=True)
    ref = {
        "model_id": "acclaimed_original",
        "read_only_reference": True,
        "source_manifest": str(src_manifest_path),
        "feature_names": src_meta["feature_names"],
        "config": src_meta["config"],
        "metrics": src_meta["metrics"],
        "tcn_gru_path": str(tcn_path),
        "tabular_path": str(tab_path),
        "sha256": {
            "tcn_gru_macro.pt": sha256_file(tcn_path),
            "tabular_macro.pkl": sha256_file(tab_path),
        },
        "architecture_signature": {
            "class": "TcnGruMacroNet",
            "n_feat": len(src_meta["feature_names"]),
            "hidden": 32,
            "dropout": 0.25,
            "seq_len": src_meta["config"]["seq_len"],
            "horizon_days": src_meta["config"]["horizon_days"],
        },
    }
    (ORIGINAL_DIR / "config.json").write_text(json.dumps(src_meta["config"], indent=2), encoding="utf-8")
    out_manifest = ORIGINAL_DIR / "manifest.json"
    out_manifest.write_text(json.dumps(ref, indent=2), encoding="utf-8")
    return out_manifest


def train_acclaimed_backtest(
    cutoff_date: str = "2024-12-31",
    seed: int = 42,
    epochs: int = 12,
    lr: float = 2e-3,
    batch_size: int = 256,
    weight_decay: float = 5e-3,
) -> Path:
    """Initialize & train Acclaimed Backtest strictly from scratch on data <= cutoff_date.

    Zero weights, optimizer state, or preprocessing statistics are copied from Acclaimed Original.
    All 20-trading-day target labels (close[t+20]) are required to complete strictly <= cutoff_date.
    """
    t0 = time.time()
    orig_manifest_path = register_acclaimed_original_reference()
    orig_meta = json.loads(orig_manifest_path.read_text(encoding="utf-8"))
    cfg = MacroGateConfig(**orig_meta["config"])
    expected_features: list[str] = list(orig_meta["feature_names"])

    # Load raw data and enforce hard point-in-time truncation at cutoff_date BEFORE labeling or scaling
    df_1d_raw = load_candles("1d")
    fund_raw = load_fundamentals()
    df_1d_full, X_full = build_core_eurusd_dataset(df_1d_raw, fund_raw)

    # Hard cutoff: drop EVERY row after cutoff_date so zero post-2024 price/macro data exists in memory
    cutoff_ts = pd.Timestamp(cutoff_date, tz="UTC") + pd.Timedelta(hours=23, minutes=59, seconds=59)
    mask_pre = df_1d_full.index <= cutoff_ts
    df_pre = df_1d_full.loc[mask_pre].copy()
    X_pre = X_full.loc[mask_pre, expected_features].copy()

    # Build 20-day forward labels STRICTLY inside df_pre -> last valid label completes <= cutoff_date!
    h = cfg.horizon_days
    y_pre = pd.Series(np.where(df_pre["close"].shift(-h) > df_pre["close"], 1.0, 0.0), index=df_pre.index)
    y_pre.iloc[-h:] = np.nan

    valid = X_pre.notna().all(axis=1).to_numpy()
    raw = X_pre.to_numpy(dtype=np.float32)
    y_np = y_pre.to_numpy(dtype=np.float32)

    all_idx = np.array(
        [i for i in range(cfg.seq_len, len(df_pre)) if valid[i - cfg.seq_len + 1 : i + 1].all() and np.isfinite(y_np[i])],
        dtype=int,
    )
    # Chronological 85% train / 15% val inside pre-2025, separated by a strict (h + 5)-day causal embargo
    sp = int(len(all_idx) * 0.85)
    tr_idx = all_idx[: max(300, sp - (h + 5))]
    va_idx = all_idx[sp:]

    # Training-only StandardScaler (never sees validation or 2025–2026!)
    sc = StandardScaler()
    sc.fit(raw[tr_idx])
    scaled = np.clip(sc.transform(np.nan_to_num(raw, nan=0.0)), -5.0, 5.0).astype(np.float32)

    # 1. Companion Logistic Regression (same hyperparameters as Acclaimed Original)
    lr_clf = LogisticRegression(C=0.05, max_iter=500)
    lr_clf.fit(scaled[tr_idx], y_np[tr_idx].astype(int))
    ll_lr = float(log_loss(y_np[va_idx].astype(int), np.clip(lr_clf.predict_proba(scaled[va_idx])[:, 1], 1e-6, 1 - 1e-6)))

    # 2. Companion LightGBM (same hyperparameters as Acclaimed Original)
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=150, learning_rate=0.03, num_leaves=7, min_child_samples=80,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=2.0, reg_lambda=5.0,
        random_state=seed, n_jobs=1, verbose=-1,
    )
    lgb_clf.fit(X_pre.iloc[tr_idx], y_np[tr_idx].astype(int))
    ll_lgb = float(log_loss(y_np[va_idx].astype(int), np.clip(lgb_clf.predict_proba(X_pre.iloc[va_idx])[:, 1], 1e-6, 1 - 1e-6)))

    # 3. Fresh TcnGruMacroNet initialized from scratch (same architecture & hyperparameters)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    net = TcnGruMacroNet(n_feat=len(expected_features), hidden=32, dropout=0.25)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    bce = nn.BCEWithLogitsLoss()

    Xt = make_macro_sequences(scaled, tr_idx, cfg.seq_len)
    Xv = make_macro_sequences(scaled, va_idx, cfg.seq_len)
    yt = y_np[tr_idx]
    yv = y_np[va_idx]

    best_l = 1e9
    best_st = None
    best_epoch = 0
    for ep in range(1, epochs + 1):
        net.train()
        perm = np.random.permutation(len(Xt))
        for s0 in range(0, len(Xt), batch_size):
            b = perm[s0 : s0 + batch_size]
            opt.zero_grad()
            loss = bce(net(torch.from_numpy(Xt[b])), torch.from_numpy(yt[b]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(bce(net(torch.from_numpy(Xv)), torch.from_numpy(yv)).item())
            if vl < best_l:
                best_l = vl
                best_epoch = ep
                best_st = {k: v.detach().clone() for k, v in net.state_dict().items()}

    assert best_st is not None
    net.load_state_dict(best_st)
    net.eval()
    with torch.no_grad():
        p_tcn_va = 1.0 / (1.0 + np.exp(-np.clip(net(torch.from_numpy(Xv)).numpy(), -15.0, 15.0)))
    acc_tcn = float(((p_tcn_va >= 0.5) == (yv == 1.0)).mean() * 100.0)

    train_start = str(df_pre.index[tr_idx[0]].date())
    train_end = str(df_pre.index[tr_idx[-1]].date())
    val_start = str(df_pre.index[va_idx[0]].date())
    val_end = str(df_pre.index[va_idx[-1]].date())
    last_label_completion = str(df_pre.index[va_idx[-1] + h].date())

    metrics = {
        "version": "acclaimed_backtest_pre2025",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "cutoff_date": cutoff_date,
        "train_start": train_start,
        "train_end": train_end,
        "val_start": val_start,
        "val_end": val_end,
        "last_label_completion_date": last_label_completion,
        "oos_test_start": "2025-01-01",
        "train_rows": int(len(tr_idx)),
        "val_rows": int(len(va_idx)),
        "embargo_days": int(h + 5),
        "best_epoch": best_epoch,
        "val_ll_logistic": round(ll_lr, 4),
        "val_ll_lgbm": round(ll_lgb, 4),
        "val_ll_tcn_gru": round(best_l, 4),
        "val_acc_tcn_gru_pct": round(acc_tcn, 2),
        "elapsed_sec": round(time.time() - t0, 1),
    }

    manifest_path = save_macro_bundle(
        BACKTEST_DIR,
        tcn_gru=net,
        scaler=sc,
        logistic=lr_clf,
        lgbm=lgb_clf,
        feature_names=expected_features,
        config=cfg,
        metrics=metrics,
    )
    # Enrich manifest with SHA-256 hashes, provenance disclosure, and architecture signature
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    meta["model_id"] = "acclaimed_backtest"
    meta["provenance_disclosure"] = PROVENANCE_DISCLOSURE
    meta["sha256"] = {
        "tcn_gru_macro.pt": sha256_file(BACKTEST_DIR / "tcn_gru_macro.pt"),
        "tabular_macro.pkl": sha256_file(BACKTEST_DIR / "tabular_macro.pkl"),
    }
    meta["architecture_signature"] = {
        "class": "TcnGruMacroNet",
        "n_feat": len(expected_features),
        "hidden": 32,
        "dropout": 0.25,
        "seq_len": cfg.seq_len,
        "horizon_days": cfg.horizon_days,
        "trainable_params": int(sum(p.numel() for p in net.parameters())),
    }
    manifest_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (BACKTEST_DIR / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    print(
        f"[acclaimed_backtest] Trained in {metrics['elapsed_sec']}s | "
        f"train={train_start}..{train_end} ({len(tr_idx)}) | "
        f"val={val_start}..{val_end} ({len(va_idx)}, last target={last_label_completion}) | "
        f"val_LL(TCN-GRU)={best_l:.4f} (acc={acc_tcn:.1f}%)",
        flush=True,
    )
    return manifest_path


def load_model_instance(which: Literal["acclaimed_original", "acclaimed_backtest"]) -> dict[str, Any]:
    path = (ORIGINAL_DIR if which == "acclaimed_original" else BACKTEST_DIR) / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"Model manifest not found: {path}")
    return load_macro_bundle(path)


if __name__ == "__main__":
    train_acclaimed_backtest()
