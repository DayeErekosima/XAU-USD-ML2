"""Ground-Up GBP/JPY Macro-Swing Engine (Hybrid TCN-GRU + Tabular + Carry/MTF Sizing Gates)."""

from __future__ import annotations

import json
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn


@dataclass
class GbpJpyGateConfig:
    model_mode: Literal["hybrid", "tcn_gru", "tabular"] = "hybrid"
    horizon_days: int = 20
    seq_len: int = 30
    conf_thresh: float = 0.55
    sl_atr_mult: float = 2.0
    tp_atr_mult: float = 3.0
    cot_crowd_limit: float = 1.8
    vix_crisis_thresh: float = 28.0
    vix_crisis_scale: float = 0.50
    h4_oppose_scale: float = 0.50
    seasonal_align_scale: float = 1.25
    seasonal_oppose_scale: float = 0.75


class TcnGruMacroNet(nn.Module):
    def __init__(self, n_feat: int, hidden: int = 32, dropout: float = 0.25) -> None:
        super().__init__()
        self.n_feat, self.hidden, self.dropout = n_feat, hidden, dropout
        self.proj = nn.Conv1d(n_feat, hidden, 1)
        self.c1 = nn.Conv1d(hidden, hidden, 3, padding=2, dilation=1)
        self.c2 = nn.Conv1d(hidden, hidden, 3, padding=4, dilation=2)
        self.c3 = nn.Conv1d(hidden, hidden, 3, padding=8, dilation=4)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, dropout=dropout)
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x.transpose(1, 2))
        for conv, pad in ((self.c1, 2), (self.c2, 4), (self.c3, 8)):
            h = h + self.drop(self.act(conv(h)[:, :, :-pad]))
        out, _ = self.gru(h.transpose(1, 2))
        return self.head(self.norm(out[:, -1, :])).squeeze(-1)


def make_sequences(arr: np.ndarray, indices: np.ndarray, seq_len: int = 30) -> np.ndarray:
    res = np.empty((len(indices), seq_len, arr.shape[1]), dtype=np.float32)
    for k, ix in enumerate(indices):
        res[k] = arr[ix - seq_len + 1 : ix + 1]
    return res


def save_bundle(
    out_dir: Path,
    *,
    tcn_gru: TcnGruMacroNet,
    scaler: StandardScaler,
    logistic: LogisticRegression,
    lgbm: Any,
    feature_names: list[str],
    config: GbpJpyGateConfig,
    metrics: dict[str, Any],
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": tcn_gru.state_dict(), "n_feat": tcn_gru.n_feat, "hidden": tcn_gru.hidden, "dropout": tcn_gru.dropout},
        out_dir / "tcn_gru_macro.pt",
    )
    with open(out_dir / "tabular_macro.pkl", "wb") as f:
        pickle.dump({"scaler": scaler, "logistic": logistic, "lgbm": lgbm, "feature_names": feature_names}, f)
    meta = {
        "feature_names": feature_names,
        "config": asdict(config),
        "metrics": metrics,
        "tcn_gru_path": str(out_dir / "tcn_gru_macro.pt"),
        "tabular_path": str(out_dir / "tabular_macro.pkl"),
    }
    mp = out_dir / "manifest.json"
    mp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return mp


def load_bundle(manifest_path: Path) -> dict[str, Any]:
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    ckpt = torch.load(meta["tcn_gru_path"], map_location="cpu", weights_only=True)
    net = TcnGruMacroNet(int(ckpt["n_feat"]), int(ckpt["hidden"]), float(ckpt["dropout"]))
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    with open(meta["tabular_path"], "rb") as f:
        tab = pickle.load(f)
    return {
        "meta": meta,
        "config": GbpJpyGateConfig(**meta["config"]),
        "tcn_gru": net,
        "scaler": tab["scaler"],
        "logistic": tab["logistic"],
        "lgbm": tab["lgbm"],
        "feature_names": tab["feature_names"],
    }


def predict_prob(bundle: dict[str, Any], X_df: pd.DataFrame) -> dict[str, float]:
    cols = bundle["feature_names"]
    cfg: GbpJpyGateConfig = bundle["config"]
    X_use = X_df[cols].ffill().fillna(0.0)
    raw = X_use.to_numpy(dtype=np.float32)
    scaled = np.clip(bundle["scaler"].transform(raw), -5.0, 5.0).astype(np.float32)

    p_lr = float(bundle["logistic"].predict_proba(scaled[[-1]])[0, 1])
    p_lgb = float(bundle["lgbm"].predict_proba(X_use.iloc[[-1]])[0, 1])
    p_tab = 0.5 * p_lr + 0.5 * p_lgb

    if len(scaled) >= cfg.seq_len:
        with torch.no_grad():
            lg = float(bundle["tcn_gru"](torch.from_numpy(scaled[-cfg.seq_len :][None, :, :])).item())
        p_tcn = float(1.0 / (1.0 + np.exp(-np.clip(lg, -15.0, 15.0))))
    else:
        p_tcn = p_tab

    p_hyb = 0.5 * p_tab + 0.5 * p_tcn
    p_active = p_hyb if cfg.model_mode == "hybrid" else (p_tcn if cfg.model_mode == "tcn_gru" else p_tab)
    return {"p_active": p_active, "p_tcn_gru": p_tcn, "p_tabular": p_tab, "p_hybrid": p_hyb}


def evaluate_gbpjpy_decision(
    *,
    probs: dict[str, float],
    latest_features: pd.Series,
    ref_price: float,
    atr_1d: float,
    h4_direction: Literal["BULLISH", "BEARISH", "NEUTRAL"],
    d1_direction: Literal["BULLISH", "BEARISH", "NEUTRAL"],
    h1_direction: Literal["BULLISH", "BEARISH", "NEUTRAL"],
    m15_direction: Literal["BULLISH", "BEARISH", "NEUTRAL"],
    cfg: GbpJpyGateConfig,
) -> dict[str, Any]:
    p_up = float(probs["p_active"])
    raw_dir: Literal["BULLISH", "BEARISH"] = "BULLISH" if p_up >= 0.5 else "BEARISH"
    dir_prob = max(p_up, 1.0 - p_up)
    d = 1 if raw_dir == "BULLISH" else -1

    cot = float(latest_features.get("cot_gj_z1y", 0.0))
    brent = float(latest_features.get("brent_chg20", 0.0))
    vix = float(latest_features.get("vix_level", 18.0))
    msin = float(latest_features.get("month_sin", 0.0))

    rejections: list[str] = []
    size_mult = 1.0
    if dir_prob < cfg.conf_thresh:
        rejections.append(f"CONF_BELOW_{int(cfg.conf_thresh*100)}PCT")
    if (d == 1 and cot > cfg.cot_crowd_limit) or (d == -1 and cot < -cfg.cot_crowd_limit):
        rejections.append("COT_CARRY_OVERCROWDED")
    if vix >= cfg.vix_crisis_thresh:
        size_mult *= cfg.vix_crisis_scale
    if (d == 1 and msin > 0.2) or (d == -1 and msin < -0.2):
        size_mult *= cfg.seasonal_align_scale
    elif (d == 1 and msin < -0.2) or (d == -1 and msin > 0.2):
        size_mult *= cfg.seasonal_oppose_scale

    h4_aligned = (d == 1 and h4_direction == "BULLISH") or (d == -1 and h4_direction == "BEARISH")
    if not h4_aligned:
        size_mult *= cfg.h4_oppose_scale

    size_mult = round(float(size_mult), 3)
    atr_safe = max(float(atr_1d), 0.80)
    sl_dist = cfg.sl_atr_mult * atr_safe
    tp_dist = cfg.tp_atr_mult * atr_safe
    decision: Literal["BUY", "SELL", "NO_TRADE"] = "NO_TRADE" if rejections else ("BUY" if d == 1 else "SELL")
    sl_px = round(ref_price - d * sl_dist, 3)
    tp_px = round(ref_price + d * tp_dist, 3)
    aligned_count = sum(1 for td in (m15_direction, h1_direction, h4_direction, d1_direction) if td == raw_dir)

    trade_setup = None
    if decision in ("BUY", "SELL"):
        trade_setup = {
            "direction": decision,
            "entry_price": round(ref_price, 3),
            "stop_loss": sl_px,
            "sl_distance_pips": round(sl_dist * 100.0, 1),
            "take_profit_1": tp_px,
            "tp1_distance_pips": round(tp_dist * 100.0, 1),
            "risk_reward_tp1": round(cfg.tp_atr_mult / cfg.sl_atr_mult, 2),
            "risk_multiplier": size_mult,
            "mtf_tier": f"{aligned_count}/4_TF_ALIGNED" if h4_aligned else "4H_EARLY_0.5X",
        }

    return {
        "symbol": "GBP/JPY",
        "decision": decision,
        "direction": raw_dir,
        "directional_prob_pct": round(dir_prob * 100.0, 1),
        "predicted_close": tp_px,
        "expected_move_pips": round(d * tp_dist * 100.0, 1),
        "rejection_codes": rejections,
        "size_multiplier": size_mult,
        "trade_setup": trade_setup,
        "macro_pillars": {
            "cot_gj_z1y": round(cot, 2),
            "brent_chg_20d_pct": round(brent * 100.0, 1),
            "vix": round(vix, 1),
        },
        "confluence": {
            "m15_direction": m15_direction,
            "h1_direction": h1_direction,
            "h4_direction": h4_direction,
            "daily_direction": d1_direction,
            "aligned_count": aligned_count,
        },
    }
