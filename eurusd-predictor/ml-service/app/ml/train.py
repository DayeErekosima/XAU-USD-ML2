"""
Train independent EUR/USD Champion models (1H TCN-GRU + LightGBM ensemble, 4H LightGBM, 1D LightGBM)
on the full 2002–2026 OANDA history (strictly chronological train/val split, Dec 2026 held out OOS).
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from app.config import ARTIFACT_DIR, get_settings
from app.data.candles import load_candles
from app.ml.features import build_feature_matrix, build_labels
from app.ml.models import LGBMHorizonModel, TcnGruHorizonModel


def _fit_weights(losses: dict[str, float], tau: float = 0.15) -> dict[str, float]:
    m = min(losses.values())
    raw = {k: float(np.exp(-(v - m) / tau)) for k, v in losses.items()}
    tot = sum(raw.values()) or 1.0
    return {k: round(v / tot, 4) for k, v in raw.items()}


def train_all_eurusd_models() -> dict:
    s = get_settings()
    cost = s.ASSUMED_SPREAD_PRICE + 2.0 * s.ASSUMED_SLIPPAGE_PRICE
    version = datetime.now(timezone.utc).strftime("v%Y%m%d_%H%M")
    df_1d = load_candles("1d")
    df_4h = load_candles("4h")
    df_1h = load_candles("1h")

    summary: dict = {"version": version, "symbol": "EUR/USD", "horizons": {}}

    # 1) Daily (1D) Champion (2002 -> Nov 2026)
    print(f"[1D] Training on {len(df_1d):,} daily bars ({str(df_1d.index[0])[:10]} -> {str(df_1d.index[-1])[:10]})...", flush=True)
    X_1d, sh_1d = build_feature_matrix(df_1d)
    L_1d = build_labels(df_1d, cost_price=cost, atr_k=0.25)
    valid_1d = L_1d["y_class"].notna() & (df_1d.index < "2026-12-01T00:00:00Z")
    idx_1d = np.where(valid_1d.to_numpy())[0][220:]
    split_1d = int(len(idx_1d) * 0.85)
    tr_1d, va_1d = idx_1d[:split_1d], idx_1d[split_1d:]
    m_1d = LGBMHorizonModel(list(X_1d.columns))
    met_1d = m_1d.fit(
        X_1d.iloc[tr_1d], L_1d["y_class"].iloc[tr_1d].to_numpy(), L_1d["r_price"].iloc[tr_1d].to_numpy(),
        X_1d.iloc[va_1d], L_1d["y_class"].iloc[va_1d].to_numpy(), L_1d["r_price"].iloc[va_1d].to_numpy(),
    )
    m_1d.save(ARTIFACT_DIR / "1d" / f"lgbm_1d_{version}.pkl")
    summary["horizons"]["1d"] = {**met_1d, "train_bars": int(len(tr_1d)), "val_bars": int(len(va_1d)), "schema_hash": sh_1d}
    print(f"[1D] Done: {met_1d}", flush=True)

    # 2) 4H Champion (2002 -> Nov 2026)
    print(f"[4H] Training on {len(df_4h):,} 4H bars...", flush=True)
    X_4h, sh_4h = build_feature_matrix(df_4h, df_1d_context=df_1d)
    L_4h = build_labels(df_4h, cost_price=cost, atr_k=0.25)
    valid_4h = L_4h["y_class"].notna() & (df_4h.index < "2026-12-01T00:00:00Z")
    idx_4h = np.where(valid_4h.to_numpy())[0][240:]
    split_4h = int(len(idx_4h) * 0.88)
    tr_4h, va_4h = idx_4h[:split_4h], idx_4h[split_4h:]
    m_4h = LGBMHorizonModel(list(X_4h.columns))
    met_4h = m_4h.fit(
        X_4h.iloc[tr_4h], L_4h["y_class"].iloc[tr_4h].to_numpy(), L_4h["r_price"].iloc[tr_4h].to_numpy(),
        X_4h.iloc[va_4h], L_4h["y_class"].iloc[va_4h].to_numpy(), L_4h["r_price"].iloc[va_4h].to_numpy(),
    )
    m_4h.save(ARTIFACT_DIR / "4h" / f"lgbm_4h_{version}.pkl")
    summary["horizons"]["4h"] = {**met_4h, "train_bars": int(len(tr_4h)), "val_bars": int(len(va_4h)), "schema_hash": sh_4h}
    print(f"[4H] Done: {met_4h}", flush=True)

    # 3) 1H Primary Champion Ensemble (LightGBM on full 24yr 140k bars + TCN-GRU on latest 45k bars)
    print(f"[1H] Training ensemble on {len(df_1h):,} 1H bars (2002 -> Nov 2026)...", flush=True)
    X_1h, sh_1h = build_feature_matrix(df_1h, df_4h_context=df_4h, df_1d_context=df_1d)
    L_1h = build_labels(df_1h, cost_price=cost, atr_k=0.25)
    valid_1h = L_1h["y_class"].notna() & (df_1h.index < "2026-12-01T00:00:00Z")
    idx_1h = np.where(valid_1h.to_numpy())[0][260:]
    split_1h = int(len(idx_1h) * 0.90)
    tr_1h, va_1h = idx_1h[:split_1h], idx_1h[split_1h:]

    lgbm_1h = LGBMHorizonModel(list(X_1h.columns))
    met_lgb = lgbm_1h.fit(
        X_1h.iloc[tr_1h], L_1h["y_class"].iloc[tr_1h].to_numpy(), L_1h["r_price"].iloc[tr_1h].to_numpy(),
        X_1h.iloc[va_1h], L_1h["y_class"].iloc[va_1h].to_numpy(), L_1h["r_price"].iloc[va_1h].to_numpy(),
    )
    lgbm_1h.save(ARTIFACT_DIR / "1h" / f"lgbm_1h_{version}.pkl")
    print(f"[1H LightGBM] Done: {met_lgb}", flush=True)

    tcn_1h = TcnGruHorizonModel(list(X_1h.columns), seq_len=32)
    met_tcn = tcn_1h.fit(
        X_1h, L_1h["y_class"].fillna(1).to_numpy(), L_1h["r_price"].fillna(0.0).to_numpy(),
        tr_1h, va_1h, epochs=8, batch_size=256,
    )
    tcn_1h.save(ARTIFACT_DIR / "1h" / f"tcn_gru_1h_{version}.pkl")
    print(f"[1H TCN-GRU]  Done: {met_tcn}", flush=True)

    weights = _fit_weights({"lgbm": met_lgb["val_log_loss"], "tcn_gru": met_tcn["val_log_loss"]})
    p_lgb, m_lgb = lgbm_1h.predict(X_1h.iloc[va_1h])
    p_tcn, m_tcn = tcn_1h.predict_indices(X_1h, va_1h)
    ens_p = weights["lgbm"] * p_lgb + weights["tcn_gru"] * p_tcn
    ens_m = weights["lgbm"] * m_lgb + weights["tcn_gru"] * m_tcn
    yv = L_1h["y_class"].iloc[va_1h].to_numpy(dtype=int)
    rv = L_1h["r_price"].iloc[va_1h].to_numpy(dtype=float)
    ens_ll = float(-np.mean(np.log(np.clip(ens_p[np.arange(len(yv)), yv], 1e-9, 1.0))))
    q80 = float(np.quantile(np.abs(rv - ens_m), 0.80))

    meta = {
        "version": version,
        "symbol": "EUR/USD",
        "weights": weights,
        "conformal_q80_price": round(q80, 5),
        "conformal_q80_pips": round(q80 / 0.0001, 1),
        "ens_val_log_loss": round(ens_ll, 4),
        "lgbm_path": str(ARTIFACT_DIR / "1h" / f"lgbm_1h_{version}.pkl"),
        "tcn_gru_path": str(ARTIFACT_DIR / "1h" / f"tcn_gru_1h_{version}.pkl"),
        "h4_path": str(ARTIFACT_DIR / "4h" / f"lgbm_4h_{version}.pkl"),
        "d1_path": str(ARTIFACT_DIR / "1d" / f"lgbm_1d_{version}.pkl"),
        "schema_hash": sh_1h,
        "trained_through": "2026-11-30",
        "history_start": str(df_1h.index[0])[:10],
        "total_1h_bars": int(len(df_1h)),
    }
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACT_DIR / "champion_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    summary["horizons"]["1h"] = {
        "lgbm": met_lgb,
        "tcn_gru": met_tcn,
        "weights": weights,
        "ens_val_log_loss": round(ens_ll, 4),
        "conformal_q80_pips": round(q80 / 0.0001, 1),
        "train_bars": int(len(tr_1h)),
        "val_bars": int(len(va_1h)),
    }
    print(f"[1H Ensemble] Saved champion_manifest.json: weights={weights}, val_LL={ens_ll:.4f}, q80={q80/0.0001:.1f} pips", flush=True)
    return summary


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    train_all_eurusd_models()
