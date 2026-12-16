from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from app.config import ML_ROOT, get_settings
from app.data.candles import load_candles
from app.indicators.engine import compute_indicators
from app.ml.decision import compute_conformal_q80
from app.ml.features import build_feature_matrix
from app.ml.lgbm_model import LGBMHorizonModel
from app.ml.metrics import compute_baselines, evaluate_predictions, make_walk_forward_folds
from app.ml.xgb_model import XGBHorizonModel


def main() -> None:
    s = get_settings()
    df_4h = load_candles("4h")
    df_1d = load_candles("1d")
    print(f"Loaded {len(df_4h):,} completed 4H candles ({df_4h.index[0]} -> {df_4h.index[-1]})", flush=True)

    X_raw, schema_hash = build_feature_matrix(
        df_4h, horizon="1h", assumed_spread_usd=s.ASSUMED_SPREAD_USD, df_1d_context=df_1d
    )
    ind, _ = compute_indicators(df_4h, timeframe="4h", assumed_spread_usd=s.ASSUMED_SPREAD_USD)
    atr14 = ind["atr_14"].astype(float)
    close = df_4h["close"].astype(float)
    next_close = close.shift(-1)
    next_ts = df_4h.index.to_series().shift(-1)
    contiguous = (next_ts - df_4h.index.to_series()) <= pd.Timedelta(hours=4.5)
    r_usd = next_close - close
    theta = np.maximum(s.ASSUMED_SPREAD_USD + 2.0 * s.ASSUMED_SLIPPAGE_USD, 0.25 * atr14)
    y_class = pd.Series(1.0, index=df_4h.index)
    y_class = y_class.where(~(r_usd > theta), 2.0).where(~(r_usd < -theta), 0.0)
    y_class = y_class.where(contiguous & next_close.notna() & atr14.notna(), np.nan)

    cutoff = pd.Timestamp("2026-12-01", tz="UTC")
    valid_pool = y_class.notna() & X_raw["dist_ema_50_atr"].notna() & (X_raw.index < cutoff)
    X_pool = X_raw.loc[valid_pool].copy()
    fnames = [c for c in X_pool.columns if X_pool[c].notna().any()]
    X_pool = X_pool[fnames]
    y_pool = y_class.loc[valid_pool].to_numpy(dtype=int)
    r_pool = r_usd.loc[valid_pool].to_numpy(dtype=float)

    folds = make_walk_forward_folds(len(X_pool), n_folds=3, val_frac=0.12, test_frac=0.12, embargo=2)
    oof_lgb_p, oof_lgb_r, oof_xgb_p, oof_xgb_r = [], [], [], []
    oof_y, oof_rt, bx, bty = [], [], [], []
    val_res_lgb, val_res_xgb = [], []

    for f in folds:
        lgb_m = LGBMHorizonModel(feature_names=fnames, seed=42 + f.fold_id)
        lgb_m.fit(X_pool.iloc[f.train_idx], y_pool[f.train_idx], r_pool[f.train_idx], X_pool.iloc[f.val_idx], y_pool[f.val_idx], r_pool[f.val_idx])
        _, vr_l = lgb_m.predict(X_pool.iloc[f.val_idx])
        tp_l, tr_l = lgb_m.predict(X_pool.iloc[f.test_idx])
        val_res_lgb.append(np.abs(r_pool[f.val_idx] - vr_l))
        oof_lgb_p.append(tp_l)
        oof_lgb_r.append(tr_l)

        xgb_m = XGBHorizonModel(feature_names=fnames, seed=42 + f.fold_id)
        xgb_m.fit(X_pool.iloc[f.train_idx], y_pool[f.train_idx], r_pool[f.train_idx], X_pool.iloc[f.val_idx], y_pool[f.val_idx], r_pool[f.val_idx])
        _, vr_x = xgb_m.predict(X_pool.iloc[f.val_idx])
        tp_x, tr_x = xgb_m.predict(X_pool.iloc[f.test_idx])
        val_res_xgb.append(np.abs(r_pool[f.val_idx] - vr_x))
        oof_xgb_p.append(tp_x)
        oof_xgb_r.append(tr_x)

        oof_y.append(y_pool[f.test_idx])
        oof_rt.append(r_pool[f.test_idx])
        bx.append(X_pool.iloc[f.test_idx])
        bty.append(y_pool[f.train_idx])

    y_all = np.concatenate(oof_y)
    rt_all = np.concatenate(oof_rt)
    lgb_oos = evaluate_predictions(y_all, np.concatenate(oof_lgb_p), rt_all, np.concatenate(oof_lgb_r))
    xgb_oos = evaluate_predictions(y_all, np.concatenate(oof_xgb_p), rt_all, np.concatenate(oof_xgb_r))
    baselines = compute_baselines(pd.concat(bx), bty[-1], y_all, rt_all)
    q80_lgb = compute_conformal_q80(np.concatenate(val_res_lgb))
    q80_xgb = compute_conformal_q80(np.concatenate(val_res_xgb))

    # Pick winner by lowest OOS log-loss (tie-break: highest balanced accuracy)
    winner_key = "lgbm" if (lgb_oos["log_loss"], -lgb_oos["balanced_accuracy"]) <= (xgb_oos["log_loss"], -xgb_oos["balanced_accuracy"]) else "xgboost"

    # Final production fit on 94% train / 6% val (pre-Dec 1)
    split = int(len(X_pool) * 0.94)
    tr_i, va_i = np.arange(0, split), np.arange(split, len(X_pool))

    final_lgb = LGBMHorizonModel(feature_names=fnames, seed=42)
    final_lgb.fit(X_pool.iloc[tr_i], y_pool[tr_i], r_pool[tr_i], X_pool.iloc[va_i], y_pool[va_i], r_pool[va_i])

    final_xgb = XGBHorizonModel(feature_names=fnames, seed=42)
    final_xgb.fit(X_pool.iloc[tr_i], y_pool[tr_i], r_pool[tr_i], X_pool.iloc[va_i], y_pool[va_i], r_pool[va_i])

    # Save winner artifact under ml-service/artifacts/models/4h/
    ver = datetime.now(timezone.utc).strftime("v%Y%m%d_%H%M")
    art_dir = ML_ROOT / "artifacts" / "models" / "4h"
    art_dir.mkdir(parents=True, exist_ok=True)
    if winner_key == "lgbm":
        saved_path = art_dir / f"lgbm_4h_{ver}.pkl"
        sha = final_lgb.save(saved_path)
    else:
        saved_path = art_dir / f"xgboost_4h_{ver}.pkl"
        sha = final_xgb.save(saved_path)

    # Latest live 4H prediction from BOTH models
    X_latest = X_raw[fnames].iloc[[-1]]
    latest_ts = df_4h.index[-1].isoformat().replace("+00:00", "Z")
    ref_price = float(df_4h["close"].iloc[-1])
    atr_latest = float(atr14.iloc[-1])

    def _fmt_pred(model_name: str, model: LGBMHorizonModel | XGBHorizonModel, q80: float) -> dict:
        p, mv = model.predict(X_latest)
        p_dn, p_ne, p_up = float(p[0][0]), float(p[0][1]), float(p[0][2])
        dir_prob = max(p_up, p_dn) / max(p_up + p_dn, 1e-6)
        direction = "BULLISH" if p_up >= p_dn else "BEARISH"
        raw_move = float(mv[0])
        return {
            "model": model_name,
            "as_of_4h_candle": latest_ts,
            "current_4h_close": round(ref_price, 2),
            "direction": direction,
            "directional_odds_pct": round(dir_prob * 100.0, 2),
            "probabilities": {"down": round(p_dn, 4), "neutral": round(p_ne, 4), "up": round(p_up, 4)},
            "raw_regressor_move_usd": round(raw_move, 2),
            "predicted_4h_close_raw": round(ref_price + raw_move, 2),
            "atr_4h_expansion_target": round(ref_price + (1.0 if direction == "BULLISH" else -1.0) * atr_latest, 2),
            "interval_80": {"low": round(ref_price + raw_move - q80, 2), "high": round(ref_price + raw_move + q80, 2)},
        }

    pred_lgb = _fmt_pred("LightGBM", final_lgb, q80_lgb)
    pred_xgb = _fmt_pred("XGBoost", final_xgb, q80_xgb)

    out = {
        "version": ver,
        "schema_hash": schema_hash,
        "winner": winner_key,
        "saved_artifact": str(saved_path.relative_to(ML_ROOT)),
        "artifact_sha256": sha,
        "lgbm_oos": lgb_oos,
        "xgboost_oos": xgb_oos,
        "baselines": baselines,
        "live_4h_predictions": {"lgbm": pred_lgb, "xgboost": pred_xgb},
    }
    rep = Path("reports/4h_lgbm_vs_xgb.json")
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
