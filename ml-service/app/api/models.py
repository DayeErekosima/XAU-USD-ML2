from __future__ import annotations

from typing import Any, Literal

import numpy as np
from fastapi import APIRouter, Depends, Query
from sqlalchemy import text

from app.config import get_settings
from app.data.candles import load_candles
from app.data.events import check_event_risk_window
from app.db import get_engine
from app.envelope import ok_response
from app.indicators.engine import compute_indicators
from app.ml.decision import build_decision_and_setup, build_two_stage_decision, jensen_shannon_disagreement
from app.ml.features import build_feature_matrix
from app.ml.lgbm_model import LGBMHorizonModel
from app.ml.registry import registry_cache
from app.ml.tcn_gru_model import TcnGruHorizonModel
from app.security import require_service_token
from app.structure.market_structure import analyze_structure_and_levels
from app.structure.regime import classify_market_regime, regime_summary_at_latest
from app.structure.sniper_triggers import evaluate_15m_sniper_triggers

router = APIRouter(prefix="/v1", tags=["models"], dependencies=[Depends(require_service_token)])


def _infer_single_horizon(
    horizon: Literal["15min", "1h", "1d"],
    *,
    df_1d: Any,
    hourly_forecast: dict[str, Any] | None = None,
    daily_forecast: dict[str, Any] | None = None,
) -> dict[str, Any]:
    settings = get_settings()

    # Step 1.1: Two-Stage 15m Execution Pathway depends ONLY on the 1H ML Bias + 15m rule-based triggers.
    # It NEVER requires a registered/trained 15min ML champion and NEVER runs dead 15min ML inference!
    if horizon == "15min":
        if not hourly_forecast or hourly_forecast.get("model_status") != "TRAINED":
            return {"horizon": "15min", "model_status": "NOT_TRAINED", "decision": "NO_TRADE"}

        df = load_candles("15min", limit=320)
        if df.empty:
            return {"horizon": "15min", "model_status": "UNAVAILABLE", "decision": "NO_TRADE"}

        ind, _ = compute_indicators(df, timeframe="15min", assumed_spread_usd=settings.ASSUMED_SPREAD_USD)
        reg = regime_summary_at_latest(classify_market_regime(df, ind))
        ref_price = float(df["close"].iloc[-1])
        atr_14 = float(ind["atr_14"].iloc[-1]) if ind["atr_14"].notna().iloc[-1] else 2.0

        h_probs_dict = hourly_forecast.get("probabilities", {})
        h_probs = np.array(
            [
                float(h_probs_dict.get("down", 0.33)),
                float(h_probs_dict.get("neutral", 0.34)),
                float(h_probs_dict.get("up", 0.33)),
            ],
            dtype=float,
        )
        p_dn, p_up = float(h_probs[0]), float(h_probs[2])
        h_dir_prob = max(p_up, p_dn) / max(p_up + p_dn, 1e-6)
        raw_bias: Literal["BULLISH", "BEARISH", "NEUTRAL"] = (
            ("BULLISH" if p_up >= p_dn else "BEARISH") if h_dir_prob >= settings.MIN_HOURLY_DIRECTIONAL_PROB else "NEUTRAL"
        )
        sniper = evaluate_15m_sniper_triggers(df, ind, bias_direction=raw_bias, bar_idx=-1)
        event_risk = check_event_risk_window()
        raw_spread = df["spread_close"].iloc[-1] if "spread_close" in df.columns else None
        live_spread = settings.ASSUMED_SPREAD_USD if (raw_spread is None or raw_spread != raw_spread) else float(raw_spread)

        out = build_two_stage_decision(
            reference_price=ref_price,
            atr_15m=atr_14,
            atr_1h=float(hourly_forecast.get("atr_14") or atr_14 * 2.0),
            hourly_probs=h_probs,
            hourly_expected_move_usd=float(hourly_forecast.get("expected_move_usd") or 0.0),
            hourly_conformal_q80_usd=float(hourly_forecast.get("conformal_q80_usd") or 13.0),
            hourly_disagreement=float(hourly_forecast.get("disagreement") or 0.0),
            sniper_15m=sniper,
            regime=reg["primary"],
            daily_forecast=daily_forecast,
            in_event_risk_window=bool(event_risk["in_risk_window"]),
            event_risk_state=event_risk,
            min_hourly_directional_prob=settings.MIN_HOURLY_DIRECTIONAL_PROB,
            h1_reference_price=float(hourly_forecast.get("reference_price") or ref_price),
            m15_bar_minute=int(df.index[-1].minute),
            live_spread_usd=live_spread,
            slippage_usd=settings.ASSUMED_SLIPPAGE_USD,
            skip_low_volatility=settings.SKIP_LOW_VOLATILITY,
        )
        out["per_model"] = hourly_forecast.get("per_model", {})
        out["ensemble_version"] = str(hourly_forecast.get("ensemble_version") or "unknown")
        out["feature_schema_hash"] = str(hourly_forecast.get("feature_schema_hash") or "unknown")
        out["model_status"] = "TRAINED"
        out["as_of_candle"] = df.index[-1].isoformat().replace("+00:00", "Z")
        out["regime"] = reg
        out["atr_14"] = round(atr_14, 4)
        out["conformal_q80_usd"] = round(float(hourly_forecast.get("conformal_q80_usd") or 13.0), 4)
        out["event_risk"] = event_risk
        return out

    ens = registry_cache.get(horizon)
    if ens is None:
        return {"horizon": horizon, "model_status": "NOT_TRAINED", "decision": "NO_TRADE"}

    df = df_1d if horizon == "1d" else load_candles(horizon, limit=320)
    if df.empty:
        return {"horizon": horizon, "model_status": "UNAVAILABLE", "decision": "NO_TRADE"}

    X, schema_hash = build_feature_matrix(
        df,
        horizon=horizon,
        assumed_spread_usd=settings.ASSUMED_SPREAD_USD,
        df_1d_context=df_1d if horizon != "1d" else None,
    )
    if schema_hash != ens.feature_schema_hash:
        return {
            "horizon": horizon,
            "model_status": "SCHEMA_MISMATCH",
            "expected_hash": ens.feature_schema_hash,
            "current_hash": schema_hash,
            "decision": "NO_TRADE",
        }

    per_model: dict[str, Any] = {}
    prob_list: list[np.ndarray] = []
    weighted_probs = np.zeros(3, dtype=float)
    weighted_move = 0.0

    for mkey, model in ens.models.items():
        w = ens.weights.get(mkey, 0.0)
        if isinstance(model, LGBMHorizonModel):
            p_arr, m_arr = model.predict(X.iloc[[-1]])
            p_vec, mv = p_arr[0], float(m_arr[0])
        elif isinstance(model, TcnGruHorizonModel):
            p_vec, mv = model.predict_latest(X.iloc[-model.seq_len :])
        else:
            continue
        prob_list.append(p_vec)
        weighted_probs += w * p_vec
        weighted_move += w * mv
        per_model[mkey] = {
            "weight": round(w, 4),
            "probabilities": {"down": round(float(p_vec[0]), 4), "neutral": round(float(p_vec[1]), 4), "up": round(float(p_vec[2]), 4)},
            "expected_move_usd": round(mv, 2),
        }

    disagreement = jensen_shannon_disagreement(prob_list)
    ind, _ = compute_indicators(df, timeframe=horizon, assumed_spread_usd=settings.ASSUMED_SPREAD_USD)
    reg = regime_summary_at_latest(classify_market_regime(df, ind))
    struct = analyze_structure_and_levels(df, ind, timeframe=horizon, df_1d=df_1d if horizon != "1d" else None)

    ref_price = float(df["close"].iloc[-1])
    atr_14 = float(ind["atr_14"].iloc[-1]) if ind["atr_14"].notna().iloc[-1] else 2.0
    raw_spread = df["spread_close"].iloc[-1] if "spread_close" in df.columns else None
    spread_is_assumed = raw_spread is None or raw_spread != raw_spread
    live_spread = settings.ASSUMED_SPREAD_USD if spread_is_assumed else float(raw_spread)
    event_risk = check_event_risk_window()

    out = build_decision_and_setup(
        horizon=horizon,
        reference_price=ref_price,
        atr_14=atr_14,
        probs=weighted_probs,
        expected_move_usd=weighted_move,
        conformal_q80_usd=ens.conformal_q80_usd,
        disagreement=disagreement,
        live_spread_usd=live_spread,
        spread_is_assumed=spread_is_assumed,
        slippage_usd=settings.ASSUMED_SLIPPAGE_USD,
        regime=reg["primary"],
        nearest_support=struct["nearest_support"]["level"] if struct["nearest_support"] else None,
        nearest_resistance=struct["nearest_resistance"]["level"] if struct["nearest_resistance"] else None,
        hourly_forecast=hourly_forecast,
        daily_forecast=daily_forecast,
        in_event_risk_window=bool(event_risk["in_risk_window"]),
    )
    out["per_model"] = per_model
    out["ensemble_version"] = ens.version
    out["model_status"] = "TRAINED"
    out["as_of_candle"] = df.index[-1].isoformat().replace("+00:00", "Z")
    out["feature_schema_hash"] = ens.feature_schema_hash
    out["regime"] = reg
    out["atr_14"] = round(atr_14, 4)
    out["conformal_q80_usd"] = round(float(ens.conformal_q80_usd), 4)
    out["event_risk"] = event_risk
    return out


@router.get("/models")
def list_models(horizon: Literal["15min", "1h", "1d"] | None = Query(default=None)):
    engine = get_engine()
    if engine is None:
        return ok_response({"models": [], "cache": registry_cache.status_summary()}, data_status="UNAVAILABLE")

    sql = "SELECT id, horizon, model_key, version, status, feature_schema_hash, train_start, train_end, oos_metrics, baseline_comparison, feature_importance, is_champion, created_at FROM ml_models"
    params: dict[str, Any] = {}
    if horizon:
        sql += " WHERE horizon = :h"
        params["h"] = horizon
    sql += " ORDER BY created_at DESC LIMIT 30"

    with engine.connect() as conn:
        rows = [dict(r) for r in conn.execute(text(sql), params).mappings().all()]
    for r in rows:
        r["id"] = str(r["id"])
        for k in ("train_start", "train_end", "created_at"):
            if r.get(k) is not None:
                r[k] = r[k].isoformat().replace("+00:00", "Z")
    return ok_response({"models": rows, "cache": registry_cache.status_summary()})


@router.post("/models/reload")
def reload_models():
    res = registry_cache.reload_from_db()
    return ok_response(res)


@router.post("/predictions/preview")
def preview_prediction(horizon: Literal["15min", "1h", "1d"] = Query(default="15min")):
    if not registry_cache.status_summary()["horizons"]:
        registry_cache.reload_from_db()

    df_1d = load_candles("1d", limit=320)
    daily_fc = _infer_single_horizon("1d", df_1d=df_1d)
    if horizon == "1d":
        return ok_response(daily_fc, as_of=daily_fc.get("as_of_candle"))

    hourly_fc = _infer_single_horizon("1h", df_1d=df_1d, daily_forecast=daily_fc)
    if horizon == "1h":
        return ok_response(hourly_fc, as_of=hourly_fc.get("as_of_candle"))

    m15_fc = _infer_single_horizon("15min", df_1d=df_1d, hourly_forecast=hourly_fc, daily_forecast=daily_fc)
    return ok_response(m15_fc, as_of=m15_fc.get("as_of_candle"))
