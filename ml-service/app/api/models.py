from __future__ import annotations

from typing import Any, Literal

import numpy as np
from fastapi import APIRouter, Depends, Query
from sqlalchemy import text

from app.config import ML_ROOT, get_settings
from app.data.candles import load_candles
from app.data.events import check_event_risk_window
from app.data.macro_intraday import evaluate_intraday_macro_confirmation, get_live_intraday_macro_snapshot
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
from app.structure.sniper_triggers import evaluate_15m_sniper_triggers, evaluate_trend_continuation_ema9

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

        # Strictly causal 4H EMA 20/50 trend direction for MTF alignment gate
        h4_dir: str | None = None
        try:
            df_4h = load_candles("4h", limit=100)
            if not df_4h.empty and len(df_4h) >= 50:
                ind_4h, _ = compute_indicators(df_4h, timeframe="4h", assumed_spread_usd=settings.ASSUMED_SPREAD_USD)
                e20 = float(ind_4h["ema_20"].iloc[-1])
                e50 = float(ind_4h["ema_50"].iloc[-1])
                a4 = float(ind_4h["atr_14"].iloc[-1]) if ind_4h["atr_14"].notna().iloc[-1] else 20.0
                diff_atr = (e20 - e50) / max(a4, 1.0)
                h4_dir = "BULLISH" if diff_atr > 0.10 else ("BEARISH" if diff_atr < -0.10 else "NEUTRAL")
        except Exception:
            h4_dir = None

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
            min_expected_move_usd=settings.MIN_EXPECTED_MOVE_USD,
            max_target_distance_usd=settings.MAX_TARGET_DISTANCE_USD,
            h1_reference_price=float(hourly_forecast.get("reference_price") or ref_price),
            m15_bar_minute=int(df.index[-1].minute),
            live_spread_usd=live_spread,
            slippage_usd=settings.ASSUMED_SLIPPAGE_USD,
            skip_sideways=settings.SKIP_SIDEWAYS,
            skip_low_volatility=settings.SKIP_LOW_VOLATILITY,
            sideways_risk_multiplier=settings.SIDEWAYS_RISK_MULTIPLIER,
            skip_mtf_countertrend=settings.SKIP_MTF_COUNTERTREND,
            h4_direction=h4_dir,
        )

        # Path 2 — Trend-Continuation Mode (validated on 180d & 30d zero-lookahead):
        # When 4H + 15m Regime are both TRENDING in the same direction and 1H ML is not opposing,
        # allow a 15m EMA-9 Pullback continuation entry at 0.5× risk (1.8R TP).
        h_dis = float(hourly_forecast.get("disagreement") or 0.0)
        if (
            out.get("decision") == "NO_TRADE"
            and not bool(event_risk["in_risk_window"])
            and h_dis <= 0.35
        ):
            trend_dir: Literal["BULLISH", "BEARISH"] | None = None
            if h4_dir == "BULLISH" and reg["primary"] == "TRENDING_BULLISH":
                trend_dir = "BULLISH"
            elif h4_dir == "BEARISH" and reg["primary"] == "TRENDING_BEARISH":
                trend_dir = "BEARISH"

            raw_ml_dir = "BULLISH" if p_up >= p_dn else "BEARISH"
            ml_not_opposing = trend_dir is not None and (
                raw_ml_dir == trend_dir or h_dir_prob < settings.MIN_HOURLY_DIRECTIONAL_PROB
            )
            if trend_dir is not None and ml_not_opposing:
                tc = evaluate_trend_continuation_ema9(df, ind, trend_direction=trend_dir, bar_idx=-1)
                if tc.get("triggered"):
                    atr_15_safe = max(atr_14, 1.5)
                    sl_anc = float(tc["sl_anchor_price"])
                    max_tp_usd = float(settings.MAX_TARGET_DISTANCE_USD) if settings.MAX_TARGET_DISTANCE_USD is not None else None
                    max_sl_usd = min(1.5 * atr_15_safe, round(max_tp_usd / 1.5, 2)) if max_tp_usd is not None else (1.5 * atr_15_safe)
                    sl_dist = max(min(abs(ref_price - sl_anc) + 0.15 * atr_15_safe, max_sl_usd), min(0.7 * atr_15_safe, max_sl_usd))
                    raw_tp_dist = max(1.8 * sl_dist, 1.2 * float(hourly_forecast.get("atr_14") or atr_15_safe * 2.0))
                    tp1_dist = min(raw_tp_dist, max_tp_usd) if max_tp_usd is not None else round(1.8 * sl_dist, 2)
                    tc_side = "BUY" if trend_dir == "BULLISH" else "SELL"
                    tc_sl = round(ref_price - sl_dist if tc_side == "BUY" else ref_price + sl_dist, 2)
                    tc_tp1 = round(ref_price + tp1_dist if tc_side == "BUY" else ref_price - tp1_dist, 2)
                    tc_raw_target = round(ref_price + raw_tp_dist if tc_side == "BUY" else ref_price - raw_tp_dist, 2)
                    if raw_tp_dist >= settings.MIN_EXPECTED_MOVE_USD:
                        tc_tp2 = round(ref_price + 2.5 * sl_dist if tc_side == "BUY" else ref_price - 2.5 * sl_dist, 2)
                        tc_tp3 = round(ref_price + 3.2 * sl_dist if tc_side == "BUY" else ref_price - 3.2 * sl_dist, 2)
                        out["decision"] = tc_side
                        out["direction"] = trend_dir
                        out["predicted_close"] = tc_raw_target
                        out["expected_move_usd"] = round(tc_raw_target - ref_price, 2)
                        out["expected_move_pct"] = round(((tc_raw_target - ref_price) / max(ref_price, 1.0)) * 100.0, 4)
                        out["tier"] = "MODERATE"
                        out["rejection_codes"] = []
                        out["confluence"]["state"] = "TREND_CONTINUATION_4H_15M"
                        out["confluence"]["macro_trend_notice"] = (
                            f"Trend-Continuation: 4H & 15m {trend_dir} → 15m EMA-9 Pullback (0.5× size)"
                        )
                        out["trade_setup"] = {
                            "direction": tc_side,
                            "entry_type": "MARKET",
                            "entry_price": round(ref_price, 2),
                            "stop_loss": tc_sl,
                            "sl_distance_usd": round(sl_dist, 2),
                            "structure_basis": f"{tc['primary_trigger']} · {tc['sl_anchor_label']}",
                            "take_profit_1": tc_tp1,
                            "take_profit_2": tc_tp2,
                            "take_profit_3": tc_tp3,
                            "risk_reward_tp1": 1.8,
                            "risk_reward_tp2": 2.5,
                            "net_rr_tp1": 1.7,
                            "risk_multiplier": 0.5,
                            "mtf_tier": "TREND_CONTINUATION",
                            "trigger_key": "TREND_CONT_EMA9_PULLBACK",
                            "trigger_label": tc["primary_trigger"],
                            "invalidation": [
                                f"15m structure breaks beyond ${tc_sl:.2f} ({tc['sl_anchor_label']})",
                                "4H/15m trend breaks or 2-hour time-stop reached",
                            ],
                        }

        # Global execution safety guards (validated on 180d & 30d zero-lookahead):
        # 1) Active trading window: London Open (07:00 UTC) -> 3h before NY Close (19:00 UTC)
        # 2) 15m EMA-9 Anti-Fight Guard: never SELL when Close > EMA-9; never BUY when Close < EMA-9
        # 3) Live Intraday Synthetic ICE DXY + US 10Y Yield Confirmation (blocks macro headwind traps)
        if out.get("decision") in ("BUY", "SELL"):
            bar_ts = df.index[-1]
            outside_session = not (
                settings.TRADING_SESSION_START_HOUR_UTC <= bar_ts.hour < settings.TRADING_SESSION_END_HOUR_UTC
            )
            ema9_latest = float(ind["ema_9"].iloc[-1]) if "ema_9" in ind and ind["ema_9"].notna().iloc[-1] else None
            fighting_ema9 = bool(
                settings.ENFORCE_15M_EMA9_ANTI_FIGHT
                and ema9_latest is not None
                and (
                    (out["decision"] == "SELL" and ref_price > ema9_latest)
                    or (out["decision"] == "BUY" and ref_price < ema9_latest)
                )
            )
            if outside_session:
                out["decision"] = "NO_TRADE"
                out["tier"] = "NONE"
                out["trade_setup"] = None
                out.setdefault("rejection_codes", []).append("REJECTED_OUTSIDE_TRADING_SESSION")
                out.setdefault("gates", []).append({
                    "name": "active_trading_session",
                    "code": "REJECTED_OUTSIDE_TRADING_SESSION",
                    "passed": False,
                    "value": f"{bar_ts.hour:02d}:{bar_ts.minute:02d} UTC",
                    "threshold": f"{settings.TRADING_SESSION_START_HOUR_UTC:02d}:00–{settings.TRADING_SESSION_END_HOUR_UTC:02d}:00 UTC",
                    "reason": (
                        f"Outside active London–NY window "
                        f"({settings.TRADING_SESSION_START_HOUR_UTC:02d}:00–{settings.TRADING_SESSION_END_HOUR_UTC:02d}:00 UTC); "
                        "off-hours reserved for backtesting & retraining."
                    ),
                })
                out["confluence"]["macro_trend_notice"] = (
                    f"Outside active session ({settings.TRADING_SESSION_START_HOUR_UTC:02d}:00–"
                    f"{settings.TRADING_SESSION_END_HOUR_UTC:02d}:00 UTC)."
                )
            elif fighting_ema9:
                out["decision"] = "NO_TRADE"
                out["tier"] = "NONE"
                out["trade_setup"] = None
                out.setdefault("rejection_codes", []).append("REJECTED_FIGHTING_15M_EMA9")
                out.setdefault("gates", []).append({
                    "name": "anti_fight_15m_ema9",
                    "code": "REJECTED_FIGHTING_15M_EMA9",
                    "passed": False,
                    "value": round(ref_price, 2),
                    "threshold": round(float(ema9_latest), 2),
                    "reason": f"Blocked counter-momentum trade fighting 15m EMA-9 (${ema9_latest:.2f}).",
                })
                out["confluence"]["macro_trend_notice"] = f"Blocked: Fighting live 15m EMA-9 (${ema9_latest:.2f})."
            elif settings.ENABLE_LIVE_DXY_MACRO_FILTER:
                macro_snap = get_live_intraday_macro_snapshot()
                macro_eval = evaluate_intraday_macro_confirmation(
                    side=out["decision"],
                    macro_snapshot=macro_snap,
                )
                out.setdefault("gates", []).append({
                    "name": "intraday_dxy_us10y_macro",
                    "code": "REJECTED_MACRO_HEADWIND",
                    "passed": not macro_eval["blocked"],
                    "value": {
                        "dxy": macro_eval.get("dxy"),
                        "dxy_ret_1h_pct": macro_eval.get("dxy_ret_1h_pct"),
                        "us10y_ret_1h_pct": macro_eval.get("us10y_ret_1h_pct"),
                        "feed_status": macro_eval.get("feed_status"),
                    },
                    "threshold": "No simultaneous DXY & US10Y headwind",
                    "reason": macro_eval["reason"],
                })
                if macro_eval["blocked"]:
                    out["decision"] = "NO_TRADE"
                    out["tier"] = "NONE"
                    out["trade_setup"] = None
                    out.setdefault("rejection_codes", []).append("REJECTED_MACRO_HEADWIND")
                    out["confluence"]["macro_trend_notice"] = macro_eval["reason"]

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


_cached_4h_model: tuple[str, LGBMHorizonModel] | None = None


@router.get("/predictions/4h")
def get_4h_prediction():
    """Live 4H LightGBM Champion prediction (direction, odds %, raw predicted close, 4H ATR target, 80% range)."""
    global _cached_4h_model
    art_dir = ML_ROOT / "artifacts" / "models" / "4h"
    candidates = sorted(art_dir.glob("lgbm_4h_*.pkl"), reverse=True) if art_dir.exists() else []
    if not candidates:
        return ok_response({"horizon": "4h", "model_status": "NOT_TRAINED"})

    art_path = candidates[0]
    if _cached_4h_model is None or _cached_4h_model[0] != str(art_path):
        _cached_4h_model = (str(art_path), LGBMHorizonModel.load(art_path))
    model = _cached_4h_model[1]

    settings = get_settings()
    df_4h = load_candles("4h", limit=320)
    df_1d = load_candles("1d", limit=320)
    if df_4h.empty:
        return ok_response({"horizon": "4h", "model_status": "UNAVAILABLE"})

    X_raw, _ = build_feature_matrix(
        df_4h, horizon="1h", assumed_spread_usd=settings.ASSUMED_SPREAD_USD, df_1d_context=df_1d
    )
    ind, _ = compute_indicators(df_4h, timeframe="4h", assumed_spread_usd=settings.ASSUMED_SPREAD_USD)
    atr_latest = float(ind["atr_14"].iloc[-1]) if ind["atr_14"].notna().iloc[-1] else 20.0
    ref_price = float(df_4h["close"].iloc[-1])
    as_of = df_4h.index[-1].isoformat().replace("+00:00", "Z")

    p_arr, m_arr = model.predict(X_raw[model.feature_names].iloc[[-1]])
    p_dn, p_ne, p_up = float(p_arr[0][0]), float(p_arr[0][1]), float(p_arr[0][2])
    dir_prob = max(p_up, p_dn) / max(p_up + p_dn, 1e-6)
    direction = "NEUTRAL" if dir_prob < 0.54 else ("BULLISH" if p_up >= p_dn else "BEARISH")
    raw_dir = "BULLISH" if p_up >= p_dn else "BEARISH"
    raw_move = float(m_arr[0])
    q80 = round(max(1.3 * atr_latest, 20.0), 2)

    return ok_response(
        {
            "horizon": "4h",
            "model_status": "TRAINED",
            "model": "LightGBM",
            "version": art_path.stem.replace("lgbm_4h_", ""),
            "as_of_4h_candle": as_of,
            "current_4h_close": round(ref_price, 2),
            "direction": direction,
            "raw_direction": raw_dir,
            "directional_odds_pct": round(dir_prob * 100.0, 1),
            "probabilities": {"down": round(p_dn, 4), "neutral": round(p_ne, 4), "up": round(p_up, 4)},
            "raw_regressor_move_usd": round(raw_move, 2),
            "predicted_4h_close_raw": round(ref_price + raw_move, 2),
            "atr_4h_expansion_target": round(ref_price + (1.0 if raw_dir == "BULLISH" else -1.0) * atr_latest, 2),
            "interval_80": {
                "low": round(ref_price + raw_move - q80, 2),
                "high": round(ref_price + raw_move + q80, 2),
            },
        },
        as_of=as_of,
    )
