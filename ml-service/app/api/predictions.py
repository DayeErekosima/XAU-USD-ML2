from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

import numpy as np
from fastapi import APIRouter, Depends, Query
from sqlalchemy import text

from app.api.models import _infer_single_horizon
from app.data.candles import TIMEFRAME_DELTA, load_candles
from app.db import get_engine
from app.envelope import ok_response
from app.ml.registry import registry_cache
from app.security import require_service_token

router = APIRouter(prefix="/v1/predictions", tags=["predictions"], dependencies=[Depends(require_service_token)])

PIPELINE_VERSION = "two-stage-1h-15m-v3"


def _serialize_row(r: dict[str, Any]) -> dict[str, Any]:
    out = dict(r)
    out["id"] = str(out["id"])
    for ts_col in ("reference_candle_ts", "target_candle_ts", "evaluated_at", "created_at"):
        if out.get(ts_col) is not None and hasattr(out[ts_col], "isoformat"):
            out[ts_col] = out[ts_col].isoformat().replace("+00:00", "Z")
    for num_col in ("reference_price", "predicted_close", "interval_low", "interval_high", "actual_close", "actual_high", "actual_low"):
        if out.get(num_col) is not None:
            out[num_col] = float(out[num_col])
    return out


def _persist_prediction(pred: dict[str, Any]) -> dict[str, Any]:
    engine = get_engine()
    if engine is None or pred.get("model_status") != "TRAINED":
        return pred

    horizon = pred["horizon"]
    ref_ts = datetime.fromisoformat(pred["as_of_candle"].replace("Z", "+00:00"))
    target_ts = ref_ts + TIMEFRAME_DELTA[horizon]
    pred_id = str(uuid.uuid4())

    with engine.begin() as conn:
        existing = conn.execute(
            text(
                """
                SELECT * FROM ml_predictions
                WHERE symbol = 'XAU/USD' AND horizon = :h AND target_candle_ts = :tts AND pipeline_version = :pv
                """
            ),
            {"h": horizon, "tts": target_ts, "pv": PIPELINE_VERSION},
        ).mappings().first()
        if existing:
            row = _serialize_row(dict(existing))
            row["model_status"] = "TRAINED"
            return row

        conn.execute(
            text(
                """
                INSERT INTO ml_predictions (
                  id, symbol, horizon, pipeline_version, reference_candle_ts, target_candle_ts,
                  reference_price, p_up, p_neutral, p_down, direction,
                  predicted_close, interval_low, interval_high, expected_move_usd, expected_move_pct,
                  confidence_score, tier, decision, disagreement, confluence, gates, trade_setup,
                  per_model, regime, ensemble_version, feature_schema_hash, status
                ) VALUES (
                  :id, 'XAU/USD', :h, :pv, :rts, :tts,
                  :ref_p, :pu, :pn, :pd, :dir,
                  :pc, :il, :ih, :em, :ep,
                  :conf, :tier, :dec, :dis, CAST(:conf_j AS jsonb), CAST(:gates AS jsonb), CAST(:ts AS jsonb),
                  CAST(:pm AS jsonb), CAST(:reg AS jsonb), :ev, :fsh, 'PENDING'
                )
                ON CONFLICT (symbol, horizon, target_candle_ts, pipeline_version) DO NOTHING
                """
            ),
            {
                "id": pred_id,
                "h": horizon,
                "pv": PIPELINE_VERSION,
                "rts": ref_ts,
                "tts": target_ts,
                "ref_p": pred["reference_price"],
                "pu": pred["probabilities"]["up"],
                "pn": pred["probabilities"]["neutral"],
                "pd": pred["probabilities"]["down"],
                "dir": pred["direction"],
                "pc": pred["predicted_close"],
                "il": pred["interval_80"]["low"],
                "ih": pred["interval_80"]["high"],
                "em": pred["expected_move_usd"],
                "ep": pred["expected_move_pct"],
                "conf": pred["confidence_score"],
                "tier": pred["tier"],
                "dec": pred["decision"],
                "dis": pred["disagreement"],
                "conf_j": json.dumps(pred["confluence"]),
                "gates": json.dumps(pred["gates"]),
                "ts": json.dumps(pred["trade_setup"]) if pred.get("trade_setup") else "null",
                "pm": json.dumps(pred.get("per_model", {})),
                "reg": json.dumps(pred.get("regime", {})),
                "ev": pred.get("ensemble_version", "unknown"),
                "fsh": pred.get("feature_schema_hash", "unknown"),
            },
        )
        saved = conn.execute(
            text("SELECT * FROM ml_predictions WHERE symbol='XAU/USD' AND horizon=:h AND target_candle_ts=:tts AND pipeline_version=:pv"),
            {"h": horizon, "tts": target_ts, "pv": PIPELINE_VERSION},
        ).mappings().first()
        row = _serialize_row(dict(saved)) if saved else pred
        row["model_status"] = "TRAINED"
        return row


def compute_evaluation_window(
    *,
    horizon: str,
    pipeline_version: str,
    reference_candle_ts: datetime,
    target_candle_ts: datetime,
) -> tuple[str, datetime]:
    """
    Step 1.4: Pure horizon resolution for prediction evaluation.
    - Standalone '1h' forecasts evaluate against the completed 1h candle at `target_candle_ts` (ref + 1h).
    - Two-Stage '15min' execution signals carry a 1H expansion target, so they MUST NOT be graded
      after 15 minutes; they evaluate against the 15min bar closing 1 full hour after entry
      (bar opening at `reference_candle_ts + 45min`, whose close is `reference_candle_ts + 60min`).
    - Legacy standalone '15min' forecasts evaluate at `target_candle_ts` on `15min`.
    """
    if horizon == "1h":
        return "1h", target_candle_ts
    if pipeline_version.startswith("two-stage"):
        # Reference bar [t, t+15m] -> 1h forward window ends at t+75m -> bar opening at t+60m
        return "15min", reference_candle_ts + timedelta(minutes=60)
    return "15min", target_candle_ts


@router.post("/evaluate")
def evaluate_pending_predictions():
    """Automatically matures PENDING predictions strictly on their true evaluation horizon."""
    engine = get_engine()
    if engine is None:
        return ok_response({"evaluated": 0, "voided": 0})

    with engine.connect() as conn:
        pending = conn.execute(
            text("SELECT * FROM ml_predictions WHERE status = 'PENDING' ORDER BY target_candle_ts ASC LIMIT 200")
        ).mappings().all()

    if not pending:
        return ok_response({"evaluated": 0, "voided": 0})

    df_15m = load_candles("15min", limit=400)
    df_1h = load_candles("1h", limit=150)
    now_utc = datetime.now(timezone.utc)
    evaluated = 0
    voided = 0

    with engine.begin() as conn:
        for row in pending:
            hz = str(row["horizon"])
            pv = str(row.get("pipeline_version") or "")
            rts = row["reference_candle_ts"]
            tts = row["target_candle_ts"]
            eval_tf, eval_ts = compute_evaluation_window(
                horizon=hz,
                pipeline_version=pv,
                reference_candle_ts=rts,
                target_candle_ts=tts,
            )
            df_ref = df_15m if eval_tf == "15min" else df_1h
            ts_key = eval_ts if eval_ts in df_ref.index else None

            if ts_key is not None:
                bar = df_ref.loc[ts_key]
                act_close = float(bar["close"])
                act_high = float(bar["high"])
                act_low = float(bar["low"])
                ref_p = float(row["reference_price"])
                move = act_close - ref_p
                act_dir = "BULLISH" if move > 0.30 else ("BEARISH" if move < -0.30 else "NEUTRAL")
                pred_dir = str(row["direction"])
                if pred_dir == "NEUTRAL":
                    outcome = "NEUTRAL_PREDICTION"
                elif pred_dir == act_dir:
                    outcome = "CORRECT"
                else:
                    outcome = "INCORRECT"
                abs_err = round(abs(float(row["predicted_close"]) - act_close), 4)
                res = conn.execute(
                    text(
                        """
                        UPDATE ml_predictions
                        SET status = 'MATURED', actual_close = :ac, actual_high = :ah, actual_low = :al,
                            actual_direction = :ad, outcome = :oc, abs_error_usd = :ae, evaluated_at = now()
                        WHERE id = :id AND status = 'PENDING'
                        """
                    ),
                    {"ac": act_close, "ah": act_high, "al": act_low, "ad": act_dir, "oc": outcome, "ae": abs_err, "id": row["id"]},
                )
                if res.rowcount:
                    evaluated += 1
            elif now_utc - eval_ts > timedelta(hours=4):
                res = conn.execute(
                    text("UPDATE ml_predictions SET status = 'VOID', outcome = 'VOID', evaluated_at = now() WHERE id = :id AND status = 'PENDING'"),
                    {"id": row["id"]},
                )
                if res.rowcount:
                    voided += 1

    return ok_response({"evaluated": evaluated, "voided": voided})


@router.post("/run")
def run_predictions(horizon: Literal["15min", "1h", "both"] = Query(default="both")):
    """Idempotently evaluates matured predictions and generates/persists the latest 1H and/or 15m forecast."""
    if not registry_cache.status_summary()["horizons"]:
        registry_cache.reload_from_db()

    evaluate_pending_predictions()
    df_1d = load_candles("1d", limit=320)
    daily_fc = _infer_single_horizon("1d", df_1d=df_1d)

    out: dict[str, Any] = {"daily_bias": daily_fc.get("direction", "NEUTRAL")}
    hourly_fc = _infer_single_horizon("1h", df_1d=df_1d, daily_forecast=daily_fc)
    if horizon in ("1h", "both"):
        out["1h"] = _persist_prediction(hourly_fc)
    if horizon in ("15min", "both"):
        m15_fc = _infer_single_horizon("15min", df_1d=df_1d, hourly_forecast=hourly_fc, daily_forecast=daily_fc)
        out["15min"] = _persist_prediction(m15_fc)

    return ok_response(out)


@router.get("/latest")
def get_latest_predictions(horizon: Literal["15min", "1h", "both"] = Query(default="both")):
    """Returns latest stored predictions (auto-runs once if none exists for latest closed candle)."""
    engine = get_engine()
    if engine is None:
        return ok_response({"15min": None, "1h": None}, data_status="UNAVAILABLE")

    if not registry_cache.status_summary()["horizons"]:
        registry_cache.reload_from_db()

    horizons = ["15min", "1h"] if horizon == "both" else [horizon]
    result: dict[str, Any] = {}
    with engine.connect() as conn:
        for h in horizons:
            row = conn.execute(
                text("SELECT * FROM ml_predictions WHERE symbol='XAU/USD' AND horizon=:h ORDER BY target_candle_ts DESC LIMIT 1"),
                {"h": h},
            ).mappings().first()
            if row:
                d = _serialize_row(dict(row))
                d["model_status"] = "TRAINED"
                result[h] = d
            else:
                result[h] = None

    # If no persisted prediction yet for requested horizon, generate & persist one right now
    if any(result.get(h) is None for h in horizons) and registry_cache.status_summary()["horizons"]:
        run_res = run_predictions(horizon=horizon)
        for h in horizons:
            if h in run_res["data"]:
                result[h] = run_res["data"][h]

    return ok_response(result if horizon == "both" else result[horizon])


@router.get("/history")
def get_prediction_history(
    horizon: Literal["15min", "1h"] = Query(default="15min"),
    limit: int = Query(default=50, ge=1, le=500),
):
    engine = get_engine()
    if engine is None:
        return ok_response({"horizon": horizon, "predictions": []}, data_status="UNAVAILABLE")
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT * FROM ml_predictions WHERE symbol='XAU/USD' AND horizon=:h ORDER BY target_candle_ts DESC LIMIT :lim"),
            {"h": horizon, "lim": limit},
        ).mappings().all()
    return ok_response({"horizon": horizon, "predictions": [_serialize_row(dict(r)) for r in rows]})


@router.get("/stats")
def get_prediction_stats(
    horizon: Literal["15min", "1h"] = Query(default="15min"),
    window: Literal["24h", "7d", "30d"] = Query(default="7d"),
):
    engine = get_engine()
    if engine is None:
        return ok_response({"horizon": horizon, "window": window, "matured_count": 0}, data_status="UNAVAILABLE")

    hours_map = {"24h": 24, "7d": 168, "30d": 720}
    since = datetime.now(timezone.utc) - timedelta(hours=hours_map[window])
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT outcome, abs_error_usd
                FROM ml_predictions
                WHERE symbol='XAU/USD' AND horizon=:h AND status='MATURED' AND created_at >= :since
                """
            ),
            {"h": horizon, "since": since},
        ).mappings().all()

    correct = sum(1 for r in rows if r["outcome"] == "CORRECT")
    incorrect = sum(1 for r in rows if r["outcome"] == "INCORRECT")
    neutral = sum(1 for r in rows if r["outcome"] == "NEUTRAL_PREDICTION")
    dir_total = correct + incorrect
    errs = [float(r["abs_error_usd"]) for r in rows if r["abs_error_usd"] is not None]

    return ok_response(
        {
            "horizon": horizon,
            "window": window,
            "matured_count": len(rows),
            "correct": correct,
            "incorrect": incorrect,
            "neutral": neutral,
            "directional_accuracy": round(correct / dir_total, 4) if dir_total > 0 else None,
            "mae_usd": round(float(np.mean(errs)), 4) if errs else None,
            "sufficient_sample": dir_total >= 30,
        }
    )
