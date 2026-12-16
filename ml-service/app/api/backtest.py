from __future__ import annotations

import json
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import text

from app.db import get_engine
from app.envelope import error_response, ok_response
from app.ml.backtest import run_historical_backtest
from app.ml.opportunity_audit import run_ablation_and_opportunity_audit
from app.security import require_service_token

router = APIRouter(prefix="/v1/backtest", tags=["backtest"], dependencies=[Depends(require_service_token)])


@router.post("/run")
def run_backtest_endpoint(
    horizon: Literal["15min", "1h"] = Query(default="15min"),
    days: int = Query(default=30, ge=7, le=180),
    min_directional_prob: float = Query(default=0.60, ge=0.50, le=0.90),
    min_expected_move_usd: float = Query(default=2.50, ge=0.0, le=50.0),
    initial_balance_usd: float = Query(default=10_000.0, ge=100.0, le=10_000_000.0),
    risk_per_trade_pct: float = Query(default=3.0, ge=0.25, le=10.0),
):
    try:
        res = run_historical_backtest(
            horizon=horizon,
            days=days,
            min_directional_prob=min_directional_prob,
            min_expected_move_usd=min_expected_move_usd,
            initial_balance_usd=initial_balance_usd,
            risk_per_trade_pct=risk_per_trade_pct,
            persist=True,
        )
        return ok_response(res, as_of=res["metrics"]["window_end"])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=error_response("VALIDATION_ERROR", str(exc))) from exc


@router.get("/history")
def list_backtests(limit: int = Query(default=15, ge=1, le=50)):
    engine = get_engine()
    if engine is None:
        return ok_response({"runs": []}, data_status="UNAVAILABLE")

    with engine.connect() as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                text(
                    """
                    SELECT id, horizon, days, min_directional_prob, min_expected_move_usd,
                           initial_balance_usd, risk_per_trade_pct, model_version, spread_is_assumed,
                           metrics, baselines, regime_breakdown, equity_curve, trades_sample, created_at
                    FROM ml_backtests
                    ORDER BY created_at DESC
                    LIMIT :lim
                    """
                ),
                {"lim": limit},
            ).mappings().all()
        ]
    for r in rows:
        r["id"] = str(r["id"])
        if r.get("created_at") is not None:
            r["created_at"] = r["created_at"].isoformat().replace("+00:00", "Z")
        for k in ("metrics", "baselines", "regime_breakdown", "equity_curve", "trades_sample"):
            if isinstance(r.get(k), str):
                r[k] = json.loads(r[k])
    return ok_response({"runs": rows})


@router.get("/opportunity-audit")
def opportunity_audit_endpoint(
    days: int = Query(default=180, ge=30, le=180),
    min_directional_prob: float = Query(default=0.56, ge=0.50, le=0.80),
    include_h4: bool = Query(default=False),
    skip_low_volatility: bool = Query(default=False),
    breakeven_at_1r: bool = Query(default=False),
):
    """Read-only Phase 4/5 Historical Opportunity, Calibration & MAE/MFE audit."""
    res = run_ablation_and_opportunity_audit(
        days=days,
        include_h4_features=include_h4,
        decision_kwargs={
            "min_hourly_directional_prob": min_directional_prob,
            "skip_low_volatility": skip_low_volatility,
        },
        breakeven_at_1r=breakeven_at_1r,
    )
    return ok_response(res)
