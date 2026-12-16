from __future__ import annotations

import json
import threading
import uuid
from typing import Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy import text

from app.db import get_engine
from app.envelope import ok_response
from app.ml.registry import registry_cache
from app.retrain import is_retrain_running, next_ny_retrain_iso, run_challenger_retrain
from app.security import require_service_token

router = APIRouter(prefix="/v1/retrain", tags=["retrain"], dependencies=[Depends(require_service_token)])


@router.get("/status")
def retrain_status(limit: int = Query(default=15, ge=1, le=50)):
    engine = get_engine()
    runs: list[dict[str, Any]] = []
    if engine is not None:
        with engine.connect() as conn:
            rows = [
                dict(r)
                for r in conn.execute(
                    text(
                        """
                        SELECT id, trigger_source, horizons, status, started_at, completed_at, summary, error_message
                        FROM ml_retrain_runs
                        ORDER BY started_at DESC
                        LIMIT :lim
                        """
                    ),
                    {"lim": limit},
                ).mappings().all()
            ]
        for r in rows:
            r["id"] = str(r["id"])
            for k in ("started_at", "completed_at"):
                if r.get(k) is not None:
                    r[k] = r[k].isoformat().replace("+00:00", "Z")
            if isinstance(r.get("summary"), str):
                r["summary"] = json.loads(r["summary"])
            runs.append(r)

    return ok_response(
        {
            "running": is_retrain_running(),
            "schedule": {
                "enabled": True,
                "cadence": "Daily Mon–Fri at 17:05 America/New_York (post-rollover)",
                "next_run_utc": next_ny_retrain_iso(),
            },
            "champions": registry_cache.status_summary(),
            "runs": runs,
        }
    )


@router.post("/trigger")
def trigger_retrain(
    horizons: str = Query(default="1d,1h,15min"),
    source: str = Query(default="manual_ui"),
):
    if is_retrain_running():
        return ok_response({"accepted": False, "status": "ALREADY_RUNNING", "message": "Retraining already in progress."})

    h_list = [h.strip() for h in horizons.split(",") if h.strip() in ("1d", "1h", "15min")]
    if not h_list:
        h_list = ["1d", "1h", "15min"]

    run_id = str(uuid.uuid4())
    t = threading.Thread(
        target=run_challenger_retrain,
        kwargs={"horizons": h_list, "trigger_source": source, "run_id": run_id},
        daemon=True,
        name=f"aurum-retrain-{run_id[:8]}",
    )
    t.start()
    return ok_response(
        {
            "accepted": True,
            "run_id": run_id,
            "horizons": h_list,
            "status": "RUNNING",
            "message": f"Challenger retraining started for {', '.join(h_list)}.",
        }
    )
