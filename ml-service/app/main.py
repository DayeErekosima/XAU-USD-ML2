from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime
from zoneinfo import ZoneInfo

import torch
torch.set_num_threads(1)

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from app.api.analysis import router as analysis_router
from app.api.backtest import router as backtest_router
from app.api.health import router as health_router
from app.api.indicators import router as indicators_router
from app.api.models import router as models_router
from app.api.predictions import router as predictions_router
from app.api.retrain import router as retrain_router
from app.config import get_settings
from app.db import run_ml_migrations
from app.envelope import error_response
from app.ml.registry import registry_cache
from app.retrain import is_retrain_running, run_challenger_retrain

logger = logging.getLogger("aurum.ml")
_NY_TZ = ZoneInfo("America/New_York")


async def _daily_retrain_scheduler_loop() -> None:
    """In-process DST-aware daily challenger retrainer at 17:05 America/New_York (Mon-Fri)."""
    last_triggered_date: str | None = None
    while True:
        try:
            await asyncio.sleep(30)
            now_ny = datetime.now(_NY_TZ)
            today_key = now_ny.strftime("%Y-%m-%d")
            if (
                now_ny.weekday() < 5
                and now_ny.hour == 17
                and now_ny.minute >= 5
                and now_ny.minute < 15
                and last_triggered_date != today_key
                and not is_retrain_running()
            ):
                last_triggered_date = today_key
                logger.info("Triggering scheduled 17:05 NY daily challenger retrain for %s", today_key)
                await asyncio.to_thread(
                    run_challenger_retrain,
                    horizons=["1d", "1h"],
                    trigger_source="daily_schedule_1705_ny",
                )
        except asyncio.CancelledError:
            break
        except Exception as exc:
            logger.error("Daily retrain scheduler error: %s", exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        res = run_ml_migrations()
        logger.info("ML migrations checked: %s", res)
        reload_res = registry_cache.reload_from_db()
        logger.info("ML champion cache loaded: %s", reload_res)
    except Exception as exc:
        logger.error("ML startup check failed: %s", exc)
    sched_task = asyncio.create_task(_daily_retrain_scheduler_loop())
    try:
        yield
    finally:
        sched_task.cancel()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="AURUM ML Service", version=settings.APP_VERSION, lifespan=lifespan)

    @app.exception_handler(HTTPException)
    async def http_exc_handler(_req: Request, exc: HTTPException):
        if isinstance(exc.detail, dict) and "ok" in exc.detail:
            return JSONResponse(status_code=exc.status_code, content=exc.detail)
        return JSONResponse(
            status_code=exc.status_code,
            content=error_response("INTERNAL", str(exc.detail)),
        )

    @app.exception_handler(Exception)
    async def unhandled_exc_handler(_req: Request, exc: Exception):
        logger.exception("Unhandled error in ml-service")
        return JSONResponse(
            status_code=500,
            content=error_response("INTERNAL", "Internal server error in ml-service."),
        )

    app.include_router(health_router)
    app.include_router(indicators_router)
    app.include_router(analysis_router)
    app.include_router(models_router)
    app.include_router(predictions_router)
    app.include_router(backtest_router)
    app.include_router(retrain_router)
    return app


app = create_app()
