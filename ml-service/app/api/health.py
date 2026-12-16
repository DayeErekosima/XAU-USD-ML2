from __future__ import annotations

from fastapi import APIRouter

from app.config import get_settings
from app.db import check_db_health
from app.envelope import ok_response
from app.ml.registry import registry_cache

router = APIRouter(prefix="/v1", tags=["health"])


@router.get("/health")
def get_health():
    settings = get_settings()
    db_info = check_db_health()
    cache = registry_cache.status_summary()
    model_status = "TRAINED" if cache["horizons"] else "NOT_TRAINED"
    return ok_response(
        {
            "service": "ml-service",
            "version": settings.APP_VERSION,
            "env": settings.ENV,
            "db": db_info,
            "model_status": model_status,
            "loaded_horizons": list(cache["horizons"].keys()),
        },
        data_status="DELAYED" if db_info.get("status") == "OK" else "UNAVAILABLE",
        as_of=db_info.get("latest_15m"),
    )
