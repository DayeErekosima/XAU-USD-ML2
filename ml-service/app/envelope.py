from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

SYMBOL = "XAU/USD"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def ok_response(
    data: Any,
    *,
    data_status: str = "DELAYED",
    source: str = "ml-service",
    as_of: str | None = None,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    now = utc_now_iso()
    return {
        "ok": True,
        "data": data,
        "meta": {
            "symbol": SYMBOL,
            "data_status": data_status,
            "source": source,
            "as_of": as_of or now,
            "generated_at": now,
            "notes": notes or [],
        },
    }


def error_response(
    code: str,
    message: str,
    *,
    retryable: bool = False,
    data_status: str = "UNAVAILABLE",
    source: str = "ml-service",
    notes: list[str] | None = None,
) -> dict[str, Any]:
    now = utc_now_iso()
    return {
        "ok": False,
        "error": {
            "code": code,
            "message": message,
            "retryable": retryable,
        },
        "meta": {
            "symbol": SYMBOL,
            "data_status": data_status,
            "source": source,
            "as_of": now,
            "generated_at": now,
            "notes": notes or [],
        },
    }
