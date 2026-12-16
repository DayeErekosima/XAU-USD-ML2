from __future__ import annotations

import hmac
from fastapi import Header, HTTPException
from app.config import get_settings
from app.envelope import error_response


def require_service_token(
    x_service_token: str | None = Header(default=None, alias="X-Service-Token"),
) -> None:
    settings = get_settings()
    expected = (settings.SERVICE_TOKEN or "").strip()
    if not expected:
        raise HTTPException(
            status_code=503,
            detail=error_response(
                "NOT_CONFIGURED",
                "ML service SERVICE_TOKEN is not configured.",
                retryable=False,
            ),
        )
    if not x_service_token or not hmac.compare_digest(x_service_token.strip(), expected):
        raise HTTPException(
            status_code=401,
            detail=error_response(
                "UNAUTHORIZED",
                "Missing or invalid X-Service-Token header.",
                retryable=False,
            ),
        )
