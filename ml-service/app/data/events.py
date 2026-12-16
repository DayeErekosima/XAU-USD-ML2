from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from sqlalchemy import text

from app.config import get_settings
from app.db import get_engine

EventFeedStatus = Literal["OK", "STALE", "UNAVAILABLE", "NOT_CONFIGURED"]

# Countries whose high-impact releases directly impact XAU/USD
GOLD_RELEVANT_COUNTRIES = {"US", "USA", "UNITED STATES", "GLOBAL"}


def evaluate_event_risk_from_rows(
    events: list[dict[str, Any]],
    *,
    now_utc: datetime,
    last_fetched_at: datetime | None,
    before_min: int = 30,
    after_min: int = 15,
    stale_hours: int = 24,
    fail_closed: bool = False,
) -> dict[str, Any]:
    """
    Pure, deterministic evaluator for high-impact economic event lockouts.
    Never silently claims protection is active when event feed is unconfigured or stale.
    """
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)

    if last_fetched_at is None:
        return {
            "in_risk_window": bool(fail_closed),
            "feed_status": "NOT_CONFIGURED",
            "blocking_event": None,
            "reason": (
                "Event calendar not configured (fail-closed: blocking trades)."
                if fail_closed
                else "Event calendar feed not configured — event protection INACTIVE."
            ),
        }

    if last_fetched_at.tzinfo is None:
        last_fetched_at = last_fetched_at.replace(tzinfo=timezone.utc)

    age_hours = (now_utc - last_fetched_at).total_seconds() / 3600.0
    is_stale = age_hours > stale_hours

    win_start = now_utc - timedelta(minutes=after_min)
    win_end = now_utc + timedelta(minutes=before_min)

    for ev in events:
        impact = str(ev.get("impact", "")).lower()
        if impact != "high":
            continue
        country = str(ev.get("country", "")).upper().strip()
        if country and country not in GOLD_RELEVANT_COUNTRIES:
            continue
        sched = ev.get("scheduled_at")
        if isinstance(sched, str):
            sched = datetime.fromisoformat(sched.replace("Z", "+00:00"))
        if sched is None:
            continue
        if sched.tzinfo is None:
            sched = sched.replace(tzinfo=timezone.utc)
        if win_start <= sched <= win_end:
            delta_min = round((sched - now_utc).total_seconds() / 60.0, 1)
            return {
                "in_risk_window": True,
                "feed_status": "STALE" if is_stale else "OK",
                "blocking_event": {
                    "event": str(ev.get("event", "High-impact release")),
                    "country": country or "US",
                    "scheduled_at": sched.isoformat().replace("+00:00", "Z"),
                    "minutes_to_event": delta_min,
                },
                "reason": (
                    f"High-impact event lockout: {ev.get('event')} ({country or 'US'}) "
                    f"at {sched.isoformat().replace('+00:00', 'Z')} ({delta_min:+.1f}m)."
                ),
            }

    if is_stale:
        return {
            "in_risk_window": bool(fail_closed),
            "feed_status": "STALE",
            "blocking_event": None,
            "reason": (
                f"Event calendar stale ({age_hours:.1f}h old > {stale_hours}h) — blocking trades (fail-closed)."
                if fail_closed
                else f"Event calendar stale ({age_hours:.1f}h old) — no cached high-impact event in window."
            ),
        }

    return {
        "in_risk_window": False,
        "feed_status": "OK",
        "blocking_event": None,
        "reason": f"No high-impact USD/Gold event within -{after_min}m/+{before_min}m (calendar OK).",
    }


def check_event_risk_window(now_utc: datetime | None = None) -> dict[str, Any]:
    """Reads gateway-owned `economic_events` table read-only to evaluate live event lockout."""
    settings = get_settings()
    now = now_utc or datetime.now(timezone.utc)
    engine = get_engine()
    if engine is None:
        return {
            "in_risk_window": bool(settings.EVENT_RISK_FAIL_CLOSED),
            "feed_status": "UNAVAILABLE",
            "blocking_event": None,
            "reason": "Database unavailable — cannot verify economic event lockout.",
        }

    try:
        win_from = now - timedelta(minutes=settings.EVENT_RISK_AFTER_MIN + 60)
        win_to = now + timedelta(minutes=settings.EVENT_RISK_BEFORE_MIN + 60)
        with engine.connect() as conn:
            last_fetch = conn.execute(text("SELECT MAX(fetched_at) FROM economic_events")).scalar()
            rows = [
                dict(r)
                for r in conn.execute(
                    text(
                        """
                        SELECT country, event, impact, scheduled_at
                        FROM economic_events
                        WHERE impact = 'high' AND scheduled_at >= :f AND scheduled_at <= :t
                        ORDER BY scheduled_at ASC
                        """
                    ),
                    {"f": win_from, "t": win_to},
                ).mappings().all()
            ]
        return evaluate_event_risk_from_rows(
            rows,
            now_utc=now,
            last_fetched_at=last_fetch,
            before_min=settings.EVENT_RISK_BEFORE_MIN,
            after_min=settings.EVENT_RISK_AFTER_MIN,
            stale_hours=settings.EVENT_RISK_STALE_HOURS,
            fail_closed=settings.EVENT_RISK_FAIL_CLOSED,
        )
    except Exception as exc:
        return {
            "in_risk_window": bool(settings.EVENT_RISK_FAIL_CLOSED),
            "feed_status": "UNAVAILABLE",
            "blocking_event": None,
            "reason": f"Event calendar query error ({type(exc).__name__}).",
        }
