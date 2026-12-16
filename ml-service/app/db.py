from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from urllib.parse import unquote, urlparse

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, Engine

from app.config import get_settings

ML_MIGRATION_LOCK_KEY = 710_420_002
_engine: Engine | None = None


def _sqlalchemy_url(raw_url: str) -> URL:
    """Safely parses postgres URLs even when the password contains unescaped special characters like '@'."""
    parsed = urlparse(raw_url)
    return URL.create(
        drivername="postgresql+psycopg",
        username=unquote(parsed.username) if parsed.username else None,
        password=unquote(parsed.password) if parsed.password else None,
        host=parsed.hostname,
        port=parsed.port or 5432,
        database=(parsed.path or "/postgres").lstrip("/"),
    )


def get_engine() -> Engine | None:
    global _engine
    if _engine is not None:
        return _engine
    settings = get_settings()
    if not settings.DATABASE_URL:
        return None
    _engine = create_engine(
        _sqlalchemy_url(settings.DATABASE_URL),
        pool_pre_ping=True,
        pool_size=4,
        max_overflow=2,
        connect_args={"connect_timeout": 8},
    )
    return _engine


def run_ml_migrations(migrations_dir: Path | None = None) -> dict[str, Any]:
    engine = get_engine()
    if engine is None:
        return {"applied": [], "already_applied": [], "total": 0}

    mig_dir = migrations_dir or (Path(__file__).resolve().parent.parent / "migrations" / "ml")
    sql_files = sorted(mig_dir.glob("*.sql")) if mig_dir.exists() else []

    applied: list[str] = []
    already_applied: list[str] = []

    with engine.connect() as conn:
        conn.execute(text("SELECT pg_advisory_lock(:k)"), {"k": ML_MIGRATION_LOCK_KEY})
        try:
            conn.execute(
                text(
                    """
                    CREATE TABLE IF NOT EXISTS schema_migrations_ml (
                      version text PRIMARY KEY,
                      applied_at timestamptz NOT NULL DEFAULT now()
                    );
                    ALTER TABLE schema_migrations_ml ENABLE ROW LEVEL SECURITY;
                    """
                )
            )
            conn.commit()

            existing = {
                row[0]
                for row in conn.execute(text("SELECT version FROM schema_migrations_ml")).fetchall()
            }
            for sql_file in sql_files:
                ver = sql_file.stem
                if ver in existing:
                    already_applied.append(ver)
                    continue
                sql_text = sql_file.read_text(encoding="utf-8")
                conn.execute(text(sql_text))
                conn.execute(
                    text("INSERT INTO schema_migrations_ml (version) VALUES (:v)"),
                    {"v": ver},
                )
                conn.commit()
                applied.append(ver)
        finally:
            conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": ML_MIGRATION_LOCK_KEY})
            conn.commit()

    return {"applied": applied, "already_applied": already_applied, "total": len(sql_files)}


def check_db_health() -> dict[str, Any]:
    engine = get_engine()
    if engine is None:
        return {"status": "NOT_CONFIGURED", "latency_ms": None, "candles_15m": 0, "candles_1d": 0}

    t0 = time.perf_counter()
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            rows = conn.execute(
                text(
                    """
                    SELECT timeframe, COUNT(*)::int AS cnt,
                           MIN(timestamp) AS earliest, MAX(timestamp) AS latest
                    FROM market_candles
                    WHERE symbol = 'XAU/USD'
                    GROUP BY timeframe
                    """
                )
            ).mappings().all()
        latency = round((time.perf_counter() - t0) * 1000, 2)
        stats = {r["timeframe"]: r for r in rows}
        c15 = stats.get("15min")
        c1d = stats.get("1d")
        return {
            "status": "OK",
            "latency_ms": latency,
            "candles_15m": c15["cnt"] if c15 else 0,
            "latest_15m": c15["latest"].isoformat().replace("+00:00", "Z") if c15 and c15["latest"] else None,
            "candles_1d": c1d["cnt"] if c1d else 0,
            "latest_1d": c1d["latest"].isoformat().replace("+00:00", "Z") if c1d and c1d["latest"] else None,
        }
    except Exception as exc:
        return {"status": "UNAVAILABLE", "latency_ms": None, "error": str(exc)}
