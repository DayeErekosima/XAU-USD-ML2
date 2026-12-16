from __future__ import annotations

import argparse
import json
import threading
import uuid
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import text

from app.data.candles import load_candles
from app.db import get_engine, run_ml_migrations
from app.ml.registry import registry_cache
from app.train import train_horizon

NY_TZ = ZoneInfo("America/New_York")
_retrain_lock = threading.Lock()
_retrain_running = False


def is_retrain_running() -> bool:
    return _retrain_running


def _get_champion_log_loss(horizon: str) -> float | None:
    engine = get_engine()
    if engine is None:
        return None
    with engine.connect() as conn:
        row = conn.execute(
            text(
                """
                SELECT oos_metrics
                FROM ml_ensembles
                WHERE horizon = :h AND is_champion = true
                ORDER BY created_at DESC
                LIMIT 1
                """
            ),
            {"h": horizon},
        ).mappings().first()
    if not row or not row.get("oos_metrics"):
        return None
    m = row["oos_metrics"] if isinstance(row["oos_metrics"], dict) else json.loads(row["oos_metrics"])
    ll = m.get("log_loss")
    return float(ll) if ll is not None else None


def run_challenger_retrain(
    *,
    horizons: list[str] | None = None,
    trigger_source: str = "manual",
    tolerance_log_loss: float = 0.002,
    run_id: str | None = None,
) -> dict[str, Any]:
    """
    Daily Challenger Retrainer (Step 16):
    1. Trains fresh Option A challenger models for the requested horizons on latest Supabase candles.
    2. Compares challenger OOS log_loss against the current live Champion (promotion gate).
    3. Promotes only if challenger log_loss <= champion_log_loss + tolerance (or no champion exists).
    4. Hot-reloads the in-memory ModelRegistryCache with zero downtime.
    5. Audits the full run in `ml_retrain_runs`.
    """
    global _retrain_running
    if not _retrain_lock.acquire(blocking=False):
        return {"status": "ALREADY_RUNNING", "message": "A retraining job is already in progress."}

    _retrain_running = True
    horizons_list = horizons or ["1d", "1h"]
    horizons_csv = ",".join(horizons_list)
    run_id = run_id or str(uuid.uuid4())
    engine = get_engine()

    if engine is not None:
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO ml_retrain_runs (id, trigger_source, horizons, status)
                    VALUES (:id, :src, :h, 'RUNNING')
                    ON CONFLICT (id) DO NOTHING
                    """
                ),
                {"id": run_id, "src": trigger_source, "h": horizons_csv},
            )

    try:
        run_ml_migrations()
        version_tag = datetime.now(timezone.utc).strftime("v%Y%m%d_%H%M")
        df_1d = load_candles("1d")

        per_horizon: dict[str, Any] = {}
        any_promoted = False

        for h in horizons_list:
            champ_ll = _get_champion_log_loss(h)
            summary = train_horizon(h, df_1d=df_1d, version_tag=version_tag, promote=False)  # type: ignore[arg-type]
            cand_ll = float(summary["ensemble_oos"]["log_loss"])

            should_promote = champ_ll is None or cand_ll <= (champ_ll + tolerance_log_loss)
            if should_promote and engine is not None:
                ens_id = summary["ensemble_id"]
                with engine.begin() as conn:
                    conn.execute(
                        text("UPDATE ml_ensembles SET is_champion = false WHERE horizon = :h"),
                        {"h": h},
                    )
                    conn.execute(
                        text("UPDATE ml_ensembles SET is_champion = true WHERE id = :id"),
                        {"id": ens_id},
                    )
                    for m_id in summary.get("member_model_ids", []):
                        m_key = conn.execute(
                            text("SELECT model_key FROM ml_models WHERE id = :id"), {"id": m_id}
                        ).scalar()
                        if m_key:
                            conn.execute(
                                text("UPDATE ml_models SET is_champion = false WHERE horizon = :h AND model_key = :k"),
                                {"h": h, "k": m_key},
                            )
                            conn.execute(
                                text("UPDATE ml_models SET is_champion = true WHERE id = :id"),
                                {"id": m_id},
                            )
                any_promoted = True

            per_horizon[h] = {
                "version": version_tag,
                "champion_log_loss": round(champ_ll, 4) if champ_ll is not None else None,
                "challenger_log_loss": round(cand_ll, 4),
                "challenger_dir_acc": summary["ensemble_oos"]["directional_accuracy"],
                "challenger_mae_usd": summary["ensemble_oos"]["mae_usd"],
                "promoted": should_promote,
            }

        reload_res = registry_cache.reload_from_db() if any_promoted else registry_cache.status_summary()
        final_status = "PROMOTED" if any_promoted else "KEPT_CHAMPION"
        payload = {
            "run_id": run_id,
            "status": final_status,
            "version": version_tag,
            "horizons": per_horizon,
            "reload": reload_res,
        }

        if engine is not None:
            with engine.begin() as conn:
                conn.execute(
                    text(
                        """
                        UPDATE ml_retrain_runs
                        SET status = :st, completed_at = NOW(), summary = CAST(:s AS jsonb)
                        WHERE id = :id
                        """
                    ),
                    {"id": run_id, "st": final_status, "s": json.dumps(payload)},
                )
        return payload

    except Exception as exc:
        if engine is not None:
            with engine.begin() as conn:
                conn.execute(
                    text(
                        """
                        UPDATE ml_retrain_runs
                        SET status = 'FAILED', completed_at = NOW(), error_message = :err
                        WHERE id = :id
                        """
                    ),
                    {"id": run_id, "err": str(exc)[:1000]},
                )
        raise
    finally:
        _retrain_running = False
        _retrain_lock.release()


def next_ny_retrain_iso() -> str:
    """Compute the next scheduled 17:05 America/New_York weekday (Mon-Fri) retrain timestamp."""
    now_ny = datetime.now(NY_TZ)
    candidate = now_ny.replace(hour=17, minute=5, second=0, microsecond=0)
    if candidate <= now_ny:
        from datetime import timedelta
        candidate += timedelta(days=1)
    while candidate.weekday() >= 5:  # Sat/Sun
        from datetime import timedelta
        candidate += timedelta(days=1)
    return candidate.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def main() -> None:
    parser = argparse.ArgumentParser(description="AURUM Daily Challenger Retrainer (17:05 NY)")
    parser.add_argument("--horizons", default="1d,1h,15min")
    parser.add_argument("--source", default="daily_cron_1705_ny")
    args = parser.parse_args()
    h_list = [x.strip() for x in args.horizons.split(",") if x.strip()]
    res = run_challenger_retrain(horizons=h_list, trigger_source=args.source)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
