from __future__ import annotations

import json
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Any

from sqlalchemy import text

from app.config import ML_ROOT, get_settings
from app.db import get_engine
from app.ml.lgbm_model import LGBMHorizonModel
from app.ml.tcn_gru_model import TcnGruHorizonModel


@dataclass
class LoadedHorizonEnsemble:
    horizon: str
    ensemble_id: str
    version: str
    feature_schema_hash: str
    conformal_q80_usd: float
    weights: dict[str, float]
    models: dict[str, LGBMHorizonModel | TcnGruHorizonModel]
    oos_metrics: dict[str, Any]


class ModelRegistryCache:
    """Thread-safe in-memory Champion cache supporting zero-downtime POST /v1/models/reload."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._loaded: dict[str, LoadedHorizonEnsemble] = {}
        self._last_reload: str | None = None

    def get(self, horizon: str) -> LoadedHorizonEnsemble | None:
        with self._lock:
            return self._loaded.get(horizon)

    def status_summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "last_reload": self._last_reload,
                "horizons": {
                    h: {
                        "status": "TRAINED",
                        "version": ens.version,
                        "members": list(ens.models.keys()),
                        "weights": ens.weights,
                        "feature_schema_hash": ens.feature_schema_hash,
                        "conformal_q80_usd": ens.conformal_q80_usd,
                    }
                    for h, ens in self._loaded.items()
                },
            }

    def reload_from_db(self) -> dict[str, Any]:
        engine = get_engine()
        if engine is None:
            return {"reloaded": [], "errors": ["DATABASE_URL not configured"]}

        reloaded: list[str] = []
        errors: list[str] = []
        next_loaded: dict[str, LoadedHorizonEnsemble] = {}

        with engine.connect() as conn:
            ens_rows = conn.execute(
                text(
                    """
                    SELECT id, horizon, version, members, conformal_q80_usd, feature_schema_hash, oos_metrics
                    FROM ml_ensembles
                    WHERE is_champion = true
                    ORDER BY created_at DESC
                    """
                )
            ).mappings().all()

            model_rows = conn.execute(
                text(
                    """
                    SELECT id, horizon, model_key, version, status, feature_schema_hash, artifact_uri, artifact_sha256
                    FROM ml_models
                    WHERE is_champion = true AND status = 'TRAINED'
                    """
                )
            ).mappings().all()

        models_by_id = {str(r["id"]): r for r in model_rows}

        for ens in ens_rows:
            horizon = str(ens["horizon"])
            if horizon in next_loaded:
                continue
            members_list = ens["members"] if isinstance(ens["members"], list) else json.loads(ens["members"])
            loaded_members: dict[str, LGBMHorizonModel | TcnGruHorizonModel] = {}
            weights: dict[str, float] = {}
            for m in members_list:
                mid = str(m["model_id"])
                mkey = str(m["model_key"])
                mrow = models_by_id.get(mid)
                if not mrow:
                    errors.append(f"{horizon}/{mkey}: model row {mid} not found or not champion")
                    continue
                raw_uri = str(mrow["artifact_uri"])
                uri = Path(raw_uri)
                if not uri.is_absolute():
                    uri = ML_ROOT / uri
                expected_sha: str | None = str(mrow["artifact_sha256"])
                if not uri.exists():
                    # Cross-OS fallback (e.g. Windows C:\... path opened on macOS or vice-versa)
                    fname = PureWindowsPath(raw_uri).name if "\\" in raw_uri else uri.name
                    local_dir = ML_ROOT / "artifacts" / "models" / horizon
                    candidate = local_dir / fname
                    if candidate.exists():
                        uri = candidate
                    else:
                        ext = ".pkl" if mkey == "lgbm" else ".pt"
                        locals_sorted = sorted(local_dir.glob(f"{mkey}_*{ext}"), reverse=True)
                        if locals_sorted:
                            uri = locals_sorted[0]
                            expected_sha = None
                if not uri.exists():
                    errors.append(f"{horizon}/{mkey}: artifact missing at {uri}")
                    continue
                try:
                    if mkey == "lgbm":
                        loaded_members[mkey] = LGBMHorizonModel.load(uri, expected_sha256=expected_sha)
                    elif mkey == "tcn_gru":
                        loaded_members[mkey] = TcnGruHorizonModel.load(uri, expected_sha256=expected_sha)
                    weights[mkey] = float(m["weight"])
                except Exception as exc:
                    errors.append(f"{horizon}/{mkey}: load failed ({exc})")

            if loaded_members:
                w_sum = sum(weights.values()) or 1.0
                weights = {k: v / w_sum for k, v in weights.items()}
                next_loaded[horizon] = LoadedHorizonEnsemble(
                    horizon=horizon,
                    ensemble_id=str(ens["id"]),
                    version=str(ens["version"]),
                    feature_schema_hash=str(ens["feature_schema_hash"]),
                    conformal_q80_usd=float(ens["conformal_q80_usd"]),
                    weights=weights,
                    models=loaded_members,
                    oos_metrics=ens["oos_metrics"] if isinstance(ens["oos_metrics"], dict) else json.loads(ens["oos_metrics"]),
                )
                reloaded.append(horizon)

        with self._lock:
            self._loaded = next_loaded
            self._last_reload = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

        return {"reloaded": reloaded, "errors": errors, "last_reload": self._last_reload}


registry_cache = ModelRegistryCache()


def register_model_and_promote(
    *,
    horizon: str,
    model_key: str,
    version: str,
    feature_schema_hash: str,
    train_start: datetime,
    train_end: datetime,
    val_start: datetime,
    val_end: datetime,
    oos_metrics: dict[str, Any],
    baseline_comparison: dict[str, Any],
    feature_importance: list[dict[str, Any]] | None,
    artifact_uri: str,
    artifact_sha256: str,
    promote: bool = True,
) -> str:
    engine = get_engine()
    assert engine is not None
    model_id = str(uuid.uuid4())
    with engine.begin() as conn:
        if promote:
            conn.execute(
                text("UPDATE ml_models SET is_champion = false WHERE horizon = :h AND model_key = :k"),
                {"h": horizon, "k": model_key},
            )
        conn.execute(
            text(
                """
                INSERT INTO ml_models (
                  id, horizon, model_key, version, status, feature_schema_hash,
                  train_start, train_end, val_start, val_end, oos_metrics,
                  baseline_comparison, feature_importance, artifact_uri, artifact_sha256, is_champion
                ) VALUES (
                  :id, :h, :k, :v, 'TRAINED', :fsh,
                  :ts, :te, :vs, :ve, CAST(:oos AS jsonb),
                  CAST(:bc AS jsonb), CAST(:fi AS jsonb), :uri, :sha, :champ
                )
                """
            ),
            {
                "id": model_id,
                "h": horizon,
                "k": model_key,
                "v": version,
                "fsh": feature_schema_hash,
                "ts": train_start,
                "te": train_end,
                "vs": val_start,
                "ve": val_end,
                "oos": json.dumps(oos_metrics),
                "bc": json.dumps(baseline_comparison),
                "fi": json.dumps(feature_importance) if feature_importance is not None else "null",
                "uri": artifact_uri,
                "sha": artifact_sha256,
                "champ": promote,
            },
        )
    return model_id


def register_ensemble_and_promote(
    *,
    horizon: str,
    version: str,
    method: str,
    members: list[dict[str, Any]],
    conformal_q80_usd: float,
    feature_schema_hash: str,
    oos_metrics: dict[str, Any],
    promote: bool = True,
) -> str:
    engine = get_engine()
    assert engine is not None
    ens_id = str(uuid.uuid4())
    with engine.begin() as conn:
        if promote:
            conn.execute(
                text("UPDATE ml_ensembles SET is_champion = false WHERE horizon = :h"),
                {"h": horizon},
            )
        conn.execute(
            text(
                """
                INSERT INTO ml_ensembles (
                  id, horizon, version, method, members, conformal_q80_usd,
                  feature_schema_hash, oos_metrics, is_champion
                ) VALUES (
                  :id, :h, :v, :m, CAST(:mem AS jsonb), :q80, :fsh, CAST(:oos AS jsonb), :champ
                )
                """
            ),
            {
                "id": ens_id,
                "h": horizon,
                "v": version,
                "m": method,
                "mem": json.dumps(members),
                "q80": conformal_q80_usd,
                "fsh": feature_schema_hash,
                "oos": json.dumps(oos_metrics),
                "champ": promote,
            },
        )
    return ens_id


def get_artifact_dir() -> Path:
    settings = get_settings()
    base = Path(settings.MODEL_ARTIFACT_URI)
    if not base.is_absolute():
        base = ML_ROOT / base
    base.mkdir(parents=True, exist_ok=True)
    return base
