from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from app.config import DATA_DIR

DB_PATH = DATA_DIR / "eurusd_state.sqlite"


def _conn() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(DB_PATH))
    con.row_factory = sqlite3.Row
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id TEXT PRIMARY KEY,
            reference_candle_ts TEXT NOT NULL,
            target_candle_ts TEXT NOT NULL,
            reference_price REAL NOT NULL,
            predicted_close REAL NOT NULL,
            direction TEXT NOT NULL,
            decision TEXT NOT NULL,
            confidence_score REAL NOT NULL,
            payload_json TEXT NOT NULL,
            created_at TEXT DEFAULT (datetime('now'))
        )
        """
    )
    con.commit()
    return con


def save_prediction(pred: dict[str, Any]) -> None:
    with _conn() as con:
        con.execute(
            """
            INSERT OR REPLACE INTO predictions
            (id, reference_candle_ts, target_candle_ts, reference_price, predicted_close, direction, decision, confidence_score, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(pred["id"]),
                str(pred["reference_candle_ts"]),
                str(pred["target_candle_ts"]),
                float(pred["reference_price"]),
                float(pred["predicted_close"]),
                str(pred["direction"]),
                str(pred["decision"]),
                float(pred["confidence_score"]),
                json.dumps(pred),
            ),
        )
        con.commit()


def list_predictions(limit: int = 50) -> list[dict[str, Any]]:
    with _conn() as con:
        rows = con.execute(
            "SELECT payload_json FROM predictions ORDER BY reference_candle_ts DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [json.loads(r["payload_json"]) for r in rows]
