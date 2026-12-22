from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

from app.config import ARTIFACT_DIR, get_settings
from app.data.candles import load_candles
from app.data.fundamentals import load_fundamentals
from app.ml.macro_swing_engine import evaluate_gbpjpy_decision, load_bundle, predict_prob
from app.ml.swing_features import build_core_gbpjpy_dataset

app = FastAPI(title="AURUM FX — Ground-Up GBP/JPY Macro-Swing ML Service", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

CHAMPION_MANIFEST = ARTIFACT_DIR / "macro_champion_manifest.json"
BACKTEST_SUMMARY = ARTIFACT_DIR / "macro_backtest_summary.json"
_loaded: dict[str, Any] = {}


def _load_champion() -> dict[str, Any] | None:
    if not CHAMPION_MANIFEST.exists():
        return None
    meta = json.loads(CHAMPION_MANIFEST.read_text(encoding="utf-8"))
    ver = meta.get("metrics", {}).get("version", "v1")
    if _loaded.get("version") != ver:
        _loaded.clear()
        _loaded["version"] = ver
        _loaded["bundle"] = load_bundle(CHAMPION_MANIFEST)
    return _loaded


def _ema_dir(df) -> Literal["BULLISH", "BEARISH", "NEUTRAL"]:
    if df is None or len(df) < 55:
        return "NEUTRAL"
    c = df["close"].astype(float)
    return "BULLISH" if float(c.ewm(span=20, adjust=False).mean().iloc[-1]) >= float(c.ewm(span=50, adjust=False).mean().iloc[-1]) else "BEARISH"


def run_live_inference(*, refresh_candles: bool = False) -> dict[str, Any]:
    s = get_settings()
    champ = _load_champion()
    if champ is None:
        return {"symbol": "GBP/JPY", "model_status": "NOT_TRAINED", "decision": "NO_TRADE"}

    df_15m = load_candles("15min", limit=300, refresh_live=refresh_candles)
    df_1h = load_candles("1h", limit=300, refresh_live=refresh_candles)
    df_4h = load_candles("4h", limit=300, refresh_live=refresh_candles)
    df_1d_raw = load_candles("1d", limit=1500, refresh_live=refresh_candles)

    df_1d, X_1d = build_core_gbpjpy_dataset(df_1d_raw, load_fundamentals())
    bundle = champ["bundle"]
    cfg = bundle["config"]

    probs = predict_prob(bundle, X_1d)
    ref_price = float(df_15m["close"].iloc[-1])
    atr_1d = float(df_1d["atr_14"].iloc[-1]) if df_1d["atr_14"].notna().iloc[-1] else 1.50

    out = evaluate_gbpjpy_decision(
        probs=probs,
        latest_features=X_1d.iloc[-1],
        ref_price=ref_price,
        atr_1d=atr_1d,
        h4_direction=_ema_dir(df_4h),
        d1_direction=_ema_dir(df_1d),
        h1_direction=_ema_dir(df_1h),
        m15_direction=_ema_dir(df_15m),
        cfg=cfg,
    )

    ref_ts = df_15m.index[-1]
    mins = ref_ts.hour * 60 + ref_ts.minute
    if out["decision"] in ("BUY", "SELL") and s.SKIP_NY_ROLLOVER_UTC and (21 * 60 + 45) <= mins < (23 * 60 + 15):
        out["decision"], out["trade_setup"] = "NO_TRADE", None
        out["rejection_codes"].append("REJECTED_NY_ROLLOVER_HALT")

    out["reference_price"] = round(ref_price, 3)
    out["id"] = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"gbpjpy-macro-{ref_ts.isoformat()}"))
    out["reference_candle_ts"] = ref_ts.isoformat().replace("+00:00", "Z")
    out["regime"] = f"MACRO_{cfg.horizon_days}D_{cfg.model_mode.upper()}"
    out["model_status"] = "TRAINED"
    out["version"] = champ["version"]
    return out


@app.get("/v1/health")
def health():
    champ = _load_champion()
    return {"ok": True, "service": "gbpjpy-ml-service", "symbol": "GBP/JPY", "trained": champ is not None, "version": champ["version"] if champ else None}


@app.get("/v1/predictions/latest")
def latest_prediction(refresh: bool = Query(default=False)):
    return {"ok": True, "data": run_live_inference(refresh_candles=refresh)}


@app.get("/v1/candles")
def get_candles(timeframe: Literal["15min", "1h", "4h", "1d"] = Query(default="15min"), limit: int = Query(default=250, ge=10, le=1000)):
    df = load_candles(timeframe, limit=limit)
    ema9 = df["close"].astype(float).ewm(span=9, adjust=False).mean()
    items = []
    for ts, r in df.iterrows():
        e9 = ema9.loc[ts]
        items.append({
            "time": int(ts.timestamp()),
            "timestamp": ts.isoformat().replace("+00:00", "Z"),
            "open": round(float(r["open"]), 3),
            "high": round(float(r["high"]), 3),
            "low": round(float(r["low"]), 3),
            "close": round(float(r["close"]), 3),
            "volume": float(r["volume"]),
            "ema9": round(float(e9), 3) if np.isfinite(e9) else None,
        })
    return {"ok": True, "data": items}


@app.get("/v1/backtest/summary")
def backtest_summary():
    if not BACKTEST_SUMMARY.exists():
        return {"ok": False, "error": "Run `python -m app.ml.workbench backtest` first."}
    return {"ok": True, "data": json.loads(BACKTEST_SUMMARY.read_text(encoding="utf-8"))}


@app.get("/v1/workbench/status")
def workbench_status():
    if not CHAMPION_MANIFEST.exists():
        return {"ok": False, "error": "No champion trained yet."}
    return {"ok": True, "data": json.loads(CHAMPION_MANIFEST.read_text(encoding="utf-8"))}
