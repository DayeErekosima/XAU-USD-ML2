from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import Body, FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

from app.config import ARTIFACT_DIR, get_settings
from app.data.candles import load_candles
from app.data.fundamentals import load_fundamentals
from app.data.macro_intraday import get_live_eurusd_macro
from app.db import list_predictions, save_prediction
from app.indicators.engine import compute_indicators
from app.ml.analytics_and_backtest import (
    compute_prediction_diagnostics,
    compute_technical_analytics,
    run_interactive_backtest,
)
from app.ml.macro_swing_engine import (
    evaluate_5gate_decision,
    load_macro_bundle,
    predict_macro_prob,
)
from app.ml.swing_features import build_core_eurusd_dataset

app = FastAPI(title="AURUM FX — Ground-Up EUR/USD Macro-Swing ML Service", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

CHAMPION_MANIFEST = ARTIFACT_DIR / "macro_champion_manifest.json"
BACKTEST_SUMMARY = ARTIFACT_DIR / "macro_backtest_summary.json"
_loaded: dict[str, Any] = {}


def _load_macro_champion() -> dict[str, Any] | None:
    if not CHAMPION_MANIFEST.exists():
        return None
    meta = json.loads(CHAMPION_MANIFEST.read_text(encoding="utf-8"))
    ver = meta.get("metrics", {}).get("version", "v1")
    if _loaded.get("version") != ver:
        _loaded.clear()
        _loaded["version"] = ver
        _loaded["bundle"] = load_macro_bundle(CHAMPION_MANIFEST)
    return _loaded


def _ema_dir(df) -> Literal["BULLISH", "BEARISH", "NEUTRAL"]:
    if df is None or len(df) < 55:
        return "NEUTRAL"
    c = df["close"].astype(float)
    e20 = float(c.ewm(span=20, adjust=False).mean().iloc[-1])
    e50 = float(c.ewm(span=50, adjust=False).mean().iloc[-1])
    return "BULLISH" if e20 >= e50 else "BEARISH"


def run_live_inference(*, refresh_candles: bool = False) -> dict[str, Any]:
    s = get_settings()
    champ = _load_macro_champion()
    if champ is None:
        return {"symbol": "EUR/USD", "model_status": "NOT_TRAINED", "decision": "NO_TRADE"}

    df_15m = load_candles("15min", limit=300, refresh_live=refresh_candles)
    df_1h = load_candles("1h", limit=300, refresh_live=refresh_candles)
    df_4h = load_candles("4h", limit=300, refresh_live=refresh_candles)
    df_1d_raw = load_candles("1d", limit=1500, refresh_live=refresh_candles)
    if df_15m.empty or df_1d_raw.empty:
        return {"symbol": "EUR/USD", "model_status": "UNAVAILABLE", "decision": "NO_TRADE"}

    fund = load_fundamentals()
    df_1d, X_1d = build_core_eurusd_dataset(df_1d_raw, fund)
    bundle = champ["bundle"]
    cfg = bundle["config"]

    probs = predict_macro_prob(bundle, X_1d)
    ref_price = float(df_15m["close"].iloc[-1])
    atr_1d = float(df_1d["atr_14"].iloc[-1]) if df_1d["atr_14"].notna().iloc[-1] else 0.0065

    m15_dir = _ema_dir(df_15m)
    h1_dir = _ema_dir(df_1h)
    h4_dir = _ema_dir(df_4h)
    d1_dir = _ema_dir(df_1d)

    out = evaluate_5gate_decision(
        probs=probs,
        latest_features=X_1d.iloc[-1],
        ref_price=ref_price,
        atr_1d=atr_1d,
        h4_direction=h4_dir,
        d1_direction=d1_dir,
        h1_direction=h1_dir,
        m15_direction=m15_dir,
        cfg=cfg,
    )

    # NY rollover halt guard (21:45–23:15 UTC)
    ref_ts = df_15m.index[-1]
    mins = ref_ts.hour * 60 + ref_ts.minute
    if out["decision"] in ("BUY", "SELL") and s.SKIP_NY_ROLLOVER_UTC and (21 * 60 + 45) <= mins < (23 * 60 + 15):
        out["decision"] = "NO_TRADE"
        out["trade_setup"] = None
        out["rejection_codes"].append("REJECTED_NY_ROLLOVER_HALT")

    ind_15m = compute_indicators(df_15m)
    out["symbol"] = "EUR/USD"
    out["reference_price"] = round(ref_price, 5)
    out["confidence_score"] = out["directional_prob_pct"]
    out["expected_move_price"] = round(out["expected_move_pips"] * 0.0001, 5)
    out["id"] = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"eurusd-macro-{ref_ts.isoformat()}"))
    out["reference_candle_ts"] = ref_ts.isoformat().replace("+00:00", "Z")
    out["target_candle_ts"] = (ref_ts + (df_1d.index[-1] - df_1d.index[-2]) * cfg.horizon_days).isoformat().replace("+00:00", "Z")
    out["regime"] = f"MACRO_{cfg.horizon_days}D_{cfg.model_mode.upper()}"
    out["model_status"] = "TRAINED"
    out["version"] = champ["version"]
    out["ema_9_15m"] = round(float(ind_15m["ema_9"].iloc[-1]), 5) if ind_15m["ema_9"].notna().iloc[-1] else None
    save_prediction(out)
    return out


@app.get("/v1/health")
def health():
    champ = _load_macro_champion()
    return {
        "ok": True,
        "service": "eurusd-ml-service",
        "symbol": "EUR/USD",
        "architecture": "Ground-Up Macro-Swing (TCN-GRU + 5-Gate Fundamental/MTF Stack)",
        "trained": champ is not None,
        "version": champ["version"] if champ else None,
        "as_of": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }


@app.get("/v1/predictions/latest")
def latest_prediction(refresh: bool = Query(default=False)):
    return {"ok": True, "data": run_live_inference(refresh_candles=refresh)}


@app.post("/v1/predictions/run")
def trigger_prediction():
    return {"ok": True, "data": run_live_inference(refresh_candles=True)}


@app.get("/v1/predictions/history")
def prediction_history(limit: int = Query(default=50, ge=1, le=200)):
    return {"ok": True, "data": {"predictions": list_predictions(limit=limit)}}


@app.get("/v1/candles")
def get_candles(timeframe: Literal["15min", "1h", "4h", "1d"] = Query(default="15min"), limit: int = Query(default=250, ge=10, le=1000)):
    df = load_candles(timeframe, limit=limit)
    ind = compute_indicators(df)
    items = []
    for ts, r in df.iterrows():
        e9 = ind["ema_9"].loc[ts]
        items.append({
            "time": int(ts.timestamp()),
            "timestamp": ts.isoformat().replace("+00:00", "Z"),
            "open": round(float(r["open"]), 5),
            "high": round(float(r["high"]), 5),
            "low": round(float(r["low"]), 5),
            "close": round(float(r["close"]), 5),
            "volume": float(r["volume"]),
            "ema9": round(float(e9), 5) if np.isfinite(e9) else None,
        })
    return {"ok": True, "data": items}


@app.get("/v1/macro/live")
def live_macro():
    return {"ok": True, "data": get_live_eurusd_macro()}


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


@app.get("/v1/diagnostics/predictions")
def diagnostics_predictions(
    model: Literal["tcn_gru", "hybrid", "tabular"] = Query(default="tcn_gru"),
    conf: float = Query(default=0.55, ge=0.50, le=0.70),
    start_date: str = Query(default="2021-01-01"),
    end_date: str = Query(default="2026-12-31"),
):
    return {"ok": True, "data": compute_prediction_diagnostics(model_mode=model, conf_thresh=conf, start_date=start_date, end_date=end_date)}


@app.get("/v1/analytics/technicals")
def analytics_technicals():
    return {"ok": True, "data": compute_technical_analytics()}


@app.post("/v1/backtest/run")
def backtest_run(payload: dict[str, Any] = Body(default_factory=dict)):
    return {"ok": True, "data": run_interactive_backtest(payload)}


_acclaimed_replay_cache: dict[str, Any] | None = None


@app.get("/v1/acclaimed/replay")
def acclaimed_replay(
    start_date: str = Query(default="2025-01-01"),
    end_date: str = Query(default="2026-12-19"),
    spread_pips: float = Query(default=1.2, ge=0.0, le=5.0),
    slippage_pips: float = Query(default=0.3, ge=0.0, le=3.0),
    risk_pct: float = Query(default=1.0, ge=0.1, le=5.0),
    latency_bars: int = Query(default=0, ge=0, le=2),
    rebuild: bool = Query(default=False),
):
    global _acclaimed_replay_cache
    from app.backtest_engine.event_engine import ExecutionConfig, RiskConfig, run_event_driven_backtest
    from app.backtest_engine.model_registry import BACKTEST_DIR, ORIGINAL_DIR

    is_default = (
        start_date == "2025-01-01"
        and end_date == "2026-12-19"
        and spread_pips == 1.2
        and slippage_pips == 0.3
        and risk_pct == 1.0
        and latency_bars == 0
    )
    if is_default and _acclaimed_replay_cache is not None and not rebuild:
        return {"ok": True, "data": _acclaimed_replay_cache}

    sim = run_event_driven_backtest(
        model_id="acclaimed_backtest",
        start_date=start_date,
        end_date=end_date,
        exec_cfg=ExecutionConfig(spread_pips=spread_pips, slippage_pips=slippage_pips, latency_bars=latency_bars),
        risk_cfg=RiskConfig(risk_pct_per_trade=risk_pct),
        include_full_frames=True,
    )
    orig_meta = json.loads((ORIGINAL_DIR / "manifest.json").read_text(encoding="utf-8"))
    bt_meta = json.loads((BACKTEST_DIR / "manifest.json").read_text(encoding="utf-8"))
    sim["model_comparison"] = {
        "acclaimed_original": {
            "version": orig_meta["metrics"]["version"],
            "sha256_tcn": orig_meta["sha256"]["tcn_gru_macro.pt"][:16],
            "sha256_tab": orig_meta["sha256"]["tabular_macro.pkl"][:16],
            "trainable_params": 22689,
            "features": len(orig_meta["feature_names"]),
            "config_matches": orig_meta["config"] == bt_meta["config"],
            "weights_independent": orig_meta["sha256"]["tcn_gru_macro.pt"] != bt_meta["sha256"]["tcn_gru_macro.pt"],
        },
        "acclaimed_backtest": {
            "version": bt_meta["metrics"]["version"],
            "train_range": f"{bt_meta['metrics']['train_start']} -> {bt_meta['metrics']['train_end']}",
            "val_range": f"{bt_meta['metrics']['val_start']} -> {bt_meta['metrics']['val_end']} (last target {bt_meta['metrics']['last_label_completion_date']})",
            "sha256_tcn": bt_meta["sha256"]["tcn_gru_macro.pt"][:16],
            "sha256_tab": bt_meta["sha256"]["tabular_macro.pkl"][:16],
            "trainable_params": bt_meta["architecture_signature"]["trainable_params"],
            "features": len(bt_meta["feature_names"]),
        },
    }
    if is_default:
        _acclaimed_replay_cache = sim
    return {"ok": True, "data": sim}
