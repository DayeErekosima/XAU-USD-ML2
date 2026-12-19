"""
Live Intraday Macro Confirmation tailored specifically for EUR/USD:
  1. Broad USD ex-EUR Basket (live 15m OANDA Practice: USD_JPY, GBP_USD, USD_CAD, USD_SEK, USD_CHF)
     — avoids circularity since EUR_USD is 57.6% of ICE DXY!
  2. Live 15m US 10-Year Treasury Yield (^TNX via Yahoo Finance, with USD_JPY fallback).

Blocks retail traps:
  - Blocks EUR/USD BUY when BOTH USD-ex-EUR is surging (>= +0.12% 1H & above EMA-9) AND US10Y yield is rising.
  - Blocks EUR/USD SELL when BOTH USD-ex-EUR is dropping (<= -0.12% 1H & below EMA-9) AND US10Y yield is falling.
"""

from __future__ import annotations

import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

import numpy as np
import pandas as pd

from app.config import resolve_oanda_credentials

OANDA_PRACTICE_BASE = "https://api-fxpractice.oanda.com/v3"
# Normalized weights for USD ex-EUR (sum of abs weights = 1.0)
USD_EX_EUR_WEIGHTS: dict[str, float] = {
    "USD_JPY": 0.321,
    "GBP_USD": -0.281,
    "USD_CAD": 0.215,
    "USD_SEK": 0.099,
    "USD_CHF": 0.084,
}

_cache: tuple[float, dict[str, Any]] | None = None
_TTL_SEC = 120.0


def compute_usd_ex_eur_index(pair_closes: dict[str, pd.Series]) -> pd.Series:
    df = pd.DataFrame(pair_closes).dropna()
    if df.empty or any(sym not in df.columns for sym in USD_EX_EUR_WEIGHTS):
        return pd.Series(dtype=float)
    idx = pd.Series(100.0, index=df.index, dtype=float)
    for sym, w in USD_EX_EUR_WEIGHTS.items():
        base = float(df[sym].iloc[0])
        if base > 0:
            idx = idx * np.power(df[sym].astype(float) / base, w)
    return idx


def _fetch_oanda_15m(sym: str, token: str, count: int = 32) -> tuple[str, pd.Series]:
    url = f"{OANDA_PRACTICE_BASE}/instruments/{sym}/candles?granularity=M15&count={count}&price=M"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=6) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    ts, cl = [], []
    for c in data.get("candles", []):
        if c.get("complete") and "c" in c.get("mid", {}):
            ts.append(pd.Timestamp(c["time"]))
            cl.append(float(c["mid"]["c"]))
    return sym, pd.Series(cl, index=ts, dtype=float)


def _fetch_us10y() -> tuple[float | None, float | None, str]:
    url = "https://query1.finance.yahoo.com/v8/finance/chart/%5ETNX?interval=15m&range=2d"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        res = (data.get("chart", {}).get("result") or [None])[0]
        closes = [x for x in (res.get("indicators", {}).get("quote", [{}])[0].get("close") or []) if x is not None] if res else []
        if len(closes) < 5:
            return None, None, "UNAVAILABLE"
        latest, prev = float(closes[-1]), float(closes[-5])
        return round(latest, 3), round(((latest - prev) / max(abs(prev), 1e-6)) * 100.0, 3), "YAHOO_TNX"
    except Exception:
        return None, None, "UNAVAILABLE"


def get_live_eurusd_macro(*, force_refresh: bool = False) -> dict[str, Any]:
    global _cache
    now = time.time()
    if not force_refresh and _cache is not None and (now - _cache[0]) < _TTL_SEC:
        return _cache[1]

    token, _ = resolve_oanda_credentials()
    if not token:
        snap = {"available": False, "feed_status": "NOT_CONFIGURED"}
        _cache = (now, snap)
        return snap

    try:
        pairs: dict[str, pd.Series] = {}
        with ThreadPoolExecutor(max_workers=5) as pool:
            for f in [pool.submit(_fetch_oanda_15m, s, token, 32) for s in USD_EX_EUR_WEIGHTS]:
                sym, ser = f.result()
                pairs[sym] = ser
        usd_idx = compute_usd_ex_eur_index(pairs)
        if len(usd_idx) < 10:
            snap = {"available": False, "feed_status": "UNAVAILABLE"}
            _cache = (now, snap)
            return snap

        latest = float(usd_idx.iloc[-1])
        prev_1h = float(usd_idx.iloc[-5])
        ret_1h = ((latest - prev_1h) / max(prev_1h, 1e-6)) * 100.0
        ema9 = float(usd_idx.ewm(span=9, adjust=False).mean().iloc[-1])
        tnx, tnx_ret, tnx_src = _fetch_us10y()
        if tnx_ret is None and len(pairs["USD_JPY"]) >= 5:
            uj = pairs["USD_JPY"]
            tnx_ret = round(((float(uj.iloc[-1]) - float(uj.iloc[-5])) / max(float(uj.iloc[-5]), 1e-6)) * 100.0, 3)
            tnx_src = "USDJPY_PROXY"

        snap = {
            "available": True,
            "feed_status": "LIVE",
            "as_of": usd_idx.index[-1].isoformat().replace("+00:00", "Z"),
            "usd_ex_eur": round(latest, 3),
            "usd_ret_1h_pct": round(ret_1h, 3),
            "usd_above_ema9": bool(latest > ema9),
            "us10y_yield": tnx,
            "us10y_ret_1h_pct": tnx_ret,
            "us10y_source": tnx_src,
        }
        _cache = (now, snap)
        return snap
    except Exception:
        snap = {"available": False, "feed_status": "UNAVAILABLE"}
        _cache = (now, snap)
        return snap


def evaluate_eurusd_macro_gate(
    *,
    side: Literal["BUY", "SELL"],
    macro_snapshot: dict[str, Any],
    usd_threshold_pct: float = 0.12,
) -> dict[str, Any]:
    if not macro_snapshot or not macro_snapshot.get("available"):
        return {"blocked": False, "tailwind": False, "feed_status": "UNAVAILABLE", "reason": "Macro feed unavailable (fail-open)."}

    u_ret = float(macro_snapshot.get("usd_ret_1h_pct", 0.0))
    u_above = bool(macro_snapshot.get("usd_above_ema9", False))
    y_ret = float(macro_snapshot.get("us10y_ret_1h_pct") or 0.0)

    if side == "BUY":
        blocked = (u_ret >= usd_threshold_pct) and u_above and (y_ret > 0.0)
        tailwind = (u_ret <= -0.05) and (not u_above) and (y_ret < 0.0)
    else:
        blocked = (u_ret <= -usd_threshold_pct) and (not u_above) and (y_ret < 0.0)
        tailwind = (u_ret >= 0.05) and u_above and (y_ret > 0.0)

    return {
        "blocked": blocked,
        "tailwind": tailwind,
        "feed_status": "LIVE",
        "usd_ret_1h_pct": u_ret,
        "us10y_ret_1h_pct": y_ret,
        "reason": (
            f"REJECTED_MACRO_HEADWIND: EUR/USD {side} opposed by USD-ex-EUR ({u_ret:+.2f}%) & US10Y ({y_ret:+.2f}%)."
            if blocked
            else f"Macro clear (USD-ex-EUR {u_ret:+.2f}%, US10Y {y_ret:+.2f}%)."
        ),
    }
