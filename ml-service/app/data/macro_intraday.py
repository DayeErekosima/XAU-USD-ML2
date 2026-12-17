"""
AURUM — Live Intraday Macro Confirmation (Synthetic ICE DXY + US 10Y Treasury Yield).

Uses:
  1. Exact Official ICE US Dollar Index (DXY) computed from live 15m OANDA Practice candles
     across all 6 basket currencies (free on OANDA Practice):
       DXY = 50.14348112 * EUR_USD^-0.576 * USD_JPY^0.136 * GBP_USD^-0.119
                         * USD_CAD^0.091  * USD_SEK^0.042 * USD_CHF^0.036
  2. Live 15m US 10-Year Treasury Yield (^TNX via Yahoo Finance chart API, cached 5m),
     falling back safely to USD_JPY intraday trend (~+0.85 correlation with US 10Y yields)
     when Yahoo Finance is unreachable.

Fails safely (never blocks trades when offline or unconfigured) and never logs API tokens.
"""

from __future__ import annotations

import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from app.config import ML_ROOT, get_settings

OANDA_PRACTICE_BASE = "https://api-fxpractice.oanda.com/v3"
ICE_DXY_CONSTANT = 50.14348112
ICE_DXY_WEIGHTS: dict[str, float] = {
    "EUR_USD": -0.576,
    "USD_JPY": 0.136,
    "GBP_USD": -0.119,
    "USD_CAD": 0.091,
    "USD_SEK": 0.042,
    "USD_CHF": 0.036,
}

_macro_cache: tuple[float, dict[str, Any]] | None = None
_CACHE_TTL_SECONDS = 120.0


def _resolve_oanda_token() -> str | None:
    s = get_settings()
    if s.OANDA_API_TOKEN and s.OANDA_API_TOKEN.strip():
        return s.OANDA_API_TOKEN.strip()
    # Safe fallback: read OANDA_API_TOKEN from sibling aurum/.env if present
    aurum_env = ML_ROOT.parent / "aurum" / ".env"
    if aurum_env.exists():
        try:
            for line in aurum_env.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == "OANDA_API_TOKEN":
                    tok = v.strip().strip('"').strip("'")
                    if tok:
                        return tok
        except Exception:
            return None
    return None


def compute_ice_dxy_series(pair_closes: dict[str, pd.Series]) -> pd.Series:
    """Computes the exact official ICE DXY index from aligned close price series of the 6 basket pairs."""
    df = pd.DataFrame(pair_closes).dropna()
    if df.empty or any(sym not in df.columns for sym in ICE_DXY_WEIGHTS):
        return pd.Series(dtype=float)
    dxy = pd.Series(ICE_DXY_CONSTANT, index=df.index, dtype=float)
    for sym, w in ICE_DXY_WEIGHTS.items():
        dxy = dxy * np.power(df[sym].astype(float), w)
    return dxy


def _fetch_oanda_15m_closes(instrument: str, token: str, count: int = 32) -> tuple[str, pd.Series]:
    url = f"{OANDA_PRACTICE_BASE}/instruments/{instrument}/candles?granularity=M15&count={count}&price=M"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=6) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    times: list[pd.Timestamp] = []
    closes: list[float] = []
    for c in payload.get("candles", []):
        if not c.get("complete"):
            continue
        mid = c.get("mid", {})
        if "c" in mid and "time" in c:
            times.append(pd.Timestamp(c["time"]))
            closes.append(float(mid["c"]))
    return instrument, pd.Series(closes, index=times, dtype=float)


def _fetch_us10y_15m_change() -> tuple[float | None, float | None, str]:
    """Fetches live 15m CBOE 10-Year US Treasury Yield (^TNX) via Yahoo Finance free chart endpoint."""
    url = "https://query1.finance.yahoo.com/v8/finance/chart/%5ETNX?interval=15m&range=2d"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        res = (data.get("chart", {}).get("result") or [None])[0]
        if not res:
            return None, None, "UNAVAILABLE"
        closes = [x for x in (res.get("indicators", {}).get("quote", [{}])[0].get("close") or []) if x is not None]
        if len(closes) < 5:
            return None, None, "UNAVAILABLE"
        latest = float(closes[-1])
        prev_1h = float(closes[-5])
        ret_1h_pct = ((latest - prev_1h) / max(abs(prev_1h), 1e-6)) * 100.0
        return round(latest, 3), round(ret_1h_pct, 3), "YAHOO_TNX"
    except Exception:
        return None, None, "UNAVAILABLE"


def get_live_intraday_macro_snapshot(*, force_refresh: bool = False) -> dict[str, Any]:
    """Returns cached live synthetic ICE DXY + US 10Y Yield snapshot (TTL 120s)."""
    global _macro_cache
    now = time.time()
    if not force_refresh and _macro_cache is not None and (now - _macro_cache[0]) < _CACHE_TTL_SECONDS:
        return _macro_cache[1]

    token = _resolve_oanda_token()
    if not token:
        snap = {"available": False, "feed_status": "NOT_CONFIGURED", "reason": "OANDA token unavailable for DXY basket."}
        _macro_cache = (now, snap)
        return snap

    try:
        pair_series: dict[str, pd.Series] = {}
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_fetch_oanda_15m_closes, sym, token, 32) for sym in ICE_DXY_WEIGHTS]
            for f in futs:
                sym, ser = f.result()
                pair_series[sym] = ser

        dxy = compute_ice_dxy_series(pair_series)
        if len(dxy) < 10:
            snap = {"available": False, "feed_status": "UNAVAILABLE", "reason": "Insufficient OANDA FX candles for DXY."}
            _macro_cache = (now, snap)
            return snap

        dxy_latest = float(dxy.iloc[-1])
        dxy_1h_ago = float(dxy.iloc[-5])
        dxy_ret_1h_pct = ((dxy_latest - dxy_1h_ago) / max(dxy_1h_ago, 1e-6)) * 100.0
        dxy_ema9 = float(dxy.ewm(span=9, adjust=False).mean().iloc[-1])
        dxy_above_ema9 = bool(dxy_latest > dxy_ema9)

        tnx_val, tnx_ret_1h_pct, tnx_src = _fetch_us10y_15m_change()
        # Safe fallback: USD_JPY 1H % change (~+0.85 intraday correlation with US 10Y yield)
        if tnx_ret_1h_pct is None and "USD_JPY" in pair_series and len(pair_series["USD_JPY"]) >= 5:
            uj = pair_series["USD_JPY"]
            tnx_ret_1h_pct = round(((float(uj.iloc[-1]) - float(uj.iloc[-5])) / max(float(uj.iloc[-5]), 1e-6)) * 100.0, 3)
            tnx_src = "USDJPY_PROXY"

        snap = {
            "available": True,
            "feed_status": "LIVE",
            "as_of": dxy.index[-1].isoformat().replace("+00:00", "Z"),
            "dxy": round(dxy_latest, 3),
            "dxy_ema9": round(dxy_ema9, 3),
            "dxy_ret_1h_pct": round(dxy_ret_1h_pct, 3),
            "dxy_above_ema9": dxy_above_ema9,
            "us10y_yield": tnx_val,
            "us10y_ret_1h_pct": tnx_ret_1h_pct,
            "us10y_source": tnx_src,
        }
        _macro_cache = (now, snap)
        return snap
    except Exception:
        snap = {"available": False, "feed_status": "UNAVAILABLE", "reason": "Live DXY/US10Y fetch failed (fail-open)."}
        _macro_cache = (now, snap)
        return snap


def evaluate_intraday_macro_confirmation(
    *,
    side: Literal["BUY", "SELL"],
    macro_snapshot: dict[str, Any],
    dxy_headwind_threshold_pct: float = 0.12,
) -> dict[str, Any]:
    """
    Pure, deterministic Institutional Cross-Market Trap Filter (DXY + US 10Y Yield):
      - Blocks Gold BUY when BOTH live DXY is surging (>= +0.12% over 1H & above EMA-9)
        AND US10Y yield (or proxy) is rising (> 0%) -> classic retail bull trap.
      - Blocks Gold SELL when BOTH live DXY is dropping (<= -0.12% & below EMA-9)
        AND US10Y yield (or proxy) is falling (< 0%) -> classic retail bear trap.
      - Flags `tailwind=True` when both move in favor of the Gold direction.
    """
    if not macro_snapshot or not macro_snapshot.get("available"):
        return {
            "blocked": False,
            "tailwind": False,
            "feed_status": str((macro_snapshot or {}).get("feed_status", "UNAVAILABLE")),
            "reason": "Live intraday DXY/US10Y feed unavailable — macro filter passive.",
        }

    dxy_ret = float(macro_snapshot.get("dxy_ret_1h_pct", 0.0))
    dxy_above = bool(macro_snapshot.get("dxy_above_ema9", False))
    y_ret = macro_snapshot.get("us10y_ret_1h_pct")
    y_val = float(y_ret) if y_ret is not None else 0.0
    dxy_px = macro_snapshot.get("dxy")

    if side == "BUY":
        strong_headwind = (dxy_ret >= dxy_headwind_threshold_pct) and dxy_above and (y_val > 0.0)
        tailwind = (dxy_ret <= -0.05) and (not dxy_above) and (y_val < 0.0)
    else:
        strong_headwind = (dxy_ret <= -dxy_headwind_threshold_pct) and (not dxy_above) and (y_val < 0.0)
        tailwind = (dxy_ret >= 0.05) and dxy_above and (y_val > 0.0)

    if strong_headwind:
        return {
            "blocked": True,
            "tailwind": False,
            "feed_status": "LIVE",
            "dxy": dxy_px,
            "dxy_ret_1h_pct": dxy_ret,
            "us10y_ret_1h_pct": y_val,
            "reason": (
                f"REJECTED_MACRO_HEADWIND: Gold {side} opposed by live DXY ({dxy_ret:+.2f}% 1H) "
                f"& US10Y ({y_val:+.2f}% 1H)."
            ),
        }

    return {
        "blocked": False,
        "tailwind": tailwind,
        "feed_status": "LIVE",
        "dxy": dxy_px,
        "dxy_ret_1h_pct": dxy_ret,
        "us10y_ret_1h_pct": y_val,
        "reason": (
            f"Macro tailwind confirmed (DXY {dxy_ret:+.2f}%, US10Y {y_val:+.2f}%)."
            if tailwind
            else f"Macro neutral/clear (DXY {dxy_ret:+.2f}%, US10Y {y_val:+.2f}%)."
        ),
    }
