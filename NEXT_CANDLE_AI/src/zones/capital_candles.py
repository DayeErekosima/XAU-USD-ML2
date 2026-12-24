"""Capital.com REST API v1 Candle Fetcher for Aurum Capital Edition.

Fetches strictly completed UTC mid OHLC candles for all 5 Aurum markets:
  XAU_USD -> GOLD, EUR_USD -> EURUSD, GBP_JPY -> GBPJPY,
  USD_JPY -> USDJPY, NAS100_USD -> US100
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import pandas as pd

CAPITAL_DEMO_BASE = "https://demo-api-capital.backend-capital.com"
CAPITAL_LIVE_BASE = "https://api-capital.backend-capital.com"

OANDA_TO_CAPITAL_EPIC = {
    "XAU_USD": "GOLD",
    "EUR_USD": "EURUSD",
    "GBP_JPY": "GBPJPY",
    "USD_JPY": "USDJPY",
    "NAS100_USD": "US100",
}

OANDA_TO_CAPITAL_RES = {
    "M5": "MINUTE_5",
    "M15": "MINUTE_15",
    "M30": "MINUTE_30",
    "H1": "HOUR",
    "H4": "HOUR_4",
    "D": "DAY",
    "W": "WEEK",
}

_cap_session: dict[str, Any] = {"cst": None, "sec": None, "ts": 0.0}


def _capital_base() -> str:
    env = os.environ.get("CAPITAL_ENV", "demo").strip().lower()
    return CAPITAL_LIVE_BASE if env == "live" else CAPITAL_DEMO_BASE


def has_capital_credentials() -> bool:
    return bool(
        os.environ.get("CAPITAL_API_KEY", "").strip()
        and os.environ.get("CAPITAL_IDENTIFIER", "").strip()
        and os.environ.get("CAPITAL_PASSWORD", "").strip()
    )


def _ensure_capital_session(force: bool = False) -> tuple[str, str]:
    now = time.time()
    if not force and _cap_session["cst"] and _cap_session["sec"] and (now - _cap_session["ts"]) < 420:
        return str(_cap_session["cst"]), str(_cap_session["sec"])

    api_key = os.environ.get("CAPITAL_API_KEY", "").strip()
    identifier = os.environ.get("CAPITAL_IDENTIFIER", "").strip()
    password = os.environ.get("CAPITAL_PASSWORD", "").strip()
    if not (api_key and identifier and password):
        raise RuntimeError(
            "Capital.com credentials missing (CAPITAL_API_KEY, CAPITAL_IDENTIFIER, CAPITAL_PASSWORD)"
        )

    body = json.dumps({
        "identifier": identifier,
        "password": password,
        "encryptedPassword": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{_capital_base()}/api/v1/session",
        data=body,
        method="POST",
        headers={
            "X-CAP-API-KEY": api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        cst = resp.headers.get("CST")
        sec = resp.headers.get("X-SECURITY-TOKEN")
    if not cst or not sec:
        raise RuntimeError("Capital.com /session did not return CST / X-SECURITY-TOKEN headers")
    _cap_session["cst"] = cst
    _cap_session["sec"] = sec
    _cap_session["ts"] = time.time()
    return cst, sec


def fetch_capital_candles(instrument: str, granularity: str, count: int) -> pd.DataFrame:
    """Fetch strictly completed UTC mid OHLC candles from Capital.com REST API v1."""
    epic = OANDA_TO_CAPITAL_EPIC.get(instrument, instrument.replace("_", ""))
    res = OANDA_TO_CAPITAL_RES.get(granularity, "HOUR")
    # Capital.com caps `max` at 1000 bars per request
    max_bars = max(10, min(1000, int(count) + 1))
    api_key = os.environ.get("CAPITAL_API_KEY", "").strip()

    def _do_fetch(force_auth: bool = False) -> dict[str, Any]:
        cst, sec = _ensure_capital_session(force=force_auth)
        url = f"{_capital_base()}/api/v1/prices/{urllib.parse.quote(epic)}?resolution={res}&max={max_bars}"
        req = urllib.request.Request(
            url,
            headers={
                "X-CAP-API-KEY": api_key,
                "CST": cst,
                "X-SECURITY-TOKEN": sec,
                "Accept": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        payload = _do_fetch(force_auth=False)
    except urllib.error.HTTPError as e:
        if e.code == 401:
            payload = _do_fetch(force_auth=True)
        else:
            raise

    prices = payload.get("prices", [])
    rows = []
    for item in prices:
        snap = item.get("snapshotTimeUTC") or item.get("snapshotTime")
        if not snap:
            continue
        o_b, o_a = item.get("openPrice", {}).get("bid"), item.get("openPrice", {}).get("ask")
        h_b, h_a = item.get("highPrice", {}).get("bid"), item.get("highPrice", {}).get("ask")
        l_b, l_a = item.get("lowPrice", {}).get("bid"), item.get("lowPrice", {}).get("ask")
        c_b, c_a = item.get("closePrice", {}).get("bid"), item.get("closePrice", {}).get("ask")
        if None in (o_b, o_a, h_b, h_a, l_b, l_a, c_b, c_a):
            continue
        ts = pd.Timestamp(snap)
        ts = ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")
        rows.append({
            "time": ts,
            "open": (float(o_b) + float(o_a)) / 2.0,
            "high": (float(h_b) + float(h_a)) / 2.0,
            "low": (float(l_b) + float(l_a)) / 2.0,
            "close": (float(c_b) + float(c_a)) / 2.0,
        })

    if len(rows) < 2:
        raise RuntimeError(f"Capital.com returned insufficient candles for {epic} {res}")
    # Drop the very last bar (still forming) so rule evaluation is strictly causal
    df = pd.DataFrame(rows[:-1]).set_index("time").sort_index()
    return df[~df.index.duplicated(keep="last")]
