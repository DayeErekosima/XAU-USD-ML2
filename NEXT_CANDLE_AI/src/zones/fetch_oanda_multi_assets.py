"""Fetch & cache historical OANDA Practice candles (2019-06-01 -> present) for multi-asset backtesting.

Fetches:
  - GBP_USD    : H4, H1
  - USD_JPY    : H4, H1
  - NAS100_USD : H4, H1, M15
  - XAG_USD    : H4, H1, M15

Saves to NEXT_CANDLE_AI/data/raw/{prefix}_{tf}.pkl with UTC DatetimeIndex and OHLCV columns.
"""
from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR")
RAW_DIR = ROOT / "NEXT_CANDLE_AI" / "data" / "raw"
ENV_PATH = ROOT / "aurum" / ".env"
OANDA_BASE = "https://api-fxpractice.oanda.com/v3"

TARGETS = [
    ("GBP_USD", "gbpusd", [("H4", "4h"), ("H1", "1h")]),
    ("USD_JPY", "usdjpy", [("H4", "4h"), ("H1", "1h")]),
    ("NAS100_USD", "nas100", [("H4", "4h"), ("H1", "1h"), ("M15", "15m")]),
    ("XAG_USD", "xagusd", [("H4", "4h"), ("H1", "1h"), ("M15", "15m")]),
]


def load_oanda_token() -> str:
    if os.environ.get("OANDA_API_TOKEN"):
        return os.environ["OANDA_API_TOKEN"].strip()
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() in ("OANDA_API_TOKEN", "OANDA_API_KEY"):
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    raise RuntimeError("OANDA_API_TOKEN not found in env or aurum/.env")


def fetch_paginated(instrument: str, granularity: str, start_iso: str, token: str) -> pd.DataFrame:
    cur_from = pd.Timestamp(start_iso, tz="UTC")
    now_utc = pd.Timestamp(datetime.now(timezone.utc))
    rows: list[dict] = []
    pages = 0

    while cur_from < now_utc - pd.Timedelta(minutes=15):
        qs = urllib.parse.urlencode({
            "granularity": granularity,
            "from": cur_from.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "count": 5000,
            "price": "M",
        })
        url = f"{OANDA_BASE}/instruments/{instrument}/candles?{qs}"
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/json",
                "User-Agent": "gold-predictor-multi-asset-fetch/1.0",
            },
        )
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=20) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                break
            except Exception as exc:
                if attempt == 3:
                    raise
                time.sleep(1.0 * (attempt + 1))

        candles = payload.get("candles", [])
        if not candles:
            break

        last_ts = None
        added = 0
        for item in candles:
            if not item.get("complete", False):
                continue
            mid = item.get("mid", {})
            ts = pd.Timestamp(item["time"]).tz_convert("UTC")
            rows.append({
                "time": ts,
                "open": float(mid["o"]),
                "high": float(mid["h"]),
                "low": float(mid["l"]),
                "close": float(mid["c"]),
                "volume": float(item.get("volume", 0)),
            })
            last_ts = ts
            added += 1

        pages += 1
        if last_ts is None or len(candles) < 4990:
            break
        cur_from = last_ts + pd.Timedelta(seconds=1)
        if pages % 10 == 0:
            print(f"    {instrument} {granularity}: {len(rows):,} bars so far (up to {last_ts.date()})...", flush=True)

    if not rows:
        raise RuntimeError(f"No candles fetched for {instrument} {granularity}")
    df = pd.DataFrame(rows).set_index("time").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df


def main() -> None:
    token = load_oanda_token()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    start_iso = "2019-06-01T00:00:00Z"

    for inst, prefix, tfs in TARGETS:
        for gran, tf_name in tfs:
            out_path = RAW_DIR / f"{prefix}_{tf_name}.pkl"
            if out_path.exists():
                existing = pd.read_pickle(out_path)
                if len(existing) > 1000:
                    print(f"[SKIP] {out_path.name}: already cached ({len(existing):,} rows, {existing.index[0].date()} -> {existing.index[-1].date()})")
                    continue
            t0 = time.time()
            print(f"[FETCH] {inst} {gran} ({start_iso} -> now)...", flush=True)
            df = fetch_paginated(inst, gran, start_iso, token)
            df.to_pickle(out_path)
            dt = time.time() - t0
            print(f"[DONE]  {out_path.name}: {len(df):,} rows ({df.index[0].date()} -> {df.index[-1].date()}) in {dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
