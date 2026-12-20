"""OANDA Practice EUR_USD candle downloader with real BID and ASK prices (price=BA).

Raw output (untouched apart from parsing) -> data/raw/eurusd_{tf}_raw.pkl
Supports incremental resume: re-running continues from the last stored candle.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request

import pandas as pd

from src.config import CFG, RAW_DIR, resolve_oanda_token

OANDA_PRACTICE_BASE = "https://api-fxpractice.oanda.com/v3"


def raw_path(tf: str):
    return RAW_DIR / f"eurusd_{tf}_raw.pkl"


def _fetch(token: str, tf: str, start_iso: str, count: int = 5000) -> list[dict]:
    qs = urllib.parse.urlencode(
        {"granularity": tf, "from": start_iso, "count": str(count), "price": "BA"}
    )
    url = f"{OANDA_PRACTICE_BASE}/instruments/{CFG.instrument_oanda}/candles?{qs}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8")).get("candles", [])


def _parse(candles: list[dict]) -> list[dict]:
    rows = []
    for c in candles:
        b, a = c.get("bid"), c.get("ask")
        if not b or not a:
            continue
        rows.append(
            {
                "timestamp": c["time"],
                "complete": bool(c.get("complete")),
                "volume": int(c.get("volume", 0)),
                "bid_o": float(b["o"]), "bid_h": float(b["h"]), "bid_l": float(b["l"]), "bid_c": float(b["c"]),
                "ask_o": float(a["o"]), "ask_h": float(a["h"]), "ask_l": float(a["l"]), "ask_c": float(a["c"]),
            }
        )
    return rows


def download(tf: str, start_iso: str | None = None, incremental: bool = True) -> pd.DataFrame:
    token = resolve_oanda_token()
    if not token:
        raise RuntimeError("OANDA_API_TOKEN not found in eurusd-hybrid-bot/.env or aurum/.env")

    out = raw_path(tf)
    existing = pd.read_pickle(out) if (incremental and out.exists()) else None
    cursor = start_iso or CFG.history_start
    if existing is not None and not existing.empty:
        # Drop trailing incomplete candles so they get re-fetched in final form.
        existing = existing[existing["complete"]]
        cursor = (existing.index[-1] + pd.Timedelta(seconds=1)).isoformat().replace("+00:00", "Z")

    rows: list[dict] = []
    pages = 0
    t0 = time.time()
    while True:
        for attempt in range(5):
            try:
                candles = _fetch(token, tf, cursor)
                break
            except Exception as exc:  # network hiccup / rate limit
                wait = 1.5 * (attempt + 1)
                print(f"[{tf}] retry {attempt + 1} at {cursor}: {exc} (sleep {wait}s)", flush=True)
                time.sleep(wait)
        else:
            raise RuntimeError(f"[{tf}] failed repeatedly at {cursor}")

        parsed = _parse(candles)
        if not parsed:
            break
        rows.extend(parsed)
        pages += 1
        last_t = pd.Timestamp(parsed[-1]["timestamp"])
        nxt = (last_t + pd.Timedelta(seconds=1)).isoformat().replace("+00:00", "Z")
        if nxt == cursor or len(candles) < 4900:
            break
        cursor = nxt
        if pages % 25 == 0:
            print(f"[{tf}] {len(rows):,} bars ... {str(last_t)[:10]} ({time.time() - t0:.0f}s)", flush=True)
        time.sleep(0.05)

    if rows:
        new = pd.DataFrame(rows)
        new["timestamp"] = pd.to_datetime(new["timestamp"], utc=True)
        new = new.set_index("timestamp").sort_index()
        df = pd.concat([existing, new]) if existing is not None else new
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df.to_pickle(out)
    else:
        df = existing if existing is not None else pd.DataFrame()

    if not df.empty:
        print(f"[{tf}] RAW SAVED {len(df):,} bars {df.index[0]} -> {df.index[-1]} ({time.time() - t0:.0f}s)", flush=True)
    return df
