"""Incremental OANDA candle autofiller for XAU_USD, GBP_JPY, and EUR_USD (1d, 4h, 1h, 15m).
Re-running appends only new completed candles from the last saved timestamp.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from src.config import GRANULARITY_MAP, INSTRUMENTS, RAW_DIR, resolve_oanda_token

OANDA_BASE = "https://api-fxpractice.oanda.com/v3"


def raw_candle_path(symbol: str, tf: str) -> Path:
    spec = INSTRUMENTS[symbol]
    return RAW_DIR / f"{spec.short_name}_{tf}.pkl"


def _fetch_chunk(token: str, symbol: str, gran: str, start_iso: str, count: int = 5000) -> list[dict]:
    qs = urllib.parse.urlencode({"granularity": gran, "from": start_iso, "count": str(count), "price": "M"})
    url = f"{OANDA_BASE}/instruments/{symbol}/candles?{qs}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.loads(resp.read().decode("utf-8")).get("candles", [])


def autofill_candles(symbol: str, tf: str, start_iso: str | None = None) -> pd.DataFrame:
    spec = INSTRUMENTS[symbol]
    gran = GRANULARITY_MAP[tf]
    out_path = raw_candle_path(symbol, tf)
    token = resolve_oanda_token()
    if not token:
        raise RuntimeError("OANDA_API_TOKEN not found in NEXT_CANDLE_AI/.env or aurum/.env")

    existing = pd.read_pickle(out_path) if out_path.exists() else None
    if existing is not None and not existing.empty:
        cursor = (existing.index[-1] + pd.Timedelta(seconds=1)).isoformat().replace("+00:00", "Z")
    else:
        cursor = start_iso or (spec.default_start_15m if tf == "15m" else spec.default_start_4h)

    rows = []
    pages = 0
    t0 = time.time()
    while True:
        for attempt in range(4):
            try:
                candles = _fetch_chunk(token, symbol, gran, cursor)
                break
            except Exception as exc:
                print(f"[{symbol} {tf}] retry {attempt+1} at {cursor}: {exc}", flush=True)
                time.sleep(1.5 * (attempt + 1))
        else:
            raise RuntimeError(f"[{symbol} {tf}] failed at {cursor}")

        completed = [c for c in candles if c.get("complete") and "mid" in c]
        if not completed:
            break
        for c in completed:
            m = c["mid"]
            rows.append((c["time"], float(m["o"]), float(m["h"]), float(m["l"]), float(m["c"]), int(c.get("volume", 0))))
        pages += 1
        last_t = pd.Timestamp(completed[-1]["time"])
        nxt = (last_t + pd.Timedelta(seconds=1)).isoformat().replace("+00:00", "Z")
        if nxt == cursor or len(candles) < 4900:
            break
        cursor = nxt
        if pages % 15 == 0:
            print(f"[{symbol} {tf}] +{len(rows):,} bars ... {str(last_t)[:10]} ({time.time()-t0:.0f}s)", flush=True)
        time.sleep(0.05)

    if rows:
        new_df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "volume"])
        new_df["time"] = pd.to_datetime(new_df["time"], utc=True)
        new_df = new_df.set_index("time").sort_index()
        df = pd.concat([existing, new_df]) if existing is not None else new_df
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df.to_pickle(out_path)
    else:
        df = existing if existing is not None else pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    if not df.empty:
        print(f"[{symbol} {tf}] READY: {len(df):,} bars ({str(df.index[0])[:10]} -> {str(df.index[-1])[:10]})", flush=True)
    return df


def autofill_instrument(symbol: str) -> None:
    for tf in ("1d", "4h", "1h", "15m"):
        autofill_candles(symbol, tf)


if __name__ == "__main__":
    sym = sys.argv[1] if len(sys.argv) > 1 else "XAU_USD"
    autofill_instrument(sym)
