"""
Full-history OANDA Practice EUR_USD candle downloader (2002-05-06 -> present)
plus fast incremental updater, stored locally in Parquet (zero impact on Gold Supabase DB).
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Literal

import pandas as pd

from app.config import DATA_DIR, resolve_oanda_credentials

OANDA_PRACTICE_BASE = "https://api-fxpractice.oanda.com/v3"
GRANULARITY_MAP: dict[str, str] = {
    "1d": "D",
    "4h": "H4",
    "1h": "H1",
    "15min": "M15",
}


def parquet_path(tf: Literal["15min", "1h", "4h", "1d"]) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR / f"eurusd_{tf}.pkl"


def _fetch_chunk(token: str, granularity: str, start_iso: str, count: int = 5000) -> list[dict]:
    qs = urllib.parse.urlencode({
        "granularity": granularity,
        "from": start_iso,
        "count": str(count),
        "price": "M",
    })
    url = f"{OANDA_PRACTICE_BASE}/instruments/EUR_USD/candles?{qs}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("candles", [])


def backfill_timeframe(
    tf: Literal["15min", "1h", "4h", "1d"],
    *,
    start_iso: str = "1999-01-01T00:00:00Z",
    incremental: bool = True,
) -> pd.DataFrame:
    token, _ = resolve_oanda_credentials()
    if not token:
        raise RuntimeError("OANDA_API_TOKEN not found.")

    gran = GRANULARITY_MAP[tf]
    out_path = parquet_path(tf)
    existing_df: pd.DataFrame | None = None
    cursor = start_iso

    if incremental and out_path.exists():
        existing_df = pd.read_pickle(out_path)
        if not existing_df.empty:
            last_ts = existing_df.index[-1]
            cursor = (last_ts + pd.Timedelta(seconds=1)).isoformat().replace("+00:00", "Z")

    rows: list[dict] = []
    pages = 0
    while True:
        try:
            candles = _fetch_chunk(token, gran, cursor, count=5000)
        except Exception as exc:
            print(f"[{tf}] retry after error at {cursor}: {exc}", flush=True)
            time.sleep(1.5)
            candles = _fetch_chunk(token, gran, cursor, count=5000)

        completed = [c for c in candles if c.get("complete") and "mid" in c]
        if not completed:
            break

        for c in completed:
            m = c["mid"]
            rows.append({
                "timestamp": c["time"],
                "open": float(m["o"]),
                "high": float(m["h"]),
                "low": float(m["l"]),
                "close": float(m["c"]),
                "volume": float(c.get("volume", 0)),
            })

        pages += 1
        last_t = pd.Timestamp(completed[-1]["time"])
        next_cursor = (last_t + pd.Timedelta(seconds=1)).isoformat().replace("+00:00", "Z")
        if next_cursor == cursor or len(candles) < 4900:
            break
        cursor = next_cursor
        if pages % 10 == 0:
            print(f"[{tf}] downloaded {len(rows):,} bars (up to {str(last_t)[:10]})...", flush=True)
        time.sleep(0.08)

    if rows:
        new_df = pd.DataFrame(rows)
        new_df["timestamp"] = pd.to_datetime(new_df["timestamp"], utc=True)
        new_df = new_df.set_index("timestamp").sort_index()
        if existing_df is not None and not existing_df.empty:
            df = pd.concat([existing_df, new_df])
        else:
            df = new_df
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df.to_pickle(out_path)
    elif existing_df is not None:
        df = existing_df
    else:
        df = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    if not df.empty:
        print(
            f"[{tf}] SAVED {len(df):,} bars ({str(df.index[0])[:10]} -> {str(df.index[-1])[:10]}) to {out_path.name}",
            flush=True,
        )
    return df


def backfill_all() -> None:
    for tf in ("1d", "4h", "1h", "15min"):
        backfill_timeframe(tf)  # type: ignore[arg-type]


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    backfill_all()
