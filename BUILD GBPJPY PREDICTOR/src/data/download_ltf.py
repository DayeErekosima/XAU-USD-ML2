"""Downloads GBP_JPY M15, M5, and M1 candles (2023-01-01 -> 2026-01-01, keeping 2026 locked) from OANDA Practice."""
from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR, PROJECT_ROOT

OANDA_BASE = "https://api-fxpractice.oanda.com/v3"


def resolve_token() -> str:
    tok = os.environ.get("OANDA_API_TOKEN")
    if tok:
        return tok.strip()
    for cand in (PROJECT_ROOT / ".env", PROJECT_ROOT.parent / "aurum" / ".env"):
        if cand.exists():
            for line in cand.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("OANDA_API_TOKEN") and "=" in line:
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("OANDA_API_TOKEN not found.")


def fetch_tf(gran: str, out_name: str, start_iso: str, end_iso: str) -> None:
    out_path = DATA_DIR / out_name
    if out_path.exists():
        print(f"[{gran}] cached at {out_path.name}", flush=True)
        return
    token = resolve_token()
    cursor = start_iso
    end_ts = pd.Timestamp(end_iso)
    rows = []
    pages = 0
    t0 = time.time()
    while True:
        qs = urllib.parse.urlencode({"granularity": gran, "from": cursor, "count": "5000", "price": "M"})
        url = f"{OANDA_BASE}/instruments/GBP_JPY/candles?{qs}"
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=25) as resp:
                    candles = json.loads(resp.read().decode("utf-8")).get("candles", [])
                break
            except Exception as exc:
                time.sleep(1.5 * (attempt + 1))
        else:
            raise RuntimeError(f"[{gran}] failed at {cursor}")

        completed = [c for c in candles if c.get("complete") and "mid" in c]
        if not completed:
            break
        stop = False
        for c in completed:
            t = pd.Timestamp(c["time"])
            if t >= end_ts:
                stop = True
                break
            m = c["mid"]
            rows.append((c["time"], float(m["o"]), float(m["h"]), float(m["l"]), float(m["c"]), int(c.get("volume", 0))))
        pages += 1
        last_t = pd.Timestamp(completed[-1]["time"])
        if stop or len(candles) < 4900:
            break
        nxt = (last_t + pd.Timedelta(seconds=1)).isoformat().replace("+00:00", "Z")
        if nxt == cursor:
            break
        cursor = nxt
        if pages % 20 == 0:
            print(f"[{gran}] {len(rows):,} bars ... {str(last_t)[:10]} ({time.time()-t0:.0f}s)", flush=True)
        time.sleep(0.05)

    df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "volume"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.set_index("time").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df.to_pickle(out_path)
    print(f"[{gran}] SAVED {len(df):,} bars ({df.index[0]} -> {df.index[-1]}) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    # 2023-2025 for M15 & M5; 2024-2025 for M1 (fast download, keeps 2026 strictly locked!)
    fetch_tf("M15", "gbpjpy_15m.pkl", "2023-01-01T00:00:00Z", "2026-01-01T00:00:00Z")
    fetch_tf("M5",  "gbpjpy_5m.pkl",  "2023-01-01T00:00:00Z", "2026-01-01T00:00:00Z")
    fetch_tf("M1",  "gbpjpy_1m.pkl",  "2024-06-01T00:00:00Z", "2026-01-01T00:00:00Z")
