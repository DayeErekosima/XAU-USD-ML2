"""Dukascopy historical EUR/USD tick downloader (real bid/ask ticks, free public datafeed).

File format (per UTC hour): LZMA-compressed records of 20 bytes, big-endian:
    uint32 ms_since_hour, uint32 ask_points, uint32 bid_points, float32 ask_vol, float32 bid_vol
EURUSD prices are stored in points of 1e-5. NOTE: the month in the URL is ZERO-indexed.
Output: data/ticks/eurusd_ticks_{YYYY-MM}.pkl (one file per month).
"""
from __future__ import annotations

import lzma
import struct
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from src.config import CFG, TICKS_DIR

BASE = "https://datafeed.dukascopy.com/datafeed"
POINT = 1e-5
_REC = struct.Struct(">IIIff")


def hour_url(ts: pd.Timestamp) -> str:
    return (
        f"{BASE}/{CFG.instrument_dukascopy}/{ts.year:04d}/{ts.month - 1:02d}/"
        f"{ts.day:02d}/{ts.hour:02d}h_ticks.bi5"
    )


def decode_bi5(blob: bytes, hour_start: pd.Timestamp) -> pd.DataFrame:
    """Decode one hourly .bi5 payload into a tick DataFrame indexed by UTC timestamp."""
    if not blob:
        return pd.DataFrame(columns=["bid", "ask", "bid_vol", "ask_vol"])
    raw = lzma.decompress(blob)
    n = len(raw) // _REC.size
    arr = np.frombuffer(raw[: n * _REC.size], dtype=np.dtype(
        [("ms", ">u4"), ("ask", ">u4"), ("bid", ">u4"), ("ask_vol", ">f4"), ("bid_vol", ">f4")]
    ))
    idx = hour_start + pd.to_timedelta(arr["ms"].astype(np.int64), unit="ms")
    return pd.DataFrame(
        {
            "bid": arr["bid"].astype(np.float64) * POINT,
            "ask": arr["ask"].astype(np.float64) * POINT,
            "bid_vol": arr["bid_vol"].astype(np.float64),
            "ask_vol": arr["ask_vol"].astype(np.float64),
        },
        index=pd.DatetimeIndex(idx, name="timestamp"),
    )


def _fetch_hour(ts: pd.Timestamp) -> pd.DataFrame | None:
    """Returns ticks for one hour, an empty frame for closed/no-data hours, or None if it kept failing."""
    if ts.dayofweek == 5:  # Saturday: market closed, skip request
        return decode_bi5(b"", ts)
    for attempt in range(8):
        try:
            req = urllib.request.Request(hour_url(ts), headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return decode_bi5(resp.read(), ts)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return decode_bi5(b"", ts)
            time.sleep(min(30.0, 2.0 * 2 ** attempt))
        except Exception:
            time.sleep(min(30.0, 2.0 * 2 ** attempt))
    return None


def download_month(year: int, month: int, workers: int = 2, force: bool = False) -> pd.DataFrame:
    out = TICKS_DIR / f"eurusd_ticks_{year:04d}-{month:02d}.pkl"
    if out.exists() and not force:
        return pd.read_pickle(out)
    start = pd.Timestamp(year=year, month=month, day=1, tz="UTC")
    end = start + pd.offsets.MonthBegin(1)
    now = pd.Timestamp.now(tz="UTC").floor("h")
    hours = [h for h in pd.date_range(start, end, freq="h", inclusive="left") if h < now]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_fetch_hour, hours))
    failed = [h for h, r in zip(hours, results) if r is None]
    parts = [p for p in results if p is not None and not p.empty]
    df = pd.concat(parts).sort_index() if parts else pd.DataFrame(columns=["bid", "ask", "bid_vol", "ask_vol"])
    is_complete_month = end <= now and not failed
    if is_complete_month:
        df.to_pickle(out)
    note = "" if is_complete_month else f" (NOT cached: {len(failed)} failed hours, partial={end > now})"
    print(f"[ticks] {year}-{month:02d}: {len(df):,} ticks{note}", flush=True)
    return df


def download_range(start: str, end: str, workers: int = 4) -> pd.DataFrame:
    """Resumable hourly download for [start, end) UTC. Each hour is cached in data/ticks/hours/.
    Output combined file: data/ticks/eurusd_ticks_{start}_{end}.pkl (only when no hour failed)."""
    hdir = TICKS_DIR / "hours"
    hdir.mkdir(parents=True, exist_ok=True)
    hours = [h for h in pd.date_range(pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC"),
                                      freq="h", inclusive="left") if h.dayofweek != 5]

    def cached(h: pd.Timestamp):
        p = hdir / f"{h:%Y%m%d_%H}.pkl"
        if p.exists():
            return pd.read_pickle(p)
        r = _fetch_hour(h)
        if r is not None:
            r.to_pickle(p)
        return r

    done = 0
    results = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(cached, hours):
            results.append(r)
            done += 1
            if done % 12 == 0:
                print(f"[ticks] {done}/{len(hours)} hours ({time.time() - t0:.0f}s)", flush=True)
    failed = sum(r is None for r in results)
    parts = [r for r in results if r is not None and not r.empty]
    df = pd.concat(parts).sort_index() if parts else pd.DataFrame(columns=["bid", "ask", "bid_vol", "ask_vol"])
    if not failed:
        df.to_pickle(TICKS_DIR / f"eurusd_ticks_{start}_{end}.pkl")
    print(f"[ticks] {start} -> {end}: {len(df):,} ticks, {failed} failed hours (re-run to resume)", flush=True)
    return df


def ticks_to_m1(ticks: pd.DataFrame) -> pd.DataFrame:
    """Build bid/ask M1 OHLC candles from ticks (left-labelled, like OANDA)."""
    if ticks.empty:
        return pd.DataFrame()
    out = {}
    for side in ("bid", "ask"):
        o = ticks[side].resample("1min", label="left", closed="left").ohlc()
        o.columns = [f"{side}_{c[0]}" for c in o.columns]
        out[side] = o
    m1 = pd.concat([out["bid"], out["ask"]], axis=1)
    m1["volume"] = ticks["bid"].resample("1min", label="left", closed="left").count()
    return m1.dropna()
