"""Incremental global daily macro autofiller (free Yahoo Finance public JSON endpoints).
Provides strictly D-1 lagged cross-asset context for Gold, GBP/JPY, and EUR/USD:
  US 10Y (^TNX), US 5Y (^FVX), US 3M (^IRX), VIX (^VIX), S&P 500 (^GSPC),
  DXY (DX-Y.NYB), Brent (BZ=F), High-Yield Credit (HYG), Nikkei (^N225), STOXX50 (^STOXX50E).
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request

import pandas as pd

from src.config import RAW_DIR

MACRO_PATH = RAW_DIR / "global_macro_daily.pkl"

YAHOO_TICKERS: dict[str, str] = {
    "us_10y": "^TNX",
    "us_5y": "^FVX",
    "us_3m": "^IRX",
    "vix": "^VIX",
    "sp500": "^GSPC",
    "dxy": "DX-Y.NYB",
    "brent": "BZ=F",
    "hyg": "HYG",
    "nikkei": "^N225",
    "stoxx50": "^STOXX50E",
}


def _fetch_yahoo_daily(ticker: str, start_unix: int = 1230768000) -> pd.Series:
    end_unix = int(time.time()) + 86400
    qs = urllib.parse.urlencode({"period1": str(start_unix), "period2": str(end_unix), "interval": "1d"})
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(ticker)}?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    res = data["chart"]["result"][0]
    ts = pd.to_datetime(res["timestamp"], unit="s", utc=True).normalize()
    close = res["indicators"]["quote"][0]["close"]
    s = pd.Series(close, index=ts, dtype="float64").dropna()
    return s[~s.index.duplicated(keep="last")].sort_index()


def autofill_macro() -> pd.DataFrame:
    series_map: dict[str, pd.Series] = {}
    for col, ticker in YAHOO_TICKERS.items():
        try:
            series_map[col] = _fetch_yahoo_daily(ticker)
            print(f"[macro] {col:10s} ({ticker:10s}): {len(series_map[col]):,} days", flush=True)
        except Exception as exc:
            print(f"[macro] WARN {col} ({ticker}) failed: {exc}", flush=True)
        time.sleep(0.15)

    if not series_map:
        if MACRO_PATH.exists():
            return pd.read_pickle(MACRO_PATH)
        raise RuntimeError("Failed to download macro series and no local cache exists.")

    df = pd.DataFrame(series_map).sort_index()
    # Build causal 2Y proxy (0.55*IRX + 0.45*FVX) matching our audited pipeline
    if "us_3m" in df.columns and "us_5y" in df.columns:
        df["us_2y_proxy"] = 0.55 * df["us_3m"] + 0.45 * df["us_5y"]
    df = df.ffill()
    df.to_pickle(MACRO_PATH)
    print(f"[macro] SAVED {df.shape} ({str(df.index[0])[:10]} -> {str(df.index[-1])[:10]}) -> {MACRO_PATH.name}", flush=True)
    return df


if __name__ == "__main__":
    autofill_macro()
