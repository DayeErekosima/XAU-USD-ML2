"""Ground-up GBP/JPY Fundamental Data Downloader & Strictly Causal Aligner.

6 Institutional Pillars specific to GBP/JPY (The Global Carry-Trade Cross):
  1. UK vs Japan & Global Yield Differentials: UK 10Y Gilt vs JP 10Y JGB (FRED), US 10Y/5Y/3M (^TNX/^FVX/^IRX)
  2. Global Risk Sentiment & Carry Unwind: VIX (VIXCLS), HYG Credit, S&P 500 (^GSPC)
  3. UK vs Japan Equity Flows: FTSE 100 (^FTSE) vs Nikkei 225 (^N225)
  4. Energy Terms of Trade: Brent Crude (BZ=F) (Japan imports ~90%+ energy)
  5. CFTC COT Positioning Spread: CME British Pound (096742) MINUS Japanese Yen (097741)
  6. UK vs Japan Inflation Differential: UK CPI YoY vs Japan CPI YoY (strictly lagged +45d)
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

DATA_ROOT = Path(__file__).resolve().parents[3] / "data" / "fundamentals"
CACHE_FILE = DATA_ROOT / "gbpjpy_fundamentals_daily.pkl"
TIMEOUT = 25
FRED_TIMEOUT = 8

FRED_DAILY: dict[str, str] = {}

FRED_MONTHLY: dict[str, str] = {
    "uk_10y": "IRLTLT01GBM156N",
    "jp_10y": "IRLTLT01JPM156N",
    "uk_cpi": "GBRCPIALLMINMEI",
    "jp_cpi": "JPNCPIALLMINMEI",
}

YAHOO_DAILY: list[tuple[str, str]] = [
    ("vix", "^VIX"),
    ("us_10y", "^TNX"),
    ("us_5y", "^FVX"),
    ("us_3m", "^IRX"),
    ("ftse100", "^FTSE"),
    ("nikkei225", "^N225"),
    ("sp500", "^GSPC"),
    ("hyg", "HYG"),
    ("brent", "BZ=F"),
]


def _fetch_fred(series_id: str) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    r = httpx.get(url, timeout=FRED_TIMEOUT, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    idx = pd.to_datetime(df.iloc[:, 0], errors="coerce", utc=True)
    vals = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    s = pd.Series(vals.to_numpy(), index=idx, name=series_id).dropna()
    return s[~s.index.duplicated(keep="last")].sort_index()


def _fetch_yahoo(symbol: str, name: str) -> pd.Series:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    params = {"period1": "946684800", "period2": "1900000000", "interval": "1d"}
    r = httpx.get(url, params=params, timeout=TIMEOUT, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    data = r.json()["chart"]["result"][0]
    ts = pd.to_datetime(data["timestamp"], unit="s", utc=True).normalize()
    closes = data["indicators"]["quote"][0]["close"]
    s = pd.Series(pd.to_numeric(closes, errors="coerce"), index=ts, name=name).dropna()
    return s[~s.index.duplicated(keep="last")].sort_index()


def _fetch_cftc_cot(code: str, prefix: str) -> pd.DataFrame:
    url = "https://publicreporting.cftc.gov/resource/6dca-aqww.json"
    rows: list[dict[str, Any]] = []
    offset = 0
    while True:
        params = {
            "$where": f"cftc_contract_market_code='{code}'",
            "$order": "report_date_as_yyyy_mm_dd ASC",
            "$limit": 2000,
            "$offset": offset,
        }
        r = httpx.get(url, params=params, timeout=TIMEOUT, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows.extend(batch)
        if len(batch) < 2000:
            break
        offset += 2000
    if not rows:
        return pd.DataFrame()
    raw = pd.DataFrame(rows)
    avail = pd.to_datetime(raw["report_date_as_yyyy_mm_dd"], errors="coerce", utc=True) + pd.Timedelta(days=6)
    oi = pd.to_numeric(raw.get("open_interest_all"), errors="coerce").replace(0, np.nan)
    ncl = pd.to_numeric(raw.get("noncomm_positions_long_all"), errors="coerce")
    ncs = pd.to_numeric(raw.get("noncomm_positions_short_all"), errors="coerce")
    df = pd.DataFrame({f"{prefix}_spec_net_pct": ((ncl - ncs) / oi).to_numpy()}, index=avail).dropna()
    return df[~df.index.duplicated(keep="last")].sort_index()


def download_all_fundamentals(force: bool = False) -> pd.DataFrame:
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    if CACHE_FILE.exists() and not force:
        return pd.read_pickle(CACHE_FILE)

    daily_cols: dict[str, pd.Series] = {}
    for col, sid in FRED_DAILY.items():
        try:
            s = _fetch_fred(sid)
            daily_cols[col] = s
            print(f"  [FRED] {col:16s} ({sid:15s}): {len(s):6,} rows", flush=True)
        except Exception as exc:
            print(f"  [FRED] FAILED {col}: {exc}", flush=True)

    for col, sym in YAHOO_DAILY:
        try:
            s = _fetch_yahoo(sym, col)
            daily_cols[col] = s
            print(f"  [YHOO] {col:16s} ({sym:15s}): {len(s):6,} rows", flush=True)
        except Exception as exc:
            print(f"  [YHOO] FAILED {col}: {exc}", flush=True)

    daily_df = pd.DataFrame(daily_cols).sort_index()
    full_idx = pd.date_range(daily_df.index.min(), daily_df.index.max(), freq="D", tz="UTC")
    daily_df = daily_df.reindex(full_idx).ffill().shift(1)

    for col, sid in FRED_MONTHLY.items():
        try:
            s = _fetch_fred(sid)
            if "cpi" in col:
                s = s.pct_change(12) * 100.0
                col = f"{col}_yoy"
            s.index = s.index + pd.Timedelta(days=45)
            daily_df[col] = s.reindex(full_idx).ffill()
            print(f"  [FRED] {col:16s} ({sid:15s}): {s.dropna().shape[0]:6,} mos", flush=True)
        except Exception as exc:
            print(f"  [FRED] FAILED {col}: {exc}", flush=True)

    for code, pref in (("096742", "gbp_cot"), ("097741", "jpy_cot")):
        try:
            cdf = _fetch_cftc_cot(code, pref)
            if not cdf.empty:
                print(f"  [CFTC] {pref:16s} ({code:15s}): {len(cdf):6,} wks", flush=True)
                for c in cdf.columns:
                    daily_df[c] = cdf[c].reindex(full_idx).ffill()
        except Exception as exc:
            print(f"  [CFTC] FAILED {pref}: {exc}", flush=True)

    # Derived GBP/JPY spreads (strictly causal)
    if {"uk_10y", "jp_10y"}.issubset(daily_df.columns):
        daily_df["spread_10y_uk_jp"] = daily_df["uk_10y"] - daily_df["jp_10y"]
    if {"us_10y", "jp_10y"}.issubset(daily_df.columns):
        daily_df["spread_10y_us_jp"] = daily_df["us_10y"] - daily_df["jp_10y"]
    if {"uk_cpi_yoy", "jp_cpi_yoy"}.issubset(daily_df.columns):
        daily_df["inflation_diff_uk_jp"] = daily_df["uk_cpi_yoy"] - daily_df["jp_cpi_yoy"]
    if {"ftse100", "nikkei225"}.issubset(daily_df.columns):
        daily_df["eq_ratio_uk_jp"] = daily_df["ftse100"] / daily_df["nikkei225"].replace(0, np.nan)
    if {"gbp_cot_spec_net_pct", "jpy_cot_spec_net_pct"}.issubset(daily_df.columns):
        daily_df["cot_gbp_minus_jpy"] = daily_df["gbp_cot_spec_net_pct"] - daily_df["jpy_cot_spec_net_pct"]

    daily_df.to_pickle(CACHE_FILE)
    print(f"Saved GBP/JPY fundamentals: {CACHE_FILE} ({daily_df.shape[0]:,} days x {daily_df.shape[1]} cols)", flush=True)
    return daily_df


def load_fundamentals() -> pd.DataFrame:
    if not CACHE_FILE.exists():
        return download_all_fundamentals(force=False)
    return pd.read_pickle(CACHE_FILE)


if __name__ == "__main__":
    download_all_fundamentals(force=True)
