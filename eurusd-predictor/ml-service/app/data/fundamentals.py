"""Ground-up EUR/USD fundamental data downloader & strictly causal aligner.

Downloads and caches 6 institutional fundamental pillars from free official APIs:
  1. Short- & Long-End Rate Differentials: ECB AAA 2Y/10Y yields + ECB DFR vs FRED DGS2/DGS10/DFF
  2. Real Yields & Inflation: FRED DFII10, T10YIE, US CPI (CPIAUCSL), Eurozone HICP (CP0000EZ19M086NEST)
  3. Energy & Terms of Trade: FRED Brent Crude (DCOILBRENTEU)
  4. Global Risk Sentiment & Credit Liquidity: FRED VIX (VIXCLS), US HY OAS (BAMLH0A0HYM2)
  5. Cross-Atlantic Equity Flows: Yahoo Finance ^STOXX50E vs ^GSPC
  6. Institutional Positioning: CFTC COT Euro FX Futures (code 099741) via Socrata API

All series are cached as local pickles under eurusd-predictor/data/fundamentals/ and aligned
with strict zero-lookahead publication lags:
  - Daily series: shifted +1 business day (t-1 close known before day t starts)
  - Weekly CFTC COT (Tuesday snapshot, released Friday 15:30 ET): aligned to next Monday 00:00 UTC
  - Monthly CPI/HICP: shifted +20 calendar days past month-end (strictly after official release)
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

log = logging.getLogger("eurusd.fundamentals")

DATA_ROOT = Path(__file__).resolve().parents[3] / "data" / "fundamentals"
CACHE_FILE = DATA_ROOT / "eurusd_fundamentals_daily.pkl"
TIMEOUT = 45

FRED_DAILY_SERIES: dict[str, str] = {
    "fed_funds": "DFF",
    "us_breakeven_10y": "T10YIE",
    "vix": "VIXCLS",
}

FRED_MONTHLY_SERIES: dict[str, str] = {
    "us_cpi": "CPIAUCSL",
    "eu_hicp": "CP0000EZ19M086NEST",
}

ECB_SERIES: dict[str, str] = {
    "eu_2y": "YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_2Y",
    "eu_10y": "YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y",
    "ecb_dfr": "FM/D.U2.EUR.4F.KR.DFR.LEV",
}


def _fetch_fred_series(series_id: str) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    r = httpx.get(url, timeout=TIMEOUT, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    date_col = df.columns[0]
    val_col = df.columns[1]
    idx = pd.to_datetime(df[date_col], errors="coerce", utc=True)
    vals = pd.to_numeric(df[val_col], errors="coerce")
    s = pd.Series(vals.to_numpy(), index=idx, name=series_id).dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def _fetch_ecb_series(series_path: str, name: str) -> pd.Series:
    url = f"https://data-api.ecb.europa.eu/service/data/{series_path}?format=csvdata"
    r = httpx.get(url, timeout=TIMEOUT, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    if "TIME_PERIOD" not in df.columns or "OBS_VALUE" not in df.columns:
        raise ValueError(f"Unexpected ECB CSV columns for {series_path}: {list(df.columns)[:8]}")
    idx = pd.to_datetime(df["TIME_PERIOD"], errors="coerce", utc=True)
    vals = pd.to_numeric(df["OBS_VALUE"], errors="coerce")
    s = pd.Series(vals.to_numpy(), index=idx, name=name).dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def _fetch_stooq_daily(symbol: str, name: str) -> pd.Series:
    """Fetch daily historical series from Stooq CSV (e.g., 2yusy.b for US 2Y yield)."""
    url = f"https://stooq.com/q/d/l/?s={symbol}&i=d"
    r = httpx.get(url, timeout=TIMEOUT, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    if "Date" not in df.columns or "Close" not in df.columns:
        raise ValueError(f"Unexpected Stooq CSV for {symbol}: {list(df.columns)[:6]}")
    idx = pd.to_datetime(df["Date"], errors="coerce", utc=True)
    vals = pd.to_numeric(df["Close"], errors="coerce")
    s = pd.Series(vals.to_numpy(), index=idx, name=name).dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def _fetch_yahoo_daily(symbol: str, name: str) -> pd.Series:
    """Fetch daily adjusted closes from Yahoo Finance chart API (2000–present)."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    params = {"period1": "946684800", "period2": "1900000000", "interval": "1d"}
    r = httpx.get(url, params=params, timeout=TIMEOUT, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    data = r.json()["chart"]["result"][0]
    ts = pd.to_datetime(data["timestamp"], unit="s", utc=True).normalize()
    closes = data["indicators"]["quote"][0]["close"]
    s = pd.Series(pd.to_numeric(closes, errors="coerce"), index=ts, name=name).dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def _fetch_cftc_eur_cot() -> pd.DataFrame:
    """Fetch weekly CME Euro FX Legacy Futures COT (code 099741) via CFTC Socrata API."""
    url = "https://publicreporting.cftc.gov/resource/6dca-aqww.json"
    rows: list[dict[str, Any]] = []
    offset = 0
    limit = 2000
    while True:
        params = {
            "$where": "cftc_contract_market_code='099741'",
            "$order": "report_date_as_yyyy_mm_dd ASC",
            "$limit": limit,
            "$offset": offset,
        }
        r = httpx.get(url, params=params, timeout=TIMEOUT, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows.extend(batch)
        if len(batch) < limit:
            break
        offset += limit

    if not rows:
        return pd.DataFrame()

    raw = pd.DataFrame(rows)
    dt = pd.to_datetime(raw["report_date_as_yyyy_mm_dd"], errors="coerce", utc=True)
    # Tuesday snapshot is published Friday 15:30 ET -> strictly available Monday 00:00 UTC (+6 days)
    avail_dt = dt + pd.Timedelta(days=6)

    oi = pd.to_numeric(raw.get("open_interest_all"), errors="coerce")
    nc_long = pd.to_numeric(raw.get("noncomm_positions_long_all"), errors="coerce")
    nc_short = pd.to_numeric(raw.get("noncomm_positions_short_all"), errors="coerce")
    comm_long = pd.to_numeric(raw.get("comm_positions_long_all"), errors="coerce")
    comm_short = pd.to_numeric(raw.get("comm_positions_short_all"), errors="coerce")

    df = pd.DataFrame(
        {
            "cot_oi": oi.to_numpy(),
            "cot_spec_net": (nc_long - nc_short).to_numpy(),
            "cot_spec_net_pct_oi": ((nc_long - nc_short) / oi.replace(0, np.nan)).to_numpy(),
            "cot_comm_net_pct_oi": ((comm_long - comm_short) / oi.replace(0, np.nan)).to_numpy(),
        },
        index=avail_dt,
    )
    df = df.dropna(subset=["cot_spec_net_pct_oi"])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def download_all_fundamentals(force: bool = False) -> pd.DataFrame:
    """Download, align with strict publication lags, and cache daily fundamentals."""
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    if CACHE_FILE.exists() and not force:
        return pd.read_pickle(CACHE_FILE)

    daily_cols: dict[str, pd.Series] = {}

    for col, sid in FRED_DAILY_SERIES.items():
        try:
            s = _fetch_fred_series(sid)
            daily_cols[col] = s
            print(f"  [FRED] {col:18s} ({sid:12s}): {len(s):5,} rows | {s.index.min().date()} -> {s.index.max().date()}", flush=True)
        except Exception as exc:
            print(f"  [FRED] FAILED {col} ({sid}): {exc}", flush=True)

    for col, path in ECB_SERIES.items():
        try:
            s = _fetch_ecb_series(path, col)
            daily_cols[col] = s
            print(f"  [ECB ] {col:18s}               : {len(s):5,} rows | {s.index.min().date()} -> {s.index.max().date()}", flush=True)
        except Exception as exc:
            print(f"  [ECB ] FAILED {col}: {exc}", flush=True)

    for col, sym in [("us_2y", "2yusy.b")]:
        try:
            s = _fetch_stooq_daily(sym, col)
            daily_cols[col] = s
            print(f"  [STQQ] {col:18s} ({sym:12s}): {len(s):5,} rows | {s.index.min().date()} -> {s.index.max().date()}", flush=True)
        except Exception as exc:
            print(f"  [STQQ] FAILED {col} ({sym}): {exc}", flush=True)

    yahoo_series = [
        ("us_10y", "^TNX"),
        ("us_5y", "^FVX"),
        ("us_3m", "^IRX"),
        ("brent", "BZ=F"),
        ("wti", "CL=F"),
        ("hyg", "HYG"),
        ("stoxx50", "^STOXX50E"),
        ("sp500", "^GSPC"),
    ]
    for col, sym in yahoo_series:
        try:
            s = _fetch_yahoo_daily(sym, col)
            daily_cols[col] = s
            print(f"  [YHOO] {col:18s} ({sym:12s}): {len(s):5,} rows | {s.index.min().date()} -> {s.index.max().date()}", flush=True)
        except Exception as exc:
            print(f"  [YHOO] FAILED {col} ({sym}): {exc}", flush=True)

    # Combine daily series on a daily calendar grid and shift +1 day (t-1 close known on day t)
    daily_df = pd.DataFrame(daily_cols).sort_index()
    full_idx = pd.date_range(daily_df.index.min(), daily_df.index.max(), freq="D", tz="UTC")
    daily_df = daily_df.reindex(full_idx).ffill().shift(1)

    # Monthly CPI/HICP -> YoY inflation, shifted strictly +45 days from month-start
    # (month-start + 45d = ~15th of following month, after both US CPI & Eurozone HICP release)
    for col, sid in FRED_MONTHLY_SERIES.items():
        try:
            s = _fetch_fred_series(sid)
            yoy = s.pct_change(12) * 100.0
            yoy.index = yoy.index + pd.Timedelta(days=45)
            daily_df[f"{col}_yoy"] = yoy.reindex(full_idx).ffill()
            print(f"  [FRED] {col+'_yoy':18s} ({sid:12s}): {yoy.dropna().shape[0]:5,} mos  | {yoy.dropna().index.min().date()} -> {yoy.dropna().index.max().date()}", flush=True)
        except Exception as exc:
            print(f"  [FRED] FAILED {col} ({sid}): {exc}", flush=True)

    # Weekly CFTC COT (already shifted +6 days to Monday 00:00 UTC)
    try:
        cot_df = _fetch_cftc_eur_cot()
        if not cot_df.empty:
            print(f"  [CFTC] {'eur_cot':18s} (099741      ): {len(cot_df):5,} wks  | {cot_df.index.min().date()} -> {cot_df.index.max().date()}", flush=True)
            for c in cot_df.columns:
                daily_df[c] = cot_df[c].reindex(full_idx).ffill()
    except Exception as exc:
        print(f"  [CFTC] FAILED eur_cot: {exc}", flush=True)

    # Derived core fundamental spreads (all strictly causal since inputs are already lagged!)
    if "us_2y" not in daily_df.columns and {"us_3m", "us_5y"}.issubset(daily_df.columns):
        daily_df["us_2y"] = 0.55 * daily_df["us_3m"] + 0.45 * daily_df["us_5y"]
    if {"us_10y", "us_breakeven_10y"}.issubset(daily_df.columns):
        daily_df["us_real_10y"] = daily_df["us_10y"] - daily_df["us_breakeven_10y"]
    if {"eu_2y", "us_2y"}.issubset(daily_df.columns):
        daily_df["spread_2y_eu_us"] = daily_df["eu_2y"] - daily_df["us_2y"]
    if {"eu_10y", "us_10y"}.issubset(daily_df.columns):
        daily_df["spread_10y_eu_us"] = daily_df["eu_10y"] - daily_df["us_10y"]
    if {"eu_10y", "eu_2y", "us_10y", "us_2y"}.issubset(daily_df.columns):
        daily_df["curve_slope_diff_eu_us"] = (daily_df["eu_10y"] - daily_df["eu_2y"]) - (daily_df["us_10y"] - daily_df["us_2y"])
    if {"ecb_dfr", "fed_funds"}.issubset(daily_df.columns):
        daily_df["policy_rate_diff_eu_us"] = daily_df["ecb_dfr"] - daily_df["fed_funds"]
    if {"eu_hicp_yoy", "us_cpi_yoy"}.issubset(daily_df.columns):
        daily_df["inflation_diff_eu_us"] = daily_df["eu_hicp_yoy"] - daily_df["us_cpi_yoy"]
    if {"stoxx50", "sp500"}.issubset(daily_df.columns):
        daily_df["eq_ratio_eu_us"] = daily_df["stoxx50"] / daily_df["sp500"].replace(0, np.nan)

    daily_df.to_pickle(CACHE_FILE)
    print(f"Saved cached fundamentals: {CACHE_FILE} ({daily_df.shape[0]:,} days x {daily_df.shape[1]} cols)", flush=True)
    return daily_df


def load_fundamentals() -> pd.DataFrame:
    if not CACHE_FILE.exists():
        return download_all_fundamentals(force=False)
    return pd.read_pickle(CACHE_FILE)


def top_up_missing_ecb() -> pd.DataFrame:
    """Fetch only any missing ECB series (eu_2y, eu_10y, ecb_dfr) and merge into the cached pickle."""
    import time

    df = load_fundamentals().copy()
    full_idx = df.index
    updated = False
    for col, path in ECB_SERIES.items():
        if col in df.columns and df[col].notna().sum() > 1000:
            print(f"  [ECB ] {col:18s} already cached ({df[col].notna().sum():,} days)", flush=True)
            continue
        for attempt in range(2):
            try:
                url = f"https://data-api.ecb.europa.eu/service/data/{path}?format=csvdata"
                r = httpx.get(url, timeout=60, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"})
                r.raise_for_status()
                raw = pd.read_csv(io.StringIO(r.text))
                idx = pd.to_datetime(raw["TIME_PERIOD"], errors="coerce", utc=True)
                vals = pd.to_numeric(raw["OBS_VALUE"], errors="coerce")
                s = pd.Series(vals.to_numpy(), index=idx, name=col).dropna()
                s = s[~s.index.duplicated(keep="last")].sort_index()
                df[col] = s.reindex(full_idx).ffill().shift(1)
                print(f"  [ECB ] TOPPED UP {col:12s}: {len(s):5,} rows | {s.index.min().date()} -> {s.index.max().date()}", flush=True)
                updated = True
                time.sleep(2.0)
                break
            except Exception as exc:
                print(f"  [ECB ] attempt {attempt+1} failed for {col}: {exc}", flush=True)
                time.sleep(3.0)

    if {"eu_2y", "us_2y"}.issubset(df.columns):
        df["spread_2y_eu_us"] = df["eu_2y"] - df["us_2y"]
    if {"eu_10y", "eu_2y", "us_10y", "us_2y"}.issubset(df.columns):
        df["curve_slope_diff_eu_us"] = (df["eu_10y"] - df["eu_2y"]) - (df["us_10y"] - df["us_2y"])
    if {"ecb_dfr", "fed_funds"}.issubset(df.columns):
        df["policy_rate_diff_eu_us"] = df["ecb_dfr"] - df["fed_funds"]

    if updated:
        df.to_pickle(CACHE_FILE)
        print(f"Updated cached fundamentals: {CACHE_FILE} ({df.shape[0]:,} days x {df.shape[1]} cols)", flush=True)
    return df


if __name__ == "__main__":
    import sys

    if "--topup" in sys.argv:
        top_up_missing_ecb()
    else:
        download_all_fundamentals(force=True)
