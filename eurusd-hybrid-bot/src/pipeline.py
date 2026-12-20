"""Phase 1 pipeline CLI.

Usage (from eurusd-hybrid-bot/):
    python -m src.pipeline download            # OANDA bid/ask M1, M5, M15, H1 (network)
    python -m src.pipeline ticks 2025-10 2026-11  # Dukascopy ticks for a month range (network)
    python -m src.pipeline process             # raw -> processed + quality report (offline)
"""
from __future__ import annotations

import json
import sys
import time

import pandas as pd

from src.config import CFG, REPORTS_DIR, TICKS_DIR
from src.data import cleaning, dukascopy_ticks, oanda_download, quality


def cmd_download() -> None:
    for tf in CFG.timeframes:
        oanda_download.download(tf)


def _months(a: str, b: str):
    return pd.period_range(a, b, freq="M")


def cmd_ticks(a: str, b: str) -> None:
    for p in _months(a, b):
        t0 = time.time()
        dukascopy_ticks.download_month(p.year, p.month)
        print(f"   ({time.time() - t0:.0f}s)", flush=True)


def cmd_process() -> None:
    report: dict = {"generated_utc": pd.Timestamp.now(tz="UTC").isoformat(), "timeframes": {}}
    processed: dict[str, pd.DataFrame] = {}
    for tf in CFG.timeframes:
        raw_p = oanda_download.raw_path(tf)
        if not raw_p.exists():
            print(f"[{tf}] raw missing, skip")
            continue
        df, log = cleaning.build_processed(tf, pd.read_pickle(raw_p))
        processed[tf] = df
        rep = quality.quality_report(df, tf)
        rep["cleaning_log"] = log
        report["timeframes"][tf] = rep
        print(f"[{tf}] processed {len(df):,} rows | median spread {rep['spread_pips']['median']}p | "
              f"intraweek gaps>=1h {rep['intraweek_gaps_ge_1h']}", flush=True)

    # Internal consistency: rebuild higher TFs from M1 and compare to OANDA's own candles
    cons = {}
    if "M1" in processed:
        for tf in ("M5", "M15", "H1"):
            if tf in processed:
                cons[f"M1->{tf}"] = quality.resample_consistency(processed["M1"], processed[tf], CFG.tf_minutes[tf])
    report["resample_consistency"] = cons

    # Cross-source: OANDA M1 vs Dukascopy tick-built M1
    tick_files = sorted(TICKS_DIR.glob("eurusd_ticks_*.pkl"))
    if tick_files and "M1" in processed:
        duka_m1 = pd.concat([dukascopy_ticks.ticks_to_m1(pd.read_pickle(f)) for f in tick_files]).sort_index()
        report["cross_source_oanda_vs_dukascopy"] = quality.cross_source_report(processed["M1"], duka_m1)
        duka_m1.to_pickle(cleaning.PROCESSED_DIR / "eurusd_M1_dukascopy.pkl")

    out = REPORTS_DIR / "phase1_data_quality.json"
    out.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nReport -> {out}")
    print(json.dumps({k: report[k] for k in ("resample_consistency",)}, indent=2))
    if "cross_source_oanda_vs_dukascopy" in report:
        print(json.dumps(report["cross_source_oanda_vs_dukascopy"], indent=2))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "process"
    if cmd == "download":
        cmd_download()
    elif cmd == "ticks":
        cmd_ticks(sys.argv[2], sys.argv[3])
    elif cmd == "ticks-range":
        dukascopy_ticks.download_range(sys.argv[2], sys.argv[3])
    elif cmd == "process":
        cmd_process()
    else:
        raise SystemExit(__doc__)
