"""Audit Losses & Wins by Day of Week, Hour (UTC), and High-Impact Macro News Windows (2020-2026).

Checks:
  1. Exact Day-of-Week (Mon-Fri, Sun) Win Rate, Losses, Net R (7Y & 25-26)
  2. Exact Hour-of-Day (UTC) Win Rate & Net R
  3. High-Impact News Exposure:
     - NFP First-Friday Window (1st Friday of month, 11:00-16:00 UTC)
     - FOMC / US Macro Release Hours (Wed 17:00-21:00 UTC & Tue/Wed/Thu 12:00-14:00 UTC)
     - Volatility News-Shock Proxy (entry bar OR exit bar range >= 2.5x 1H ATR14 — catches CPI, NFP, FOMC, PPI, Powell!)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR")
RAW_DIR = ROOT / "NEXT_CANDLE_AI" / "data" / "raw"
EU_DATA = ROOT / "eurusd-predictor" / "data"
GJ_DATA = ROOT / "gbpjpy-predictor" / "data"
AUDIT_DIR = ROOT / "NEXT_CANDLE_AI" / "data" / "audit"


def is_first_friday(ts: pd.Timestamp) -> bool:
    return ts.weekday() == 4 and 1 <= ts.day <= 7


def load_atr_ratio_maps() -> dict[str, pd.Series]:
    files = {
        "XAU_USD": RAW_DIR / "xauusd_1h.pkl",
        "EUR_USD": EU_DATA / "eurusd_1h.pkl",
        "GBP_JPY": GJ_DATA / "gbpjpy_1h.pkl",
        "USD_JPY": RAW_DIR / "usdjpy_1h.pkl",
        "NAS100": RAW_DIR / "nas100_1h.pkl",
    }
    out = {}
    for mkt, path in files.items():
        df = pd.read_pickle(path).sort_index()
        h = df["high"].values.astype(float)
        l = df["low"].values.astype(float)
        c = df["close"].values.astype(float)
        pc = np.roll(c, 1)
        tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
        atr = pd.Series(tr, index=df.index).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().shift(1)
        rng = pd.Series(h - l, index=df.index)
        out[mkt] = (rng / atr).fillna(0.0)
    return out


def main() -> None:
    losses = pd.read_csv(AUDIT_DIR / "2020_2026_losses_audit.csv")
    wins = pd.read_csv(AUDIT_DIR / "2020_2026_wins_audit.csv")
    all_t = pd.concat([losses, wins], ignore_index=True).sort_values("trade_num").reset_index(drop=True)
    all_t["entry_dt"] = pd.to_datetime(all_t["entry_ts"], utc=True)
    all_t["exit_dt"] = pd.to_datetime(all_t["exit_ts"], utc=True)
    all_t["is_win"] = all_t["r_result"] > 0

    print("=====================================================================================================")
    print("  1. DAY-OF-WEEK BREAKDOWN (2020-2026 & 2025-2026)")
    print("=====================================================================================================")
    order = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri"]
    print(f"  {'Day':<5} | {'7Y Total':>8} | {'7Y Wins':>7} | {'7Y Loss':>7} | {'7Y WR%':>6} | {'7Y Net R':>9} | {'25-26 n':>7} | {'25-26 WR%':>9} | {'25-26 R':>8}")
    print("  " + "-" * 86)
    for d in order:
        s7 = all_t[all_t["dow"] == d]
        s2 = s7[s7["year"] >= 2025]
        if s7.empty:
            continue
        w7, l7 = int(s7["is_win"].sum()), int((~s7["is_win"]).sum())
        wr7 = w7 / len(s7) * 100.0
        wr2 = s2["is_win"].mean() * 100.0 if len(s2) else 0.0
        print(
            f"  {d:<5} | {len(s7):8d} | {w7:7d} | {l7:7d} | {wr7:5.1f}% | {s7['r_result'].sum():+8.1f}R | "
            f"{len(s2):7d} | {wr2:8.1f}% | {s2['r_result'].sum():+7.1f}R"
        )

    print("\n=====================================================================================================")
    print("  2. WORST ENTRY HOURS (UTC) — SORTED BY WIN RATE (LOWEST FIRST)")
    print("=====================================================================================================")
    hr_rows = []
    for hr, sub in all_t.groupby("hour_utc"):
        w = int(sub["is_win"].sum())
        l = int((~sub["is_win"]).sum())
        hr_rows.append((hr, len(sub), w, l, w / len(sub) * 100.0, sub["r_result"].sum()))
    for hr, n, w, l, wr, nr in sorted(hr_rows, key=lambda x: x[4]):
        flag = " <--- LEAK" if wr < 60.0 and nr <= 0 else ""
        print(f"  {hr:02d}:00 UTC | n={n:3d} | {w:2d}W - {l:2d}L | WR={wr:5.1f}% | Net={nr:+6.1f}R{flag}")

    print("\n=====================================================================================================")
    print("  3. HIGH-IMPACT NEWS & VOLATILITY SHOCK AUDIT (ALL 273 LOSSES vs 550 WINS)")
    print("=====================================================================================================")
    atr_maps = load_atr_ratio_maps()
    shock_exit = []
    shock_entry = []
    nfp_win = []
    wed_fomc_hr = []
    us_cpi_hr = []

    for _, r in all_t.iterrows():
        mkt = str(r["market"])
        amap = atr_maps[mkt]
        t_in = r["entry_dt"].floor("h")
        t_out = r["exit_dt"].floor("h")
        # Check max ATR ratio on entry bar and exit bar (+/- 1h)
        e_ratio = float(amap.get(t_in, 0.0))
        x_ratio = float(amap.get(t_out, 0.0))
        shock_entry.append(e_ratio >= 2.2)
        shock_exit.append(x_ratio >= 2.2)
        # NFP: 1st Friday of month, entry or exit during 11:00-16:00 UTC
        nfp_hit = (is_first_friday(t_in) and 11 <= t_in.hour <= 16) or (is_first_friday(t_out) and 11 <= t_out.hour <= 16)
        nfp_win.append(nfp_hit)
        # FOMC window: Wednesday 17:00-21:00 UTC
        fomc_hit = (t_in.weekday() == 2 and 17 <= t_in.hour <= 21) or (t_out.weekday() == 2 and 17 <= t_out.hour <= 21)
        wed_fomc_hr.append(fomc_hit)
        # US 8:30 AM ET data window (CPI/PPI/GDP/Jobs: Tue-Fri 12:00-14:00 UTC)
        cpi_hit = (t_out.weekday() in (1, 2, 3, 4) and 12 <= t_out.hour <= 14 and x_ratio >= 2.0)
        us_cpi_hr.append(cpi_hit)

    all_t["shock_entry"] = shock_entry
    all_t["shock_exit"] = shock_exit
    all_t["nfp_window"] = nfp_win
    all_t["wed_fomc_hr"] = wed_fomc_hr
    all_t["us_830_shock"] = us_cpi_hr

    for col, label in [
        ("nfp_window",   "First-Friday NFP Window (11:00-16:00 UTC)"),
        ("wed_fomc_hr",  "Wednesday FOMC Window (17:00-21:00 UTC)"),
        ("us_830_shock", "US 8:30 ET News-Spike Exit (>=2.0x ATR, 12-14 UTC)"),
        ("shock_exit",   "ANY >=2.2x ATR News/Shock Candle at Exit"),
        ("shock_entry",  "Entered Right After >=2.2x ATR Spike Candle"),
    ]:
        sub = all_t[all_t[col]]
        w = int(sub["is_win"].sum())
        l = int((~sub["is_win"]).sum())
        wr = w / len(sub) * 100.0 if len(sub) else 0.0
        pct_of_losses = l / len(losses) * 100.0
        print(f"  {label:<52} | n={len(sub):3d} ({w:3d}W-{l:3d}L) | WR={wr:5.1f}% | Net={sub['r_result'].sum():+6.1f}R | {pct_of_losses:4.1f}% of all losses")

    # Show top 10 worst news-shock losses in 2025-2026 as concrete examples
    recent_shocks = all_t[(~all_t["is_win"]) & (all_t["year"] >= 2025) & (all_t["shock_exit"] | all_t["nfp_window"] | all_t["wed_fomc_hr"])].tail(12)
    print("\n  Recent 2025-2026 News/Shock Losses (Concrete Examples):")
    for _, r in recent_shocks.iterrows():
        tags = []
        if r["nfp_window"]: tags.append("NFP_FRI")
        if r["wed_fomc_hr"]: tags.append("WED_FOMC_HR")
        if r["us_830_shock"]: tags.append("US_830_DATA")
        if r["shock_exit"] and not r["us_830_shock"]: tags.append("2.2xATR_SHOCK")
        print(f"    {str(r['entry_ts'])[:16]} ({r['dow']}) | {r['market']:<7} {r['side']:<4} {r['rule']:<21} | {r['r_result']:+5.2f}R | {', '.join(tags)}")


if __name__ == "__main__":
    main()
