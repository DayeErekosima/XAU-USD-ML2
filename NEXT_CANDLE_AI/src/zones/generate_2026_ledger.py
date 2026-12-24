"""Generate the complete 2026 Trade-by-Trade Ledger (Live 15-System, 5-Market Roster, $100 @ 5% Risk)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.zones.audit_master_gold_eurusd_portfolio import (
    apply_max_concurrent,
    sim_eurusd_setup_d_3b_exact,
    sim_gold_sell_exact_original,
)
from src.zones.backtest_master_gold_portfolio import sim_buy_c_wicks, sim_buy_h1_systems
from src.zones.report_full_3pair_portfolio import sim_eurusd_4_new_buys, sim_gbpjpy_sell_d3b
from src.zones.test_8_sell_setups import build_h4_schedule
from src.zones.test_buy_wick_cluster_15m_30m import build_h1_schedule
from src.zones.test_multi_asset_expansion import (
    build_h4_sched_generic,
    run_forex_4_buys,
    run_forex_sell_d3b,
)

ROOT = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR")
RAW_DIR = ROOT / "NEXT_CANDLE_AI" / "data" / "raw"
ARTIFACT_PATH = Path("/Users/daye/.gemini/antigravity/brain/d6291748-f1f9-4b63-a7d1-1118ddb5f77b/2026_full_trade_ledger.md")

PRIORITY = {
    "GBPJPY_SELL_D3B": 1,
    "EURUSD_SELL_D3B": 2,
    "EU_BUY_2_SWEEP_GRN": 3,
    "EU_BUY_1_IHS": 4,
    "EU_BUY_3_4PILLAR": 5,
    "EU_BUY_4_24H_BE50": 6,
    "USD_JPY_BUY_4_24H_BE50": 7,
    "USD_JPY_BUY_3_4PILLAR": 8,
    "USD_JPY_BUY_1_IHS": 9,
    "NAS100_SELL_D3B": 10,
    "GOLD_SELL_4SIG": 11,
    "BUY_A_ENG": 12,
    "BUY_C_WICK": 13,
    "BUY_D_IHS": 14,
    "BUY_B_REJ": 15,
}


def dedupe_max1_per_pair(df: pd.DataFrame) -> pd.DataFrame:
    """Strict live parity: max 1 open trade per pair, breaking same-bar ties by priority."""
    if df.empty:
        return df
    d = df.copy()
    d["_prio"] = d["system"].map(lambda s: PRIORITY.get(str(s), 99))
    d = d.sort_values(["entry_ts", "_prio"]).reset_index(drop=True)
    kept = []
    cur_exit = None
    for _, row in d.iterrows():
        if cur_exit is not None and row["entry_ts"] <= cur_exit:
            continue
        kept.append(row)
        cur_exit = row["exit_ts"]
    out = pd.DataFrame(kept).drop(columns=["_prio"]).reset_index(drop=True)
    return out


def main() -> None:
    df4_xau = pd.read_pickle(RAW_DIR / "xauusd_4h.pkl").sort_index()
    df1_xau = pd.read_pickle(RAW_DIR / "xauusd_1h.pkl").sort_index()
    df15_xau = pd.read_pickle(RAW_DIR / "xauusd_15m.pkl").sort_index()
    uj4 = pd.read_pickle(RAW_DIR / "usdjpy_4h.pkl").sort_index()
    uj1 = pd.read_pickle(RAW_DIR / "usdjpy_1h.pkl").sort_index()
    na4 = pd.read_pickle(RAW_DIR / "nas100_4h.pkl").sort_index()
    na1 = pd.read_pickle(RAW_DIR / "nas100_1h.pkl").sort_index()

    # 1. XAU/USD (warm up from 2025-10-01)
    df1_g = df1_xau[df1_xau.index >= "2025-10-01"].copy()
    df15_g = df15_xau[df15_xau.index >= "2025-11-01"].copy()
    g_sell = sim_gold_sell_exact_original(df1_g, df4_xau)
    h4_g = build_h4_schedule(df4_xau, pd.Timestamp("2025-12-01", tz="UTC"), step_h4=18)
    h1_g = build_h1_schedule(df1_g, pd.Timestamp("2025-12-01", tz="UTC"), step_h1=24)
    c4_g = df4_xau["close"].astype(float)
    hb_g = pd.Series(
        (c4_g.ewm(span=20, adjust=False).mean() > c4_g.ewm(span=50, adjust=False).mean()).values,
        index=df4_xau.index + pd.Timedelta(hours=4),
    )
    g_a, g_b, g_d = sim_buy_h1_systems(df1_g, h1_g, hb_g.reindex(df1_g.index, method="ffill").fillna(False).values)
    g_c = sim_buy_c_wicks(df15_g, h1_g, h4_g, hb_g.reindex(df15_g.index, method="ffill").fillna(False).values)
    for bdf in (g_sell, g_a, g_b, g_c, g_d):
        if not bdf.empty:
            bdf["asset"] = "XAU_USD"
    gold_1 = dedupe_max1_per_pair(pd.concat([g_sell, g_a, g_b, g_c, g_d], ignore_index=True))

    # 2. EUR/USD (5 systems)
    eu_sell = sim_eurusd_setup_d_3b_exact()
    eu_buys = sim_eurusd_4_new_buys()
    eu_all = pd.concat([eu_sell] + eu_buys, ignore_index=True)
    eu_all["asset"] = "EUR_USD"
    eu_1 = dedupe_max1_per_pair(eu_all)

    # 3. GBP/JPY (SELL)
    gj_sell = sim_gbpjpy_sell_d3b()
    gj_sell["asset"] = "GBP_JPY"

    # 4. USD/JPY (3 Passing BUYs)
    uj4_s = uj4[["open", "high", "low", "close"]].astype(float) * 10.0
    uj_h4 = build_h4_sched_generic(uj4_s, "2025-12-01", step_h4=18)
    uj_buys = run_forex_4_buys(
        "USD_JPY", uj1[uj1.index >= "2025-10-01"], uj4,
        scale=10.0, ho=0.05, slip=0.02, be_buf=0.02, sl_pct=0.0035, gap_tol=0.05, lim_slip=0.01, h4_sched=uj_h4,
    )
    uj_1 = dedupe_max1_per_pair(
        pd.concat([uj_buys["USD_JPY_BUY_1_IHS"], uj_buys["USD_JPY_BUY_3_4PILLAR"], uj_buys["USD_JPY_BUY_4_24H_BE50"]], ignore_index=True)
    )

    # 5. NAS100 (SELL D3B)
    na_h4 = build_h4_sched_generic(na4[["open", "high", "low", "close"]].astype(float), "2025-12-01", step_h4=18)
    na_sell = run_forex_sell_d3b(
        "NAS100", na1[na1.index >= "2025-10-01"], na4,
        scale=1.0, ho=0.75, slip=0.50, be_buf=0.50, sl_pct=0.0060, part_r=0.70, gap_tol=1.0, h4_sched=na_h4,
    )

    all_t = pd.concat([gold_1, eu_1, gj_sell, uj_1, na_sell], ignore_index=True)
    t26 = all_t[all_t["entry_ts"] >= pd.Timestamp("2026-01-01", tz="UTC")].sort_values("exit_ts").reset_index(drop=True)

    # Simulate exact $100 compounded at 5% risk/trade (ordered by close/exit_ts)
    risk = 0.05
    bal = 100.0
    peak = 100.0
    max_dd = 0.0
    rows_md = []
    monthly: dict[str, dict] = {}

    for idx, r in t26.iterrows():
        bal_before = bal
        pnl = bal_before * risk * float(r["r"])
        bal = max(0.01, bal_before + pnl)
        peak = max(peak, bal)
        dd = (peak - bal) / peak * 100.0
        max_dd = max(max_dd, dd)

        ym = str(r["entry_ts"])[:7]
        if ym not in monthly:
            monthly[ym] = {"n": 0, "w": 0, "r": 0.0, "start_bal": bal_before, "end_bal": bal}
        monthly[ym]["n"] += 1
        monthly[ym]["w"] += 1 if r["r"] > 0 else 0
        monthly[ym]["r"] += float(r["r"])
        monthly[ym]["end_bal"] = bal

        res_str = "WIN" if r["r"] > 0 else "LOSS"
        rows_md.append(
            f"| {idx+1} | `{str(r['entry_ts'])[:16]}` | `{r['asset']}` | {r['side']} | `{r['system']}` | "
            f"`{r['mult']:.2f}x` | {r['hold_h']:.1f}h | **{res_str}** | `{r['r']:+.2f}R` | "
            f"`{pnl:+.2f}` | **`${bal:,.2f}`** | `{dd:.1f}%` |"
        )

    n_tot = len(t26)
    w_tot = int((t26["r"] > 0).sum())
    wr_tot = w_tot / n_tot * 100.0 if n_tot else 0.0
    net_r = float(t26["r"].sum())
    gp = float(t26[t26["r"] > 0]["r"].sum())
    gl = float(-t26[t26["r"] <= 0]["r"].sum())
    pf = gp / gl if gl > 0 else 99.0

    # Build monthly summary table
    m_rows = []
    for ym in sorted(monthly.keys()):
        m = monthly[ym]
        mwr = m["w"] / m["n"] * 100.0 if m["n"] else 0.0
        mpnl = m["end_bal"] - m["start_bal"]
        mpct = (m["end_bal"] / m["start_bal"] - 1.0) * 100.0 if m["start_bal"] > 0 else 0.0
        m_rows.append(
            f"| `{ym}` | {m['n']} | {m['w']}W–{m['n']-m['w']}L ({mwr:.1f}%) | `{m['r']:+.2f}R` | "
            f"`{mpnl:+.2f}` ({mpct:+.1f}%) | **`${m['end_bal']:,.2f}`** |"
        )

    md = [
        "# 2026 Full Trade-by-Trade Ledger (15-System, 5-Market Roster)",
        "",
        "**Settings:** Starting Balance **`$100.00`** · Risk **`5%` per trade** (compounded) · **Max 1 open trade per pair** · Zero ML · Zero look-ahead · Realistic spreads & slippage.",
        "**Markets:** `XAU/USD` (5 rules) · `EUR/USD` (5 rules) · `GBP/JPY` (1 rule) · `USD/JPY` (3 rules) · `NAS100` (1 rule).",
        "",
        "## 2026 Headline Totals (`Jan 1 – Dec 23, 2026`)",
        "",
        f"- **Total Trades**: **`{n_tot}`** (`{n_tot/12:.1f}`/month)",
        f"- **Win Rate**: **`{wr_tot:.1f}%`** (`{w_tot}` Wins / `{n_tot - w_tot}` Losses)",
        f"- **Profit Factor**: **`{pf:.2f}`**",
        f"- **Net Return (R)**: **`{net_r:+.2f}R`**",
        f"- **`$100` Account @ `5%` Risk**: **`$100.00 → ${bal:,.2f}`** (**`+${bal - 100:,.2f}` / `{(bal/100 - 1)*100:+.1f}%`**)",
        f"- **Max Drawdown**: **`{max_dd:.1f}%`**",
        "",
        "## Month-by-Month Summary (2026)",
        "",
        "| Month | Trades | Record (WR) | Net R | Monthly `$` P&L (%) | Ending Balance |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        *m_rows,
        "",
        "## Complete 2026 Trade-by-Trade Ledger",
        "",
        "| # | Entry (UTC) | Market | Side | Rule | Size | Hold | Result | R | `$` P&L (5%) | Running Balance | DD |",
        "| :-: | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *rows_md,
        "",
    ]
    ARTIFACT_PATH.write_text("\n".join(md), encoding="utf-8")
    print(f"WROTE {ARTIFACT_PATH} ({n_tot} trades | {w_tot}W-{n_tot-w_tot}L {wr_tot:.1f}% WR | PF {pf:.2f} | Net {net_r:+.2f}R | $100 -> ${bal:,.2f} | Max DD {max_dd:.1f}%)")
    print("\nMONTHLY SUMMARY:")
    for line in m_rows:
        print(" ", line)


if __name__ == "__main__":
    main()
