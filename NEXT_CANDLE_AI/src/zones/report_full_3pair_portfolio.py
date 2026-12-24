"""Complete 3-Pair Portfolio Report (XAU/USD + EUR/USD + GBP/JPY) — Max 1 Open Trade Per Pair.

Strictly causal, zero ML, zero look-ahead, realistic spreads & slippage:
  - XAU/USD: $0.35 spread + $0.15/side slip (5 Systems: 1 SELL + 4 BUY)
  - EUR/USD: 1.0 pip spread + 0.2 pip/side slip (1 SELL + 4 New Proven BUY Systems)
  - GBP/JPY: 2.5 pips spread + 0.5 pip/side slip (1 SELL: Setup D + Rule 3B)

Reports:
  - Per-system trade count, Win Rate, PF, Net R (2020-2026 & 2025-2026)
  - Portfolio A: Currently LIVE 7-System Setup (Gold 5 + EUR/USD SELL + GBP/JPY SELL)
  - Portfolio B: Upgraded 11-System Setup (+ 4 Proven EUR/USD BUY Rules)
  - Exact $100 compounded account growth (2025->2026 and 2020->2026 at 1%, 2%, 3%, 5% risk)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATASETS_DIR
from src.zones.audit_master_gold_eurusd_portfolio import (
    apply_max_concurrent,
    sim_eurusd_setup_d_3b_exact,
    sim_gold_sell_exact_original,
)
from src.zones.backtest_master_gold_portfolio import sim_buy_c_wicks, sim_buy_h1_systems
from src.zones.h4_sr_engine import ZoneConfig, detect_h4_zones_at, detect_swing_points
from src.zones.test_8_sell_setups import _touch_zone, build_h4_schedule, compute_1h_indicators
from src.zones.test_buy_wick_cluster_15m_30m import build_h1_schedule
from src.zones.test_eurusd_bull_bos import build_bos_mask
from src.zones.test_eurusd_end_of_trend_ihs import detect_end_of_trend_ihs
from src.zones.test_eurusd_sellside_sweep import build_sweep_mask


ROOT = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR")
EU_DATA = ROOT / "eurusd-predictor" / "data"
GJ_DATA = ROOT / "gbpjpy-predictor" / "data"


def sim_gbpjpy_sell_d3b() -> pd.DataFrame:
    """Exact audited GBP/JPY Row C: Setup D + Rule 3B (SL 0.45%, 50% @ +0.70R + BE, TP 2.5R)."""
    df4 = pd.read_pickle(GJ_DATA / "gbpjpy_4h.pkl").sort_index()
    df1 = pd.read_pickle(GJ_DATA / "gbpjpy_1h.pkl").sort_index()
    df4_s = df4[["open", "high", "low", "close"]].astype(float) * 10.0
    df1_s = df1[df1.index >= "2019-10-01"][["open", "high", "low", "close"]].astype(float) * 10.0

    ind = compute_1h_indicators(df1_s, df4_s)
    o, h, l, c, ts = ind["o"], ind["h"], ind["l"], ind["c"], ind["ts"]
    p_o, p_c, atr1 = ind["p_o"], ind["p_c"], ind["atr1"]
    rng, body = np.maximum(h - l, 1e-6), np.abs(c - o)
    med_b = pd.Series(body).rolling(20).median().shift(1).values
    sl12 = pd.Series(l).rolling(12).min().shift(1).values
    be = (p_c > p_o) & (c < o) & (o >= p_c - 0.05) & (c <= p_o)
    be[:50] = False

    cfg = ZoneConfig(swing_left=6, swing_right=6, cluster_eps_atr=0.35, max_cluster_width_atr=0.70, lookback_bars=1000)
    start_h4 = max(cfg.lookback_bars, int(np.searchsorted(df4_s.index, pd.Timestamp("2020-01-01", tz="UTC"))) - 18)
    st, sz, sa = [], [], []
    for t in range(start_h4, len(df4_s), 18):
        zdf, _, win = detect_h4_zones_at(df4_s, as_of_idx=t, cfg=cfg)
        st.append(df4_s.index[t] + pd.Timedelta(hours=4))
        sz.append(zdf)
        sa.append(float(win["atr_14"].iloc[-1]))

    at_h4 = np.zeros(len(df1_s), dtype=bool)
    at_sup_brk = np.zeros(len(df1_s), dtype=bool)
    sp = 0
    for i in range(50, len(df1_s) - 2):
        if ts[i].year < 2020: continue
        while sp + 1 < len(st) and st[sp + 1] <= ts[i]: sp += 1
        if st[sp] > ts[i] or sz[sp].empty or not np.isfinite(sa[sp]): continue
        tol = 0.20 * sa[sp]
        for _, z in sz[sp].iterrows():
            if z["status"] != "active": continue
            if _touch_zone(i, ind, z, tol):
                at_h4[i] = True
                if z["zone_type"] == "support" and c[i] < (float(z["zone_low"]) - 0.10 * atr1[i]):
                    at_sup_brk[i] = True

    rule_3b = be & at_h4 & (body >= 1.2 * med_b) & (((c - l) / rng) <= 0.20) & (c < (sl12 - 0.10 * atr1))
    sig = (be & at_sup_brk) | rule_3b

    ho, slip, be_buf = 0.125, 0.05, 0.05
    rows = []
    i, n = 60, len(df1_s) - 2
    while i < n:
        if ts[i].year < 2020 or not sig[i]:
            i += 1
            continue
        entry = o[i + 1] - ho - slip
        sd = entry * 0.0045
        sl, tp, p_px = entry + sd, entry - 2.5 * sd, entry - 0.70 * sd
        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        ej = min(n, i + 1 + 72)
        ep = None
        for j in range(i + 1, ej + 1):
            if (h[j] + ho) >= cur_sl: ep = cur_sl + slip; ej = j; break
            if (l[j] + ho) <= tp: ep = tp; ej = j; break
            if not p_done and (l[j] + ho) <= p_px:
                real_r += 0.35; rem = 0.5; p_done = True; cur_sl = entry - be_buf
        if ep is None: ep = c[ej] + ho + slip
        rows.append({
            "system": "GBPJPY_SELL_D3B", "asset": "GBP_JPY", "side": "SELL",
            "entry_ts": ts[i + 1], "exit_ts": ts[ej],
            "year": int(ts[i].year), "r": real_r + rem * ((entry - ep) / sd),
            "mult": 1.0, "hold_h": float(ej - (i + 1) + 1),
        })
        i = ej + 1
    return pd.DataFrame(rows)


def sim_eurusd_4_new_buys() -> list[pd.DataFrame]:
    """Simulate the 4 newly proven EUR/USD BUY rules on 2020-2026."""
    eu4 = pd.read_pickle(EU_DATA / "eurusd_4h.pkl").sort_index()
    eu1 = pd.read_pickle(EU_DATA / "eurusd_1h.pkl").sort_index()
    eu4_s = eu4[["open", "high", "low", "close"]].astype(float) * 1000.0
    eu1_s = eu1[eu1.index >= "2019-10-01"][["open", "high", "low", "close"]].astype(float) * 1000.0

    o, h, l, c = eu1_s["open"].values, eu1_s["high"].values, eu1_s["low"].values, eu1_s["close"].values
    ts = eu1_s.index
    p_o, p_l, p_c = np.roll(o, 1), np.roll(l, 1), np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - p_c), np.abs(l - p_c)))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    lw = np.minimum(o, c) - l
    med_b = pd.Series(body).rolling(20).median().shift(1).values
    lo24 = pd.Series(l).rolling(24).min().shift(1).values

    # Causal >=2 Prior Lower Lows & HL
    sw = detect_swing_points(eu1_s, left=4, right=4)
    sl_df = sw[sw["swing_type"] == "support"].sort_values("confirmed_idx").reset_index(drop=True)
    in_ll2 = np.zeros(len(eu1_s), dtype=bool)
    hl_conf = np.zeros(len(eu1_s), dtype=bool)
    c_idx, s_px = sl_df["confirmed_idx"].values, sl_df["wick_extreme"].values
    ptr = -1
    for i in range(len(eu1_s)):
        while ptr + 1 < len(c_idx) and c_idx[ptr + 1] <= i: ptr += 1
        if ptr >= 1 and s_px[ptr] > s_px[ptr - 1]: hl_conf[i] = True
        if ptr >= 2 and s_px[ptr - 2] > s_px[ptr - 1] > s_px[ptr]: in_ll2[i] = True

    # BUY 1: >=2 Lower Lows + 1H Inverse H&S
    ihs_df = detect_end_of_trend_ihs(eu1_s, min_prior_ll=2)
    m_ihs = np.zeros(len(eu1_s), dtype=bool)
    for _, r in ihs_df.iterrows():
        bi = int(r["break_idx"])
        if 50 <= bi < len(eu1_s) - 2: m_ihs[bi] = True

    # BUY 2: >=2 Lower Lows + Major 6L/6R Sweep + Green Close
    sw6 = build_sweep_mask(eu1_s, 6, 6, atr, lw, rng)
    m_sw_grn = sw6 & in_ll2 & (c > o)

    # BUY 3: 4-Pillar Strict SMC (LIQ + STR + Displacement + LOC)
    sw4 = build_sweep_mask(eu1_s, 4, 4, atr, lw, rng)
    daily_low = eu1_s["low"].resample("1D").min().shift(1)
    pdl = daily_low.reindex(ts.floor("1D")).values
    pdl_reclaim = np.isfinite(pdl) & (l < pdl - 0.05 * atr) & (c > pdl) & ((lw / rng) >= 0.40)
    liq_6h = pd.Series((sw4 | pdl_reclaim).astype(int)).rolling(6, min_periods=1).max().values > 0.5
    bos4 = build_bos_mask(eu1_s, 4, 4, atr, body, rng, med_b, strict_big=False)
    str_p = bos4 | hl_conf
    disp = (c > o) & (body >= 1.2 * med_b) & ((body / rng) >= 0.60) & (((h - c) / rng) <= 0.25)

    cfg = ZoneConfig(swing_left=6, swing_right=6, cluster_eps_atr=0.35, max_cluster_width_atr=0.70, lookback_bars=1000)
    start_h4 = max(cfg.lookback_bars, int(np.searchsorted(eu4_s.index, pd.Timestamp("2020-01-01", tz="UTC"))) - 24)
    st, sz, sa = [], [], []
    for t in range(start_h4, len(eu4_s), 24):
        zdf, _, win = detect_h4_zones_at(eu4_s, as_of_idx=t, cfg=cfg)
        st.append(eu4_s.index[t] + pd.Timedelta(hours=4))
        sz.append(zdf)
        sa.append(float(win["atr_14"].iloc[-1]))

    loc_p = np.zeros(len(eu1_s), dtype=bool)
    active_fvgs: list[tuple[int, float, float]] = []
    sp = 0
    for i in range(50, len(eu1_s)):
        while sp + 1 < len(st) and st[sp + 1] <= ts[i]: sp += 1
        if st[sp] <= ts[i] and not sz[sp].empty and np.isfinite(sa[sp]):
            tol = 0.25 * sa[sp]
            for _, z in sz[sp].iterrows():
                if z["status"] == "active" and z["zone_type"] == "support":
                    if l[i] <= float(z["zone_high"]) + tol and h[i] >= float(z["zone_low"]) - tol:
                        loc_p[i] = True; break
        kept = []
        for ci, flo, fhi in active_fvgs:
            if (i - ci) > 24: continue
            if l[i] <= fhi and c[i] >= flo: loc_p[i] = True
            if c[i] >= flo: kept.append((ci, flo, fhi))
        active_fvgs = kept
        if h[i - 2] < l[i] and (l[i] - h[i - 2]) >= 0.15 * atr[i]:
            active_fvgs.append((i, float(h[i - 2]), float(l[i])))

    m_4p = liq_6h & str_p & disp & loc_p

    # BUY 4: 24h Low Sweep + Solid 1H BE + 50% Pullback Retest
    base_be = (p_c < p_o) & (c > o) & (o <= p_c + 0.05) & (c >= p_o)
    solid_be = base_be & ((body / rng) >= 0.60) & (((h - c) / rng) <= 0.25)
    m_sw24_be = solid_be & (np.minimum(l, p_l) < lo24) & (c > lo24)

    def run_eu(sys_id: str, mask: np.ndarray, retrace: float | None = None) -> pd.DataFrame:
        ho, slip, be_buf = 0.05, 0.02, 0.02
        rows = []
        i, n = 50, len(eu1_s) - 2
        while i < n:
            if ts[i].year < 2020 or not mask[i]:
                i += 1
                continue
            if retrace is None:
                fill_j = i + 1
                entry = o[fill_j] + ho + slip
                same_tp = True
            else:
                lim_px = c[i] - retrace * (c[i] - o[i])
                fill_j = None
                for k in range(i + 1, min(n, i + 1 + 4)):
                    if (l[k] + ho) <= lim_px:
                        fill_j = k; break
                if fill_j is None:
                    i += 1; continue
                entry = lim_px + 0.01
                same_tp = False
            sd = entry * 0.0025
            sl, tp, p_px = entry - sd, entry + 2.5 * sd, entry + 0.70 * sd
            p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
            ej = min(n, fill_j + 72)
            ep = None
            if not same_tp:
                if (l[fill_j] - ho) <= cur_sl: ep = cur_sl - slip; ej = fill_j
                start_j = fill_j + 1
            else:
                start_j = fill_j
            if ep is None:
                for j in range(start_j, ej + 1):
                    blo, bhi = l[j] - ho, h[j] - ho
                    if blo <= cur_sl: ep = cur_sl - slip; ej = j; break
                    if bhi >= tp: ep = tp; ej = j; break
                    if not p_done and bhi >= p_px:
                        real_r += 0.35; rem = 0.5; p_done = True; cur_sl = entry + be_buf
            if ep is None: ep = c[ej] - ho - slip
            rows.append({
                "system": sys_id, "asset": "EUR_USD", "side": "BUY",
                "entry_ts": ts[fill_j], "exit_ts": ts[ej],
                "year": int(ts[i].year), "r": real_r + rem * ((ep - entry) / sd),
                "mult": 1.0, "hold_h": float(ej - fill_j + 1),
            })
            i = ej + 1
        return pd.DataFrame(rows)

    return [
        run_eu("EU_BUY_1_IHS", m_ihs, None),
        run_eu("EU_BUY_2_SWEEP_GRN", m_sw_grn, None),
        run_eu("EU_BUY_3_4PILLAR", m_4p, None),
        run_eu("EU_BUY_4_24H_BE50", m_sw24_be, 0.50),
    ]


def fmt(g: pd.DataFrame) -> str:
    if g.empty: return "n=  0"
    wr = (g["r"] > 0).mean() * 100.0
    gp, gl = g[g["r"] > 0]["r"].sum(), -g[g["r"] <= 0]["r"].sum()
    pf = gp / gl if gl > 0 else 99.0
    eq = g.sort_values("exit_ts")["r"].cumsum().values
    dd = float(np.max(np.maximum.accumulate(np.insert(eq, 0, 0.0)) - np.insert(eq, 0, 0.0)))
    return f"n={len(g):3d} WR={wr:5.1f}% PF={pf:4.2f} Net={g['r'].sum():+6.1f}R DD={dd:4.1f}R"


def compound(g: pd.DataFrame, start: float = 100.0, risks=(1.0, 2.0, 3.0, 5.0)) -> str:
    gs = g.sort_values("exit_ts")
    out = []
    for rp in risks:
        bal, peak, dd = start, start, 0.0
        for r_val in gs["r"].values:
            bal = max(0.01, bal * (1.0 + (rp / 100.0) * r_val))
            peak = max(peak, bal)
            dd = max(dd, (peak - bal) / peak * 100.0)
        out.append(f"{rp:.0f}% -> ${bal:,.2f} (DD {dd:.1f}%)")
    return " | ".join(out)


def main() -> None:
    raw = DATASETS_DIR.parent / "raw"
    df4_full = pd.read_pickle(raw / "xauusd_4h.pkl").sort_index()
    df1_full = pd.read_pickle(raw / "xauusd_1h.pkl").sort_index()
    df1_20 = df1_full[df1_full.index >= "2019-10-01"].copy()
    df15_20 = pd.read_pickle(raw / "xauusd_15m.pkl").sort_index()
    df15_20 = df15_20[df15_20.index >= "2019-10-01"].copy()

    c4 = df4_full["close"].astype(float)
    h4_bull_s = (c4.ewm(span=20, adjust=False).mean() > c4.ewm(span=50, adjust=False).mean()).astype(int)
    h4_bull_s.index = df4_full.index + pd.Timedelta(hours=4)
    h4_bull_1h = h4_bull_s.reindex(df1_20.index, method="ffill").fillna(0).values > 0.5
    h4_bull_15 = h4_bull_s.reindex(df15_20.index, method="ffill").fillna(0).values > 0.5

    print("Running full 3-pair portfolio simulation (Max 1 open trade per pair)...")
    gold_sell = sim_gold_sell_exact_original(df1_full, df4_full)
    gold_sell = gold_sell[gold_sell["year"] >= 2020].copy()

    h4_sched = build_h4_schedule(df4_full, pd.Timestamp("2020-01-01", tz="UTC"), step_h4=18)
    h1_sched = build_h1_schedule(df1_20, pd.Timestamp("2020-01-01", tz="UTC"), step_h1=24)
    buy_a, buy_b, buy_d = sim_buy_h1_systems(df1_20, h1_sched, h4_bull_1h)
    buy_c = sim_buy_c_wicks(df15_20, h1_sched, h4_sched, h4_bull_15)
    for bdf in (buy_a, buy_b, buy_c, buy_d):
        bdf["asset"] = "XAU_USD"

    # Max 1 open trade on Gold
    gold_max1 = apply_max_concurrent(pd.concat([gold_sell, buy_a, buy_b, buy_c, buy_d], ignore_index=True), 1)

    # EUR/USD SELL (already Max 1) + 4 new EUR/USD BUYs (combined Max 1 on EUR/USD)
    eu_sell = sim_eurusd_setup_d_3b_exact()
    eu_sell = eu_sell[eu_sell["year"] >= 2020].copy()
    eu_buys = sim_eurusd_4_new_buys()
    eu_all_max1 = apply_max_concurrent(pd.concat([eu_sell, *eu_buys], ignore_index=True), 1)

    # GBP/JPY SELL (already Max 1)
    gj_sell = sim_gbpjpy_sell_d3b()

    port_live7 = pd.concat([gold_max1, eu_sell, gj_sell], ignore_index=True).sort_values("exit_ts")
    port_full11 = pd.concat([gold_max1, eu_all_max1, gj_sell], ignore_index=True).sort_values("exit_ts")

    print("\n" + "=" * 116)
    print("PER-PAIR SUMMARY (MAX 1 OPEN TRADE PER PAIR)")
    print("=" * 116)
    print(f"  XAU/USD (5 Systems: 1 SELL + 4 BUY)  | 7Y: {fmt(gold_max1)} ({len(gold_max1)/84:.1f}/mo) | 25-26: {fmt(gold_max1[gold_max1.year>=2025])} ({len(gold_max1[gold_max1.year>=2025])/24:.1f}/mo)")
    print(f"  EUR/USD (LIVE: SELL Only)            | 7Y: {fmt(eu_sell)} ({len(eu_sell)/84:.1f}/mo) | 25-26: {fmt(eu_sell[eu_sell.year>=2025])} ({len(eu_sell[eu_sell.year>=2025])/24:.1f}/mo)")
    print(f"  EUR/USD (UPGRADED: 1 SELL + 4 BUY)   | 7Y: {fmt(eu_all_max1)} ({len(eu_all_max1)/84:.1f}/mo) | 25-26: {fmt(eu_all_max1[eu_all_max1.year>=2025])} ({len(eu_all_max1[eu_all_max1.year>=2025])/24:.1f}/mo)")
    print(f"  GBP/JPY (LIVE: SELL Only)            | 7Y: {fmt(gj_sell)} ({len(gj_sell)/84:.1f}/mo) | 25-26: {fmt(gj_sell[gj_sell.year>=2025])} ({len(gj_sell[gj_sell.year>=2025])/24:.1f}/mo)")

    for title, pdf in [
        ("PORTFOLIO A: CURRENTLY LIVE 7-SYSTEM SETUP (XAU 5 + EU SELL + GJ SELL | Max 1/Pair)", port_live7),
        ("PORTFOLIO B: FULL 11-SYSTEM SETUP (+ 4 NEW EUR/USD BUY RULES | Max 1/Pair)",          port_full11),
    ]:
        p25 = pdf[pdf["year"] >= 2025]
        print("\n" + "=" * 116)
        print(title)
        print("=" * 116)
        print(f"  2020-2026 (7 Yrs) : {fmt(pdf)}  ({len(pdf)/84:.1f} trades/mo)")
        print(f"  2025-2026 (2 Yrs) : {fmt(p25)}  ({len(p25)/24:.1f} trades/mo)")
        print(f"  $100 Growth (2025 -> 2026): {compound(p25)}")
        print(f"  $100 Growth (2020 -> 2026): {compound(pdf)}")


if __name__ == "__main__":
    main()
