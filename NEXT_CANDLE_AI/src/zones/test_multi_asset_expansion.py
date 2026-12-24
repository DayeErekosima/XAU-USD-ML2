"""Comprehensive Multi-Asset Expansion Backtest (2020-2026 & 2025-2026).

Strictly causal, zero ML, zero look-ahead, realistic per-asset spreads & slippage, Max 1 open trade per pair.
Tests:
  1. GBP/JPY    : 4 Proven EUR/USD BUY rules (+ existing verified GBP/JPY SELL D+3B)
  2. GBP/USD    : Forex SELL (Setup D + Rule 3B) + 4 Proven EUR/USD BUY rules
  3. USD/JPY    : Forex SELL (Setup D + Rule 3B) + 4 Proven EUR/USD BUY rules
  4. NAS100_USD : Forex SELL & 4 BUY rules + Gold 5-System Suite (SELL 4-Sig + BUY A/B/C/D)
  5. XAG_USD    : Gold 5-System Suite (SELL 4-Sig + BUY A/B/C/D, scaled for Silver volatility)

Evaluates every rule against the strict >=60% WR & PF >= 1.10 bar, then combines all
PASSING rules with the existing 11-System (XAU/USD + EUR/USD + GBP/JPY) baseline to show
total trade frequency and exact $100 compounded account growth (2025->2026 & 2020->2026).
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
from src.zones.head_and_shoulders import HSConfig, detect_head_and_shoulders
from src.zones.inverse_head_and_shoulders import IHSConfig, detect_inverse_head_and_shoulders
from src.zones.report_full_3pair_portfolio import (
    sim_eurusd_4_new_buys,
    sim_gbpjpy_sell_d3b,
)
from src.zones.test_8_sell_setups import _touch_zone, build_h4_schedule, compute_1h_indicators
from src.zones.test_buy_wick_cluster_15m_30m import build_h1_schedule
from src.zones.test_eurusd_bull_bos import build_bos_mask
from src.zones.test_eurusd_end_of_trend_ihs import detect_end_of_trend_ihs
from src.zones.test_eurusd_sellside_sweep import build_sweep_mask


ROOT = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR")
RAW_DIR = ROOT / "NEXT_CANDLE_AI" / "data" / "raw"
GJ_DATA = ROOT / "gbpjpy-predictor" / "data"


def summarize(df: pd.DataFrame, min_year: int) -> dict[str, float]:
    if df is None or df.empty:
        return {"n": 0, "wr": 0.0, "pf": 0.0, "net": 0.0, "dd": 0.0}
    g = df[df["year"] >= min_year]
    if g.empty:
        return {"n": 0, "wr": 0.0, "pf": 0.0, "net": 0.0, "dd": 0.0}
    wr = float((g["r"] > 0).mean() * 100.0)
    gp = float(g[g["r"] > 0]["r"].sum())
    gl = float(-g[g["r"] <= 0]["r"].sum())
    pf = gp / gl if gl > 0 else 99.0
    eq = g.sort_values("exit_ts")["r"].cumsum().values
    eq0 = np.insert(eq, 0, 0.0)
    dd = float(np.max(np.maximum.accumulate(eq0) - eq0))
    return {"n": int(len(g)), "wr": wr, "pf": pf, "net": float(g["r"].sum()), "dd": dd}


def compound_100(g: pd.DataFrame, risk: float, start: float = 100.0) -> tuple[float, float]:
    if g is None or g.empty:
        return start, 0.0
    gs = g.sort_values("exit_ts")
    bal, peak, dd = start, start, 0.0
    for r_val in gs["r"].values:
        bal = max(0.01, bal * (1.0 + risk * float(r_val)))
        peak = max(peak, bal)
        dd = max(dd, (peak - bal) / peak * 100.0)
    return bal, dd


def build_h4_sched_generic(df4_s: pd.DataFrame, start_ts: str = "2020-01-01", step_h4: int = 18):
    cfg = ZoneConfig(swing_left=6, swing_right=6, cluster_eps_atr=0.35, max_cluster_width_atr=0.70, lookback_bars=1000)
    idx0 = int(np.searchsorted(df4_s.index, pd.Timestamp(start_ts, tz="UTC")))
    start_h4 = max(min(cfg.lookback_bars, len(df4_s) - 1), idx0 - step_h4)
    st, sz, sa = [], [], []
    for t in range(start_h4, len(df4_s), step_h4):
        zdf, _, win = detect_h4_zones_at(df4_s, as_of_idx=t, cfg=cfg)
        st.append(df4_s.index[t] + pd.Timedelta(hours=4))
        sz.append(zdf)
        sa.append(float(win["atr_14"].iloc[-1]))
    return st, sz, sa


def run_forex_sell_d3b(
    asset: str,
    df1: pd.DataFrame,
    df4: pd.DataFrame,
    scale: float,
    ho: float,
    slip: float,
    be_buf: float,
    sl_pct: float,
    part_r: float = 0.70,
    gap_tol: float = 0.05,
    h4_sched=None,
) -> pd.DataFrame:
    df4_s = df4[["open", "high", "low", "close"]].astype(float) * scale
    df1_s = df1[df1.index >= "2019-10-01"][["open", "high", "low", "close"]].astype(float) * scale

    ind = compute_1h_indicators(df1_s, df4_s)
    o, h, l, c, ts = ind["o"], ind["h"], ind["l"], ind["c"], ind["ts"]
    p_o, p_c, atr1 = ind["p_o"], ind["p_c"], ind["atr1"]
    rng, body = np.maximum(h - l, 1e-6), np.abs(c - o)
    med_b = pd.Series(body).rolling(20).median().shift(1).values
    sl12 = pd.Series(l).rolling(12).min().shift(1).values
    be = (p_c > p_o) & (c < o) & (o >= p_c - gap_tol) & (c <= p_o)
    be[:50] = False

    if h4_sched is None:
        st, sz, sa = build_h4_sched_generic(df4_s, "2020-01-01", step_h4=18)
    else:
        st, sz, sa = h4_sched

    at_h4 = np.zeros(len(df1_s), dtype=bool)
    at_sup_brk = np.zeros(len(df1_s), dtype=bool)
    sp = 0
    for i in range(50, len(df1_s) - 2):
        if ts[i].year < 2020:
            continue
        while sp + 1 < len(st) and st[sp + 1] <= ts[i]:
            sp += 1
        if st[sp] > ts[i] or sz[sp].empty or not np.isfinite(sa[sp]):
            continue
        tol = 0.20 * sa[sp]
        for _, z in sz[sp].iterrows():
            if z["status"] != "active":
                continue
            if _touch_zone(i, ind, z, tol):
                at_h4[i] = True
                if z["zone_type"] == "support" and c[i] < (float(z["zone_low"]) - 0.10 * atr1[i]):
                    at_sup_brk[i] = True

    rule_3b = be & at_h4 & (body >= 1.2 * med_b) & (((c - l) / rng) <= 0.20) & (c < (sl12 - 0.10 * atr1))
    sig = (be & at_sup_brk) | rule_3b

    rows = []
    i, n = 60, len(df1_s) - 2
    while i < n:
        if ts[i].year < 2020 or not sig[i]:
            i += 1
            continue
        entry = o[i + 1] - ho - slip
        sd = entry * sl_pct
        sl, tp, p_px = entry + sd, entry - 2.5 * sd, entry - part_r * sd
        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        ej = min(n, i + 1 + 72)
        ep = None
        for j in range(i + 1, ej + 1):
            if (h[j] + ho) >= cur_sl:
                ep = cur_sl + slip; ej = j; break
            if (l[j] + ho) <= tp:
                ep = tp; ej = j; break
            if not p_done and (l[j] + ho) <= p_px:
                real_r += 0.5 * part_r; rem = 0.5; p_done = True; cur_sl = entry - be_buf
        if ep is None:
            ep = c[ej] + ho + slip
        rows.append({
            "system": f"{asset}_SELL_D3B", "asset": asset, "side": "SELL",
            "entry_ts": ts[i + 1], "exit_ts": ts[ej],
            "year": int(ts[i].year), "r": real_r + rem * ((entry - ep) / sd),
            "mult": 1.0, "hold_h": float(ej - (i + 1) + 1),
        })
        i = ej + 1
    return pd.DataFrame(rows)


def run_forex_4_buys(
    asset: str,
    df1: pd.DataFrame,
    df4: pd.DataFrame,
    scale: float,
    ho: float,
    slip: float,
    be_buf: float,
    sl_pct: float,
    gap_tol: float = 0.05,
    lim_slip: float = 0.01,
    h4_sched=None,
) -> dict[str, pd.DataFrame]:
    df4_s = df4[["open", "high", "low", "close"]].astype(float) * scale
    df1_s = df1[df1.index >= "2019-10-01"][["open", "high", "low", "close"]].astype(float) * scale

    o, h, l, c = df1_s["open"].values, df1_s["high"].values, df1_s["low"].values, df1_s["close"].values
    ts = df1_s.index
    p_o, p_l, p_c = np.roll(o, 1), np.roll(l, 1), np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - p_c), np.abs(l - p_c)))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    lw = np.minimum(o, c) - l
    med_b = pd.Series(body).rolling(20).median().shift(1).values
    lo24 = pd.Series(l).rolling(24).min().shift(1).values

    sw = detect_swing_points(df1_s, left=4, right=4)
    sl_df = sw[sw["swing_type"] == "support"].sort_values("confirmed_idx").reset_index(drop=True)
    in_ll2 = np.zeros(len(df1_s), dtype=bool)
    hl_conf = np.zeros(len(df1_s), dtype=bool)
    c_idx, s_px = sl_df["confirmed_idx"].values, sl_df["wick_extreme"].values
    ptr = -1
    for i in range(len(df1_s)):
        while ptr + 1 < len(c_idx) and c_idx[ptr + 1] <= i:
            ptr += 1
        if ptr >= 1 and s_px[ptr] > s_px[ptr - 1]:
            hl_conf[i] = True
        if ptr >= 2 and s_px[ptr - 2] > s_px[ptr - 1] > s_px[ptr]:
            in_ll2[i] = True

    # BUY 1: >=2 Lower Lows + 1H Inverse H&S
    ihs_df = detect_end_of_trend_ihs(df1_s, min_prior_ll=2)
    m_ihs = np.zeros(len(df1_s), dtype=bool)
    for _, r in ihs_df.iterrows():
        bi = int(r["break_idx"])
        if 50 <= bi < len(df1_s) - 2:
            m_ihs[bi] = True

    # BUY 2: >=2 Lower Lows + Major 6L/6R Sweep + Green Close
    sw6 = build_sweep_mask(df1_s, 6, 6, atr, lw, rng)
    m_sw_grn = sw6 & in_ll2 & (c > o)

    # BUY 3: 4-Pillar Strict SMC
    sw4 = build_sweep_mask(df1_s, 4, 4, atr, lw, rng)
    daily_low = df1_s["low"].resample("1D").min().shift(1)
    pdl = daily_low.reindex(ts.floor("1D")).values
    pdl_reclaim = np.isfinite(pdl) & (l < pdl - 0.05 * atr) & (c > pdl) & ((lw / rng) >= 0.40)
    liq_6h = pd.Series((sw4 | pdl_reclaim).astype(int)).rolling(6, min_periods=1).max().values > 0.5
    bos4 = build_bos_mask(df1_s, 4, 4, atr, body, rng, med_b, strict_big=False)
    str_p = bos4 | hl_conf
    disp = (c > o) & (body >= 1.2 * med_b) & ((body / rng) >= 0.60) & (((h - c) / rng) <= 0.25)

    if h4_sched is None:
        st, sz, sa = build_h4_sched_generic(df4_s, "2020-01-01", step_h4=24)
    else:
        st, sz, sa = h4_sched

    loc_p = np.zeros(len(df1_s), dtype=bool)
    active_fvgs: list[tuple[int, float, float]] = []
    sp = 0
    for i in range(50, len(df1_s)):
        while sp + 1 < len(st) and st[sp + 1] <= ts[i]:
            sp += 1
        if st[sp] <= ts[i] and not sz[sp].empty and np.isfinite(sa[sp]):
            tol = 0.25 * sa[sp]
            for _, z in sz[sp].iterrows():
                if z["status"] == "active" and z["zone_type"] == "support":
                    if l[i] <= float(z["zone_high"]) + tol and h[i] >= float(z["zone_low"]) - tol:
                        loc_p[i] = True; break
        kept = []
        for ci, flo, fhi in active_fvgs:
            if (i - ci) > 24:
                continue
            if l[i] <= fhi and c[i] >= flo:
                loc_p[i] = True
            if c[i] >= flo:
                kept.append((ci, flo, fhi))
        active_fvgs = kept
        if h[i - 2] < l[i] and (l[i] - h[i - 2]) >= 0.15 * atr[i]:
            active_fvgs.append((i, float(h[i - 2]), float(l[i])))

    m_4p = liq_6h & str_p & disp & loc_p

    # BUY 4: 24h Low Sweep + Solid 1H BE + 50% Pullback Retest
    base_be = (p_c < p_o) & (c > o) & (o <= p_c + gap_tol) & (c >= p_o)
    solid_be = base_be & ((body / rng) >= 0.60) & (((h - c) / rng) <= 0.25)
    m_sw24_be = solid_be & (np.minimum(l, p_l) < lo24) & (c > lo24)

    def run_mask(sys_id: str, mask: np.ndarray, retrace: float | None = None) -> pd.DataFrame:
        rows = []
        i, n = 50, len(df1_s) - 2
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
                entry = lim_px + lim_slip
                same_tp = False
            sd = entry * sl_pct
            sl, tp, p_px = entry - sd, entry + 2.5 * sd, entry + 0.70 * sd
            p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
            ej = min(n, fill_j + 72)
            ep = None
            if not same_tp:
                if (l[fill_j] - ho) <= cur_sl:
                    ep = cur_sl - slip; ej = fill_j
                start_j = fill_j + 1
            else:
                start_j = fill_j
            if ep is None:
                for j in range(start_j, ej + 1):
                    blo, bhi = l[j] - ho, h[j] - ho
                    if blo <= cur_sl:
                        ep = cur_sl - slip; ej = j; break
                    if bhi >= tp:
                        ep = tp; ej = j; break
                    if not p_done and bhi >= p_px:
                        real_r += 0.35; rem = 0.5; p_done = True; cur_sl = entry + be_buf
            if ep is None:
                ep = c[ej] - ho - slip
            rows.append({
                "system": sys_id, "asset": asset, "side": "BUY",
                "entry_ts": ts[fill_j], "exit_ts": ts[ej],
                "year": int(ts[i].year), "r": real_r + rem * ((ep - entry) / sd),
                "mult": 1.0, "hold_h": float(ej - fill_j + 1),
            })
            i = ej + 1
        return pd.DataFrame(rows)

    return {
        f"{asset}_BUY_1_IHS": run_mask(f"{asset}_BUY_1_IHS", m_ihs, None),
        f"{asset}_BUY_2_SWEEP_GRN": run_mask(f"{asset}_BUY_2_SWEEP_GRN", m_sw_grn, None),
        f"{asset}_BUY_3_4PILLAR": run_mask(f"{asset}_BUY_3_4PILLAR", m_4p, None),
        f"{asset}_BUY_4_24H_BE50": run_mask(f"{asset}_BUY_4_24H_BE50", m_sw24_be, 0.50),
    }


def run_gold_5sys_suite(
    asset: str,
    df15: pd.DataFrame,
    df1: pd.DataFrame,
    df4: pd.DataFrame,
    scale: float,
    ho: float,
    slip: float,
    be_buf: float,
    sell_sl_pct: float,
    buy_sl_pct: float,
    buy_part_pct: float,
    buy_tp_pct: float,
    ihs_sl_pct: float,
    ihs_part_pct: float,
    ihs_tp_pct: float,
    gap_tol: float,
    min_hs_sd: float,
    lim_slip: float,
) -> dict[str, pd.DataFrame]:
    df4_s = df4[["open", "high", "low", "close"]].astype(float) * scale
    df1_s = df1[df1.index >= "2019-10-01"][["open", "high", "low", "close"]].astype(float) * scale
    df15_s = df15[df15.index >= "2019-12-01"][["open", "high", "low", "close"]].astype(float) * scale

    h4_sched = build_h4_sched_generic(df4_s, "2020-01-01", step_h4=18)
    h1_sched = build_h1_schedule(df1_s, pd.Timestamp("2020-01-01", tz="UTC"), step_h1=48)

    # 1. GOLD-STYLE 4-SIGNAL SELL
    ind = compute_1h_indicators(df1_s, df4_s)
    st, sz, sa = h4_sched
    o, h, l, c, ts = ind["o"], ind["h"], ind["l"], ind["c"], ind["ts"]
    rng, body = np.maximum(h - l, 1e-6), np.abs(c - o)
    p_o, p_c = ind["p_o"], ind["p_c"]
    be_s = (p_c > p_o) & (c < o) & (o >= p_c - gap_tol) & (c <= p_o)
    be_s[:50] = False

    hs = detect_head_and_shoulders(df1_s, HSConfig(4, 4))
    s_hs = np.zeros(len(df1_s), dtype=bool)
    hs_rs_sl: dict[int, float] = {}
    for _, p in hs.iterrows():
        bi = int(p["break_idx"])
        if 50 <= bi < len(df1_s) - 2:
            s_hs[bi] = True
            hs_rs_sl[bi] = float(p["rs_price"]) + 0.20 * float(p["atr_at_break"])

    s_r15 = np.zeros(len(df1_s), dtype=bool)
    s_r12 = np.zeros(len(df1_s), dtype=bool)
    s_be = np.zeros(len(df1_s), dtype=bool)
    touched_s: set[tuple[str, float]] = set()
    sp = 0
    for i in range(50, len(df1_s) - 2):
        if ts[i].year < 2020:
            continue
        while sp + 1 < len(st) and st[sp + 1] <= ts[i]:
            sp += 1
        if st[sp] > ts[i] or sz[sp].empty or not np.isfinite(sa[sp]):
            continue
        zdf, atr4 = sz[sp], sa[sp]
        tol = 0.20 * atr4
        for _, z in zdf.iterrows():
            if z["status"] != "active":
                continue
            z_lo, z_hi = float(z["zone_low"]), float(z["zone_high"])
            if be_s[i] and _touch_zone(i, ind, z, tol):
                s_be[i] = True
            if z["zone_type"] == "resistance" and h[i] >= z_lo and l[i] <= z_hi:
                zk = (str(z["first_detected"]), round(z_lo, 0))
                is_first = zk not in touched_s
                touched_s.add(zk)
                if is_first and c[i] < o[i] and c[i] < z_hi:
                    s_r12[i] = True
                if (
                    o[i] >= z_lo
                    and c[i] < z_lo
                    and c[i] < o[i]
                    and (body[i] / rng[i]) >= 0.55
                    and ((c[i] - l[i]) / rng[i]) <= 0.25
                ):
                    s_r15[i] = True

    r_hs = pd.Series(s_hs.astype(int)).rolling(4, min_periods=1).max().values > 0.5
    r_r15 = pd.Series(s_r15.astype(int)).rolling(4, min_periods=1).max().values > 0.5
    r_r12 = pd.Series(s_r12.astype(int)).rolling(4, min_periods=1).max().values > 0.5
    r_be = pd.Series(s_be.astype(int)).rolling(4, min_periods=1).max().values > 0.5

    sell_rows = []
    i, n = 60, len(df1_s) - 2
    while i < n:
        if ts[i].year < 2020:
            i += 1
            continue
        fired = [k for k, m in [("HS", s_hs), ("R15", s_r15), ("R12", s_r12), ("BE", s_be)] if m[i]]
        if not fired:
            i += 1
            continue
        mult = 2.0 if (int(r_hs[i]) + int(r_r15[i]) + int(r_r12[i]) + int(r_be[i])) >= 2 else 1.0
        entry = o[i + 1] - ho - slip
        if fired == ["HS"]:
            sd = hs_rs_sl[i] - entry
            if not np.isfinite(sd) or sd < min_hs_sd or sd > entry * 0.05:
                i += 1
                continue
        else:
            sd = entry * sell_sl_pct
        sl, tp, p_px = entry + sd, entry - 2.5 * sd, entry - 0.70 * sd
        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        ej = min(n, i + 1 + 72)
        ep = None
        for j in range(i + 1, ej + 1):
            if (h[j] + ho) >= cur_sl:
                ep = cur_sl + slip; ej = j; break
            if (l[j] + ho) <= tp:
                ep = tp; ej = j; break
            if not p_done and (l[j] + ho) <= p_px:
                real_r += 0.35; rem = 0.5; p_done = True; cur_sl = entry - be_buf
        if ep is None:
            ep = c[ej] + ho + slip
        sell_rows.append({
            "system": f"{asset}_GSELL_4SIG", "asset": asset, "side": "SELL",
            "entry_ts": ts[i + 1], "exit_ts": ts[ej],
            "year": int(ts[i].year), "r": mult * (real_r + rem * ((entry - ep) / sd)),
            "mult": mult, "hold_h": float(ej - (i + 1) + 1),
        })
        i = ej + 1

    # H4 Bull Trend aligned causally to 1H and 15m
    c4 = df4_s["close"].astype(float)
    h4_bull = pd.Series(
        (c4.ewm(span=20, adjust=False).mean() > c4.ewm(span=50, adjust=False).mean()).values,
        index=df4_s.index + pd.Timedelta(hours=4),
    )
    h4_bull_1h = h4_bull.reindex(df1_s.index, method="ffill").fillna(False).values
    h4_bull_15 = h4_bull.reindex(df15_s.index, method="ffill").fillna(False).values

    # 2. GOLD-STYLE BUY A, BUY B, BUY D
    tr1 = np.maximum(h - l, np.maximum(np.abs(h - p_c), np.abs(l - p_c)))
    atr1 = pd.Series(tr1).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values
    solid_be = (p_c < p_o) & (c > o) & (o <= p_c + gap_tol) & (c >= p_o) & ((body / rng) >= 0.60) & (((h - c) / rng) <= 0.25)
    solid_be[:50] = False

    m_a1 = np.zeros(len(df1_s), dtype=bool)
    m_a2 = np.zeros(len(df1_s), dtype=bool)
    m_b1 = np.zeros(len(df1_s), dtype=bool)
    m_b2 = np.zeros(len(df1_s), dtype=bool)
    touched_b: set[tuple[str, float]] = set()
    st1, sz1, sa1 = h1_sched
    sp = 0
    for i in range(50, len(df1_s) - 2):
        if ts[i].year < 2020:
            continue
        while sp + 1 < len(st1) and st1[sp + 1] <= ts[i]:
            sp += 1
        if st1[sp] > ts[i] or sz1[sp].empty or not np.isfinite(sa1[sp]):
            continue
        zdf, az = sz1[sp], sa1[sp]
        tol = 0.25 * az
        for _, z in zdf.iterrows():
            if z["status"] != "active":
                continue
            zl, zh = float(z["zone_low"]), float(z["zone_high"])
            zt = z["zone_type"]
            t_buf = (l[i] <= zh + tol) and (h[i] >= zl - tol)
            t_ex = (l[i] <= zh) and (h[i] >= zl)
            if zt == "support" and solid_be[i] and t_buf:
                m_a1[i] = True
            if zt == "resistance" and solid_be[i] and t_buf and c[i] > (zh + 0.10 * atr1[i]):
                m_a2[i] = True
            if zt == "support" and t_ex:
                zk = (str(z["first_detected"]), round(zl, 0))
                is_first = zk not in touched_b
                touched_b.add(zk)
                if is_first and (c[i] > o[i]) and (c[i] > zl) and (((c[i] - l[i]) / rng[i]) >= 0.50):
                    m_b2[i] = True
                if (o[i] <= zh) and (c[i] > zh) and (c[i] > o[i]) and ((body[i] / rng[i]) >= 0.55) and (((h[i] - c[i]) / rng[i]) <= 0.25):
                    m_b1[i] = True

    def run_buy_h1(sys_name: str, sig_list: list[tuple[np.ndarray, str]], sl_p: float, part_p: float, tp_p: float, max_hold: int) -> pd.DataFrame:
        rows = []
        i, n = 50, len(df1_s) - 2
        while i < n:
            if ts[i].year < 2020:
                i += 1
                continue
            fired = [mode for mask, mode in sig_list if mask[i]]
            if not fired:
                i += 1
                continue
            use_mkt = any(m == "market" for m in fired)
            if use_mkt:
                fill_j = i + 1
                entry = o[fill_j] + ho + slip
                same_tp = True
            else:
                lim_px = c[i] - 0.35 * (c[i] - o[i])
                fill_j = None
                for k in range(i + 1, min(n, i + 1 + 4)):
                    if (l[k] + ho) <= lim_px:
                        fill_j = k; break
                if fill_j is None:
                    i += 1; continue
                entry = lim_px + lim_slip
                same_tp = False
            sd, pd_d, td = entry * (sl_p / 100.0), entry * (part_p / 100.0), entry * (tp_p / 100.0)
            sl, tp, p_px = entry - sd, entry + td, entry + pd_d
            p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
            ej = min(n, fill_j + max_hold)
            ep = None
            if not same_tp:
                if (l[fill_j] - ho) <= cur_sl:
                    ep = cur_sl - slip; ej = fill_j
                start_j = fill_j + 1
            else:
                start_j = fill_j
            if ep is None:
                for j in range(start_j, ej + 1):
                    blo, bhi = l[j] - ho, h[j] - ho
                    if blo <= cur_sl:
                        ep = cur_sl - slip; ej = j; break
                    if bhi >= tp:
                        ep = tp; ej = j; break
                    if not p_done and bhi >= p_px:
                        real_r += 0.5 * (pd_d / sd); rem = 0.5; p_done = True; cur_sl = entry + be_buf
            if ep is None:
                ep = c[ej] - ho - slip
            rows.append({
                "system": sys_name, "asset": asset, "side": "BUY",
                "entry_ts": ts[fill_j], "exit_ts": ts[ej],
                "year": int(ts[i].year), "r": real_r + rem * ((ep - entry) / sd),
                "mult": 1.0, "hold_h": float(ej - fill_j + 1),
            })
            i = ej + 1
        return pd.DataFrame(rows)

    sys_a = run_buy_h1(f"{asset}_GBUY_A_ENG", [(m_a1, "limit35"), (m_a2, "market")], buy_sl_pct, buy_part_pct, buy_tp_pct, 24)
    sys_b = run_buy_h1(f"{asset}_GBUY_B_REJ", [(m_b1, "market"), (m_b2, "limit35")], buy_sl_pct, buy_part_pct, buy_tp_pct, 24)

    ihs_df = detect_inverse_head_and_shoulders(df1_s, IHSConfig(swing_left=4, swing_right=4, max_breakout_wait=48))
    m_ihs = np.zeros(len(df1_s), dtype=bool)
    for _, r in ihs_df.iterrows():
        bi = int(r["break_idx"])
        if 50 <= bi < len(df1_s) - 2 and h4_bull_1h[bi]:
            m_ihs[bi] = True
    sys_d = run_buy_h1(f"{asset}_GBUY_D_IHS", [(m_ihs, "market")], ihs_sl_pct, ihs_part_pct, ihs_tp_pct, 48)

    # 3. GOLD-STYLE BUY C (15m Wicks + H4 Bull Trend)
    o15, h15, l15, c15 = df15_s["open"].values, df15_s["high"].values, df15_s["low"].values, df15_s["close"].values
    ts15 = df15_s.index
    p_c15 = np.roll(c15, 1)
    tr15 = np.maximum(h15 - l15, np.maximum(np.abs(h15 - p_c15), np.abs(l15 - p_c15)))
    atr15 = pd.Series(tr15).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values
    rng15 = np.maximum(h15 - l15, 1e-6)
    lw15 = np.minimum(o15, c15) - l15
    grn15 = c15 > o15

    def get_wb(sched):
        sts, szs, sas = sched
        wb = np.zeros(len(df15_s), dtype=np.int32)
        sp0 = 0
        for ii in range(50, len(df15_s) - 2):
            if ts15[ii].year < 2020:
                continue
            while sp0 + 1 < len(sts) and sts[sp0 + 1] <= ts15[ii]:
                sp0 += 1
            if sts[sp0] > ts15[ii] or szs[sp0].empty or not np.isfinite(sas[sp0]):
                continue
            if not ((lw15[ii] / rng15[ii]) >= 0.40 and lw15[ii] >= 0.35 * atr15[ii]):
                continue
            tol = 0.25 * sas[sp0]
            for _, z in szs[sp0].iterrows():
                if z["status"] == "active" and z["zone_type"] == "support":
                    zl, zh = float(z["zone_low"]), float(z["zone_high"])
                    if (l15[ii] <= zh + tol) and (h15[ii] >= zl - tol) and (c15[ii] >= zl - 0.05 * sas[sp0]):
                        wb[ii] = 1
                        break
        return wb, pd.Series(wb).rolling(20).sum().fillna(0).values

    wb1, wc1 = get_wb(h1_sched)
    wb4, wc4 = get_wb(h4_sched)
    t1 = (wb4 == 1) & (wc4 >= 4) & grn15 & h4_bull_15
    t2 = (wb1 == 1) & (wc1 >= 5) & grn15 & h4_bull_15
    t3 = (wb1 == 1) & (wc1 >= 4) & h4_bull_15
    t4 = (wb1 == 1) & (wc1 >= 3) & h4_bull_15

    c_rows = []
    i, n15 = 50, len(df15_s) - 2
    while i < n15:
        if t1[i]: mult = 2.0
        elif t2[i]: mult = 1.0
        elif t3[i]: mult = 0.5
        elif t4[i]: mult = 0.75
        else:
            i += 1
            continue
        entry = o15[i + 1] + ho + slip
        sd, pd_d, td = entry * (buy_sl_pct / 100.0), entry * (buy_part_pct / 100.0), entry * (buy_tp_pct / 100.0)
        sl, tp, p_px = entry - sd, entry + td, entry + pd_d
        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        ej = min(n15, i + 1 + 96)
        ep = None
        for j in range(i + 1, ej + 1):
            blo, bhi = l15[j] - ho, h15[j] - ho
            if blo <= cur_sl: ep = cur_sl - slip; ej = j; break
            if bhi >= tp: ep = tp; ej = j; break
            if not p_done and bhi >= p_px:
                real_r += 0.5 * (pd_d / sd); rem = 0.5; p_done = True; cur_sl = entry + be_buf
        if ep is None:
            ep = c15[ej] - ho - slip
        c_rows.append({
            "system": f"{asset}_GBUY_C_WICK", "asset": asset, "side": "BUY",
            "entry_ts": ts15[i + 1], "exit_ts": ts15[ej],
            "year": int(ts15[i].year), "r": (real_r + rem * ((ep - entry) / sd)) * mult,
            "mult": mult, "hold_h": float(ej - (i + 1) + 1) * 0.25,
        })
        i = ej + 1
    sys_c = pd.DataFrame(c_rows)

    return {
        f"{asset}_GSELL_4SIG": pd.DataFrame(sell_rows),
        f"{asset}_GBUY_A_ENG": sys_a,
        f"{asset}_GBUY_B_REJ": sys_b,
        f"{asset}_GBUY_C_WICK": sys_c,
        f"{asset}_GBUY_D_IHS": sys_d,
    }


def fmt_row(label: str, df: pd.DataFrame) -> tuple[str, bool]:
    s7 = summarize(df, 2020)
    s2 = summarize(df, 2025)
    passed = (s7["n"] >= 10) and (s7["wr"] >= 60.0) and (s7["pf"] >= 1.10)
    tag = "PASS" if passed else "CUT "
    line = (
        f"  {label:<26} | [{tag}] | "
        f"7Y: {s7['n']:3d} ({s7['n']/84:4.2f}/m) {s7['wr']:5.1f}% PF {s7['pf']:4.2f} {s7['net']:+6.1f}R DD {s7['dd']:4.1f}R | "
        f"25-26: {s2['n']:3d} ({s2['n']/24:4.2f}/m) {s2['wr']:5.1f}% PF {s2['pf']:4.2f} {s2['net']:+6.1f}R"
    )
    return line, passed


def main() -> None:
    print("========================================================================================================================")
    print("  MULTI-ASSET EXPANSION BACKTEST (2020-2026 & 2025-2026) — STRICT >=60% WR & PF >= 1.10 GATE")
    print("========================================================================================================================")

    passing_by_asset: dict[str, list[pd.DataFrame]] = {}

    # 1. GBP/JPY — 4 Proven EUR/USD BUY Rules + Verified SELL D+3B
    print("\n--- [1] GBP/JPY (2.5p spread + 0.5p slip | SL 0.45%, 50% @ +0.70R + BE, TP 2.5R) ---", flush=True)
    gj4 = pd.read_pickle(GJ_DATA / "gbpjpy_4h.pkl").sort_index()
    gj1 = pd.read_pickle(GJ_DATA / "gbpjpy_1h.pkl").sort_index()
    gj_sell = sim_gbpjpy_sell_d3b()
    gj_buys = run_forex_4_buys("GBP_JPY", gj1, gj4, scale=10.0, ho=0.125, slip=0.05, be_buf=0.05, sl_pct=0.0045, gap_tol=0.05, lim_slip=0.02)
    gj_pass = [gj_sell]
    line, _ = fmt_row("GBPJPY_SELL_D3B (live)", gj_sell)
    print(line)
    for k, df in gj_buys.items():
        line, ok = fmt_row(k, df)
        print(line)
        if ok:
            gj_pass.append(df)
    gj_all_buy = apply_max_concurrent(pd.concat(list(gj_buys.values()), ignore_index=True), 1)
    print(fmt_row("GBP_JPY ALL 4 BUYS (1/pr)", gj_all_buy)[0])
    passing_by_asset["GBP_JPY"] = gj_pass

    # 2. GBP/USD — Forex SELL D+3B + 4 Proven EUR/USD BUY Rules
    print("\n--- [2] GBP/USD (1.4p spread + 0.3p slip | SL 0.30%, 50% @ +0.70R + BE, TP 2.5R) ---", flush=True)
    gu4 = pd.read_pickle(RAW_DIR / "gbpusd_4h.pkl").sort_index()
    gu1 = pd.read_pickle(RAW_DIR / "gbpusd_1h.pkl").sort_index()
    gu4_s = gu4[["open", "high", "low", "close"]].astype(float) * 1000.0
    gu_h4 = build_h4_sched_generic(gu4_s, "2020-01-01", step_h4=18)
    gu_sell = run_forex_sell_d3b("GBP_USD", gu1, gu4, scale=1000.0, ho=0.07, slip=0.03, be_buf=0.02, sl_pct=0.0030, part_r=0.70, h4_sched=gu_h4)
    gu_buys = run_forex_4_buys("GBP_USD", gu1, gu4, scale=1000.0, ho=0.07, slip=0.03, be_buf=0.02, sl_pct=0.0030, gap_tol=0.05, lim_slip=0.01, h4_sched=gu_h4)
    gu_pass = []
    for k, df in [("GBP_USD_SELL_D3B", gu_sell)] + list(gu_buys.items()):
        line, ok = fmt_row(k, df)
        print(line)
        if ok:
            gu_pass.append(df)
    if gu_pass:
        passing_by_asset["GBP_USD"] = gu_pass

    # 3. USD/JPY — Forex SELL D+3B + 4 Proven EUR/USD BUY Rules
    print("\n--- [3] USD/JPY (1.0p spread + 0.2p slip | SL 0.35%, 50% @ +0.70R + BE, TP 2.5R) ---", flush=True)
    uj4 = pd.read_pickle(RAW_DIR / "usdjpy_4h.pkl").sort_index()
    uj1 = pd.read_pickle(RAW_DIR / "usdjpy_1h.pkl").sort_index()
    uj4_s = uj4[["open", "high", "low", "close"]].astype(float) * 10.0
    uj_h4 = build_h4_sched_generic(uj4_s, "2020-01-01", step_h4=18)
    uj_sell = run_forex_sell_d3b("USD_JPY", uj1, uj4, scale=10.0, ho=0.05, slip=0.02, be_buf=0.02, sl_pct=0.0035, part_r=0.70, h4_sched=uj_h4)
    uj_buys = run_forex_4_buys("USD_JPY", uj1, uj4, scale=10.0, ho=0.05, slip=0.02, be_buf=0.02, sl_pct=0.0035, gap_tol=0.05, lim_slip=0.01, h4_sched=uj_h4)
    uj_pass = []
    for k, df in [("USD_JPY_SELL_D3B", uj_sell)] + list(uj_buys.items()):
        line, ok = fmt_row(k, df)
        print(line)
        if ok:
            uj_pass.append(df)
    if uj_pass:
        passing_by_asset["USD_JPY"] = uj_pass

    # 4. NAS100_USD — Both Forex Playbook & Gold 5-System Playbook
    print("\n--- [4] NAS100_USD (1.5pt spread + 0.5pt slip | Forex & Gold Playbooks) ---", flush=True)
    na4 = pd.read_pickle(RAW_DIR / "nas100_4h.pkl").sort_index()
    na1 = pd.read_pickle(RAW_DIR / "nas100_1h.pkl").sort_index()
    na15 = pd.read_pickle(RAW_DIR / "nas100_15m.pkl").sort_index()
    na_h4 = build_h4_sched_generic(na4[["open", "high", "low", "close"]].astype(float), "2020-01-01", step_h4=18)
    na_fx_sell = run_forex_sell_d3b("NAS100", na1, na4, scale=1.0, ho=0.75, slip=0.50, be_buf=0.50, sl_pct=0.0060, part_r=0.70, gap_tol=1.0, h4_sched=na_h4)
    na_fx_buys = run_forex_4_buys("NAS100", na1, na4, scale=1.0, ho=0.75, slip=0.50, be_buf=0.50, sl_pct=0.0060, gap_tol=1.0, lim_slip=0.25, h4_sched=na_h4)
    na_gold = run_gold_5sys_suite(
        "NAS100", na15, na1, na4, scale=1.0, ho=0.75, slip=0.50, be_buf=0.50,
        sell_sl_pct=0.0060, buy_sl_pct=0.45, buy_part_pct=0.28, buy_tp_pct=0.68,
        ihs_sl_pct=0.60, ihs_part_pct=0.42, ihs_tp_pct=1.20, gap_tol=1.0, min_hs_sd=10.0, lim_slip=0.25,
    )
    na_pass = []
    for k, df in [("NAS100_FX_SELL_D3B", na_fx_sell)] + list(na_fx_buys.items()) + list(na_gold.items()):
        line, ok = fmt_row(k, df)
        print(line)
        if ok:
            na_pass.append(df)
    if na_pass:
        passing_by_asset["NAS100"] = na_pass

    # 5. XAG_USD (Silver) — Gold 5-System Playbook (scaled 1.5x stops for Silver volatility)
    print("\n--- [5] XAG/USD SILVER ($0.03 spread + $0.01 slip | Gold 5-System Playbook, 1.5x Silver Vol Stops) ---", flush=True)
    ag4 = pd.read_pickle(RAW_DIR / "xagusd_4h.pkl").sort_index()
    ag1 = pd.read_pickle(RAW_DIR / "xagusd_1h.pkl").sort_index()
    ag15 = pd.read_pickle(RAW_DIR / "xagusd_15m.pkl").sort_index()
    ag_gold = run_gold_5sys_suite(
        "XAG_USD", ag15, ag1, ag4, scale=100.0, ho=1.5, slip=1.0, be_buf=1.5,
        sell_sl_pct=0.0090, buy_sl_pct=0.60, buy_part_pct=0.38, buy_tp_pct=0.90,
        ihs_sl_pct=0.90, ihs_part_pct=0.63, ihs_tp_pct=1.80, gap_tol=1.5, min_hs_sd=10.0, lim_slip=0.5,
    )
    ag_pass = []
    for k, df in ag_gold.items():
        line, ok = fmt_row(k, df)
        print(line)
        if ok:
            ag_pass.append(df)
    if ag_pass:
        passing_by_asset["XAG_USD"] = ag_pass

    # 6. Load Baseline 11-System Portfolio (XAU/USD 5 + EUR/USD 5 + GBP/JPY SELL)
    print("\n--- [6] LOADING BASELINE 11-SYSTEM PORTFOLIO (XAU/USD + EUR/USD + GBP/JPY) ---", flush=True)
    df4_xau = pd.read_pickle(RAW_DIR / "xauusd_4h.pkl").sort_index()
    df1_xau = pd.read_pickle(RAW_DIR / "xauusd_1h.pkl").sort_index()
    df15_xau = pd.read_pickle(RAW_DIR / "xauusd_15m.pkl").sort_index()
    g_sell = sim_gold_sell_exact_original(df1_xau, df4_xau)
    g_sell = g_sell[g_sell["year"] >= 2020].copy()
    df1_g = df1_xau[df1_xau.index >= "2019-10-01"].copy()
    df15_g = df15_xau[df15_xau.index >= "2019-10-01"].copy()
    h4_g = build_h4_schedule(df4_xau, pd.Timestamp("2020-01-01", tz="UTC"), step_h4=18)
    h1_g = build_h1_schedule(df1_g, pd.Timestamp("2020-01-01", tz="UTC"), step_h1=24)
    c4_g = df4_xau["close"].astype(float)
    hb_g = pd.Series((c4_g.ewm(span=20, adjust=False).mean() > c4_g.ewm(span=50, adjust=False).mean()).values, index=df4_xau.index + pd.Timedelta(hours=4))
    g_a, g_b, g_d = sim_buy_h1_systems(df1_g, h1_g, hb_g.reindex(df1_g.index, method="ffill").fillna(False).values)
    g_c = sim_buy_c_wicks(df15_g, h1_g, h4_g, hb_g.reindex(df15_g.index, method="ffill").fillna(False).values)
    gold_1 = apply_max_concurrent(pd.concat([g_sell, g_a, g_b, g_c, g_d], ignore_index=True), 1)

    eu_sell = sim_eurusd_setup_d_3b_exact()
    eu_sell = eu_sell[eu_sell["year"] >= 2020].copy()
    eu_buys = sim_eurusd_4_new_buys()
    eu_1 = apply_max_concurrent(pd.concat([eu_sell] + eu_buys, ignore_index=True), 1)

    base_11 = pd.concat([gold_1, eu_1, gj_sell], ignore_index=True).sort_values("entry_ts").reset_index(drop=True)

    # New Expanded Passing-Only Portfolio (Max 1 open trade per pair!)
    per_pair_dfs = [gold_1, eu_1]
    print("\n========================================================================================================================")
    print("  PER-ASSET PASSING-ONLY SUMMARY (MAX 1 OPEN TRADE PER PAIR)")
    print("========================================================================================================================")
    print(fmt_row("XAU/USD (5 sys)", gold_1)[0])
    print(fmt_row("EUR/USD (5 sys)", eu_1)[0])
    for asset, dfs in passing_by_asset.items():
        combined = apply_max_concurrent(pd.concat(dfs, ignore_index=True), 1)
        per_pair_dfs.append(combined)
        print(fmt_row(f"{asset} ({len(dfs)} passing)", combined)[0])

    expanded = pd.concat(per_pair_dfs, ignore_index=True).sort_values("entry_ts").reset_index(drop=True)

    print("\n========================================================================================================================")
    print("  PORTFOLIO COMPARISON & $100 COMPOUNDED ACCOUNT GROWTH")
    print("========================================================================================================================")
    for name, pdf in [("BASELINE 11-SYS (XAU+EU+GJ SELL)", base_11), ("EXPANDED PASSING-ONLY PORTFOLIO", expanded)]:
        s7 = summarize(pdf, 2020)
        s2 = summarize(pdf, 2025)
        print(f"\n  >>> {name}")
        print(f"      2020-2026 (7Y) : {s7['n']:4d} trades ({s7['n']/84:4.1f}/mo) | WR {s7['wr']:5.1f}% | PF {s7['pf']:4.2f} | Net {s7['net']:+7.1f}R | DD {s7['dd']:5.1f}R")
        print(f"      2025-2026 (2Y) : {s2['n']:4d} trades ({s2['n']/24:4.1f}/mo) | WR {s2['wr']:5.1f}% | PF {s2['pf']:4.2f} | Net {s2['net']:+7.1f}R | DD {s2['dd']:5.1f}R")
        for risk in [0.01, 0.02, 0.03, 0.05]:
            b25, dd25 = compound_100(pdf[pdf["year"] >= 2025], risk)
            b20, dd20 = compound_100(pdf[pdf["year"] >= 2020], risk)
            print(f"      @ {int(risk*100)}% risk/trade : 2025->2026 $100 -> ${b25:9,.2f} (Max DD {dd25:4.1f}%) | 2020->2026 $100 -> ${b20:12,.2f} (Max DD {dd20:4.1f}%)")


if __name__ == "__main__":
    main()
