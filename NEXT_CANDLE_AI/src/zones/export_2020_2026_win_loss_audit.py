"""Full 2020-2026 Win & Loss Audit Exporter for the Live 15-System, 5-Market Pure Rule Roster.

Outputs TWO separate detailed audit sets:
  1. LOSSES ONLY:
     - CSV : NEXT_CANDLE_AI/data/audit/2020_2026_losses_audit.csv
     - MD  : <artifacts>/2020_2026_losses_audit.md
  2. WINS ONLY:
     - CSV : NEXT_CANDLE_AI/data/audit/2020_2026_wins_audit.csv
     - MD  : <artifacts>/2020_2026_wins_audit.md

Includes full diagnostic columns:
  trade_num, entry_ts, exit_ts, year, month, dow, hour_utc, session, market, side, rule,
  order_type, size_mult, entry_price, stop_loss, take_profit, exit_price, sl_pct,
  exit_reason, partial_hit, mfe_r, mae_r, hold_h, r_result,
  lot_fixed_5usd, lot_comp_5pct, pnl_fixed_5usd, pnl_comp_5pct, bal_before, bal_after, dd_pct
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.zones.h4_sr_engine import ZoneConfig, detect_h4_zones_at, detect_swing_points
from src.zones.head_and_shoulders import HSConfig, detect_head_and_shoulders
from src.zones.inverse_head_and_shoulders import IHSConfig, detect_inverse_head_and_shoulders
from src.zones.test_8_sell_setups import _touch_zone, build_h4_schedule, compute_1h_indicators
from src.zones.test_buy_wick_cluster_15m_30m import build_h1_schedule
from src.zones.test_eurusd_bull_bos import build_bos_mask
from src.zones.test_eurusd_end_of_trend_ihs import detect_end_of_trend_ihs
from src.zones.test_eurusd_sellside_sweep import build_sweep_mask
from src.zones.test_multi_asset_expansion import build_h4_sched_generic

ROOT = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR")
RAW_DIR = ROOT / "NEXT_CANDLE_AI" / "data" / "raw"
EU_DATA = ROOT / "eurusd-predictor" / "data"
GJ_DATA = ROOT / "gbpjpy-predictor" / "data"
AUDIT_DIR = ROOT / "NEXT_CANDLE_AI" / "data" / "audit"
ART_DIR = Path("/Users/daye/.gemini/antigravity/brain/d6291748-f1f9-4b63-a7d1-1118ddb5f77b")

PRIORITY = {
    "GBPJPY_SELL_D3B": 1,
    "EURUSD_SELL_D3B": 2,
    "EU_BUY_2_SWEEP_GRN": 3,
    "EU_BUY_1_IHS": 4,
    "EU_BUY_3_4PILLAR": 5,
    "EU_BUY_4_24H_BE50": 6,
    "USDJPY_BUY_4_24H_BE50": 7,
    "USDJPY_BUY_3_4PILLAR": 8,
    "USDJPY_BUY_1_IHS": 9,
    "NAS100_SELL_D3B": 10,
    "GOLD_SELL_4SIG": 11,
    "GOLD_BUY_A_ENG": 12,
    "GOLD_BUY_C_WICK": 13,
    "GOLD_BUY_D_IHS": 14,
    "GOLD_BUY_B_REJ": 15,
}


def session_of(hour_utc: int) -> str:
    if 0 <= hour_utc < 7:
        return "ASIA"
    if 7 <= hour_utc < 12:
        return "LONDON"
    if 12 <= hour_utc < 17:
        return "NY_OVERLAP"
    return "NY_PM"


def dedupe_max1_per_pair(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    d = df.copy()
    d["_prio"] = d["rule"].map(lambda s: PRIORITY.get(str(s), 99))
    d = d.sort_values(["entry_ts", "_prio"]).reset_index(drop=True)
    kept = []
    cur_exit = None
    for _, row in d.iterrows():
        if cur_exit is not None and row["entry_ts"] <= cur_exit:
            continue
        kept.append(row)
        cur_exit = row["exit_ts"]
    return pd.DataFrame(kept).drop(columns=["_prio"]).reset_index(drop=True)


def calc_lot_size(market: str, risk_usd: float, sl_dist_raw: float, entry_raw: float) -> tuple[float, str]:
    """Return (standard_lots, human_readable_size) for a given USD risk & raw SL distance."""
    if sl_dist_raw <= 0 or risk_usd <= 0:
        return 0.0, "0.00"
    if market == "XAU_USD":
        # 1.00 lot = 100 oz; $1 move = $100/lot -> oz = risk_usd / sl_dist_raw; lots = oz / 100
        oz = risk_usd / sl_dist_raw
        lots = oz / 100.0
        return lots, f"{lots:.4f} lot ({oz:.2f} oz)"
    if market == "EUR_USD":
        # 1.00 lot = 100,000 units; USD risk per unit = sl_dist_raw
        units = risk_usd / sl_dist_raw
        lots = units / 100_000.0
        return lots, f"{lots:.4f} lot"
    if market == "USD_JPY":
        # USD risk per 1 unit = sl_dist_raw / entry_raw
        units = risk_usd / (sl_dist_raw / max(entry_raw, 50.0))
        lots = units / 100_000.0
        return lots, f"{lots:.4f} lot"
    if market == "GBP_JPY":
        # Approx USD/JPY ~ entry_raw / 1.27 for GBP_JPY historical quote conversion
        usd_jpy_est = max(entry_raw / 1.27, 80.0)
        units = risk_usd / (sl_dist_raw / usd_jpy_est)
        lots = units / 100_000.0
        return lots, f"{lots:.4f} lot"
    # NAS100: 1.00 contract = $1/pt (OANDA) -> units = risk_usd / sl_dist_raw
    units = risk_usd / sl_dist_raw
    return units, f"{units:.3f} cts"


def sim_sell_loop(
    market: str, rule: str, scale: float, decimals: int,
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, ts: pd.DatetimeIndex,
    sig_mask: np.ndarray, mult_arr: np.ndarray, sd_override: np.ndarray | None,
    ho: float, slip: float, be_buf: float, sl_pct: float, part_r: float = 0.70, max_hold: int = 72,
    min_sd: float = 0.0,
) -> pd.DataFrame:
    rows = []
    i, n = 60, len(o) - 2
    while i < n:
        if ts[i].year < 2020 or not sig_mask[i]:
            i += 1
            continue
        mult = float(mult_arr[i])
        entry = o[i + 1] - ho - slip
        if sd_override is not None and np.isfinite(sd_override[i]):
            sd = float(sd_override[i]) - entry
            if not np.isfinite(sd) or sd < min_sd or sd > entry * 0.05:
                i += 1
                continue
        else:
            sd = entry * sl_pct
        sl, tp, p_px = entry + sd, entry - 2.5 * sd, entry - part_r * sd
        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        ej = min(n, i + 1 + max_hold)
        ep = None
        exit_reason = "TIME_EXIT"
        mfe_r, mae_r = 0.0, 0.0
        for j in range(i + 1, ej + 1):
            mfe_r = max(mfe_r, (entry - (l[j] + ho)) / sd)
            mae_r = max(mae_r, ((h[j] + ho) - entry) / sd)
            if (h[j] + ho) >= cur_sl:
                ep = cur_sl + slip; ej = j
                exit_reason = "PARTIAL_THEN_BE" if p_done else "FULL_SL"
                break
            if (l[j] + ho) <= tp:
                ep = tp; ej = j
                exit_reason = "FULL_TP"
                break
            if not p_done and (l[j] + ho) <= p_px:
                real_r += 0.5 * part_r; rem = 0.5; p_done = True; cur_sl = entry - be_buf
        if ep is None:
            ep = c[ej] + ho + slip
            exit_reason = "TIME_EXIT_WIN" if (real_r + rem * ((entry - ep) / sd)) > 0 else "TIME_EXIT_LOSS"
        r_1x = real_r + rem * ((entry - ep) / sd)
        rows.append({
            "entry_ts": ts[i + 1], "exit_ts": ts[ej], "market": market, "side": "SELL", "rule": rule,
            "order_type": "MARKET", "size_mult": mult,
            "entry_price": round(entry / scale, decimals),
            "stop_loss": round(sl / scale, decimals),
            "take_profit": round(tp / scale, decimals),
            "exit_price": round(ep / scale, decimals),
            "sl_dist_raw": sd / scale,
            "sl_pct": round((sd / entry) * 100.0, 3),
            "exit_reason": exit_reason, "partial_hit": "YES" if p_done else "NO",
            "mfe_r": round(mfe_r, 2), "mae_r": round(mae_r, 2),
            "hold_h": float(ej - (i + 1) + 1), "r_result": r_1x * mult,
        })
        i = ej + 1
    return pd.DataFrame(rows)


def sim_buy_loop(
    market: str, rule: str, scale: float, decimals: int,
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, ts: pd.DatetimeIndex,
    sig_list: list[tuple[np.ndarray, str]], mult_arr: np.ndarray | None,
    ho: float, slip: float, be_buf: float, lim_slip: float,
    sl_pct: float, part_pct: float, tp_pct: float, max_hold: int,
    bar_hours: float = 1.0,
) -> pd.DataFrame:
    rows = []
    i, n = 50, len(o) - 2
    while i < n:
        if ts[i].year < 2020:
            i += 1
            continue
        fired = [mode for mask, mode in sig_list if mask[i]]
        if not fired:
            i += 1
            continue
        mult = float(mult_arr[i]) if mult_arr is not None else 1.0
        use_mkt = any(m == "market" for m in fired)
        if use_mkt:
            fill_j = i + 1
            entry = o[fill_j] + ho + slip
            same_tp = True
            otype = "MARKET"
        else:
            retrace = 0.50 if any(m == "limit50" for m in fired) else 0.35
            otype = "LIMIT_50" if retrace == 0.50 else "LIMIT_35"
            lim_px = c[i] - retrace * (c[i] - o[i])
            fill_j = None
            for k in range(i + 1, min(n, i + 1 + 4)):
                if (l[k] + ho) <= lim_px:
                    fill_j = k; break
            if fill_j is None:
                i += 1; continue
            entry = lim_px + lim_slip
            same_tp = False
        sd, pd_d, td = entry * (sl_pct / 100.0), entry * (part_pct / 100.0), entry * (tp_pct / 100.0)
        sl, tp, p_px = entry - sd, entry + td, entry + pd_d
        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        ej = min(n, fill_j + max_hold)
        ep = None
        exit_reason = "TIME_EXIT"
        mfe_r, mae_r = 0.0, 0.0
        if not same_tp:
            mae_r = max(mae_r, (entry - (l[fill_j] - ho)) / sd)
            if (l[fill_j] - ho) <= cur_sl:
                ep = cur_sl - slip; ej = fill_j
                exit_reason = "LIMIT_SAME_BAR_SL"
            start_j = fill_j + 1
        else:
            start_j = fill_j
        if ep is None:
            for j in range(start_j, ej + 1):
                blo, bhi = l[j] - ho, h[j] - ho
                mfe_r = max(mfe_r, (bhi - entry) / sd)
                mae_r = max(mae_r, (entry - blo) / sd)
                if blo <= cur_sl:
                    ep = cur_sl - slip; ej = j
                    exit_reason = "PARTIAL_THEN_BE" if p_done else "FULL_SL"
                    break
                if bhi >= tp:
                    ep = tp; ej = j
                    exit_reason = "FULL_TP"
                    break
                if not p_done and bhi >= p_px:
                    real_r += 0.5 * (pd_d / sd); rem = 0.5; p_done = True; cur_sl = entry + be_buf
        if ep is None:
            ep = c[ej] - ho - slip
            exit_reason = "TIME_EXIT_WIN" if (real_r + rem * ((ep - entry) / sd)) > 0 else "TIME_EXIT_LOSS"
        r_1x = real_r + rem * ((ep - entry) / sd)
        rows.append({
            "entry_ts": ts[fill_j], "exit_ts": ts[ej], "market": market, "side": "BUY", "rule": rule,
            "order_type": otype, "size_mult": mult,
            "entry_price": round(entry / scale, decimals),
            "stop_loss": round(sl / scale, decimals),
            "take_profit": round(tp / scale, decimals),
            "exit_price": round(ep / scale, decimals),
            "sl_dist_raw": sd / scale,
            "sl_pct": round((sd / entry) * 100.0, 3),
            "exit_reason": exit_reason, "partial_hit": "YES" if p_done else "NO",
            "mfe_r": round(mfe_r, 2), "mae_r": round(mae_r, 2),
            "hold_h": round(float(ej - fill_j + 1) * bar_hours, 2), "r_result": r_1x * mult,
        })
        i = ej + 1
    return pd.DataFrame(rows)


def collect_gold() -> pd.DataFrame:
    df4 = pd.read_pickle(RAW_DIR / "xauusd_4h.pkl").sort_index()
    df1 = pd.read_pickle(RAW_DIR / "xauusd_1h.pkl").sort_index()
    df15 = pd.read_pickle(RAW_DIR / "xauusd_15m.pkl").sort_index()
    df1_20 = df1[df1.index >= "2019-10-01"].copy()
    df15_20 = df15[df15.index >= "2019-10-01"].copy()

    # 1. GOLD_SELL_4SIG
    ind = compute_1h_indicators(df1_20, df4)
    st, sz, sa = build_h4_schedule(df4, pd.Timestamp("2020-01-01", tz="UTC"), step_h4=18)
    o, h, l, c, ts = ind["o"], ind["h"], ind["l"], ind["c"], ind["ts"]
    rng, body = np.maximum(h - l, 1e-6), np.abs(c - o)
    hs = detect_head_and_shoulders(df1_20, HSConfig(4, 4))
    s_hs = np.zeros(len(df1_20), dtype=bool)
    hs_sl = np.full(len(df1_20), np.nan)
    for _, p in hs.iterrows():
        bi = int(p["break_idx"])
        if 50 <= bi < len(df1_20) - 2:
            s_hs[bi] = True
            hs_sl[bi] = float(p["rs_price"]) + 0.20 * float(p["atr_at_break"])
    s_r15 = np.zeros(len(df1_20), dtype=bool)
    s_r12 = np.zeros(len(df1_20), dtype=bool)
    s_be = np.zeros(len(df1_20), dtype=bool)
    touched: set[tuple[str, float]] = set()
    sp = 0
    for i in range(50, len(df1_20) - 2):
        if ts[i].year < 2020: continue
        while sp + 1 < len(st) and st[sp + 1] <= ts[i]: sp += 1
        if st[sp] > ts[i] or sz[sp].empty or not np.isfinite(sa[sp]): continue
        tol = 0.20 * sa[sp]
        for _, z in sz[sp].iterrows():
            if z["status"] != "active": continue
            z_lo, z_hi = float(z["zone_low"]), float(z["zone_high"])
            if ind["be"][i] and _touch_zone(i, ind, z, tol): s_be[i] = True
            if z["zone_type"] == "resistance" and h[i] >= z_lo and l[i] <= z_hi:
                zk = (str(z["first_detected"]), round(z_lo, 0))
                is_first = zk not in touched
                touched.add(zk)
                if is_first and c[i] < o[i] and c[i] < z_hi: s_r12[i] = True
                if o[i] >= z_lo and c[i] < z_lo and c[i] < o[i] and (body[i] / rng[i]) >= 0.55 and ((c[i] - l[i]) / rng[i]) <= 0.25:
                    s_r15[i] = True
    r_hs = pd.Series(s_hs.astype(int)).rolling(4, min_periods=1).max().values > 0.5
    r_r15 = pd.Series(s_r15.astype(int)).rolling(4, min_periods=1).max().values > 0.5
    r_r12 = pd.Series(s_r12.astype(int)).rolling(4, min_periods=1).max().values > 0.5
    r_be = pd.Series(s_be.astype(int)).rolling(4, min_periods=1).max().values > 0.5
    sig_sell = s_hs | s_r15 | s_r12 | s_be
    mult_sell = np.where((r_hs.astype(int) + r_r15.astype(int) + r_r12.astype(int) + r_be.astype(int)) >= 2, 2.0, 1.0)
    hs_only_sl = np.where(s_hs & ~(s_r15 | s_r12 | s_be), hs_sl, np.nan)
    g_sell = sim_sell_loop("XAU_USD", "GOLD_SELL_4SIG", 1.0, 2, o, h, l, c, ts, sig_sell, mult_sell, hs_only_sl, 0.175, 0.15, 0.20, 0.006, 0.70, 72, 1.5)

    # 2. GOLD BUY A, B, D
    h1_sched = build_h1_schedule(df1_20, pd.Timestamp("2020-01-01", tz="UTC"), step_h1=24)
    c4 = df4["close"].astype(float)
    hb = pd.Series((c4.ewm(span=20, adjust=False).mean() > c4.ewm(span=50, adjust=False).mean()).values, index=df4.index + pd.Timedelta(hours=4))
    hb_1h = hb.reindex(df1_20.index, method="ffill").fillna(False).values
    hb_15 = hb.reindex(df15_20.index, method="ffill").fillna(False).values

    p_o, p_c = ind["p_o"], ind["p_c"]
    atr1 = ind["atr1"]
    solid_be = (p_c < p_o) & (c > o) & (o <= p_c + 0.15) & (c >= p_o) & ((body / rng) >= 0.60) & (((h - c) / rng) <= 0.25)
    solid_be[:50] = False
    m_a1, m_a2 = np.zeros(len(df1_20), dtype=bool), np.zeros(len(df1_20), dtype=bool)
    m_b1, m_b2 = np.zeros(len(df1_20), dtype=bool), np.zeros(len(df1_20), dtype=bool)
    tb: set[tuple[str, float]] = set()
    st1, sz1, sa1 = h1_sched
    sp = 0
    for i in range(50, len(df1_20) - 2):
        if ts[i].year < 2020: continue
        while sp + 1 < len(st1) and st1[sp + 1] <= ts[i]: sp += 1
        if st1[sp] > ts[i] or sz1[sp].empty or not np.isfinite(sa1[sp]): continue
        tol = 0.25 * sa1[sp]
        for _, z in sz1[sp].iterrows():
            if z["status"] != "active": continue
            zl, zh, zt = float(z["zone_low"]), float(z["zone_high"]), z["zone_type"]
            t_buf = (l[i] <= zh + tol) and (h[i] >= zl - tol)
            t_ex = (l[i] <= zh) and (h[i] >= zl)
            if zt == "support" and solid_be[i] and t_buf: m_a1[i] = True
            if zt == "resistance" and solid_be[i] and t_buf and c[i] > (zh + 0.10 * atr1[i]): m_a2[i] = True
            if zt == "support" and t_ex:
                zk = (str(z["first_detected"]), round(zl, 0))
                is_first = zk not in tb
                tb.add(zk)
                if is_first and c[i] > o[i] and c[i] > zl and ((c[i] - l[i]) / rng[i]) >= 0.50: m_b2[i] = True
                if o[i] <= zh and c[i] > zh and c[i] > o[i] and (body[i] / rng[i]) >= 0.55 and ((h[i] - c[i]) / rng[i]) <= 0.25: m_b1[i] = True

    g_a = sim_buy_loop("XAU_USD", "GOLD_BUY_A_ENG", 1.0, 2, o, h, l, c, ts, [(m_a1, "limit35"), (m_a2, "market")], None, 0.175, 0.15, 0.20, 0.05, 0.40, 0.25, 0.60, 24)
    g_b = sim_buy_loop("XAU_USD", "GOLD_BUY_B_REJ", 1.0, 2, o, h, l, c, ts, [(m_b1, "market"), (m_b2, "limit35")], None, 0.175, 0.15, 0.20, 0.05, 0.40, 0.25, 0.60, 24)

    ihs = detect_inverse_head_and_shoulders(df1_20, IHSConfig(4, 4, max_breakout_wait=48))
    m_d = np.zeros(len(df1_20), dtype=bool)
    for _, r in ihs.iterrows():
        bi = int(r["break_idx"])
        if 50 <= bi < len(df1_20) - 2 and hb_1h[bi]: m_d[bi] = True
    g_d = sim_buy_loop("XAU_USD", "GOLD_BUY_D_IHS", 1.0, 2, o, h, l, c, ts, [(m_d, "market")], None, 0.175, 0.15, 0.20, 0.05, 0.60, 0.42, 1.20, 48)

    # 3. GOLD BUY C (15m Wicks)
    o15, h15, l15, c15 = df15_20["open"].values.astype(float), df15_20["high"].values.astype(float), df15_20["low"].values.astype(float), df15_20["close"].values.astype(float)
    ts15 = df15_20.index
    tr15 = np.maximum(h15 - l15, np.maximum(np.abs(h15 - np.roll(c15, 1)), np.abs(l15 - np.roll(c15, 1))))
    atr15 = pd.Series(tr15).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values
    rng15 = np.maximum(h15 - l15, 1e-6)
    lw15 = np.minimum(o15, c15) - l15
    grn15 = c15 > o15

    def get_wb(sched):
        sts, szs, sas = sched
        wb = np.zeros(len(df15_20), dtype=np.int32)
        sp0 = 0
        for ii in range(50, len(df15_20) - 2):
            if ts15[ii].year < 2020: continue
            while sp0 + 1 < len(sts) and sts[sp0 + 1] <= ts15[ii]: sp0 += 1
            if sts[sp0] > ts15[ii] or szs[sp0].empty or not np.isfinite(sas[sp0]): continue
            if not ((lw15[ii] / rng15[ii]) >= 0.40 and lw15[ii] >= 0.35 * atr15[ii]): continue
            tol = 0.25 * sas[sp0]
            for _, z in szs[sp0].iterrows():
                if z["status"] == "active" and z["zone_type"] == "support":
                    zl, zh = float(z["zone_low"]), float(z["zone_high"])
                    if (l15[ii] <= zh + tol) and (h15[ii] >= zl - tol) and (c15[ii] >= zl - 0.05 * sas[sp0]):
                        wb[ii] = 1; break
        return wb, pd.Series(wb).rolling(20).sum().fillna(0).values

    wb1, wc1 = get_wb(h1_sched)
    wb4, wc4 = get_wb((st, sz, sa))
    t1 = (wb4 == 1) & (wc4 >= 4) & grn15 & hb_15
    t2 = (wb1 == 1) & (wc1 >= 5) & grn15 & hb_15
    t3 = (wb1 == 1) & (wc1 >= 4) & hb_15
    t4 = (wb1 == 1) & (wc1 >= 3) & hb_15
    m_c = t1 | t2 | t3 | t4
    mult_c = np.where(t1, 2.0, np.where(t2, 1.0, np.where(t3, 0.5, np.where(t4, 0.75, 1.0))))
    g_c = sim_buy_loop("XAU_USD", "GOLD_BUY_C_WICK", 1.0, 2, o15, h15, l15, c15, ts15, [(m_c, "market")], mult_c, 0.175, 0.15, 0.20, 0.05, 0.40, 0.25, 0.60, 96, bar_hours=0.25)

    return dedupe_max1_per_pair(pd.concat([g_sell, g_a, g_b, g_c, g_d], ignore_index=True))


def collect_forex_market(
    market: str, prefix: str, df1: pd.DataFrame, df4: pd.DataFrame,
    scale: float, decimals: int, ho: float, slip: float, be_buf: float, lim_slip: float,
    sl_pct: float, gap_tol: float, part_r_sell: float,
    include_sell: bool, enabled_buys: set[str],
) -> pd.DataFrame:
    df4_s = df4[["open", "high", "low", "close"]].astype(float) * scale
    df1_s = df1[df1.index >= "2019-10-01"][["open", "high", "low", "close"]].astype(float) * scale
    ind = compute_1h_indicators(df1_s, df4_s)
    o, h, l, c, ts = ind["o"], ind["h"], ind["l"], ind["c"], ind["ts"]
    p_o, p_l, p_c, atr1 = ind["p_o"], ind["p_l"], ind["p_c"], ind["atr1"]
    rng, body = np.maximum(h - l, 1e-6), np.abs(c - o)
    lw = np.minimum(o, c) - l
    med_b = pd.Series(body).rolling(20).median().shift(1).values
    sl12 = pd.Series(l).rolling(12).min().shift(1).values
    lo24 = pd.Series(l).rolling(24).min().shift(1).values

    st, sz, sa = build_h4_sched_generic(df4_s, "2020-01-01", step_h4=18)
    dfs = []

    if include_sell:
        be = (p_c > p_o) & (c < o) & (o >= p_c - gap_tol) & (c <= p_o)
        be[:50] = False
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
        sig_s = (be & at_sup_brk) | (be & at_h4 & (body >= 1.2 * med_b) & (((c - l) / rng) <= 0.20) & (c < (sl12 - 0.10 * atr1)))
        sell_rule = f"{prefix}_SELL_D3B"
        dfs.append(sim_sell_loop(market, sell_rule, scale, decimals, o, h, l, c, ts, sig_s, np.ones(len(df1_s)), None, ho, slip, be_buf, sl_pct, part_r_sell, 72))

    if enabled_buys:
        sw = detect_swing_points(df1_s, left=4, right=4)
        sl_df = sw[sw["swing_type"] == "support"].sort_values("confirmed_idx").reset_index(drop=True)
        in_ll2, hl_conf = np.zeros(len(df1_s), dtype=bool), np.zeros(len(df1_s), dtype=bool)
        c_idx, s_px = sl_df["confirmed_idx"].values, sl_df["wick_extreme"].values
        ptr = -1
        for i in range(len(df1_s)):
            while ptr + 1 < len(c_idx) and c_idx[ptr + 1] <= i: ptr += 1
            if ptr >= 1 and s_px[ptr] > s_px[ptr - 1]: hl_conf[i] = True
            if ptr >= 2 and s_px[ptr - 2] > s_px[ptr - 1] > s_px[ptr]: in_ll2[i] = True

        sl_p = sl_pct * 100.0
        part_p = sl_p * 0.70
        tp_p = sl_p * 2.50

        if "BUY_1_IHS" in enabled_buys:
            ihs_df = detect_end_of_trend_ihs(df1_s, min_prior_ll=2)
            m1 = np.zeros(len(df1_s), dtype=bool)
            for _, r in ihs_df.iterrows():
                bi = int(r["break_idx"])
                if 50 <= bi < len(df1_s) - 2: m1[bi] = True
            dfs.append(sim_buy_loop(market, f"{prefix}_BUY_1_IHS", scale, decimals, o, h, l, c, ts, [(m1, "market")], None, ho, slip, be_buf, lim_slip, sl_p, part_p, tp_p, 72))

        if "BUY_2_SWEEP_GRN" in enabled_buys:
            sw6 = build_sweep_mask(df1_s, 6, 6, atr1, lw, rng)
            m2 = sw6 & in_ll2 & (c > o)
            dfs.append(sim_buy_loop(market, f"{prefix}_BUY_2_SWEEP_GRN", scale, decimals, o, h, l, c, ts, [(m2, "market")], None, ho, slip, be_buf, lim_slip, sl_p, part_p, tp_p, 72))

        if "BUY_3_4PILLAR" in enabled_buys:
            sw4 = build_sweep_mask(df1_s, 4, 4, atr1, lw, rng)
            daily_low = df1_s["low"].resample("1D").min().shift(1)
            pdl = daily_low.reindex(ts.floor("1D")).values
            pdl_rec = np.isfinite(pdl) & (l < pdl - 0.05 * atr1) & (c > pdl) & ((lw / rng) >= 0.40)
            liq_6h = pd.Series((sw4 | pdl_rec).astype(int)).rolling(6, min_periods=1).max().values > 0.5
            bos4 = build_bos_mask(df1_s, 4, 4, atr1, body, rng, med_b, strict_big=False)
            str_p = bos4 | hl_conf
            disp = (c > o) & (body >= 1.2 * med_b) & ((body / rng) >= 0.60) & (((h - c) / rng) <= 0.25)
            loc_p = np.zeros(len(df1_s), dtype=bool)
            active_fvgs: list[tuple[int, float, float]] = []
            sp = 0
            for i in range(50, len(df1_s)):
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
                if h[i - 2] < l[i] and (l[i] - h[i - 2]) >= 0.15 * atr1[i]:
                    active_fvgs.append((i, float(h[i - 2]), float(l[i])))
            m3 = liq_6h & str_p & disp & loc_p
            dfs.append(sim_buy_loop(market, f"{prefix}_BUY_3_4PILLAR", scale, decimals, o, h, l, c, ts, [(m3, "market")], None, ho, slip, be_buf, lim_slip, sl_p, part_p, tp_p, 72))

        if "BUY_4_24H_BE50" in enabled_buys:
            base_be = (p_c < p_o) & (c > o) & (o <= p_c + gap_tol) & (c >= p_o)
            solid_be = base_be & ((body / rng) >= 0.60) & (((h - c) / rng) <= 0.25)
            m4 = solid_be & (np.minimum(l, p_l) < lo24) & (c > lo24)
            dfs.append(sim_buy_loop(market, f"{prefix}_BUY_4_24H_BE50", scale, decimals, o, h, l, c, ts, [(m4, "limit50")], None, ho, slip, be_buf, lim_slip, sl_p, part_p, tp_p, 72))

    return dedupe_max1_per_pair(pd.concat(dfs, ignore_index=True))


def write_audit_markdown(df: pd.DataFrame, is_wins: bool, out_path: Path, total_trades: int) -> None:
    kind = "WINS" if is_wins else "LOSSES"
    lines = [
        f"# 2020–2026 Full {kind} Audit (Live 15-System, 5-Market Roster)",
        "",
        f"**Scope:** All **`{len(df)}`** {kind.lower()} out of **`{total_trades}`** total trades (`2020-01-01` → `2026-12-23`, Max 1 open trade per pair, zero ML, zero look-ahead).",
        f"**Sizing Reference:** Fixed `$5` Risk (`5%` of `$100`) AND Compounded `5%` Risk from `$100`.",
        "",
        f"## 1. {kind} Breakdown by Rule",
        "",
        f"| Rule | Market | {kind} | Avg R | Total R | Avg Hold | Avg MFE (R) | Avg MAE (R) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    grp_r = df.groupby(["rule", "market"], as_index=False).agg(
        cnt=("r_result", "count"),
        avg_r=("r_result", "mean"),
        tot_r=("r_result", "sum"),
        avg_h=("hold_h", "mean"),
        avg_mfe=("mfe_r", "mean"),
        avg_mae=("mae_r", "mean"),
    ).sort_values("cnt", ascending=False)
    for _, r in grp_r.iterrows():
        lines.append(
            f"| `{r['rule']}` | `{r['market']}` | **{int(r['cnt'])}** | `{r['avg_r']:+.2f}R` | `{r['tot_r']:+.1f}R` | "
            f"`{r['avg_h']:.1f}h` | `{r['avg_mfe']:.2f}R` | `{r['avg_mae']:.2f}R` |"
        )

    lines += [
        "",
        f"## 2. {kind} Breakdown by Trading Session (UTC)",
        "",
        f"| Session (UTC) | {kind} | % of All {kind} | Avg MFE (R) | Avg Hold |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for sess in ["ASIA", "LONDON", "NY_OVERLAP", "NY_PM"]:
        sub = df[df["session"] == sess]
        pct = len(sub) / len(df) * 100.0 if len(df) else 0.0
        lines.append(f"| `{sess}` | **{len(sub)}** | `{pct:.1f}%` | `{sub['mfe_r'].mean():.2f}R` | `{sub['hold_h'].mean():.1f}h` |")

    lines += [
        "",
        f"## 3. {kind} Breakdown by Exit Reason",
        "",
        f"| Exit Reason | Count | % | Avg MFE (R) | Avg Hold |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for er, sub in df.groupby("exit_reason"):
        pct = len(sub) / len(df) * 100.0
        lines.append(f"| `{er}` | **{len(sub)}** | `{pct:.1f}%` | `{sub['mfe_r'].mean():.2f}R` | `{sub['hold_h'].mean():.1f}h` |")

    if not is_wins:
        near_be = df[df["mfe_r"] >= 0.50]
        lines += [
            "",
            "## 4. Key Loss-Audit Diagnostics",
            "",
            f"- **Near-Miss Losses (went `>= +0.50R` in profit before stopping out):** **`{len(near_be)}`** (`{len(near_be)/len(df)*100:.1f}%` of all losses)",
            f"- **Instant Reversals (`MFE < 0.20R`):** **`{int((df['mfe_r'] < 0.20).sum())}`** (`{(df['mfe_r'] < 0.20).mean()*100:.1f}%` of all losses)",
            f"- **2.0x Multiplier Losses:** **`{int((df['size_mult'] >= 2.0).sum())}`** (Total `{df[df['size_mult'] >= 2.0]['r_result'].sum():+.1f}R`)",
            f"- **Full CSV Export (Excel/Numbers):** `NEXT_CANDLE_AI/data/audit/2020_2026_losses_audit.csv`",
        ]
    else:
        lines += [
            "",
            "## 4. Key Win-Audit Diagnostics",
            "",
            f"- **Full TP Hits:** **`{int((df['exit_reason'] == 'FULL_TP').sum())}`** (`{(df['exit_reason'] == 'FULL_TP').mean()*100:.1f}%` of all wins)",
            f"- **50% Partial + Breakeven Wins:** **`{int((df['exit_reason'] == 'PARTIAL_THEN_BE').sum())}`** (`{(df['exit_reason'] == 'PARTIAL_THEN_BE').mean()*100:.1f}%` of all wins)",
            f"- **2.0x Multiplier Wins:** **`{int((df['size_mult'] >= 2.0).sum())}`** (Total `{df[df['size_mult'] >= 2.0]['r_result'].sum():+.1f}R`)",
            f"- **Full CSV Export (Excel/Numbers):** `NEXT_CANDLE_AI/data/audit/2020_2026_wins_audit.csv`",
        ]

    lines += [
        "",
        f"## 5. Complete {kind} Table (`{len(df)}` Trades)",
        "",
        "| # | Entry (UTC) | Sess | Market | Side | Rule | Type | Mult | Entry | SL | TP | Exit | Exit Reason | MFE | MAE | Hold | R | Lot ($5 Risk) | `$` P&L ($5) | `$` P&L (5% Comp) |",
        "| :-: | :--- | :--- | :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: |",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {int(r['trade_num'])} | `{str(r['entry_ts'])[:16]}` | `{r['session']}` | `{r['market']}` | {r['side']} | `{r['rule']}` | "
            f"`{r['order_type']}` | `{r['size_mult']:.2f}x` | `{r['entry_price']}` | `{r['stop_loss']}` | `{r['take_profit']}` | `{r['exit_price']}` | "
            f"`{r['exit_reason']}` | `{r['mfe_r']:.2f}R` | `{r['mae_r']:.2f}R` | `{r['hold_h']:.1f}h` | `{r['r_result']:+.2f}R` | "
            f"`{r['lot_fixed_5usd_lbl']}` | `{r['pnl_fixed_5usd']:+.2f}` | `{r['pnl_comp_5pct']:+,.2f}` |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    print("Collecting all 2020-2026 trades across 5 markets (15 live rules)...", flush=True)

    g_df = collect_gold()
    eu4 = pd.read_pickle(EU_DATA / "eurusd_4h.pkl").sort_index()
    eu1 = pd.read_pickle(EU_DATA / "eurusd_1h.pkl").sort_index()
    eu_df = collect_forex_market(
        "EUR_USD", "EU", eu1, eu4, scale=1000.0, decimals=5, ho=0.05, slip=0.02, be_buf=0.02, lim_slip=0.01,
        sl_pct=0.0025, gap_tol=0.05, part_r_sell=1.00, include_sell=True,
        enabled_buys={"BUY_1_IHS", "BUY_2_SWEEP_GRN", "BUY_3_4PILLAR", "BUY_4_24H_BE50"},
    )
    eu_df["rule"] = eu_df["rule"].replace({"EU_SELL_D3B": "EURUSD_SELL_D3B"})

    gj4 = pd.read_pickle(GJ_DATA / "gbpjpy_4h.pkl").sort_index()
    gj1 = pd.read_pickle(GJ_DATA / "gbpjpy_1h.pkl").sort_index()
    gj_df = collect_forex_market(
        "GBP_JPY", "GBPJPY", gj1, gj4, scale=10.0, decimals=3, ho=0.125, slip=0.05, be_buf=0.05, lim_slip=0.02,
        sl_pct=0.0045, gap_tol=0.05, part_r_sell=0.70, include_sell=True, enabled_buys=set(),
    )

    uj4 = pd.read_pickle(RAW_DIR / "usdjpy_4h.pkl").sort_index()
    uj1 = pd.read_pickle(RAW_DIR / "usdjpy_1h.pkl").sort_index()
    uj_df = collect_forex_market(
        "USD_JPY", "USDJPY", uj1, uj4, scale=10.0, decimals=3, ho=0.05, slip=0.02, be_buf=0.02, lim_slip=0.01,
        sl_pct=0.0035, gap_tol=0.05, part_r_sell=0.70, include_sell=False,
        enabled_buys={"BUY_1_IHS", "BUY_3_4PILLAR", "BUY_4_24H_BE50"},
    )

    na4 = pd.read_pickle(RAW_DIR / "nas100_4h.pkl").sort_index()
    na1 = pd.read_pickle(RAW_DIR / "nas100_1h.pkl").sort_index()
    na_df = collect_forex_market(
        "NAS100", "NAS100", na1, na4, scale=1.0, decimals=1, ho=0.75, slip=0.50, be_buf=0.50, lim_slip=0.25,
        sl_pct=0.0060, gap_tol=1.0, part_r_sell=0.70, include_sell=True, enabled_buys=set(),
    )

    full = pd.concat([g_df, eu_df, gj_df, uj_df, na_df], ignore_index=True)
    full = full.sort_values("exit_ts").reset_index(drop=True)

    # Compute running 5% compounded balance, drawdown, session, and exact lot sizes
    bal = 100.0
    peak = 100.0
    enriched = []
    for idx, r in full.iterrows():
        ts_e = pd.Timestamp(r["entry_ts"])
        bal_before = bal
        risk_comp_usd = bal_before * 0.05 * float(r["size_mult"])
        risk_fixed_usd = 5.0 * float(r["size_mult"])
        pnl_comp = bal_before * 0.05 * float(r["r_result"])
        pnl_fixed = 5.0 * float(r["r_result"])
        bal = max(0.01, bal_before + pnl_comp)
        peak = max(peak, bal)
        dd = (peak - bal) / peak * 100.0

        lot_fix, lot_fix_lbl = calc_lot_size(r["market"], risk_fixed_usd, float(r["sl_dist_raw"]), float(r["entry_price"]))
        lot_cmp, lot_cmp_lbl = calc_lot_size(r["market"], risk_comp_usd, float(r["sl_dist_raw"]), float(r["entry_price"]))

        rec = dict(r)
        rec.update({
            "trade_num": idx + 1,
            "year": ts_e.year,
            "month": ts_e.strftime("%Y-%m"),
            "dow": ts_e.strftime("%a"),
            "hour_utc": ts_e.hour,
            "session": session_of(ts_e.hour),
            "lot_fixed_5usd": round(lot_fix, 4),
            "lot_fixed_5usd_lbl": lot_fix_lbl,
            "lot_comp_5pct": round(lot_cmp, 4),
            "lot_comp_5pct_lbl": lot_cmp_lbl,
            "pnl_fixed_5usd": round(pnl_fixed, 2),
            "pnl_comp_5pct": round(pnl_comp, 2),
            "bal_before": round(bal_before, 2),
            "bal_after": round(bal, 2),
            "dd_pct": round(dd, 1),
        })
        enriched.append(rec)

    df_all = pd.DataFrame(enriched)
    losses = df_all[df_all["r_result"] <= 0].reset_index(drop=True)
    wins = df_all[df_all["r_result"] > 0].reset_index(drop=True)

    cols = [
        "trade_num", "entry_ts", "exit_ts", "year", "month", "dow", "hour_utc", "session",
        "market", "side", "rule", "order_type", "size_mult",
        "entry_price", "stop_loss", "take_profit", "exit_price", "sl_pct",
        "exit_reason", "partial_hit", "mfe_r", "mae_r", "hold_h", "r_result",
        "lot_fixed_5usd", "lot_fixed_5usd_lbl", "lot_comp_5pct",
        "pnl_fixed_5usd", "pnl_comp_5pct", "bal_before", "bal_after", "dd_pct",
    ]
    losses[cols].to_csv(AUDIT_DIR / "2020_2026_losses_audit.csv", index=False)
    wins[cols].to_csv(AUDIT_DIR / "2020_2026_wins_audit.csv", index=False)

    write_audit_markdown(losses, is_wins=False, out_path=ART_DIR / "2020_2026_losses_audit.md", total_trades=len(df_all))
    write_audit_markdown(wins, is_wins=True, out_path=ART_DIR / "2020_2026_wins_audit.md", total_trades=len(df_all))

    print(f"\nDONE! Total Trades: {len(df_all)} | WINS: {len(wins)} ({len(wins)/len(df_all)*100:.1f}%) | LOSSES: {len(losses)} ({len(losses)/len(df_all)*100:.1f}%)")
    print(f"LOSSES CSV: {AUDIT_DIR / '2020_2026_losses_audit.csv'}")
    print(f"WINS   CSV: {AUDIT_DIR / '2020_2026_wins_audit.csv'}")
    print("\n--- TOP LOSS DIAGNOSTICS ---")
    print("By Rule (Losses):")
    print(losses.groupby("rule").agg(losses=("r_result", "count"), tot_r=("r_result", "sum"), avg_mfe=("mfe_r", "mean"), avg_hold=("hold_h", "mean")).sort_values("losses", ascending=False).to_string())
    print("\nBy Session (Win Rate & Losses):")
    sess_tbl = df_all.groupby("session").agg(total=("r_result", "count"), wins=("r_result", lambda s: (s > 0).sum()), losses=("r_result", lambda s: (s <= 0).sum()), net_r=("r_result", "sum"))
    sess_tbl["wr%"] = (sess_tbl["wins"] / sess_tbl["total"] * 100).round(1)
    print(sess_tbl.to_string())
    print("\nBy Exit Reason (All):")
    print(df_all.groupby("exit_reason").agg(cnt=("r_result", "count"), net_r=("r_result", "sum"), avg_mfe=("mfe_r", "mean")).to_string())
    print(f"\nNear-miss losses (MFE >= 0.50R before SL): {len(losses[losses['mfe_r'] >= 0.50])} / {len(losses)} ({len(losses[losses['mfe_r'] >= 0.50])/len(losses)*100:.1f}%)")


if __name__ == "__main__":
    main()
