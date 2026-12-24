"""Step 2 (Gold BUY — One Rule at a Time): Big 1H Bullish Engulfing AT Active 4H Support Zone (2020-2026).

Strictly causal, zero ML, realistic Gold friction ($0.35 spread + $0.15/side slip).
Short targeted intraday moves (SL 0.40%, 50% Partial @ +0.25% + BE, Full TP +0.60%, max hold 24h).
Tests:
  - Normal / Big (>=1.5x) / Really Big (>=2.0x) / Huge (>=2.5x) Bullish Engulfing AT Active 4H Support
  - Both Immediate Market Entry (next candle open) AND 35% / 50% Pullback Limit Entry (no same-bar TP)
  - Plus Liquidity Sweep of 12h Low + Big Bullish Engulfing AT Active 4H Support
  - Plus Active 4H Resistance Breakout with Big Bullish Engulfing
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATASETS_DIR
from src.zones.test_8_sell_setups import build_h4_schedule


def sim_market(df1: pd.DataFrame, sig: np.ndarray, sl_pct=0.40, tp_pct=0.60, part_pct=0.25, max_hold=24) -> pd.DataFrame:
    o, h, l, c = df1["open"].values.astype(float), df1["high"].values.astype(float), df1["low"].values.astype(float), df1["close"].values.astype(float)
    ts = df1.index
    ho, slip, be_buf = 0.175, 0.15, 0.20
    rows = []
    i, n = 50, len(df1) - 2
    while i < n:
        if not sig[i]:
            i += 1
            continue
        entry = o[i + 1] + ho + slip
        sd, td, pd_d = entry * (sl_pct / 100.0), entry * (tp_pct / 100.0), entry * (part_pct / 100.0)
        sl, tp, p_px = entry - sd, entry + td, entry + pd_d
        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        ej = min(n, i + 1 + max_hold)
        ep = None
        for j in range(i + 1, ej + 1):
            bid_lo, bid_hi = l[j] - ho, h[j] - ho
            if bid_lo <= cur_sl:
                ep = cur_sl - slip; ej = j; break
            if bid_hi >= tp:
                ep = tp; ej = j; break
            if not p_done and bid_hi >= p_px:
                real_r += 0.5 * (pd_d / sd); rem = 0.5; p_done = True; cur_sl = entry + be_buf
        if ep is None:
            ep = c[ej] - ho - slip
        rows.append({"year": int(ts[i].year), "r": real_r + rem * ((ep - entry) / sd), "hold_h": int(ej - (i + 1) + 1)})
        i = ej + 1
    return pd.DataFrame(rows)


def sim_limit(df1: pd.DataFrame, sig: np.ndarray, retrace=0.35, fill_wait=4, sl_pct=0.40, tp_pct=0.60, part_pct=0.25, max_hold=24) -> pd.DataFrame:
    o, h, l, c = df1["open"].values.astype(float), df1["high"].values.astype(float), df1["low"].values.astype(float), df1["close"].values.astype(float)
    ts = df1.index
    ho, slip, be_buf = 0.175, 0.15, 0.20
    rows = []
    i, n = 50, len(df1) - 2
    while i < n:
        if not sig[i]:
            i += 1
            continue
        lim_px = c[i] - retrace * (c[i] - o[i])
        fill_j = None
        for k in range(i + 1, min(n, i + 1 + fill_wait)):
            if (l[k] + ho) <= lim_px:
                fill_j = k
                break
        if fill_j is None:
            i += 1
            continue
        entry = lim_px + 0.05
        sd, td, pd_d = entry * (sl_pct / 100.0), entry * (tp_pct / 100.0), entry * (part_pct / 100.0)
        sl, tp, p_px = entry - sd, entry + td, entry + pd_d
        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        ej = min(n, fill_j + max_hold)
        ep = None
        # Strict no-same-bar-TP on fill bar
        if (l[fill_j] - ho) <= cur_sl:
            ep = cur_sl - slip; ej = fill_j
        else:
            for j in range(fill_j + 1, ej + 1):
                bid_lo, bid_hi = l[j] - ho, h[j] - ho
                if bid_lo <= cur_sl:
                    ep = cur_sl - slip; ej = j; break
                if bid_hi >= tp:
                    ep = tp; ej = j; break
                if not p_done and bid_hi >= p_px:
                    real_r += 0.5 * (pd_d / sd); rem = 0.5; p_done = True; cur_sl = entry + be_buf
        if ep is None:
            ep = c[ej] - ho - slip
        rows.append({"year": int(ts[i].year), "r": real_r + rem * ((ep - entry) / sd), "hold_h": int(ej - fill_j + 1)})
        i = ej + 1
    return pd.DataFrame(rows)


def fmt(g: pd.DataFrame) -> str:
    if g.empty:
        return "n=  0"
    wr = (g["r"] > 0).mean() * 100.0
    gp, gl = g[g["r"] > 0]["r"].sum(), -g[g["r"] <= 0]["r"].sum()
    pf = gp / gl if gl > 0 else 99.0
    eq = g["r"].cumsum().values
    dd = float(np.max(np.maximum.accumulate(np.insert(eq, 0, 0.0)) - np.insert(eq, 0, 0.0)))
    tag = " [PASS >=60%]" if wr >= 60.0 and pf >= 1.10 else ""
    return f"n={len(g):3d} WR={wr:5.1f}% PF={pf:4.2f} Net={g['r'].sum():+6.1f}R DD={dd:4.1f}R Hold={g['hold_h'].mean():4.1f}h{tag}"


def main() -> None:
    raw = DATASETS_DIR.parent / "raw"
    df4 = pd.read_pickle(raw / "xauusd_4h.pkl").sort_index()
    df1 = pd.read_pickle(raw / "xauusd_1h.pkl").sort_index()
    df1 = df1[df1.index >= "2019-10-01"].copy()

    o, h, l, c = df1["open"].values.astype(float), df1["high"].values.astype(float), df1["low"].values.astype(float), df1["close"].values.astype(float)
    ts = df1.index
    p_o, p_l, p_c = np.roll(o, 1), np.roll(l, 1), np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - p_c), np.abs(l - p_c)))
    atr1 = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    med_b = pd.Series(body).rolling(20).median().shift(1).values
    low12 = pd.Series(l).rolling(12).min().shift(1).values

    c4 = df4["close"].astype(float)
    h4_bull_s = (c4.ewm(span=20, adjust=False).mean() > c4.ewm(span=50, adjust=False).mean()).astype(int)
    h4_bull_s.index = df4.index + pd.Timedelta(hours=4)
    h4_bull = h4_bull_s.reindex(df1.index, method="ffill").fillna(0).values > 0.5

    base_be = (p_c < p_o) & (c > o) & (o <= p_c + 0.15) & (c >= p_o)
    solid_be = base_be & ((body / rng) >= 0.60) & (((h - c) / rng) <= 0.25)
    solid_be[:50] = False

    big_15 = solid_be & (body >= 1.5 * med_b) & (body >= 1.0 * atr1)
    big_20 = solid_be & (body >= 2.0 * med_b) & (body >= 1.2 * atr1)
    big_25 = solid_be & (body >= 2.5 * med_b) & (body >= 1.5 * atr1)
    sweep12 = (np.minimum(l, p_l) < low12) & (c > low12)

    sched_times, sched_zones, sched_atrs = build_h4_schedule(df4, pd.Timestamp("2020-01-01", tz="UTC"), step_h4=18)

    at_sup = np.zeros(len(df1), dtype=bool)
    at_any_zone = np.zeros(len(df1), dtype=bool)
    res_break = np.zeros(len(df1), dtype=bool)
    s_ptr = 0
    for i in range(50, len(df1) - 2):
        t_cur = ts[i]
        if t_cur.year < 2020:
            continue
        while s_ptr + 1 < len(sched_times) and sched_times[s_ptr + 1] <= t_cur:
            s_ptr += 1
        if sched_times[s_ptr] > t_cur:
            continue
        zdf, atr4 = sched_zones[s_ptr], sched_atrs[s_ptr]
        if zdf.empty or not np.isfinite(atr4):
            continue
        tol = 0.20 * atr4
        for _, z in zdf.iterrows():
            if z["status"] != "active":
                continue
            z_lo, z_hi = float(z["zone_low"]), float(z["zone_high"])
            touches = (l[i] <= z_hi + tol) and (h[i] >= z_lo - tol)
            if touches:
                at_any_zone[i] = True
                if z["zone_type"] == "support":
                    at_sup[i] = True
                if z["zone_type"] == "resistance" and c[i] > (z_hi + 0.10 * atr1[i]):
                    res_break[i] = True

    combos = [
        ("1. Solid BE @ Active 4H Support",                       solid_be & at_sup),
        ("2. Big BE (>=1.5x) @ Active 4H Support",                big_15 & at_sup),
        ("3. Really Big BE (>=2.0x) @ Active 4H Support",         big_20 & at_sup),
        ("4. Huge BE (>=2.5x) @ Active 4H Support",               big_25 & at_sup),
        ("5. Big BE (>=1.5x) @ Active 4H Support + H4 Bull",      big_15 & at_sup & h4_bull),
        ("6. Big BE (>=1.5x) @ Any Active 4H Zone + H4 Bull",     big_15 & at_any_zone & h4_bull),
        ("7. Big BE (>=1.5x) + 12h Low Sweep @ Active 4H Sup",    big_15 & at_sup & sweep12),
        ("8. Big BE (>=1.5x) Breaking Active 4H Resistance",      big_15 & res_break),
        ("9. Solid BE Breaking Active 4H Resistance",             solid_be & res_break),
    ]

    print("=== MARKET ENTRY (Next Candle Open) | 2020-2026 | SL 0.40%, 50% @ +0.25%+BE, TP +0.60%, Max 24h ===")
    for name, mask in combos:
        tdf = sim_market(df1, mask)
        print(f"  {name:52s} | 20-26: {fmt(tdf[tdf.year>=2020])} | 25-26: {fmt(tdf[tdf.year>=2025])}")

    print("\n=== 35% PULLBACK LIMIT ENTRY (4h Wait, No Same-Bar TP) | 2020-2026 | Same Short Target ===")
    for name, mask in combos:
        tdf = sim_limit(df1, mask, retrace=0.35)
        print(f"  {name:52s} | 20-26: {fmt(tdf[tdf.year>=2020])} | 25-26: {fmt(tdf[tdf.year>=2025])}")


if __name__ == "__main__":
    main()
