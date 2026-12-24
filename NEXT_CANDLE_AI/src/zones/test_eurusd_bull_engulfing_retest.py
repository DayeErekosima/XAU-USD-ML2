"""Thorough EUR/USD 1H Bullish Engulfing & Pullback/Retest Study (2010-2026, 2020-2026, 2025-2026).

Zero ML, zero look-ahead, realistic EUR/USD friction (1.0 pip spread + 0.2 pip/side slip).
Strict no-same-bar-TP on all pullback/retest limit entries!

Tests:
  1. Raw Predictor Power: Forward UP vs DOWN move (3h, 6h, 12h, 24h)
  2. Immediate Market Entry vs 35% & 50% Pullback/Retest Limit Entry across:
     - A. Normal 1H Bullish Engulfing
     - B. Solid 1H Bullish Engulfing (body >= 60%, top 25% close)
     - C. Big 1H Bullish Engulfing (>= 1.5x median body & >= 1.0x ATR)
     - D. Liquidity Sweep of 12h Low + Solid Bullish Engulfing (sweep & reclaim!)
     - E. Liquidity Sweep of 24h Low + Solid Bullish Engulfing
     - F. End-of-Trend (>=2 Prior Lower Lows) + Solid Bullish Engulfing
     - G. Solid Bullish Engulfing + H4 Bull Trend (EMA20 > EMA50)
     - H. Liquidity Sweep of 24h Low + Solid BE + H4 Bull Trend
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.zones.h4_sr_engine import detect_swing_points


ROOT = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR")
EU_DATA = ROOT / "eurusd-predictor" / "data"


def sim_market(df: pd.DataFrame, sig: np.ndarray, sl_pct=0.25, part_r=0.70, tp_rr=2.5, max_hold=72) -> pd.DataFrame:
    o, h, l, c = df["open"].values, df["high"].values, df["low"].values, df["close"].values
    ts = df.index
    ho, slip, be_buf = 0.05, 0.02, 0.02
    rows = []
    i, n = 50, len(df) - 2
    while i < n:
        if not sig[i]:
            i += 1
            continue
        entry = o[i + 1] + ho + slip
        sd = entry * (sl_pct / 100.0)
        sl, tp, p_px = entry - sd, entry + tp_rr * sd, entry + part_r * sd
        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        ej = min(n, i + 1 + max_hold)
        ep = None
        for j in range(i + 1, ej + 1):
            blo, bhi = l[j] - ho, h[j] - ho
            if blo <= cur_sl: ep = cur_sl - slip; ej = j; break
            if bhi >= tp: ep = tp; ej = j; break
            if not p_done and bhi >= p_px:
                real_r += 0.5 * part_r; rem = 0.5; p_done = True; cur_sl = entry + be_buf
        if ep is None:
            ep = c[ej] - ho - slip
        rows.append({"year": int(ts[i].year), "r": real_r + rem * ((ep - entry) / sd), "hold_h": int(ej - (i + 1) + 1)})
        i = ej + 1
    return pd.DataFrame(rows)


def sim_retest(df: pd.DataFrame, sig: np.ndarray, retrace=0.50, wait_bars=4, sl_pct=0.25, part_r=0.70, tp_rr=2.5, max_hold=72) -> pd.DataFrame:
    o, h, l, c = df["open"].values, df["high"].values, df["low"].values, df["close"].values
    ts = df.index
    ho, slip, be_buf = 0.05, 0.02, 0.02
    rows = []
    i, n = 50, len(df) - 2
    while i < n:
        if not sig[i]:
            i += 1
            continue
        lim_px = c[i] - retrace * (c[i] - o[i])
        fill_j = None
        for k in range(i + 1, min(n, i + 1 + wait_bars)):
            if (l[k] + ho) <= lim_px:
                fill_j = k
                break
        if fill_j is None:
            i += 1
            continue
        entry = lim_px + 0.01
        sd = entry * (sl_pct / 100.0)
        sl, tp, p_px = entry - sd, entry + tp_rr * sd, entry + part_r * sd
        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        ej = min(n, fill_j + max_hold)
        ep = None
        # Strict no-same-bar-TP on fill bar
        if (l[fill_j] - ho) <= cur_sl:
            ep = cur_sl - slip; ej = fill_j
        else:
            for j in range(fill_j + 1, ej + 1):
                blo, bhi = l[j] - ho, h[j] - ho
                if blo <= cur_sl: ep = cur_sl - slip; ej = j; break
                if bhi >= tp: ep = tp; ej = j; break
                if not p_done and bhi >= p_px:
                    real_r += 0.5 * part_r; rem = 0.5; p_done = True; cur_sl = entry + be_buf
        if ep is None:
            ep = c[ej] - ho - slip
        rows.append({"year": int(ts[i].year), "r": real_r + rem * ((ep - entry) / sd), "hold_h": int(ej - fill_j + 1)})
        i = ej + 1
    return pd.DataFrame(rows)


def fmt(g: pd.DataFrame) -> str:
    if g.empty:
        return "n=   0"
    wr = (g["r"] > 0).mean() * 100.0
    gp, gl = g[g["r"] > 0]["r"].sum(), -g[g["r"] <= 0]["r"].sum()
    pf = gp / gl if gl > 0 else 99.0
    eq = g["r"].cumsum().values
    dd = float(np.max(np.maximum.accumulate(np.insert(eq, 0, 0.0)) - np.insert(eq, 0, 0.0)))
    tag = " [PASS >=60%]" if wr >= 60.0 and pf >= 1.10 else ""
    return f"n={len(g):4d} WR={wr:5.1f}% PF={pf:4.2f} Net={g['r'].sum():+7.1f}R DD={dd:5.1f}R{tag}"


def main() -> None:
    eu4 = pd.read_pickle(EU_DATA / "eurusd_4h.pkl").sort_index()
    eu1 = pd.read_pickle(EU_DATA / "eurusd_1h.pkl").sort_index()
    eu1_s = eu1[eu1.index >= "2010-01-01"][["open", "high", "low", "close"]].astype(float) * 1000.0

    o, h, l, c = eu1_s["open"].values, eu1_s["high"].values, eu1_s["low"].values, eu1_s["close"].values
    p_o, p_l, p_c = np.roll(o, 1), np.roll(l, 1), np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - p_c), np.abs(l - p_c)))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    med_b = pd.Series(body).rolling(20).median().shift(1).values
    lo12 = pd.Series(l).rolling(12).min().shift(1).values
    lo24 = pd.Series(l).rolling(24).min().shift(1).values

    c4 = eu4["close"].astype(float)
    h4_bull_s = (c4.ewm(span=20, adjust=False).mean() > c4.ewm(span=50, adjust=False).mean()).astype(int)
    h4_bull_s.index = eu4.index + pd.Timedelta(hours=4)
    h4_bull = h4_bull_s.reindex(eu1_s.index, method="ffill").fillna(0).values > 0.5

    # Causal >=2 Prior Lower Lows state (based on confirmed 4-left/4-right swing lows)
    swings = detect_swing_points(eu1_s, left=4, right=4)
    sl_df = swings[swings["swing_type"] == "support"].sort_values("confirmed_idx").reset_index(drop=True)
    in_ll2 = np.zeros(len(eu1_s), dtype=bool)
    conf_idx = sl_df["confirmed_idx"].values
    sl_px = sl_df["wick_extreme"].values
    ptr = -1
    for i in range(len(eu1_s)):
        while ptr + 1 < len(conf_idx) and conf_idx[ptr + 1] <= i:
            ptr += 1
        if ptr >= 2 and sl_px[ptr - 2] > sl_px[ptr - 1] > sl_px[ptr]:
            in_ll2[i] = True

    base_be = (p_c < p_o) & (c > o) & (o <= p_c + 0.05) & (c >= p_o)
    solid_be = base_be & ((body / rng) >= 0.60) & (((h - c) / rng) <= 0.25)
    big_be = solid_be & (body >= 1.5 * med_b) & (body >= 1.0 * atr)
    sweep12 = (np.minimum(l, p_l) < lo12) & (c > lo12)
    sweep24 = (np.minimum(l, p_l) < lo24) & (c > lo24)
    base_be[:50] = solid_be[:50] = big_be[:50] = False

    # 1. Raw Predictor Power on Solid Bullish Engulfing
    print("=" * 110)
    print("1. RAW PREDICTOR POWER — EUR/USD 1H SOLID BULLISH ENGULFING (2010-2026)")
    print("=" * 110)
    idxs = np.where(solid_be)[0]
    idxs = idxs[idxs < len(eu1_s) - 26]
    print(f"Total Solid 1H Bullish Engulfings: {len(idxs):,}")
    for hrs in (3, 6, 12, 24):
        ups = [max(0.0, (np.max(h[k + 1 : k + 1 + hrs]) - o[k + 1]) / o[k + 1] * 100.0) for k in idxs]
        dns = [max(0.0, (o[k + 1] - np.min(l[k + 1 : k + 1 + hrs])) / o[k + 1] * 100.0) for k in idxs]
        close_up = np.mean([c[k + hrs] > o[k + 1] for k in idxs]) * 100.0
        print(f"  Next {hrs:2d}h | Close Higher = {close_up:5.1f}% | Avg Max UP = +{np.mean(ups):.3f}% vs Avg Max DOWN = -{np.mean(dns):.3f}%")

    setups = [
        ("A. Normal 1H Bullish Engulfing",                   base_be),
        ("B. Solid 1H Bullish Engulfing (body>=60%, top25)", solid_be),
        ("C. Big 1H Bullish Engulfing (>=1.5x, >=1.0 ATR)",  big_be),
        ("D. 12h Low Sweep + Solid Bullish Engulfing",       solid_be & sweep12),
        ("E. 24h Low Sweep + Solid Bullish Engulfing",       solid_be & sweep24),
        ("F. >=2 Prior Lower Lows + Solid BE (End-of-Trend)", solid_be & in_ll2),
        ("G. Solid Bullish Engulfing + H4 Bull Trend",       solid_be & h4_bull),
        ("H. 24h Low Sweep + Solid BE + H4 Bull Trend",      solid_be & sweep24 & h4_bull),
    ]

    for mode_label, fn in [
        ("2. IMMEDIATE MARKET ENTRY (SL 0.25%, 50% @ +0.70R + BE, TP 2.5R)", lambda m: sim_market(eu1_s, m)),
        ("3. 35% PULLBACK RETEST LIMIT (4h Wait, No Same-Bar TP, Same SL/TP)", lambda m: sim_retest(eu1_s, m, retrace=0.35)),
        ("4. 50% PULLBACK RETEST LIMIT (4h Wait, No Same-Bar TP, Same SL/TP)", lambda m: sim_retest(eu1_s, m, retrace=0.50)),
    ]:
        print("\n" + "=" * 110)
        print(mode_label)
        print("=" * 110)
        for name, mask in setups:
            tdf = fn(mask)
            print(f"  {name}")
            print(f"    16Y: {fmt(tdf)} | 7Y (20-26): {fmt(tdf[tdf.year>=2020])} | 2Y (25-26): {fmt(tdf[tdf.year>=2025])}")


if __name__ == "__main__":
    main()
