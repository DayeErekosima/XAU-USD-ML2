"""7-Year (2020-2026) Strictly Causal Backtest of 3 New Dynamic Bearish (SELL) Rules on Gold.

Rules tested (zero ML, $0.35 spread + $0.15/side slip, 50% Partial TP @ +1R + Breakeven + 2.5R Full TP):
  1. Liquidity Sweep + Reclaim Bearish Engulfing (M15 & H1)
  2. H1 Trend Pullback Bearish Engulfing (H1 bearish -> pullback to H1 resistance/EMA20 -> M15 BE bottom 25%)
  3. Displacement Breakdown Bearish Engulfing (body >= 1.2x median20, close bottom 20%, breaks confirmed swing low)
     - Tested both Standalone AND At an Active H4 Zone!
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATASETS_DIR
from src.zones.test_8_sell_setups import _touch_zone, build_h4_schedule, compute_1h_indicators


def _adx(h: np.ndarray, l: np.ndarray, c: np.ndarray, period: int = 14) -> np.ndarray:
    p_c = np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - p_c), np.abs(l - p_c)))
    up = h - np.roll(h, 1)
    dn = np.roll(l, 1) - l
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr_s = pd.Series(tr).ewm(alpha=1 / period, adjust=False).mean().values
    pdi = 100 * pd.Series(pdm).ewm(alpha=1 / period, adjust=False).mean().values / np.maximum(tr_s, 1e-6)
    mdi = 100 * pd.Series(mdm).ewm(alpha=1 / period, adjust=False).mean().values / np.maximum(tr_s, 1e-6)
    dx = 100 * np.abs(pdi - mdi) / np.maximum(pdi + mdi, 1e-6)
    return pd.Series(dx).ewm(alpha=1 / period, adjust=False).mean().values


def run_sim(df: pd.DataFrame, sig: np.ndarray, sl_dist_arr: np.ndarray, *, tp_rr: float = 2.5, max_hold: int = 120) -> pd.DataFrame:
    o, h, l, c = df["open"].values.astype(float), df["high"].values.astype(float), df["low"].values.astype(float), df["close"].values.astype(float)
    ts = df.index
    ho, slip = 0.175, 0.15
    trades = []
    i, n = 60, len(df) - 2
    while i < n:
        if not sig[i] or not np.isfinite(sl_dist_arr[i]) or sl_dist_arr[i] < 1.5:
            i += 1
            continue
        entry = o[i + 1] - ho - slip
        sd = float(sl_dist_arr[i])
        sl = entry + sd
        tp = entry - tp_rr * sd
        p_px = entry - 1.0 * sd
        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        exit_j = min(n, i + 1 + max_hold)
        exit_px = None
        for j in range(i + 1, exit_j + 1):
            if (h[j] + ho) >= cur_sl:
                exit_px = cur_sl + slip; exit_j = j; break
            if (l[j] + ho) <= tp:
                exit_px = tp; exit_j = j; break
            if not p_done and (l[j] + ho) <= p_px:
                real_r += 0.5; rem = 0.5; p_done = True; cur_sl = entry - 0.20
        if exit_px is None:
            exit_px = c[exit_j] + ho + slip
        tot_r = real_r + rem * ((entry - exit_px) / sd)
        trades.append({"year": int(ts[i].year), "r": tot_r})
        i = exit_j + 1
    return pd.DataFrame(trades)


def fmt(g: pd.DataFrame) -> str:
    if g.empty:
        return "n=  0"
    wr = (g["r"] > 0).mean() * 100
    gp, gl = g[g["r"] > 0]["r"].sum(), -g[g["r"] <= 0]["r"].sum()
    pf = gp / gl if gl > 0 else 99.0
    eq = g["r"].cumsum().values
    dd = np.max(np.maximum.accumulate(np.insert(eq, 0, 0)) - np.insert(eq, 0, 0))
    return f"n={len(g):4d} WR={wr:5.1f}% PF={pf:4.2f} Net={g['r'].sum():+7.1f}R DD={dd:5.1f}R"


def main() -> None:
    raw = DATASETS_DIR.parent / "raw"
    df4 = pd.read_pickle(raw / "xauusd_4h.pkl").sort_index()
    df1 = pd.read_pickle(raw / "xauusd_1h.pkl").sort_index()
    df15 = pd.read_pickle(raw / "xauusd_15m.pkl").sort_index()
    df1 = df1[df1.index >= df15.index[0]].copy()

    # --- 1H Features ---
    o1, h1, l1, c1 = df1["open"].values.astype(float), df1["high"].values.astype(float), df1["low"].values.astype(float), df1["close"].values.astype(float)
    p_o1, p_h1, p_l1, p_c1 = np.roll(o1, 1), np.roll(h1, 1), np.roll(l1, 1), np.roll(c1, 1)
    tr1 = np.maximum(h1 - l1, np.maximum(np.abs(h1 - p_c1), np.abs(l1 - p_c1)))
    atr1 = pd.Series(tr1).ewm(alpha=1 / 14, adjust=False).mean().values
    adx1 = _adx(h1, l1, c1, 14)
    ema20_1 = pd.Series(c1).ewm(span=20, adjust=False).mean().values
    ema50_1 = pd.Series(c1).ewm(span=50, adjust=False).mean().values
    body1 = np.abs(c1 - o1)
    rng1 = np.maximum(h1 - l1, 1e-6)
    med_body1 = pd.Series(body1).rolling(20).median().shift(1).values
    be1 = (p_c1 > p_o1) & (c1 < o1) & (o1 >= p_c1 - 0.15) & (c1 <= p_o1)
    # Causal 1H swing high / low (prior 12 bars, shifted so strictly past)
    sh1 = pd.Series(h1).rolling(12).max().shift(1).values
    sl1 = pd.Series(l1).rolling(12).min().shift(1).values

    # Causal Active H4 Zone touch mask on 1H
    ind1 = compute_1h_indicators(df1, df4)
    sched_times, sched_zones, sched_atrs = build_h4_schedule(df4, df1.index[0], step_h4=18)
    at_h4_zone_1h = np.zeros(len(df1), dtype=bool)
    s_ptr = 0
    for i in range(50, len(df1)):
        t_cur = df1.index[i]
        while s_ptr + 1 < len(sched_times) and sched_times[s_ptr + 1] <= t_cur:
            s_ptr += 1
        if sched_times[s_ptr] > t_cur:
            continue
        zdf, atr4 = sched_zones[s_ptr], sched_atrs[s_ptr]
        if zdf.empty or not np.isfinite(atr4):
            continue
        tol = 0.20 * atr4
        for _, z in zdf.iterrows():
            if z["status"] == "active" and _touch_zone(i, ind1, z, tol):
                at_h4_zone_1h[i] = True
                break

    # --- M15 Features ---
    o15, h15, l15, c15 = df15["open"].values.astype(float), df15["high"].values.astype(float), df15["low"].values.astype(float), df15["close"].values.astype(float)
    p_o15, p_h15, p_l15, p_c15 = np.roll(o15, 1), np.roll(h15, 1), np.roll(l15, 1), np.roll(c15, 1)
    tr15 = np.maximum(h15 - l15, np.maximum(np.abs(h15 - p_c15), np.abs(l15 - p_c15)))
    atr15 = pd.Series(tr15).ewm(alpha=1 / 14, adjust=False).mean().values
    body15 = np.abs(c15 - o15)
    rng15 = np.maximum(h15 - l15, 1e-6)
    med_body15 = pd.Series(body15).rolling(20).median().shift(1).values
    be15 = (p_c15 > p_o15) & (c15 < o15) & (o15 >= p_c15 - 0.15) & (c15 <= p_o15)
    sh15 = pd.Series(h15).rolling(16).max().shift(1).values
    sl15 = pd.Series(l15).rolling(16).min().shift(1).values

    # Map closed H1 bearish trend + H1 EMA20 supply band causally onto M15 (available at H1 close!)
    h1_ctx = pd.DataFrame({
        "h1_bear": (ema20_1 < ema50_1) & (adx1 >= 20),
        "h1_ema20": ema20_1,
        "h1_atr": atr1,
        "h1_at_h4_zone": at_h4_zone_1h,
    }, index=df1.index + pd.Timedelta(hours=1)).reindex(df15.index, method="ffill")

    # === DYNAMIC RULE 1: Liquidity Sweep + Reclaim + Above-Avg Bearish Engulfing ===
    # On 1H: sweeps 12-bar swing high (this bar or prev bar), closes below it, BE with body >= 1.2x median20
    sweep1 = ((h1 > sh1) | (p_h1 > np.roll(sh1, 1))) & (c1 < sh1)
    r1_1h = be1 & sweep1 & (body1 >= 1.2 * med_body1)
    r1_1h_zone = r1_1h & at_h4_zone_1h

    # On M15: sweeps 16-bar swing high, closes below it, BE with body >= 1.2x median20
    sweep15 = ((h15 > sh15) | (p_h15 > np.roll(sh15, 1))) & (c15 < sh15)
    r1_15m = be15 & sweep15 & (body15 >= 1.2 * med_body15)

    # === DYNAMIC RULE 2: H1 Trend Pullback Bearish Engulfing (M15) ===
    # Closed H1 bearish (EMA20<EMA50 & ADX>=20) + M15 retraces into H1 EMA20 supply band + M15 BE bottom 25%
    in_h1_supply = (h15 >= (h1_ctx["h1_ema20"].values - 0.25 * h1_ctx["h1_atr"].values)) & (c15 <= (h1_ctx["h1_ema20"].values + 0.35 * h1_ctx["h1_atr"].values))
    r2_15m = h1_ctx["h1_bear"].fillna(False).values & in_h1_supply & be15 & (((c15 - l15) / rng15) <= 0.25)
    r2_15m_zone = r2_15m & h1_ctx["h1_at_h4_zone"].fillna(False).values

    # === DYNAMIC RULE 3: Displacement Breakdown Bearish Engulfing ===
    # Body >= 1.2x median20, close in bottom 20%, decisively breaks confirmed swing low (close < sl - 0.1*ATR)
    r3_1h = be1 & (body1 >= 1.2 * med_body1) & (((c1 - l1) / rng1) <= 0.20) & (c1 < (sl1 - 0.10 * atr1))
    r3_1h_zone = r3_1h & at_h4_zone_1h
    r3_15m = be15 & (body15 >= 1.2 * med_body15) & (((c15 - l15) / rng15) <= 0.20) & (c15 < (sl15 - 0.10 * atr15))

    print("=== 7-YEAR (2020-2026) BACKTEST: 3 NEW DYNAMIC BEARISH RULES (50% Partial @ +1R + BE, TP 2.5R) ===\n")
    tests = [
        ("Rule 1A: Sweep + Reclaim BE (1H, Standalone)",     df1,  r1_1h,      c1 * 0.006, 72),
        ("Rule 1B: Sweep + Reclaim BE (1H @ Active H4 Zone)",df1,  r1_1h_zone, c1 * 0.006, 72),
        ("Rule 1C: Sweep + Reclaim BE (M15, Standalone)",    df15, r1_15m,     1.5 * atr15, 64),
        ("Rule 2A: H1 Trend Pullback BE (M15, Standalone)",  df15, r2_15m,     1.5 * atr15, 64),
        ("Rule 2B: H1 Trend Pullback BE (M15 @ Active H4)",  df15, r2_15m_zone,1.5 * atr15, 64),
        ("Rule 3A: Displacement Breakdown BE (1H, Anywhere)",df1,  r3_1h,      c1 * 0.006, 72),
        ("Rule 3B: Displacement Breakdown BE (1H @ Active H4)",df1,r3_1h_zone, c1 * 0.006, 72),
        ("Rule 3C: Displacement Breakdown BE (M15, Anywhere)",df15,r3_15m,     1.5 * atr15, 64),
    ]
    for label, d, s, sd, mh in tests:
        tdf = run_sim(d, s, sd, tp_rr=2.5, max_hold=mh)
        g20 = tdf[tdf["year"] <= 2024] if not tdf.empty else tdf
        g25 = tdf[tdf["year"] >= 2025] if not tdf.empty else tdf
        print(f"  {label:52s} | 20-24: {fmt(g20)} | 25-26: {fmt(g25)} | 7Y ALL: {fmt(tdf)}")


if __name__ == "__main__":
    main()
