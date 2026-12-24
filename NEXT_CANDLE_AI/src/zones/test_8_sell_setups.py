"""16-Year (2010-2026) Apples-to-Apples Backtest of 8 Distinct 4-Rule SELL Setups on H4 Zones + 1H.

Strictly causal (zero look-ahead), rule-based only, SELLs only, $0.35 spread + $0.15/side slip.
Benchmarks Setups A-H against the user's Original 4-Rule Setup (#0).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATASETS_DIR
from src.zones.h4_sr_engine import ZoneConfig, detect_h4_zones_at


def compute_1h_indicators(df1: pd.DataFrame, df4: pd.DataFrame) -> dict[str, np.ndarray]:
    o, h, l, c = df1["open"].values.astype(float), df1["high"].values.astype(float), df1["low"].values.astype(float), df1["close"].values.astype(float)
    p_o, p_h, p_l, p_c = np.roll(o, 1), np.roll(h, 1), np.roll(l, 1), np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - p_c), np.abs(l - p_c)))
    atr1 = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values
    atr1_med20 = pd.Series(atr1).rolling(20).median().values

    # Causal RSI14 on 1H
    delta = np.diff(c, prepend=c[0])
    gain = pd.Series(np.where(delta > 0, delta, 0.0)).ewm(alpha=1 / 14, adjust=False).mean().values
    loss = pd.Series(np.where(delta < 0, -delta, 0.0)).ewm(alpha=1 / 14, adjust=False).mean().values
    rsi14 = 100.0 - 100.0 / (1.0 + gain / np.maximum(loss, 1e-9))

    # Causal H4 EMA20 < EMA50 mapped onto 1H (strictly after H4 bar closes!)
    c4 = df4["close"].astype(float)
    h4_bear_s = (c4.ewm(span=20, adjust=False).mean() < c4.ewm(span=50, adjust=False).mean()).astype(int)
    h4_bear_s.index = df4.index + pd.Timedelta(hours=4)
    h4_bear = h4_bear_s.reindex(df1.index, method="ffill").fillna(0).values > 0.5

    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    be = (p_c > p_o) & (c < o) & (o >= p_c - 0.15) & (c <= p_o)
    be_strong = be & (body / rng >= 0.60) & (body >= 0.60 * atr1)
    be[:50] = False
    be_strong[:50] = False

    return dict(
        o=o, h=h, l=l, c=c, p_o=p_o, p_h=p_h, p_l=p_l, p_c=p_c,
        atr1=atr1, atr1_med20=atr1_med20, rsi14=rsi14, rsi14_prev=np.roll(rsi14, 1),
        h4_bear=h4_bear, be=be, be_strong=be_strong, hours=df1.index.hour.values, ts=df1.index,
    )


def build_h4_schedule(df4: pd.DataFrame, start_ts: pd.Timestamp, step_h4: int = 18):
    cfg = ZoneConfig(swing_left=6, swing_right=6, cluster_eps_atr=0.35, max_cluster_width_atr=0.70, lookback_bars=1000)
    start_h4 = max(cfg.lookback_bars, int(np.searchsorted(df4.index, start_ts)) - step_h4)
    times, zones, atrs = [], [], []
    for t in range(start_h4, len(df4), step_h4):
        zdf, _, win = detect_h4_zones_at(df4, as_of_idx=t, cfg=cfg)
        times.append(df4.index[t] + pd.Timedelta(hours=4))
        zones.append(zdf)
        atrs.append(float(win["atr_14"].iloc[-1]))
    return times, zones, atrs


def simulate_setup(name: str, ind: dict, sched, rule_fn, *, spread=0.35, slip=0.15, max_hold=72) -> pd.DataFrame:
    o, h, l, c, ts = ind["o"], ind["h"], ind["l"], ind["c"], ind["ts"]
    sched_times, sched_zones, sched_atrs = sched
    ho = spread * 0.5
    trades = []
    i, n = 50, len(o) - 2
    s_ptr = 0

    while i < n:
        t_cur = ts[i]
        while s_ptr + 1 < len(sched_times) and sched_times[s_ptr + 1] <= t_cur:
            s_ptr += 1
        if sched_times[s_ptr] > t_cur:
            i += 1
            continue

        zdf, atr_h4 = sched_zones[s_ptr], sched_atrs[s_ptr]
        if zdf.empty or not np.isfinite(atr_h4) or not np.isfinite(ind["atr1"][i]):
            i += 1
            continue

        res = rule_fn(i, ind, zdf, atr_h4)
        if res is None:
            i += 1
            continue

        sl_dist, tp_dist, use_partial_be = res
        entry = o[i + 1] - ho - slip
        if not np.isfinite(sl_dist) or sl_dist < 1.5 or tp_dist < 2.0:
            i += 1
            continue

        sl = entry + sl_dist
        tp = entry - tp_dist
        p_px = entry - 1.0 * sl_dist
        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        exit_j = min(n, i + 1 + max_hold)
        exit_px = None

        for j in range(i + 1, exit_j + 1):
            if (h[j] + ho) >= cur_sl:
                exit_px = cur_sl + slip; exit_j = j; break
            if (l[j] + ho) <= tp:
                exit_px = tp; exit_j = j; break
            if use_partial_be and not p_done and (l[j] + ho) <= p_px:
                real_r += 0.5; rem = 0.5; p_done = True; cur_sl = entry - 0.20

        if exit_px is None:
            exit_px = c[exit_j] + ho + slip

        tot_r = real_r + rem * ((entry - exit_px) / sl_dist)
        trades.append({"year": ts[i].year, "r": tot_r, "pnl_usd": tot_r * sl_dist})
        i = exit_j + 1

    return pd.DataFrame(trades)


def _touch_zone(i, ind, z, tol):
    return max(ind["h"][i], ind["p_h"][i]) >= (z["zone_low"] - tol) and min(ind["l"][i], ind["p_l"][i]) <= (z["zone_high"] + tol)


def main() -> None:
    raw = DATASETS_DIR.parent / "raw"
    df4 = pd.read_pickle(raw / "xauusd_4h.pkl").sort_index()
    df1 = pd.read_pickle(raw / "xauusd_1h.pkl").sort_index()
    ind = compute_1h_indicators(df1, df4)
    sched = build_h4_schedule(df4, df1.index[0], step_h4=18)
    print(f"Running 9 SELL-only 4-Rule Setups across 16 years ({len(df1):,} 1H bars, {len(sched[0])} causal H4 zone snapshots)\n")

    # 0. Original Benchmark
    def r0(i, ind, zdf, atr4):
        if not ind["be"][i]: return None
        tol = 0.20 * atr4
        for _, z in zdf.iterrows():
            if z["status"] == "active" and _touch_zone(i, ind, z, tol):
                return (15.0, max(20.0 + (ind["o"][i + 1] - ind["c"][i]), 5.0), False)
        return None

    # A. ATR-Adaptive Zone Rejection/Breakdown (London/NY, strong BE, close < zone_low, 1.2/2.4 ATR + Partial/BE)
    def rA(i, ind, zdf, atr4):
        if not ind["be_strong"][i] or not (7 <= ind["hours"][i] < 17): return None
        tol = 0.20 * atr4
        for _, z in zdf.iterrows():
            if z["status"] == "active" and _touch_zone(i, ind, z, tol) and ind["c"][i] < z["zone_low"]:
                sd = 1.2 * ind["atr1"][i]
                return (sd, 2.4 * ind["atr1"][i], True)
        return None

    # B. H4 Trend-Aligned Zone Engulfing (H4 EMA20<EMA50, SL=High+$1 capped 1.5*ATR1, TP=2.0R)
    def rB(i, ind, zdf, atr4):
        if not ind["be"][i] or not ind["h4_bear"][i]: return None
        tol = 0.20 * atr4
        for _, z in zdf.iterrows():
            if z["status"] == "active" and _touch_zone(i, ind, z, tol):
                sd = min(max(ind["h"][i] - ind["o"][i + 1] + 1.0, 0.6 * ind["atr1"][i]), 1.5 * ind["atr1"][i])
                return (sd, 2.0 * sd, False)
        return None

    # C. H4 Resistance Liquidity Sweep (wick > zone_high, red close < zone_high, Score>=60, SL=wick+$1, TP=2.0R + Partial/BE)
    def rC(i, ind, zdf, atr4):
        if not (ind["c"][i] < ind["o"][i]): return None
        for _, z in zdf.iterrows():
            if z["zone_type"] == "resistance" and z["status"] == "active" and z["zone_score"] >= 60.0:
                if ind["h"][i] > z["zone_high"] and ind["c"][i] < z["zone_high"]:
                    sd = min(max(ind["h"][i] - ind["o"][i + 1] + 1.0, 0.5 * ind["atr1"][i]), 1.8 * ind["atr1"][i])
                    return (sd, 2.0 * sd, True)
        return None

    # D. Active H4 Support Breakdown Momentum (1H BE at Active H4 Support closing below zone_low - 0.1*ATR1)
    def rD(i, ind, zdf, atr4):
        if not ind["be"][i]: return None
        tol = 0.20 * atr4
        for _, z in zdf.iterrows():
            if z["zone_type"] == "support" and z["status"] == "active" and _touch_zone(i, ind, z, tol):
                if ind["c"][i] < (z["zone_low"] - 0.10 * ind["atr1"][i]):
                    sd = 1.2 * ind["atr1"][i]
                    return (sd, 2.5 * ind["atr1"][i], True)
        return None

    # E. Overbought Exhaustion at H4 Resistance (prev RSI14 >= 65 + 1H BE at Active H4 Resistance)
    def rE(i, ind, zdf, atr4):
        if not ind["be"][i] or ind["rsi14_prev"][i] < 65.0: return None
        tol = 0.20 * atr4
        for _, z in zdf.iterrows():
            if z["zone_type"] == "resistance" and z["status"] == "active" and _touch_zone(i, ind, z, tol):
                sd = 1.3 * ind["atr1"][i]
                return (sd, 2.6 * ind["atr1"][i], True)
        return None

    # F. Broken Support Role-Reversal Retest (Flip Zone + H4 EMA20<EMA50)
    def rF(i, ind, zdf, atr4):
        if not ind["be"][i] or not ind["h4_bear"][i]: return None
        tol = 0.25 * atr4
        for _, z in zdf.iterrows():
            if z["zone_type"] == "support" and z["status"] == "broken" and _touch_zone(i, ind, z, tol):
                sd = 1.2 * ind["atr1"][i]
                return (sd, 2.4 * ind["atr1"][i], True)
        return None

    # G. High-Rejection Active Zone (rejection_strength >= 1.0 ATR) + 3.0R Runner + Partial/BE
    def rG(i, ind, zdf, atr4):
        if not ind["be"][i]: return None
        tol = 0.20 * atr4
        for _, z in zdf.iterrows():
            if z["status"] == "active" and z["rejection_strength"] >= 1.0 and _touch_zone(i, ind, z, tol):
                sd = 1.5 * ind["atr1"][i]
                return (sd, 3.0 * sd, True)
        return None

    # H. LDN/NY Overlap Volatility Expansion Breakdown (12-17 UTC, ATR1 > median20, Active H4 Zone)
    def rH(i, ind, zdf, atr4):
        if not ind["be"][i] or not (12 <= ind["hours"][i] < 17): return None
        if ind["atr1"][i] <= ind["atr1_med20"][i]: return None
        tol = 0.20 * atr4
        for _, z in zdf.iterrows():
            if z["status"] == "active" and _touch_zone(i, ind, z, tol):
                sd = 1.2 * ind["atr1"][i]
                return (sd, 2.0 * sd, True)
        return None

    setups = [
        ("0. ORIGINAL (1H BE + Active Zone + $15/$20)", r0),
        ("A. ATR-Adaptive Rejection/Breakdown (LDN/NY)", rA),
        ("B. H4 Trend-Aligned Zone Engulfing (2:1)",     rB),
        ("C. H4 Resistance Liquidity Sweep (Score>=60)", rC),
        ("D. Active H4 Support Breakdown Momentum",      rD),
        ("E. Overbought Exhaustion (RSI>=65) at Res",    rE),
        ("F. Broken Support Role-Reversal Flip (H4 Dn)", rF),
        ("G. High-Rejection Zone (>=1 ATR) + 3R Runner", rG),
        ("H. LDN/NY Overlap Vol-Expansion Breakdown",    rH),
    ]

    summary = []
    for title, fn in setups:
        tdf = simulate_setup(title, ind, sched, fn)
        print(f"=== {title} ===")
        if tdf.empty:
            print("  No trades.\n")
            continue
        row_s = {"setup": title}
        for era, m in [("2010-19", tdf["year"] <= 2019), ("2020-24", (tdf["year"] >= 2020) & (tdf["year"] <= 2024)), ("2025-26", tdf["year"] >= 2025), ("ALL 16Y", np.ones(len(tdf), dtype=bool))]:
            g = tdf[m]
            if g.empty:
                print(f"  {era:8s} | n=  0")
                continue
            wr = (g["r"] > 0).mean() * 100
            gp, gl = g[g["r"] > 0]["r"].sum(), -g[g["r"] <= 0]["r"].sum()
            pf = gp / gl if gl > 0 else 99.0
            eq = g["r"].cumsum().values
            dd = np.max(np.maximum.accumulate(np.insert(eq, 0, 0)) - np.insert(eq, 0, 0))
            print(f"  {era:8s} | n={len(g):3d} | WR={wr:5.1f}% | PF={pf:4.2f} | Net={g['r'].sum():+6.1f}R | MaxDD={dd:5.1f}R")
            if era == "ALL 16Y":
                row_s.update(n=len(g), wr=wr, pf=pf, net_r=g["r"].sum(), dd=dd)
            if era == "2025-26":
                row_s.update(pf_2526=pf, net_2526=g["r"].sum(), n_2526=len(g))
        summary.append(row_s)
        print()

    print("=== LEADERBOARD RANKED BY ALL-16-YEAR PROFIT FACTOR ===")
    for s in sorted(summary, key=lambda x: x.get("pf", 0), reverse=True):
        print(f"  {s['setup']:46s} | 16Y: n={s.get('n',0):3d} WR={s.get('wr',0):4.1f}% PF={s.get('pf',0):4.2f} Net={s.get('net_r',0):+5.1f}R DD={s.get('dd',0):4.1f}R | 25-26: n={s.get('n_2526',0):2d} PF={s.get('pf_2526',0):4.2f} Net={s.get('net_2526',0):+5.1f}R")


if __name__ == "__main__":
    main()
