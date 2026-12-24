"""GBP/JPY SELL Engines Test (Full History, 2020-2026, & 2025-2026):
  1. EUR/USD Champion SELL: Setup D + Rule 3B (Active 4H Support Break OR Big 1H BE Breaking 12H Low @ 4H Zone)
  2. Gold Champion SELL: 4-Signal Engine (1H H&S + #15 Body + #12 First-Touch + Master BE @ 4H Zones, 2x on >=2 agree)
     - Plus each of the 4 Gold SELL signals individually!

Zero ML, zero look-ahead, realistic GBP/JPY friction (2.5 pips spread + 0.5 pip/side slip).
OHLC scaled x10.0 so h4_sr_engine 2-decimal rounding preserves 0.1-pip precision
(1.0 pip = 0.10 scaled, half-spread = 0.125, slip = 0.05, be_buf = 0.05).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.zones.h4_sr_engine import ZoneConfig, detect_h4_zones_at
from src.zones.head_and_shoulders import HSConfig, detect_head_and_shoulders
from src.zones.test_8_sell_setups import _touch_zone, compute_1h_indicators


ROOT = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR")
GJ_DATA = ROOT / "gbpjpy-predictor" / "data"


def fmt(g: pd.DataFrame) -> str:
    if g.empty:
        return "n=  0"
    wr = (g["r"] > 0).mean() * 100.0
    gp, gl = g[g["r"] > 0]["r"].sum(), -g[g["r"] <= 0]["r"].sum()
    pf = gp / gl if gl > 0 else 99.0
    eq = g["r"].cumsum().values
    dd = float(np.max(np.maximum.accumulate(np.insert(eq, 0, 0.0)) - np.insert(eq, 0, 0.0)))
    tag = " [PASS >=60%]" if wr >= 60.0 and pf >= 1.10 else ""
    return f"n={len(g):3d} WR={wr:5.1f}% PF={pf:4.2f} Net={g['r'].sum():+6.1f}R DD={dd:4.1f}R{tag}"


def main() -> None:
    df4 = pd.read_pickle(GJ_DATA / "gbpjpy_4h.pkl").sort_index()
    df1 = pd.read_pickle(GJ_DATA / "gbpjpy_1h.pkl").sort_index()
    print(f"GBP/JPY 1H: {df1.index[0]} -> {df1.index[-1]} ({len(df1):,} bars)")
    print(f"GBP/JPY 4H: {df4.index[0]} -> {df4.index[-1]} ({len(df4):,} bars)")

    # Scale x10.0 (1 pip = 0.10 scaled, 2.5p spread -> ho=0.125, 0.5p slip -> 0.05)
    df4_s = df4[["open", "high", "low", "close"]].astype(float) * 10.0
    df1_s = df1[["open", "high", "low", "close"]].astype(float) * 10.0

    # Keep 2010+ in 1H for consistent 16Y / 7Y / 2Y comparison
    df1_s = df1_s[df1_s.index >= "2010-01-01"].copy()
    ind = compute_1h_indicators(df1_s, df4_s)
    o, h, l, c, ts = ind["o"], ind["h"], ind["l"], ind["c"], ind["ts"]
    p_o, p_h, p_l, p_c = ind["p_o"], ind["p_h"], ind["p_l"], ind["p_c"]
    atr1 = ind["atr1"]
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    med_b = pd.Series(body).rolling(20).median().shift(1).values
    sl12 = pd.Series(l).rolling(12).min().shift(1).values

    # Bearish engulfing (0.5 pip gap tolerance = 0.05 scaled)
    be = (p_c > p_o) & (c < o) & (o >= p_c - 0.05) & (c <= p_o)
    be[:50] = False

    print("Building strictly causal GBP/JPY H4 S&R zone schedule (step=18 H4 bars)...")
    cfg = ZoneConfig(swing_left=6, swing_right=6, cluster_eps_atr=0.35, max_cluster_width_atr=0.70, lookback_bars=1000)
    start_h4 = max(cfg.lookback_bars, int(np.searchsorted(df4_s.index, df1_s.index[0])) - 18)
    st, sz, sa = [], [], []
    for t in range(start_h4, len(df4_s), 18):
        zdf, _, win = detect_h4_zones_at(df4_s, as_of_idx=t, cfg=cfg)
        st.append(df4_s.index[t] + pd.Timedelta(hours=4))
        sz.append(zdf)
        sa.append(float(win["atr_14"].iloc[-1]))

    # Signal 1: 1H Head & Shoulders
    print("Detecting strictly causal GBP/JPY 1H Head & Shoulders...")
    hs = detect_head_and_shoulders(df1_s, HSConfig(4, 4))
    s_hs = np.zeros(len(df1_s), dtype=bool)
    hs_rs_sl: dict[int, float] = {}
    for _, p in hs.iterrows():
        bi = int(p["break_idx"])
        s_hs[bi] = True
        hs_rs_sl[bi] = float(p["rs_price"]) + 0.20 * float(p["atr_at_break"])

    s_r15 = np.zeros(len(df1_s), dtype=bool)
    s_r12 = np.zeros(len(df1_s), dtype=bool)
    s_be = np.zeros(len(df1_s), dtype=bool)
    at_h4 = np.zeros(len(df1_s), dtype=bool)
    at_h4_sup_brk = np.zeros(len(df1_s), dtype=bool)

    touched: set[tuple[str, float]] = set()
    sp = 0
    for i in range(50, len(df1_s) - 2):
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
            if _touch_zone(i, ind, z, tol):
                at_h4[i] = True
                if be[i]:
                    s_be[i] = True
                if z["zone_type"] == "support" and c[i] < (z_lo - 0.10 * atr1[i]):
                    at_h4_sup_brk[i] = True
            if z["zone_type"] == "resistance" and h[i] >= z_lo and l[i] <= z_hi:
                zk = (str(z["first_detected"]), round(z_lo, 0))
                is_first = zk not in touched
                touched.add(zk)
                if is_first and c[i] < o[i] and c[i] < z_hi:
                    s_r12[i] = True
                if o[i] >= z_lo and c[i] < z_lo and c[i] < o[i] and (body[i] / rng[i]) >= 0.55 and ((c[i] - l[i]) / rng[i]) <= 0.25:
                    s_r15[i] = True

    rule_3b = be & at_h4 & (body >= 1.2 * med_b) & (((c - l) / rng) <= 0.20) & (c < (sl12 - 0.10 * atr1))
    setup_d_3b = (be & at_h4_sup_brk) | rule_3b

    def sim_sell(sigs_dict: dict[str, np.ndarray], *, sl_pct=0.45, partial_r=0.70, tp_rr=2.50, use_hs_sl=False, allow_2x=True) -> pd.DataFrame:
        names = list(sigs_dict.keys())
        roll_m = {k: (pd.Series(m.astype(int)).rolling(4, min_periods=1).max().values > 0.5) for k, m in sigs_dict.items()}
        ho, slip, be_buf = 0.125, 0.05, 0.05
        rows = []
        i, n = 60, len(df1_s) - 2
        while i < n:
            fired = [k for k in names if sigs_dict[k][i]]
            if not fired:
                i += 1
                continue
            n_rec = sum(1 for k in names if roll_m[k][i])
            mult = 2.0 if (allow_2x and len(names) > 1 and n_rec >= 2) else 1.0
            entry = o[i + 1] - ho - slip
            if use_hs_sl and fired == ["HS"]:
                sd = hs_rs_sl[i] - entry
                if not np.isfinite(sd) or sd < 1.0 or sd > entry * 0.05:
                    i += 1
                    continue
            else:
                sd = entry * (sl_pct / 100.0)
            sl, tp, p_px = entry + sd, entry - tp_rr * sd, entry - partial_r * sd
            p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
            ej = min(n, i + 1 + 72)
            ep = None
            for j in range(i + 1, ej + 1):
                if (h[j] + ho) >= cur_sl: ep = cur_sl + slip; ej = j; break
                if (l[j] + ho) <= tp: ep = tp; ej = j; break
                if not p_done and (l[j] + ho) <= p_px:
                    real_r += 0.5 * partial_r; rem = 0.5; p_done = True; cur_sl = entry - be_buf
            if ep is None:
                ep = c[ej] + ho + slip
            r_u = real_r + rem * ((entry - ep) / sd)
            rows.append({"year": int(ts[i].year), "r": mult * r_u})
            i = ej + 1
        return pd.DataFrame(rows)

    print("\n" + "=" * 115)
    print("GBP/JPY SELL ENGINES BACKTEST (2.5 pips spread + 0.5 pip/side slip, Zero ML)")
    print("=" * 115)
    tests = [
        ("A. Setup D + Rule 3B (SL 0.45%, 50%@+1.0R+BE, TP 2.5R)",   sim_sell({"D3B": setup_d_3b}, sl_pct=0.45, partial_r=1.0, tp_rr=2.5, allow_2x=False)),
        ("B. Setup D + Rule 3B (SL 0.35%, 50%@+1.0R+BE, TP 2.5R)",   sim_sell({"D3B": setup_d_3b}, sl_pct=0.35, partial_r=1.0, tp_rr=2.5, allow_2x=False)),
        ("C. Setup D + Rule 3B (SL 0.45%, 50%@+0.70R+BE, TP 2.5R)",  sim_sell({"D3B": setup_d_3b}, sl_pct=0.45, partial_r=0.70, tp_rr=2.5, allow_2x=False)),
        ("D. Gold 4-Signal SELL (SL 0.45%/RS, 50%@+0.70R+BE, 2x)",   sim_sell({"HS": s_hs, "R15": s_r15, "R12": s_r12, "BE": s_be}, sl_pct=0.45, partial_r=0.70, tp_rr=2.5, use_hs_sl=True, allow_2x=True)),
        ("   - 1H Head & Shoulders ALONE (RS SL)",                   sim_sell({"HS": s_hs}, sl_pct=0.45, partial_r=0.70, tp_rr=2.5, use_hs_sl=True, allow_2x=False)),
        ("   - 1H #15 Body Rejection @ 4H Res ALONE",                sim_sell({"R15": s_r15}, sl_pct=0.45, partial_r=0.70, tp_rr=2.5, allow_2x=False)),
        ("   - 1H #12 First-Touch @ Fresh 4H Res ALONE",             sim_sell({"R12": s_r12}, sl_pct=0.45, partial_r=0.70, tp_rr=2.5, allow_2x=False)),
        ("   - 1H Master BE @ Active 4H Zone ALONE",                 sim_sell({"BE": s_be}, sl_pct=0.45, partial_r=0.70, tp_rr=2.5, allow_2x=False)),
    ]
    for name, tdf in tests:
        print(f"\n  {name}")
        print(f"    ALL ({tdf['year'].min() if not tdf.empty else '?'}–2026) : {fmt(tdf)}")
        print(f"    2020-2026       : {fmt(tdf[tdf.year >= 2020])}")
        print(f"    2025-2026       : {fmt(tdf[tdf.year >= 2025])}")


if __name__ == "__main__":
    main()
