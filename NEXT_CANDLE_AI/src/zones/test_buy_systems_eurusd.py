"""EUR/USD BUY Systems Test (2020-2026 & 2025-2026):
  1. BUY A (1H Engulfing: A1 Support 35% Pullback Limit + A2 Resistance Breakout Market)
  2. BUY B (1H Support Rejections: #15 Body Market + #12 First-Touch 35% Pullback Limit)
  3. BUY C (Tiered 15m Downward Long Rejection Wicks + 4H Bull Trend)
  4. BUY D (1H Inverse H&S Breakout + 4H Bull Trend, Market)
  5. EUR/USD Bull Mirror of Setup D + Rule 3B (Active 4H Resistance Breakout OR Big 1H BE Breaking 12H High @ 4H Zone)

Zero ML, zero look-ahead, realistic EUR/USD friction (1.0 pip spread + 0.2 pip/side slip).
OHLC scaled x1000.0 so h4_sr_engine 2-decimal rounding preserves 5-decimal pip precision.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.zones.h4_sr_engine import ZoneConfig, detect_h4_zones_at
from src.zones.inverse_head_and_shoulders import IHSConfig, detect_inverse_head_and_shoulders


ROOT = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR")
EU_DATA = ROOT / "eurusd-predictor" / "data"


def build_sched(df: pd.DataFrame, start_ts: pd.Timestamp, bar_hours: int, step: int, lookback: int):
    cfg = ZoneConfig(swing_left=6, swing_right=6, cluster_eps_atr=0.35, max_cluster_width_atr=0.70, lookback_bars=lookback)
    s_idx = max(cfg.lookback_bars, int(np.searchsorted(df.index, start_ts)) - step)
    st, sz, sa = [], [], []
    for t in range(s_idx, len(df), step):
        zdf, _, win = detect_h4_zones_at(df, as_of_idx=t, cfg=cfg)
        st.append(df.index[t] + pd.Timedelta(hours=bar_hours))
        sz.append(zdf)
        sa.append(float(win["atr_14"].iloc[-1]))
    return st, sz, sa


def sim_eu_buy(
    df: pd.DataFrame,
    sig_list: list[tuple[np.ndarray, str]],
    *,
    sl_pct: float = 0.20,
    part_pct: float = 0.125,
    tp_pct: float = 0.30,
    max_hold: int = 24,
    mult_arr: np.ndarray | None = None,
) -> pd.DataFrame:
    o, h, l, c = df["open"].values.astype(float), df["high"].values.astype(float), df["low"].values.astype(float), df["close"].values.astype(float)
    ts = df.index
    ho, slip, be_buf = 0.05, 0.02, 0.02
    rows = []
    i, n = 50, len(df) - 2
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
            same_bar_tp = True
        else:
            lim_px = c[i] - 0.35 * (c[i] - o[i])
            fill_j = None
            for k in range(i + 1, min(n, i + 1 + 4)):
                if (l[k] + ho) <= lim_px:
                    fill_j = k
                    break
            if fill_j is None:
                i += 1
                continue
            entry = lim_px + 0.01
            same_bar_tp = False

        sd, pd_d, td = entry * (sl_pct / 100.0), entry * (part_pct / 100.0), entry * (tp_pct / 100.0)
        sl, tp, p_px = entry - sd, entry + td, entry + pd_d
        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        ej = min(n, fill_j + max_hold)
        ep = None
        if not same_bar_tp:
            if (l[fill_j] - ho) <= cur_sl:
                ep = cur_sl - slip; ej = fill_j
            start_j = fill_j + 1
        else:
            start_j = fill_j
        if ep is None:
            for j in range(start_j, ej + 1):
                blo, bhi = l[j] - ho, h[j] - ho
                if blo <= cur_sl: ep = cur_sl - slip; ej = j; break
                if bhi >= tp: ep = tp; ej = j; break
                if not p_done and bhi >= p_px:
                    real_r += 0.5 * (pd_d / sd); rem = 0.5; p_done = True; cur_sl = entry + be_buf
        if ep is None:
            ep = c[ej] - ho - slip
        m = float(mult_arr[i]) if mult_arr is not None else 1.0
        rows.append({"year": int(ts[i].year), "r": m * (real_r + rem * ((ep - entry) / sd)), "hold_bars": int(ej - fill_j + 1)})
        i = ej + 1
    return pd.DataFrame(rows)


def fmt(g: pd.DataFrame, bar_h: float = 1.0) -> str:
    if g.empty:
        return "n=  0"
    wr = (g["r"] > 0).mean() * 100.0
    gp, gl = g[g["r"] > 0]["r"].sum(), -g[g["r"] <= 0]["r"].sum()
    pf = gp / gl if gl > 0 else 99.0
    eq = g["r"].cumsum().values
    dd = float(np.max(np.maximum.accumulate(np.insert(eq, 0, 0.0)) - np.insert(eq, 0, 0.0)))
    tag = " [PASS >=60%]" if wr >= 60.0 and pf >= 1.10 else ""
    return f"n={len(g):3d} WR={wr:5.1f}% PF={pf:4.2f} Net={g['r'].sum():+6.1f}R DD={dd:4.1f}R Hold={g['hold_bars'].mean()*bar_h:4.1f}h{tag}"


def main() -> None:
    eu4 = pd.read_pickle(EU_DATA / "eurusd_4h.pkl").sort_index()
    eu1 = pd.read_pickle(EU_DATA / "eurusd_1h.pkl").sort_index()
    eu15 = pd.read_pickle(EU_DATA / "eurusd_15min.pkl").sort_index()

    eu4 = eu4[eu4.index >= "2018-01-01"].copy()
    eu1 = eu1[eu1.index >= "2019-10-01"].copy()
    eu15 = eu15[eu15.index >= "2019-10-01"].copy()
    for col in ("open", "high", "low", "close"):
        eu4[col] = eu4[col].astype(float) * 1000.0
        eu1[col] = eu1[col].astype(float) * 1000.0
        eu15[col] = eu15[col].astype(float) * 1000.0

    c4 = eu4["close"].astype(float)
    h4_bull_s = (c4.ewm(span=20, adjust=False).mean() > c4.ewm(span=50, adjust=False).mean()).astype(int)
    h4_bull_s.index = eu4.index + pd.Timedelta(hours=4)
    h4_bull_1h = h4_bull_s.reindex(eu1.index, method="ffill").fillna(0).values > 0.5
    h4_bull_15 = h4_bull_s.reindex(eu15.index, method="ffill").fillna(0).values > 0.5

    print("Building EUR/USD causal 4H & 1H S&R schedules (2020-2026)...")
    h4_sched = build_sched(eu4, pd.Timestamp("2020-01-01", tz="UTC"), bar_hours=4, step=18, lookback=1000)
    h1_sched = build_sched(eu1, pd.Timestamp("2020-01-01", tz="UTC"), bar_hours=1, step=24, lookback=500)

    # 1H Features
    o, h, l, c = eu1["open"].values, eu1["high"].values, eu1["low"].values, eu1["close"].values
    ts = eu1.index
    p_o, p_h, p_l, p_c = np.roll(o, 1), np.roll(h, 1), np.roll(l, 1), np.roll(c, 1)
    tr1 = np.maximum(h - l, np.maximum(np.abs(h - p_c), np.abs(l - p_c)))
    atr1 = pd.Series(tr1).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    med_b = pd.Series(body).rolling(20).median().shift(1).values
    hi12 = pd.Series(h).rolling(12).max().shift(1).values

    be_bull = (p_c < p_o) & (c > o) & (o <= p_c + 0.05) & (c >= p_o)
    solid_be = be_bull & ((body / rng) >= 0.60) & (((h - c) / rng) <= 0.25)
    be_bull[:50] = False
    solid_be[:50] = False

    # BUY A & B on 1H zones
    m_a1 = np.zeros(len(eu1), dtype=bool)
    m_a2 = np.zeros(len(eu1), dtype=bool)
    m_b1 = np.zeros(len(eu1), dtype=bool)
    m_b2 = np.zeros(len(eu1), dtype=bool)
    touched_1h: set[tuple[str, float]] = set()
    st1, sz1, sa1 = h1_sched
    sp = 0
    for i in range(50, len(eu1) - 2):
        if ts[i].year < 2020: continue
        while sp + 1 < len(st1) and st1[sp + 1] <= ts[i]: sp += 1
        if st1[sp] > ts[i] or sz1[sp].empty or not np.isfinite(sa1[sp]): continue
        zdf, az = sz1[sp], sa1[sp]
        tol = 0.25 * az
        for _, z in zdf.iterrows():
            if z["status"] != "active": continue
            zl, zh = float(z["zone_low"]), float(z["zone_high"])
            zt = z["zone_type"]
            t_buf = (l[i] <= zh + tol) and (h[i] >= zl - tol)
            t_ex = (l[i] <= zh) and (h[i] >= zl)
            if zt == "support" and solid_be[i] and t_buf: m_a1[i] = True
            if zt == "resistance" and solid_be[i] and t_buf and c[i] > (zh + 0.10 * atr1[i]): m_a2[i] = True
            if zt == "support" and t_ex:
                zk = (str(z["first_detected"]), round(zl, 1))
                is_first = zk not in touched_1h
                touched_1h.add(zk)
                if is_first and (c[i] > o[i]) and (c[i] > zl) and (((c[i] - l[i]) / rng[i]) >= 0.50): m_b2[i] = True
                if (o[i] <= zh) and (c[i] > zh) and (c[i] > o[i]) and ((body[i] / rng[i]) >= 0.55) and (((h[i] - c[i]) / rng[i]) <= 0.25): m_b1[i] = True

    # Setup D + Rule 3B BULL Mirror on 4H zones
    at_h4 = np.zeros(len(eu1), dtype=bool)
    at_h4_res_brk = np.zeros(len(eu1), dtype=bool)
    st4, sz4, sa4 = h4_sched
    sp = 0
    for i in range(50, len(eu1) - 2):
        if ts[i].year < 2020: continue
        while sp + 1 < len(st4) and st4[sp + 1] <= ts[i]: sp += 1
        if st4[sp] > ts[i] or sz4[sp].empty or not np.isfinite(sa4[sp]): continue
        zdf, atr4 = sz4[sp], sa4[sp]
        tol = 0.20 * atr4
        for _, z in zdf.iterrows():
            if z["status"] != "active": continue
            if max(h[i], p_h[i]) >= (z["zone_low"] - tol) and min(l[i], p_l[i]) <= (z["zone_high"] + tol):
                at_h4[i] = True
                if z["zone_type"] == "resistance" and c[i] > (z["zone_high"] + 0.10 * atr1[i]):
                    at_h4_res_brk[i] = True

    rule_3b_bull = be_bull & at_h4 & (body >= 1.2 * med_b) & (((h - c) / rng) <= 0.20) & (c > (hi12 + 0.10 * atr1))
    setup_d_3b_bull = (be_bull & at_h4_res_brk) | rule_3b_bull

    # BUY D: 1H Inverse H&S + 4H Bull Trend
    ihs_df = detect_inverse_head_and_shoulders(eu1, IHSConfig(swing_left=4, swing_right=4, max_breakout_wait=48))
    m_ihs = np.zeros(len(eu1), dtype=bool)
    for _, r in ihs_df.iterrows():
        bi = int(r["break_idx"])
        if 50 <= bi < len(eu1) - 2 and h4_bull_1h[bi]:
            m_ihs[bi] = True

    # BUY C: Tiered 15m Wicks + 4H Bull Trend
    o15, h15, l15, c15 = eu15["open"].values, eu15["high"].values, eu15["low"].values, eu15["close"].values
    ts15 = eu15.index
    p_c15 = np.roll(c15, 1)
    tr15 = np.maximum(h15 - l15, np.maximum(np.abs(h15 - p_c15), np.abs(l15 - p_c15)))
    atr15 = pd.Series(tr15).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values
    rng15 = np.maximum(h15 - l15, 1e-6)
    lw15 = np.minimum(o15, c15) - l15
    grn15 = c15 > o15

    def get_wb(sched):
        st, sz, sa = sched
        wb = np.zeros(len(eu15), dtype=np.int32)
        s_p = 0
        for i in range(50, len(eu15) - 2):
            if ts15[i].year < 2020: continue
            while s_p + 1 < len(st) and st[s_p + 1] <= ts15[i]: s_p += 1
            if st[s_p] > ts15[i] or sz[s_p].empty or not np.isfinite(sa[s_p]): continue
            if not ((lw15[i] / rng15[i]) >= 0.40 and lw15[i] >= 0.35 * atr15[i]): continue
            zdf, az = sz[s_p], sa[s_p]
            tol = 0.25 * az
            for _, z in zdf.iterrows():
                if z["status"] == "active" and z["zone_type"] == "support":
                    zl, zh = float(z["zone_low"]), float(z["zone_high"])
                    if (l15[i] <= zh + tol) and (h15[i] >= zl - tol) and (c15[i] >= zl - 0.05 * az):
                        wb[i] = 1; break
        return wb, pd.Series(wb).rolling(20).sum().fillna(0).values

    wb1, wc1 = get_wb(h1_sched)
    wb4, wc4 = get_wb(h4_sched)
    t1 = (wb4 == 1) & (wc4 >= 4) & grn15 & h4_bull_15
    t2 = (wb1 == 1) & (wc1 >= 5) & grn15 & h4_bull_15
    t3 = (wb1 == 1) & (wc1 >= 4) & h4_bull_15
    t4 = (wb1 == 1) & (wc1 >= 3) & h4_bull_15
    m_c = t1 | t2 | t3 | t4
    mult_c = np.where(t1, 2.0, np.where(t2, 1.0, np.where(t3, 0.50, 0.75)))

    print("\n" + "=" * 115)
    print("EUR/USD BUY SYSTEMS TEST (2020-2026 & 2025-2026, 1.0 pip spread + 0.2 pip/side slip)")
    print("=" * 115)
    runs = [
        ("1. BUY A (1H Engulfing: A1 Lim35 + A2 Mkt)",         sim_eu_buy(eu1, [(m_a1, "limit35"), (m_a2, "market")], sl_pct=0.20, part_pct=0.125, tp_pct=0.30, max_hold=24), 1.0),
        ("2. BUY B (1H Rejections: #15 Mkt + #12 Lim35)",      sim_eu_buy(eu1, [(m_b1, "market"), (m_b2, "limit35")], sl_pct=0.20, part_pct=0.125, tp_pct=0.30, max_hold=24), 1.0),
        ("3. BUY C (Tiered 15m Wicks + 4H Bull Trend)",        sim_eu_buy(eu15, [(m_c, "market")], sl_pct=0.20, part_pct=0.125, tp_pct=0.30, max_hold=96, mult_arr=mult_c), 0.25),
        ("4. BUY D (1H Inverse H&S + 4H Bull Trend)",          sim_eu_buy(eu1, [(m_ihs, "market")], sl_pct=0.25, part_pct=0.175, tp_pct=0.50, max_hold=48), 1.0),
        ("5. EUR/USD Setup D + Rule 3B BULL Mirror (4H Zone)", sim_eu_buy(eu1, [(setup_d_3b_bull, "market")], sl_pct=0.25, part_pct=0.25, tp_pct=0.625, max_hold=72), 1.0),
    ]
    for name, tdf, bh in runs:
        print(f"  {name:52s} | 20-26: {fmt(tdf, bh)} | 25-26: {fmt(tdf[tdf.year>=2025], bh)}")


if __name__ == "__main__":
    main()
