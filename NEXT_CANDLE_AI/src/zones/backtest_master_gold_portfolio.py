"""GRAND FINALE: Master Combined Gold (XAU/USD) 5-System Pure Rule-Based Portfolio Backtest (2020-2026 & 2025-2026).

Strictly causal, zero ML, zero look-ahead, realistic Gold friction ($0.35 spread + $0.15/side slip).
Combines all 5 validated >=60% WR Gold Systems working hand-in-hand:
  1. SELL Engine (4 Rules: 1H H&S + #15 Body + #12 First-Touch + Master BE @ 4H Zones, 2x on >=2 agreement)
  2. BUY System A (1H Engulfing: A1 Support 35% Pullback + A2 Resistance Breakout Market)
  3. BUY System B (1H Support Rejections: #15 Body Market + #12 First-Touch 35% Pullback)
  4. BUY System C (Tiered 15m Downward Rejection Wicks + 4H Bull Trend: 2.0x / 1.0x / 0.75x / 0.50x)
  5. BUY System D (1H Inverse H&S Breakout + 4H Bull Trend, Market)

Reports:
  - Per-system breakdown (2020-2026 & 2025-2026)
  - Mode 1: All 5 Systems Running Hand-in-Hand (each system manages its own slot)
  - Mode 2: Elite 4 Systems (SELL + BUY A + BUY C + BUY D)
  - Mode 3: Strict 1-Trade-at-a-Time Global Account
  - Year-by-year breakdown (2020-2026)
  - $100 Compounded Account Growth (2020 -> 2026 AND 2025 -> 2026 at 1%, 2%, 3%, 5% risk/trade)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATASETS_DIR
from src.zones.head_and_shoulders import HSConfig, detect_head_and_shoulders
from src.zones.inverse_head_and_shoulders import IHSConfig, detect_inverse_head_and_shoulders
from src.zones.test_8_sell_setups import build_h4_schedule
from src.zones.test_buy_wick_cluster_15m_30m import build_h1_schedule


def sim_sell_engine(df1: pd.DataFrame, h4_sched) -> pd.DataFrame:
    o, h, l, c = df1["open"].values.astype(float), df1["high"].values.astype(float), df1["low"].values.astype(float), df1["close"].values.astype(float)
    ts = df1.index
    p_o, p_c = np.roll(o, 1), np.roll(c, 1)
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    be = (p_c > p_o) & (c < o) & (o >= p_c - 0.15) & (c <= p_o)
    be[:50] = False

    # Signal 1: 1H Head & Shoulders
    hs_df = detect_head_and_shoulders(df1, HSConfig(swing_left=4, swing_right=4))
    m_hs = np.zeros(len(df1), dtype=bool)
    sd_hs = np.full(len(df1), np.nan)
    for _, row in hs_df.iterrows():
        bi = int(row["break_idx"])
        if 50 <= bi < len(df1) - 2:
            entry_est = o[bi + 1] - 0.175 - 0.15
            sd_val = (float(row["rs_price"]) + 0.20 * float(row["atr_at_break"])) - entry_est
            if sd_val >= 1.50:
                m_hs[bi] = True
                sd_hs[bi] = sd_val

    m_r15 = np.zeros(len(df1), dtype=bool)
    m_r12 = np.zeros(len(df1), dtype=bool)
    m_mbe = np.zeros(len(df1), dtype=bool)
    touched: set[tuple[str, float]] = set()
    st, sz, sa = h4_sched
    s_ptr = 0
    for i in range(50, len(df1) - 2):
        t_cur = ts[i]
        if t_cur.year < 2020:
            continue
        while s_ptr + 1 < len(st) and st[s_ptr + 1] <= t_cur:
            s_ptr += 1
        if st[s_ptr] > t_cur:
            continue
        zdf, atr4 = sz[s_ptr], sa[s_ptr]
        if zdf.empty or not np.isfinite(atr4):
            continue
        for _, z in zdf.iterrows():
            if z["status"] != "active":
                continue
            zl, zh = float(z["zone_low"]), float(z["zone_high"])
            if be[i] and (h[i] >= zl - 0.15 * atr4) and (l[i] <= zh + 0.15 * atr4):
                m_mbe[i] = True
            if z["zone_type"] == "resistance" and (h[i] >= zl) and (l[i] <= zh):
                zk = (str(z["first_detected"]), round(zl, 0))
                is_first = zk not in touched
                touched.add(zk)
                if is_first and (c[i] < o[i]) and (c[i] < zh):
                    m_r12[i] = True
                if (o[i] >= zl) and (c[i] < zl) and (c[i] < o[i]) and ((body[i] / rng[i]) >= 0.55) and (((c[i] - l[i]) / rng[i]) <= 0.25):
                    m_r15[i] = True

    sigs = {"HS": (m_hs, sd_hs), "R15": (m_r15, None), "R12": (m_r12, None), "MBE": (m_mbe, None)}
    names = list(sigs.keys())
    ho, slip, be_buf = 0.175, 0.15, 0.20
    rows = []
    i, n = 50, len(df1) - 2
    while i < n:
        if ts[i].year < 2020:
            i += 1
            continue
        fired = [k for k in names if sigs[k][0][i]]
        if not fired:
            i += 1
            continue
        lo_w = max(0, i - 3)
        agree = [k for k in names if np.any(sigs[k][0][lo_w : i + 1])]
        mult = 2.0 if len(agree) >= 2 else 1.0

        entry = o[i + 1] - ho - slip
        sd = entry * 0.0060
        for k in fired:
            if sigs[k][1] is not None and np.isfinite(sigs[k][1][i]) and sigs[k][1][i] >= 1.50:
                sd = float(sigs[k][1][i])
                break
        sl, tp, p_px = entry + sd, entry - 2.50 * sd, entry - 0.70 * sd
        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        ej = min(n, i + 1 + 72)
        ep = None
        for j in range(i + 1, ej + 1):
            if (h[j] + ho) >= cur_sl:
                ep = cur_sl + slip; ej = j; break
            if (l[j] + ho) <= tp:
                ep = tp; ej = j; break
            if not p_done and (l[j] + ho) <= p_px:
                real_r += 0.5 * 0.70; rem = 0.5; p_done = True; cur_sl = entry - be_buf
        if ep is None:
            ep = c[ej] + ho + slip
        r_1x = real_r + rem * ((entry - ep) / sd)
        rows.append({
            "system": "SELL_4SIG", "side": "SELL", "entry_ts": ts[i + 1], "exit_ts": ts[ej],
            "year": int(ts[i].year), "r": r_1x * mult, "mult": mult, "hold_h": float(ej - (i + 1) + 1),
        })
        i = ej + 1
    return pd.DataFrame(rows)


def sim_buy_h1_systems(df1: pd.DataFrame, h1_sched, h4_bull_1h: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    o, h, l, c = df1["open"].values.astype(float), df1["high"].values.astype(float), df1["low"].values.astype(float), df1["close"].values.astype(float)
    ts = df1.index
    p_o, p_c = np.roll(o, 1), np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - p_c), np.abs(l - p_c)))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    solid_be = (p_c < p_o) & (c > o) & (o <= p_c + 0.15) & (c >= p_o) & ((body / rng) >= 0.60) & (((h - c) / rng) <= 0.25)
    solid_be[:50] = False

    m_a1 = np.zeros(len(df1), dtype=bool)
    m_a2 = np.zeros(len(df1), dtype=bool)
    m_b1 = np.zeros(len(df1), dtype=bool)
    m_b2 = np.zeros(len(df1), dtype=bool)
    touched: set[tuple[str, float]] = set()
    st, sz, sa = h1_sched
    s_ptr = 0
    for i in range(50, len(df1) - 2):
        t_cur = ts[i]
        if t_cur.year < 2020:
            continue
        while s_ptr + 1 < len(st) and st[s_ptr + 1] <= t_cur:
            s_ptr += 1
        if st[s_ptr] > t_cur:
            continue
        zdf, az = sz[s_ptr], sa[s_ptr]
        if zdf.empty or not np.isfinite(az):
            continue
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
            if zt == "resistance" and solid_be[i] and t_buf and c[i] > (zh + 0.10 * atr[i]):
                m_a2[i] = True
            if zt == "support" and t_ex:
                zk = (str(z["first_detected"]), round(zl, 0))
                is_first = zk not in touched
                touched.add(zk)
                if is_first and (c[i] > o[i]) and (c[i] > zl) and (((c[i] - l[i]) / rng[i]) >= 0.50):
                    m_b2[i] = True
                if (o[i] <= zh) and (c[i] > zh) and (c[i] > o[i]) and ((body[i] / rng[i]) >= 0.55) and (((h[i] - c[i]) / rng[i]) <= 0.25):
                    m_b1[i] = True

    def run_sys(sys_name: str, sig_list: list[tuple[np.ndarray, str]], sl_pct=0.40, part_pct=0.25, tp_pct=0.60, max_hold=24) -> pd.DataFrame:
        ho, slip, be_buf = 0.175, 0.15, 0.20
        rows = []
        i, n = 50, len(df1) - 2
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
                entry = lim_px + 0.05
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
                    if blo <= cur_sl:
                        ep = cur_sl - slip; ej = j; break
                    if bhi >= tp:
                        ep = tp; ej = j; break
                    if not p_done and bhi >= p_px:
                        real_r += 0.5 * (pd_d / sd); rem = 0.5; p_done = True; cur_sl = entry + be_buf
            if ep is None:
                ep = c[ej] - ho - slip
            rows.append({
                "system": sys_name, "side": "BUY", "entry_ts": ts[fill_j], "exit_ts": ts[ej],
                "year": int(ts[i].year), "r": real_r + rem * ((ep - entry) / sd), "mult": 1.0, "hold_h": float(ej - fill_j + 1),
            })
            i = ej + 1
        return pd.DataFrame(rows)

    sys_a = run_sys("BUY_A_ENG", [(m_a1, "limit35"), (m_a2, "market")])
    sys_b = run_sys("BUY_B_REJ", [(m_b1, "market"), (m_b2, "limit35")])

    # BUY System D: 1H Inverse H&S Breakout + H4 Bull Trend (Market, SL 0.60%, 50% @ +0.42%+BE, TP +1.20%, Max 48h)
    ihs_df = detect_inverse_head_and_shoulders(df1, IHSConfig(swing_left=4, swing_right=4, max_breakout_wait=48))
    m_ihs = np.zeros(len(df1), dtype=bool)
    for _, r in ihs_df.iterrows():
        bi = int(r["break_idx"])
        if 50 <= bi < len(df1) - 2 and h4_bull_1h[bi]:
            m_ihs[bi] = True
    sys_d = run_sys("BUY_D_IHS", [(m_ihs, "market")], sl_pct=0.60, part_pct=0.42, tp_pct=1.20, max_hold=48)
    return sys_a, sys_b, sys_d


def sim_buy_c_wicks(df15: pd.DataFrame, h1_sched, h4_sched, h4_bull_15: np.ndarray) -> pd.DataFrame:
    o, h, l, c = df15["open"].values.astype(float), df15["high"].values.astype(float), df15["low"].values.astype(float), df15["close"].values.astype(float)
    ts = df15.index
    p_c = np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - p_c), np.abs(l - p_c)))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values
    rng = np.maximum(h - l, 1e-6)
    lw = np.minimum(o, c) - l
    green = c > o

    def get_wb(sched):
        st, sz, sa = sched
        wb = np.zeros(len(df15), dtype=np.int32)
        s_ptr = 0
        for i in range(50, len(df15) - 2):
            t_cur = ts[i]
            if t_cur.year < 2020:
                continue
            while s_ptr + 1 < len(st) and st[s_ptr + 1] <= t_cur:
                s_ptr += 1
            if st[s_ptr] > t_cur:
                continue
            zdf, az = sz[s_ptr], sa[s_ptr]
            if zdf.empty or not np.isfinite(az):
                continue
            if not ((lw[i] / rng[i]) >= 0.40 and lw[i] >= 0.35 * atr[i]):
                continue
            tol = 0.25 * az
            for _, z in zdf.iterrows():
                if z["status"] == "active" and z["zone_type"] == "support":
                    zl, zh = float(z["zone_low"]), float(z["zone_high"])
                    if (l[i] <= zh + tol) and (h[i] >= zl - tol) and (c[i] >= zl - 0.05 * az):
                        wb[i] = 1
                        break
        return wb, pd.Series(wb).rolling(20).sum().fillna(0).values

    wb1, wc1 = get_wb(h1_sched)
    wb4, wc4 = get_wb(h4_sched)

    t1 = (wb4 == 1) & (wc4 >= 4) & green & h4_bull_15
    t2 = (wb1 == 1) & (wc1 >= 5) & green & h4_bull_15
    t3 = (wb1 == 1) & (wc1 >= 4) & h4_bull_15
    t4 = (wb1 == 1) & (wc1 >= 3) & h4_bull_15

    ho, slip, be_buf = 0.175, 0.15, 0.20
    rows = []
    i, n = 50, len(df15) - 2
    while i < n:
        if t1[i]: mult = 2.0
        elif t2[i]: mult = 1.0
        elif t3[i]: mult = 0.5
        elif t4[i]: mult = 0.75
        else:
            i += 1
            continue
        entry = o[i + 1] + ho + slip
        sd, pd_d, td = entry * 0.0040, entry * 0.0025, entry * 0.0060
        sl, tp, p_px = entry - sd, entry + td, entry + pd_d
        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        ej = min(n, i + 1 + 96)
        ep = None
        for j in range(i + 1, ej + 1):
            blo, bhi = l[j] - ho, h[j] - ho
            if blo <= cur_sl: ep = cur_sl - slip; ej = j; break
            if bhi >= tp: ep = tp; ej = j; break
            if not p_done and bhi >= p_px:
                real_r += 0.5 * (pd_d / sd); rem = 0.5; p_done = True; cur_sl = entry + be_buf
        if ep is None:
            ep = c[ej] - ho - slip
        r1 = real_r + rem * ((ep - entry) / sd)
        rows.append({
            "system": "BUY_C_WICK", "side": "BUY", "entry_ts": ts[i + 1], "exit_ts": ts[ej],
            "year": int(ts[i].year), "r": r1 * mult, "mult": mult, "hold_h": float(ej - (i + 1) + 1) * 0.25,
        })
        i = ej + 1
    return pd.DataFrame(rows)


def filter_non_overlapping(df: pd.DataFrame) -> pd.DataFrame:
    df_s = df.sort_values("entry_ts").reset_index(drop=True)
    kept = []
    last_exit = pd.Timestamp("1970-01-01", tz="UTC")
    for _, row in df_s.iterrows():
        if row["entry_ts"] > last_exit:
            kept.append(row)
            last_exit = row["exit_ts"]
    return pd.DataFrame(kept)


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


def compound(g: pd.DataFrame, start: float = 100.0, risks=(1.0, 2.0, 3.0, 5.0)) -> str:
    if g.empty:
        return "No trades"
    gs = g.sort_values("exit_ts")
    parts = []
    for rp in risks:
        bal, peak, dd = start, start, 0.0
        for r_val in gs["r"].values:
            bal = max(0.01, bal * (1.0 + (rp / 100.0) * r_val))
            peak = max(peak, bal)
            dd = max(dd, (peak - bal) / peak * 100.0)
        parts.append(f"{rp:.0f}% -> ${bal:,.2f} (DD {dd:.1f}%)")
    return " | ".join(parts)


def main() -> None:
    raw = DATASETS_DIR.parent / "raw"
    df4 = pd.read_pickle(raw / "xauusd_4h.pkl").sort_index()
    df1 = pd.read_pickle(raw / "xauusd_1h.pkl").sort_index()
    df1 = df1[df1.index >= "2019-10-01"].copy()
    df15 = pd.read_pickle(raw / "xauusd_15m.pkl").sort_index()
    df15 = df15[df15.index >= "2019-10-01"].copy()

    c4 = df4["close"].astype(float)
    h4_bull_s = (c4.ewm(span=20, adjust=False).mean() > c4.ewm(span=50, adjust=False).mean()).astype(int)
    h4_bull_s.index = df4.index + pd.Timedelta(hours=4)
    h4_bull_1h = h4_bull_s.reindex(df1.index, method="ffill").fillna(0).values > 0.5
    h4_bull_15 = h4_bull_s.reindex(df15.index, method="ffill").fillna(0).values > 0.5

    print("Building strictly causal 4H & 1H S&R schedules (2020-2026)...")
    h4_sched = build_h4_schedule(df4, pd.Timestamp("2020-01-01", tz="UTC"), step_h4=18)
    h1_sched = build_h1_schedule(df1, pd.Timestamp("2020-01-01", tz="UTC"), step_h1=24)

    print("Simulating all 5 Gold systems...")
    s_sell = sim_sell_engine(df1, h4_sched)
    s_buy_a, s_buy_b, s_buy_d = sim_buy_h1_systems(df1, h1_sched, h4_bull_1h)
    s_buy_c = sim_buy_c_wicks(df15, h1_sched, h4_sched, h4_bull_15)

    print("\n" + "=" * 115)
    print("PER-SYSTEM PERFORMANCE BREAKDOWN (2020-2026 & 2025-2026)")
    print("=" * 115)
    for label, sdf in [
        ("1. SELL Engine (4 Rules @ 4H Zones + 1H H&S)", s_sell),
        ("2. BUY System A (1H Engulfing: Sup Lim35 + Res Mkt)", s_buy_a),
        ("3. BUY System B (1H Support Rejections: #15 + #12)", s_buy_b),
        ("4. BUY System C (Tiered 15m Wicks + 4H Bull)", s_buy_c),
        ("5. BUY System D (1H Inverse H&S + 4H Bull)", s_buy_d),
    ]:
        print(f"  {label:52s} | 20-26: {fmt(sdf)} | 25-26: {fmt(sdf[sdf.year>=2025])}")

    all5 = pd.concat([s_sell, s_buy_a, s_buy_b, s_buy_c, s_buy_d], ignore_index=True).sort_values("exit_ts")
    elite4 = pd.concat([s_sell, s_buy_a, s_buy_c, s_buy_d], ignore_index=True).sort_values("exit_ts")
    all5_no_ov = filter_non_overlapping(all5)
    elite4_no_ov = filter_non_overlapping(elite4)

    print("\n" + "=" * 115)
    print("MASTER COMBINED GOLD PORTFOLIOS (Zero ML, $0.35 Spread + $0.15/side Slip)")
    print("=" * 115)
    for title, pdf in [
        ("MODE 1: ALL 5 SYSTEMS HAND-IN-HAND (Independent Slots)", all5),
        ("MODE 2: ELITE 4 SYSTEMS HAND-IN-HAND (SELL + BUY A, C, D)", elite4),
        ("MODE 3: ALL 5 SYSTEMS — STRICT 1 TRADE AT A TIME", all5_no_ov),
        ("MODE 4: ELITE 4 SYSTEMS — STRICT 1 TRADE AT A TIME", elite4_no_ov),
    ]:
        p25 = pdf[pdf.year >= 2025]
        print(f"\n{title}")
        print(f"  2020-2026 (7 Yrs) : {fmt(pdf)}  ({len(pdf)/84:.1f} trades/mo)")
        print(f"  2025-2026 (2 Yrs) : {fmt(p25)}  ({len(p25)/24:.1f} trades/mo)")
        print(f"  $100 Growth (2020 -> 2026): {compound(pdf)}")
        print(f"  $100 Growth (2025 -> 2026): {compound(p25)}")

    print("\n" + "=" * 115)
    print("YEAR-BY-YEAR BREAKDOWN — ELITE 4 SYSTEMS HAND-IN-HAND (SELL + BUY A, C, D)")
    print("=" * 115)
    for yr in range(2020, 2027):
        print(f"  {yr}: {fmt(elite4[elite4.year == yr])}")


if __name__ == "__main__":
    main()
