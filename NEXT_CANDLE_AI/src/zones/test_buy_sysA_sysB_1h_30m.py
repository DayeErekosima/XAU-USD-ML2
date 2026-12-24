"""Gold BUY Systems A & B (Standalone & Separate) on BOTH 1H and 30m Charts (2020-2026 & 2025-2026).

Strictly causal, zero ML, realistic Gold friction ($0.35 spread + $0.15/side slip).
Short targeted intraday moves: SL 0.40%, 50% Partial @ +0.25% + BE, Full TP +0.60%, max hold 24h.
Strict no-same-bar-TP on pullback limit fills.

System A (Standalone Engulfing Engine):
  - A1: Solid Bullish Engulfing @ Active Support Zone (35% Pullback Limit, 4-bar wait)
  - A2: Solid Bullish Engulfing Breaking Active Resistance Zone (Immediate Market Entry)

System B (Separate Rejection Engine):
  - B1: #15 Body Rejection @ Active Support Zone (open <= zone_high, close > zone_high, body >= 55%, top 25%)
  - B2: #12 First-Touch Rejection @ Fresh Active Support Zone (first touch, green, close > zone_low, upper 50%)
  - Tests Market Entry AND 35% Pullback Limit Entry, plus Combined System B (2x on agreement within 3 bars).

Evaluated on:
  1. 1H timeframe (1H S&R Zones, 500-bar rolling lookback, updated daily)
  2. 30m timeframe (resampled from 15m, 30m S&R Zones, 500-bar rolling lookback, updated daily)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATASETS_DIR
from src.zones.h4_sr_engine import ZoneConfig, detect_h4_zones_at


def build_zone_schedule(df: pd.DataFrame, start_ts: pd.Timestamp, bar_minutes: int, step_bars: int):
    cfg = ZoneConfig(swing_left=6, swing_right=6, cluster_eps_atr=0.35, max_cluster_width_atr=0.70, lookback_bars=500)
    start_idx = max(cfg.lookback_bars, int(np.searchsorted(df.index, start_ts)) - step_bars)
    times, zones, atrs = [], [], []
    for t in range(start_idx, len(df), step_bars):
        zdf, _, win = detect_h4_zones_at(df, as_of_idx=t, cfg=cfg)
        times.append(df.index[t] + pd.Timedelta(minutes=bar_minutes))
        zones.append(zdf)
        atrs.append(float(win["atr_14"].iloc[-1]))
    return times, zones, atrs


def sim_portfolio_buy(
    df: pd.DataFrame,
    signals: list[tuple[str, np.ndarray, str]],  # (name, mask, mode: "market" | "limit35")
    *,
    sl_pct: float = 0.40,
    tp_pct: float = 0.60,
    part_pct: float = 0.25,
    max_hold_bars: int = 24,
    fill_wait: int = 4,
    agree_window: int = 3,
) -> pd.DataFrame:
    o = df["open"].values.astype(float)
    h = df["high"].values.astype(float)
    l = df["low"].values.astype(float)
    c = df["close"].values.astype(float)
    ts = df.index
    ho, slip, be_buf = 0.175, 0.15, 0.20

    rows = []
    i, n = 50, len(df) - 2
    while i < n:
        fired = [(name, mode) for name, mask, mode in signals if mask[i]]
        if not fired:
            i += 1
            continue

        # Check agreement within agree_window
        lo_w = max(0, i - agree_window)
        agree_cnt = sum(1 for _, mask, _ in signals if np.any(mask[lo_w : i + 1]))
        mult = 2.0 if (len(signals) > 1 and agree_cnt >= 2) else 1.0

        # Use market if any fired signal is market; otherwise limit35
        use_market = any(mode == "market" for _, mode in fired)
        if use_market:
            fill_j = i + 1
            entry = o[fill_j] + ho + slip
            same_bar_tp_ok = True
        else:
            lim_px = c[i] - 0.35 * (c[i] - o[i])
            fill_j = None
            for k in range(i + 1, min(n, i + 1 + fill_wait)):
                if (l[k] + ho) <= lim_px:
                    fill_j = k
                    break
            if fill_j is None:
                i += 1
                continue
            entry = lim_px + 0.05
            same_bar_tp_ok = False

        sd = entry * (sl_pct / 100.0)
        td = entry * (tp_pct / 100.0)
        pd_d = entry * (part_pct / 100.0)
        sl, tp, p_px = entry - sd, entry + td, entry + pd_d
        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        ej = min(n, fill_j + max_hold_bars)
        ep = None

        if not same_bar_tp_ok:
            if (l[fill_j] - ho) <= cur_sl:
                ep = cur_sl - slip
                ej = fill_j
            start_j = fill_j + 1
        else:
            start_j = fill_j

        if ep is None:
            for j in range(start_j, ej + 1):
                bid_lo, bid_hi = l[j] - ho, h[j] - ho
                if bid_lo <= cur_sl:
                    ep = cur_sl - slip
                    ej = j
                    break
                if bid_hi >= tp:
                    ep = tp
                    ej = j
                    break
                if not p_done and bid_hi >= p_px:
                    real_r += 0.5 * (pd_d / sd)
                    rem = 0.5
                    p_done = True
                    cur_sl = entry + be_buf

        if ep is None:
            ep = c[ej] - ho - slip

        r_1x = real_r + rem * ((ep - entry) / sd)
        rows.append(
            {
                "year": int(ts[i].year),
                "r": r_1x * mult,
                "mult": mult,
                "hold_bars": int(ej - fill_j + 1),
            }
        )
        i = ej + 1
    return pd.DataFrame(rows)


def fmt(g: pd.DataFrame, bar_hours: float) -> str:
    if g.empty:
        return "n=  0"
    wr = (g["r"] > 0).mean() * 100.0
    gp, gl = g[g["r"] > 0]["r"].sum(), -g[g["r"] <= 0]["r"].sum()
    pf = gp / gl if gl > 0 else 99.0
    eq = g["r"].cumsum().values
    dd = float(np.max(np.maximum.accumulate(np.insert(eq, 0, 0.0)) - np.insert(eq, 0, 0.0)))
    tag = " [PASS >=60%]" if wr >= 60.0 and pf >= 1.10 else ""
    avg_h = g["hold_bars"].mean() * bar_hours
    return f"n={len(g):3d} WR={wr:5.1f}% PF={pf:4.2f} Net={g['r'].sum():+6.1f}R DD={dd:4.1f}R Hold={avg_h:4.1f}h{tag}"


def run_timeframe(label: str, df: pd.DataFrame, bar_minutes: int, step_bars: int, max_hold_bars: int) -> None:
    print("\n" + "=" * 115)
    print(f"{label} | Strictly Causal Zones | SL 0.40%, 50% @ +0.25%+BE, TP +0.60%, Max Hold {max_hold_bars * bar_minutes / 60:.0f}h")
    print("=" * 115)

    o = df["open"].values.astype(float)
    h = df["high"].values.astype(float)
    l = df["low"].values.astype(float)
    c = df["close"].values.astype(float)
    ts = df.index
    p_o, p_c = np.roll(o, 1), np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - p_c), np.abs(l - p_c)))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)

    base_be = (p_c < p_o) & (c > o) & (o <= p_c + 0.15) & (c >= p_o)
    solid_be = base_be & ((body / rng) >= 0.60) & (((h - c) / rng) <= 0.25)
    solid_be[:50] = False

    sched_times, sched_zones, sched_atrs = build_zone_schedule(
        df, pd.Timestamp("2020-01-01", tz="UTC"), bar_minutes=bar_minutes, step_bars=step_bars
    )

    m_a1 = np.zeros(len(df), dtype=bool)  # Solid BE @ Active Support
    m_a2 = np.zeros(len(df), dtype=bool)  # Solid BE Breaking Active Resistance
    m_b1 = np.zeros(len(df), dtype=bool)  # #15 Body Rejection @ Active Support
    m_b2 = np.zeros(len(df), dtype=bool)  # #12 First-Touch Rejection @ Fresh Active Support

    touched_sup: set[tuple[str, float]] = set()
    s_ptr = 0
    for i in range(50, len(df) - 2):
        t_cur = ts[i]
        if t_cur.year < 2020:
            continue
        while s_ptr + 1 < len(sched_times) and sched_times[s_ptr + 1] <= t_cur:
            s_ptr += 1
        if sched_times[s_ptr] > t_cur:
            continue
        zdf, atr_z = sched_zones[s_ptr], sched_atrs[s_ptr]
        if zdf.empty or not np.isfinite(atr_z):
            continue

        tol = 0.25 * atr_z
        for _, z in zdf.iterrows():
            if z["status"] != "active":
                continue
            z_lo, z_hi = float(z["zone_low"]), float(z["zone_high"])
            z_type = z["zone_type"]

            touches_buf = (l[i] <= z_hi + tol) and (h[i] >= z_lo - tol)
            touches_exact = (l[i] <= z_hi) and (h[i] >= z_lo)

            if z_type == "support" and solid_be[i] and touches_buf:
                m_a1[i] = True
            if z_type == "resistance" and solid_be[i] and touches_buf and c[i] > (z_hi + 0.10 * atr[i]):
                m_a2[i] = True

            if z_type == "support" and touches_exact:
                z_key = (str(z["first_detected"]), round(z_lo, 0))
                is_first = z_key not in touched_sup
                touched_sup.add(z_key)

                # B2: #12 First-Touch Rejection
                if is_first and (c[i] > o[i]) and (c[i] > z_lo) and (((c[i] - l[i]) / rng[i]) >= 0.50):
                    m_b2[i] = True

                # B1: #15 Body Rejection
                if (
                    (o[i] <= z_hi)
                    and (c[i] > z_hi)
                    and (c[i] > o[i])
                    and ((body[i] / rng[i]) >= 0.55)
                    and (((h[i] - c[i]) / rng[i]) <= 0.25)
                ):
                    m_b1[i] = True

    bh = bar_minutes / 60.0
    runs = [
        ("SYSTEM A (Standalone Engulfing: A1 Lim35 + A2 Mkt)",  [("A1", m_a1, "limit35"), ("A2", m_a2, "market")]),
        ("  - A1 only: Solid BE @ Support (35% Pullback Lim)",  [("A1", m_a1, "limit35")]),
        ("  - A2 only: Solid BE Breaking Res (Market Entry)",   [("A2", m_a2, "market")]),
        ("SYSTEM B (Market: B1 Body Rej + B2 First-Touch)",     [("B1", m_b1, "market"), ("B2", m_b2, "market")]),
        ("  - B1 only: #15 Body Rejection @ Support (Market)",  [("B1", m_b1, "market")]),
        ("  - B2 only: #12 First-Touch @ Fresh Sup (Market)",   [("B2", m_b2, "market")]),
        ("SYSTEM B (Pullback Lim35: B1 Body + B2 First-Touch)", [("B1", m_b1, "limit35"), ("B2", m_b2, "limit35")]),
        ("  - B1 only: #15 Body Rejection @ Support (Lim35)",   [("B1", m_b1, "limit35")]),
        ("  - B2 only: #12 First-Touch @ Fresh Sup (Lim35)",    [("B2", m_b2, "limit35")]),
    ]

    for name, sigs in runs:
        tdf = sim_portfolio_buy(df, sigs, max_hold_bars=max_hold_bars)
        g20 = tdf[tdf["year"] >= 2020]
        g25 = tdf[tdf["year"] >= 2025]
        print(f"  {name:52s} | 20-26: {fmt(g20, bh)} | 25-26: {fmt(g25, bh)}")


def main() -> None:
    raw = DATASETS_DIR.parent / "raw"
    df1 = pd.read_pickle(raw / "xauusd_1h.pkl").sort_index()
    df1 = df1[df1.index >= "2019-10-01"].copy()

    df15 = pd.read_pickle(raw / "xauusd_15m.pkl").sort_index()
    df30 = (
        df15.resample("30min")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
    )
    df30 = df30[df30.index >= "2019-10-01"].copy()

    run_timeframe("1H GOLD BUY SYSTEMS A & B", df1, bar_minutes=60, step_bars=24, max_hold_bars=24)
    run_timeframe("30m GOLD BUY SYSTEMS A & B", df30, bar_minutes=30, step_bars=48, max_hold_bars=48)


if __name__ == "__main__":
    main()
