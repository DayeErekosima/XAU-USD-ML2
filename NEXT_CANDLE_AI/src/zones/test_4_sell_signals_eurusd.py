"""16-Year (2010-2026) & 2025-2026 Strictly Causal Test of the 4-Signal Elite SELL Portfolio on EUR/USD.

Zero ML, zero look-ahead, realistic EUR/USD friction (1.0 pip spread + 0.2 pip/side slip).
OHLC is scaled x1000.0 so h4_sr_engine.py's 2-decimal rounding preserves full 5-decimal pip precision
(1.0 pip = 0.10 scaled, half-spread = 0.05, slippage = 0.02, breakeven buffer = 0.02).

Tests:
  1. 1H Bearish Head & Shoulders (SL = Right Shoulder + 0.20*ATR)
  2. 1H #15 Body Rejection at Active 4H Resistance (SL = 0.25%)
  3. 1H #12 First-Touch Rejection at Fresh 4H Resistance (SL = 0.25%)
  4. 1H Master Bearish Engulfing at Active 4H Zone (SL = 0.25%)
  + Bonus Benchmark: Setup D + Rule 3B (Active 4H Support Break OR Big 1H BE Breaking 12H Low)

All use 50% Partial TP @ +0.70R + Breakeven, Full TP @ 2.5R, max hold 72h.
Portfolio rules: non-overlapping trades, 2x size when >=2 signals agree within 3 hours.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.zones.head_and_shoulders import HSConfig, detect_head_and_shoulders
from src.zones.test_8_sell_setups import build_h4_schedule


ROOT = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR")
EU_DATA = ROOT / "eurusd-predictor" / "data"


def load_eurusd_scaled() -> tuple[pd.DataFrame, pd.DataFrame]:
    df1 = pd.read_pickle(EU_DATA / "eurusd_1h.pkl").sort_index()
    df4 = pd.read_pickle(EU_DATA / "eurusd_4h.pkl").sort_index()

    # Keep 2008+ in 4H for warm-up lookback, and 2010-2026 in 1H to match Gold 16Y window
    df4 = df4[df4.index >= "2008-01-01"].copy()
    df1 = df1[df1.index >= "2010-01-01"].copy()

    for col in ("open", "high", "low", "close"):
        df1[col] = df1[col].astype(float) * 1000.0
        df4[col] = df4[col].astype(float) * 1000.0
    return df1, df4


def simulate_single(
    df1: pd.DataFrame,
    sig_mask: np.ndarray,
    sl_dists: np.ndarray | None = None,
    *,
    sl_pct: float = 0.25,
    partial_r: float = 0.70,
    tp_rr: float = 2.50,
    max_hold: int = 72,
    ho: float = 0.05,      # 0.5 pip half-spread (1.0 pip full spread)
    slip: float = 0.02,    # 0.2 pip per side
    be_buf: float = 0.02,  # 0.2 pip breakeven lock
    min_sd: float = 0.15,  # 1.5 pips minimum stop distance
) -> pd.DataFrame:
    o = df1["open"].values.astype(float)
    h = df1["high"].values.astype(float)
    l = df1["low"].values.astype(float)
    c = df1["close"].values.astype(float)
    ts = df1.index

    rows = []
    i, n = 50, len(df1) - 2
    while i < n:
        if not sig_mask[i]:
            i += 1
            continue
        entry = o[i + 1] - ho - slip
        if sl_dists is not None:
            sd = float(sl_dists[i])
        else:
            sd = entry * (sl_pct / 100.0)
        if not np.isfinite(sd) or sd < min_sd:
            i += 1
            continue

        sl = entry + sd
        tp = entry - tp_rr * sd
        p_px = entry - partial_r * sd
        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        ej = min(n, i + 1 + max_hold)
        ep = None

        for j in range(i + 1, ej + 1):
            if (h[j] + ho) >= cur_sl:
                ep = cur_sl + slip
                ej = j
                break
            if (l[j] + ho) <= tp:
                ep = tp
                ej = j
                break
            if not p_done and (l[j] + ho) <= p_px:
                real_r += 0.5 * partial_r
                rem = 0.5
                p_done = True
                cur_sl = entry - be_buf

        if ep is None:
            ep = c[ej] + ho + slip

        r_val = real_r + rem * ((entry - ep) / sd)
        rows.append({"entry_ts": ts[i + 1], "exit_ts": ts[ej], "year": int(ts[i].year), "r": r_val, "mult": 1.0})
        i = ej + 1
    return pd.DataFrame(rows)


def simulate_portfolio(
    df1: pd.DataFrame,
    signals: dict[str, tuple[np.ndarray, np.ndarray | None]],
    *,
    sl_pct: float = 0.25,
    partial_r: float = 0.70,
    tp_rr: float = 2.50,
    max_hold: int = 72,
    agree_window: int = 3,
    ho: float = 0.05,
    slip: float = 0.02,
    be_buf: float = 0.02,
    min_sd: float = 0.15,
) -> pd.DataFrame:
    o = df1["open"].values.astype(float)
    h = df1["high"].values.astype(float)
    l = df1["low"].values.astype(float)
    c = df1["close"].values.astype(float)
    ts = df1.index
    names = list(signals.keys())

    rows = []
    i, n = 50, len(df1) - 2
    while i < n:
        fired_now = [k for k in names if signals[k][0][i]]
        if not fired_now:
            i += 1
            continue

        # Count distinct signals agreeing within [i - agree_window, i]
        lo_w = max(0, i - agree_window)
        agree_names = [k for k in names if np.any(signals[k][0][lo_w : i + 1])]
        mult = 2.0 if len(agree_names) >= 2 else 1.0

        entry = o[i + 1] - ho - slip
        # If H&S fired right now, use its Right Shoulder SL; otherwise use 0.25% SL
        sd = entry * (sl_pct / 100.0)
        for k in fired_now:
            if signals[k][1] is not None and np.isfinite(signals[k][1][i]) and signals[k][1][i] >= min_sd:
                sd = float(signals[k][1][i])
                break

        if not np.isfinite(sd) or sd < min_sd:
            i += 1
            continue

        sl = entry + sd
        tp = entry - tp_rr * sd
        p_px = entry - partial_r * sd
        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        ej = min(n, i + 1 + max_hold)
        ep = None

        for j in range(i + 1, ej + 1):
            if (h[j] + ho) >= cur_sl:
                ep = cur_sl + slip
                ej = j
                break
            if (l[j] + ho) <= tp:
                ep = tp
                ej = j
                break
            if not p_done and (l[j] + ho) <= p_px:
                real_r += 0.5 * partial_r
                rem = 0.5
                p_done = True
                cur_sl = entry - be_buf

        if ep is None:
            ep = c[ej] + ho + slip

        r_raw = real_r + rem * ((entry - ep) / sd)
        rows.append(
            {
                "entry_ts": ts[i + 1],
                "exit_ts": ts[ej],
                "year": int(ts[i].year),
                "r": r_raw * mult,
                "r_1x": r_raw,
                "mult": mult,
                "triggers": "+".join(agree_names),
            }
        )
        i = ej + 1
    return pd.DataFrame(rows)


def fmt_stats(g: pd.DataFrame) -> str:
    if g.empty:
        return "n=  0"
    wr = (g["r"] > 0).mean() * 100.0
    gp = g[g["r"] > 0]["r"].sum()
    gl = -g[g["r"] <= 0]["r"].sum()
    pf = gp / gl if gl > 0 else 99.0
    eq = g["r"].cumsum().values
    peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))
    dd = float(np.max(peak - np.insert(eq, 0, 0.0)))
    tag = " [PASS >=60%]" if wr >= 60.0 and pf >= 1.10 else " [CUT <60%]"
    n2x = int((g["mult"] > 1.5).sum()) if "mult" in g.columns else 0
    extra = f" (2x={n2x})" if n2x > 0 else ""
    return f"n={len(g):3d}{extra:8s} WR={wr:5.1f}% PF={pf:4.2f} Net={g['r'].sum():+6.1f}R DD={dd:4.1f}R{tag}"


def compound_growth(g: pd.DataFrame, start_bal: float = 100.0, risk_pcts=(1.0, 2.0, 3.0, 5.0)) -> str:
    if g.empty:
        return "No trades"
    parts = []
    for rp in risk_pcts:
        bal = start_bal
        peak = start_bal
        max_dd_pct = 0.0
        for r_val in g["r"].values:
            bal *= 1.0 + (rp / 100.0) * r_val
            bal = max(bal, 0.01)
            peak = max(peak, bal)
            max_dd_pct = max(max_dd_pct, (peak - bal) / peak * 100.0)
        parts.append(f"{rp:.0f}% risk -> ${bal:,.2f} (DD {max_dd_pct:.1f}%)")
    return " | ".join(parts)


def main() -> None:
    print("Loading EUR/USD 1H & 4H data (scaled x1000 for 5-decimal pip precision)...")
    df1, df4 = load_eurusd_scaled()
    print(f"EUR/USD 1H: {len(df1):,} bars ({df1.index[0]} -> {df1.index[-1]})")
    print(f"EUR/USD 4H: {len(df4):,} bars ({df4.index[0]} -> {df4.index[-1]})")

    o = df1["open"].values.astype(float)
    h = df1["high"].values.astype(float)
    l = df1["low"].values.astype(float)
    c = df1["close"].values.astype(float)
    p_o, p_c = np.roll(o, 1), np.roll(c, 1)
    ts = df1.index

    tr = np.maximum(h - l, np.maximum(np.abs(h - p_c), np.abs(l - p_c)))
    atr1 = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    body_med20 = pd.Series(body).rolling(20).median().values
    low12 = pd.Series(l).shift(1).rolling(12).min().values

    # Bearish engulfing (0.2 pip gap tolerance on scaled x1000)
    be = (p_c > p_o) & (c < o) & (o >= p_c - 0.02) & (c <= p_o)
    be[:50] = False

    # Big 1H Bearish Engulfing breaking 12H low (Rule 3B)
    rule_3b = (
        be
        & (body >= 1.2 * body_med20)
        & ((c - l) / rng <= 0.25)
        & (c < low12)
    )

    print("Building strictly causal H4 S&R zone schedule (step=18 H4 bars)...")
    sched_times, sched_zones, sched_atrs = build_h4_schedule(df4, df1.index[0], step_h4=18)

    # Signal 1: 1H Bearish Head & Shoulders
    print("Detecting strictly causal 1H Bearish Head & Shoulders...")
    hs_df = detect_head_and_shoulders(df1, HSConfig(swing_left=4, swing_right=4))
    m_hs = np.zeros(len(df1), dtype=bool)
    sd_hs = np.full(len(df1), np.nan)
    if not hs_df.empty:
        for _, row in hs_df.iterrows():
            bi = int(row["break_idx"])
            if 50 <= bi < len(df1) - 2:
                entry_est = o[bi + 1] - 0.05 - 0.02
                sl_px = float(row["rs_price"]) + 0.20 * float(row["atr_at_break"])
                sd_val = sl_px - entry_est
                if sd_val >= 0.15:
                    m_hs[bi] = True
                    sd_hs[bi] = sd_val

    # Signals 2, 3, 4, and Setup D (Support Break)
    m_r15 = np.zeros(len(df1), dtype=bool)      # Body Rejection at Active 4H Resistance
    m_r12 = np.zeros(len(df1), dtype=bool)      # First-Touch Rejection at Fresh 4H Resistance
    m_master = np.zeros(len(df1), dtype=bool)   # Master Bearish Engulfing at Active 4H Zone
    m_sup_brk = np.zeros(len(df1), dtype=bool)  # Setup D: Bearish Engulfing breaking Active 4H Support

    touched_zones: set[tuple[str, float]] = set()
    s_ptr = 0

    for i in range(50, len(df1) - 2):
        t_cur = ts[i]
        while s_ptr + 1 < len(sched_times) and sched_times[s_ptr + 1] <= t_cur:
            s_ptr += 1
        if sched_times[s_ptr] > t_cur:
            continue
        zdf, atr4 = sched_zones[s_ptr], sched_atrs[s_ptr]
        if zdf.empty or not np.isfinite(atr4):
            continue

        for _, z in zdf.iterrows():
            if z["status"] != "active":
                continue
            z_lo, z_hi = float(z["zone_low"]), float(z["zone_high"])
            z_type = z["zone_type"]

            # Touches zone (with 0.15*ATR4 buffer for Master BE matching Gold setup)
            touches_exact = (h[i] >= z_lo) and (l[i] <= z_hi)
            touches_buf = (h[i] >= z_lo - 0.15 * atr4) and (l[i] <= z_hi + 0.15 * atr4)

            if be[i] and touches_buf:
                m_master[i] = True

            if z_type == "support" and be[i]:
                # Setup D: BE closes decisively below active 4H support
                if (o[i] >= z_lo - 0.15 * atr4) and (c[i] < z_lo) and (body[i] / rng[i] >= 0.55):
                    m_sup_brk[i] = True

            if z_type == "resistance" and touches_exact:
                # Unique key: first_detected + rounded zone_low (to 1 pip = 0.1 scaled)
                z_key = (str(z["first_detected"]), round(z_lo, 1))
                is_first = z_key not in touched_zones
                touched_zones.add(z_key)

                is_bear = (c[i] < o[i]) and (c[i] < z_hi)
                if is_first and is_bear:
                    m_r12[i] = True

                is_r15 = (
                    (o[i] >= z_lo)
                    and (c[i] < z_lo)
                    and (c[i] < o[i])
                    and ((body[i] / rng[i]) >= 0.55)
                    and (((c[i] - l[i]) / rng[i]) <= 0.25)
                )
                if is_r15:
                    m_r15[i] = True

    m_setup_d_3b = m_sup_brk | rule_3b

    indiv = [
        ("1. 1H Head & Shoulders (SL = Right Shoulder)", m_hs, sd_hs),
        ("2. 1H #15 Body Rejection @ Active 4H Res",     m_r15, None),
        ("3. 1H #12 First-Touch Rejection @ Fresh 4H Res", m_r12, None),
        ("4. 1H Master Bearish Engulfing @ Active 4H Zone", m_master, None),
        ("BONUS: Setup D + Rule 3B (Sup Break OR Big BE 12H Low)", m_setup_d_3b, None),
    ]

    print("\n" + "=" * 100)
    print("INDIVIDUAL SELL SIGNALS ON EUR/USD (SL=0.25% / RS, 50% Partial @ +0.70R + BE, TP=2.5R)")
    print("=" * 100)
    passing_2025 = {}
    passing_16y = {}
    for name, mask, sds in indiv:
        tr_df = simulate_single(df1, mask, sds)
        g_hist = tr_df[tr_df["year"] <= 2024]
        g_2526 = tr_df[tr_df["year"] >= 2025]
        print(f"\n{name}")
        print(f"  2010-2024 : {fmt_stats(g_hist)}")
        print(f"  2025-2026 : {fmt_stats(g_2526)}")
        print(f"  ALL 16Y   : {fmt_stats(tr_df)}")
        if not g_2526.empty and (g_2526["r"] > 0).mean() * 100 >= 60.0:
            passing_2025[name] = (mask, sds)
        if not tr_df.empty and (tr_df["r"] > 0).mean() * 100 >= 60.0:
            passing_16y[name] = (mask, sds)

    # Combined 4-Signal Portfolio (Exact same 4 signals as Gold)
    gold4_dict = {
        "HS": (m_hs, sd_hs),
        "R15": (m_r15, None),
        "R12": (m_r12, None),
        "MBE": (m_master, None),
    }
    p4 = simulate_portfolio(df1, gold4_dict)
    p4_hist = p4[p4["year"] <= 2024]
    p4_2526 = p4[p4["year"] >= 2025]

    print("\n" + "=" * 100)
    print("COMBINED 4-SIGNAL PORTFOLIO ON EUR/USD (Exact Same 4 Signals as Gold, 2x on >=2 Agreement)")
    print("=" * 100)
    print(f"  2010-2024 : {fmt_stats(p4_hist)}")
    print(f"  2025-2026 : {fmt_stats(p4_2526)}")
    print(f"  ALL 16Y   : {fmt_stats(p4)}")
    print(f"\n  $100 Growth (2025 -> 2026): {compound_growth(p4_2526)}")
    print(f"  $100 Growth (2010 -> 2026): {compound_growth(p4)}")

    # Also test 5-Signal Portfolio (adding Setup D + Rule 3B) and Elite-Only (signals >= 60% over 16Y)
    p5_dict = dict(gold4_dict, **{"D3B": (m_setup_d_3b, None)})
    p5 = simulate_portfolio(df1, p5_dict)
    p5_2526 = p5[p5["year"] >= 2025]
    print("\n" + "=" * 100)
    print("COMBINED 5-SIGNAL PORTFOLIO ON EUR/USD (4 Gold Signals + Setup D/Rule 3B, 2x on >=2 Agreement)")
    print("=" * 100)
    print(f"  2025-2026 : {fmt_stats(p5_2526)}")
    print(f"  ALL 16Y   : {fmt_stats(p5)}")
    print(f"\n  $100 Growth (2025 -> 2026): {compound_growth(p5_2526)}")
    print(f"  $100 Growth (2010 -> 2026): {compound_growth(p5)}")

    # Print year-by-year breakdown for 2025 and 2026 on p4
    print("\nYear-by-Year (2025 & 2026) — 4-Signal EUR/USD Portfolio:")
    for yr in (2025, 2026):
        gy = p4[p4["year"] == yr]
        print(f"  {yr}: {fmt_stats(gy)}")


if __name__ == "__main__":
    main()
