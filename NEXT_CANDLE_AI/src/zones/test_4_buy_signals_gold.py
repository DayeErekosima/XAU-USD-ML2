"""16-Year (2010-2026) Strictly Causal Backtest of the 4-Signal Bullish (BUY) Gold Strategy.

Zero ML, zero look-ahead, realistic Gold friction ($0.35 spread + $0.15/side slip).
Tests all 4 BUY signals independently & as a combined non-overlapping portfolio (2x on >=2 agreement within 3h):
  1. 1H Inverse Head & Shoulders Breakout (SL = Head low - 0.20*ATR; also compares RS low SL & Do-Not-Chase <= 0.50*ATR)
  2. 1H #15 Body Rejection at Active 4H Support (open <= zone_high, close > zone_high, body >= 55%, top 25% close, SL = 0.60%)
  3. 1H #12 First-Touch Rejection at Fresh Active 4H Support (first visit, green, close > zone_low, upper 50%, SL = 0.60%)
  4. 1H Master Bullish Engulfing at Active 4H Support (0.15*ATR_4H buffer, SL = 0.60%)

Reports:
  - Total trades, Win Rate ([PASS >=60%] vs [CUT <60%]), PF, Net R, Max DD, Avg Hold (h), Avg MFE (R), Avg MAE (R)
  - Holding period comparison: 72h vs 96h vs 120h
  - Additional Bullish Execution Filters: Do-Not-Chase & 4H Resistance Awareness
  - Performance by Market Regime (Causal H4 Bull vs Bear Trend, High vs Low Volatility)
  - Year-by-Year performance (2010-2026) + $100 compounded growth (2025->2026 and 2010->2026)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATASETS_DIR
from src.zones.inverse_head_and_shoulders import IHSConfig, detect_inverse_head_and_shoulders
from src.zones.test_8_sell_setups import build_h4_schedule


def verify_ihs_zero_lookahead(df1: pd.DataFrame) -> None:
    """Bit-for-bit causal check: truncating future bars must not change earlier IHS breakouts."""
    sub_full = df1.iloc[:4000]
    sub_cut = df1.iloc[:3000]
    p_full = detect_inverse_head_and_shoulders(sub_full, IHSConfig())
    p_cut = detect_inverse_head_and_shoulders(sub_cut, IHSConfig())
    p_full_before = p_full[p_full["break_idx"] < 2999].reset_index(drop=True)
    p_cut_before = p_cut[p_cut["break_idx"] < 2999].reset_index(drop=True)
    assert len(p_full_before) == len(p_cut_before), f"Look-ahead mismatch: {len(p_full_before)} vs {len(p_cut_before)}"
    if not p_full_before.empty:
        assert (p_full_before["break_idx"].values == p_cut_before["break_idx"].values).all()
    print(f"[CAUSAL CHECK PASSED] Inverse H&S zero-lookahead verified ({len(p_cut_before)} identical breakouts).")


def simulate_buy_trades(
    df1: pd.DataFrame,
    signals: dict[str, tuple[np.ndarray, np.ndarray | None]],
    *,
    sl_pct: float = 0.60,
    partial_r: float = 0.70,
    tp_rr: float = 2.50,
    max_hold: int = 120,
    agree_window: int = 3,
    ho: float = 0.175,       # $0.35 full spread -> $0.175 half-spread
    slip: float = 0.15,      # $0.15/side slippage
    be_buf: float = 0.20,    # Lock +$0.20 on breakeven
    min_sd: float = 1.50,
    h4_bull: np.ndarray | None = None,
    high_vol: np.ndarray | None = None,
    res_block: np.ndarray | None = None,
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
        if res_block is not None and res_block[i]:
            i += 1
            continue

        lo_w = max(0, i - agree_window)
        agree_names = [k for k in names if np.any(signals[k][0][lo_w : i + 1])]
        mult = 2.0 if (len(names) > 1 and len(agree_names) >= 2) else 1.0

        # BUY enters at ASK (open + half_spread + slip)
        entry = o[i + 1] + ho + slip
        sd = entry * (sl_pct / 100.0)
        for k in fired_now:
            if signals[k][1] is not None and np.isfinite(signals[k][1][i]) and signals[k][1][i] >= min_sd:
                sd = float(signals[k][1][i])
                break

        if not np.isfinite(sd) or sd < min_sd:
            i += 1
            continue

        sl = entry - sd
        tp = entry + tp_rr * sd
        p_px = entry + partial_r * sd
        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        ej = min(n, i + 1 + max_hold)
        ep = None

        max_fav = 0.0
        max_adv = 0.0

        for j in range(i + 1, ej + 1):
            bid_low = l[j] - ho
            bid_high = h[j] - ho
            max_fav = max(max_fav, (bid_high - entry) / sd)
            max_adv = max(max_adv, (entry - bid_low) / sd)

            # Conservative intrabar ordering: check SL before TP
            if bid_low <= cur_sl:
                ep = cur_sl - slip
                ej = j
                break
            if bid_high >= tp:
                ep = tp
                ej = j
                break
            if not p_done and bid_high >= p_px:
                real_r += 0.5 * partial_r
                rem = 0.5
                p_done = True
                cur_sl = entry + be_buf

        if ep is None:
            ep = c[ej] - ho - slip

        r_1x = real_r + rem * ((ep - entry) / sd)
        rows.append(
            {
                "entry_ts": ts[i + 1],
                "exit_ts": ts[ej],
                "year": int(ts[i].year),
                "r": r_1x * mult,
                "r_1x": r_1x,
                "mult": mult,
                "hold_h": int(ej - (i + 1) + 1),
                "mfe_r": max_fav,
                "mae_r": max_adv,
                "h4_bull": bool(h4_bull[i]) if h4_bull is not None else True,
                "high_vol": bool(high_vol[i]) if high_vol is not None else False,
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
    extra = f"(2x={n2x})" if n2x > 0 else ""
    return (
        f"n={len(g):3d} {extra:7s} WR={wr:5.1f}% PF={pf:4.2f} Net={g['r'].sum():+6.1f}R DD={dd:4.1f}R "
        f"Hold={g['hold_h'].mean():4.1f}h MFE={g['mfe_r'].mean():.2f}R MAE={g['mae_r'].mean():.2f}R{tag}"
    )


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
        parts.append(f"{rp:.0f}% -> ${bal:,.2f} (DD {max_dd_pct:.1f}%)")
    return " | ".join(parts)


def main() -> None:
    raw = DATASETS_DIR.parent / "raw"
    df4 = pd.read_pickle(raw / "xauusd_4h.pkl").sort_index()
    df1 = pd.read_pickle(raw / "xauusd_1h.pkl").sort_index()
    df1 = df1[df1.index >= "2010-01-01"].copy()

    print(f"XAU/USD 1H: {len(df1):,} bars ({df1.index[0]} -> {df1.index[-1]})")
    verify_ihs_zero_lookahead(df1)

    o = df1["open"].values.astype(float)
    h = df1["high"].values.astype(float)
    l = df1["low"].values.astype(float)
    c = df1["close"].values.astype(float)
    p_o, p_c = np.roll(o, 1), np.roll(c, 1)
    ts = df1.index

    tr = np.maximum(h - l, np.maximum(np.abs(h - p_c), np.abs(l - p_c)))
    atr1 = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values
    atr1_med50 = pd.Series(atr1).rolling(50).median().values
    high_vol = atr1 > atr1_med50

    # Causal H4 trend regime (EMA20 > EMA50 shifted +4h)
    c4 = df4["close"].astype(float)
    h4_bull_s = (c4.ewm(span=20, adjust=False).mean() > c4.ewm(span=50, adjust=False).mean()).astype(int)
    h4_bull_s.index = df4.index + pd.Timedelta(hours=4)
    h4_bull = h4_bull_s.reindex(df1.index, method="ffill").fillna(0).values > 0.5

    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)

    # Master Bullish Engulfing (red prev -> green cur swallowing body, $0.15 gap tolerance)
    bull_eng = (p_c < p_o) & (c > o) & (o <= p_c + 0.15) & (c >= p_o)
    bull_eng[:50] = False

    print("Building strictly causal H4 S&R zone schedule (step=18 H4 bars)...")
    sched_times, sched_zones, sched_atrs = build_h4_schedule(df4, df1.index[0], step_h4=18)

    # Signal 1: 1H Inverse Head & Shoulders
    print("Detecting strictly causal 1H Inverse Head & Shoulders...")
    ihs_df = detect_inverse_head_and_shoulders(df1, IHSConfig(swing_left=4, swing_right=4, max_breakout_wait=48))
    m_ihs_head = np.zeros(len(df1), dtype=bool)
    sd_ihs_head = np.full(len(df1), np.nan)
    m_ihs_nochase = np.zeros(len(df1), dtype=bool)
    m_ihs_rs = np.zeros(len(df1), dtype=bool)
    sd_ihs_rs = np.full(len(df1), np.nan)

    if not ihs_df.empty:
        for _, row in ihs_df.iterrows():
            bi = int(row["break_idx"])
            if 50 <= bi < len(df1) - 2:
                entry_est = o[bi + 1] + 0.175 + 0.15
                atr_b = float(row["atr_at_break"])
                sd_h = entry_est - (float(row["head_price"]) - 0.20 * atr_b)
                sd_r = entry_est - (float(row["rs_price"]) - 0.20 * atr_b)
                if sd_h >= 1.50:
                    m_ihs_head[bi] = True
                    sd_ihs_head[bi] = sd_h
                    if (entry_est - float(row["neckline_at_break"])) <= 0.50 * atr_b:
                        m_ihs_nochase[bi] = True
                if sd_r >= 1.50:
                    m_ihs_rs[bi] = True
                    sd_ihs_rs[bi] = sd_r

    # Signals 2, 3, 4 + Resistance Awareness mask
    m_r15 = np.zeros(len(df1), dtype=bool)       # Body Rejection at Active 4H Support
    m_r12 = np.zeros(len(df1), dtype=bool)       # First-Touch Rejection at Fresh 4H Support
    m_master = np.zeros(len(df1), dtype=bool)    # Master Bullish Engulfing at Active 4H Support
    res_too_close = np.zeros(len(df1), dtype=bool)

    touched_sup_zones: set[tuple[str, float]] = set()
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

        entry_est = o[i + 1] + 0.175 + 0.15
        sd_est = entry_est * 0.0060

        for _, z in zdf.iterrows():
            if z["status"] != "active":
                continue
            z_lo, z_hi = float(z["zone_low"]), float(z["zone_high"])
            z_type = z["zone_type"]

            # Resistance awareness: active 4H resistance sitting < 1.5R above entry
            if z_type == "resistance" and z_lo > entry_est and (z_lo - entry_est) < 1.5 * sd_est:
                res_too_close[i] = True

            if z_type != "support":
                continue

            touches_exact = (l[i] <= z_hi) and (h[i] >= z_lo)
            touches_buf = (l[i] <= z_hi + 0.15 * atr4) and (h[i] >= z_lo - 0.15 * atr4)

            if bull_eng[i] and touches_buf:
                m_master[i] = True

            if touches_exact:
                z_key = (str(z["first_detected"]), round(z_lo, 0))
                is_first = z_key not in touched_sup_zones
                touched_sup_zones.add(z_key)

                # Signal 3: First-touch green rejection, close > zone_low, upper 50% of range
                if is_first and (c[i] > o[i]) and (c[i] > z_lo) and (((c[i] - l[i]) / rng[i]) >= 0.50):
                    m_r12[i] = True

                # Signal 2: Body rejection (open <= zone_high, close > zone_high, solid green >= 55%, top 25%)
                if (
                    (o[i] <= z_hi)
                    and (c[i] > z_hi)
                    and (c[i] > o[i])
                    and ((body[i] / rng[i]) >= 0.55)
                    and (((h[i] - c[i]) / rng[i]) <= 0.25)
                ):
                    m_r15[i] = True

    indiv = [
        ("1A. 1H Inverse H&S (Head SL, All Breakouts)",             {"IHS": (m_ihs_head, sd_ihs_head)}),
        ("1B. 1H Inverse H&S (Head SL + Do-Not-Chase <=0.5 ATR)",   {"IHS": (m_ihs_nochase, sd_ihs_head)}),
        ("1C. 1H Inverse H&S (Right-Shoulder SL, Comparison)",      {"IHS": (m_ihs_rs, sd_ihs_rs)}),
        ("2.  1H #15 Body Rejection @ Active 4H Support",           {"R15": (m_r15, None)}),
        ("3.  1H #12 First-Touch Rejection @ Fresh 4H Support",     {"R12": (m_r12, None)}),
        ("4.  1H Master Bullish Engulfing @ Active 4H Support",     {"MBE": (m_master, None)}),
    ]

    print("\n" + "=" * 115)
    print("INDIVIDUAL GOLD BUY SIGNALS (120h Hold, 50% Partial @ +0.70R + BE, TP=2.5R, $0.35 spread + $0.15/side slip)")
    print("=" * 115)
    for name, sig_d in indiv:
        tdf = simulate_buy_trades(df1, sig_d, max_hold=120, h4_bull=h4_bull, high_vol=high_vol)
        print(f"\n{name}")
        print(f"  2010-2024 : {fmt_stats(tdf[tdf['year'] <= 2024])}")
        print(f"  2025-2026 : {fmt_stats(tdf[tdf['year'] >= 2025])}")
        print(f"  ALL 16Y   : {fmt_stats(tdf)}")

    # Combined 4-Signal BUY Portfolio (Head SL per spec)
    port4 = {
        "IHS": (m_ihs_head, sd_ihs_head),
        "R15": (m_r15, None),
        "R12": (m_r12, None),
        "MBE": (m_master, None),
    }

    print("\n" + "=" * 115)
    print("COMBINED 4-SIGNAL GOLD BUY PORTFOLIO — HOLDING PERIOD & FILTER COMPARISON (2x on >=2 Agreement)")
    print("=" * 115)
    p120 = None
    for label, mh, rblk, p_dict in [
        ("72h Hold  (No Extra Filters)",                 72,  None,          port4),
        ("96h Hold  (No Extra Filters)",                 96,  None,          port4),
        ("120h Hold (No Extra Filters)",                 120, None,          port4),
        ("120h Hold + 4H Resistance Awareness (<1.5R)",  120, res_too_close, port4),
        ("120h Hold + Do-Not-Chase IHS + Res Awareness", 120, res_too_close, {
            "IHS": (m_ihs_nochase, sd_ihs_head), "R15": (m_r15, None), "R12": (m_r12, None), "MBE": (m_master, None)
        }),
    ]:
        tdf = simulate_buy_trades(df1, p_dict, max_hold=mh, h4_bull=h4_bull, high_vol=high_vol, res_block=rblk)
        if label.startswith("120h Hold (No Extra"):
            p120 = tdf
        print(f"\n{label}")
        print(f"  2025-2026 : {fmt_stats(tdf[tdf['year'] >= 2025])}")
        print(f"  ALL 16Y   : {fmt_stats(tdf)}")

    assert p120 is not None
    print("\n" + "=" * 115)
    print("MARKET REGIME BREAKDOWN — Combined 4-Signal Gold BUY Portfolio (120h Hold, All 16Y)")
    print("=" * 115)
    print(f"  H4 Bull Trend (EMA20 > EMA50) : {fmt_stats(p120[p120['h4_bull']])}")
    print(f"  H4 Bear Trend (EMA20 < EMA50) : {fmt_stats(p120[~p120['h4_bull']])}")
    print(f"  High Volatility (ATR > Med50) : {fmt_stats(p120[p120['high_vol']])}")
    print(f"  Low Volatility  (ATR <= Med50): {fmt_stats(p120[~p120['high_vol']])}")

    print("\n" + "=" * 115)
    print("YEAR-BY-YEAR BREAKDOWN — Combined 4-Signal Gold BUY Portfolio (120h Hold)")
    print("=" * 115)
    for yr in range(2010, 2027):
        gy = p120[p120["year"] == yr]
        print(f"  {yr}: {fmt_stats(gy)}")

    print("\n" + "=" * 115)
    print("$100 COMPOUNDED ACCOUNT GROWTH — Combined 4-Signal Gold BUY Portfolio (120h Hold)")
    print("=" * 115)
    print(f"  2025 -> 2026 : {compound_growth(p120[p120['year'] >= 2025])}")
    print(f"  2010 -> 2026 : {compound_growth(p120)}")


if __name__ == "__main__":
    main()
