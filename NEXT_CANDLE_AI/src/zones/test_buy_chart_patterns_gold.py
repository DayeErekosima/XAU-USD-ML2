"""Gold BUY Chart Patterns (2020-2026 & 2025-2026):
  1. Inverse Head & Shoulders + Neckline Retest (1H, strictly causal)
  2. Bullish Consolidation / Box Breakout & Retest (1H, strictly causal)
  3. W-Shaped Double Bottom: Neckline Breakout, Neckline Retest, and Bottom-2 Bounce (1H, strictly causal)

Zero ML, zero look-ahead, realistic Gold friction ($0.35 spread + $0.15/side slip).
Strict no-same-bar-TP on all retest limit fills.
Tests both:
  - Fast Short Target: SL 0.40%, 50% Partial @ +0.25% + BE, Full TP +0.60%, max hold 24h
  - Quick Swing Target: SL 0.60%, 50% Partial @ +0.42% (+0.70R) + BE, Full TP +1.20% (2.0R), max hold 48h
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATASETS_DIR
from src.zones.h4_sr_engine import calculate_atr, detect_swing_points
from src.zones.inverse_head_and_shoulders import IHSConfig, detect_inverse_head_and_shoulders


def detect_w_double_bottoms(df: pd.DataFrame, left: int = 4, right: int = 4) -> pd.DataFrame:
    """Strictly causal W-shaped Double Bottom detector (zero look-ahead)."""
    atr = calculate_atr(df, period=14).values.astype(float)
    swings = detect_swing_points(df, left=left, right=right)
    if swings.empty:
        return pd.DataFrame()
    sl = swings[swings["swing_type"] == "support"].sort_values("bar_idx").reset_index(drop=True)
    if len(sl) < 2:
        return pd.DataFrame()

    highs = df["high"].values.astype(float)
    lows = df["low"].values.astype(float)
    closes = df["close"].values.astype(float)
    n = len(df)

    sl_idx = sl["bar_idx"].values
    sl_px = sl["wick_extreme"].values
    sl_conf = sl["confirmed_idx"].values

    rows = []
    used_b2: set[int] = set()
    for k in range(1, len(sl)):
        b2_i, b2_p, b2_c = int(sl_idx[k]), float(sl_px[k]), int(sl_conf[k])
        if b2_i in used_b2 or b2_c >= n - 2:
            continue
        b1_i, b1_p = int(sl_idx[k - 1]), float(sl_px[k - 1])
        dist = b2_i - b1_i
        if dist < 8 or dist > 80:
            continue
        atr_ref = atr[b2_c]
        if not np.isfinite(atr_ref) or atr_ref <= 0:
            continue

        # Middle peak M between B1 and B2
        m_rel = int(np.argmax(highs[b1_i + 1 : b2_i]))
        m_i = b1_i + 1 + m_rel
        m_p = float(highs[m_i])
        floor_p = min(b1_p, b2_p)
        height = m_p - floor_p
        if height < 1.2 * atr_ref:
            continue
        # Bottoms roughly level (within 35% of W height)
        if abs(b1_p - b2_p) > 0.35 * height:
            continue

        # Wait AFTER B2 confirms (`b2_c`) for confirmed close above middle peak M
        brk_i = None
        for j in range(b2_c, min(n - 1, b2_c + 36)):
            if lows[j] < floor_p - 0.15 * atr_ref:
                break  # Floor broken -> W invalidated
            atr_j = atr[j] if np.isfinite(atr[j]) else atr_ref
            if closes[j] > m_p + 0.05 * atr_j:
                brk_i = j
                break
        if brk_i is None:
            continue
        used_b2.add(b2_i)
        rows.append({
            "b1_idx": b1_i, "b2_idx": b2_i, "b2_conf": b2_c,
            "neck_price": m_p, "floor_price": floor_p,
            "break_idx": brk_i, "atr_at_break": float(atr[brk_i]),
        })
    return pd.DataFrame(rows)


def sim_market(df: pd.DataFrame, sig: np.ndarray, sl_pct=0.40, tp_pct=0.60, part_pct=0.25, max_hold=24) -> pd.DataFrame:
    o, h, l, c = df["open"].values.astype(float), df["high"].values.astype(float), df["low"].values.astype(float), df["close"].values.astype(float)
    ts = df.index
    ho, slip, be_buf = 0.175, 0.15, 0.20
    rows = []
    i, n = 50, len(df) - 2
    while i < n:
        if not sig[i]:
            i += 1
            continue
        entry = o[i + 1] + ho + slip
        sd, pd_d, td = entry * (sl_pct / 100.0), entry * (part_pct / 100.0), entry * (tp_pct / 100.0)
        sl, tp, p_px = entry - sd, entry + td, entry + pd_d
        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        ej = min(n, i + 1 + max_hold)
        ep = None
        for j in range(i + 1, ej + 1):
            blo, bhi = l[j] - ho, h[j] - ho
            if blo <= cur_sl:
                ep = cur_sl - slip; ej = j; break
            if bhi >= tp:
                ep = tp; ej = j; break
            if not p_done and bhi >= p_px:
                real_r += 0.5 * (pd_d / sd); rem = 0.5; p_done = True; cur_sl = entry + be_buf
        if ep is None:
            ep = c[ej] - ho - slip
        rows.append({"year": int(ts[i].year), "r": real_r + rem * ((ep - entry) / sd), "hold_h": int(ej - (i + 1) + 1)})
        i = ej + 1
    return pd.DataFrame(rows)


def sim_retest(df: pd.DataFrame, sig: np.ndarray, level_px: np.ndarray, atr: np.ndarray, wait_bars=12, sl_pct=0.40, tp_pct=0.60, part_pct=0.25, max_hold=24) -> pd.DataFrame:
    """Strictly causal neckline/ceiling retest limit BUY (zero same-bar TP on fill bar)."""
    o, h, l, c = df["open"].values.astype(float), df["high"].values.astype(float), df["low"].values.astype(float), df["close"].values.astype(float)
    ts = df.index
    ho, slip, be_buf = 0.175, 0.15, 0.20
    rows = []
    i, n = 50, len(df) - 2
    while i < n:
        if not sig[i] or not np.isfinite(level_px[i]):
            i += 1
            continue
        lim_px = float(level_px[i]) + 0.10 * float(atr[i])
        # Only place a pullback limit if price is currently above the retest level
        if o[i + 1] <= lim_px:
            i += 1
            continue
        fill_j = None
        for k in range(i + 1, min(n, i + 1 + wait_bars)):
            if (l[k] + ho) <= lim_px:
                fill_j = k
                break
        if fill_j is None:
            i += 1
            continue

        entry = lim_px + 0.05
        sd, pd_d, td = entry * (sl_pct / 100.0), entry * (part_pct / 100.0), entry * (tp_pct / 100.0)
        sl, tp, p_px = entry - sd, entry + td, entry + pd_d
        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        ej = min(n, fill_j + max_hold)
        ep = None
        # Strict no-same-bar-TP on fill bar
        if (l[fill_j] - ho) <= cur_sl:
            ep = cur_sl - slip; ej = fill_j
        else:
            for j in range(fill_j + 1, ej + 1):
                blo, bhi = l[j] - ho, h[j] - ho
                if blo <= cur_sl:
                    ep = cur_sl - slip; ej = j; break
                if bhi >= tp:
                    ep = tp; ej = j; break
                if not p_done and bhi >= p_px:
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
    p_c = np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - p_c), np.abs(l - p_c)))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)

    c4 = df4["close"].astype(float)
    h4_bull_s = (c4.ewm(span=20, adjust=False).mean() > c4.ewm(span=50, adjust=False).mean()).astype(int)
    h4_bull_s.index = df4.index + pd.Timedelta(hours=4)
    h4_bull = h4_bull_s.reindex(df1.index, method="ffill").fillna(0).values > 0.5

    # 1. Inverse Head & Shoulders
    ihs_df = detect_inverse_head_and_shoulders(df1, IHSConfig(swing_left=4, swing_right=4, max_breakout_wait=48))
    m_ihs = np.zeros(len(df1), dtype=bool)
    lvl_ihs = np.full(len(df1), np.nan)
    for _, r in ihs_df.iterrows():
        bi = int(r["break_idx"])
        if 50 <= bi < len(df1) - 2:
            m_ihs[bi] = True
            lvl_ihs[bi] = float(r["neckline_at_break"])

    # 2. Bullish Box / Consolidation Breakout (18h tight box <= 2.5*ATR -> solid green breakout close above box high)
    box_hi = pd.Series(h).rolling(18).max().shift(1).values
    box_lo = pd.Series(l).rolling(18).min().shift(1).values
    tight_box = (box_hi - box_lo) <= 2.5 * atr
    solid_grn = (c > o) & ((body / rng) >= 0.55) & (((h - c) / rng) <= 0.25)
    m_box = tight_box & solid_grn & (c > box_hi + 0.10 * atr) & (o <= box_hi)
    m_box[:50] = False

    # 3. W-Shaped Double Bottom
    w_df = detect_w_double_bottoms(df1, left=4, right=4)
    m_w = np.zeros(len(df1), dtype=bool)
    lvl_w = np.full(len(df1), np.nan)
    for _, r in w_df.iterrows():
        bi = int(r["break_idx"])
        if 50 <= bi < len(df1) - 2:
            m_w[bi] = True
            lvl_w[bi] = float(r["neck_price"])

    for t_label, sl_p, tp_p, part_p, mh in [
        ("FAST SHORT TARGET (SL 0.40%, 50% @ +0.25%+BE, TP +0.60%, Max 24h)", 0.40, 0.60, 0.25, 24),
        ("QUICK SWING TARGET (SL 0.60%, 50% @ +0.42%+BE, TP +1.20%, Max 48h)", 0.60, 1.20, 0.42, 48),
    ]:
        print("\n" + "=" * 118)
        print(t_label)
        print("=" * 118)
        tests = [
            ("1A. Inverse H&S Breakout (Market)",                sim_market(df1, m_ihs, sl_p, tp_p, part_p, mh)),
            ("1B. Inverse H&S Breakout + H4 Bull (Market)",      sim_market(df1, m_ihs & h4_bull, sl_p, tp_p, part_p, mh)),
            ("1C. Inverse H&S + Neckline RETEST (12h Lim)",      sim_retest(df1, m_ihs, lvl_ihs, atr, 12, sl_p, tp_p, part_p, mh)),
            ("1D. Inverse H&S + Neckline RETEST + H4 Bull",      sim_retest(df1, m_ihs & h4_bull, lvl_ihs, atr, 12, sl_p, tp_p, part_p, mh)),
            ("2A. Tight Box Breakout (Market)",                  sim_market(df1, m_box, sl_p, tp_p, part_p, mh)),
            ("2B. Tight Box Breakout + H4 Bull (Market)",        sim_market(df1, m_box & h4_bull, sl_p, tp_p, part_p, mh)),
            ("2C. Tight Box Breakout + RETEST (6h Lim)",         sim_retest(df1, m_box, box_hi, atr, 6, sl_p, tp_p, part_p, mh)),
            ("2D. Tight Box Breakout + RETEST + H4 Bull",        sim_retest(df1, m_box & h4_bull, box_hi, atr, 6, sl_p, tp_p, part_p, mh)),
            ("3A. W-Shape Double Bottom Breakout (Market)",      sim_market(df1, m_w, sl_p, tp_p, part_p, mh)),
            ("3B. W-Shape Double Bottom + H4 Bull (Market)",     sim_market(df1, m_w & h4_bull, sl_p, tp_p, part_p, mh)),
            ("3C. W-Shape Double Bottom + Neckline RETEST",      sim_retest(df1, m_w, lvl_w, atr, 12, sl_p, tp_p, part_p, mh)),
            ("3D. W-Shape Double Bottom + RETEST + H4 Bull",     sim_retest(df1, m_w & h4_bull, lvl_w, atr, 12, sl_p, tp_p, part_p, mh)),
        ]
        for name, tdf in tests:
            print(f"  {name:46s} | 20-26: {fmt(tdf[tdf.year>=2020])} | 25-26: {fmt(tdf[tdf.year>=2025])}")


if __name__ == "__main__":
    main()
