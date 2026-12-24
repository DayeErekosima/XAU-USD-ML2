"""Step 1 (Gold BUY — One Rule at a Time): Really Big Bullish Engulfings + Short Targeted Moves.

Strictly causal, zero ML, realistic Gold friction ($0.35 spread + $0.15/side slip).
Tests on 16 years (2010-2026) AND 2025-2026 of XAU/USD 1H:
  1. Different "Really Big" Bullish Engulfing definitions:
     - Body >= 1.5x, 2.0x, 2.5x, 3.0x median body of last 20 candles (and >= 1.2x/1.5x/2.0x ATR)
     - Solid green (body/range >= 60%, close in top 25% of candle)
     - Optional: At Active 4H Zone OR H4 Bull Trend (EMA20 > EMA50) — tested cleanly alongside standalone!
  2. Forward excursion distribution (3h, 6h, 12h, 24h):
     - How much Gold moves UP 80% of the time (P20), median UP (P50), avg UP vs avg DOWN
  3. Short-target trade simulation (no 5-day holds! Max hold 12h or 24h):
     - Quick scalp/intraday targets:
       * Tight 1:1  (SL 0.30%, TP 0.30%, max hold 12h)
       * Quick 1.2R (SL 0.35%, TP 0.42%, max hold 12h)
       * Fast Partial+BE (SL 0.40%, 50% Partial @ +0.25% + BE, Full TP +0.60%, max hold 24h)
       * High-WR Scalp (SL 0.50%, TP 0.35%, max hold 24h)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATASETS_DIR


def sim_short_buy(
    df1: pd.DataFrame,
    sig: np.ndarray,
    *,
    sl_pct: float,
    tp_pct: float,
    partial_pct: float | None = None,
    max_hold: int = 12,
    ho: float = 0.175,
    slip: float = 0.15,
    be_buf: float = 0.20,
) -> pd.DataFrame:
    o = df1["open"].values.astype(float)
    h = df1["high"].values.astype(float)
    l = df1["low"].values.astype(float)
    c = df1["close"].values.astype(float)
    ts = df1.index

    rows = []
    i, n = 50, len(df1) - 2
    while i < n:
        if not sig[i]:
            i += 1
            continue
        entry = o[i + 1] + ho + slip
        sd = entry * (sl_pct / 100.0)
        td = entry * (tp_pct / 100.0)
        sl = entry - sd
        tp = entry + td
        p_px = (entry + entry * (partial_pct / 100.0)) if partial_pct is not None else None

        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        ej = min(n, i + 1 + max_hold)
        ep = None
        for j in range(i + 1, ej + 1):
            bid_lo = l[j] - ho
            bid_hi = h[j] - ho
            if bid_lo <= cur_sl:
                ep = cur_sl - slip
                ej = j
                break
            if bid_hi >= tp:
                ep = tp
                ej = j
                break
            if p_px is not None and not p_done and bid_hi >= p_px:
                real_r += 0.5 * ((p_px - entry) / sd)
                rem = 0.5
                p_done = True
                cur_sl = entry + be_buf
        if ep is None:
            ep = c[ej] - ho - slip

        r_val = real_r + rem * ((ep - entry) / sd)
        rows.append({"year": int(ts[i].year), "r": r_val, "hold_h": int(ej - (i + 1) + 1)})
        i = ej + 1
    return pd.DataFrame(rows)


def fmt(g: pd.DataFrame) -> str:
    if g.empty:
        return "n=   0"
    wr = (g["r"] > 0).mean() * 100.0
    gp = g[g["r"] > 0]["r"].sum()
    gl = -g[g["r"] <= 0]["r"].sum()
    pf = gp / gl if gl > 0 else 99.0
    eq = g["r"].cumsum().values
    dd = float(np.max(np.maximum.accumulate(np.insert(eq, 0, 0.0)) - np.insert(eq, 0, 0.0)))
    tag = " [PASS >=60%]" if wr >= 60.0 and pf >= 1.10 else ""
    return f"n={len(g):4d} WR={wr:5.1f}% PF={pf:4.2f} Net={g['r'].sum():+7.1f}R DD={dd:5.1f}R Hold={g['hold_h'].mean():4.1f}h{tag}"


def main() -> None:
    raw = DATASETS_DIR.parent / "raw"
    df1 = pd.read_pickle(raw / "xauusd_1h.pkl").sort_index()
    df4 = pd.read_pickle(raw / "xauusd_4h.pkl").sort_index()
    df1 = df1[df1.index >= "2010-01-01"].copy()

    o = df1["open"].values.astype(float)
    h = df1["high"].values.astype(float)
    l = df1["low"].values.astype(float)
    c = df1["close"].values.astype(float)
    p_o, p_c = np.roll(o, 1), np.roll(c, 1)

    tr = np.maximum(h - l, np.maximum(np.abs(h - p_c), np.abs(l - p_c)))
    atr1 = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    med_body20 = pd.Series(body).rolling(20).median().shift(1).values

    # Causal H4 bull trend
    c4 = df4["close"].astype(float)
    h4_bull_s = (c4.ewm(span=20, adjust=False).mean() > c4.ewm(span=50, adjust=False).mean()).astype(int)
    h4_bull_s.index = df4.index + pd.Timedelta(hours=4)
    h4_bull = h4_bull_s.reindex(df1.index, method="ffill").fillna(0).values > 0.5

    # Core Bullish Engulfing: red prev -> green cur swallowing body, solid green (>=60% body, close top 25%)
    base_be = (p_c < p_o) & (c > o) & (o <= p_c + 0.15) & (c >= p_o)
    solid_be = base_be & ((body / rng) >= 0.60) & (((h - c) / rng) <= 0.25)
    solid_be[:50] = False

    big_15x = solid_be & (body >= 1.5 * med_body20) & (body >= 1.0 * atr1)
    big_20x = solid_be & (body >= 2.0 * med_body20) & (body >= 1.2 * atr1)
    big_25x = solid_be & (body >= 2.5 * med_body20) & (body >= 1.5 * atr1)
    big_30x = solid_be & (body >= 3.0 * med_body20) & (body >= 1.8 * atr1)

    # 1. Measure how far Gold actually moves UP after a "Really Big" Bullish Engulfing (2.0x)
    print("=" * 105)
    print("HOW FAR GOLD MOVES AFTER A REALLY BIG 1H BULLISH ENGULFING (>=2.0x Med Body & >=1.2x ATR, Solid Green)")
    print("=" * 105)
    idxs = np.where(big_20x)[0]
    idxs = idxs[idxs < len(df1) - 26]
    print(f"Total occurrences (2010-2026): {len(idxs):,}")
    for hrs in (3, 6, 12, 24):
        ups, dns = [], []
        for idx in idxs:
            ent = o[idx + 1]
            max_up = (np.max(h[idx + 1 : idx + 1 + hrs]) - ent) / ent * 100.0
            max_dn = (ent - np.min(l[idx + 1 : idx + 1 + hrs])) / ent * 100.0
            ups.append(max(0.0, max_up))
            dns.append(max(0.0, max_dn))
        ups_a, dns_a = np.array(ups), np.array(dns)
        print(
            f"  Next {hrs:2d}h | UP 80% of time (P20) = +{np.percentile(ups_a, 20):.3f}% | "
            f"Median UP = +{np.median(ups_a):.3f}% | Avg UP = +{ups_a.mean():.3f}% vs Avg DOWN = -{dns_a.mean():.3f}%"
        )

    # 2. Test different sizes x different short-target setups
    sizes = [
        ("A. Normal Solid Bullish Engulfing (baseline)",             solid_be),
        ("B. Big Bullish Engulfing (>=1.5x body, >=1.0x ATR)",       big_15x),
        ("C. Really Big Bullish Engulfing (>=2.0x body, >=1.2x ATR)", big_20x),
        ("D. Huge Bullish Engulfing (>=2.5x body, >=1.5x ATR)",      big_25x),
        ("E. Monster Bullish Engulfing (>=3.0x body, >=1.8x ATR)",   big_30x),
        ("F. Really Big (>=2.0x) + H4 Bull Trend (EMA20 > EMA50)",   big_20x & h4_bull),
        ("G. Huge (>=2.5x) + H4 Bull Trend (EMA20 > EMA50)",         big_25x & h4_bull),
    ]

    targets = [
        ("Target 1: Quick 1:1 Scalp (SL 0.30%, TP 0.30%, max 12h)",                  0.30, 0.30, None, 12),
        ("Target 2: Fast Partial+BE (SL 0.40%, 50% @ +0.25%+BE, TP 0.60%, max 24h)", 0.40, 0.60, 0.25, 24),
        ("Target 3: Short Swing (SL 0.45%, 50% @ +0.30%+BE, TP 0.90%, max 24h)",     0.45, 0.90, 0.30, 24),
    ]

    for t_name, sl_p, tp_p, part_p, mh in targets:
        print("\n" + "=" * 105)
        print(t_name)
        print("=" * 105)
        for s_name, mask in sizes:
            tdf = sim_short_buy(df1, mask, sl_pct=sl_p, tp_pct=tp_p, partial_pct=part_p, max_hold=mh)
            g25 = tdf[tdf["year"] >= 2025]
            print(f"  {s_name}")
            print(f"    2025-2026 : {fmt(g25)}")
            print(f"    ALL 16Y   : {fmt(tdf)}")


if __name__ == "__main__":
    main()
