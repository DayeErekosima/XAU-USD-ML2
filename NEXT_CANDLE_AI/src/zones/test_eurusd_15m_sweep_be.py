"""Strictly-Causal 2020-2026 Backtest: EUR/USD 15M Sweep Above 1H Swing High + 15M Bearish Engulfing -> Sell Below Low."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

EU_DIR = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR/eurusd-predictor/data")
COST_EU = 0.00012  # 1.2 pips round-trip


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df15 = pd.read_pickle(EU_DIR / "eurusd_15min.pkl")
    df1 = pd.read_pickle(EU_DIR / "eurusd_1h.pkl")
    df4 = pd.read_pickle(EU_DIR / "eurusd_4h.pkl")
    for df in (df15, df1, df4):
        df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    df15 = df15[df15.index >= "2019-10-01"].sort_index()
    df1 = df1[df1.index >= "2019-06-01"].sort_index()
    df4 = df4[df4.index >= "2019-01-01"].sort_index()
    return df15, df1, df4


def build_h4_bear_15m(df15: pd.DataFrame, df4: pd.DataFrame) -> np.ndarray:
    c4 = df4["close"].astype(float)
    bear4 = (c4.ewm(span=20, adjust=False).mean() < c4.ewm(span=50, adjust=False).mean()).astype(float).shift(1)
    return bear4.reindex(df15.index, method="ffill").fillna(0.0).values > 0.5


def build_causal_1h_swing_highs(df1: pd.DataFrame, left: int = 4, right: int = 4) -> list[tuple[pd.Timestamp, float]]:
    """Return list of (confirmed_time_utc, swing_high_price) strictly causal."""
    h = df1["high"].values.astype(float)
    ts = df1.index
    out: list[tuple[pd.Timestamp, float]] = []
    for s in range(left, len(df1) - right):
        hv = h[s]
        if hv >= np.max(h[s - left : s]) and hv > np.max(h[s + 1 : s + right + 1]):
            # Confirmed only after bar (s + right) closes -> available at ts[s + right] + 1h
            out.append((ts[s + right] + pd.Timedelta(hours=1), float(hv)))
    return out


def sim_15m_sell_stop(
    df15: pd.DataFrame,
    sig_mask: np.ndarray,
    start_year: int,
    sl_pct: float = 0.0020,
    tp1_r: float = 0.70,
    tp2_r: float = 2.00,
    max_hold_bars: int = 192,  # 48h in 15m bars
) -> dict:
    o = df15["open"].values.astype(float)
    h = df15["high"].values.astype(float)
    l = df15["low"].values.astype(float)
    c = df15["close"].values.astype(float)
    ts = df15.index
    n = len(df15)

    trades = []
    busy = -1
    for i in range(n - 5):
        if i <= busy or not sig_mask[i] or ts[i].year < start_year:
            continue
        # Condition 4: SELL stop below the engulfing candle's low within next 4 15m bars (1 hour)
        trig = l[i] - 0.00001
        inv = h[i]
        fill_idx = None
        for k in range(i + 1, min(n - 1, i + 5)):
            if h[k] > inv:
                break  # invalidated before breaking low
            if l[k] <= trig:
                fill_idx = k
                break
        if fill_idx is None:
            continue

        ent = min(o[fill_idx], trig)
        sd = ent * sl_pct
        sl = ent + sd
        tp1 = ent - tp1_r * sd
        tp2 = ent - tp2_r * sd
        cr = COST_EU / sd

        half = False
        csl = sl
        exi = min(n - 1, fill_idx + max_hold_bars)
        pr = 0.0
        for j in range(fill_idx, exi + 1):
            if h[j] >= csl:
                pr = (0.5 * tp1_r if half else -1.0) - cr
                exi = j
                break
            if not half and l[j] <= tp1:
                half = True
                csl = ent
            if l[j] <= tp2:
                pr = 0.5 * tp1_r + 0.5 * tp2_r - cr
                exi = j
                break
        else:
            rr = (ent - c[exi]) / sd
            pr = (0.5 * tp1_r + 0.5 * rr if half else rr) - cr

        trades.append(pr)
        busy = exi

    arr = np.array(trades, dtype=float)
    if len(arr) == 0:
        return dict(n=0, wr=0.0, pf=0.0, net=0.0, dd=0.0)
    w, lo = arr[arr > 0], arr[arr <= 0]
    pf = float(w.sum()) / float(abs(lo.sum())) if len(lo) else 99.0
    eq = np.cumsum(arr)
    dd = float(np.max(np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:] - eq))
    return dict(n=len(arr), wr=len(w) / len(arr) * 100.0, pf=pf, net=float(arr.sum()), dd=dd)


def main() -> None:
    df15, df1, df4 = load_data()
    print(f"Loaded EUR/USD 15m: {df15.index[0]} -> {df15.index[-1]} ({len(df15)} bars)")

    o = df15["open"].values.astype(float)
    h = df15["high"].values.astype(float)
    l = df15["low"].values.astype(float)
    c = df15["close"].values.astype(float)
    po, pc, ph = np.roll(o, 1), np.roll(c, 1), np.roll(h, 1)
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    ts15 = df15.index
    n = len(df15)

    h4_bear = build_h4_bear_15m(df15, df4)
    lon_ny = (ts15.hour >= 7) & (ts15.hour <= 16)

    # 15m Bearish Engulfing (raw & solid)
    be_raw = (pc > po) & (c < o) & (o >= pc - 0.00003) & (c <= po)
    be_solid = be_raw & ((body / rng) >= 0.55) & (((c - l) / rng) <= 0.25)

    # Strictly causal 1H swing highs
    sh1h = build_causal_1h_swing_highs(df1, left=4, right=4)

    swept_raw = np.zeros(n, dtype=bool)
    swept_solid = np.zeros(n, dtype=bool)
    active_highs: list[tuple[pd.Timestamp, float]] = []
    sh_ptr = 0
    sh_len = len(sh1h)

    for i in range(2, n):
        t_now = ts15[i]
        while sh_ptr < sh_len and sh1h[sh_ptr][0] <= t_now:
            active_highs.append(sh1h[sh_ptr])
            sh_ptr += 1
        # Keep only swing highs from the last 72 hours
        cutoff = t_now - pd.Timedelta(hours=72)
        if active_highs and active_highs[0][0] < cutoff:
            active_highs = [x for x in active_highs if x[0] >= cutoff]

        if not be_raw[i] or not active_highs:
            continue

        # Did current or previous 15m bar sweep above a prior 1H swing high and close back below it?
        hi_pair = max(h[i], ph[i])
        hit = False
        for _, spx in reversed(active_highs):
            if hi_pair > spx + 0.00003 and c[i] < spx:
                hit = True
                break
        if hit:
            swept_raw[i] = True
            if be_solid[i]:
                swept_solid[i] = True

    variants = [
        ("1. 15m Sweep 1H High + Raw BE (All)", swept_raw),
        ("2. 15m Sweep 1H High + Raw BE (+4H Bear)", swept_raw & h4_bear),
        ("3. 15m Sweep 1H High + Solid BE (All)", swept_solid),
        ("4. 15m Sweep 1H High + Solid BE (+4H Bear)", swept_solid & h4_bear),
        ("5. 15m Sweep 1H High + Solid BE (+4H Bear + Lon/NY)", swept_solid & h4_bear & lon_ny),
    ]

    for lbl_ex, slp, tp2r in [
        ("0.20% SL / +0.70R BE / 2.0R TP / 48h", 0.0020, 2.00),
        ("0.25% SL / +0.70R BE / 2.5R TP / 72h", 0.0025, 2.50),
    ]:
        print(f"\n=== EUR/USD 15M Sweep-1H-High + BE -> Sell Below Low ({lbl_ex}) ===")
        print("%-52s | %-40s | %-30s | Verdict" % ("Variant", "2020-2026 (7Y)", "2025-2026 (2Y)"))
        print("-" * 136)
        for name, mask in variants:
            r7 = sim_15m_sell_stop(df15, mask, 2020, sl_pct=slp, tp2_r=tp2r)
            r2 = sim_15m_sell_stop(df15, mask, 2025, sl_pct=slp, tp2_r=tp2r)
            p7 = r7["n"] >= 15 and r7["wr"] >= 60.0 and r7["pf"] > 1.05
            p2 = r2["n"] >= 5 and r2["wr"] >= 60.0 and r2["pf"] > 1.05
            v = "PASS BOTH" if (p7 and p2) else ("PASS 7Y" if p7 else ("PASS 2Y" if p2 else "FAIL"))
            s7 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR | DD %4.1fR" % (r7["n"], r7["wr"], r7["pf"], r7["net"], r7["dd"])
            s2 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR" % (r2["n"], r2["wr"], r2["pf"], r2["net"])
            print("%-52s | %-40s | %-30s | %s" % (name, s7, s2, v))


if __name__ == "__main__":
    main()
