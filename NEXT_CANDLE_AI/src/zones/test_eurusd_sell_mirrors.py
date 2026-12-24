"""Strictly-Causal 2020-2026 Backtest: Bearish Mirrors of Proven EUR/USD BUY Rules + PDH Sweep.

Tests 5 structural EUR/USD SELL rules (exact mirrors of the winning EUR/USD BUY rules):
  1. EU_SELL_1_EOT_HS:   >=2 prior Higher Highs + 1H Head & Shoulders breakdown
  2. EU_SELL_2_SWEEP_RED: >=2 prior Higher Highs + 6L/6R buy-side sweep + red close
  3. EU_SELL_3_4PILLAR:  4-Pillar Bearish SMC (Buy-side/PDH sweep + Bearish BOS/LH + Displacement + 4H Res/FVG)
  4. EU_SELL_4_24H_BE50: 24h High Sweep + Solid 1H Bearish Engulfing + 50% Pullback Limit (4h GTD)
  5. EU_SELL_5_PDH_SWEEP: Previous-Day-High (PDH) Sweep & Red Close Back Below PDH

Exit: Exact EUR/USD proven exit (0.25% SL / 50% @ +0.70R + BE / 2.5R TP / 72h cap, 1.2 pip cost).
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR/NEXT_CANDLE_AI")
sys.path.insert(0, str(ROOT))
from src.zones.h4_sr_engine import ZoneConfig, detect_h4_zones_at
from src.zones.head_and_shoulders import HSConfig, detect_head_and_shoulders

EU_DIR = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR/eurusd-predictor/data")
COST_EU = 0.00012  # 1.2 pips round-trip


def load_eu() -> tuple[pd.DataFrame, pd.DataFrame]:
    df1 = pd.read_pickle(EU_DIR / "eurusd_1h.pkl")
    df4 = pd.read_pickle(EU_DIR / "eurusd_4h.pkl")
    for df in (df1, df4):
        df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    return df1[df1.index >= "2019-06-01"].sort_index(), df4[df4.index >= "2019-01-01"].sort_index()


def atr14(df: pd.DataFrame) -> np.ndarray:
    h, l, c = df["high"].values.astype(float), df["low"].values.astype(float), df["close"].values.astype(float)
    pc = np.roll(c, 1); pc[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values


def build_h4_bear(df1: pd.DataFrame, df4: pd.DataFrame) -> np.ndarray:
    c4 = df4["close"].astype(float)
    bear4 = (c4.ewm(span=20, adjust=False).mean() < c4.ewm(span=50, adjust=False).mean()).astype(float).shift(1)
    return bear4.reindex(df1.index, method="ffill").fillna(0.0).values > 0.5


def build_buyside_sweep(h: np.ndarray, c: np.ndarray, atr: np.ndarray, uw: np.ndarray, rng: np.ndarray, left: int, right: int) -> np.ndarray:
    n = len(h)
    out = np.zeros(n, dtype=bool)
    known_h: list[tuple[int, float]] = []
    for i in range(left + right + 1, n):
        s = i - right
        hv = h[s]
        if hv >= np.max(h[s - left : s]) and hv > np.max(h[s + 1 : s + right + 1]):
            known_h.append((s, float(hv)))
            if len(known_h) > 30:
                known_h = known_h[-30:]
        a = atr[i]
        if not np.isfinite(a) or a <= 0 or (uw[i] / rng[i]) < 0.40:
            continue
        for si, spx in reversed(known_h):
            if (i - si) > 96:
                break
            if h[i] > spx + 0.05 * a and c[i] < spx:
                out[i] = True
                break
    return out


def build_bear_bos(h: np.ndarray, l: np.ndarray, c: np.ndarray, o: np.ndarray, atr: np.ndarray, body: np.ndarray, rng: np.ndarray, med_b: np.ndarray) -> np.ndarray:
    n = len(l)
    out = np.zeros(n, dtype=bool)
    known_l: list[tuple[int, float]] = []
    for i in range(10, n):
        s = i - 4
        lv = l[s]
        if lv <= np.min(l[s - 4 : s]) and lv < np.min(l[s + 1 : s + 5]):
            known_l.append((s, float(lv)))
            if len(known_l) > 20:
                known_l = known_l[-20:]
        if not known_l or not np.isfinite(med_b[i]):
            continue
        si, spx = known_l[-1]
        if (i - si) <= 60 and c[i] < spx and c[i - 1] >= spx and c[i] < o[i] and body[i] >= med_b[i] and (body[i] / rng[i]) >= 0.55 and ((c[i] - l[i]) / rng[i]) <= 0.25:
            out[i] = True
    return out


def sim_short(df1: pd.DataFrame, mask: np.ndarray, start_year: int, limit_pb: float = 0.0, sl_p: float = 0.0025, tp1_r: float = 0.70, tp2_r: float = 2.50, mh: int = 72) -> dict:
    o, h, l, c = df1["open"].values, df1["high"].values, df1["low"].values, df1["close"].values
    ts = df1.index
    n = len(df1)
    trades = []
    busy = -1
    for i in range(n - 2):
        if i <= busy or not mask[i] or ts[i].year < start_year:
            continue
        if limit_pb > 0:
            lim = c[i] + limit_pb * (o[i] - c[i])
            fidx = None
            for k in range(i + 1, min(n - 1, i + 5)):
                if h[k] >= lim:
                    fidx = k
                    break
            if fidx is None:
                continue
            eidx, ent = fidx, lim
        else:
            eidx, ent = i + 1, o[i + 1]
        sd = ent * sl_p
        sl, tp1, tp2, cr = ent + sd, ent - tp1_r * sd, ent - tp2_r * sd, COST_EU / sd
        half, csl, exi, pr = False, sl, min(n - 1, eidx + mh), 0.0
        for j in range(eidx, exi + 1):
            if h[j] >= csl:
                pr = (0.5 * tp1_r if half else -1.0) - cr; exi = j; break
            if not half and l[j] <= tp1:
                half, csl = True, ent
            if l[j] <= tp2:
                pr = 0.5 * tp1_r + 0.5 * tp2_r - cr; exi = j; break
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
    df1, df4 = load_eu()
    o, h, l, c = df1["open"].values, df1["high"].values, df1["low"].values, df1["close"].values
    po, ph, pc = np.roll(o, 1), np.roll(h, 1), np.roll(c, 1)
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    uw = h - np.maximum(o, c)
    atr = atr14(df1)
    med_b = pd.Series(body).rolling(20).median().shift(1).values
    hi24 = pd.Series(h).rolling(24).max().shift(1).values
    h4_bear = build_h4_bear(df1, df4)
    ts = df1.index
    n = len(df1)

    # Prior >=2 Higher Highs (mirror of in_ll2)
    in_hh2 = np.zeros(n, dtype=bool)
    sh6: list[float] = []
    for i in range(13, n):
        s = i - 6
        hv = h[s]
        if hv >= np.max(h[s - 6 : s]) and hv > np.max(h[s + 1 : s + 7]):
            sh6.append(float(hv))
            if len(sh6) > 10:
                sh6 = sh6[-10:]
        if len(sh6) >= 3 and sh6[-1] > sh6[-2] > sh6[-3]:
            in_hh2[i] = True

    # 1. EU_SELL_1_EOT_HS (>=2 HH + 1H Head & Shoulders)
    m_s1 = np.zeros(n, dtype=bool)
    hs_df = detect_head_and_shoulders(df1 * 1000.0, HSConfig(4, 4))
    if not hs_df.empty:
        for bi in hs_df["break_idx"].astype(int).values:
            if 0 <= bi < n and in_hh2[bi]:
                m_s1[bi] = True

    # 2. EU_SELL_2_SWEEP_RED (>=2 HH + 6L/6R Buy-Side Sweep + Red Close)
    sw6 = build_buyside_sweep(h, c, atr, uw, rng, 6, 6)
    m_s2 = sw6 & in_hh2 & (c < o)

    # 3. EU_SELL_3_4PILLAR (Buy-Side/PDH Sweep + Bearish BOS/LH + Displacement + Bearish FVG)
    sw4 = build_buyside_sweep(h, c, atr, uw, rng, 4, 4)
    daily_hi = df1["high"].resample("1D").max().shift(1)
    pdh = daily_hi.reindex(ts.floor("1D")).values
    pdh_rec = np.isfinite(pdh) & (h > pdh + 0.05 * atr) & (c < pdh) & ((uw / rng) >= 0.40)
    bos_bear = build_bear_bos(h, l, c, o, atr, body, rng, med_b)
    disp_bear = (c < o) & np.isfinite(med_b) & (body >= 1.2 * med_b) & ((body / rng) >= 0.60) & (((c - l) / rng) <= 0.25)

    m_s3 = np.zeros(n, dtype=bool)
    for i in range(30, n):
        if not disp_bear[i] or not bos_bear[i]:
            continue
        if not np.any((sw4 | pdh_rec)[max(0, i - 5) : i + 1]):
            continue
        # Check recent 24h unmitigated bearish FVG
        loc_ok = False
        for ci in range(max(2, i - 24), i):
            if l[ci - 2] > h[ci] and (l[ci - 2] - h[ci]) >= 0.15 * atr[ci]:
                fhi, flo = float(l[ci - 2]), float(h[ci])
                if not np.any(c[ci + 1 : i] > fhi) and h[i] >= flo and c[i] <= fhi:
                    loc_ok = True
                    break
        if loc_ok:
            m_s3[i] = True

    # 4. EU_SELL_4_24H_BE50 (24h High Sweep + Solid 1H Bearish Engulfing + 50% Pullback Limit)
    solid_be = (pc > po) & (c < o) & (o >= pc - 0.00005) & (c <= po) & ((body / rng) >= 0.60) & (((c - l) / rng) <= 0.25)
    m_s4 = solid_be & np.isfinite(hi24) & (np.maximum(h, ph) > hi24) & (c < hi24)

    # 5. EU_SELL_5_PDH_SWEEP (Previous-Day-High Sweep + Red Close Back Below PDH)
    m_s5 = pdh_rec & (c < o)

    tests = [
        ("S1: EOT Head & Shoulders (All)", m_s1, 0.0),
        ("S2: >=2 HH + 6L/6R Sweep + Red (All)", m_s2, 0.0),
        ("S2: >=2 HH + 6L/6R Sweep + Red (+4H Bear)", m_s2 & h4_bear, 0.0),
        ("S3: 4-Pillar Bearish SMC (All)", m_s3, 0.0),
        ("S4: 24h High Sweep + Solid BE (50% Limit, All)", m_s4, 0.50),
        ("S4: 24h High Sweep + Solid BE (50% Limit, +4H Bear)", m_s4 & h4_bear, 0.50),
        ("S4: 24h High Sweep + Solid BE (Market, All)", m_s4, 0.0),
        ("S5: PDH Sweep + Red Close (All)", m_s5, 0.0),
        ("S5: PDH Sweep + Red Close (+4H Bear)", m_s5 & h4_bear, 0.0),
        ("S5: PDH Sweep + Red Close (50% Limit, +4H Bear)", m_s5 & h4_bear, 0.50),
    ]

    print("\n=== EUR/USD Structural SELL Mirrors (0.25% SL / +0.70R BE / 2.5R TP / 72h) ===")
    print("%-52s | %-40s | %-30s | Verdict" % ("Rule", "2020-2026 (7Y)", "2025-2026 (2Y)"))
    print("-" * 136)
    for label, mask, pb in tests:
        r7 = sim_short(df1, mask, 2020, limit_pb=pb)
        r2 = sim_short(df1, mask, 2025, limit_pb=pb)
        p7 = r7["n"] >= 15 and r7["wr"] >= 60.0 and r7["pf"] > 1.05
        p2 = r2["n"] >= 5 and r2["wr"] >= 60.0 and r2["pf"] > 1.05
        v = "PASS BOTH" if (p7 and p2) else ("PASS 7Y" if p7 else ("PASS 2Y" if p2 else "FAIL"))
        s7 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR | DD %4.1fR" % (r7["n"], r7["wr"], r7["pf"], r7["net"], r7["dd"])
        s2 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR" % (r2["n"], r2["wr"], r2["pf"], r2["net"])
        print("%-52s | %-40s | %-30s | %s" % (label, s7, s2, v))


if __name__ == "__main__":
    main()
