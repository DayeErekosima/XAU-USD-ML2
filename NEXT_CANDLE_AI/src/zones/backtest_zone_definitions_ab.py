"""Strictly-Causal 2020-2026 A/B Backtest: Current 3-Swing 4H Zones vs 2-Swing / 4L-4R / Polarity-Flip Zones.

Compares 4 zone definitions on:
  1. Gold SELL (Master BE + #15 Body + #12 First-Touch @ Active 4H Zones, Late-NY blocked)
  2. EUR/USD SELL (#12 First-Touch + #15 Body Rejection @ Active 4H Resistance + 4H Bear)
  3. EUR/USD SELL (Setup D / Rule 3B @ Active 4H Zones)
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR/NEXT_CANDLE_AI")
sys.path.insert(0, str(ROOT))
from src.zones.h4_sr_engine import ZoneConfig, detect_h4_zones_at

RAW_DIR = ROOT / "data" / "raw"
EU_DIR = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR/eurusd-predictor/data")


def load_pair(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    if name == "XAU_USD":
        df1 = pd.read_pickle(RAW_DIR / "xauusd_1h.pkl")
        df4 = pd.read_pickle(RAW_DIR / "xauusd_4h.pkl")
    else:
        df1 = pd.read_pickle(EU_DIR / "eurusd_1h.pkl")
        df4 = pd.read_pickle(EU_DIR / "eurusd_4h.pkl")
    for df in (df1, df4):
        df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    df1 = df1[df1.index >= "2019-06-01"].sort_index()
    df4 = df4[df4.index >= "2019-01-01"].sort_index()
    return df1, df4


def atr14(df: pd.DataFrame) -> np.ndarray:
    h, l, c = df["high"].values.astype(float), df["low"].values.astype(float), df["close"].values.astype(float)
    pc = np.roll(c, 1); pc[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values


def build_h4_bear(df1: pd.DataFrame, df4: pd.DataFrame) -> np.ndarray:
    c4 = df4["close"].astype(float)
    bear4 = (c4.ewm(span=20, adjust=False).mean() < c4.ewm(span=50, adjust=False).mean()).astype(float).shift(1)
    return bear4.reindex(df1.index, method="ffill").fillna(0.0).values > 0.5


def extract_zones_with_flip(zdf: pd.DataFrame, current_close: float, allow_flip: bool) -> list[dict]:
    """Return active zones, optionally flipping broken support -> resistance (when price < zone_low)
    and broken resistance -> support (when price > zone_high)."""
    if zdf is None or zdf.empty:
        return []
    out: list[dict] = []
    for _, z in zdf.iterrows():
        st = str(z["status"])
        zt = str(z["zone_type"])
        zlo, zhi = float(z["zone_low"]), float(z["zone_high"])
        fdet = str(z["first_detected"])
        if st == "active":
            out.append({"type": zt, "low": zlo, "high": zhi, "fdet": fdet, "flipped": False})
        elif allow_flip and st == "broken":
            if zt == "support" and current_close < zlo:
                out.append({"type": "resistance", "low": zlo, "high": zhi, "fdet": fdet + "_flip", "flipped": True})
            elif zt == "resistance" and current_close > zhi:
                out.append({"type": "support", "low": zlo, "high": zhi, "fdet": fdet + "_flip", "flipped": True})
    return out


def sim_short(df1: pd.DataFrame, mask: np.ndarray, start_year: int, sl_p: float, cost_px: float, tp1_r: float = 0.70, tp2_r: float = 2.50, mh: int = 72) -> dict:
    o, h, l, c = df1["open"].values, df1["high"].values, df1["low"].values, df1["close"].values
    ts = df1.index
    n = len(df1)
    trades = []
    busy = -1
    for i in range(n - 2):
        if i <= busy or not mask[i] or ts[i].year < start_year:
            continue
        eidx, ent = i + 1, o[i + 1]
        sd = ent * sl_p
        sl, tp1, tp2, cr = ent + sd, ent - tp1_r * sd, ent - tp2_r * sd, cost_px / sd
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


def run_gold_ab(df1: pd.DataFrame, df4: pd.DataFrame, configs: list[tuple[str, ZoneConfig, bool]]) -> None:
    o, h, l, c = df1["open"].values, df1["high"].values, df1["low"].values, df1["close"].values
    po, pc = np.roll(o, 1), np.roll(c, 1)
    rng = np.maximum(h - l, 1e-6); body = np.abs(c - o)
    ts = df1.index
    t4 = df4.index
    n = len(df1)
    entry_hr = (ts + pd.Timedelta(hours=1)).hour
    no_ny = ~((entry_hr >= 17) & (entry_hr <= 23))
    be = (pc > po) & (c < o) & (o >= pc - 0.15) & (c <= po)
    solid_red = (c < o) & ((body / rng) >= 0.55) & (((c - l) / rng) <= 0.25)

    print("\n=== GOLD (XAU/USD) SELL Zone Signals (#12 + #15 + Master BE @ 4H Zones, No Late-NY) ===")
    print("%-38s | %-40s | %-30s" % ("Zone Definition", "2020-2026 (7Y)", "2025-2026 (2Y)"))
    print("-" * 116)

    for label, cfg, allow_flip in configs:
        mask = np.zeros(n, dtype=bool)
        z_list: list[dict] = []
        atr4 = np.nan
        last4 = -1
        touched: set[tuple[str, float]] = set()
        for i in range(60, n):
            p4 = int(t4.searchsorted(ts[i], side="right")) - 1
            if p4 < 50:
                continue
            if p4 != last4:
                zdf, _, win = detect_h4_zones_at(df4, as_of_idx=p4, cfg=cfg)
                atr4 = float(win["atr_14"].iloc[-1])
                z_list = extract_zones_with_flip(zdf, float(df4["close"].iloc[p4]), allow_flip)
                last4 = p4
            if not z_list or not np.isfinite(atr4):
                continue
            tol = 0.20 * atr4
            fired = False
            for z in z_list:
                zlo, zhi = z["low"], z["high"]
                if be[i] and h[i] >= zlo - tol and l[i] <= zhi + tol:
                    fired = True
                if z["type"] == "resistance" and h[i] >= zlo and l[i] <= zhi:
                    zk = (z["fdet"], round(zlo, 0))
                    is_first = zk not in touched
                    touched.add(zk)
                    if is_first and c[i] < o[i] and c[i] < zhi:
                        fired = True
                    if o[i] >= zlo and c[i] < zlo and solid_red[i]:
                        fired = True
            if fired and no_ny[i]:
                mask[i] = True
        r7 = sim_short(df1, mask, 2020, sl_p=0.0060, cost_px=0.30)
        r2 = sim_short(df1, mask, 2025, sl_p=0.0060, cost_px=0.30)
        s7 = "%3d | %5.1f%% | PF %4.2f | %+6.1fR | DD %4.1fR" % (r7["n"], r7["wr"], r7["pf"], r7["net"], r7["dd"])
        s2 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR" % (r2["n"], r2["wr"], r2["pf"], r2["net"])
        print("%-38s | %-40s | %-30s" % (label, s7, s2))


def run_eurusd_ab(df1: pd.DataFrame, df4: pd.DataFrame, configs: list[tuple[str, ZoneConfig, bool]]) -> None:
    o, h, l, c = df1["open"].values, df1["high"].values, df1["low"].values, df1["close"].values
    rng = np.maximum(h - l, 1e-6); body = np.abs(c - o)
    h4_bear = build_h4_bear(df1, df4)
    ts = df1.index
    n = len(df1)
    solid_red = (c < o) & ((body / rng) >= 0.55) & (((c - l) / rng) <= 0.25)

    df4_s = df4[["open", "high", "low", "close"]].astype(float) * 1000.0
    o_s, h_s, l_s, c_s = o * 1000.0, h * 1000.0, l * 1000.0, c * 1000.0
    t4 = df4_s.index

    print("\n=== EUR/USD SELL (#12 + #15 @ Active 4H Resistance + 4H Bear) ===")
    print("%-38s | %-40s | %-30s" % ("Zone Definition", "2020-2026 (7Y)", "2025-2026 (2Y)"))
    print("-" * 116)

    for label, cfg, allow_flip in configs:
        mask = np.zeros(n, dtype=bool)
        z_list: list[dict] = []
        last4 = -1
        touched: set[tuple[str, float]] = set()
        for i in range(60, n):
            p4 = int(t4.searchsorted(ts[i], side="right")) - 1
            if p4 < 50:
                continue
            if p4 != last4:
                zdf, _, _ = detect_h4_zones_at(df4_s, as_of_idx=p4, cfg=cfg)
                z_list = extract_zones_with_flip(zdf, float(df4_s["close"].iloc[p4]), allow_flip)
                last4 = p4
            if not z_list:
                continue
            for z in z_list:
                if z["type"] != "resistance":
                    continue
                zlo, zhi = z["low"], z["high"]
                if h_s[i] >= zlo and l_s[i] <= zhi:
                    zk = (z["fdet"], round(zlo, 1))
                    is_first = zk not in touched
                    touched.add(zk)
                    if h4_bear[i] and ((is_first and c_s[i] < o_s[i] and c_s[i] < zhi) or (o_s[i] >= zlo and c_s[i] < zlo and solid_red[i])):
                        mask[i] = True
        r7 = sim_short(df1, mask, 2020, sl_p=0.0025, cost_px=0.00012)
        r2 = sim_short(df1, mask, 2025, sl_p=0.0025, cost_px=0.00012)
        s7 = "%3d | %5.1f%% | PF %4.2f | %+6.1fR | DD %4.1fR" % (r7["n"], r7["wr"], r7["pf"], r7["net"], r7["dd"])
        s2 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR" % (r2["n"], r2["wr"], r2["pf"], r2["net"])
        print("%-38s | %-40s | %-30s" % (label, s7, s2))


def main() -> None:
    configs = [
        ("Z0: Current (3-sw, 6L/6R, 0.35 ATR)", ZoneConfig(swing_left=6, swing_right=6, min_swings_per_zone=3, cluster_eps_atr=0.35, max_cluster_width_atr=0.70, lookback_bars=800), False),
        ("Z1: 2-Swing (2-sw, 6L/6R, 0.35 ATR)", ZoneConfig(swing_left=6, swing_right=6, min_swings_per_zone=2, cluster_eps_atr=0.35, max_cluster_width_atr=0.70, lookback_bars=400), False),
        ("Z2: Lit Std (2-sw, 4L/4R, 0.50 ATR)", ZoneConfig(swing_left=4, swing_right=4, min_swings_per_zone=2, cluster_eps_atr=0.50, max_cluster_width_atr=1.00, lookback_bars=300), False),
        ("Z3: Lit Full (Z2 + Polarity Flip!)",  ZoneConfig(swing_left=4, swing_right=4, min_swings_per_zone=2, cluster_eps_atr=0.50, max_cluster_width_atr=1.00, lookback_bars=300), True),
    ]
    x1, x4 = load_pair("XAU_USD")
    run_gold_ab(x1, x4, configs)
    e1, e4 = load_pair("EUR_USD")
    run_eurusd_ab(e1, e4, configs)


if __name__ == "__main__":
    main()
