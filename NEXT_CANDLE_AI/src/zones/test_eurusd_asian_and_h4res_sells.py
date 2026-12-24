"""Strictly-Causal 2020-2026 Backtest: EUR/USD London/NY Asian-Range Breakdown & 4H Resistance #12/#15 Rejections."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR/NEXT_CANDLE_AI")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "zones"))
from src.zones.h4_sr_engine import ZoneConfig, detect_h4_zones_at
import test_eurusd_sell_mirrors as em


def main() -> None:
    df1, df4 = em.load_eu()
    o, h, l, c = df1["open"].values, df1["high"].values, df1["low"].values, df1["close"].values
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    atr = em.atr14(df1)
    h4_bear = em.build_h4_bear(df1, df4)
    ts = df1.index
    n = len(df1)

    # --- 1. London / NY Asian-Range Breakdown (00:00-06:00 UTC Asian Low) ---
    m_lon_all = np.zeros(n, dtype=bool)
    m_lon_tight = np.zeros(n, dtype=bool)
    m_ny_all = np.zeros(n, dtype=bool)

    dates = ts.floor("1D")
    hours = ts.hour
    asia_lo_by_day: dict[pd.Timestamp, float] = {}
    asia_rng_by_day: dict[pd.Timestamp, float] = {}
    # Precompute daily Asian range (00..06 UTC) strictly causal for hours >= 7
    asia_df = df1[(hours >= 0) & (hours <= 6)]
    for day, grp in asia_df.groupby(asia_df.index.floor("1D")):
        if len(grp) >= 4:
            lo_a = float(grp["low"].min())
            hi_a = float(grp["high"].max())
            asia_lo_by_day[day] = lo_a
            asia_rng_by_day[day] = hi_a - lo_a

    broke_day: set[pd.Timestamp] = set()
    solid_red = (c < o) & ((body / rng) >= 0.55) & (((c - l) / rng) <= 0.25)

    for i in range(25, n):
        hr = int(hours[i])
        day = dates[i]
        if day not in asia_lo_by_day or day in broke_day:
            continue
        alo = asia_lo_by_day[day]
        arng = asia_rng_by_day[day]
        a = atr[i]
        if not np.isfinite(a) or a <= 0:
            continue
        if 7 <= hr <= 11 and solid_red[i] and c[i] < alo - 0.05 * a:
            m_lon_all[i] = True
            if arng <= 2.5 * a:
                m_lon_tight[i] = True
            broke_day.add(day)
        elif 12 <= hr <= 15 and solid_red[i] and c[i] < alo - 0.05 * a:
            m_ny_all[i] = True
            broke_day.add(day)

    # --- 2. #12 First-Touch & #15 Body Rejection at Active 4H Resistance (scaled x1000) ---
    m_r12 = np.zeros(n, dtype=bool)
    m_r15 = np.zeros(n, dtype=bool)

    df4_s = df4[["open", "high", "low", "close"]].astype(float) * 1000.0
    o_s, h_s, l_s, c_s = o * 1000.0, h * 1000.0, l * 1000.0, c * 1000.0
    cfg4 = ZoneConfig(swing_left=6, swing_right=6, cluster_eps_atr=0.35, max_cluster_width_atr=0.70, lookback_bars=800)
    t4 = df4_s.index
    zc, last4 = None, -1
    touched_res: set[tuple[str, float]] = set()

    for i in range(50, n):
        p4 = int(t4.searchsorted(ts[i], side="right")) - 1
        if p4 < 50:
            continue
        if p4 != last4:
            zc, _, _ = detect_h4_zones_at(df4_s, as_of_idx=p4, cfg=cfg4)
            last4 = p4
        if zc is None or zc.empty:
            continue
        for _, z in zc.iterrows():
            if z["status"] != "active" or z["zone_type"] != "resistance":
                continue
            zlo, zhi = float(z["zone_low"]), float(z["zone_high"])
            if h_s[i] >= zlo and l_s[i] <= zhi:
                zk = (str(z["first_detected"]), round(zlo, 1))
                is_first = zk not in touched_res
                touched_res.add(zk)
                if is_first and c_s[i] < o_s[i] and c_s[i] < zhi:
                    m_r12[i] = True
                if o_s[i] >= zlo and c_s[i] < zlo and solid_red[i]:
                    m_r15[i] = True

    tests = [
        ("A1: London Asian-Low Break (All)", m_lon_all, 0.0),
        ("A2: London Asian-Low Break (+4H Bear)", m_lon_all & h4_bear, 0.0),
        ("A3: London Tight Asian-Low Break (+4H Bear)", m_lon_tight & h4_bear, 0.0),
        ("A4: London Asian-Low Break (+4H Bear, 35% Lim)", m_lon_all & h4_bear, 0.35),
        ("A5: London+NY Asian-Low Break (+4H Bear)", (m_lon_all | m_ny_all) & h4_bear, 0.0),
        ("B1: #12 First-Touch @ 4H Res (All)", m_r12, 0.0),
        ("B2: #12 First-Touch @ 4H Res (+4H Bear)", m_r12 & h4_bear, 0.0),
        ("B3: #15 Body Rejection @ 4H Res (All)", m_r15, 0.0),
        ("B4: #15 Body Rejection @ 4H Res (+4H Bear)", m_r15 & h4_bear, 0.0),
        ("B5: #12 + #15 @ 4H Res (All)", m_r12 | m_r15, 0.0),
        ("B6: #12 + #15 @ 4H Res (+4H Bear)", (m_r12 | m_r15) & h4_bear, 0.0),
    ]

    print("\n=== EUR/USD Asian-Low Breakdown & 4H Resistance Rejections (0.25% SL / +0.70R BE / 2.5R TP / 72h) ===")
    print("%-48s | %-40s | %-30s | Verdict" % ("Rule", "2020-2026 (7Y)", "2025-2026 (2Y)"))
    print("-" * 132)
    for label, mask, pb in tests:
        r7 = em.sim_short(df1, mask, 2020, limit_pb=pb)
        r2 = em.sim_short(df1, mask, 2025, limit_pb=pb)
        p7 = r7["n"] >= 15 and r7["wr"] >= 60.0 and r7["pf"] > 1.05
        p2 = r2["n"] >= 5 and r2["wr"] >= 60.0 and r2["pf"] > 1.05
        v = "PASS BOTH" if (p7 and p2) else ("PASS 7Y" if p7 else ("PASS 2Y" if p2 else "FAIL"))
        s7 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR | DD %4.1fR" % (r7["n"], r7["wr"], r7["pf"], r7["net"], r7["dd"])
        s2 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR" % (r2["n"], r2["wr"], r2["pf"], r2["net"])
        print("%-48s | %-40s | %-30s | %s" % (label, s7, s2, v))


if __name__ == "__main__":
    main()
