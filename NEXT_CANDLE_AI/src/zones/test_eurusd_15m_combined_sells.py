"""Strictly-Causal 2020-2026 Backtest: Combining 15M Sweep+BE with London Asian-Range & Active 4H Resistance on EUR/USD."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR/NEXT_CANDLE_AI")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "zones"))
from src.zones.h4_sr_engine import ZoneConfig, detect_h4_zones_at
import test_eurusd_15m_sweep_be as m15


def main() -> None:
    df15, df1, df4 = m15.load_data()
    o = df15["open"].values.astype(float)
    h = df15["high"].values.astype(float)
    l = df15["low"].values.astype(float)
    c = df15["close"].values.astype(float)
    po, pc, ph = np.roll(o, 1), np.roll(c, 1), np.roll(h, 1)
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    ts15 = df15.index
    n = len(df15)

    h4_bear = m15.build_h4_bear_15m(df15, df4)
    lon_07_10 = (ts15.hour >= 7) & (ts15.hour <= 10)
    lon_ny = (ts15.hour >= 7) & (ts15.hour <= 16)

    be_raw = (pc > po) & (c < o) & (o >= pc - 0.00003) & (c <= po)
    be_solid = be_raw & ((body / rng) >= 0.55) & (((c - l) / rng) <= 0.25)

    # Asian range (00:00-06:00 UTC) high & low per day
    dates15 = ts15.floor("1D")
    asia_df = df15[(ts15.hour >= 0) & (ts15.hour <= 6)]
    asia_lo = {d: float(g["low"].min()) for d, g in asia_df.groupby(asia_df.index.floor("1D")) if len(g) >= 12}
    asia_hi = {d: float(g["high"].max()) for d, g in asia_df.groupby(asia_df.index.floor("1D")) if len(g) >= 12}

    # Causal 1H swing highs (4L/4R)
    sh1h = m15.build_causal_1h_swing_highs(df1, left=4, right=4)

    # Precompute causal 4H resistance zones (scaled x1000) keyed by 4H bar index
    df4_s = df4[["open", "high", "low", "close"]].astype(float) * 1000.0
    cfg4 = ZoneConfig(swing_left=6, swing_right=6, cluster_eps_atr=0.35, max_cluster_width_atr=0.70, lookback_bars=800)
    t4 = df4_s.index
    z_cache: dict[int, list[tuple[float, float, str]]] = {}

    def get_h4_res_at(pos4: int) -> list[tuple[float, float, str]]:
        if pos4 not in z_cache:
            zdf, _, _ = detect_h4_zones_at(df4_s, as_of_idx=pos4, cfg=cfg4)
            res = []
            if zdf is not None and not zdf.empty:
                for _, z in zdf.iterrows():
                    if z["status"] == "active" and z["zone_type"] == "resistance":
                        res.append((float(z["zone_low"]) / 1000.0, float(z["zone_high"]) / 1000.0, str(z["first_detected"])))
            z_cache[pos4] = res
        return z_cache[pos4]

    m_asia_hi_sweep = np.zeros(n, dtype=bool)   # 15m sweeps Asian HIGH + Solid BE in 07-10 UTC
    m_asia_lo_be = np.zeros(n, dtype=bool)      # 15m Solid BE breaks Asian LOW in 07-10 UTC
    m_h4_sweep_be = np.zeros(n, dtype=bool)     # 15m sweeps Active 4H Resistance + Raw BE
    m_h4_sweep_solid = np.zeros(n, dtype=bool)  # 15m sweeps Active 4H Resistance + Solid BE
    m_h4_r12_r15_be = np.zeros(n, dtype=bool)   # 15m #12/#15 OR Sweep+BE @ Active 4H Res
    m_1h_sweep_07_10 = np.zeros(n, dtype=bool)  # 15m Sweep 1H High + Solid BE in 07-10 UTC

    active_highs: list[tuple[pd.Timestamp, float]] = []
    sh_ptr = 0
    sh_len = len(sh1h)
    touched_res: set[tuple[str, float]] = set()

    for i in range(2, n):
        t_now = ts15[i]
        while sh_ptr < sh_len and sh1h[sh_ptr][0] <= t_now:
            active_highs.append(sh1h[sh_ptr])
            sh_ptr += 1
        cutoff = t_now - pd.Timedelta(hours=72)
        if active_highs and active_highs[0][0] < cutoff:
            active_highs = [x for x in active_highs if x[0] >= cutoff]

        day = dates15[i]
        hr = int(t_now.hour)
        hi_pair = max(h[i], ph[i])

        # 1. London 07:00-10:00 UTC Asian-Range + 15m Bearish Engulfing
        if 7 <= hr <= 10 and day in asia_lo and be_solid[i]:
            if c[i] < asia_lo[day] - 0.00005 and o[i] >= asia_lo[day] - 0.0005:
                m_asia_lo_be[i] = True
            if hi_pair > asia_hi[day] + 0.00003 and c[i] < asia_hi[day]:
                m_asia_hi_sweep[i] = True
            if active_highs:
                for _, spx in reversed(active_highs):
                    if hi_pair > spx + 0.00003 and c[i] < spx:
                        m_1h_sweep_07_10[i] = True
                        break

        # 2. 15m Sweep + Bearish Engulfing at Active 4H Resistance (only check when be_raw or red bar)
        if be_raw[i]:
            pos4 = int(t4.searchsorted(t_now, side="right")) - 1
            if pos4 >= 50:
                res_list = get_h4_res_at(pos4)
                for zlo, zhi, fdet in res_list:
                    # Touched/swept active 4H resistance zone and closed back below zhi/zlo
                    if hi_pair >= zlo and l[i] <= zhi and c[i] < zhi:
                        zk = (fdet, round(zlo, 4))
                        is_first = zk not in touched_res
                        touched_res.add(zk)
                        if hi_pair > zhi + 0.00002 or (o[i] >= zlo and c[i] < zlo):
                            m_h4_sweep_be[i] = True
                            if be_solid[i]:
                                m_h4_sweep_solid[i] = True
                        if is_first or (o[i] >= zlo and c[i] < zlo and be_solid[i]):
                            m_h4_r12_r15_be[i] = True
                        break

    tests = [
        ("C1: Lon 07-10 Asian-Low Break + 15m Solid BE (+4H Bear)", m_asia_lo_be & h4_bear),
        ("C2: Lon 07-10 Asian-High Sweep + 15m Solid BE (+4H Bear)", m_asia_hi_sweep & h4_bear),
        ("C3: Lon 07-10 1H-High Sweep + 15m Solid BE (+4H Bear)", m_1h_sweep_07_10 & h4_bear),
        ("C4: 15m Sweep @ Active 4H Res + Raw BE (All)", m_h4_sweep_be),
        ("C5: 15m Sweep @ Active 4H Res + Raw BE (+4H Bear)", m_h4_sweep_be & h4_bear),
        ("C6: 15m Sweep @ Active 4H Res + Solid BE (+4H Bear)", m_h4_sweep_solid & h4_bear),
        ("C7: 15m #12/#15/Sweep+BE @ 4H Res (+4H Bear)", m_h4_r12_r15_be & h4_bear),
        ("COMBO (C1 + C3 + C5, +4H Bear)", (m_asia_lo_be | m_1h_sweep_07_10 | m_h4_sweep_be) & h4_bear),
    ]

    print("\n=== EUR/USD 15M Sweep+BE Combined with Asian-Range & 4H Resistance (0.25% SL / +0.70R BE / 2.5R TP / 72h) ===")
    print("%-58s | %-40s | %-30s | Verdict" % ("Rule (Sell Stop Below 15m BE Low)", "2020-2026 (7Y)", "2025-2026 (2Y)"))
    print("-" * 142)
    for label, mask in tests:
        r7 = m15.sim_15m_sell_stop(df15, mask, 2020, sl_pct=0.0025, tp2_r=2.50, max_hold_bars=288)
        r2 = m15.sim_15m_sell_stop(df15, mask, 2025, sl_pct=0.0025, tp2_r=2.50, max_hold_bars=288)
        p7 = r7["n"] >= 15 and r7["wr"] >= 60.0 and r7["pf"] > 1.05
        p2 = r2["n"] >= 5 and r2["wr"] >= 60.0 and r2["pf"] > 1.05
        v = "PASS BOTH" if (p7 and p2) else ("PASS 7Y" if p7 else ("PASS 2Y" if p2 else "FAIL"))
        s7 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR | DD %4.1fR" % (r7["n"], r7["wr"], r7["pf"], r7["net"], r7["dd"])
        s2 = "%3d | %5.1f%% | PF %4.2f | %+5.1fR" % (r2["n"], r2["wr"], r2["pf"], r2["net"])
        print("%-58s | %-40s | %-30s | %s" % (label, s7, s2, v))


if __name__ == "__main__":
    main()
