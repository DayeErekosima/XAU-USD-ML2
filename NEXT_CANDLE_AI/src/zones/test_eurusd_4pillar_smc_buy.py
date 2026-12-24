"""EUR/USD 1H 4-Pillar Bullish Confluence Matrix (2010-2026, 2020-2026, 2025-2026):
  1. LIQ (Liquidity) : H1 swing-low sweep OR Previous-Day-Low (PDL) reclaim (within last 6h)
  2. STR (Structure) : H1 Bullish BOS (body close above 4L/4R swing high) OR Confirmed Higher Low
  3. MOM (Momentum)  : Bullish Displacement candle (body >= 1.2x med20, >=60% range, top 25%) OR Bullish EMA20 > EMA50
  4. LOC (Location)  : At Active 4H Support/Demand OR Inside an unfilled 1H Bullish FVG (last 24h)

Zero ML, zero look-ahead, realistic EUR/USD friction (1.0p spread + 0.2p/side slip).
SL 0.25% (~27p), 50% Partial @ +0.70R + BE, Full TP 2.5R, Max Hold 72h.
Tests every 2-pillar, 3-pillar, and 4-pillar combination!
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.zones.h4_sr_engine import ZoneConfig, detect_h4_zones_at, detect_swing_points
from src.zones.test_eurusd_bull_bos import build_bos_mask
from src.zones.test_eurusd_bull_engulfing_retest import fmt, sim_market
from src.zones.test_eurusd_sellside_sweep import build_sweep_mask


ROOT = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR")
EU_DATA = ROOT / "eurusd-predictor" / "data"


def main() -> None:
    eu4 = pd.read_pickle(EU_DATA / "eurusd_4h.pkl").sort_index()
    eu1 = pd.read_pickle(EU_DATA / "eurusd_1h.pkl").sort_index()
    eu4_s = eu4[["open", "high", "low", "close"]].astype(float) * 1000.0
    eu1_s = eu1[eu1.index >= "2010-01-01"][["open", "high", "low", "close"]].astype(float) * 1000.0

    o, h, l, c = eu1_s["open"].values, eu1_s["high"].values, eu1_s["low"].values, eu1_s["close"].values
    ts = eu1_s.index
    p_c = np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - p_c), np.abs(l - p_c)))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    lw = np.minimum(o, c) - l
    med_b = pd.Series(body).rolling(20).median().shift(1).values

    # --- PILLAR 1: LIQUIDITY (H1 Swing-Low Sweep OR Previous-Day-Low Reclaim within 6h) ---
    sw4 = build_sweep_mask(eu1_s, 4, 4, atr, lw, rng)
    # Strictly causal Previous-Day Low (PDL): yesterday's UTC daily low
    daily_low = eu1_s["low"].resample("1D").min().shift(1)
    pdl = daily_low.reindex(ts.floor("1D")).values
    pdl_reclaim = np.isfinite(pdl) & (l < pdl - 0.05 * atr) & (c > pdl) & ((lw / rng) >= 0.40)
    liq_raw = sw4 | pdl_reclaim
    liq_6h = pd.Series(liq_raw.astype(int)).rolling(6, min_periods=1).max().values > 0.5

    # --- PILLAR 2: STRUCTURE (1H Bullish BOS OR Confirmed Higher Low) ---
    bos4 = build_bos_mask(eu1_s, 4, 4, atr, body, rng, med_b, strict_big=False)
    sw = detect_swing_points(eu1_s, left=4, right=4)
    sl_df = sw[sw["swing_type"] == "support"].sort_values("confirmed_idx").reset_index(drop=True)
    hl_conf = np.zeros(len(eu1_s), dtype=bool)
    in_ll2 = np.zeros(len(eu1_s), dtype=bool)
    c_idx, s_px = sl_df["confirmed_idx"].values, sl_df["wick_extreme"].values
    ptr = -1
    for i in range(len(eu1_s)):
        while ptr + 1 < len(c_idx) and c_idx[ptr + 1] <= i:
            ptr += 1
        if ptr >= 1 and s_px[ptr] > s_px[ptr - 1]:
            hl_conf[i] = True
        if ptr >= 2 and s_px[ptr - 2] > s_px[ptr - 1] > s_px[ptr]:
            in_ll2[i] = True
    str_pillar = bos4 | hl_conf
    str_bos_only = bos4

    # --- PILLAR 3: MOMENTUM (Bullish Displacement OR Bullish EMA20 > EMA50) ---
    disp = (c > o) & (body >= 1.2 * med_b) & ((body / rng) >= 0.60) & (((h - c) / rng) <= 0.25)
    ema20 = pd.Series(c).ewm(span=20, adjust=False).mean().values
    ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().values
    ema_bull = ema20 > ema50
    mom_pillar = disp | ema_bull

    # --- PILLAR 4: LOCATION (Active 4H Demand/Support OR Unfilled 1H Bullish FVG) ---
    print("Building causal EUR/USD 4H Demand & 1H Bullish FVG map (2010-2026)...")
    cfg = ZoneConfig(swing_left=6, swing_right=6, cluster_eps_atr=0.35, max_cluster_width_atr=0.70, lookback_bars=1000)
    start_h4 = max(cfg.lookback_bars, int(np.searchsorted(eu4_s.index, pd.Timestamp("2010-01-01", tz="UTC"))) - 24)
    st, sz, sa = [], [], []
    for t in range(start_h4, len(eu4_s), 24):
        zdf, _, win = detect_h4_zones_at(eu4_s, as_of_idx=t, cfg=cfg)
        st.append(eu4_s.index[t] + pd.Timedelta(hours=4))
        sz.append(zdf)
        sa.append(float(win["atr_14"].iloc[-1]))

    at_h4_sup = np.zeros(len(eu1_s), dtype=bool)
    in_bull_fvg = np.zeros(len(eu1_s), dtype=bool)
    # Track active bullish FVGs: (created_idx, fvg_low=H[k-2], fvg_high=L[k])
    active_fvgs: list[tuple[int, float, float]] = []
    sp = 0
    for i in range(50, len(eu1_s)):
        # 1. Check Active 4H Support
        while sp + 1 < len(st) and st[sp + 1] <= ts[i]:
            sp += 1
        if st[sp] <= ts[i] and not sz[sp].empty and np.isfinite(sa[sp]):
            tol = 0.25 * sa[sp]
            for _, z in sz[sp].iterrows():
                if z["status"] == "active" and z["zone_type"] == "support":
                    if l[i] <= float(z["zone_high"]) + tol and h[i] >= float(z["zone_low"]) - tol:
                        at_h4_sup[i] = True
                        break

        # 2. Check active 1H Bullish FVGs (formed before bar i, valid for 24h, not invalidated by close < fvg_low)
        kept_fvgs = []
        for ci, flo, fhi in active_fvgs:
            if (i - ci) > 24:
                continue
            if l[i] <= fhi and c[i] >= flo:
                in_bull_fvg[i] = True
            if c[i] >= flo:
                kept_fvgs.append((ci, flo, fhi))
        active_fvgs = kept_fvgs

        # 3. Record newly completed Bullish FVG at bar i (High[i-2] < Low[i], min gap >= 0.15*ATR)
        if h[i - 2] < l[i] and (l[i] - h[i - 2]) >= 0.15 * atr[i]:
            active_fvgs.append((i, float(h[i - 2]), float(l[i])))

    loc_pillar = at_h4_sup | in_bull_fvg
    # Trigger bar must be bullish (green close) so we only enter when buyers show up
    trig = c > o

    combos = [
        ("1. LIQ + STR (Sweep/PDL + BOS/HL)",                        liq_6h & str_pillar & trig),
        ("2. LIQ + MOM (Sweep/PDL + Displacement/EMA)",              liq_6h & mom_pillar & trig),
        ("3. LIQ + LOC (Sweep/PDL + 4H Sup/FVG)",                    liq_6h & loc_pillar & trig),
        ("4. STR + MOM (BOS/HL + Displacement/EMA)",                 str_bos_only & mom_pillar & trig),
        ("5. STR + LOC (BOS/HL + 4H Sup/FVG)",                       str_bos_only & loc_pillar & trig),
        ("6. MOM + LOC (Displacement + 4H Sup/FVG)",                 disp & loc_pillar & trig),
        ("7. 3-PILLAR: LIQ + STR + MOM",                             liq_6h & str_pillar & disp & trig),
        ("8. 3-PILLAR: LIQ + STR + LOC",                             liq_6h & str_pillar & loc_pillar & trig),
        ("9. 3-PILLAR: LIQ + MOM + LOC",                             liq_6h & disp & loc_pillar & trig),
        ("10. 3-PILLAR: STR + MOM + LOC (BOS/HL + Disp + FVG/4H)",   str_pillar & disp & loc_pillar & trig),
        ("11. ALL 4 PILLARS: LIQ + STR + MOM(EMA/Disp) + LOC",       liq_6h & str_pillar & mom_pillar & loc_pillar & trig),
        ("12. ALL 4 PILLARS STRICT: LIQ + STR + DISP + LOC",         liq_6h & str_pillar & disp & loc_pillar & trig),
        ("13. PDL Reclaim ONLY (Sweep Prev Day Low + Close Above)",  pdl_reclaim & trig),
        ("14. PDL Reclaim + >=2 Prior Lower Lows",                   pdl_reclaim & in_ll2 & trig),
        ("15. FVG Retest + Bullish Displacement + EMA Bull",         in_bull_fvg & disp & ema_bull),
    ]

    print("\n" + "=" * 114)
    print("EUR/USD 4-PILLAR SMC BULLISH CONFLUENCE MATRIX (SL 0.25%, 50% @ +0.70R + BE, TP 2.5R, Max 72h)")
    print("=" * 114)
    for name, mask in combos:
        tdf = sim_market(eu1_s, mask, sl_pct=0.25, part_r=0.70, tp_rr=2.5, max_hold=72)
        print(f"  {name:56s}")
        print(f"    16Y: {fmt(tdf)} | 7Y (20-26): {fmt(tdf[tdf.year>=2020])} | 2Y (25-26): {fmt(tdf[tdf.year>=2025])}")


if __name__ == "__main__":
    main()
