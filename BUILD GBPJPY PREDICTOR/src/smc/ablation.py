"""Section 12 Feature Ablation Study: H1 Structure -> M15 Sweep/Displacement/BOS/FVG -> M5 Retest & Micro-BOS.

Tests Setup A (H1 Trend Continuation) and Setup B (H1-Level Liquidity-Sweep Reversal) on GBP/JPY:
  - Val: 2023-02 -> 2024-12
  - OOS: 2025-01 -> 2025-12
  - 2026 remains 100% LOCKED!
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtesting.metrics import wilson_95_ci
from src.config import DATA_DIR, PIP_SIZE
from src.data.loader import load_h1_candles
from src.smc.structure import displacement_features, fair_value_gaps, liquidity_levels_daily_asia, market_structure


def build_smc_datasets():
    cutoff = pd.Timestamp("2026-01-01", tz="UTC")
    h1 = load_h1_candles()
    h1 = h1[(h1.index >= "2022-09-01") & (h1.index < cutoff)].copy()
    m15 = pd.read_pickle(DATA_DIR / "gbpjpy_15m.pkl")
    m15 = m15[(m15.index >= "2023-01-01") & (m15.index < cutoff) & (m15["high"] > m15["low"])].sort_index().copy()
    m5 = pd.read_pickle(DATA_DIR / "gbpjpy_5m.pkl")
    m5 = m5[(m5.index >= "2023-01-01") & (m5.index < cutoff) & (m5["high"] > m5["low"])].sort_index().copy()

    # Layer 1: H1 Market Structure & Liquidity (visible ONLY after H1 closes: open + 1h)
    h1_ms = market_structure(h1, left=3, right=2)
    h1_disp = displacement_features(h1)
    h1_ctx = pd.DataFrame({
        "h1_avail": h1.index + pd.Timedelta(hours=1),
        "h1_bias": h1_ms["struct_bias"].values,
        "h1_sh": h1_ms["swing_h"].values,
        "h1_sl": h1_ms["swing_l"].values,
        "h1_atr": h1_disp["atr14"].values,
    }).sort_values("h1_avail")

    # Layer 2: M15 Structure, Displacement, FVG, Sweeps
    m15_ms = market_structure(m15, left=3, right=2)
    m15_disp = displacement_features(m15)
    m15_fvg = fair_value_gaps(m15)
    m15_liq = liquidity_levels_daily_asia(m15)
    m15 = pd.concat([m15, m15_ms, m15_disp, m15_fvg, m15_liq], axis=1)

    # Causally attach H1 context onto M15 (M15 bar t closes at t+15m -> sees H1 with h1_avail <= t+15m)
    left15 = pd.DataFrame({"_t": m15.index, "dec_t": m15.index + pd.Timedelta(minutes=15)})
    mg1 = pd.merge_asof(left15, h1_ctx, left_on="dec_t", right_on="h1_avail", direction="backward").set_index("_t")
    for col in ("h1_bias", "h1_sh", "h1_sl", "h1_atr"):
        m15[col] = mg1[col].values
    m15["h1_bias"] = m15["h1_bias"].fillna(0).astype(np.int8)

    # Causal M15 Liquidity Sweeps (pierce level and close back inside!)
    l, h, c = m15["low"].values, m15["high"].values, m15["close"].values
    prev_ll16 = m15["low"].rolling(16).min().shift(1).values
    prev_hh16 = m15["high"].rolling(16).max().shift(1).values

    # Sell-side sweep (bullish): pierce M15 16-bar low OR PDL OR Asia Low OR H1 SL and close back above
    ss_m15 = (l < prev_ll16) & (c > prev_ll16)
    ss_htf = ((l < m15["pdl"].values) & (c > m15["pdl"].values)) | ((l < m15["asia_l"].values) & (c > m15["asia_l"].values)) | ((l < m15["h1_sl"].values) & (c > m15["h1_sl"].values))
    bs_m15 = (h > prev_hh16) & (c < prev_hh16)
    bs_htf = ((h > m15["pdh"].values) & (c < m15["pdh"].values)) | ((h > m15["asia_h"].values) & (c < m15["asia_h"].values)) | ((h > m15["h1_sh"].values) & (c < m15["h1_sh"].values))

    m15["sweep_bull_any"] = (ss_m15 | ss_htf).astype(np.int8)
    m15["sweep_bear_any"] = (bs_m15 | bs_htf).astype(np.int8)
    m15["sweep_bull_htf"] = ss_htf.astype(np.int8)
    m15["sweep_bear_htf"] = bs_htf.astype(np.int8)

    # Recent sweep within last 6 M15 bars (90 min) — causal rolling max
    m15["recent_sweep_bull"] = m15["sweep_bull_any"].rolling(6, min_periods=1).max().values
    m15["recent_sweep_bear"] = m15["sweep_bear_any"].rolling(6, min_periods=1).max().values
    m15["recent_htf_sweep_bull"] = m15["sweep_bull_htf"].rolling(8, min_periods=1).max().values
    m15["recent_htf_sweep_bear"] = m15["sweep_bear_htf"].rolling(8, min_periods=1).max().values
    m15["recent_disp_bull"] = (m15["disp_dir"] == 1).astype(int).rolling(3, min_periods=1).max().values
    m15["recent_disp_bear"] = (m15["disp_dir"] == -1).astype(int).rolling(3, min_periods=1).max().values

    # Track recent structural low/high (for structural SL placement)
    m15["struct_sl_long"] = m15["low"].rolling(6).min().values
    m15["struct_sl_short"] = m15["high"].rolling(6).max().values

    # M5 micro-BOS (close > prior 3-bar high with bullish bar)
    m5["hh3"] = m5["high"].rolling(3).max().shift(1)
    m5["ll3"] = m5["low"].rolling(3).min().shift(1)
    return m15, m5


def run_ablation(
    m15: pd.DataFrame,
    m5: pd.DataFrame,
    setup_side: np.ndarray,
    *,
    require_fvg_retest: bool,
    require_m5_confirm: bool,
    rr_target: float = 1.5,
    s0: str,
    s1: str,
) -> str:
    """Evaluates candidate M15 setups on M5 execution bars with structural SL and IG/Capital 1.8p+0.2p cost."""
    t0, t1 = pd.Timestamp(s0, tz="UTC"), pd.Timestamp(s1, tz="UTC")
    ho = 1.8 * PIP_SIZE * 0.5
    slip = 0.2 * PIP_SIZE

    m5_o, m5_h, m5_l, m5_c = m5["open"].values, m5["high"].values, m5["low"].values, m5["close"].values
    m5_hh3, m5_ll3 = m5["hh3"].values, m5["ll3"].values
    m5_idx = m5.index

    m15_idx = m15.index
    m15_atr = m15["atr14"].values
    m15_fvg_dir = m15["fvg_dir"].values
    m15_fvg_lo = m15["fvg_lo"].values
    m15_fvg_hi = m15["fvg_hi"].values
    sl_long_arr = m15["struct_sl_long"].values
    sl_short_arr = m15["struct_sl_short"].values
    m15_c = m15["close"].values

    trades = []
    busy_until = pd.Timestamp("1970-01-01", tz="UTC")

    for i in np.flatnonzero(setup_side != 0):
        sig_close_t = m15_idx[i] + pd.Timedelta(minutes=15)
        if sig_close_t < t0 or sig_close_t >= t1 or sig_close_t < busy_until:
            continue
        s = int(setup_side[i])
        a15 = m15_atr[i]
        if not np.isfinite(a15) or a15 <= 0:
            continue

        # Structural SL anchored beyond the M15 sweep/displacement origin
        sl_px = (sl_long_arr[i] - 0.3 * a15) if s == 1 else (sl_short_arr[i] + 0.3 * a15)

        # Find M15 FVG zone if required (from current bar or prior 2 M15 bars)
        zone_lo, zone_hi = np.nan, np.nan
        if require_fvg_retest:
            for back in (0, 1, 2):
                if i - back >= 0 and m15_fvg_dir[i - back] == s:
                    zone_lo, zone_hi = m15_fvg_lo[i - back], m15_fvg_hi[i - back]
                    break
            if not np.isfinite(zone_lo):
                continue

        pos0 = m5_idx.searchsorted(sig_close_t)
        if pos0 >= len(m5_idx) - 3:
            continue
        wait_end = min(m5_idx.searchsorted(sig_close_t + pd.Timedelta(hours=3)), len(m5_idx) - 2)

        entry_px, entry_pos = None, None
        if not require_fvg_retest and not require_m5_confirm:
            entry_pos = pos0
            entry_px = (m5_o[entry_pos] + ho + slip) if s == 1 else (m5_o[entry_pos] - ho - slip)
        else:
            touched_zone = not require_fvg_retest
            for j in range(pos0, wait_end):
                # Invalidate if SL already breached before entry
                if (s == 1 and m5_l[j] <= sl_px) or (s == -1 and m5_h[j] >= sl_px):
                    break
                if require_fvg_retest and not touched_zone:
                    # Price dips into FVG zone
                    if (s == 1 and m5_l[j] <= zone_hi) or (s == -1 and m5_h[j] >= zone_lo):
                        touched_zone = True
                        if not require_m5_confirm:
                            # Limit fill at zone edge (strictly conservative)
                            lim = zone_hi if s == 1 else zone_lo
                            entry_px = (lim + ho) if s == 1 else (lim - ho)
                            entry_pos = j
                            break
                if touched_zone and require_m5_confirm:
                    # M5 micro-BOS confirmation candle
                    conf = (m5_c[j] > m5_hh3[j] and m5_c[j] > m5_o[j]) if s == 1 else (m5_c[j] < m5_ll3[j] and m5_c[j] < m5_o[j])
                    if conf:
                        entry_pos = j + 1
                        entry_px = (m5_o[entry_pos] + ho + slip) if s == 1 else (m5_o[entry_pos] - ho - slip)
                        break

        if entry_px is None:
            continue

        risk_dist = (entry_px - sl_px) * s
        if risk_dist < 12 * PIP_SIZE or risk_dist > 150 * PIP_SIZE:
            continue
        tp_px = entry_px + rr_target * risk_dist * s

        # Track trade on M5 bars up to 24 hours (288 M5 bars)
        max_j = min(entry_pos + 288, len(m5_idx) - 1)
        exit_px, exit_j = None, max_j
        for j in range(entry_pos, max_j + 1):
            if s == 1:
                if (m5_l[j] - ho) <= sl_px:
                    exit_px, exit_j = sl_px - slip, j; break
                if (m5_h[j] - ho) >= tp_px:
                    exit_px, exit_j = tp_px, j; break
            else:
                if (m5_h[j] + ho) >= sl_px:
                    exit_px, exit_j = sl_px + slip, j; break
                if (m5_l[j] + ho) <= tp_px:
                    exit_px, exit_j = tp_px, j; break
        if exit_px is None:
            exit_px = (m5_c[max_j] - ho - slip) if s == 1 else (m5_c[max_j] + ho + slip)

        net_p = (exit_px - entry_px) / PIP_SIZE * s
        net_r = net_p / (risk_dist / PIP_SIZE)
        trades.append((net_p, net_r, int(net_p > 0)))
        busy_until = m5_idx[exit_j]

    if not trades:
        return "n=  0"
    ap = np.array([x[0] for x in trades]); ar = np.array([x[1] for x in trades])
    w = sum(x[2] for x in trades); n_t = len(trades)
    gp = ar[ar > 0].sum(); gl = -ar[ar <= 0].sum()
    pf = gp / gl if gl > 0 else 99.0
    ci = wilson_95_ci(w, n_t)
    months = max(1.0, (t1 - t0).days / 30.4375)
    return f"n={n_t:3d} ({n_t/months:4.1f}/mo) | WR={w/n_t*100:5.1f}% (CI {ci[0]:4.1f}-{ci[1]:4.1f}%) | PF={pf:5.2f} | Exp={ap.mean():+6.1f}p ({ar.mean():+5.3f}R) | Net={ap.sum():+7.0f}p"


def main():
    m15, m5 = build_smc_datasets()
    h1b = m15["h1_bias"].values
    bos = m15["bos"].values
    db, dr = m15["recent_disp_bull"].values, m15["recent_disp_bear"].values
    sb, sr = m15["recent_sweep_bull"].values, m15["recent_sweep_bear"].values
    hsb, hsr = m15["recent_htf_sweep_bull"].values, m15["recent_htf_sweep_bear"].values
    hr = m15.index.hour
    sess = (hr >= 6) & (hr < 17)

    # SETUP A: H1 TREND CONTINUATION ABLATION (Section 12)
    a_l1 = np.where(sess & (h1b == 1) & (bos == 1), 1, np.where(sess & (h1b == -1) & (bos == -1), -1, 0)).astype(np.int8)
    a_l2 = np.where(sess & (h1b == 1) & (bos == 1) & (db == 1), 1, np.where(sess & (h1b == -1) & (bos == -1) & (dr == 1), -1, 0)).astype(np.int8)
    a_l3 = np.where(sess & (h1b == 1) & (bos == 1) & (db == 1) & (sb == 1), 1, np.where(sess & (h1b == -1) & (bos == -1) & (dr == 1) & (sr == 1), -1, 0)).astype(np.int8)

    # SETUP B: H1-LEVEL LIQUIDITY SWEEP REVERSAL (Sweep PDH/PDL/Asia/H1 Swing + M15 BOS + Displacement)
    b_l1 = np.where(sess & (bos == 1) & (hsb == 1) & (db == 1), 1, np.where(sess & (bos == -1) & (hsr == 1) & (dr == 1), -1, 0)).astype(np.int8)

    for rr in (1.5, 0.8):
        print(f"\n==================== SETUP A: H1 TREND CONTINUATION ABLATION (Target = {rr}R) ====================")
        for lbl, sig, req_fvg, req_m5 in [
            ("A1: H1 Struct + M15 BOS only",                   a_l1, False, False),
            ("A2: + M15 Displacement",                         a_l2, False, False),
            ("A3: + M15 Liquidity Sweep",                      a_l3, False, False),
            ("A4: + M15 FVG Retest (M5 Limit)",                a_l3, True,  False),
            ("A5: + M15 FVG Retest + M5 Micro-BOS Confirm",    a_l3, True,  True),
        ]:
            print(f"  {lbl:46s}")
            print(f"    VAL (23-24): {run_ablation(m15, m5, sig, require_fvg_retest=req_fvg, require_m5_confirm=req_m5, rr_target=rr, s0='2023-02-01', s1='2025-01-01')}")
            print(f"    OOS (2025) : {run_ablation(m15, m5, sig, require_fvg_retest=req_fvg, require_m5_confirm=req_m5, rr_target=rr, s0='2025-01-01', s1='2026-01-01')}")

        print(f"\n==================== SETUP B: H1-LEVEL SWEEP REVERSAL ABLATION (Target = {rr}R) ====================")
        for lbl, sig, req_fvg, req_m5 in [
            ("B1: HTF Sweep + M15 BOS + Displacement",         b_l1, False, False),
            ("B2: + M15 FVG Retest (M5 Limit)",                b_l1, True,  False),
            ("B3: + M15 FVG Retest + M5 Micro-BOS Confirm",    b_l1, True,  True),
        ]:
            print(f"  {lbl:46s}")
            print(f"    VAL (23-24): {run_ablation(m15, m5, sig, require_fvg_retest=req_fvg, require_m5_confirm=req_m5, rr_target=rr, s0='2023-02-01', s1='2025-01-01')}")
            print(f"    OOS (2025) : {run_ablation(m15, m5, sig, require_fvg_retest=req_fvg, require_m5_confirm=req_m5, rr_target=rr, s0='2025-01-01', s1='2026-01-01')}")


if __name__ == "__main__":
    main()
