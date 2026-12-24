"""Strictly Causal Backtest: Engulfing at H4 Support / Resistance Zones (2025-2026 XAU/USD).

Tests Rule 1:
  - SELL: Bearish Engulfing closing while interacting with a causally-detected H4 Resistance zone.
  - BUY (mirror): Bullish Engulfing closing while interacting with a causally-detected H4 Support zone.
  - Also compares Active/Weakened zones vs. including Broken (Role-Reversal) zones, across 15m, 30m, and 1H.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATASETS_DIR
from src.zones.h4_sr_engine import ZoneConfig, calculate_candle_features, detect_h4_zones_at


def build_causal_zone_schedule(df_h4: pd.DataFrame, start_ts: pd.Timestamp, cfg: ZoneConfig, step_h4: int = 12) -> list[tuple[pd.Timestamp, pd.DataFrame, float]]:
    """Pre-compute strictly causal H4 S/R zones every `step_h4` H4 bars (~2 days).

    Each snapshot at H4 bar `t` is valid ONLY AFTER `df_h4.index[t] + 4h` (zero look-ahead).
    """
    start_i = max(cfg.lookback_bars, int(np.searchsorted(df_h4.index, start_ts)) - step_h4)
    schedule: list[tuple[pd.Timestamp, pd.DataFrame, float]] = []
    for t in range(start_i, len(df_h4)):
        if (t - start_i) % step_h4 != 0:
            continue
        zdf, _, win = detect_h4_zones_at(df_h4, as_of_idx=t, cfg=cfg)
        atr_h4 = float(win["atr_14"].iloc[-1])
        avail_ts = df_h4.index[t] + pd.Timedelta(hours=4)
        schedule.append((avail_ts, zdf, atr_h4))
    return schedule


def backtest_tf(
    tf_name: str,
    df_tf: pd.DataFrame,
    schedule: list[tuple[pd.Timestamp, pd.DataFrame, float]],
    *,
    include_role_reversal: bool = False,
    both_sides: bool = False,
    tp_rr: float = 2.0,
    max_hold_bars: int = 32,
    zone_touch_tol_atr: float = 0.20,
    spread: float = 0.35,
    slip: float = 0.15,
) -> dict:
    o = df_tf["open"].values.astype(float)
    h = df_tf["high"].values.astype(float)
    l = df_tf["low"].values.astype(float)
    c = df_tf["close"].values.astype(float)
    ts = df_tf.index

    p_o, p_h, p_l, p_c = np.roll(o, 1), np.roll(h, 1), np.roll(l, 1), np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - p_c), np.abs(l - p_c)))
    atr_tf = pd.Series(tr).rolling(14).mean().values

    # Clean Bearish & Bullish Engulfing (solid body >= 50% of candle)
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    be = (p_c > p_o) & (c < o) & (o >= p_c - 0.15) & (c <= p_o) & (body / rng >= 0.50)
    bu = (p_c < p_o) & (c > o) & (o <= p_c + 0.15) & (c >= p_o) & (body / rng >= 0.50)
    be[:20] = False
    bu[:20] = False

    sched_times = [s[0] for s in schedule]
    ho = spread * 0.5
    trades = []
    i, n = 20, len(df_tf) - 1
    s_ptr = 0

    while i < n:
        if not be[i] and not (both_sides and bu[i]):
            i += 1
            continue

        # Advance causal H4 zone pointer strictly <= current bar close
        t_cur = ts[i]
        while s_ptr + 1 < len(sched_times) and sched_times[s_ptr + 1] <= t_cur:
            s_ptr += 1
        if sched_times[s_ptr] > t_cur:
            i += 1
            continue

        _, zdf, atr_h4 = schedule[s_ptr]
        if zdf.empty or not np.isfinite(atr_h4):
            i += 1
            continue

        tol = zone_touch_tol_atr * atr_h4
        side = 0
        matched_z = None

        if be[i]:
            # Check Resistance zones (active/weakened) or Broken Support (role-reversal)
            for _, z in zdf.iterrows():
                is_res = z["zone_type"] == "resistance" and z["status"] in ("active", "weakened")
                is_rr = include_role_reversal and z["zone_type"] == "support" and z["status"] == "broken"
                if not (is_res or is_rr):
                    continue
                # Current OR previous candle interacted with the resistance zone
                hi_max = max(h[i], p_h[i])
                lo_min = min(l[i], p_l[i])
                if hi_max >= (z["zone_low"] - tol) and lo_min <= (z["zone_high"] + tol):
                    side = -1
                    matched_z = z
                    break

        if side == 0 and both_sides and bu[i]:
            for _, z in zdf.iterrows():
                is_sup = z["zone_type"] == "support" and z["status"] in ("active", "weakened")
                is_rr = include_role_reversal and z["zone_type"] == "resistance" and z["status"] == "broken"
                if not (is_sup or is_rr):
                    continue
                hi_max = max(h[i], p_h[i])
                lo_min = min(l[i], p_l[i])
                if hi_max >= (z["zone_low"] - tol) and lo_min <= (z["zone_high"] + tol):
                    side = 1
                    matched_z = z
                    break

        if side == 0:
            i += 1
            continue

        entry = (o[i + 1] + ho + slip) if side == 1 else (o[i + 1] - ho - slip)
        if side == -1:
            sl = max(h[i], p_h[i], float(matched_z["zone_high"])) + 0.50
            sl_dist = sl - entry
        else:
            sl = min(l[i], p_l[i], float(matched_z["zone_low"])) - 0.50
            sl_dist = entry - sl

        if not np.isfinite(sl_dist) or sl_dist < 2.0 or sl_dist > 2.5 * atr_h4:
            i += 1
            continue

        tp = entry + side * tp_rr * sl_dist
        p_px = entry + side * 1.0 * sl_dist
        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        exit_j = min(n, i + 1 + max_hold_bars)
        exit_px = None

        for j in range(i + 1, exit_j + 1):
            if side == 1:
                if (l[j] - ho) <= cur_sl:
                    exit_px = cur_sl - slip; exit_j = j; break
                if (h[j] - ho) >= tp:
                    exit_px = tp; exit_j = j; break
                if not p_done and (h[j] - ho) >= p_px:
                    real_r += 0.5; rem = 0.5; p_done = True; cur_sl = entry + 0.20
            else:
                if (h[j] + ho) >= cur_sl:
                    exit_px = cur_sl + slip; exit_j = j; break
                if (l[j] + ho) <= tp:
                    exit_px = tp; exit_j = j; break
                if not p_done and (l[j] + ho) <= p_px:
                    real_r += 0.5; rem = 0.5; p_done = True; cur_sl = entry - 0.20

        if exit_px is None:
            exit_px = (c[exit_j] - ho - slip) if side == 1 else (c[exit_j] + ho + slip)

        tot_r = real_r + rem * ((exit_px - entry) * side / sl_dist)
        trades.append({
            "time": ts[i + 1],
            "side": "BUY" if side == 1 else "SELL",
            "zone": matched_z["zone_id"],
            "zone_score": float(matched_z["zone_score"]),
            "sl_dist": sl_dist,
            "r": tot_r,
        })
        i = exit_j + 1

    if not trades:
        return {"n": 0, "wr": 0.0, "pf": 0.0, "net_r": 0.0, "dd_r": 0.0, "avg_sl": 0.0}
    arr = np.array([t["r"] for t in trades])
    wr = float((arr > 0).mean() * 100.0)
    gp, gl = float(arr[arr > 0].sum()), float(-arr[arr <= 0].sum())
    pf = gp / gl if gl > 0 else 99.0
    eq = np.cumsum(arr)
    dd = float(np.max(np.maximum.accumulate(np.insert(eq, 0, 0)) - np.insert(eq, 0, 0)))
    return {
        "n": len(trades),
        "wr": round(wr, 1),
        "pf": round(pf, 2),
        "net_r": round(float(arr.sum()), 1),
        "dd_r": round(dd, 1),
        "avg_sl": round(float(np.mean([t["sl_dist"] for t in trades])), 2),
        "trades": trades,
    }


def main() -> None:
    raw = DATASETS_DIR.parent / "raw"
    df_h4 = pd.read_pickle(raw / "xauusd_4h.pkl").sort_index()
    df_15 = pd.read_pickle(raw / "xauusd_15m.pkl").sort_index()
    df_15 = df_15[df_15.index.year >= 2025].copy()
    df_30 = df_15.resample("30min", label="left", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    df_1h = df_15.resample("1h", label="left", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()

    cfg = ZoneConfig(swing_left=6, swing_right=6, cluster_eps_atr=0.35, max_cluster_width_atr=0.70, lookback_bars=1000)
    print("Building strictly causal H4 S/R zone schedule for 2025-2026...", flush=True)
    schedule = build_causal_zone_schedule(df_h4, pd.Timestamp("2025-01-01", tz="UTC"), cfg, step_h4=12)
    print(f"Computed {len(schedule)} causal H4 zone snapshots ({schedule[0][0].date()} -> {schedule[-1][0].date()})\n")

    print("=== RULE 1: ENGULFING AT CAUSAL H4 S/R ZONE (2025-2026, 50% Partial @ +1R + BE + 2R TP, $0.35 spread + $0.15 slip) ===\n")
    for tf_name, df_tf, mh in [("15m", df_15, 32), ("30m", df_30, 16), ("1H", df_1h, 12)]:
        print(f"-- {tf_name} Timeframe --")
        for label, rr, both in [
            ("Bearish Engulfing at H4 Resistance (SELL only)", False, False),
            ("Bearish Engulfing + Broken Support Flip (SELL)", True,  False),
            ("Engulfing at H4 S/R Zone (BOTH: SELL + BUY)   ", False, True),
            ("Engulfing at H4 S/R + Role Reversal (BOTH)    ", True,  True),
        ]:
            r = backtest_tf(tf_name, df_tf, schedule, include_role_reversal=rr, both_sides=both, max_hold_bars=mh)
            print(f"  {label} | n={r['n']:3d} | AvgSL=${r['avg_sl']:5.2f} | WR={r['wr']:5.1f}% | PF={r['pf']:4.2f} | Net={r['net_r']:+6.1f}R | MaxDD={r['dd_r']:5.1f}R")
        print()


if __name__ == "__main__":
    main()
