"""Chart Signal Arrows & Right-Pane Rule Radar for Aurum Chart Tab.

Detects ONLY genuine multi-factor setups (no naked engulfing spam) across all 5
Aurum markets (XAU_USD, EUR_USD, GBP_JPY, USD_JPY, NAS100_USD):
  - markers: clean UP/DOWN arrow points ({ t, side, status: 'FIRED'|'NEAR',
      score, title, summary, missing })
  - zones: active 4H / 1H support & resistance bands
  - radar: plain-English live summary for the right pane under the price
      (4H trend, pending patterns about to complete, nearest zones, active blocks).

Strictly causal, read-only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.zones.h4_sr_engine import ZoneConfig, detect_h4_zones_at, detect_z3_zones
from src.zones.head_and_shoulders import HSConfig, detect_head_and_shoulders
from src.zones.inverse_head_and_shoulders import IHSConfig, detect_inverse_head_and_shoulders
from src.zones.live_6system_evaluator import _atr14, fetch_oanda_candles
from src.zones.test_eurusd_bull_bos import build_bos_mask
from src.zones.test_eurusd_end_of_trend_ihs import detect_end_of_trend_ihs
from src.zones.test_eurusd_sellside_sweep import build_sweep_mask


def _h4_ema_info(df4: pd.DataFrame) -> tuple[float, float, bool]:
    c4 = df4["close"].astype(float)
    e20 = float(c4.ewm(span=20, adjust=False).mean().iloc[-1])
    e50 = float(c4.ewm(span=50, adjust=False).mean().iloc[-1])
    return e20, e50, e20 > e50


def _h4_bull_series(df1: pd.DataFrame, df4: pd.DataFrame) -> np.ndarray:
    c4 = df4["close"].astype(float)
    ema20 = c4.ewm(span=20, adjust=False).mean()
    ema50 = c4.ewm(span=50, adjust=False).mean()
    bull4 = (ema20 > ema50).astype(float).shift(1)
    aligned = bull4.reindex(df1.index, method="ffill").fillna(0.0)
    return aligned.values > 0.5


def _extract_active_zones(zdf: pd.DataFrame, tf_label: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if zdf is None or zdf.empty:
        return out
    for _, z in zdf[zdf["status"] == "active"].iterrows():
        out.append({
            "tf": tf_label,
            "type": str(z["zone_type"]),
            "low": round(float(z["zone_low"]), 5),
            "high": round(float(z["zone_high"]), 5),
        })
    return out


def _touch_zone_info(
    lo: float, hi: float, zdf: pd.DataFrame, ztype: str | None, tol: float
) -> dict[str, float] | None:
    if zdf is None or zdf.empty or not np.isfinite(tol):
        return None
    for _, z in zdf.iterrows():
        if z["status"] != "active":
            continue
        if ztype and z["zone_type"] != ztype:
            continue
        zl, zh = float(z["zone_low"]), float(z["zone_high"])
        if lo <= zh + tol and hi >= zl - tol:
            return {"low": zl, "high": zh, "type": str(z["zone_type"])}
    return None


def _add_signal(
    by_bar: dict[int, dict[str, Any]],
    k: int,
    ts_ms: int,
    side: str,
    status: str,
    title: str,
    summary: str,
    missing: str | None = None,
) -> None:
    cand = {
        "t": ts_ms,
        "side": side,
        "status": status,  # 'FIRED' or 'NEAR'
        "title": title,
        "summary": summary,
        "missing": missing,
    }
    prev = by_bar.get(k)
    if prev is None or (cand["status"] == "FIRED" and prev["status"] != "FIRED"):
        by_bar[k] = cand


def _attach_outcomes(
    instrument: str, df1: pd.DataFrame, by_bar: dict[int, dict[str, Any]]
) -> None:
    """Simulate exact entry, exit, and R / % P&L for every FIRED past signal."""
    o = df1["open"].values.astype(float)
    h = df1["high"].values.astype(float)
    l = df1["low"].values.astype(float)
    c = df1["close"].values.astype(float)
    n = len(df1)
    dp = 5 if instrument == "EUR_USD" else (3 if instrument in ("GBP_JPY", "USD_JPY") else (1 if instrument == "NAS100_USD" else 2))

    for k, m in by_bar.items():
        if m.get("status") != "FIRED":
            continue
        if k + 1 >= n:
            m["outcome"] = None
            continue

        side = m["side"]
        title = str(m.get("title", ""))
        if instrument == "XAU_USD":
            if side == "BUY":
                if "Inverse" in title:
                    sl_p, tp1_p, tp2_p, mh = 0.0060, 0.0042, 0.0120, 48
                else:
                    sl_p, tp1_p, tp2_p, mh = 0.0040, 0.0025, 0.0060, 24
            else:
                sl_p, tp1_p, tp2_p, mh = 0.0060, 0.0042, 0.0150, 72
        elif instrument == "NAS100_USD":
            if side == "BUY":
                sl_p, tp1_p, tp2_p, mh = 0.0060, 0.0042, 0.0120, 48
            else:
                sl_p, tp1_p, tp2_p, mh = 0.0060, 0.0042, 0.0150, 72
        elif instrument == "EUR_USD":
            sl_p, tp1_p, tp2_p, mh = 0.0025, 0.00175, 0.00625, 72
        elif instrument == "GBP_JPY":
            if side == "BUY":
                sl_p, tp1_p, tp2_p, mh = 0.0045, 0.00315, 0.0090, 48
            else:
                sl_p, tp1_p, tp2_p, mh = 0.0045, 0.00315, 0.01125, 72
        else:  # USD_JPY
            sl_p, tp1_p, tp2_p, mh = 0.0035, 0.00245, 0.00875, 72

        entry_idx = k + 1
        entry = float(o[entry_idx])
        sd = entry * sl_p
        if sd <= 0:
            continue

        tp1_r = tp1_p / sl_p
        tp2_r = tp2_p / sl_p
        if side == "BUY":
            sl = entry - sd
            tp1 = entry + entry * tp1_p
            tp2 = entry + entry * tp2_p
        else:
            sl = entry + sd
            tp1 = entry - entry * tp1_p
            tp2 = entry - entry * tp2_p

        half = False
        cur_sl = sl
        end_idx = min(n - 1, entry_idx + mh)
        closed = False
        exit_px = float(c[end_idx])
        exit_reason = "Time exit"
        pnl_r = 0.0

        for j in range(entry_idx, end_idx + 1):
            if side == "BUY":
                if l[j] <= cur_sl:
                    exit_px = cur_sl
                    pnl_r = 0.5 * tp1_r if half else -1.0
                    exit_reason = "Partial + BE" if half else "Stop loss"
                    closed = True
                    break
                if not half and h[j] >= tp1:
                    half = True
                    cur_sl = entry
                if h[j] >= tp2:
                    exit_px = tp2
                    pnl_r = 0.5 * tp1_r + 0.5 * tp2_r
                    exit_reason = "Target hit"
                    closed = True
                    break
            else:
                if h[j] >= cur_sl:
                    exit_px = cur_sl
                    pnl_r = 0.5 * tp1_r if half else -1.0
                    exit_reason = "Partial + BE" if half else "Stop loss"
                    closed = True
                    break
                if not half and l[j] <= tp1:
                    half = True
                    cur_sl = entry
                if l[j] <= tp2:
                    exit_px = tp2
                    pnl_r = 0.5 * tp1_r + 0.5 * tp2_r
                    exit_reason = "Target hit"
                    closed = True
                    break

        if not closed:
            still_open = (entry_idx + mh) >= n
            rem_r = ((c[end_idx] - entry) if side == "BUY" else (entry - c[end_idx])) / sd
            pnl_r = (0.5 * tp1_r + 0.5 * rem_r) if half else rem_r
            exit_px = float(c[end_idx])
            exit_reason = "Still open" if still_open else "Time exit"
            status = "OPEN" if still_open else ("WIN" if pnl_r > 0 else "LOSS")
        else:
            status = "WIN" if pnl_r > 0 else "LOSS"

        pnl_pct = pnl_r * sl_p * 100.0
        m["outcome"] = {
            "status": status,
            "entry": round(entry, dp),
            "exit": round(exit_px, dp),
            "pnl_r": round(pnl_r, 2),
            "pnl_pct": round(pnl_pct, 2),
            "exit_reason": exit_reason,
        }


def _nearest_zones_note(price: float, zones: list[dict[str, Any]], dp: int) -> list[str]:
    if not zones:
        return ["No active 4H/1H zones near current price."]
    sup = [z for z in zones if z["type"] == "support" and z["high"] <= price * 1.03]
    res = [z for z in zones if z["type"] == "resistance" and z["low"] >= price * 0.97]
    notes: list[str] = []
    if sup:
        s = max(sup, key=lambda z: z["high"])
        notes.append(f"Nearest {s['tf']} support: {s['low']:.{dp}f} – {s['high']:.{dp}f}")
    if res:
        r = min(res, key=lambda z: z["low"])
        notes.append(f"Nearest {r['tf']} resistance: {r['low']:.{dp}f} – {r['high']:.{dp}f}")
    return notes or ["Price is between major active zones."]


def scan_gold(df1: pd.DataFrame, df4: pd.DataFrame, scan_bars: int = 240) -> dict[str, Any]:
    n = len(df1)
    start = max(25, n - scan_bars)
    o = df1["open"].values.astype(float)
    h = df1["high"].values.astype(float)
    l = df1["low"].values.astype(float)
    c = df1["close"].values.astype(float)
    po, pc = np.roll(o, 1), np.roll(c, 1)
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    atr1 = _atr14(df1)
    h4_bull = _h4_bull_series(df1, df4)
    e20, e50, h4_bull_now = _h4_ema_info(df4)
    ts = df1.index

    zdf4, _, win4 = detect_z3_zones(df4, lookback=300)
    atr4 = float(win4["atr_14"].iloc[-1])

    zdf1, _, win1 = detect_z3_zones(df1, lookback=300)
    atr1_z = float(win1["atr_14"].iloc[-1])

    by_bar: dict[int, dict[str, Any]] = {}
    watching: list[str] = []

    # 1. Head & Shoulders (SELL)
    hs_df = detect_head_and_shoulders(df1, HSConfig(4, 4))
    if not hs_df.empty:
        for _, p in hs_df.iterrows():
            bi = int(p["break_idx"])
            if bi < start:
                continue
            late_ny = 17 <= ts[bi].hour <= 23
            _add_signal(
                by_bar, bi, int(ts[bi].timestamp() * 1000), "SELL",
                "NEAR" if late_ny else "FIRED",
                "Head & Shoulders Breakdown",
                "Confirmed 1H head & shoulders closed below the neckline.",
                "Blocked by Late-NY short pause (17:00–23:59 UTC)" if late_ny else None,
            )

    # 2. Inverse Head & Shoulders (BUY)
    ihs_df = detect_inverse_head_and_shoulders(df1, IHSConfig(4, 4, max_breakout_wait=48))
    if not ihs_df.empty:
        for _, p in ihs_df.iterrows():
            bi = int(p["break_idx"])
            if bi < start:
                continue
            ok_trend = bool(h4_bull[bi])
            _add_signal(
                by_bar, bi, int(ts[bi].timestamp() * 1000), "BUY",
                "FIRED" if ok_trend else "NEAR",
                "Inverse Head & Shoulders Breakout",
                "Confirmed 1H inverse head & shoulders closed above the neckline.",
                None if ok_trend else "Waiting for 4H uptrend (EMA20 is below EMA50)",
            )

    # 3. Causal W-Pattern (Double Bottom) Neckline Breakout + Live Watch
    known_lows: list[tuple[int, float]] = []
    pending_w: list[tuple[int, int, float, float, float, int]] = []
    w_start = max(4, start - 90)
    for k in range(w_start, n):
        s_idx = k - 4
        if s_idx >= 4:
            val = float(l[s_idx])
            if val <= float(np.min(l[s_idx - 4 : s_idx])) and val < float(np.min(l[s_idx + 1 : s_idx + 5])):
                ak = float(atr1[k])
                if np.isfinite(ak) and ak > 0:
                    for l1_idx, l1_px in reversed(known_lows):
                        gap = s_idx - l1_idx
                        if gap < 6:
                            continue
                        if gap > 72:
                            break
                        if abs(val - l1_px) <= 0.45 * ak:
                            neck = float(np.max(h[l1_idx : s_idx + 1]))
                            height = neck - min(l1_px, val)
                            min_between = float(np.min(l[l1_idx : s_idx + 1]))
                            if height >= 0.80 * ak and min_between >= min(l1_px, val) - 0.15 * ak:
                                pending_w.append((l1_idx, s_idx, l1_px, val, neck, k + 36))
                                break
                known_lows.append((s_idx, val))
                if len(known_lows) > 40:
                    known_lows = known_lows[-40:]

        ak = float(atr1[k])
        if not np.isfinite(ak) or ak <= 0:
            continue
        still_pending = []
        broke = False
        broke_neck = 0.0
        for item in pending_w:
            l1_idx, l2_idx, l1_px, l2_px, neck, exp_idx = item
            if k > exp_idx or l[k] < min(l1_px, l2_px) - 0.15 * ak:
                continue
            if c[k] > neck + 0.05 * ak and c[k - 1] <= neck + 0.05 * ak:
                broke = True
                broke_neck = neck
                continue
            still_pending.append(item)
        pending_w = still_pending

        if broke and k >= start:
            solid = (c[k] > o[k]) and ((body[k] / rng[k]) >= 0.60) and (((h[k] - c[k]) / rng[k]) <= 0.25)
            bull = bool(h4_bull[k])
            if solid and bull:
                _add_signal(
                    by_bar, k, int(ts[k].timestamp() * 1000), "BUY", "FIRED",
                    "W-Pattern Breakout (0.5× size)",
                    f"Solid green 1H close above double-bottom neckline ({broke_neck:.2f}) in a 4H uptrend.",
                )
            elif solid or bull:
                miss = "4H trend is still bearish (EMA20 < EMA50)" if not bull else "Breakout candle was not a solid green close"
                _add_signal(
                    by_bar, k, int(ts[k].timestamp() * 1000), "BUY", "NEAR",
                    "W-Pattern Breakout (Almost)",
                    f"1H double-bottom broke neckline ({broke_neck:.2f}).",
                    miss,
                )

    if pending_w:
        _, _, l1p, l2p, neck, _ = pending_w[-1]
        watching.append(f"Double-bottom (W) formed near {min(l1p, l2p):.2f} — watching for solid green close above {neck:.2f}.")

    # 4. Zone-anchored setups ONLY (never mark naked engulfings!)
    tol4 = 0.20 * atr4 if np.isfinite(atr4) else 0.0
    tol1 = 0.25 * atr1_z if np.isfinite(atr1_z) else 0.0

    for k in range(start, n):
        t_ms = int(ts[k].timestamp() * 1000)
        b_pct = body[k] / rng[k]
        tw_pct = (h[k] - c[k]) / rng[k]
        bw_pct = (c[k] - l[k]) / rng[k]
        late_ny = 17 <= ts[k].hour <= 23

        # Gold BUY at Active 1H Support (Solid Engulfing OR #15 Body Rejection)
        z1_sup = _touch_zone_info(l[k], h[k], zdf1, "support", tol1)
        if z1_sup and c[k] > o[k]:
            is_eng = pc[k] < po[k] and o[k] <= pc[k] + 0.15 and c[k] >= po[k]
            if is_eng and b_pct >= 0.60 and tw_pct <= 0.25:
                _add_signal(
                    by_bar, k, t_ms, "BUY", "FIRED",
                    "Bullish Engulfing at 1H Support",
                    f"Solid green engulfing ({b_pct*100:.0f}% body) off active 1H support ({z1_sup['low']:.2f}–{z1_sup['high']:.2f}).",
                )
            elif is_eng and b_pct >= 0.45:
                _add_signal(
                    by_bar, k, t_ms, "BUY", "NEAR",
                    "Bullish Engulfing at 1H Support (Almost)",
                    f"Bullish engulfing at 1H support ({z1_sup['low']:.2f}–{z1_sup['high']:.2f}).",
                    f"Body {b_pct*100:.0f}% or upper wick {tw_pct*100:.0f}% just outside strict threshold",
                )
            elif o[k] <= z1_sup["high"] and c[k] > z1_sup["high"] and b_pct >= 0.55 and tw_pct <= 0.25:
                _add_signal(
                    by_bar, k, t_ms, "BUY", "FIRED",
                    "Body Rejection at 1H Support",
                    f"Opened inside/below 1H support and closed cleanly above ({z1_sup['high']:.2f}).",
                )

        # Gold SELL at Active 4H Zone (Master Bearish Engulfing OR #15 Body Rejection)
        z4_any = _touch_zone_info(l[k], h[k], zdf4, None, tol4)
        if z4_any and c[k] < o[k]:
            is_be = pc[k] > po[k] and o[k] >= pc[k] - 0.15 and c[k] <= po[k]
            if is_be:
                _add_signal(
                    by_bar, k, t_ms, "SELL", "NEAR" if late_ny else "FIRED",
                    "Bearish Engulfing at 4H Zone",
                    f"Bearish engulfing off active 4H {z4_any['type']} ({z4_any['low']:.2f}–{z4_any['high']:.2f}).",
                    "Paused during Late-NY short block (17:00–23:59 UTC)" if late_ny else None,
                )
            elif (
                z4_any["type"] == "resistance"
                and o[k] >= z4_any["low"]
                and c[k] < z4_any["low"]
                and b_pct >= 0.55
                and bw_pct <= 0.25
            ):
                _add_signal(
                    by_bar, k, t_ms, "SELL", "NEAR" if late_ny else "FIRED",
                    "Body Rejection at 4H Resistance",
                    f"Opened inside 4H resistance and rejected sharply below ({z4_any['low']:.2f}).",
                    "Paused during Late-NY short block (17:00–23:59 UTC)" if late_ny else None,
                )

    zones = _extract_active_zones(zdf4, "4H") + _extract_active_zones(zdf1, "1H")
    now_hr = ts[-1].hour
    if 17 <= now_hr <= 23:
        watching.append("Late-NY short pause active (17:00–23:59 UTC) — Gold sells paused until 00:00 UTC.")
    watching.extend(_nearest_zones_note(float(c[-1]), zones, 2))

    _attach_outcomes("XAU_USD", df1, by_bar)
    markers = [by_bar[k] for k in sorted(by_bar.keys())]
    radar = {
        "trend": f"4H {'Uptrend' if h4_bull_now else 'Downtrend'} (EMA20 {e20:.1f} vs EMA50 {e50:.1f})",
        "trend_bull": h4_bull_now,
        "watching": watching[:3],
        "latest": markers[-1] if markers else None,
    }
    return {"markers": markers, "zones": zones, "radar": radar}


def scan_forex_or_index(instrument: str, df1: pd.DataFrame, df4: pd.DataFrame, scan_bars: int = 240) -> dict[str, Any]:
    n = len(df1)
    start = max(25, n - scan_bars)
    o = df1["open"].values.astype(float)
    h = df1["high"].values.astype(float)
    l = df1["low"].values.astype(float)
    c = df1["close"].values.astype(float)
    po, pc = np.roll(o, 1), np.roll(c, 1)
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    ts = df1.index
    e20, e50, h4_bull_now = _h4_ema_info(df4)

    dp = 5 if instrument == "EUR_USD" else (3 if instrument in ("GBP_JPY", "USD_JPY") else 1)
    zdf4, _, win4 = detect_z3_zones(df4, lookback=300)
    atr4 = float(win4["atr_14"].iloc[-1])
    tol4 = 0.20 * atr4 if np.isfinite(atr4) else 0.0

    by_bar: dict[int, dict[str, Any]] = {}
    allow_sell = instrument in ("EUR_USD", "NAS100_USD")
    allow_buy = instrument in ("EUR_USD", "USD_JPY")
    block_late_ny = instrument == "NAS100_USD"

    if allow_buy:
        atr1_b = _atr14(df1)
        med_b = pd.Series(body).rolling(20).median().shift(1).values
        lw_b = np.minimum(o, c) - l
        bos = build_bos_mask(df1, 4, 4, atr1_b, body, rng, med_b, strict_big=False)
        sweep = build_sweep_mask(df1, 6, 6, atr1_b, lw_b, rng)
        ihs_eot = detect_end_of_trend_ihs(df1)
        if not ihs_eot.empty:
            for _, p in ihs_eot.iterrows():
                bi = int(p["break_idx"])
                if bi >= start:
                    _add_signal(
                        by_bar, bi, int(ts[bi].timestamp() * 1000), "BUY", "FIRED",
                        "End-of-Trend Inverse H&S",
                        "Lower-lows downtrend reversed with a confirmed 1H inverse H&S neckline break.",
                    )
        for k in range(start, n):
            t_ms = int(ts[k].timestamp() * 1000)
            if bos[k]:
                # Standalone BOS is only 1 of 4 pillars in EU_BUY_3_4PILLAR / USDJPY_BUY_3_4PILLAR — mark as NEAR, not FIRED!
                _add_signal(
                    by_bar, k, t_ms, "BUY", "NEAR",
                    "Bullish Break of Structure (Partial)",
                    "1H candle closed solidly above a confirmed swing high (1 of 4 SMC pillars).",
                    "Requires full 4-Pillar SMC (recent liquidity sweep + 4H support or bullish FVG) to trigger a trade",
                )
            if sweep[k]:
                z4_sup = _touch_zone_info(l[k], h[k], zdf4, "support", tol4)
                _add_signal(
                    by_bar, k, t_ms, "BUY",
                    "FIRED" if z4_sup else "NEAR",
                    "Sell-Side Liquidity Sweep",
                    "Swept below prior 1H swing low and reclaimed with a strong lower wick.",
                    None if z4_sup else "Occurred away from an active 4H support zone",
                )

    if instrument == "NAS100_USD":
        atr1 = _atr14(df1)
        h4_bull = _h4_bull_series(df1, df4)
        ihs_na = detect_inverse_head_and_shoulders(df1, IHSConfig(4, 4, max_breakout_wait=48))
        if not ihs_na.empty:
            for _, p in ihs_na.iterrows():
                bi = int(p["break_idx"])
                if bi >= start:
                    _add_signal(
                        by_bar, bi, int(ts[bi].timestamp() * 1000), "BUY", "FIRED",
                        "Inverse Head & Shoulders Breakout",
                        "Confirmed 1H inverse head & shoulders closed above the neckline.",
                    )
        known_lows: list[tuple[int, float]] = []
        sh3: list[tuple[int, float]] = []
        sl3: list[tuple[int, float]] = []
        for k in range(max(4, start - 120), n):
            s = k - 4
            if s >= 4:
                lv = float(l[s])
                if lv <= float(np.min(l[s - 4 : s])) and lv < float(np.min(l[s + 1 : s + 5])):
                    known_lows.append((s, lv))
                    if len(known_lows) > 30:
                        known_lows = known_lows[-30:]
            s3 = k - 3
            if s3 >= 3:
                hv3 = float(h[s3])
                if hv3 >= float(np.max(h[s3 - 3 : s3])) and hv3 > float(np.max(h[s3 + 1 : s3 + 4])):
                    sh3.append((s3, hv3))
                    if len(sh3) > 25:
                        sh3 = sh3[-25:]
                lv3 = float(l[s3])
                if lv3 <= float(np.min(l[s3 - 3 : s3])) and lv3 < float(np.min(l[s3 + 1 : s3 + 4])):
                    sl3.append((s3, lv3))
                    if len(sl3) > 25:
                        sl3 = sl3[-25:]
            if k < start:
                continue
            t_ms = int(ts[k].timestamp() * 1000)
            raw_be_k = (pc[k] < po[k]) and (c[k] > o[k]) and (o[k] <= pc[k] + 2.0) and (c[k] >= po[k])
            sg_k = (c[k] > o[k]) and ((body[k] / rng[k]) >= 0.55) and (((h[k] - c[k]) / rng[k]) <= 0.30)
            g50_k = (c[k] > o[k]) and ((body[k] / rng[k]) >= 0.50)

            # NAS100_BUY_4H_BE: 1H BE @ Active 4H Support (35% Pullback Limit)
            if raw_be_k:
                z4_sup = _touch_zone_info(l[k], h[k], zdf4, "support", 0.25 * atr4 if np.isfinite(atr4) else 0.0)
                if z4_sup:
                    _add_signal(
                        by_bar, k, t_ms, "BUY", "FIRED",
                        "4H Support Engulfing Retest",
                        f"1H bullish engulfing at active 4H support ({z4_sup['low']:.1f}–{z4_sup['high']:.1f}) — 35% pullback limit.",
                    )

            # NAS100_BUY_ASC_TRI, NAS100_BUY_WEDGE & NAS100_SELL_RWEDGE
            ak = float(atr1[k])
            r50_k = (c[k] < o[k]) and ((body[k] / rng[k]) >= 0.50)
            if (g50_k or r50_k) and np.isfinite(ak) and ak > 0 and len(sh3) >= 2 and len(sl3) >= 2:
                h1_i, h1_p = sh3[-2]
                h2_i, h2_p = sh3[-1]
                l1_i, l1_p = sl3[-2]
                l2_i, l2_p = sl3[-1]
                span = k - min(h1_i, l1_i)
                if g50_k and 12 <= span <= 72 and (k - h2_i) <= 24 and (k - l2_i) <= 24:
                    res = max(h1_p, h2_p)
                    if abs(h2_p - h1_p) <= 0.35 * ak and l2_p > l1_p + 0.30 * ak and l2_i > l1_i and (res - l1_p) >= 1.0 * ak and (res - l2_p) <= 0.72 * (res - l1_p):
                        if c[k] > res + 0.05 * ak and c[k - 1] <= res + 0.05 * ak:
                            _add_signal(by_bar, k, t_ms, "BUY", "FIRED", "Ascending Triangle Breakout", f"Flat resistance ({res:.1f}) broken with rising lows.")
                if g50_k and 12 <= span <= 65 and h2_i > h1_i and l2_i > l1_i and (k - h2_i) <= 18 and (k - l2_i) <= 18:
                    s_hi = (h2_p - h1_p) / (h2_i - h1_i)
                    s_lo = (l2_p - l1_p) / (l2_i - l1_i)
                    if s_hi < 0 and s_lo < 0 and s_hi < s_lo * 1.15:
                        u_now = h2_p + s_hi * (k - h2_i)
                        u_prev = h2_p + s_hi * (k - 1 - h2_i)
                        w_start_h = h1_p - (l1_p + s_lo * (h1_i - l1_i))
                        w_now_h = u_now - (l2_p + s_lo * (k - l2_i))
                        if w_start_h >= 1.0 * ak and 0.15 * ak <= w_now_h <= 0.75 * w_start_h and c[k] > u_now + 0.05 * ak and c[k - 1] <= u_prev + 0.05 * ak:
                            ok_t = bool(h4_bull[k])
                            _add_signal(by_bar, k, t_ms, "BUY", "FIRED" if ok_t else "NEAR", "Falling Wedge Breakout", "Converging downward wedge broke above upper trendline.", None if ok_t else "4H trend is bearish (EMA20 < EMA50)")
                if r50_k and 12 <= span <= 65 and h2_i > h1_i and l2_i > l1_i and (k - h2_i) <= 18 and (k - l2_i) <= 18:
                    s_hi = (h2_p - h1_p) / (h2_i - h1_i)
                    s_lo = (l2_p - l1_p) / (l2_i - l1_i)
                    if s_hi > 0 and s_lo > 0 and s_lo > s_hi * 1.15:
                        l_now = l2_p + s_lo * (k - l2_i)
                        l_prev = l2_p + s_lo * (k - 1 - l2_i)
                        w_start_h = (h1_p + s_hi * (l1_i - h1_i)) - l1_p
                        w_now_h = (h2_p + s_hi * (k - h2_i)) - l_now
                        if w_start_h >= 1.0 * ak and 0.15 * ak <= w_now_h <= 0.75 * w_start_h and c[k] < l_now - 0.05 * ak and c[k - 1] >= l_prev - 0.05 * ak:
                            late_ny = 17 <= ts[k].hour <= 23
                            ok_bear = not bool(h4_bull[k])
                            miss = "Paused during Late-NY short block (17:00–23:59 UTC)" if late_ny else (None if ok_bear else "4H trend is bullish (EMA20 > EMA50)")
                            _add_signal(by_bar, k, t_ms, "SELL", "FIRED" if (ok_bear and not late_ny) else "NEAR", "Rising Wedge Breakdown", "Converging upward wedge broke below lower trendline.", miss)
            if (sg_k or raw_be_k) and np.isfinite(ak) and ak > 0:
                recent = [(idx, px) for idx, px in known_lows if 4 <= (k - idx) <= 120]
                if len(recent) >= 2:
                    best: list[tuple[int, float]] = []
                    for _, pa in recent:
                        cl = [(ib, pb) for ib, pb in recent if abs(pb - pa) <= 0.60 * ak]
                        if len(cl) >= len(best):
                            best = cl
                    if len(best) >= 2:
                        fl_lo = min(px for _, px in best)
                        fl_hi = max(px for _, px in best)
                        fl_mid = float(np.median([px for _, px in best]))
                        first_i = min(idx for idx, _ in best)
                        if float(np.min(c[first_i:k])) >= fl_lo - 0.35 * ak and l[k] <= fl_hi + 0.25 * ak and c[k] > fl_mid:
                            ok_trend = bool(h4_bull[k])
                            _add_signal(
                                by_bar, k, t_ms, "BUY",
                                "FIRED" if ok_trend else "NEAR",
                                "Multi-Touch Floor Bounce",
                                f"Held 2+ floor touches around {fl_mid:.1f} and bounced with a strong green/engulfing candle.",
                                None if ok_trend else "4H trend is bearish (EMA20 < EMA50)",
                            )

    if instrument == "EUR_USD":
        atr1_eu = _atr14(df1)
        h4_bull_eu = _h4_bull_series(df1, df4)
        # 1. London Asian-Low Breakdown (+ 4H Bear Trend) across the 1H chart
        asia_df = df1[(ts.hour >= 0) & (ts.hour <= 6)]
        asia_lo = {d: float(g["low"].min()) for d, g in asia_df.groupby(asia_df.index.floor("1D")) if len(g) >= 4}
        broke_day: set[pd.Timestamp] = set()
        for k in range(start, n):
            hr = int(ts[k].hour)
            day = ts[k].floor("1D")
            ak = float(atr1_eu[k])
            if day not in asia_lo or day in broke_day or not np.isfinite(ak) or ak <= 0:
                continue
            solid_red_k = (c[k] < o[k]) and ((body[k] / rng[k]) >= 0.55) and (((c[k] - l[k]) / rng[k]) <= 0.25)
            if 7 <= hr <= 11 and solid_red_k and c[k] < asia_lo[day] - 0.05 * ak:
                broke_day.add(day)
                ok_bear = not bool(h4_bull_eu[k])
                _add_signal(
                    by_bar, k, int(ts[k].timestamp() * 1000), "SELL",
                    "FIRED" if ok_bear else "NEAR",
                    "London Asian-Low Breakdown",
                    f"London solid red close below Asian session low ({asia_lo[day]:.5f}).",
                    None if ok_bear else "4H trend is bullish (EMA20 > EMA50)",
                )
        # 2. #12 First-Touch / #15 Body Rejection @ Active 4H Resistance (+ 4H Bear Trend)
        zdf4_s, _, _ = detect_z3_zones(df4[["open", "high", "low", "close"]].astype(float) * 1000.0, lookback=300)
        if zdf4_s is not None and not zdf4_s.empty:
            touched_r: set[tuple[str, float]] = set()
            for k in range(start, n):
                for _, z in zdf4_s.iterrows():
                    if z["status"] != "active" or z["zone_type"] != "resistance":
                        continue
                    zlo, zhi = float(z["zone_low"]) / 1000.0, float(z["zone_high"]) / 1000.0
                    if h[k] >= zlo and l[k] <= zhi:
                        zk = (str(z["first_detected"]), round(zlo, 4))
                        is_first = zk not in touched_r
                        touched_r.add(zk)
                        sr_k = (c[k] < o[k]) and ((body[k] / rng[k]) >= 0.55) and (((c[k] - l[k]) / rng[k]) <= 0.25)
                        if (is_first and c[k] < o[k] and c[k] < zhi) or (o[k] >= zlo and c[k] < zlo and sr_k):
                            ok_bear = not bool(h4_bull_eu[k])
                            _add_signal(
                                by_bar, k, int(ts[k].timestamp() * 1000), "SELL",
                                "FIRED" if ok_bear else "NEAR",
                                "4H Resistance Rejection",
                                f"Rejected active 4H resistance ({zlo:.5f}–{zhi:.5f}).",
                                None if ok_bear else "4H trend is bullish (EMA20 > EMA50)",
                            )

    if instrument == "GBP_JPY":
        atr1_gj = _atr14(df1)
        h4_bull_gj = _h4_bull_series(df1, df4)
        lw_gj = np.minimum(o, c) - l
        sh3_g: list[tuple[int, float]] = []
        sl3_g: list[tuple[int, float]] = []
        sl4_g: list[tuple[int, float]] = []
        pending_wg: list[tuple[int, int, float, float, float, int]] = []
        pend_rej_hi: tuple[int, float] | None = None
        for k in range(max(4, start - 100), n):
            s3 = k - 3
            if s3 >= 3:
                if h[s3] >= np.max(h[s3 - 3 : s3]) and h[s3] > np.max(h[s3 + 1 : s3 + 4]):
                    sh3_g.append((s3, float(h[s3])))
                    sh3_g = sh3_g[-20:]
                if l[s3] <= np.min(l[s3 - 3 : s3]) and l[s3] < np.min(l[s3 + 1 : s3 + 4]):
                    sl3_g.append((s3, float(l[s3])))
                    sl3_g = sl3_g[-20:]
            hh_hl_k = len(sh3_g) >= 2 and len(sl3_g) >= 2 and sh3_g[-1][1] > sh3_g[-2][1] and sl3_g[-1][1] > sl3_g[-2][1]
            s4 = k - 4
            ak = float(atr1_gj[k])
            if s4 >= 4 and np.isfinite(ak) and ak > 0:
                lv4 = float(l[s4])
                if lv4 <= float(np.min(l[s4 - 4 : s4])) and lv4 < float(np.min(l[s4 + 1 : s4 + 5])):
                    for l1_i, l1_p in reversed(sl4_g):
                        gap = s4 - l1_i
                        if gap < 6:
                            continue
                        if gap > 72:
                            break
                        if abs(lv4 - l1_p) <= 0.50 * ak:
                            neck = float(np.max(h[l1_i : s4 + 1]))
                            if (neck - min(l1_p, lv4)) >= 0.80 * ak and float(np.min(l[l1_i : s4 + 1])) >= min(l1_p, lv4) - 0.20 * ak:
                                pending_wg.append((l1_i, s4, l1_p, lv4, neck, k + 36))
                                break
                    sl4_g.append((s4, lv4))
                    sl4_g = sl4_g[-25:]
            if not np.isfinite(ak) or ak <= 0:
                continue
            still_wg = []
            broke_wg = False
            for item in pending_wg:
                l1_i, l2_i, p1, p2, neck, exp = item
                if k > exp or l[k] < min(p1, p2) - 0.20 * ak:
                    continue
                if c[k] > neck + 0.05 * ak and c[k - 1] <= neck + 0.05 * ak:
                    broke_wg = True
                    continue
                still_wg.append(item)
            pending_wg = still_wg
            if k >= start and broke_wg and c[k] > o[k] and (body[k] / rng[k]) >= 0.55 and ((h[k] - c[k]) / rng[k]) <= 0.30:
                ok_g = bool(h4_bull_gj[k]) and hh_hl_k
                _add_signal(by_bar, k, int(ts[k].timestamp() * 1000), "BUY", "FIRED" if ok_g else "NEAR", "Double Bottom Breakout", "1H double bottom closed above neckline.", None if ok_g else "Requires 4H uptrend + 1H HH/HL structure")
            if pend_rej_hi is not None:
                rj_i, rj_h = pend_rej_hi
                if k == rj_i + 1 and k >= start and c[k] > rj_h and c[k] > o[k]:
                    if bool(h4_bull_gj[k]) and hh_hl_k:
                        _add_signal(by_bar, k, int(ts[k].timestamp() * 1000), "BUY", "FIRED", "Support Sweep & Reclaim", "Swept prior 1H support, reclaimed, and broke rejection high in 4H uptrend.")
                pend_rej_hi = None
            for sup_i, sup_px in reversed(sl4_g):
                if (k - sup_i) > 96:
                    break
                if l[k] < sup_px - 0.05 * ak and c[k] > sup_px and (lw_gj[k] / rng[k]) >= 0.40:
                    pend_rej_hi = (k, float(h[k]))
                    break

    if allow_sell:
        for k in range(start, n):
            t_ms = int(ts[k].timestamp() * 1000)
            b_pct = body[k] / rng[k]
            low_12 = float(np.min(l[max(0, k - 12) : k]))
            late_ny = block_late_ny and (17 <= ts[k].hour <= 23)
            z4_any = _touch_zone_info(l[k], h[k], zdf4, None, tol4)
            if not z4_any:
                continue  # NEVER mark naked engulfings with no 4H zone!
            if c[k] < o[k] and pc[k] > po[k] and o[k] >= pc[k] and c[k] <= po[k] and b_pct >= 0.55:
                broke_12 = c[k] < low_12
                if broke_12:
                    _add_signal(
                        by_bar, k, t_ms, "SELL", "NEAR" if late_ny else "FIRED",
                        "Rule 3B Breakdown at 4H Zone",
                        f"Big bearish engulfing broke the 12H low at active 4H {z4_any['type']} ({z4_any['low']:.{dp}f}–{z4_any['high']:.{dp}f}).",
                        "Paused during Late-NY short block (17:00–23:59 UTC)" if late_ny else None,
                    )
                else:
                    _add_signal(
                        by_bar, k, t_ms, "SELL", "NEAR",
                        "Bearish Engulfing at 4H Zone (Almost)",
                        f"Strong bearish engulfing at active 4H {z4_any['type']}.",
                        "Did not close below the 12-hour low",
                    )

    zones = _extract_active_zones(zdf4, "4H")
    watching: list[str] = []
    if block_late_ny and 17 <= ts[-1].hour <= 23:
        watching.append("Late-NY short pause active (17:00–23:59 UTC).")
    watching.extend(_nearest_zones_note(float(c[-1]), zones, dp))

    _attach_outcomes(instrument, df1, by_bar)
    markers = [by_bar[k] for k in sorted(by_bar.keys())]
    radar = {
        "trend": f"4H {'Uptrend' if h4_bull_now else 'Downtrend'} (EMA20 {e20:.{dp}f} vs EMA50 {e50:.{dp}f})",
        "trend_bull": h4_bull_now,
        "watching": watching[:3],
        "latest": markers[-1] if markers else None,
    }
    return {"markers": markers, "zones": zones, "radar": radar}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="XAU_USD")
    ap.add_argument("--bars", type=int, default=240)
    args = ap.parse_args()

    from src.zones.capital_candles import has_capital_credentials
    if not has_capital_credentials():
        print(json.dumps({"ok": False, "error": "Capital.com credentials missing (CAPITAL_API_KEY, CAPITAL_IDENTIFIER, CAPITAL_PASSWORD)"}))
        return

    inst = args.symbol.upper()
    df1 = fetch_oanda_candles(inst, "H1", max(600, min(990, args.bars + 100)), "")
    df4 = fetch_oanda_candles(inst, "H4", 800, "")

    if inst == "XAU_USD":
        res = scan_gold(df1, df4, scan_bars=args.bars)
    else:
        res = scan_forex_or_index(inst, df1, df4, scan_bars=args.bars)

    print(json.dumps({"ok": True, "symbol": inst, **res}))


if __name__ == "__main__":
    main()
