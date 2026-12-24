"""Live Strictly-Causal Evaluator for the Audited 6-System Pure Rule-Based Engine (Gold + EUR/USD).

Zero ML, zero look-ahead. Fetches completed OANDA Practice candles directly via REST API and
evaluates all 6 audited systems on the latest completed candle:
  1. GOLD_SELL_4SIG  : 1H H&S + #15 Body + #12 First-Touch + Master BE @ Active 4H Zones (2x on >=2 agree)
  2. GOLD_BUY_A_ENG  : 1H Solid BE @ Active 1H Support (35% Pullback Limit) OR Breaking 1H Res (Market)
  3. GOLD_BUY_B_REJ  : 1H #15 Body Rejection (Market) OR #12 First-Touch (35% Pullback Limit) @ 1H Support
  4. GOLD_BUY_C_WICK : Tiered 15m Downward Long Rejection Wicks + 4H Bull Trend (2.0x / 1.0x / 0.75x / 0.50x)
  5. GOLD_BUY_D_IHS  : 1H Inverse H&S Breakout + 4H Bull Trend (Market)
  6. EURUSD_SELL_D3B : Setup D (Active 4H Support Breakdown) OR Rule 3B (Big 1H BE Breaking 12H Low @ 4H Zone)

Outputs a single JSON payload to stdout for OandaDemoTrader.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from src.zones.h4_sr_engine import ZoneConfig, detect_h4_zones_at, detect_swing_points, detect_z3_zones
from src.zones.head_and_shoulders import HSConfig, detect_head_and_shoulders
from src.zones.inverse_head_and_shoulders import IHSConfig, detect_inverse_head_and_shoulders
from src.zones.test_8_sell_setups import _touch_zone, compute_1h_indicators
from src.zones.test_eurusd_bull_bos import build_bos_mask
from src.zones.test_eurusd_end_of_trend_ihs import detect_end_of_trend_ihs
from src.zones.test_eurusd_sellside_sweep import build_sweep_mask


OANDA_PRACTICE_BASE = "https://api-fxpractice.oanda.com/v3"


def fetch_oanda_candles(instrument: str, granularity: str, count: int, token: str) -> pd.DataFrame:
    """Fetch strictly completed OHLC mid candles from OANDA Practice API."""
    url = (
        f"{OANDA_PRACTICE_BASE}/instruments/{instrument}/candles"
        f"?granularity={granularity}&count={count}&price=M"
    )
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            "User-Agent": "aurum-6system-rule-engine/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    rows = []
    for item in payload.get("candles", []):
        if not item.get("complete", False):
            continue
        mid = item.get("mid", {})
        rows.append({
            "time": pd.Timestamp(item["time"]).tz_convert("UTC"),
            "open": float(mid["o"]),
            "high": float(mid["h"]),
            "low": float(mid["l"]),
            "close": float(mid["c"]),
        })
    if not rows:
        raise RuntimeError(f"No completed candles returned for {instrument} {granularity}")
    df = pd.DataFrame(rows).set_index("time").sort_index()
    return df[~df.index.duplicated(keep="last")]


def _atr14(df: pd.DataFrame) -> np.ndarray:
    h = df["high"].values.astype(float)
    l = df["low"].values.astype(float)
    c = df["close"].values.astype(float)
    p_c = np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - p_c), np.abs(l - p_c)))
    return pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values


def _h4_ema_bull(df4: pd.DataFrame) -> bool:
    c4 = df4["close"].astype(float)
    ema20 = float(c4.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(c4.ewm(span=50, adjust=False).mean().iloc[-1])
    return ema20 > ema50


def evaluate_gold_sell(df1: pd.DataFrame, df4: pd.DataFrame, zdf4: pd.DataFrame, atr4: float) -> dict[str, Any] | None:
    """System 1: Exact Original 4-Signal Gold SELL Engine on latest completed 1H bar."""
    ind = compute_1h_indicators(df1, df4)
    o, h, l, c, ts = ind["o"], ind["h"], ind["l"], ind["c"], ind["ts"]
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    i = len(df1) - 1

    # Signal 1: 1H Head & Shoulders
    hs = detect_head_and_shoulders(df1, HSConfig(4, 4))
    s_hs = np.zeros(len(df1), dtype=bool)
    hs_rs_sl: dict[int, float] = {}
    if not hs.empty:
        for _, p in hs.iterrows():
            bi = int(p["break_idx"])
            s_hs[bi] = True
            hs_rs_sl[bi] = float(p["rs_price"]) + 0.20 * float(p["atr_at_break"])

    # Signals 2 (#15 Body), 3 (#12 First-Touch), 4 (Master BE @ Active 4H Zone)
    s_r15 = np.zeros(len(df1), dtype=bool)
    s_r12 = np.zeros(len(df1), dtype=bool)
    s_be = np.zeros(len(df1), dtype=bool)

    if not zdf4.empty and np.isfinite(atr4):
        tol = 0.20 * atr4
        # Scan recent 300 bars to know which resistance zones were already touched
        start_scan = max(50, len(df1) - 300)
        touched: set[tuple[str, float]] = set()
        for k in range(start_scan, len(df1)):
            for _, z in zdf4.iterrows():
                if z["status"] != "active":
                    continue
                z_lo, z_hi = float(z["zone_low"]), float(z["zone_high"])
                if k >= i - 3 and ind["be"][k] and _touch_zone(k, ind, z, tol):
                    s_be[k] = True
                if z["zone_type"] == "resistance" and h[k] >= z_lo and l[k] <= z_hi:
                    zk = (str(z["first_detected"]), round(z_lo, 0))
                    is_first = zk not in touched
                    touched.add(zk)
                    if k >= i - 3:
                        if is_first and c[k] < o[k] and c[k] < z_hi:
                            s_r12[k] = True
                        if (
                            o[k] >= z_lo
                            and c[k] < z_lo
                            and c[k] < o[k]
                            and (body[k] / rng[k]) >= 0.55
                            and ((c[k] - l[k]) / rng[k]) <= 0.25
                        ):
                            s_r15[k] = True

    fired = [k for k, m in [("HS", s_hs), ("R15", s_r15), ("R12", s_r12), ("BE", s_be)] if m[i]]
    if not fired:
        return None

    lo_w = max(0, i - 3)
    n_recent = sum(1 for m in (s_hs, s_r15, s_r12, s_be) if np.any(m[lo_w : i + 1]))
    mult = 2.0 if n_recent >= 2 else 1.0
    entry = float(c[i])
    if fired == ["HS"]:
        sd = hs_rs_sl[i] - entry
        if not np.isfinite(sd) or sd < 1.5 or sd > entry * 0.05:
            return None
    else:
        sd = entry * 0.0060

    sl = round(entry + sd, 2)
    tp = round(entry - 2.50 * sd, 2)
    bar_iso = ts[i].isoformat()
    return {
        "id": f"rule-GOLD_SELL_4SIG-{bar_iso}",
        "system": "GOLD_SELL_4SIG",
        "instrument": "XAU_USD",
        "decision": "SELL",
        "order_type": "MARKET",
        "limit_price": None,
        "gtd_hours": None,
        "entry_price": round(entry, 2),
        "stop_loss": sl,
        "take_profit": tp,
        "partial_tp_r": 0.70,
        "max_hold_hours": 72,
        "risk_multiplier": mult,
        "bar_time": bar_iso,
        "reason": f"Gold SELL 4-Signal ({'+'.join(fired)}, {mult:.1f}x size) on 1H bar {bar_iso}.",
    }


def evaluate_gold_buy_h1(
    df1: pd.DataFrame, zdf1: pd.DataFrame, atr1_z: float, h4_bull: bool
) -> list[dict[str, Any]]:
    """Evaluate Gold BUY System A (Engulfing), B (Rejections), and D (Inverse H&S) on latest closed 1H bar."""
    o = df1["open"].values.astype(float)
    h = df1["high"].values.astype(float)
    l = df1["low"].values.astype(float)
    c = df1["close"].values.astype(float)
    ts = df1.index
    p_o, p_c = np.roll(o, 1), np.roll(c, 1)
    atr1 = _atr14(df1)
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    solid_be = (p_c < p_o) & (c > o) & (o <= p_c + 0.15) & (c >= p_o) & ((body / rng) >= 0.60) & (((h - c) / rng) <= 0.25)

    i = len(df1) - 1
    bar_iso = ts[i].isoformat()
    cands: list[dict[str, Any]] = []

    m_a1 = m_a2 = m_b1 = m_b2 = False
    if not zdf1.empty and np.isfinite(atr1_z):
        tol = 0.25 * atr1_z
        touched_sup: set[tuple[str, float]] = set()
        start_scan = max(50, len(df1) - 250)
        for k in range(start_scan, len(df1)):
            for _, z in zdf1.iterrows():
                if z["status"] != "active":
                    continue
                zl, zh = float(z["zone_low"]), float(z["zone_high"])
                zt = z["zone_type"]
                t_ex = (l[k] <= zh) and (h[k] >= zl)
                if zt == "support" and t_ex:
                    zk = (str(z["first_detected"]), round(zl, 0))
                    is_first = zk not in touched_sup
                    touched_sup.add(zk)
                    if k == i:
                        if is_first and (c[k] > o[k]) and (c[k] > zl) and (((c[k] - l[k]) / rng[k]) >= 0.50):
                            m_b2 = True
                        if (o[k] <= zh) and (c[k] > zh) and (c[k] > o[k]) and ((body[k] / rng[k]) >= 0.55) and (((h[k] - c[k]) / rng[k]) <= 0.25):
                            m_b1 = True
                if k == i:
                    t_buf = (l[k] <= zh + tol) and (h[k] >= zl - tol)
                    if zt == "support" and solid_be[k] and t_buf:
                        m_a1 = True
                    if zt == "resistance" and solid_be[k] and t_buf and c[k] > (zh + 0.10 * atr1[k]):
                        m_a2 = True

    def make_fast_buy(sys_id: str, mode: str, tag: str) -> dict[str, Any]:
        if mode == "LIMIT":
            ent = round(float(c[i] - 0.35 * (c[i] - o[i])), 2)
        else:
            ent = round(float(c[i]), 2)
        sd = ent * 0.0040
        return {
            "id": f"rule-{sys_id}-{bar_iso}",
            "system": sys_id,
            "instrument": "XAU_USD",
            "decision": "BUY",
            "order_type": mode,
            "limit_price": ent if mode == "LIMIT" else None,
            "gtd_hours": 4 if mode == "LIMIT" else None,
            "entry_price": ent,
            "stop_loss": round(ent - sd, 2),
            "take_profit": round(ent + ent * 0.0060, 2),
            "partial_tp_r": 0.625,  # +0.25% / 0.40% SL = +0.625R
            "max_hold_hours": 24,
            "risk_multiplier": 1.0,
            "bar_time": bar_iso,
            "reason": f"{tag} on 1H bar {bar_iso}.",
        }

    if m_a2:
        cands.append(make_fast_buy("GOLD_BUY_A_ENG", "MARKET", "Gold BUY A2 (Solid 1H BE Breaking 1H Resistance)"))
    elif m_a1:
        cands.append(make_fast_buy("GOLD_BUY_A_ENG", "LIMIT", "Gold BUY A1 (Solid 1H BE @ 1H Support, 35% Pullback Limit)"))

    if m_b1:
        cands.append(make_fast_buy("GOLD_BUY_B_REJ", "MARKET", "Gold BUY B1 (#15 Body Rejection @ 1H Support)"))
    elif m_b2:
        cands.append(make_fast_buy("GOLD_BUY_B_REJ", "LIMIT", "Gold BUY B2 (#12 First-Touch @ Fresh 1H Support, 35% Limit)"))

    # System D: 1H Inverse H&S Breakout + 4H Bull Trend
    if h4_bull:
        ihs_df = detect_inverse_head_and_shoulders(df1, IHSConfig(swing_left=4, swing_right=4, max_breakout_wait=48))
        if not ihs_df.empty and int(ihs_df["break_idx"].iloc[-1]) == i:
            ent = round(float(c[i]), 2)
            sd = ent * 0.0060
            cands.append({
                "id": f"rule-GOLD_BUY_D_IHS-{bar_iso}",
                "system": "GOLD_BUY_D_IHS",
                "instrument": "XAU_USD",
                "decision": "BUY",
                "order_type": "MARKET",
                "limit_price": None,
                "gtd_hours": None,
                "entry_price": ent,
                "stop_loss": round(ent - sd, 2),
                "take_profit": round(ent + ent * 0.0120, 2),
                "partial_tp_r": 0.70,  # +0.42% / 0.60% SL = +0.70R
                "max_hold_hours": 48,
                "risk_multiplier": 1.0,
                "bar_time": bar_iso,
                "reason": f"Gold BUY D (1H Inverse H&S Breakout + 4H Bull Trend) on 1H bar {bar_iso}.",
            })

        # System E: 1H W-Pattern (Double-Bottom) Neckline Breakout + Solid Green + 4H Bull Trend (0.50x reduced lot)
        strong_green_i = (c[i] > o[i]) and ((body[i] / rng[i]) >= 0.60) and (((h[i] - c[i]) / rng[i]) <= 0.25)
        if strong_green_i and np.isfinite(atr1[i]) and atr1[i] > 0:
            # Strictly causal 4L/4R swing lows over recent 140 bars
            scan_start = max(4, i - 140)
            known_lows: list[tuple[int, float]] = []
            pending_w: list[tuple[int, int, float, float, float, int]] = []
            for k in range(scan_start, i + 1):
                # Swing low at s_idx = k - 4 is confirmed at bar k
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
                broke_on_k = False
                for item in pending_w:
                    l1_idx, l2_idx, l1_px, l2_px, neck, exp_idx = item
                    if k > exp_idx:
                        continue
                    if l[k] < min(l1_px, l2_px) - 0.15 * ak:
                        continue
                    if c[k] > neck + 0.05 * ak and c[k - 1] <= neck + 0.05 * ak:
                        broke_on_k = True
                        continue
                    still_pending.append(item)
                pending_w = still_pending

                if k == i and broke_on_k:
                    w_sig = make_fast_buy(
                        "GOLD_BUY_E_WBREAK",
                        "MARKET",
                        "Gold BUY E (1H W-Pattern Neckline Breakout + Solid Green + 4H Bull Trend, 0.5x reduced size)",
                    )
                    w_sig["risk_multiplier"] = 0.50
                    cands.append(w_sig)

    return cands


def evaluate_gold_buy_c_wicks(
    df15: pd.DataFrame, zdf1: pd.DataFrame, atr1_z: float, zdf4: pd.DataFrame, atr4_z: float, h4_bull: bool
) -> dict[str, Any] | None:
    """System C: Tiered 15m Downward Long Rejection Wicks + 4H Bull Trend."""
    if not h4_bull:
        return None
    o = df15["open"].values.astype(float)
    h = df15["high"].values.astype(float)
    l = df15["low"].values.astype(float)
    c = df15["close"].values.astype(float)
    ts = df15.index
    atr = _atr14(df15)
    rng = np.maximum(h - l, 1e-6)
    lw = np.minimum(o, c) - l
    i = len(df15) - 1
    is_green = bool(c[i] > o[i])

    def count_recent_wicks(zdf: pd.DataFrame, az: float) -> tuple[bool, int]:
        if zdf.empty or not np.isfinite(az):
            return False, 0
        tol = 0.25 * az
        start = max(20, i - 19)
        cnt = 0
        last_hit = False
        for k in range(start, i + 1):
            if not ((lw[k] / rng[k]) >= 0.40 and lw[k] >= 0.35 * atr[k]):
                continue
            hit = False
            for _, z in zdf.iterrows():
                if z["status"] == "active" and z["zone_type"] == "support":
                    zl, zh = float(z["zone_low"]), float(z["zone_high"])
                    if (l[k] <= zh + tol) and (h[k] >= zl - tol) and (c[k] >= zl - 0.05 * az):
                        hit = True
                        break
            if hit:
                cnt += 1
                if k == i:
                    last_hit = True
        return last_hit, cnt

    hit4, cnt4 = count_recent_wicks(zdf4, atr4_z)
    hit1, cnt1 = count_recent_wicks(zdf1, atr1_z)

    tier_label = None
    mult = 0.0
    if hit4 and cnt4 >= 4 and is_green:
        tier_label, mult = f"Tier 1 ({cnt4} Green Wicks @ 4H Support)", 2.0
    elif hit1 and cnt1 >= 5 and is_green:
        tier_label, mult = f"Tier 2 ({cnt1} Green Wicks @ 1H Support)", 1.0
    elif hit1 and cnt1 >= 4:
        tier_label, mult = f"Tier 4 ({cnt1} Wicks @ 1H Support)", 0.50
    elif hit1 and cnt1 >= 3:
        tier_label, mult = f"Tier 3 ({cnt1} Wicks @ 1H Support)", 0.75

    if tier_label is None:
        return None

    ent = round(float(c[i]), 2)
    sd = ent * 0.0040
    bar_iso = ts[i].isoformat()
    return {
        "id": f"rule-GOLD_BUY_C_WICK-{bar_iso}",
        "system": "GOLD_BUY_C_WICK",
        "instrument": "XAU_USD",
        "decision": "BUY",
        "order_type": "MARKET",
        "limit_price": None,
        "gtd_hours": None,
        "entry_price": ent,
        "stop_loss": round(ent - sd, 2),
        "take_profit": round(ent + ent * 0.0060, 2),
        "partial_tp_r": 0.625,
        "max_hold_hours": 24,
        "risk_multiplier": mult,
        "bar_time": bar_iso,
        "reason": f"Gold BUY C {tier_label} + 4H Bull Trend ({mult:.2f}x size) on 15m bar {bar_iso}.",
    }


def evaluate_eurusd_sell(eu1: pd.DataFrame, eu4: pd.DataFrame) -> dict[str, Any] | None:
    """System 6: Exact Original EUR/USD Setup D + Rule 3B SELL Engine (strict 3-swing Z0 4H zones: 73.7% WR, PF 2.02)."""
    eu4_s = eu4[["open", "high", "low", "close"]].astype(float) * 1000.0
    eu1_s = eu1[["open", "high", "low", "close"]].astype(float) * 1000.0

    cfg = ZoneConfig(swing_left=6, swing_right=6, min_swings_per_zone=3, cluster_eps_atr=0.35, max_cluster_width_atr=0.70, lookback_bars=min(1000, len(eu4_s) - 1))
    zdf4, _, win4 = detect_h4_zones_at(eu4_s, as_of_idx=len(eu4_s) - 1, cfg=cfg)
    atr4 = float(win4["atr_14"].iloc[-1])
    if zdf4.empty or not np.isfinite(atr4):
        return None

    o, h, l, c = eu1_s["open"].values, eu1_s["high"].values, eu1_s["low"].values, eu1_s["close"].values
    ts = eu1_s.index
    p_o, p_h, p_l, p_c = np.roll(o, 1), np.roll(h, 1), np.roll(l, 1), np.roll(c, 1)
    atr1 = _atr14(eu1_s)
    body = np.abs(c - o)
    rng = np.maximum(h - l, 1e-6)
    med_b = pd.Series(body).rolling(20).median().shift(1).values
    sl12 = pd.Series(l).rolling(12).min().shift(1).values

    i = len(eu1_s) - 1
    is_be = bool((p_c[i] > p_o[i]) and (c[i] < o[i]) and (o[i] >= p_c[i] - 0.05) and (c[i] <= p_o[i]))
    if not is_be:
        return None

    tol = 0.20 * atr4
    at_h4 = False
    at_h4_sup_break = False
    for _, z in zdf4.iterrows():
        if z["status"] != "active":
            continue
        if max(h[i], p_h[i]) >= (z["zone_low"] - tol) and min(l[i], p_l[i]) <= (z["zone_high"] + tol):
            at_h4 = True
            if z["zone_type"] == "support" and c[i] < (z["zone_low"] - 0.10 * atr1[i]):
                at_h4_sup_break = True

    is_rule_3b = bool(
        at_h4
        and (body[i] >= 1.2 * med_b[i])
        and (((c[i] - l[i]) / rng[i]) <= 0.20)
        and (c[i] < (sl12[i] - 0.10 * atr1[i]))
    )
    if not (at_h4_sup_break or is_rule_3b):
        return None

    entry = float(eu1["close"].iloc[-1])
    sd = entry * 0.0025
    td = entry * 0.00625
    bar_iso = ts[i].isoformat()
    tag = "Setup D + Rule 3B" if (at_h4_sup_break and is_rule_3b) else ("Setup D (4H Support Break)" if at_h4_sup_break else "Rule 3B (Big 1H BE Breaking 12H Low)")
    return {
        "id": f"rule-EURUSD_SELL_D3B-{bar_iso}",
        "system": "EURUSD_SELL_D3B",
        "instrument": "EUR_USD",
        "decision": "SELL",
        "order_type": "MARKET",
        "limit_price": None,
        "gtd_hours": None,
        "entry_price": round(entry, 5),
        "stop_loss": round(entry + sd, 5),
        "take_profit": round(entry - td, 5),
        "partial_tp_r": 1.0,
        "max_hold_hours": 72,
        "risk_multiplier": 1.0,
        "bar_time": bar_iso,
        "reason": f"EUR/USD SELL {tag} on 1H bar {bar_iso}.",
    }


def evaluate_eurusd_sell_extras(eu1: pd.DataFrame, eu15: pd.DataFrame, eu4: pd.DataFrame) -> list[dict[str, Any]]:
    """Audited EUR/USD Institutional SELL Rules (+ 4H Bear Trend):
      1. EURUSD_SELL_H4_REJ: 1H #12 First-Touch + #15 Body Rejection @ Active 4H Resistance -> 1.25x lot (89.5% WR, PF 7.10)
      2. EURUSD_SELL_15M_H4RES: 15m #12/#15/Sweep+BE @ Active 4H Resistance -> 1.25x lot (86.4% WR, PF 4.65)
      3. EURUSD_SELL_15M_LON_ASIA: 15m London 07:00-10:00 UTC Asian-Low Break + Solid BE -> 1.00x lot (66.4% WR, PF 1.44)
    Exit: 0.25% SL, 50% off @ +0.70R + BE, 2.5R TP, 72h max hold.
    """
    eu4_s = eu4[["open", "high", "low", "close"]].astype(float) * 1000.0
    if _h4_ema_bull(eu4_s):  # Require 4H Bear Trend (EMA20 < EMA50)
        return []

    zdf4, _, _ = detect_z3_zones(eu4_s, lookback=300)
    res_zones: list[tuple[float, float, str]] = []
    if zdf4 is not None and not zdf4.empty:
        for _, z in zdf4.iterrows():
            if z["status"] == "active" and z["zone_type"] == "resistance":
                res_zones.append((float(z["zone_low"]) / 1000.0, float(z["zone_high"]) / 1000.0, str(z["first_detected"])))

    out: list[dict[str, Any]] = []

    def make_eu_sell(sys_id: str, mult: float, entry: float, bar_iso: str, tag: str) -> dict[str, Any]:
        sd = entry * 0.0025
        return {
            "id": f"rule-{sys_id}-{bar_iso}",
            "system": sys_id,
            "instrument": "EUR_USD",
            "decision": "SELL",
            "order_type": "MARKET",
            "limit_price": None,
            "gtd_hours": None,
            "entry_price": round(entry, 5),
            "stop_loss": round(entry + sd, 5),
            "take_profit": round(entry - 2.50 * sd, 5),
            "partial_tp_r": 0.70,
            "max_hold_hours": 72,
            "risk_multiplier": mult,
            "bar_time": bar_iso,
            "reason": f"{tag} ({mult:.2f}x lot) on bar {bar_iso}.",
        }

    # --- 1. EURUSD_SELL_H4_REJ (1H #12 First-Touch + #15 Body Rejection @ Active 4H Res) ---
    if res_zones and len(eu1) >= 20:
        o1, h1, l1, c1 = eu1["open"].values.astype(float), eu1["high"].values.astype(float), eu1["low"].values.astype(float), eu1["close"].values.astype(float)
        rng1 = np.maximum(h1 - l1, 1e-6)
        body1 = np.abs(c1 - o1)
        i1 = len(eu1) - 1
        touched_1h: set[tuple[str, float]] = set()
        for k in range(max(0, i1 - 240), i1 + 1):
            for zlo, zhi, fdet in res_zones:
                if h1[k] >= zlo and l1[k] <= zhi:
                    zk = (fdet, round(zlo, 4))
                    is_first = zk not in touched_1h
                    touched_1h.add(zk)
                    if k == i1:
                        solid_red_1h = (c1[k] < o1[k]) and ((body1[k] / rng1[k]) >= 0.55) and (((c1[k] - l1[k]) / rng1[k]) <= 0.25)
                        is_r12 = is_first and (c1[k] < o1[k]) and (c1[k] < zhi)
                        is_r15 = (o1[k] >= zlo) and (c1[k] < zlo) and solid_red_1h
                        if is_r12 or is_r15:
                            tag = "EUR/USD SELL (1H #12+#15 @ Active 4H Res + 4H Bear)" if (is_r12 and is_r15) else ("EUR/USD SELL (1H #12 First-Touch @ 4H Res + 4H Bear)" if is_r12 else "EUR/USD SELL (1H #15 Body Rejection @ 4H Res + 4H Bear)")
                            out.append(make_eu_sell("EURUSD_SELL_H4_REJ", 1.25, float(c1[i1]), eu1.index[i1].isoformat(), tag))
                            break

    # --- 2 & 3. 15M Rules: EURUSD_SELL_15M_H4RES (C7) & EURUSD_SELL_15M_LON_ASIA (C1) ---
    if len(eu15) >= 30:
        o15, h15, l15, c15 = eu15["open"].values.astype(float), eu15["high"].values.astype(float), eu15["low"].values.astype(float), eu15["close"].values.astype(float)
        rng15 = np.maximum(h15 - l15, 1e-6)
        body15 = np.abs(c15 - o15)
        ts15 = eu15.index
        i15 = len(eu15) - 1
        # Check if previous 15m bar (i15 - 1) was the signal BE candle and current closed bar (i15) broke below its low
        p = i15 - 1
        if p >= 1 and l15[i15] < l15[p] and h15[i15] <= h15[p]:
            be_raw_p = (c15[p - 1] > o15[p - 1]) and (c15[p] < o15[p]) and (o15[p] >= c15[p - 1] - 0.00003) and (c15[p] <= o15[p - 1])
            be_solid_p = be_raw_p and ((body15[p] / rng15[p]) >= 0.55) and (((c15[p] - l15[p]) / rng15[p]) <= 0.25)

            # C7: 15m #12/#15/Sweep+BE @ Active 4H Resistance
            if be_raw_p and res_zones:
                hi_pair = max(h15[p], h15[p - 1])
                touched_15: set[tuple[str, float]] = set()
                for k in range(max(0, p - 240), p):
                    for zlo, zhi, fdet in res_zones:
                        if h15[k] >= zlo and l15[k] <= zhi:
                            touched_15.add((fdet, round(zlo, 4)))
                for zlo, zhi, fdet in res_zones:
                    if hi_pair >= zlo and l15[p] <= zhi and c15[p] < zhi:
                        is_first = (fdet, round(zlo, 4)) not in touched_15
                        swept = hi_pair > zhi + 0.00002 or (o15[p] >= zlo and c15[p] < zlo)
                        if is_first or (swept and be_raw_p) or (o15[p] >= zlo and c15[p] < zlo and be_solid_p):
                            out.append(make_eu_sell("EURUSD_SELL_15M_H4RES", 1.25, float(c15[i15]), ts15[i15].isoformat(), "EUR/USD SELL (15m #12/#15/Sweep+BE @ Active 4H Res + 4H Bear)"))
                            break

            # C1: 15m London 07:00-10:00 UTC Asian-Low Break + Solid BE
            hr_p = int(ts15[p].hour)
            if be_solid_p and 7 <= hr_p <= 10:
                day_p = ts15[p].floor("1D")
                asia_bars = eu15[(ts15.floor("1D") == day_p) & (ts15.hour >= 0) & (ts15.hour <= 6)]
                if len(asia_bars) >= 12:
                    asia_lo = float(asia_bars["low"].min())
                    if c15[p] < asia_lo - 0.00005 and o15[p] >= asia_lo - 0.0005:
                        out.append(make_eu_sell("EURUSD_SELL_15M_LON_ASIA", 1.00, float(c15[i15]), ts15[i15].isoformat(), "EUR/USD SELL (15m London 07-10 Asian-Low Break + Solid BE + 4H Bear)"))

    return out


def evaluate_gbpjpy_sell(gj1: pd.DataFrame, gj4: pd.DataFrame) -> dict[str, Any] | None:
    """System 7: Audited GBP/JPY Setup D + Rule 3B SELL (strict 3-swing Z0 4H zones)."""
    gj4_s = gj4[["open", "high", "low", "close"]].astype(float) * 10.0
    gj1_s = gj1[["open", "high", "low", "close"]].astype(float) * 10.0

    cfg = ZoneConfig(swing_left=6, swing_right=6, min_swings_per_zone=3, cluster_eps_atr=0.35, max_cluster_width_atr=0.70, lookback_bars=min(1000, len(gj4_s) - 1))
    zdf4, _, win4 = detect_h4_zones_at(gj4_s, as_of_idx=len(gj4_s) - 1, cfg=cfg)
    atr4 = float(win4["atr_14"].iloc[-1])
    if zdf4.empty or not np.isfinite(atr4):
        return None

    o, h, l, c = gj1_s["open"].values, gj1_s["high"].values, gj1_s["low"].values, gj1_s["close"].values
    ts = gj1_s.index
    p_o, p_h, p_l, p_c = np.roll(o, 1), np.roll(h, 1), np.roll(l, 1), np.roll(c, 1)
    atr1 = _atr14(gj1_s)
    body = np.abs(c - o)
    rng = np.maximum(h - l, 1e-6)
    med_b = pd.Series(body).rolling(20).median().shift(1).values
    sl12 = pd.Series(l).rolling(12).min().shift(1).values

    i = len(gj1_s) - 1
    is_be = bool((p_c[i] > p_o[i]) and (c[i] < o[i]) and (o[i] >= p_c[i] - 0.05) and (c[i] <= p_o[i]))
    if not is_be:
        return None

    tol = 0.20 * atr4
    at_h4 = False
    at_h4_sup_break = False
    for _, z in zdf4.iterrows():
        if z["status"] != "active":
            continue
        if max(h[i], p_h[i]) >= (z["zone_low"] - tol) and min(l[i], p_l[i]) <= (z["zone_high"] + tol):
            at_h4 = True
            if z["zone_type"] == "support" and c[i] < (z["zone_low"] - 0.10 * atr1[i]):
                at_h4_sup_break = True

    is_rule_3b = bool(
        at_h4
        and (body[i] >= 1.2 * med_b[i])
        and (((c[i] - l[i]) / rng[i]) <= 0.20)
        and (c[i] < (sl12[i] - 0.10 * atr1[i]))
    )
    if not (at_h4_sup_break or is_rule_3b):
        return None

    entry = float(gj1["close"].iloc[-1])
    sd = entry * 0.0045
    td = 2.50 * sd
    bar_iso = ts[i].isoformat()
    tag = "Setup D + Rule 3B" if (at_h4_sup_break and is_rule_3b) else ("Setup D (4H Support Break)" if at_h4_sup_break else "Rule 3B (Big 1H BE Breaking 12H Low)")
    return {
        "id": f"rule-GBPJPY_SELL_D3B-{bar_iso}",
        "system": "GBPJPY_SELL_D3B",
        "instrument": "GBP_JPY",
        "decision": "SELL",
        "order_type": "MARKET",
        "limit_price": None,
        "gtd_hours": None,
        "entry_price": round(entry, 3),
        "stop_loss": round(entry + sd, 3),
        "take_profit": round(entry - td, 3),
        "partial_tp_r": 0.70,
        "max_hold_hours": 72,
        "risk_multiplier": 1.0,
        "bar_time": bar_iso,
        "reason": f"GBP/JPY SELL {tag} on 1H bar {bar_iso}.",
    }


def evaluate_gbpjpy_buy(gj1: pd.DataFrame, gj4: pd.DataFrame) -> list[dict[str, Any]]:
    """Audited GBP/JPY 2-Rule BUY Combo (74.0% WR, PF 2.47, +43.0R, 7/7 yrs green):
    Both require GBP/JPY filters: 4H EMA20 > EMA50 + 1H HH/HL bullish structure.
      1. GBPJPY_BUY_W: 1H Double Bottom neckline break (solid green) -> 1.25x lot (82.5% WR, PF 3.63)
      2. GBPJPY_BUY_SWEEP: Support sweep & reclaim -> next bar breaks rejection high -> 1.00x lot (68.7% WR, PF 1.99)
      Combo (both agree) -> 1.50x cap.
    Exit: 0.45% SL, 50% off @ +0.315% (+0.70R) + BE, +0.90% (2.0R) TP, 48h max hold.
    """
    gj1_s = gj1[["open", "high", "low", "close"]].astype(float)
    gj4_s = gj4[["open", "high", "low", "close"]].astype(float)
    if not _h4_ema_bull(gj4_s):
        return []

    o, h, l, c = gj1_s["open"].values, gj1_s["high"].values, gj1_s["low"].values, gj1_s["close"].values
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    lw = np.minimum(o, c) - l
    atr1 = _atr14(gj1_s)
    ts = gj1_s.index
    i = len(gj1_s) - 1
    bar_iso = ts[i].isoformat()
    a = float(atr1[i])
    if not np.isfinite(a) or a <= 0:
        return []

    # Strictly causal 3L/3R HH/HL structure check at bar i
    sh3: list[tuple[int, float]] = []
    sl3: list[tuple[int, float]] = []
    for s3 in range(max(3, i - 100), i - 2):
        hv = float(h[s3])
        if hv >= float(np.max(h[s3 - 3 : s3])) and hv > float(np.max(h[s3 + 1 : s3 + 4])):
            sh3.append((s3, hv))
        lv = float(l[s3])
        if lv <= float(np.min(l[s3 - 3 : s3])) and lv < float(np.min(l[s3 + 1 : s3 + 4])):
            sl3.append((s3, lv))
    if not (len(sh3) >= 2 and len(sl3) >= 2 and sh3[-1][1] > sh3[-2][1] and sl3[-1][1] > sl3[-2][1]):
        return []

    out: list[dict[str, Any]] = []

    def make_gj_buy(sys_id: str, mult: float, tag: str) -> dict[str, Any]:
        ent = round(float(c[i]), 3)
        sd = ent * 0.0045
        return {
            "id": f"rule-{sys_id}-{bar_iso}",
            "system": sys_id,
            "instrument": "GBP_JPY",
            "decision": "BUY",
            "order_type": "MARKET",
            "limit_price": None,
            "gtd_hours": None,
            "entry_price": ent,
            "stop_loss": round(ent - sd, 3),
            "take_profit": round(ent + 2.00 * sd, 3),
            "partial_tp_r": 0.70,
            "max_hold_hours": 48,
            "risk_multiplier": mult,
            "bar_time": bar_iso,
            "reason": f"{tag} ({mult:.2f}x lot) on 1H bar {bar_iso}.",
        }

    # Strictly causal 4L/4R swing lows over recent 140 bars
    scan_start = max(4, i - 140)
    sl4: list[tuple[int, float]] = []
    pending_w: list[tuple[int, int, float, float, float, int]] = []
    broke_w_i = False
    for k in range(scan_start, i + 1):
        s4 = k - 4
        if s4 >= 4:
            lv4 = float(l[s4])
            if lv4 <= float(np.min(l[s4 - 4 : s4])) and lv4 < float(np.min(l[s4 + 1 : s4 + 5])):
                ak = float(atr1[k])
                if np.isfinite(ak) and ak > 0:
                    for l1_i, l1_p in reversed(sl4):
                        gap = s4 - l1_i
                        if gap < 6:
                            continue
                        if gap > 72:
                            break
                        if abs(lv4 - l1_p) <= 0.50 * ak:
                            neck = float(np.max(h[l1_i : s4 + 1]))
                            if (neck - min(l1_p, lv4)) >= 0.80 * ak and float(np.min(l[l1_i : s4 + 1])) >= min(l1_p, lv4) - 0.20 * ak:
                                pending_w.append((l1_i, s4, l1_p, lv4, neck, k + 36))
                                break
                sl4.append((s4, lv4))
                if len(sl4) > 25:
                    sl4 = sl4[-25:]
        ak = float(atr1[k])
        if not np.isfinite(ak) or ak <= 0:
            continue
        still_w = []
        for item in pending_w:
            l1_i, l2_i, p1, p2, neck, exp = item
            if k > exp or l[k] < min(p1, p2) - 0.20 * ak:
                continue
            if c[k] > neck + 0.05 * ak and c[k - 1] <= neck + 0.05 * ak:
                if k == i:
                    broke_w_i = True
                continue
            still_w.append(item)
        pending_w = still_w

    # Rule 1: GBPJPY_BUY_W (Double Bottom Neckline Break + Solid Green)
    solid_green_i = bool((c[i] > o[i]) and ((body[i] / rng[i]) >= 0.55) and (((h[i] - c[i]) / rng[i]) <= 0.30))
    if broke_w_i and solid_green_i:
        out.append(make_gj_buy("GBPJPY_BUY_W", 1.25, "GBP/JPY BUY (1H Double Bottom + 4H EMA Bull + HH/HL)"))

    # Rule 2: GBPJPY_BUY_SWEEP (Previous bar swept prior 4L/4R support & reclaimed; current bar breaks rejection high)
    if c[i] > o[i] and c[i] > h[i - 1] and i - 1 >= 4:
        a_prev = float(atr1[i - 1])
        if np.isfinite(a_prev) and a_prev > 0 and (lw[i - 1] / rng[i - 1]) >= 0.40:
            for sup_i, sup_px in reversed(sl4):
                if sup_i > i - 5:
                    continue
                if (i - 1 - sup_i) > 96:
                    break
                if l[i - 1] < sup_px - 0.05 * a_prev and c[i - 1] > sup_px:
                    out.append(make_gj_buy("GBPJPY_BUY_SWEEP", 1.00, "GBP/JPY BUY (Support Sweep & Reclaim + 4H EMA Bull + HH/HL)"))
                    break

    if len(out) >= 2:
        for x in out:
            x["risk_multiplier"] = 1.50
            x["reason"] = f"[COMBO W+SWEEP · 1.50x lot] {x['reason']}"

    return out


def evaluate_forex_4_buys(
    df1: pd.DataFrame,
    df4: pd.DataFrame,
    instrument: str,
    prefix: str,
    scale: float,
    decimals: int,
    sl_pct: float,
    gap_tol: float,
    enabled_rules: set[str],
) -> list[dict[str, Any]]:
    """Evaluate the 4 audited Forex BUY systems on the latest completed 1H bar."""
    df4_s = df4[["open", "high", "low", "close"]].astype(float) * scale
    df1_s = df1[["open", "high", "low", "close"]].astype(float) * scale

    o, h, l, c = df1_s["open"].values, df1_s["high"].values, df1_s["low"].values, df1_s["close"].values
    ts = df1_s.index
    n = len(df1_s)
    if n < 80:
        return []
    i = n - 1
    bar_iso = ts[i].isoformat()

    p_o, p_l, p_c = np.roll(o, 1), np.roll(l, 1), np.roll(c, 1)
    atr = _atr14(df1_s)
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    lw = np.minimum(o, c) - l
    med_b = pd.Series(body).rolling(20).median().shift(1).values
    lo24 = pd.Series(l).rolling(24).min().shift(1).values

    sw = detect_swing_points(df1_s, left=4, right=4)
    sl_df = sw[sw["swing_type"] == "support"].sort_values("confirmed_idx").reset_index(drop=True)
    in_ll2 = False
    hl_conf = False
    c_idx, s_px = sl_df["confirmed_idx"].values, sl_df["wick_extreme"].values
    valid_ptr = int(np.searchsorted(c_idx, i, side="right")) - 1
    if valid_ptr >= 1 and s_px[valid_ptr] > s_px[valid_ptr - 1]:
        hl_conf = True
    if valid_ptr >= 2 and s_px[valid_ptr - 2] > s_px[valid_ptr - 1] > s_px[valid_ptr]:
        in_ll2 = True

    out: list[dict[str, Any]] = []
    close_raw = float(df1["close"].iloc[-1])
    open_raw = float(df1["open"].iloc[-1])

    def make_sig(rule_tag: str, order_type: str, reason: str) -> dict[str, Any]:
        sys_id = f"{prefix}_{rule_tag}"
        if order_type == "LIMIT":
            entry = close_raw - 0.50 * (close_raw - open_raw)
            lim_px = round(entry, decimals)
            gtd = 4
        else:
            entry = close_raw
            lim_px = None
            gtd = None
        sd = entry * sl_pct
        td = 2.50 * sd
        return {
            "id": f"rule-{sys_id}-{bar_iso}",
            "system": sys_id,
            "instrument": instrument,
            "decision": "BUY",
            "order_type": order_type,
            "limit_price": lim_px,
            "gtd_hours": gtd,
            "entry_price": round(entry, decimals),
            "stop_loss": round(entry - sd, decimals),
            "take_profit": round(entry + td, decimals),
            "partial_tp_r": 0.70,
            "max_hold_hours": 72,
            "risk_multiplier": 1.0,
            "bar_time": bar_iso,
            "reason": f"{instrument} BUY ({sys_id}): {reason} on 1H bar {bar_iso}.",
        }

    # BUY 1: >=2 Prior Lower Lows + 1H Inverse H&S Breakout
    if "BUY_1_IHS" in enabled_rules:
        ihs_df = detect_end_of_trend_ihs(df1_s, min_prior_ll=2)
        if not ihs_df.empty and int(ihs_df["break_idx"].iloc[-1]) == i:
            out.append(make_sig("BUY_1_IHS", "MARKET", ">=2 Lower Lows + 1H Inverse H&S Breakout"))

    # BUY 2: >=2 Prior Lower Lows + Major 6L/6R Sell-Side Sweep + Green Close
    if "BUY_2_SWEEP_GRN" in enabled_rules:
        sw6 = build_sweep_mask(df1_s, 6, 6, atr, lw, rng)
        if bool(sw6[i]) and in_ll2 and c[i] > o[i]:
            out.append(make_sig("BUY_2_SWEEP_GRN", "MARKET", ">=2 Lower Lows + 6L/6R Sweep + Green Close"))

    # BUY 3: 4-Pillar Strict SMC (LIQ + STR + Displacement + LOC)
    if "BUY_3_4PILLAR" in enabled_rules:
        disp_ok = bool(
            (c[i] > o[i])
            and np.isfinite(med_b[i])
            and (body[i] >= 1.2 * med_b[i])
            and ((body[i] / rng[i]) >= 0.60)
            and (((h[i] - c[i]) / rng[i]) <= 0.25)
        )
        if disp_ok:
            sw4 = build_sweep_mask(df1_s, 4, 4, atr, lw, rng)
            daily_low = df1_s["low"].resample("1D").min().shift(1)
            pdl = daily_low.reindex(ts.floor("1D")).values
            pdl_rec = np.isfinite(pdl) & (l < pdl - 0.05 * atr) & (c > pdl) & ((lw / rng) >= 0.40)
            liq_6h = bool(np.any((sw4 | pdl_rec)[max(0, i - 5) : i + 1]))
            bos4 = build_bos_mask(df1_s, 4, 4, atr, body, rng, med_b, strict_big=False)
            str_ok = bool(bos4[i]) or hl_conf

            loc_ok = False
            if liq_6h and str_ok:
                zdf4, _, win4 = detect_z3_zones(df4_s, lookback=300)
                atr4 = float(win4["atr_14"].iloc[-1])
                if not zdf4.empty and np.isfinite(atr4):
                    tol = 0.25 * atr4
                    for _, z in zdf4.iterrows():
                        if z["status"] == "active" and z["zone_type"] == "support":
                            if l[i] <= float(z["zone_high"]) + tol and h[i] >= float(z["zone_low"]) - tol:
                                loc_ok = True
                                break
                if not loc_ok:
                    # Check recent 24h unmitigated 1H bullish FVG
                    for ci in range(max(2, i - 24), i):
                        if h[ci - 2] < l[ci] and (l[ci] - h[ci - 2]) >= 0.15 * atr[ci]:
                            flo, fhi = float(h[ci - 2]), float(l[ci])
                            mitigated = bool(np.any(c[ci + 1 : i] < flo)) if ci + 1 < i else False
                            if not mitigated and l[i] <= fhi and c[i] >= flo:
                                loc_ok = True
                                break
            if liq_6h and str_ok and loc_ok:
                out.append(make_sig("BUY_3_4PILLAR", "MARKET", "4-Pillar SMC (LIQ + STR + Displacement + LOC)"))

    # BUY 4: 24h Low Sweep + Solid 1H Bullish Engulfing + 50% Pullback Limit (4h GTD)
    if "BUY_4_24H_BE50" in enabled_rules:
        is_solid_be = bool(
            (p_c[i] < p_o[i])
            and (c[i] > o[i])
            and (o[i] <= p_c[i] + gap_tol)
            and (c[i] >= p_o[i])
            and ((body[i] / rng[i]) >= 0.60)
            and (((h[i] - c[i]) / rng[i]) <= 0.25)
        )
        if is_solid_be and np.isfinite(lo24[i]) and min(l[i], p_l[i]) < lo24[i] and c[i] > lo24[i]:
            out.append(make_sig("BUY_4_24H_BE50", "LIMIT", "24h Low Sweep + Solid 1H BE (50% Pullback Limit)"))

    return out


def evaluate_nas100_sell(na1: pd.DataFrame, na4: pd.DataFrame) -> dict[str, Any] | None:
    """System 15: Audited NAS100_USD Setup D + Rule 3B SELL (strict 3-swing Z0 4H zones: 66.7% WR, PF 1.25)."""
    na4_s = na4[["open", "high", "low", "close"]].astype(float)
    na1_s = na1[["open", "high", "low", "close"]].astype(float)

    cfg = ZoneConfig(swing_left=6, swing_right=6, min_swings_per_zone=3, cluster_eps_atr=0.35, max_cluster_width_atr=0.70, lookback_bars=min(1000, len(na4_s) - 1))
    zdf4, _, win4 = detect_h4_zones_at(na4_s, as_of_idx=len(na4_s) - 1, cfg=cfg)
    atr4 = float(win4["atr_14"].iloc[-1])
    if zdf4.empty or not np.isfinite(atr4):
        return None

    o, h, l, c = na1_s["open"].values, na1_s["high"].values, na1_s["low"].values, na1_s["close"].values
    ts = na1_s.index
    p_o, p_h, p_l, p_c = np.roll(o, 1), np.roll(h, 1), np.roll(l, 1), np.roll(c, 1)
    atr1 = _atr14(na1_s)
    body = np.abs(c - o)
    rng = np.maximum(h - l, 1e-6)
    med_b = pd.Series(body).rolling(20).median().shift(1).values
    sl12 = pd.Series(l).rolling(12).min().shift(1).values

    i = len(na1_s) - 1
    is_be = bool((p_c[i] > p_o[i]) and (c[i] < o[i]) and (o[i] >= p_c[i] - 1.0) and (c[i] <= p_o[i]))
    if not is_be:
        return None

    tol = 0.20 * atr4
    at_h4 = False
    at_h4_sup_break = False
    for _, z in zdf4.iterrows():
        if z["status"] != "active":
            continue
        if max(h[i], p_h[i]) >= (z["zone_low"] - tol) and min(l[i], p_l[i]) <= (z["zone_high"] + tol):
            at_h4 = True
            if z["zone_type"] == "support" and c[i] < (z["zone_low"] - 0.10 * atr1[i]):
                at_h4_sup_break = True

    is_rule_3b = bool(
        at_h4
        and (body[i] >= 1.2 * med_b[i])
        and (((c[i] - l[i]) / rng[i]) <= 0.20)
        and (c[i] < (sl12[i] - 0.10 * atr1[i]))
    )
    if not (at_h4_sup_break or is_rule_3b):
        return None

    entry = float(na1["close"].iloc[-1])
    sd = entry * 0.0060
    td = 2.50 * sd
    bar_iso = ts[i].isoformat()
    tag = "Setup D + Rule 3B" if (at_h4_sup_break and is_rule_3b) else ("Setup D (4H Support Break)" if at_h4_sup_break else "Rule 3B (Big 1H BE Breaking 12H Low)")
    return {
        "id": f"rule-NAS100_SELL_D3B-{bar_iso}",
        "system": "NAS100_SELL_D3B",
        "instrument": "NAS100_USD",
        "decision": "SELL",
        "order_type": "MARKET",
        "limit_price": None,
        "gtd_hours": None,
        "entry_price": round(entry, 1),
        "stop_loss": round(entry + sd, 1),
        "take_profit": round(entry - td, 1),
        "partial_tp_r": 0.70,
        "max_hold_hours": 72,
        "risk_multiplier": 1.0,
        "bar_time": bar_iso,
        "reason": f"NAS100 SELL {tag} on 1H bar {bar_iso}.",
    }


def evaluate_nas100_sell_patterns(na1: pd.DataFrame, na4: pd.DataFrame) -> list[dict[str, Any]]:
    """Audited NAS100_USD Bearish Chart Patterns (+ 4H Bear Trend, No Late-NY enforced in main):
    1. NAS100_SELL_MTOP: 1H Double Top (M) Neckline Breakdown -> 1.25x lot (69.4% WR, PF 2.06, 7/7 yrs green)
    2. NAS100_SELL_RWEDGE: 1H Rising Wedge Breakdown -> 1.00x lot (66.0% WR, PF 1.31)
    Both use 0.60% SL, 50% off @ +0.42% (+0.70R) + BE, +1.50% (2.5R) TP, 72h max hold.
    """
    na1_s = na1[["open", "high", "low", "close"]].astype(float)
    na4_s = na4[["open", "high", "low", "close"]].astype(float)
    if _h4_ema_bull(na4_s):  # Require 4H Bear Trend (EMA20 < EMA50)
        return []

    o, h, l, c = na1_s["open"].values, na1_s["high"].values, na1_s["low"].values, na1_s["close"].values
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    atr1 = _atr14(na1_s)
    ts = na1_s.index
    i = len(na1_s) - 1
    bar_iso = ts[i].isoformat()
    a = float(atr1[i])
    if not np.isfinite(a) or a <= 0:
        return []

    out: list[dict[str, Any]] = []

    def make_nas_sell(sys_id: str, mult: float, tag: str) -> dict[str, Any]:
        ent = round(float(c[i]), 1)
        sd = ent * 0.0060
        return {
            "id": f"rule-{sys_id}-{bar_iso}",
            "system": sys_id,
            "instrument": "NAS100_USD",
            "decision": "SELL",
            "order_type": "MARKET",
            "limit_price": None,
            "gtd_hours": None,
            "entry_price": ent,
            "stop_loss": round(ent + sd, 1),
            "take_profit": round(ent - 2.50 * sd, 1),
            "partial_tp_r": 0.70,
            "max_hold_hours": 72,
            "risk_multiplier": mult,
            "bar_time": bar_iso,
            "reason": f"{tag} ({mult:.2f}x lot) on 1H bar {bar_iso}.",
        }

    # 1. NAS100_SELL_MTOP: Strictly causal 4L/4R Double Top (M) Neckline Breakdown
    solid_red_i = bool((c[i] < o[i]) and ((body[i] / rng[i]) >= 0.55) and (((c[i] - l[i]) / rng[i]) <= 0.30))
    if solid_red_i:
        scan_start = max(4, i - 140)
        sh4: list[tuple[int, float]] = []
        pending_m: list[tuple[int, int, float, float, float, int]] = []
        for k in range(scan_start, i + 1):
            s4 = k - 4
            if s4 >= 4:
                hv4 = float(h[s4])
                if hv4 >= float(np.max(h[s4 - 4 : s4])) and hv4 > float(np.max(h[s4 + 1 : s4 + 5])):
                    ak = float(atr1[k])
                    if np.isfinite(ak) and ak > 0:
                        for h1_i, h1_p in reversed(sh4):
                            gap = s4 - h1_i
                            if gap < 6:
                                continue
                            if gap > 72:
                                break
                            if abs(hv4 - h1_p) <= 0.50 * ak:
                                neck = float(np.min(l[h1_i : s4 + 1]))
                                if (max(h1_p, hv4) - neck) >= 0.80 * ak and float(np.max(h[h1_i : s4 + 1])) <= max(h1_p, hv4) + 0.20 * ak:
                                    pending_m.append((h1_i, s4, h1_p, hv4, neck, k + 36))
                                    break
                    sh4.append((s4, hv4))
                    if len(sh4) > 25:
                        sh4 = sh4[-25:]
            ak = float(atr1[k])
            if not np.isfinite(ak) or ak <= 0:
                continue
            still_m = []
            broke_k = False
            for item in pending_m:
                h1_i, h2_i, p1, p2, neck, exp = item
                if k > exp or h[k] > max(p1, p2) + 0.20 * ak:
                    continue
                if c[k] < neck - 0.05 * ak and c[k - 1] >= neck - 0.05 * ak:
                    broke_k = True
                    continue
                still_m.append(item)
            pending_m = still_m
            if k == i and broke_k:
                out.append(make_nas_sell("NAS100_SELL_MTOP", 1.25, "NAS100 SELL (1H Double Top M-Pattern + 4H Bear Trend)"))

    # 2. NAS100_SELL_RWEDGE: Strictly causal 3L/3R Rising Wedge Breakdown
    red_50_i = bool((c[i] < o[i]) and ((body[i] / rng[i]) >= 0.50))
    if red_50_i:
        sh3: list[tuple[int, float]] = []
        sl3: list[tuple[int, float]] = []
        for s3 in range(max(3, i - 80), i - 2):
            hv = float(h[s3])
            if hv >= float(np.max(h[s3 - 3 : s3])) and hv > float(np.max(h[s3 + 1 : s3 + 4])):
                sh3.append((s3, hv))
            lv = float(l[s3])
            if lv <= float(np.min(l[s3 - 3 : s3])) and lv < float(np.min(l[s3 + 1 : s3 + 4])):
                sl3.append((s3, lv))
        if len(sh3) >= 2 and len(sl3) >= 2:
            h1_i, h1_p = sh3[-2]
            h2_i, h2_p = sh3[-1]
            l1_i, l1_p = sl3[-2]
            l2_i, l2_p = sl3[-1]
            span = i - min(h1_i, l1_i)
            if 12 <= span <= 65 and h2_i > h1_i and l2_i > l1_i and (i - h2_i) <= 18 and (i - l2_i) <= 18:
                s_hi = (h2_p - h1_p) / (h2_i - h1_i)
                s_lo = (l2_p - l1_p) / (l2_i - l1_i)
                if s_hi > 0 and s_lo > 0 and s_lo > s_hi * 1.15:
                    l_now = l2_p + s_lo * (i - l2_i)
                    l_prev = l2_p + s_lo * (i - 1 - l2_i)
                    w_start_h = (h1_p + s_hi * (l1_i - h1_i)) - l1_p
                    w_now_h = (h2_p + s_hi * (i - h2_i)) - l_now
                    if w_start_h >= 1.0 * a and 0.15 * a <= w_now_h <= 0.75 * w_start_h:
                        if c[i] < l_now - 0.05 * a and c[i - 1] >= l_prev - 0.05 * a:
                            out.append(make_nas_sell("NAS100_SELL_RWEDGE", 1.00, "NAS100 SELL (1H Rising Wedge Breakdown + 4H Bear Trend)"))

    return out


def evaluate_nas100_buy(na1: pd.DataFrame, na4: pd.DataFrame) -> list[dict[str, Any]]:
    """Audited NAS100_USD 2-Rule BUY Combo (66.3% WR, PF 1.44, +25.5R across 2020-2026):
    1. NAS100_BUY_FLOOR (3A Combined): 2+ floor touches (within 0.60 ATR, last 120h, unbroken)
       + Solid Green or Bullish Engulfing bounce + 4H Bull Trend (Market).
    2. NAS100_BUY_4H_BE: 1H Bullish Engulfing @ Active 4H Support + 35% Pullback Limit (4h GTD).
    Both use 0.60% SL, 50% off @ +0.42% (+0.70R) + BE, +1.20% TP, 48h max hold.
    """
    na1_s = na1[["open", "high", "low", "close"]].astype(float)
    na4_s = na4[["open", "high", "low", "close"]].astype(float)
    o, h, l, c = na1_s["open"].values, na1_s["high"].values, na1_s["low"].values, na1_s["close"].values
    po, pc = np.roll(o, 1), np.roll(c, 1)
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    atr1 = _atr14(na1_s)
    ts = na1_s.index
    i = len(na1_s) - 1
    bar_iso = ts[i].isoformat()
    out: list[dict[str, Any]] = []

    raw_be_i = bool((pc[i] < po[i]) and (c[i] > o[i]) and (o[i] <= pc[i] + 2.0) and (c[i] >= po[i]))
    strong_green_i = bool((c[i] > o[i]) and ((body[i] / rng[i]) >= 0.55) and (((h[i] - c[i]) / rng[i]) <= 0.30))

    # Win-rate tiered lot multipliers (based on 2020-2026 audited 7Y win rates):
    #   67%+ WR -> 1.25x | 65-67% WR -> 1.00x | 60-65% WR -> 0.75x | >=2 agree -> 1.50x cap
    nas_buy_mult = {
        "NAS100_BUY_WEDGE": 1.25,    # 68.7% WR
        "NAS100_BUY_4H_BE": 1.25,    # 68.0% WR
        "NAS100_BUY_ASC_TRI": 1.25,  # 67.3% WR
        "NAS100_BUY_FLOOR": 1.00,    # 65.6% WR
        "NAS100_BUY_IHS": 0.75,      # 63.2% WR
    }

    def make_nas_buy(sys_id: str, mode: str, tag: str) -> dict[str, Any]:
        if mode == "LIMIT":
            ent = round(float(c[i] - 0.35 * (c[i] - o[i])), 1)
        else:
            ent = round(float(c[i]), 1)
        sd = ent * 0.0060
        mult = nas_buy_mult.get(sys_id, 1.0)
        return {
            "id": f"rule-{sys_id}-{bar_iso}",
            "system": sys_id,
            "instrument": "NAS100_USD",
            "decision": "BUY",
            "order_type": mode,
            "limit_price": ent if mode == "LIMIT" else None,
            "gtd_hours": 4 if mode == "LIMIT" else None,
            "entry_price": ent,
            "stop_loss": round(ent - sd, 1),
            "take_profit": round(ent + ent * 0.0120, 1),
            "partial_tp_r": 0.70,  # +0.42% / 0.60% SL = +0.70R
            "max_hold_hours": 48,
            "risk_multiplier": mult,
            "bar_time": bar_iso,
            "reason": f"{tag} ({mult:.2f}x lot) on 1H bar {bar_iso}.",
        }

    # Rule 1: NAS100_BUY_4H_BE (1H Bullish Engulfing @ Active 4H Support, 35% Pullback Limit)
    if raw_be_i:
        zdf4, _, win4 = detect_z3_zones(na4_s, lookback=300)
        atr4 = float(win4["atr_14"].iloc[-1])
        if not zdf4.empty and np.isfinite(atr4):
            tol4 = 0.25 * atr4
            for _, z in zdf4.iterrows():
                if z["status"] == "active" and z["zone_type"] == "support":
                    if l[i] <= float(z["zone_high"]) + tol4 and h[i] >= float(z["zone_low"]) - tol4:
                        out.append(make_nas_buy("NAS100_BUY_4H_BE", "LIMIT", "NAS100 BUY (1H BE @ Active 4H Support, 35% Pullback Limit)"))
                        break

    # Rule 2: NAS100_BUY_FLOOR (2+ Floor Touches + Solid Green or BE + 4H Bull Trend, Market)
    h4_bull_na = _h4_ema_bull(na4_s)
    if (strong_green_i or raw_be_i) and h4_bull_na and np.isfinite(atr1[i]) and atr1[i] > 0:
        a = float(atr1[i])
        recent_lows: list[tuple[int, float]] = []
        # Strictly causal 4L/4R swing lows confirmed up to bar i
        for s in range(max(4, i - 120), i - 3):
            lv = float(l[s])
            if lv <= float(np.min(l[s - 4 : s])) and lv < float(np.min(l[s + 1 : s + 5])):
                recent_lows.append((s, lv))
        if len(recent_lows) >= 2:
            best: list[tuple[int, float]] = []
            for _, pa in recent_lows:
                cl = [(ib, pb) for ib, pb in recent_lows if abs(pb - pa) <= 0.60 * a]
                if len(cl) >= len(best):
                    best = cl
            if len(best) >= 2:
                fl_lo = min(px for _, px in best)
                fl_hi = max(px for _, px in best)
                fl_mid = float(np.median([px for _, px in best]))
                first_i = min(idx for idx, _ in best)
                if float(np.min(c[first_i:i])) >= fl_lo - 0.35 * a:
                    if l[i] <= fl_hi + 0.25 * a and c[i] > fl_mid:
                        out.append(make_nas_buy("NAS100_BUY_FLOOR", "MARKET", "NAS100 BUY (2+ Floor Touches Green/BE Bounce + 4H Bull Trend)"))

    # Rules 3 & 4: NAS100_BUY_ASC_TRI (Ascending Triangle) & NAS100_BUY_WEDGE (Falling Wedge + 4H Bull)
    green_50_i = bool((c[i] > o[i]) and ((body[i] / rng[i]) >= 0.50))
    if green_50_i and np.isfinite(atr1[i]) and atr1[i] > 0:
        a = float(atr1[i])
        sh3: list[tuple[int, float]] = []
        sl3: list[tuple[int, float]] = []
        for s3 in range(max(3, i - 80), i - 2):
            hv = float(h[s3])
            if hv >= float(np.max(h[s3 - 3 : s3])) and hv > float(np.max(h[s3 + 1 : s3 + 4])):
                sh3.append((s3, hv))
            lv = float(l[s3])
            if lv <= float(np.min(l[s3 - 3 : s3])) and lv < float(np.min(l[s3 + 1 : s3 + 4])):
                sl3.append((s3, lv))
        if len(sh3) >= 2 and len(sl3) >= 2:
            h1_i, h1_p = sh3[-2]
            h2_i, h2_p = sh3[-1]
            l1_i, l1_p = sl3[-2]
            l2_i, l2_p = sl3[-1]
            span = i - min(h1_i, l1_i)

            # Rule 3: Ascending Triangle (All Trends) — 67.3% WR, PF 1.74, +23.7R
            if 12 <= span <= 72 and (i - h2_i) <= 24 and (i - l2_i) <= 24:
                res = max(h1_p, h2_p)
                flat_res = abs(h2_p - h1_p) <= 0.35 * a
                rising_lows = (l2_p > l1_p + 0.30 * a) and (l2_i > l1_i)
                height = res - l1_p
                converging = (height >= 1.0 * a) and ((res - l2_p) <= 0.72 * height)
                if flat_res and rising_lows and converging and c[i] > res + 0.05 * a and c[i - 1] <= res + 0.05 * a:
                    out.append(make_nas_buy("NAS100_BUY_ASC_TRI", "MARKET", "NAS100 BUY (1H Ascending Triangle Breakout)"))

            # Rule 4: Falling Wedge (+ 4H Bull Trend) — 68.7% WR, PF 1.59, +12.7R
            if h4_bull_na and 12 <= span <= 65 and (h2_i > h1_i) and (l2_i > l1_i) and (i - h2_i) <= 18 and (i - l2_i) <= 18:
                s_hi = (h2_p - h1_p) / (h2_i - h1_i)
                s_lo = (l2_p - l1_p) / (l2_i - l1_i)
                if s_hi < 0 and s_lo < 0 and s_hi < s_lo * 1.15:
                    u_now = h2_p + s_hi * (i - h2_i)
                    u_prev = h2_p + s_hi * (i - 1 - h2_i)
                    l_at_h1 = l1_p + s_lo * (h1_i - l1_i)
                    l_now = l2_p + s_lo * (i - l2_i)
                    w_start_h = h1_p - l_at_h1
                    w_now_h = u_now - l_now
                    if w_start_h >= 1.0 * a and 0.15 * a <= w_now_h <= 0.75 * w_start_h:
                        if c[i] > u_now + 0.05 * a and c[i - 1] <= u_prev + 0.05 * a:
                            out.append(make_nas_buy("NAS100_BUY_WEDGE", "MARKET", "NAS100 BUY (1H Falling Wedge Breakout + 4H Bull Trend)"))

    # Rule 5: NAS100_BUY_IHS (1H Inverse Head & Shoulders, All Trends) — 63.2% WR, PF 1.23, +15.4R
    ihs_na = detect_inverse_head_and_shoulders(na1_s, IHSConfig(swing_left=4, swing_right=4, max_breakout_wait=48))
    if not ihs_na.empty and int(ihs_na["break_idx"].iloc[-1]) == i:
        out.append(make_nas_buy("NAS100_BUY_IHS", "MARKET", "NAS100 BUY (1H Inverse Head & Shoulders Breakout)"))

    # Tag multi-rule agreement & boost to 1.50x cap when 2+ NAS100 BUY rules fire together
    if len(out) >= 2:
        names = "+".join(x["system"].replace("NAS100_BUY_", "") for x in out)
        for x in out:
            x["risk_multiplier"] = 1.50
            x["reason"] = f"[COMBO {names} · 1.50x lot] {x['reason']}"

    return out


def main() -> None:
    token = os.environ.get("OANDA_API_TOKEN", "").strip()
    if not token:
        print(json.dumps({"ok": False, "error": "OANDA_API_TOKEN missing in environment"}))
        sys.exit(1)

    now_utc = datetime.now(timezone.utc)
    try:
        xau_15 = fetch_oanda_candles("XAU_USD", "M15", 300, token)
        xau_1h = fetch_oanda_candles("XAU_USD", "H1", 600, token)
        xau_4h = fetch_oanda_candles("XAU_USD", "H4", 1100, token)
        eu_15 = fetch_oanda_candles("EUR_USD", "M15", 300, token)
        eu_1h = fetch_oanda_candles("EUR_USD", "H1", 600, token)
        eu_4h = fetch_oanda_candles("EUR_USD", "H4", 1100, token)
        gj_1h = fetch_oanda_candles("GBP_JPY", "H1", 600, token)
        gj_4h = fetch_oanda_candles("GBP_JPY", "H4", 1100, token)
        uj_1h = fetch_oanda_candles("USD_JPY", "H1", 600, token)
        uj_4h = fetch_oanda_candles("USD_JPY", "H4", 1100, token)
        na_1h = fetch_oanda_candles("NAS100_USD", "H1", 600, token)
        na_4h = fetch_oanda_candles("NAS100_USD", "H4", 1100, token)

        zdf4, _, win4 = detect_z3_zones(xau_4h, lookback=300)
        atr4 = float(win4["atr_14"].iloc[-1])

        zdf1, _, win1 = detect_z3_zones(xau_1h, lookback=300)
        atr1_z = float(win1["atr_14"].iloc[-1])

        h4_bull = _h4_ema_bull(xau_4h)

        # Evaluate all 27 audited systems across 5 markets (every rule strictly >= 60% 7Y WR)
        candidates: list[dict[str, Any]] = []
        candidates.extend(evaluate_gbpjpy_buy(gj_1h, gj_4h))
        eu_sells: list[dict[str, Any]] = []
        s_eu = evaluate_eurusd_sell(eu_1h, eu_4h)
        if s_eu:
            eu_sells.append(s_eu)
        eu_sells.extend(evaluate_eurusd_sell_extras(eu_1h, eu_15, eu_4h))
        if len(eu_sells) >= 2:
            names = "+".join(x["system"].replace("EURUSD_SELL_", "") for x in eu_sells)
            for x in eu_sells:
                x["risk_multiplier"] = 1.50
                x["reason"] = f"[COMBO {names} · 1.50x lot] {x['reason']}"
        candidates.extend(eu_sells)
        candidates.extend(
            evaluate_forex_4_buys(
                eu_1h, eu_4h, "EUR_USD", "EU", 1000.0, 5, 0.0025, 0.05,
                {"BUY_1_IHS", "BUY_2_SWEEP_GRN", "BUY_3_4PILLAR", "BUY_4_24H_BE50"},
            )
        )
        candidates.extend(
            evaluate_forex_4_buys(
                uj_1h, uj_4h, "USD_JPY", "USDJPY", 10.0, 3, 0.0035, 0.05,
                {"BUY_1_IHS", "BUY_3_4PILLAR", "BUY_4_24H_BE50"},
            )
        )
        na_sells: list[dict[str, Any]] = []
        s_na = evaluate_nas100_sell(na_1h, na_4h)
        if s_na:
            na_sells.append(s_na)
        na_sells.extend(evaluate_nas100_sell_patterns(na_1h, na_4h))
        if len(na_sells) >= 2:
            names = "+".join(x["system"].replace("NAS100_SELL_", "") for x in na_sells)
            for x in na_sells:
                x["risk_multiplier"] = 1.50
                x["reason"] = f"[COMBO {names} · 1.50x lot] {x['reason']}"
        candidates.extend(na_sells)
        candidates.extend(evaluate_nas100_buy(na_1h, na_4h))
        s_gsell = evaluate_gold_sell(xau_1h, xau_4h, zdf4, atr4)
        if s_gsell:
            candidates.append(s_gsell)
        candidates.extend(evaluate_gold_buy_h1(xau_1h, zdf1, atr1_z, h4_bull))
        s_wick = evaluate_gold_buy_c_wicks(xau_15, zdf1, atr1_z, zdf4, atr4, h4_bull)
        if s_wick:
            candidates.append(s_wick)

        # Audited Late-NY Short Block (17:00-23:59 UTC):
        # Blocks GOLD_SELL_4SIG, NAS100_SELL_D3B, GBPJPY_SELL_D3B during thin late-NY / rollover hours
        # (2020-2026 audit: 44% WR, -19.2R bleed on these 3 SELL rules during 17:00-23:59 UTC).
        late_ny_sell_block = {
            "GOLD_SELL_4SIG",
            "NAS100_SELL_D3B",
            "NAS100_SELL_MTOP",
            "NAS100_SELL_RWEDGE",
        }
        filtered_candidates: list[dict[str, Any]] = []
        blocked_late_ny: list[str] = []
        for cand in candidates:
            entry_hour_utc = (pd.Timestamp(cand["bar_time"]).tz_convert("UTC") + pd.Timedelta(hours=1)).hour
            if cand["system"] in late_ny_sell_block and 17 <= entry_hour_utc <= 23:
                blocked_late_ny.append(f"{cand['system']}@{entry_hour_utc:02d}UTC")
                continue
            filtered_candidates.append(cand)
        candidates = filtered_candidates

        # Priority order within the same pair (highest PF first)
        priority = {
            "GBPJPY_BUY_W": 1,
            "GBPJPY_BUY_SWEEP": 2,
            "EURUSD_SELL_H4_REJ": 3,
            "EURUSD_SELL_15M_H4RES": 4,
            "EURUSD_SELL_D3B": 5,
            "EURUSD_SELL_15M_LON_ASIA": 6,
            "EU_BUY_2_SWEEP_GRN": 3,
            "EU_BUY_1_IHS": 4,
            "EU_BUY_3_4PILLAR": 5,
            "EU_BUY_4_24H_BE50": 6,
            "USDJPY_BUY_4_24H_BE50": 7,
            "USDJPY_BUY_3_4PILLAR": 8,
            "USDJPY_BUY_1_IHS": 9,
            "NAS100_SELL_MTOP": 10,
            "NAS100_SELL_D3B": 11,
            "NAS100_SELL_RWEDGE": 12,
            "NAS100_BUY_ASC_TRI": 13,
            "NAS100_BUY_WEDGE": 14,
            "NAS100_BUY_4H_BE": 15,
            "NAS100_BUY_FLOOR": 16,
            "NAS100_BUY_IHS": 17,
            "GOLD_SELL_4SIG": 18,
            "GOLD_BUY_A_ENG": 19,
            "GOLD_BUY_C_WICK": 20,
            "GOLD_BUY_D_IHS": 21,
            "GOLD_BUY_B_REJ": 22,
            "GOLD_BUY_E_WBREAK": 23,
        }
        candidates.sort(key=lambda x: priority.get(x["system"], 99))

        out = {
            "ok": True,
            "evaluated_at": now_utc.isoformat(),
            "h4_gold_trend": "BULL" if h4_bull else "BEAR",
            "latest_bars": {
                "XAU_USD_M15": xau_15.index[-1].isoformat(),
                "XAU_USD_H1": xau_1h.index[-1].isoformat(),
                "XAU_USD_H4": xau_4h.index[-1].isoformat(),
                "EUR_USD_H1": eu_1h.index[-1].isoformat(),
                "GBP_JPY_H1": gj_1h.index[-1].isoformat(),
                "USD_JPY_H1": uj_1h.index[-1].isoformat(),
                "NAS100_USD_H1": na_1h.index[-1].isoformat(),
            },
            "active_zones": {
                "XAU_H4": int((zdf4["status"] == "active").sum()) if not zdf4.empty else 0,
                "XAU_H1": int((zdf1["status"] == "active").sum()) if not zdf1.empty else 0,
            },
            "signal": candidates[0] if candidates else None,
            "all_candidates": candidates,
        }
        print(json.dumps(out))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        sys.exit(1)


if __name__ == "__main__":
    main()
