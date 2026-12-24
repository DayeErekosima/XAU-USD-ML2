"""Live Read-Only 4-Timeframe Gold (XAU/USD) ML Outlook Inference (15m, 30m, 1H, 4H).

Loads the 4 rolling 18-month walk-forward models (wf18m_{15m,30m,1h,4h}.joblib),
fetches latest completed OANDA Practice Gold candles, computes exact causal features,
and prints a single JSON payload for the dashboard's read-only Gold ML Outlook Card.

Completely independent of the 15-System Rule Auto-Trader (never places or vetoes trades).
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.gold_ml_v2.build_gold_ml_datasets import _atr14, _rsi14, extract_zone_features
from src.zones.h4_sr_engine import ZoneConfig, detect_h4_zones_at
from src.zones.head_and_shoulders import HSConfig, detect_head_and_shoulders
from src.zones.inverse_head_and_shoulders import IHSConfig, detect_inverse_head_and_shoulders
from src.zones.live_6system_evaluator import fetch_oanda_candles
from src.zones.test_eurusd_bull_bos import build_bos_mask
from src.zones.test_eurusd_sellside_sweep import build_sweep_mask

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = ROOT / "NEXT_CANDLE_AI" / "models" / "gold_ml_v2"


def build_latest_row(
    tf_name: str,
    df: pd.DataFrame,
    h4_sched,
    h1_sched,
    htf_context: dict[str, pd.Series],
    include_h1_zones: bool,
) -> tuple[pd.Series, dict]:
    o = df["open"].values.astype(float)
    h = df["high"].values.astype(float)
    l = df["low"].values.astype(float)
    c = df["close"].values.astype(float)
    v = df["volume"].values.astype(float) if "volume" in df.columns else np.ones(len(df))
    ts = df.index
    n = len(df)
    i = n - 1

    p_o, p_h, p_l, p_c = np.roll(o, 1), np.roll(h, 1), np.roll(l, 1), np.roll(c, 1)
    atr = _atr14(h, l, c)
    rsi = _rsi14(c)
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    uw = h - np.maximum(o, c)
    lw = np.minimum(o, c) - l
    med_b = pd.Series(body).rolling(20).median().shift(1).values
    med_v = pd.Series(v).rolling(20).median().shift(1).values

    cs = pd.Series(c)
    ema20 = cs.ewm(span=20, adjust=False).mean().values
    ema50 = cs.ewm(span=50, adjust=False).mean().values
    ema200 = cs.ewm(span=200, adjust=False).mean().values
    sma20 = cs.rolling(20).mean().values
    std20 = cs.rolling(20).std().values

    dirs = np.where(c > o, 1, np.where(c < o, -1, 0))
    streak = 0
    if dirs[i] != 0:
        for k in range(i, max(0, i - 10), -1):
            if dirs[k] == dirs[i]:
                streak += int(dirs[i])
            else:
                break

    bear_eng = int((p_c[i] > p_o[i]) and (c[i] < o[i]) and (o[i] >= p_c[i] - 0.15) and (c[i] <= p_o[i]))
    bull_eng = int((p_c[i] < p_o[i]) and (c[i] > o[i]) and (o[i] <= p_c[i] + 0.15) and (c[i] >= p_o[i]))
    solid_bear_eng = int(bear_eng == 1 and (body[i] / rng[i]) >= 0.60 and ((c[i] - l[i]) / rng[i]) <= 0.25)
    solid_bull_eng = int(bull_eng == 1 and (body[i] / rng[i]) >= 0.60 and ((h[i] - c[i]) / rng[i]) <= 0.25)

    sl12 = float(np.min(l[max(0, i - 12) : i]))
    sh12 = float(np.max(h[max(0, i - 12) : i]))
    lo24 = float(np.min(l[max(0, i - 24) : i]))
    hi24 = float(np.max(h[max(0, i - 24) : i]))

    rule_3b_bear = int(bear_eng == 1 and body[i] >= 1.2 * med_b[i] and ((c[i] - l[i]) / rng[i]) <= 0.20 and c[i] < sl12 - 0.10 * atr[i])
    rule_3b_bull = int(bull_eng == 1 and body[i] >= 1.2 * med_b[i] and ((h[i] - c[i]) / rng[i]) <= 0.20 and c[i] > sh12 + 0.10 * atr[i])
    sw24_bull_be = int(solid_bull_eng == 1 and min(l[i], p_l[i]) < lo24 and c[i] > lo24)
    sw24_bear_be = int(solid_bear_eng == 1 and max(h[i], p_h[i]) > hi24 and c[i] < hi24)
    bull_disp = int(c[i] > o[i] and body[i] >= 1.2 * med_b[i] and (body[i] / rng[i]) >= 0.60 and ((h[i] - c[i]) / rng[i]) <= 0.25)
    bear_disp = int(c[i] < o[i] and body[i] >= 1.2 * med_b[i] and (body[i] / rng[i]) >= 0.60 and ((c[i] - l[i]) / rng[i]) <= 0.25)

    in_bull_fvg, in_bear_fvg = 0, 0
    for ci in range(max(2, i - 24), i):
        if h[ci - 2] < l[ci] and (l[ci] - h[ci - 2]) >= 0.15 * atr[ci]:
            flo, fhi = h[ci - 2], l[ci]
            if not np.any(c[ci + 1 : i] < flo) and l[i] <= fhi and c[i] >= flo:
                in_bull_fvg = 1
        if l[ci - 2] > h[ci] and (l[ci - 2] - h[ci]) >= 0.15 * atr[ci]:
            flo, fhi = h[ci], l[ci - 2]
            if not np.any(c[ci + 1 : i] > fhi) and h[i] >= flo and c[i] <= fhi:
                in_bear_fvg = 1

    sw4_bull = int(build_sweep_mask(df, 4, 4, atr, lw, rng)[i])
    bos4_bull = int(build_bos_mask(df, 4, 4, atr, body, rng, med_b, strict_big=False)[i])

    hs_sig, ihs_sig = 0, 0
    if tf_name in ("1h", "4h"):
        hs_df = detect_head_and_shoulders(df, HSConfig(4, 4))
        if not hs_df.empty and int(hs_df["break_idx"].iloc[-1]) == i:
            hs_sig = 1
        ihs_df = detect_inverse_head_and_shoulders(df, IHSConfig(4, 4, max_breakout_wait=48))
        if not ihs_df.empty and int(ihs_df["break_idx"].iloc[-1]) == i:
            ihs_sig = 1

    # Zone features on recent tail only (fast!)
    tail = df.iloc[max(0, n - 80) :]
    z4 = extract_zone_features(tail, h4_sched, "h4").iloc[-1].to_dict()
    z1 = extract_zone_features(tail, h1_sched, "h1").iloc[-1].to_dict() if include_h1_zones else {}

    hr = int(ts[i].hour)
    dow = int(ts[i].dayofweek)
    is_nfp = int(dow == 4 and ts[i].day <= 7 and 11 <= hr <= 16)

    row: dict[str, float] = {
        "atr_pct": float(atr[i] / max(c[i], 1.0) * 100.0),
        "rng_atr": float(rng[i] / max(atr[i], 1e-6)),
        "body_ratio": float(body[i] / rng[i]),
        "upper_wick_ratio": float(uw[i] / rng[i]),
        "lower_wick_ratio": float(lw[i] / rng[i]),
        "close_pos": float((c[i] - l[i]) / rng[i]),
        "is_marubozu": float((body[i] / rng[i]) >= 0.80),
        "candle_dir": float(dirs[i]),
        "same_color_streak": float(streak),
        "ret_1_atr": float((c[i] - p_c[i]) / max(atr[i], 1e-6)),
        "ret_3_atr": float((c[i] - c[max(0, i - 3)]) / max(atr[i], 1e-6)),
        "ret_6_atr": float((c[i] - c[max(0, i - 6)]) / max(atr[i], 1e-6)),
        "ret_12_atr": float((c[i] - c[max(0, i - 12)]) / max(atr[i], 1e-6)),
        "vol_ratio_20": float(v[i] / max(med_v[i], 1.0)),
        "ema20_dist_atr": float((c[i] - ema20[i]) / max(atr[i], 1e-6)),
        "ema50_dist_atr": float((c[i] - ema50[i]) / max(atr[i], 1e-6)),
        "ema200_dist_atr": float((c[i] - ema200[i]) / max(atr[i], 1e-6)),
        "ema20_gt_50": float(ema20[i] > ema50[i]),
        "rsi_14": float(rsi[i]),
        "rsi_slope_3": float(rsi[i] - rsi[max(0, i - 3)]),
        "bb_pos": float((c[i] - sma20[i]) / max(2.0 * std20[i], 1e-6)),
        "hour_utc": float(hr),
        "hour_sin": float(np.sin(2 * np.pi * hr / 24.0)),
        "hour_cos": float(np.cos(2 * np.pi * hr / 24.0)),
        "dow": float(dow),
        "is_asia": float(0 <= hr < 7),
        "is_london": float(7 <= hr < 12),
        "is_ny_overlap": float(12 <= hr < 17),
        "is_ny_pm": float(17 <= hr <= 23),
        "is_nfp_window": float(is_nfp),
        "sig_bear_eng": float(bear_eng),
        "sig_bull_eng": float(bull_eng),
        "sig_solid_bear_eng": float(solid_bear_eng),
        "sig_solid_bull_eng": float(solid_bull_eng),
        "sig_rule_3b_bear": float(rule_3b_bear),
        "sig_rule_3b_bull": float(rule_3b_bull),
        "sig_sw24_bull_be": float(sw24_bull_be),
        "sig_sw24_bear_be": float(sw24_bear_be),
        "sig_bull_disp": float(bull_disp),
        "sig_bear_disp": float(bear_disp),
        "sig_in_bull_fvg": float(in_bull_fvg),
        "sig_in_bear_fvg": float(in_bear_fvg),
        "sig_sw4_bull": float(sw4_bull),
        "sig_bos4_bull": float(bos4_bull),
        "sig_hs_break": float(hs_sig),
        "sig_ihs_break": float(ihs_sig),
    }
    row.update({k: float(val) for k, val in z4.items()})
    row.update({k: float(val) for k, val in z1.items()})
    for cname, series in htf_context.items():
        val = series.asof(ts[i])
        row[cname] = float(val) if pd.notna(val) else 0.0

    row["rule_bull_score"] = float(
        solid_bull_eng + sw24_bull_be + bull_disp + sw4_bull + bos4_bull + ihs_sig
        + z4.get("h4_r15_bull", 0) + z4.get("h4_r12_sup", 0)
        + z1.get("h1_r15_bull", 0) + z1.get("h1_r12_sup", 0)
    )
    row["rule_bear_score"] = float(
        solid_bear_eng + rule_3b_bear + sw24_bear_be + bear_disp + hs_sig
        + z4.get("h4_r15_bear", 0) + z4.get("h4_r12_res", 0) + z4.get("h4_sup_break", 0)
        + z1.get("h1_r15_bear", 0)
    )

    tags = []
    if z4.get("h4_in_sup"): tags.append("At 4H Support")
    if z4.get("h4_in_res"): tags.append("At 4H Resistance")
    if z1.get("h1_in_sup"): tags.append("At 1H Support")
    if z1.get("h1_in_res"): tags.append("At 1H Resistance")
    if solid_bull_eng: tags.append("Bull Engulfing")
    if solid_bear_eng: tags.append("Bear Engulfing")
    if bull_disp: tags.append("Bull Displacement")
    if bear_disp: tags.append("Bear Displacement")
    if hs_sig: tags.append("H&S Break")
    if ihs_sig: tags.append("Inv H&S Break")

    meta = {
        "bar_time": ts[i].isoformat(),
        "close": round(float(c[i]), 2),
        "rsi_14": round(float(rsi[i]), 1),
        "rule_bull_score": int(row["rule_bull_score"]),
        "rule_bear_score": int(row["rule_bear_score"]),
        "context_tags": tags[:3],
    }
    return pd.Series(row), meta


def main() -> None:
    from src.zones.capital_candles import has_capital_credentials
    if not has_capital_credentials():
        print(json.dumps({"ok": False, "error": "Capital.com credentials missing"}))
        sys.exit(1)
    token = ""

    try:
        xau_15 = fetch_oanda_candles("XAU_USD", "M15", 400, token)
        xau_30 = xau_15.resample("30min", label="left", closed="left").agg({
            "open": "first", "high": "max", "low": "min", "close": "last"
        }).dropna(subset=["open", "close"])
        xau_1h = fetch_oanda_candles("XAU_USD", "H1", 600, token)
        xau_4h = fetch_oanda_candles("XAU_USD", "H4", 1100, token)

        cfg4 = ZoneConfig(swing_left=6, swing_right=6, cluster_eps_atr=0.35, max_cluster_width_atr=0.70, lookback_bars=min(1000, len(xau_4h) - 1))
        zdf4, _, win4 = detect_h4_zones_at(xau_4h, as_of_idx=len(xau_4h) - 1, cfg=cfg4)
        atr4 = float(win4["atr_14"].iloc[-1])
        h4_sched = ([xau_4h.index[0]], [zdf4], [atr4])

        cfg1 = ZoneConfig(swing_left=6, swing_right=6, cluster_eps_atr=0.35, max_cluster_width_atr=0.70, lookback_bars=min(500, len(xau_1h) - 1))
        zdf1, _, win1 = detect_h4_zones_at(xau_1h, as_of_idx=len(xau_1h) - 1, cfg=cfg1)
        atr1_z = float(win1["atr_14"].iloc[-1])
        h1_sched = ([xau_1h.index[0]], [zdf1], [atr1_z])

        c4 = xau_4h["close"].astype(float)
        h4_ema_bull_s = pd.Series(
            (c4.ewm(span=20, adjust=False).mean() > c4.ewm(span=50, adjust=False).mean()).astype(float).values,
            index=xau_4h.index + pd.Timedelta(hours=4),
        )
        h4_rsi_s = pd.Series(_rsi14(c4.values), index=xau_4h.index + pd.Timedelta(hours=4))
        c1 = xau_1h["close"].astype(float)
        h1_ema_bull_s = pd.Series(
            (c1.ewm(span=20, adjust=False).mean() > c1.ewm(span=50, adjust=False).mean()).astype(float).values,
            index=xau_1h.index + pd.Timedelta(hours=1),
        )
        h1_rsi_s = pd.Series(_rsi14(c1.values), index=xau_1h.index + pd.Timedelta(hours=1))

        tf_specs = [
            ("15m", xau_15, {"htf_h4_ema_bull": h4_ema_bull_s, "htf_h4_rsi14": h4_rsi_s, "htf_h1_ema_bull": h1_ema_bull_s, "htf_h1_rsi14": h1_rsi_s}, True),
            ("30m", xau_30, {"htf_h4_ema_bull": h4_ema_bull_s, "htf_h4_rsi14": h4_rsi_s, "htf_h1_ema_bull": h1_ema_bull_s, "htf_h1_rsi14": h1_rsi_s}, True),
            ("1h",  xau_1h, {"htf_h4_ema_bull": h4_ema_bull_s, "htf_h4_rsi14": h4_rsi_s}, True),
            ("4h",  xau_4h, {}, False),
        ]

        results = []
        bull_votes, bear_votes = 0, 0
        for tf, df_tf, htf_ctx, inc_h1 in tf_specs:
            bundle = joblib.load(MODEL_DIR / f"wf18m_{tf}.joblib")
            row_s, meta = build_latest_row(tf, df_tf, h4_sched, h1_sched, htf_ctx, inc_h1)
            fcols = bundle["feature_cols"]
            X_one = pd.DataFrame([[float(row_s.get(col, 0.0)) for col in fcols]], columns=fcols).replace([np.inf, -np.inf], 0.0).fillna(0.0)
            p_bull = float(bundle["bull"].predict_proba(X_one)[0, 1])
            p_bear = float(bundle["bear"].predict_proba(X_one)[0, 1])

            top_p = max(p_bull, p_bear)
            if p_bull >= 0.50 and p_bull > p_bear + 0.03:
                bias = "BULLISH"
                bull_votes += 1
            elif p_bear >= 0.50 and p_bear > p_bull + 0.03:
                bias = "BEARISH"
                bear_votes += 1
            else:
                bias = "NEUTRAL"

            conviction = "HIGH" if top_p >= 0.60 else ("MODERATE" if top_p >= 0.52 else "LOW")
            results.append({
                "timeframe": tf.upper(),
                "p_bull": round(p_bull * 100.0, 1),
                "p_bear": round(p_bear * 100.0, 1),
                "bias": bias,
                "conviction": conviction,
                **meta,
            })

        if bull_votes >= 3:
            consensus = f"BULLISH ({bull_votes}/4 TFs)"
        elif bear_votes >= 3:
            consensus = f"BEARISH ({bear_votes}/4 TFs)"
        elif bull_votes > bear_votes:
            consensus = f"LEAN BULL ({bull_votes}B / {bear_votes}S)"
        elif bear_votes > bull_votes:
            consensus = f"LEAN BEAR ({bear_votes}S / {bull_votes}B)"
        else:
            consensus = "NEUTRAL / MIXED"

        print(json.dumps({
            "ok": True,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "gold_price": round(float(xau_15["close"].iloc[-1]), 2),
            "h4_trend": "BULL" if bool(h4_ema_bull_s.iloc[-1] > 0.5) else "BEAR",
            "consensus": consensus,
            "timeframes": results,
        }))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        sys.exit(1)


if __name__ == "__main__":
    main()
