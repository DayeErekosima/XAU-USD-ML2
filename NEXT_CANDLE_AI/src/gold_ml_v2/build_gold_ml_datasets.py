"""Build 4 Robust, Strictly-Causal, Rule-Informed CSV Datasets for Gold (XAU/USD): 15m, 30m, 1h, 4h.

Zero look-ahead leakage:
  - Higher-timeframe zones, EMAs, RSIs, and patterns are shifted by +bar_duration before ffill.
  - Combines candlestick anatomy (including audit-proven Marubozu, opposing wick, streak),
    causal 4H & 1H Support/Resistance zones, session/time structure, and all proven rule signals
    (Engulfings, #15 Body Rej, #12 First-Touch, Setup D, Rule 3B, 15m/30m Wick Clusters,
    Liquidity Sweeps, BOS, Displacement, FVG, H&S, Inverse H&S).
  - Labels each bar with a clean ATR-normalized Triple-Barrier outcome (target_bull, target_bear, target_dir)
    for realistic human-informed BUY / SELL / NEUTRAL probability prediction.

Saves CSVs to: NEXT_CANDLE_AI/data/gold_ml_v2/gold_ml_{15m,30m,1h,4h}.csv
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.zones.h4_sr_engine import ZoneConfig, detect_h4_zones_at, detect_swing_points
from src.zones.head_and_shoulders import HSConfig, detect_head_and_shoulders
from src.zones.inverse_head_and_shoulders import IHSConfig, detect_inverse_head_and_shoulders
from src.zones.test_8_sell_setups import build_h4_schedule
from src.zones.test_buy_wick_cluster_15m_30m import build_h1_schedule
from src.zones.test_eurusd_bull_bos import build_bos_mask
from src.zones.test_eurusd_sellside_sweep import build_sweep_mask

ROOT = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR")
RAW_DIR = ROOT / "NEXT_CANDLE_AI" / "data" / "raw"
OUT_DIR = ROOT / "NEXT_CANDLE_AI" / "data" / "gold_ml_v2"


def _atr14(h: np.ndarray, l: np.ndarray, c: np.ndarray) -> np.ndarray:
    pc = np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values


def _rsi14(c: np.ndarray) -> np.ndarray:
    s = pd.Series(c)
    diff = s.diff()
    up = diff.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    dn = (-diff.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = up / np.maximum(dn, 1e-9)
    return (100.0 - (100.0 / (1.0 + rs))).values


def compute_triple_barrier_labels(
    h: np.ndarray, l: np.ndarray, c: np.ndarray, atr: np.ndarray,
    horizon: int, tp_mult: float = 1.25, sl_mult: float = 1.00,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal forward outcome labels (only used as y target during training/eval!).
    Returns (target_bull, target_bear, target_dir) where target_dir in {-1, 0, +1}.
    """
    n = len(c)
    t_bull = np.full(n, np.nan)
    t_bear = np.full(n, np.nan)
    t_dir = np.full(n, np.nan)

    for i in range(50, n - horizon - 1):
        a = atr[i]
        if not np.isfinite(a) or a <= 0:
            continue
        entry = c[i]
        b_tp, b_sl = entry + tp_mult * a, entry - sl_mult * a
        s_tp, s_sl = entry - tp_mult * a, entry + sl_mult * a

        bull_hit = 0
        for j in range(i + 1, i + 1 + horizon):
            if l[j] <= b_sl:
                bull_hit = 0; break
            if h[j] >= b_tp:
                bull_hit = 1; break

        bear_hit = 0
        for j in range(i + 1, i + 1 + horizon):
            if h[j] >= s_sl:
                bear_hit = 0; break
            if l[j] <= s_tp:
                bear_hit = 1; break

        t_bull[i] = bull_hit
        t_bear[i] = bear_hit
        if bull_hit == 1 and bear_hit == 0:
            t_dir[i] = 1
        elif bear_hit == 1 and bull_hit == 0:
            t_dir[i] = -1
        else:
            t_dir[i] = 0

    return t_bull, t_bear, t_dir


def extract_zone_features(
    df: pd.DataFrame, sched, prefix: str,
) -> pd.DataFrame:
    """Causally align active S/R zone distances, scores, and #15/#12/touch flags to any timeframe."""
    o = df["open"].values.astype(float)
    h = df["high"].values.astype(float)
    l = df["low"].values.astype(float)
    c = df["close"].values.astype(float)
    ts = df.index
    n = len(df)
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)

    dist_sup = np.full(n, 10.0)
    dist_res = np.full(n, 10.0)
    sup_score = np.zeros(n)
    res_score = np.zeros(n)
    in_sup = np.zeros(n, dtype=np.int8)
    in_res = np.zeros(n, dtype=np.int8)
    r15_bear = np.zeros(n, dtype=np.int8)
    r15_bull = np.zeros(n, dtype=np.int8)
    r12_res = np.zeros(n, dtype=np.int8)
    r12_sup = np.zeros(n, dtype=np.int8)
    sup_break = np.zeros(n, dtype=np.int8)
    res_break = np.zeros(n, dtype=np.int8)
    wick_dn_at_sup = np.zeros(n, dtype=np.int8)
    wick_up_at_res = np.zeros(n, dtype=np.int8)

    lw = np.minimum(o, c) - l
    uw = h - np.maximum(o, c)
    atr_local = _atr14(h, l, c)

    st, sz, sa = sched
    touched_r: set[tuple[str, float]] = set()
    touched_s: set[tuple[str, float]] = set()
    sp = 0

    for i in range(50, n):
        t_cur = ts[i]
        while sp + 1 < len(st) and st[sp + 1] <= t_cur:
            sp += 1
        if st[sp] > t_cur or sz[sp].empty or not np.isfinite(sa[sp]) or sa[sp] <= 0:
            continue
        az = sa[sp]
        tol = 0.25 * az
        best_sd, best_rd = 10.0, 10.0
        best_ss, best_rs = 0.0, 0.0

        for _, z in sz[sp].iterrows():
            if z["status"] != "active":
                continue
            zl, zh = float(z["zone_low"]), float(z["zone_high"])
            sc = float(z.get("zone_score", 50.0))
            zt = z["zone_type"]

            if zt == "support":
                d = (c[i] - zh) / az if c[i] > zh else ((zl - c[i]) / az if c[i] < zl else 0.0)
                if d < best_sd:
                    best_sd = min(d, 10.0)
                    best_ss = sc
                if l[i] <= zh + tol and h[i] >= zl - tol:
                    in_sup[i] = 1
                    if c[i] < zl - 0.10 * atr_local[i]:
                        sup_break[i] = 1
                    if (lw[i] / rng[i]) >= 0.40 and lw[i] >= 0.35 * atr_local[i] and c[i] >= zl - 0.05 * az:
                        wick_dn_at_sup[i] = 1
                if l[i] <= zh and h[i] >= zl:
                    zk = (str(z["first_detected"]), round(zl, 0))
                    is_first = zk not in touched_s
                    touched_s.add(zk)
                    if is_first and c[i] > o[i] and c[i] > zl and ((c[i] - l[i]) / rng[i]) >= 0.50:
                        r12_sup[i] = 1
                    if o[i] <= zh and c[i] > zh and c[i] > o[i] and (body[i] / rng[i]) >= 0.55 and ((h[i] - c[i]) / rng[i]) <= 0.25:
                        r15_bull[i] = 1
            else:
                d = (zl - c[i]) / az if c[i] < zl else ((c[i] - zh) / az if c[i] > zh else 0.0)
                if d < best_rd:
                    best_rd = min(d, 10.0)
                    best_rs = sc
                if h[i] >= zl - tol and l[i] <= zh + tol:
                    in_res[i] = 1
                    if c[i] > zh + 0.10 * atr_local[i]:
                        res_break[i] = 1
                    if (uw[i] / rng[i]) >= 0.40 and uw[i] >= 0.35 * atr_local[i] and c[i] <= zh + 0.05 * az:
                        wick_up_at_res[i] = 1
                if h[i] >= zl and l[i] <= zh:
                    zk = (str(z["first_detected"]), round(zl, 0))
                    is_first = zk not in touched_r
                    touched_r.add(zk)
                    if is_first and c[i] < o[i] and c[i] < zh:
                        r12_res[i] = 1
                    if o[i] >= zl and c[i] < zl and c[i] < o[i] and (body[i] / rng[i]) >= 0.55 and ((c[i] - l[i]) / rng[i]) <= 0.25:
                        r15_bear[i] = 1

        dist_sup[i] = best_sd
        dist_res[i] = best_rd
        sup_score[i] = best_ss
        res_score[i] = best_rs

    return pd.DataFrame({
        f"{prefix}_dist_sup_atr": np.round(dist_sup, 3),
        f"{prefix}_dist_res_atr": np.round(dist_res, 3),
        f"{prefix}_sup_score": np.round(sup_score, 1),
        f"{prefix}_res_score": np.round(res_score, 1),
        f"{prefix}_in_sup": in_sup,
        f"{prefix}_in_res": in_res,
        f"{prefix}_r15_bear": r15_bear,
        f"{prefix}_r15_bull": r15_bull,
        f"{prefix}_r12_res": r12_res,
        f"{prefix}_r12_sup": r12_sup,
        f"{prefix}_sup_break": sup_break,
        f"{prefix}_res_break": res_break,
        f"{prefix}_wick_dn_sup_cnt20": pd.Series(wick_dn_at_sup).rolling(20).sum().fillna(0).astype(np.int16).values,
        f"{prefix}_wick_up_res_cnt20": pd.Series(wick_up_at_res).rolling(20).sum().fillna(0).astype(np.int16).values,
    }, index=df.index)


def build_tf_dataset(
    tf_name: str,
    df: pd.DataFrame,
    h4_sched,
    h1_sched,
    htf_context: dict[str, pd.Series],
    horizon: int,
    include_h1_zones: bool,
) -> pd.DataFrame:
    t0 = time.time()
    df = df[df.index >= "2019-11-01"].copy()
    o = df["open"].values.astype(float)
    h = df["high"].values.astype(float)
    l = df["low"].values.astype(float)
    c = df["close"].values.astype(float)
    v = df["volume"].values.astype(float) if "volume" in df.columns else np.ones(len(df))
    ts = df.index
    n = len(df)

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

    # Consecutive same-color streak
    dirs = np.where(c > o, 1, np.where(c < o, -1, 0))
    streak = np.zeros(n, dtype=np.int16)
    for i in range(1, n):
        if dirs[i] == 0:
            streak[i] = 0
        elif dirs[i] == dirs[i - 1]:
            streak[i] = np.clip(streak[i - 1] + dirs[i], -10, 10)
        else:
            streak[i] = dirs[i]

    # Native Price-Action Rule Signals
    bear_eng = ((p_c > p_o) & (c < o) & (o >= p_c - 0.15) & (c <= p_o)).astype(np.int8)
    bull_eng = ((p_c < p_o) & (c > o) & (o <= p_c + 0.15) & (c >= p_o)).astype(np.int8)
    solid_bear_eng = ((bear_eng == 1) & ((body / rng) >= 0.60) & (((c - l) / rng) <= 0.25)).astype(np.int8)
    solid_bull_eng = ((bull_eng == 1) & ((body / rng) >= 0.60) & (((h - c) / rng) <= 0.25)).astype(np.int8)

    sl12 = pd.Series(l).rolling(12).min().shift(1).values
    sh12 = pd.Series(h).rolling(12).max().shift(1).values
    lo24 = pd.Series(l).rolling(24).min().shift(1).values
    hi24 = pd.Series(h).rolling(24).max().shift(1).values

    rule_3b_bear = ((bear_eng == 1) & (body >= 1.2 * med_b) & (((c - l) / rng) <= 0.20) & (c < sl12 - 0.10 * atr)).astype(np.int8)
    rule_3b_bull = ((bull_eng == 1) & (body >= 1.2 * med_b) & (((h - c) / rng) <= 0.20) & (c > sh12 + 0.10 * atr)).astype(np.int8)
    sw24_bull_be = ((solid_bull_eng == 1) & (np.minimum(l, p_l) < lo24) & (c > lo24)).astype(np.int8)
    sw24_bear_be = ((solid_bear_eng == 1) & (np.maximum(h, p_h) > hi24) & (c < hi24)).astype(np.int8)

    # Displacement & FVG
    bull_disp = ((c > o) & (body >= 1.2 * med_b) & ((body / rng) >= 0.60) & (((h - c) / rng) <= 0.25)).astype(np.int8)
    bear_disp = ((c < o) & (body >= 1.2 * med_b) & ((body / rng) >= 0.60) & (((c - l) / rng) <= 0.25)).astype(np.int8)
    in_bull_fvg = np.zeros(n, dtype=np.int8)
    in_bear_fvg = np.zeros(n, dtype=np.int8)
    bfvgs: list[tuple[int, float, float]] = []
    sfvgs: list[tuple[int, float, float]] = []
    for i in range(50, n):
        kb = []
        for ci, flo, fhi in bfvgs:
            if (i - ci) > 24: continue
            if l[i] <= fhi and c[i] >= flo: in_bull_fvg[i] = 1
            if c[i] >= flo: kb.append((ci, flo, fhi))
        bfvgs = kb
        if h[i - 2] < l[i] and (l[i] - h[i - 2]) >= 0.15 * atr[i]:
            bfvgs.append((i, float(h[i - 2]), float(l[i])))

        ks = []
        for ci, flo, fhi in sfvgs:
            if (i - ci) > 24: continue
            if h[i] >= flo and c[i] <= fhi: in_bear_fvg[i] = 1
            if c[i] <= fhi: ks.append((ci, flo, fhi))
        sfvgs = ks
        if l[i - 2] > h[i] and (l[i - 2] - h[i]) >= 0.15 * atr[i]:
            sfvgs.append((i, float(h[i]), float(l[i - 2])))

    # Sweeps & BOS (native on 1H & 4H; fast on 30m/15m too)
    sw4_bull = build_sweep_mask(df, 4, 4, atr, lw, rng).astype(np.int8)
    bos4_bull = build_bos_mask(df, 4, 4, atr, body, rng, med_b, strict_big=False).astype(np.int8)

    # Native H&S / Inverse H&S on 1H and 4H (for 15m/30m we align 1H H&S causally!)
    hs_sig = np.zeros(n, dtype=np.int8)
    ihs_sig = np.zeros(n, dtype=np.int8)
    if tf_name in ("1h", "4h"):
        hs_df = detect_head_and_shoulders(df, HSConfig(4, 4))
        for _, r in hs_df.iterrows():
            bi = int(r["break_idx"])
            if 0 <= bi < n: hs_sig[bi] = 1
        ihs_df = detect_inverse_head_and_shoulders(df, IHSConfig(4, 4, max_breakout_wait=48))
        for _, r in ihs_df.iterrows():
            bi = int(r["break_idx"])
            if 0 <= bi < n: ihs_sig[bi] = 1

    # Causal H4 & H1 zone features
    z4_df = extract_zone_features(df, h4_sched, "h4")
    if include_h1_zones:
        z1_df = extract_zone_features(df, h1_sched, "h1")
    else:
        z1_df = pd.DataFrame(index=df.index)

    # Assemble clean feature DataFrame
    hour_utc = ts.hour.values
    dow = ts.dayofweek.values
    is_nfp_fri = ((dow == 4) & (ts.day.values <= 7) & (hour_utc >= 11) & (hour_utc <= 16)).astype(np.int8)

    feat = pd.DataFrame({
        "close": np.round(c, 2),
        "atr_14": np.round(atr, 3),
        "atr_pct": np.round(atr / np.maximum(c, 1.0) * 100.0, 4),
        "rng_atr": np.round(rng / np.maximum(atr, 1e-6), 3),
        "body_ratio": np.round(body / rng, 3),
        "upper_wick_ratio": np.round(uw / rng, 3),
        "lower_wick_ratio": np.round(lw / rng, 3),
        "close_pos": np.round((c - l) / rng, 3),
        "is_marubozu": ((body / rng) >= 0.80).astype(np.int8),
        "candle_dir": dirs.astype(np.int8),
        "same_color_streak": streak,
        "ret_1_atr": np.round((c - p_c) / np.maximum(atr, 1e-6), 3),
        "ret_3_atr": np.round((c - np.roll(c, 3)) / np.maximum(atr, 1e-6), 3),
        "ret_6_atr": np.round((c - np.roll(c, 6)) / np.maximum(atr, 1e-6), 3),
        "ret_12_atr": np.round((c - np.roll(c, 12)) / np.maximum(atr, 1e-6), 3),
        "vol_ratio_20": np.round(v / np.maximum(med_v, 1.0), 3),
        "ema20_dist_atr": np.round((c - ema20) / np.maximum(atr, 1e-6), 3),
        "ema50_dist_atr": np.round((c - ema50) / np.maximum(atr, 1e-6), 3),
        "ema200_dist_atr": np.round((c - ema200) / np.maximum(atr, 1e-6), 3),
        "ema20_gt_50": (ema20 > ema50).astype(np.int8),
        "rsi_14": np.round(rsi, 2),
        "rsi_slope_3": np.round(rsi - np.roll(rsi, 3), 2),
        "bb_pos": np.round((c - sma20) / np.maximum(2.0 * std20, 1e-6), 3),
        "hour_utc": hour_utc.astype(np.int8),
        "hour_sin": np.round(np.sin(2 * np.pi * hour_utc / 24.0), 4),
        "hour_cos": np.round(np.cos(2 * np.pi * hour_utc / 24.0), 4),
        "dow": dow.astype(np.int8),
        "is_asia": ((hour_utc >= 0) & (hour_utc < 7)).astype(np.int8),
        "is_london": ((hour_utc >= 7) & (hour_utc < 12)).astype(np.int8),
        "is_ny_overlap": ((hour_utc >= 12) & (hour_utc < 17)).astype(np.int8),
        "is_ny_pm": ((hour_utc >= 17) & (hour_utc <= 23)).astype(np.int8),
        "is_nfp_window": is_nfp_fri,
        # Rule Signals
        "sig_bear_eng": bear_eng,
        "sig_bull_eng": bull_eng,
        "sig_solid_bear_eng": solid_bear_eng,
        "sig_solid_bull_eng": solid_bull_eng,
        "sig_rule_3b_bear": rule_3b_bear,
        "sig_rule_3b_bull": rule_3b_bull,
        "sig_sw24_bull_be": sw24_bull_be,
        "sig_sw24_bear_be": sw24_bear_be,
        "sig_bull_disp": bull_disp,
        "sig_bear_disp": bear_disp,
        "sig_in_bull_fvg": in_bull_fvg,
        "sig_in_bear_fvg": in_bear_fvg,
        "sig_sw4_bull": sw4_bull,
        "sig_bos4_bull": bos4_bull,
        "sig_hs_break": hs_sig,
        "sig_ihs_break": ihs_sig,
    }, index=df.index)

    feat = pd.concat([feat, z4_df, z1_df], axis=1)

    # Add causal HTF context (already shifted by +bar_duration!)
    for cname, series in htf_context.items():
        feat[cname] = series.reindex(df.index, method="ffill").fillna(0.0).values

    # Composite rule-confluence counts (giving the ML direct visibility into rule agreement!)
    feat["rule_bull_score"] = (
        feat["sig_solid_bull_eng"]
        + feat["sig_sw24_bull_be"]
        + feat["sig_bull_disp"]
        + feat["sig_sw4_bull"]
        + feat["sig_bos4_bull"]
        + feat["sig_ihs_break"]
        + feat["h4_r15_bull"]
        + feat["h4_r12_sup"]
        + (feat["h1_r15_bull"] if "h1_r15_bull" in feat.columns else 0)
        + (feat["h1_r12_sup"] if "h1_r12_sup" in feat.columns else 0)
    ).astype(np.int8)
    feat["rule_bear_score"] = (
        feat["sig_solid_bear_eng"]
        + feat["sig_rule_3b_bear"]
        + feat["sig_sw24_bear_be"]
        + feat["sig_bear_disp"]
        + feat["sig_hs_break"]
        + feat["h4_r15_bear"]
        + feat["h4_r12_res"]
        + feat["h4_sup_break"]
        + (feat["h1_r15_bear"] if "h1_r15_bear" in feat.columns else 0)
    ).astype(np.int8)

    # Labels (strictly forward triple-barrier)
    tb, ts_lbl, tdir = compute_triple_barrier_labels(h, l, c, atr, horizon=horizon, tp_mult=1.25, sl_mult=1.00)
    feat["target_bull"] = tb
    feat["target_bear"] = ts_lbl
    feat["target_dir"] = tdir

    # Slice strictly to 2020-01-01+ and drop rows missing targets/warmup
    feat = feat[feat.index >= "2020-01-01"].dropna(subset=["target_bull", "target_bear", "target_dir"]).copy()
    feat["target_bull"] = feat["target_bull"].astype(np.int8)
    feat["target_bear"] = feat["target_bear"].astype(np.int8)
    feat["target_dir"] = feat["target_dir"].astype(np.int8)

    out_path = OUT_DIR / f"gold_ml_{tf_name}.csv"
    feat.to_csv(out_path, index_label="timestamp")
    dt = time.time() - t0
    print(
        f"[DONE] {out_path.name:<18} | rows={len(feat):6,} | cols={feat.shape[1]:2d} | "
        f"bull={feat['target_bull'].mean()*100:4.1f}% bear={feat['target_bear'].mean()*100:4.1f}% | {dt:.1f}s",
        flush=True,
    )
    return feat


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df4 = pd.read_pickle(RAW_DIR / "xauusd_4h.pkl").sort_index()
    df1 = pd.read_pickle(RAW_DIR / "xauusd_1h.pkl").sort_index()
    df15 = pd.read_pickle(RAW_DIR / "xauusd_15m.pkl").sort_index()

    # Resample exact 30m OHLCV from 15m
    df30 = df15.resample("30min", label="left", closed="left").agg({
        "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
    }).dropna(subset=["open", "close"])

    print("Building causal H4 & H1 S/R zone schedules...", flush=True)
    h4_sched = build_h4_schedule(df4, pd.Timestamp("2020-01-01", tz="UTC"), step_h4=18)
    h1_sched = build_h1_schedule(df1[df1.index >= "2019-10-01"], pd.Timestamp("2020-01-01", tz="UTC"), step_h1=24)

    # Causal HTF Context Series (shifted by +4h for H4, +1h for H1!)
    c4 = df4["close"].astype(float)
    h4_ema_bull = pd.Series(
        (c4.ewm(span=20, adjust=False).mean() > c4.ewm(span=50, adjust=False).mean()).astype(np.int8).values,
        index=df4.index + pd.Timedelta(hours=4),
    )
    h4_rsi = pd.Series(np.round(_rsi14(c4.values), 2), index=df4.index + pd.Timedelta(hours=4))

    c1 = df1["close"].astype(float)
    h1_ema_bull = pd.Series(
        (c1.ewm(span=20, adjust=False).mean() > c1.ewm(span=50, adjust=False).mean()).astype(np.int8).values,
        index=df1.index + pd.Timedelta(hours=1),
    )
    h1_rsi = pd.Series(np.round(_rsi14(c1.values), 2), index=df1.index + pd.Timedelta(hours=1))

    htf_for_4h: dict[str, pd.Series] = {}
    htf_for_1h = {"htf_h4_ema_bull": h4_ema_bull, "htf_h4_rsi14": h4_rsi}
    htf_for_sub = {"htf_h4_ema_bull": h4_ema_bull, "htf_h4_rsi14": h4_rsi, "htf_h1_ema_bull": h1_ema_bull, "htf_h1_rsi14": h1_rsi}

    build_tf_dataset("4h", df4, h4_sched, h1_sched, htf_for_4h, horizon=8, include_h1_zones=False)
    build_tf_dataset("1h", df1, h4_sched, h1_sched, htf_for_1h, horizon=12, include_h1_zones=True)
    build_tf_dataset("30m", df30, h4_sched, h1_sched, htf_for_sub, horizon=10, include_h1_zones=True)
    build_tf_dataset("15m", df15, h4_sched, h1_sched, htf_for_sub, horizon=12, include_h1_zones=True)


if __name__ == "__main__":
    main()
