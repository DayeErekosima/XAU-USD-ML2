"""Interactive Backtesting Engine, AI Prediction Diagnostics (FPR/FNR/Recall/Precision/AUC),
and Technical Analytics for EUR/USD (strictly zero-lookahead 6-year unseen OOS 2021–2026).
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from app.config import ARTIFACT_DIR
from app.data.candles import load_candles
from app.data.fundamentals import load_fundamentals
from app.ml.macro_swing_engine import MacroGateConfig
from app.ml.swing_features import build_core_eurusd_dataset
from app.ml.workbench import _walk_forward_oos_probs

OOS_CACHE_PATH = ARTIFACT_DIR / "oos_walkforward_probs.pkl"


def get_oos_probs_df(force_rebuild: bool = False) -> pd.DataFrame:
    """Return cached 6-year strictly unseen OOS probabilities (tcn_gru, hybrid, tabular)."""
    if OOS_CACHE_PATH.exists() and not force_rebuild:
        return pd.read_pickle(OOS_CACHE_PATH)
    df_1d, X = build_core_eurusd_dataset(load_candles("1d"), load_fundamentals())
    oos = _walk_forward_oos_probs(df_1d, X, MacroGateConfig())
    out = pd.DataFrame(oos, index=df_1d.index)
    OOS_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_pickle(OOS_CACHE_PATH)
    return out


def compute_prediction_diagnostics(
    model_mode: Literal["tcn_gru", "hybrid", "tabular"] = "tcn_gru",
    conf_thresh: float = 0.55,
    start_date: str = "2021-01-01",
    end_date: str = "2026-12-31",
) -> dict[str, Any]:
    """Compute confusion matrix, FPR, FNR, Precision, Recall, Specificity, F1, ROC-AUC,
    calibration curve, threshold sweep, and time-series plot data (price vs predicted prob).
    """
    df_1d, _ = build_core_eurusd_dataset(load_candles("1d"), load_fundamentals())
    oos_df = get_oos_probs_df()

    y_true = pd.Series(np.where(df_1d["close"].shift(-20) > df_1d["close"], 1.0, 0.0), index=df_1d.index)
    y_true.iloc[-20:] = np.nan

    sub = pd.DataFrame(
        {
            "close": df_1d["close"],
            "prob": oos_df[model_mode],
            "y": y_true,
        }
    ).loc[start_date:end_date].dropna()

    if sub.empty:
        return {"ok": False, "error": "No OOS samples in selected date range."}

    p = np.clip(sub["prob"].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
    y = sub["y"].to_numpy(dtype=int)

    # Active-signal mask (confidence >= conf_thresh on either BUY or SELL side)
    active = (p >= conf_thresh) | ((1.0 - p) >= conf_thresh)
    p_act = p[active]
    y_act = y[active]
    y_hat = (p_act >= 0.5).astype(int)

    tp = int(np.sum((y_hat == 1) & (y_act == 1)))
    fp = int(np.sum((y_hat == 1) & (y_act == 0)))
    tn = int(np.sum((y_hat == 0) & (y_act == 0)))
    fn = int(np.sum((y_hat == 0) & (y_act == 1)))

    total = max(tp + fp + tn + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)  # TPR
    specificity = tn / max(tn + fp, 1)  # TNR
    fpr = fp / max(fp + tn, 1)
    fnr = fn / max(fn + tp, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    acc = (tp + tn) / total
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else 0.5
    ll = float(log_loss(y, p))
    brier = float(brier_score_loss(y, p))

    # Threshold sensitivity table (0.50 -> 0.64)
    sweep = []
    for th in (0.50, 0.53, 0.55, 0.57, 0.60, 0.63):
        m = (p >= th) | ((1.0 - p) >= th)
        if m.sum() < 10:
            continue
        yh, yt = (p[m] >= 0.5).astype(int), y[m]
        _tp = int(np.sum((yh == 1) & (yt == 1)))
        _fp = int(np.sum((yh == 1) & (yt == 0)))
        _tn = int(np.sum((yh == 0) & (yt == 0)))
        _fn = int(np.sum((yh == 0) & (yt == 1)))
        sweep.append(
            {
                "threshold": th,
                "coverage_pct": round(float(m.mean() * 100.0), 1),
                "samples": int(m.sum()),
                "accuracy_pct": round(float((_tp + _tn) / max(len(yt), 1) * 100.0), 1),
                "precision_pct": round(float(_tp / max(_tp + _fp, 1) * 100.0), 1),
                "recall_pct": round(float(_tp / max(_tp + _fn, 1) * 100.0), 1),
                "fpr_pct": round(float(_fp / max(_fp + _tn, 1) * 100.0), 1),
                "fnr_pct": round(float(_fn / max(_fn + _tp, 1) * 100.0), 1),
            }
        )

    # Calibration curve (8 bins)
    bins = np.linspace(0.25, 0.75, 9)
    calib = []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        bm = (p >= b0) & (p < b1)
        if bm.sum() >= 5:
            calib.append(
                {
                    "bin": f"{int(b0*100)}–{int(b1*100)}%",
                    "pred_avg_pct": round(float(p[bm].mean() * 100.0), 1),
                    "actual_up_pct": round(float(y[bm].mean() * 100.0), 1),
                    "count": int(bm.sum()),
                }
            )

    # Time-series points for plotting Price vs Predicted Prob + Correct/Wrong markers
    series = []
    for ts, row in sub.iterrows():
        pr = float(row["prob"])
        yt = int(row["y"])
        pred_up = pr >= 0.5
        is_active = (pr >= conf_thresh) or ((1.0 - pr) >= conf_thresh)
        series.append(
            {
                "time": int(ts.timestamp()),
                "date": ts.strftime("%Y-%m-%d"),
                "close": round(float(row["close"]), 5),
                "prob_up": round(pr * 100.0, 2),
                "actual_up": yt,
                "active": bool(is_active),
                "correct": bool(pred_up == (yt == 1)),
            }
        )

    return {
        "model_mode": model_mode,
        "conf_thresh": conf_thresh,
        "samples_total": int(len(sub)),
        "samples_active": int(active.sum()),
        "coverage_pct": round(float(active.mean() * 100.0), 1),
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "metrics": {
            "accuracy_pct": round(acc * 100.0, 2),
            "precision_pct": round(precision * 100.0, 2),
            "recall_tpr_pct": round(recall * 100.0, 2),
            "specificity_tnr_pct": round(specificity * 100.0, 2),
            "fpr_pct": round(fpr * 100.0, 2),
            "fnr_pct": round(fnr * 100.0, 2),
            "f1_pct": round(f1 * 100.0, 2),
            "roc_auc": round(auc, 4),
            "log_loss": round(ll, 4),
            "brier_score": round(brier, 4),
        },
        "threshold_sweep": sweep,
        "calibration": calib,
        "series": series,
    }


def run_interactive_backtest(params: dict[str, Any]) -> dict[str, Any]:
    """Run customizable walk-forward backtest strictly truncated at `cutoff_date` (no data deletion).
    Returns chart candles up to cutoff_date, entry/exit markers, equity curve, KPIs, and trade ledger.
    """
    model_mode = str(params.get("model_mode", "tcn_gru"))
    start_date = str(params.get("start_date", "2021-01-01"))
    cutoff_date = str(params.get("cutoff_date", "2026-12-18"))
    conf_thresh = float(params.get("conf_thresh", 0.55))
    sl_mult = float(params.get("sl_atr_mult", 2.0))
    tp_mult = float(params.get("tp_atr_mult", 3.0))
    horizon_days = int(params.get("horizon_days", 20))
    direction_filter = str(params.get("direction_filter", "ALL")).upper()  # ALL | BUY | SELL
    spread_pips = float(params.get("spread_pips", 1.2))
    max_vix = float(params.get("max_vix", 60.0))
    cot_limit = float(params.get("cot_crowd_limit", 1.8))
    h4_oppose_scale = float(params.get("h4_oppose_scale", 0.5))  # 0.0 = block, 0.5 = half, 1.0 = full
    use_macro_gate = bool(params.get("use_macro_gate", True))
    use_seasonal_tilt = bool(params.get("use_seasonal_tilt", True))
    allowed_months = params.get("months", None)  # optional list[int] 1..12

    df_1d, X_1d = build_core_eurusd_dataset(load_candles("1d"), load_fundamentals())
    df_4h = load_candles("4h")
    oos_df = get_oos_probs_df()
    probs = oos_df[model_mode]

    # Truncate strictly at cutoff_date (replay mode — never touches disk data!)
    h4 = df_4h[(df_4h.index >= "2020-10-01") & (df_4h.index <= cutoff_date) & (df_4h["high"] > df_4h["low"])].copy()
    c4 = h4["close"].astype(float)
    h4["t_4h"] = np.where(c4.ewm(span=20, adjust=False).mean() >= c4.ewm(span=50, adjust=False).mean(), 1.0, -1.0)

    d_sig = pd.DataFrame(
        {
            "prob": probs,
            "atr_1d": df_1d["atr_14"],
            "inf": X_1d["inflation_diff_eu_us"],
            "cot": X_1d["cot_spec_z1y"],
            "brent": X_1d["brent_chg_20d"],
            "eq_c": X_1d["eq_ratio_chg_20d"],
            "vix": X_1d["vix_level"],
            "msin": X_1d["month_sin"],
        },
        index=df_1d.index + pd.Timedelta(hours=24),
    ).sort_index()

    h4_r = h4.reset_index().rename(columns={h4.index.name or "index": "ts"}).sort_values("ts")
    d_r = d_sig.reset_index().rename(columns={d_sig.index.name or "index": "ts"}).sort_values("ts")
    m4 = pd.merge_asof(h4_r, d_r, on="ts", direction="backward").set_index("ts")
    m4 = m4.loc[start_date:cutoff_date].copy()

    if len(m4) < 30:
        return {"ok": False, "error": "Not enough data between start_date and cutoff_date."}

    c = m4["close"].to_numpy()
    h = m4["high"].to_numpy()
    l = m4["low"].to_numpy()
    atr = m4["atr_1d"].to_numpy()
    prob = m4["prob"].to_numpy()
    t4h = m4["t_4h"].to_numpy()
    inf = m4["inf"].to_numpy()
    cot = m4["cot"].to_numpy()
    brent = m4["brent"].to_numpy()
    eq_c = m4["eq_c"].to_numpy()
    vix = m4["vix"].to_numpy()
    msin = m4["msin"].to_numpy()
    months_arr = m4.index.month.to_numpy()
    ts_arr = m4.index

    max_bars = horizon_days * 6
    cost = spread_pips * 0.0001
    equity = 10000.0
    peak = equity
    max_dd = 0.0

    trades: list[dict[str, Any]] = []
    markers: list[dict[str, Any]] = []
    eq_curve: list[dict[str, Any]] = [{"time": int(ts_arr[0].timestamp()), "value": 10000.0}]

    i = 0
    n = len(m4)
    while i < n - 2:
        p = prob[i]
        if not np.isfinite(p) or not np.isfinite(atr[i]) or atr[i] <= 0:
            i += 1
            continue
        if allowed_months and int(months_arr[i]) not in allowed_months:
            i += 1
            continue
        if vix[i] > max_vix:
            i += 1
            continue

        d = 1 if p >= conf_thresh else (-1 if (1.0 - p) >= conf_thresh else 0)
        if d == 0:
            i += 1
            continue
        if direction_filter == "BUY" and d != 1:
            i += 1
            continue
        if direction_filter == "SELL" and d != -1:
            i += 1
            continue

        votes = (1 if inf[i] > 0 else -1) + (1 if cot[i] > 0 else -1) + (-1 if brent[i] > 0 else 1) + (1 if eq_c[i] > 0 else -1)
        if use_macro_gate and ((d == 1 and votes <= -2) or (d == -1 and votes >= 2)):
            i += 1
            continue
        if (d == 1 and cot[i] > cot_limit) or (d == -1 and cot[i] < -cot_limit):
            i += 1
            continue
        if h4_oppose_scale <= 0.0 and t4h[i] != d:
            i += 1
            continue

        sz = 1.0
        if vix[i] >= 28.0:
            sz *= 0.5
        if t4h[i] != d:
            sz *= h4_oppose_scale
        if use_seasonal_tilt:
            if (d == 1 and msin[i] > 0.2) or (d == -1 and msin[i] < -0.2):
                sz *= 1.25
            elif (d == 1 and msin[i] < -0.2) or (d == -1 and msin[i] > 0.2):
                sz *= 0.75

        entry = c[i]
        rdist = sl_mult * atr[i]
        sl_px = entry - d * rdist
        tp_px = entry + d * tp_mult * atr[i]

        end_j = min(i + max_bars, n - 1)
        ex, ex_px, reason = end_j, c[end_j], "TIME"
        for j in range(i + 1, end_j + 1):
            if (d == 1 and l[j] <= sl_px) or (d == -1 and h[j] >= sl_px):
                ex, ex_px, reason = j, sl_px, "SL"
                break
            if (d == 1 and h[j] >= tp_px) or (d == -1 and l[j] <= tp_px):
                ex, ex_px, reason = j, tp_px, "TP"
                break

        net = d * (ex_px - entry) - cost
        rm = (net / rdist) * sz
        pips = net * 10000.0
        equity *= 1.0 + 0.01 * rm
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak - equity) / peak * 100.0)

        t_in = ts_arr[i]
        t_out = ts_arr[ex]
        side_str = "BUY" if d == 1 else "SELL"
        trades.append(
            {
                "entry_date": t_in.strftime("%Y-%m-%d"),
                "exit_date": t_out.strftime("%Y-%m-%d"),
                "side": side_str,
                "prob_pct": round(max(p, 1.0 - p) * 100.0, 1),
                "size_mult": round(sz, 2),
                "entry_px": round(entry, 5),
                "exit_px": round(ex_px, 5),
                "pips": round(pips, 1),
                "r_mult": round(rm, 2),
                "reason": reason,
                "equity": round(equity, 2),
            }
        )
        # Daily-aligned chart markers (mapped to entry day midnight UTC so LightweightCharts daily candles match!)
        d_entry_ts = int(t_in.normalize().timestamp())
        markers.append(
            {
                "time": d_entry_ts,
                "position": "belowBar" if d == 1 else "aboveBar",
                "color": "#10B981" if pips > 0 else "#F43F5E",
                "shape": "arrowUp" if d == 1 else "arrowDown",
                "text": f"{side_str[0]} {pips:+.0f}p ({reason})",
            }
        )
        eq_curve.append({"time": int(t_out.timestamp()), "value": round(equity, 2)})
        i = ex + 1

    # Truncated Daily candles strictly up to cutoff_date for the interactive backtest chart
    d_chart = df_1d.loc[start_date:cutoff_date].copy()
    candles = [
        {
            "time": int(ts.normalize().timestamp()),
            "open": round(float(r["open"]), 5),
            "high": round(float(r["high"]), 5),
            "low": round(float(r["low"]), 5),
            "close": round(float(r["close"]), 5),
        }
        for ts, r in d_chart.iterrows()
    ]
    # Deduplicate timestamps & filter markers to candle timestamps
    candle_times = {x["time"] for x in candles}
    clean_markers = []
    seen_m = set()
    for m in markers:
        # snap to nearest candle time <= m["time"]
        t = m["time"]
        if t not in candle_times and candles:
            earlier = [ct for ct in candle_times if ct <= t]
            if not earlier:
                continue
            t = max(earlier)
        if t in seen_m:
            continue
        seen_m.add(t)
        clean_markers.append({**m, "time": t})
    clean_markers.sort(key=lambda x: x["time"])

    ra = np.asarray([t["r_mult"] for t in trades], dtype=float)
    yrs = max((pd.Timestamp(cutoff_date) - pd.Timestamp(start_date)).days / 365.25, 0.25)
    if len(ra):
        pf = float(ra[ra > 0].sum() / abs(ra[ra < 0].sum())) if (ra < 0).any() else 9.99
        sh = float((ra.mean() / (ra.std() + 1e-9)) * np.sqrt(len(ra) / yrs))
        summary = {
            "trades": int(len(ra)),
            "win_rate_pct": round(float((ra > 0).mean() * 100.0), 1),
            "profit_factor": round(pf, 2),
            "avg_pips": round(float(np.mean([t["pips"] for t in trades])), 1),
            "total_pips": round(float(np.sum([t["pips"] for t in trades])), 1),
            "return_pct": round((equity / 10000.0 - 1.0) * 100.0, 1),
            "final_equity": round(equity, 2),
            "max_dd_pct": round(max_dd, 1),
            "sharpe": round(sh, 2),
        }
    else:
        summary = {"trades": 0, "win_rate_pct": 0.0, "profit_factor": 0.0, "avg_pips": 0.0, "total_pips": 0.0, "return_pct": 0.0, "final_equity": 10000.0, "max_dd_pct": 0.0, "sharpe": 0.0}

    return {
        "ok": True,
        "cutoff_date": cutoff_date,
        "start_date": start_date,
        "summary": summary,
        "candles": candles,
        "markers": clean_markers,
        "equity_curve": eq_curve,
        "trades": list(reversed(trades)),
    }


def compute_technical_analytics() -> dict[str, Any]:
    """Compute live EUR/USD institutional technical indicators & Supply/Demand zone map."""
    df_1d, X_1d = build_core_eurusd_dataset(load_candles("1d"), load_fundamentals())
    df_4h = load_candles("4h", limit=300)
    df_1h = load_candles("1h", limit=300)
    df_15m = load_candles("15min", limit=300)

    c = df_1d["close"].astype(float)
    h = df_1d["high"].astype(float)
    l = df_1d["low"].astype(float)
    o = df_1d["open"].astype(float)
    v = df_1d["volume"].astype(float)
    atr14 = float(df_1d["atr_14"].iloc[-1])
    px = float(df_15m["close"].iloc[-1])

    sma200 = float(c.rolling(200).mean().iloc[-1])
    tsmom120 = float(((c.iloc[-1] - c.iloc[-121]) / (atr14 * np.sqrt(120))))
    # ADX 14
    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    up_m, dn_m = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0), index=df_1d.index)
    mdm = pd.Series(np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0), index=df_1d.index)
    tr14 = tr.ewm(alpha=1 / 14, adjust=False).mean().replace(0.0, np.nan)
    pdi = 100.0 * pdm.ewm(alpha=1 / 14, adjust=False).mean() / tr14
    mdi = 100.0 * mdm.ewm(alpha=1 / 14, adjust=False).mean() / tr14
    adx14 = float((100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0.0, np.nan)).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])

    log_v = np.log1p(v.clip(lower=0.0))
    vz = (log_v - log_v.rolling(20).mean()) / log_v.rolling(20).std().replace(0.0, np.nan)
    signed_vol5 = float((np.sign(c - o) * vz).rolling(5).mean().iloc[-1])

    big00 = round(px / 0.0100) * 0.0100
    zones = [
        {"name": "20-Day Supply High", "price": round(float(h.iloc[-21:-1].max()), 5), "dist_pips": round((float(h.iloc[-21:-1].max()) - px) * 10000, 1)},
        {"name": "5-Day Supply High", "price": round(float(h.iloc[-6:-1].max()), 5), "dist_pips": round((float(h.iloc[-6:-1].max()) - px) * 10000, 1)},
        {"name": "Prev Day High (PDH)", "price": round(float(h.iloc[-2]), 5), "dist_pips": round((float(h.iloc[-2]) - px) * 10000, 1)},
        {"name": "Nearest .XX00 Handle", "price": round(big00, 5), "dist_pips": round((big00 - px) * 10000, 1)},
        {"name": "Prev Day Low (PDL)", "price": round(float(l.iloc[-2]), 5), "dist_pips": round((float(l.iloc[-2]) - px) * 10000, 1)},
        {"name": "5-Day Demand Low", "price": round(float(l.iloc[-6:-1].min()), 5), "dist_pips": round((float(l.iloc[-6:-1].min()) - px) * 10000, 1)},
        {"name": "20-Day Demand Low", "price": round(float(l.iloc[-21:-1].min()), 5), "dist_pips": round((float(l.iloc[-21:-1].min()) - px) * 10000, 1)},
    ]

    def _tf_stat(df: pd.DataFrame, name: str) -> dict[str, Any]:
        cc = df["close"].astype(float)
        e20, e50 = float(cc.ewm(span=20, adjust=False).mean().iloc[-1]), float(cc.ewm(span=50, adjust=False).mean().iloc[-1])
        return {"tf": name, "trend": "BULLISH" if e20 >= e50 else "BEARISH", "ema20": round(e20, 5), "ema50": round(e50, 5), "spread_pips": round((e20 - e50) * 10000, 1)}

    return {
        "spot_price": round(px, 5),
        "atr_14_pips": round(atr14 * 10000.0, 1),
        "institutional_indicators": [
            {"name": "200-Day SMA Distance", "value": f"{(px - sma200)/atr14:+.2f} ATR", "sub": f"SMA200 = {sma200:.5f}", "bias": "BULLISH" if px >= sma200 else "BEARISH"},
            {"name": "6-Month TSMOM (120d)", "value": f"{tsmom120:+.2f}σ", "sub": "Moskowitz-Ooi-Pedersen", "bias": "BULLISH" if tsmom120 >= 0 else "BEARISH"},
            {"name": "ADX (14) Trend Strength", "value": f"{adx14:.1f}", "sub": "Strong > 25 · Chop < 18", "bias": "BULLISH" if adx14 >= 22 else "NEUTRAL"},
            {"name": "Vol Ratio (20d / 60d)", "value": f"{float(X_1d['vol_ratio_20_60'].iloc[-1]):.2f}×", "sub": "Expansion > 1.0 · Squeeze < 0.8", "bias": "NEUTRAL"},
            {"name": "5-Day Signed Vol Flow", "value": f"{signed_vol5:+.2f}σ", "sub": "OANDA Tick Volume Flow", "bias": "BULLISH" if signed_vol5 >= 0 else "BEARISH"},
            {"name": "Variance Ratio VR(5)", "value": f"{float(X_1d['vr5_60d'].iloc[-1]):.2f}", "sub": "< 1.0 Mean-Rev · > 1.0 Trend", "bias": "NEUTRAL"},
        ],
        "mtf_matrix": [_tf_stat(df_15m, "15m"), _tf_stat(df_1h, "1H"), _tf_stat(df_4h, "4H"), _tf_stat(df_1d, "1D")],
        "zones": zones,
    }
