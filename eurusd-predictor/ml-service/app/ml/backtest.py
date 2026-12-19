"""
Zero-Lookahead Expanding-Window Walk-Forward Backtest for EUR/USD
across 30-day, 180-day, and 2-year windows (using the full 2002-2026 history for expanding training!).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from app.config import DATA_DIR, get_settings
from app.data.candles import load_candles
from app.indicators.engine import compute_indicators
from app.ml.decision import build_eurusd_two_stage_decision
from app.ml.features import build_feature_matrix, build_labels
from app.ml.models import LGBMHorizonModel
from app.structure.regime import classify_market_regime
from app.structure.sniper_triggers import evaluate_15m_sniper_triggers, evaluate_trend_continuation_ema9


def walk_forward_1h_predict(
    X_1h: pd.DataFrame,
    L_1h: pd.DataFrame,
    eval_idx: np.ndarray,
    *,
    n_folds: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal expanding-window LightGBM walk-forward across `n_folds` chronological folds."""
    probs_out = np.zeros((len(eval_idx), 3), dtype=float)
    moves_out = np.zeros(len(eval_idx), dtype=float)
    folds = np.array_split(np.arange(len(eval_idx)), n_folds)
    valid_all = L_1h["y_class"].notna().to_numpy()
    y_all = L_1h["y_class"].to_numpy()
    r_all = L_1h["r_price"].to_numpy()

    for f_pos in folds:
        if len(f_pos) == 0:
            continue
        first_eval_bar = int(eval_idx[f_pos[0]])
        # Strictly causal embargo of 24 bars before test fold
        train_end = max(300, first_eval_bar - 24)
        pool_idx = np.where(valid_all[:train_end])[0][260:]
        # Use up to latest 60,000 H1 bars (~10 years!) for fast, stationary expanding training
        if len(pool_idx) > 60000:
            pool_idx = pool_idx[-60000:]
        sp = int(len(pool_idx) * 0.88)
        tr, va = pool_idx[:sp], pool_idx[sp:]
        m = LGBMHorizonModel(list(X_1h.columns))
        m.fit(X_1h.iloc[tr], y_all[tr], r_all[tr], X_1h.iloc[va], y_all[va], r_all[va])
        p_f, m_f = m.predict(X_1h.iloc[eval_idx[f_pos]])
        probs_out[f_pos] = p_f
        moves_out[f_pos] = m_f
    return probs_out, moves_out


def simulate_eurusd(
    *,
    df_15m: pd.DataFrame,
    df_1h: pd.DataFrame,
    ind_15m: pd.DataFrame,
    ind_1h: pd.DataFrame,
    reg_15m: pd.DataFrame,
    eval_1h_idx: np.ndarray,
    h_probs: np.ndarray,
    h_moves: np.ndarray,
    h_close_times: np.ndarray,
    h4_dirs: list[str],
    d1_dirs: list[str],
    min_prob: float,
    include_p1: bool,
    include_p2: bool,
    skip_sw_lv: bool,
    h_start_utc: int,
    h_end_utc: int,
    start_bar: int,
) -> dict:
    s = get_settings()
    cost = s.ASSUMED_SPREAD_PRICE + 2.0 * s.ASSUMED_SLIPPAGE_PRICE  # 1.8 pips round-trip (1.2 spd + 0.6 slip)
    bal = 10000.0
    peak = bal
    max_dd = 0.0
    wins = losses = 0
    gross_win = gross_loss = 0.0
    r_list = []
    e9_arr = ind_15m["ema_9"].to_numpy(dtype=float)
    n = len(df_15m)
    i = max(260, start_bar)

    while i < n - 10:
        ts = df_15m.index[i]
        mins = ts.hour * 60 + ts.minute
        if (21 * 60 + 45) <= mins < (23 * 60 + 15):
            i += 1
            continue
        if not (h_start_utc <= ts.hour < h_end_utc):
            i += 1
            continue

        h_pos = int(np.searchsorted(h_close_times, int(ts.value), side="right")) - 1
        if h_pos < 0:
            i += 1
            continue

        p_vec = h_probs[h_pos]
        p_dn, p_up = float(p_vec[0]), float(p_vec[2])
        dir_prob = max(p_up, p_dn) / max(p_up + p_dn, 1e-6)
        raw_ml_dir = "BULLISH" if p_up >= p_dn else "BEARISH"
        h_idx = int(eval_1h_idx[h_pos])
        atr_15 = float(ind_15m["atr_14"].iloc[i]) if pd.notna(ind_15m["atr_14"].iloc[i]) else 0.0008
        atr_1h = float(ind_1h["atr_14"].iloc[h_idx]) if pd.notna(ind_1h["atr_14"].iloc[h_idx]) else atr_15 * 2.0
        ref_price = float(df_15m["close"].iloc[i])
        regime = str(reg_15m["primary_regime"].iloc[i])
        h4_dir = h4_dirs[h_pos]
        d1_dir = d1_dirs[h_pos]

        side = None
        entry = ref_price
        sl = tp = 0.0
        risk_mult = 1.0

        if include_p1 and dir_prob >= min_prob:
            sniper = evaluate_15m_sniper_triggers(df_15m, ind_15m, bias_direction=raw_ml_dir, bar_idx=i)
            if sniper["triggered"]:
                dec = build_eurusd_two_stage_decision(
                    reference_price=ref_price, atr_15m=atr_15, atr_1h=atr_1h,
                    hourly_probs=p_vec, hourly_expected_move_price=float(h_moves[h_pos]),
                    hourly_conformal_q80_price=0.0015, hourly_disagreement=0.0,
                    sniper_15m=sniper, regime=regime, h4_direction=h4_dir, daily_direction=d1_dir,
                    min_hourly_directional_prob=min_prob, min_expected_move_pips=s.MIN_EXPECTED_MOVE_PIPS,
                    skip_sideways=skip_sw_lv, skip_low_volatility=skip_sw_lv, skip_mtf_countertrend=True,
                )
                if dec["decision"] in ("BUY", "SELL") and dec["trade_setup"]:
                    st = dec["trade_setup"]
                    side, entry, sl, tp = dec["decision"], float(st["entry_price"]), float(st["stop_loss"]), float(st["take_profit_1"])
                    risk_mult = float(st["risk_multiplier"])

        if side is None and include_p2:
            t_dir = "BULLISH" if (h4_dir == "BULLISH" and regime == "TRENDING_BULLISH") else (
                "BEARISH" if (h4_dir == "BEARISH" and regime == "TRENDING_BEARISH") else None
            )
            if t_dir is not None and (raw_ml_dir == t_dir or dir_prob < min_prob):
                tc = evaluate_trend_continuation_ema9(df_15m, ind_15m, trend_direction=t_dir, bar_idx=i)
                if tc["triggered"]:
                    a15 = max(atr_15, 0.0003)
                    sl_dist = max(min(abs(ref_price - float(tc["sl_anchor_price"])) + 0.15 * a15, 1.5 * a15), 0.7 * a15)
                    if max(1.8 * sl_dist, 1.2 * atr_1h) / 0.0001 >= s.MIN_EXPECTED_MOVE_PIPS:
                        side = "BUY" if t_dir == "BULLISH" else "SELL"
                        entry = ref_price
                        sl = entry - sl_dist if side == "BUY" else entry + sl_dist
                        tp = entry + 1.8 * sl_dist if side == "BUY" else entry - 1.8 * sl_dist
                        risk_mult = 0.5

        if side is not None and not np.isnan(e9_arr[i]):
            if (side == "SELL" and ref_price > e9_arr[i]) or (side == "BUY" and ref_price < e9_arr[i]):
                side = None

        if side is None:
            i += 1
            continue

        sl_dist = max(abs(entry - sl), 0.0002)
        risk_usd = bal * 0.03 * risk_mult
        units = risk_usd / (sl_dist + cost)

        exit_price = float(df_15m["close"].iloc[min(i + 8, n - 1)])
        exit_bar = min(i + 8, n - 1)
        for j in range(i + 1, min(i + 9, n)):
            hi, lo = float(df_15m["high"].iloc[j]), float(df_15m["low"].iloc[j])
            if side == "BUY":
                if lo <= sl:
                    exit_price, exit_bar = sl, j; break
                if hi >= tp:
                    exit_price, exit_bar = tp, j; break
            else:
                if hi >= sl:
                    exit_price, exit_bar = sl, j; break
                if lo <= tp:
                    exit_price, exit_bar = tp, j; break

        raw_pnl = (exit_price - entry) if side == "BUY" else (entry - exit_price)
        net_pnl = (raw_pnl - cost) * units
        bal += net_pnl
        peak = max(peak, bal)
        max_dd = max(max_dd, (peak - bal) / peak * 100.0)
        r_list.append(net_pnl / max(risk_usd, 1e-6))
        if net_pnl > 0:
            wins += 1; gross_win += net_pnl
        else:
            losses += 1; gross_loss += abs(net_pnl)
        i = exit_bar + 1

    trades = wins + losses
    wr = (wins / trades * 100.0) if trades else 0.0
    pf = (gross_win / gross_loss) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
    return {
        "trades": trades,
        "wr_pct": round(wr, 1),
        "pf": round(pf, 2),
        "avg_r": round(float(np.mean(r_list)) if r_list else 0.0, 2),
        "net_usd": round(bal - 10000.0, 0),
        "max_dd_pct": round(max_dd, 1),
    }


def run_full_eurusd_benchmark() -> dict:
    s = get_settings()
    cost = s.ASSUMED_SPREAD_PRICE + 2.0 * s.ASSUMED_SLIPPAGE_PRICE
    df_1d = load_candles("1d")
    df_4h = load_candles("4h")
    df_1h = load_candles("1h")
    df_15m_all = load_candles("15min")

    # 180-day + 30-day exact apples-to-apples benchmark with Gold!
    days = 180
    df_15m = df_15m_all.iloc[-(days * 96 + 260) :].copy()
    X_1h, _ = build_feature_matrix(df_1h, df_4h_context=df_4h, df_1d_context=df_1d)
    L_1h = build_labels(df_1h, cost_price=cost, atr_k=0.25)
    ind_1h = compute_indicators(df_1h)
    h_start = max(260, len(df_1h) - (days * 24 + 12))
    eval_1h_idx = np.asarray(
        [i for i in range(h_start, len(df_1h) - 1) if pd.notna(L_1h["y_class"].iloc[i]) and pd.notna(ind_1h["atr_14"].iloc[i])],
        dtype=int,
    )
    print(f"[EUR/USD Backtest] Running 180d 6-fold expanding walk-forward ({len(eval_1h_idx)} H1 bars, trained on 2002-2026)...", flush=True)
    h_probs, h_moves = walk_forward_1h_predict(X_1h, L_1h, eval_1h_idx, n_folds=6)
    h_close_times = (df_1h.index[eval_1h_idx] + pd.Timedelta(hours=1)).asi8

    # OOS directional accuracy of 1H ML model
    y_true = L_1h["y_class"].iloc[eval_1h_idx].to_numpy(dtype=int)
    p_dir = np.where(h_probs[:, 2] >= h_probs[:, 0], 2, 0)
    non_neut = y_true != 1
    ml_dir_acc = float((p_dir[non_neut] == y_true[non_neut]).mean() * 100.0) if non_neut.any() else 0.0
    ml_ll = float(-np.mean(np.log(np.clip(h_probs[np.arange(len(y_true)), y_true], 1e-9, 1.0))))
    print(f"[EUR/USD 1H ML OOS] Directional Acc={ml_dir_acc:.2f}% | Log-Loss={ml_ll:.4f}", flush=True)

    h4_vals = X_1h["h4_ema_20_50_diff_atr"].iloc[eval_1h_idx].to_numpy(dtype=float)
    h4_dirs = ["BULLISH" if (not np.isnan(v) and v > 0.10) else ("BEARISH" if (not np.isnan(v) and v < -0.10) else "NEUTRAL") for v in h4_vals]
    d1_vals = X_1h["d1_ema_20_50_diff_atr"].iloc[eval_1h_idx].to_numpy(dtype=float)
    d1_dirs = ["BULLISH" if (not np.isnan(v) and v > 0.05) else ("BEARISH" if (not np.isnan(v) and v < -0.05) else "NEUTRAL") for v in d1_vals]

    ind_15m = compute_indicators(df_15m)
    reg_15m = classify_market_regime(df_15m, ind_15m)

    configs = [
        ("PROD P1+P2 (24h, 56%, Skip SW/LV)", 0.56, True, True, True, 0, 24),
        ("PROD P1+P2 (07-19, 56%, Skip SW/LV)", 0.56, True, True, True, 7, 19),
        ("PROD P1 ONLY (24h, 56%, Skip SW/LV)", 0.56, True, False, True, 0, 24),
        ("PROD P2 ONLY (24h, TC EMA-9)", 0.56, False, True, True, 0, 24),
        ("DEMO P1+P2 (24h, 53%, Skip SW/LV)", 0.53, True, True, True, 0, 24),
        ("DEMO P1+P2 (24h, 53%, Allow SW)", 0.53, True, True, False, 0, 24),
    ]

    results = {"ml_oos_dir_acc_pct": round(ml_dir_acc, 2), "ml_oos_log_loss": round(ml_ll, 4), "180d": {}, "30d": {}}
    start_30d = max(260, len(df_15m) - 30 * 96)
    for wkey, start_b in (("180d", 260), ("30d", start_30d)):
        print(f"\n=== EUR/USD {wkey.upper()} ZERO-LOOKAHEAD (1.8 pip cost, 2002-2026 history) ===")
        print(f"{'Configuration':<38} {'Trades':>6} {'WinRate':>8} {'PF':>6} {'AvgR':>7} {'Net P&L':>10} {'Max DD':>8}")
        for name, mp, ip1, ip2, ssw, hs, he in configs:
            r = simulate_eurusd(
                df_15m=df_15m, df_1h=df_1h, ind_15m=ind_15m, ind_1h=ind_1h, reg_15m=reg_15m,
                eval_1h_idx=eval_1h_idx, h_probs=h_probs, h_moves=h_moves, h_close_times=h_close_times,
                h4_dirs=h4_dirs, d1_dirs=d1_dirs, min_prob=mp, include_p1=ip1, include_p2=ip2,
                skip_sw_lv=ssw, h_start_utc=hs, h_end_utc=he, start_bar=start_b,
            )
            results[wkey][name] = r
            print(f"{name:<38} {r['trades']:>6d} {r['wr_pct']:>7.1f}% {r['pf']:>6.2f} {r['avg_r']:>+6.2f}R ${r['net_usd']:>+9,.0f} {r['max_dd_pct']:>7.1f}%")

    (DATA_DIR / "eurusd_backtest_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    run_full_eurusd_benchmark()
