from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.config import get_settings
from app.data.candles import aggregate_candles, load_candles
from app.indicators.engine import compute_indicators
from app.ml.backtest import _walk_forward_1h_predict
from app.ml.decision import build_two_stage_decision
from app.ml.features import build_feature_matrix, build_labels
from app.structure.regime import classify_market_regime
from app.structure.sniper_triggers import evaluate_15m_sniper_triggers


def compute_calibration_report(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 8) -> dict[str, Any]:
    """
    Phase 5 Step 5.1: Strictly out-of-sample probability calibration diagnostics.
    Computes Expected Calibration Error (ECE) for all 3 classes AND conditional directional probability p_dir.
    """
    y_true = np.asarray(y_true, dtype=int)
    probs = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    probs = probs / probs.sum(axis=1, keepdims=True)
    n = len(y_true)
    if n == 0:
        return {"n_samples": 0, "classes": {}, "conditional_dir": {}}

    class_names = {0: "p_down", 1: "p_neutral", 2: "p_up"}
    classes_out: dict[str, Any] = {}
    for cls_idx, cname in class_names.items():
        p_c = probs[:, cls_idx]
        y_c = (y_true == cls_idx).astype(float)
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        buckets = []
        for b in range(n_bins):
            mask = (p_c >= edges[b]) & (p_c < edges[b + 1] if b < n_bins - 1 else p_c <= edges[b + 1])
            cnt = int(np.sum(mask))
            if cnt == 0:
                continue
            avg_p = float(np.mean(p_c[mask]))
            obs_f = float(np.mean(y_c[mask]))
            ece += (cnt / n) * abs(avg_p - obs_f)
            buckets.append({
                "bin": f"{edges[b]:.2f}-{edges[b+1]:.2f}",
                "count": cnt,
                "mean_pred": round(avg_p, 4),
                "observed_freq": round(obs_f, 4),
            })
        classes_out[cname] = {"ece": round(ece, 4), "buckets": buckets}

    # Conditional directional probability reliability on non-neutral realized bars
    non_neut = y_true != 1
    p_up, p_dn = probs[:, 2], probs[:, 0]
    p_dir = np.maximum(p_up, p_dn) / np.maximum(p_up + p_dn, 1e-6)
    pred_up = p_up >= p_dn
    correct_dir = ((pred_up & (y_true == 2)) | ((~pred_up) & (y_true == 0))).astype(float)

    dir_buckets = []
    dir_ece = 0.0
    n_dir = int(np.sum(non_neut))
    for lo, hi in [(0.50, 0.52), (0.52, 0.54), (0.54, 0.56), (0.56, 0.58), (0.58, 1.01)]:
        mask = non_neut & (p_dir >= lo) & (p_dir < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        mp = float(np.mean(p_dir[mask]))
        of = float(np.mean(correct_dir[mask]))
        if n_dir > 0:
            dir_ece += (cnt / n_dir) * abs(mp - of)
        dir_buckets.append({
            "bin": f"{int(lo*100)}-{int(min(hi,1.0)*100)}%",
            "count": cnt,
            "mean_pred": round(mp, 4),
            "observed_acc": round(of, 4),
        })

    # P_neutral distribution summary
    p_neut = probs[:, 1]
    return {
        "n_samples": n,
        "classes": classes_out,
        "p_neutral_quantiles": {
            "p25": round(float(np.quantile(p_neut, 0.25)), 4),
            "p50": round(float(np.quantile(p_neut, 0.50)), 4),
            "p75": round(float(np.quantile(p_neut, 0.75)), 4),
            "p90": round(float(np.quantile(p_neut, 0.90)), 4),
            "pct_ge_55": round(float(np.mean(p_neut >= 0.55) * 100.0), 2),
        },
        "conditional_dir": {
            "n_non_neutral": n_dir,
            "ece": round(dir_ece, 4),
            "buckets": dir_buckets,
        },
    }


def classify_ex_ante_opportunity(
    df_15m: pd.DataFrame,
    pos: int,
    atr_15m: float,
    *,
    fav_atr_mult: float = 1.8,
    adv_atr_mult: float = 1.0,
    horizon_bars: int = 8,
) -> Literal["BULLISH", "BEARISH", "NONE"]:
    """
    Phase 4 Step 4.3: Strictly ex-ante qualifying move label (research metric only).
    Returns 'BULLISH' if forward 2-hour path reaches +1.8*ATR_15m before -1.0*ATR_15m (conservative
    tie-break on same bar), 'BEARISH' for symmetric downward path, else 'NONE'.
    """
    entry = float(df_15m["close"].iloc[pos])
    fav_dist = fav_atr_mult * max(atr_15m, 1.5)
    adv_dist = adv_atr_mult * max(atr_15m, 1.5)

    bull_hit, bear_hit = False, False
    bull_dead, bear_dead = False, False

    for fwd in range(1, horizon_bars + 1):
        if pos + fwd >= len(df_15m):
            break
        fh = float(df_15m["high"].iloc[pos + fwd])
        fl = float(df_15m["low"].iloc[pos + fwd])
        if not bull_dead and not bull_hit:
            if fl <= entry - adv_dist:
                bull_dead = True
            elif fh >= entry + fav_dist:
                bull_hit = True
        if not bear_dead and not bear_hit:
            if fh >= entry + adv_dist:
                bear_dead = True
            elif fl <= entry - fav_dist:
                bear_hit = True

    if bull_hit and not bear_hit:
        return "BULLISH"
    if bear_hit and not bull_hit:
        return "BEARISH"
    return "NONE"


def compute_trade_mae_mfe(
    df_15m: pd.DataFrame,
    entry_pos: int,
    exit_pos: int,
    *,
    direction: str,
    entry_price: float,
    sl_dist: float,
    atr_15m: float,
) -> dict[str, Any]:
    """Phase 4 Step 4.6: Exact post-entry MAE & MFE in USD, ATR units, and R-multiples."""
    sl_safe = max(sl_dist, 0.5)
    atr_safe = max(atr_15m, 1.0)
    max_fav = 0.0
    max_adv = 0.0
    bars_to_mfe = 0
    bars_to_mae = 0

    for fwd in range(1, max(1, exit_pos - entry_pos) + 1):
        if entry_pos + fwd >= len(df_15m):
            break
        fb = df_15m.iloc[entry_pos + fwd]
        fh, fl = float(fb["high"]), float(fb["low"])
        if direction == "BUY":
            fav = max(0.0, fh - entry_price)
            adv = max(0.0, entry_price - fl)
        else:
            fav = max(0.0, entry_price - fl)
            adv = max(0.0, fh - entry_price)
        if fav > max_fav:
            max_fav = fav
            bars_to_mfe = fwd
        if adv > max_adv:
            max_adv = adv
            bars_to_mae = fwd

    mfe_r = max_fav / sl_safe
    mae_r = max_adv / sl_safe
    return {
        "mfe_usd": round(max_fav, 2),
        "mae_usd": round(max_adv, 2),
        "mfe_atr": round(max_fav / atr_safe, 2),
        "mae_atr": round(max_adv / atr_safe, 2),
        "mfe_r": round(mfe_r, 2),
        "mae_r": round(mae_r, 2),
        "bars_to_mfe": bars_to_mfe,
        "bars_to_mae": bars_to_mae,
        "reached_0_5r": mfe_r >= 0.5,
        "reached_1_0r": mfe_r >= 1.0,
        "reached_1_5r": mfe_r >= 1.5,
        "reached_1_8r": mfe_r >= 1.8,
    }


def run_ablation_and_opportunity_audit(
    *,
    days: int = 180,
    include_h4_features: bool = False,
    decision_kwargs: dict[str, Any] | None = None,
    breakeven_at_1r: bool = False,
    initial_balance_usd: float = 10_000.0,
    risk_per_trade_pct: float = 3.0,
    max_hold_bars_15m: int = 8,
    precomputed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Unified, strictly zero-lookahead 180-day 6-fold expanding-window Walk-Forward evaluator
    supporting Phase 4 (Opportunity Audit + MAE/MFE + Breakeven +1R), Phase 5 (Calibration + EV_R),
    and Phase 6 (Controlled Ablation Experiments A–G) on identical folds & costs!
    """
    settings = get_settings()
    dkw = dict(decision_kwargs or {})

    if precomputed is not None:
        df_15m = precomputed["df_15m"]
        df_1h = precomputed["df_1h"]
        ind_15m = precomputed["ind_15m"]
        ind_1h = precomputed["ind_1h"]
        reg_15m = precomputed["reg_15m"]
        eval_1h_idx = precomputed["eval_1h_idx"]
        h_probs = precomputed["h_probs"]
        h_moves = precomputed["h_moves"]
        h_close_times = precomputed["h_close_times"]
        h4_dir_by_1h = precomputed.get("h4_dir_by_1h")
        calibration = precomputed["calibration"]
        ml_oos = precomputed["ml_oos"]
    else:
        warmup_15m, warmup_1h = 260, 260
        target_15m = max(96, int(days * 96))
        target_1h = max(48, int(days * 24) + 12)
        df_15m = load_candles("15min", limit=target_15m + warmup_15m)
        df_1h = load_candles("1h")
        df_1d = load_candles("1d")
        df_4h = aggregate_candles(load_candles("15min"), "4h") if include_h4_features else None

        X_1h, _ = build_feature_matrix(
            df_1h,
            horizon="1h",
            assumed_spread_usd=settings.ASSUMED_SPREAD_USD,
            df_1d_context=df_1d,
            df_4h_context=df_4h,
            include_h4=include_h4_features,
        )
        labels_1h = build_labels(
            df_1h,
            horizon="1h",
            assumed_spread_usd=settings.ASSUMED_SPREAD_USD,
            assumed_slippage_usd=settings.ASSUMED_SLIPPAGE_USD,
            atr_k=0.25,
        )
        ind_1h, _ = compute_indicators(df_1h, timeframe="1h", assumed_spread_usd=settings.ASSUMED_SPREAD_USD)
        h_start = max(warmup_1h, len(df_1h) - target_1h)
        eval_1h_idx = np.asarray(
            [i for i in range(h_start, len(df_1h) - 1) if pd.notna(labels_1h["y_class"].iloc[i]) and pd.notna(ind_1h["atr_14"].iloc[i])],
            dtype=int,
        )
        h_probs, h_moves, _ = _walk_forward_1h_predict(X_1h, labels_1h, eval_1h_idx)
        y_true_1h = labels_1h["y_class"].iloc[eval_1h_idx].to_numpy(dtype=int)
        r_true_1h = labels_1h["r_usd"].iloc[eval_1h_idx].to_numpy(dtype=float)
        from app.ml.metrics import evaluate_predictions
        ml_oos = evaluate_predictions(y_true_1h, h_probs, r_true_1h, h_moves)
        calibration = compute_calibration_report(y_true_1h, h_probs)
        h_close_times = (df_1h.index[eval_1h_idx] + pd.Timedelta(hours=1)).asi8

        h4_dir_by_1h = None
        if include_h4_features and "h4_ema_20_50_diff_atr" in X_1h.columns:
            vals = X_1h["h4_ema_20_50_diff_atr"].iloc[eval_1h_idx].to_numpy(dtype=float)
            h4_dir_by_1h = [
                "BULLISH" if (not np.isnan(v) and v > 0.15) else ("BEARISH" if (not np.isnan(v) and v < -0.15) else "NEUTRAL")
                for v in vals
            ]

        ind_15m, _ = compute_indicators(df_15m, timeframe="15min", assumed_spread_usd=settings.ASSUMED_SPREAD_USD)
        reg_15m = classify_market_regime(df_15m, ind_15m)

    start_15m = max(260, len(df_15m) - int(days * 96))
    end_15m = len(df_15m) - max_hold_bars_15m - 1

    equity = float(initial_balance_usd)
    peak_eq = equity
    max_dd_pct = 0.0
    total_costs = 0.0
    busy_until = -1

    trades: list[dict[str, Any]] = []
    returns_r: list[float] = []
    trade_returns_pct: list[float] = []
    regime_stats: dict[str, dict[str, Any]] = {}
    minute_stats: dict[int, dict[str, Any]] = {0: {"trades": 0, "wins": 0, "pnl": 0.0}, 15: {"trades": 0, "wins": 0, "pnl": 0.0}, 30: {"trades": 0, "wins": 0, "pnl": 0.0}, 45: {"trades": 0, "wins": 0, "pnl": 0.0}}

    # Opportunity audit counters (checked once per non-overlapping 1H block to avoid double-counting)
    qualifying_total = 0
    captured_total = 0
    rejection_attribution: dict[str, int] = {}
    last_opp_hour = None

    for pos in range(start_15m, end_15m):
        ts_15m = df_15m.index[pos]
        ts_close_ns = (ts_15m + pd.Timedelta(minutes=15)).value
        hp = int(np.searchsorted(h_close_times, ts_close_ns, side="right")) - 1
        if hp < 0 or pd.isna(ind_15m["atr_14"].iloc[pos]):
            continue

        h_bar_idx = eval_1h_idx[hp]
        probs_1h = h_probs[hp]
        move_1h = float(h_moves[hp])
        atr_1h = float(ind_1h["atr_14"].iloc[h_bar_idx])
        atr_15m = float(ind_15m["atr_14"].iloc[pos])
        ref_price = float(df_15m["close"].iloc[pos])
        h1_ref_price = float(df_1h["close"].iloc[h_bar_idx])
        regime = str(reg_15m["primary_regime"].iloc[pos])
        raw_spread = df_15m["spread_close"].iloc[pos] if "spread_close" in df_15m.columns else None
        spread_usd = settings.ASSUMED_SPREAD_USD if (raw_spread is None or pd.isna(raw_spread)) else float(raw_spread)
        h4_dir = h4_dir_by_1h[hp] if h4_dir_by_1h is not None else None

        p_dn, p_up = float(probs_1h[0]), float(probs_1h[2])
        raw_bias = "BULLISH" if p_up >= p_dn else "BEARISH"
        sniper = evaluate_15m_sniper_triggers(df_15m, ind_15m, bias_direction=raw_bias, bar_idx=pos)

        dec = build_two_stage_decision(
            reference_price=ref_price,
            atr_15m=atr_15m,
            atr_1h=atr_1h,
            hourly_probs=probs_1h,
            hourly_expected_move_usd=move_1h,
            hourly_conformal_q80_usd=13.0,
            hourly_disagreement=0.0,
            sniper_15m=sniper,
            regime=regime,
            h1_reference_price=h1_ref_price,
            m15_bar_minute=int(ts_15m.minute),
            live_spread_usd=spread_usd,
            slippage_usd=settings.ASSUMED_SLIPPAGE_USD,
            h4_direction=h4_dir,
            **dkw,
        )

        # Opportunity audit (once per hour on :00 bar to avoid double-counting)
        hour_key = ts_15m.floor("1h")
        if last_opp_hour != hour_key:
            last_opp_hour = hour_key
            opp = classify_ex_ante_opportunity(df_15m, pos, atr_15m, horizon_bars=max_hold_bars_15m)
            if opp != "NONE":
                qualifying_total += 1
                if dec["decision"] in ("BUY", "SELL") and ((opp == "BULLISH" and dec["decision"] == "BUY") or (opp == "BEARISH" and dec["decision"] == "SELL")):
                    captured_total += 1
                else:
                    for code in (dec.get("rejection_codes") or ["MISSED_OTHER"]):
                        rejection_attribution[code] = rejection_attribution.get(code, 0) + 1

        if pos <= busy_until:
            continue

        if dec["decision"] in ("BUY", "SELL") and dec["trade_setup"]:
            setup = dec["trade_setup"]
            entry = float(setup["entry_price"])
            sl = float(setup["stop_loss"])
            tp1 = float(setup["take_profit_1"])
            sl_dist = max(abs(entry - sl), 0.5)
            cost_per_oz = spread_usd + 2.0 * settings.ASSUMED_SLIPPAGE_USD
            risk_budget = max(equity * (risk_per_trade_pct / 100.0), 0.0)
            oz = max(round(risk_budget / (sl_dist + cost_per_oz) / 100.0, 2), 0.01) * 100.0

            active_sl = sl
            exit_price = float(df_15m["close"].iloc[pos + max_hold_bars_15m])
            exit_reason = f"TIME_{max_hold_bars_15m * 15}M"
            exit_pos = pos + max_hold_bars_15m
            be_armed = False

            for fwd in range(1, max_hold_bars_15m + 1):
                fb = df_15m.iloc[pos + fwd]
                fh, fl = float(fb["high"]), float(fb["low"])
                if dec["decision"] == "BUY":
                    if fl <= active_sl:
                        exit_price = active_sl
                        exit_reason = "BE_STOP" if be_armed else "SL"
                        exit_pos = pos + fwd
                        break
                    if fh >= tp1:
                        exit_price, exit_reason, exit_pos = tp1, "TP1", pos + fwd
                        break
                    if breakeven_at_1r and not be_armed and fh >= entry + sl_dist:
                        active_sl = entry + cost_per_oz
                        be_armed = True
                else:
                    if fh >= active_sl:
                        exit_price = active_sl
                        exit_reason = "BE_STOP" if be_armed else "SL"
                        exit_pos = pos + fwd
                        break
                    if fl <= tp1:
                        exit_price, exit_reason, exit_pos = tp1, "TP1", pos + fwd
                        break
                    if breakeven_at_1r and not be_armed and fl <= entry - sl_dist:
                        active_sl = entry - cost_per_oz
                        be_armed = True

            busy_until = exit_pos
            raw_move = (exit_price - entry) if dec["decision"] == "BUY" else (entry - exit_price)
            trade_cost = cost_per_oz * oz
            net_pnl = (raw_move * oz) - trade_cost
            total_costs += trade_cost
            r_mult = (raw_move - cost_per_oz) / (sl_dist + cost_per_oz)
            returns_r.append(r_mult)

            prev_eq = equity
            equity = max(0.0, equity + net_pnl)
            peak_eq = max(peak_eq, equity)
            max_dd_pct = max(max_dd_pct, ((peak_eq - equity) / peak_eq * 100.0) if peak_eq > 0 else 0.0)
            trade_returns_pct.append((net_pnl / prev_eq * 100.0) if prev_eq > 0 else 0.0)

            mae_mfe = compute_trade_mae_mfe(
                df_15m, pos, exit_pos, direction=dec["decision"], entry_price=entry, sl_dist=sl_dist, atr_15m=atr_15m
            )

            rs = regime_stats.setdefault(regime, {"trades": 0, "wins": 0, "pnl": 0.0})
            rs["trades"] += 1
            if net_pnl > 0:
                rs["wins"] += 1
            rs["pnl"] = round(rs["pnl"] + net_pnl, 2)

            ms = minute_stats.get(int(ts_15m.minute))
            if ms is not None:
                ms["trades"] += 1
                if net_pnl > 0:
                    ms["wins"] += 1
                ms["pnl"] = round(ms["pnl"] + net_pnl, 2)

            trades.append({
                "timestamp": ts_15m.isoformat().replace("+00:00", "Z"),
                "direction": dec["decision"],
                "exit_reason": exit_reason,
                "hold_bars": exit_pos - pos,
                "net_pnl_usd": round(net_pnl, 2),
                "r_mult": round(r_mult, 3),
                **mae_mfe,
            })

    n_trades = len(trades)
    wins = [t for t in trades if t["net_pnl_usd"] > 0]
    losses = [t for t in trades if t["net_pnl_usd"] <= 0]
    gp = sum(t["net_pnl_usd"] for t in wins)
    gl = abs(sum(t["net_pnl_usd"] for t in losses))
    pf = round(gp / gl, 2) if gl > 0 else (99.0 if gp > 0 else 0.0)
    net_pnl = round(equity - initial_balance_usd, 2)
    sharpe = 0.0
    if len(trade_returns_pct) >= 3:
        arr = np.asarray(trade_returns_pct, dtype=float)
        if np.std(arr, ddof=1) > 1e-9:
            sharpe = round(float(np.mean(arr) / np.std(arr, ddof=1) * np.sqrt(min(len(arr), 252))), 2)

    return {
        "days": days,
        "include_h4_features": include_h4_features,
        "breakeven_at_1r": breakeven_at_1r,
        "total_trades": n_trades,
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "win_rate_pct": round(len(wins) / n_trades * 100.0, 1) if n_trades else 0.0,
        "profit_factor": pf,
        "net_pnl_usd": net_pnl,
        "gross_profit_usd": round(gp, 2),
        "gross_loss_usd": round(gl, 2),
        "total_costs_usd": round(total_costs, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "avg_r": round(float(np.mean(returns_r)), 3) if returns_r else 0.0,
        "sharpe_ratio": sharpe,
        "avg_hold_minutes": round(float(np.mean([t["hold_bars"] * 15 for t in trades])), 1) if trades else 0.0,
        "mae_mfe_summary": {
            "mean_mfe_r": round(float(np.mean([t["mfe_r"] for t in trades])), 2) if trades else 0.0,
            "mean_mae_r": round(float(np.mean([t["mae_r"] for t in trades])), 2) if trades else 0.0,
            "pct_reached_1_0r": round(float(np.mean([t["reached_1_0r"] for t in trades]) * 100.0), 1) if trades else 0.0,
            "pct_reached_1_8r": round(float(np.mean([t["reached_1_8r"] for t in trades]) * 100.0), 1) if trades else 0.0,
        },
        "opportunity_audit": {
            "qualifying_opportunities": qualifying_total,
            "captured_on_hour_open": captured_total,
            "capture_rate_pct": round(captured_total / max(qualifying_total, 1) * 100.0, 2),
            "rejection_attribution": dict(sorted(rejection_attribution.items(), key=lambda x: -x[1])),
        },
        "entry_minute_breakdown": minute_stats,
        "regime_breakdown": regime_stats,
        "ml_oos": ml_oos,
        "calibration": calibration,
    }
