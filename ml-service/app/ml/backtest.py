from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Literal

import numpy as np
import pandas as pd
from sqlalchemy import text

from app.config import get_settings
from app.data.candles import load_candles
from app.db import get_engine
from app.indicators.engine import compute_indicators
from app.ml.decision import build_decision_and_setup, build_two_stage_decision, jensen_shannon_disagreement
from app.ml.features import build_feature_matrix, build_labels
from app.ml.lgbm_model import LGBMHorizonModel
from app.ml.metrics import compute_baselines, evaluate_predictions
from app.ml.registry import registry_cache
from app.ml.tcn_gru_model import TcnGruHorizonModel
from app.structure.regime import classify_market_regime
from app.structure.sniper_triggers import evaluate_15m_sniper_triggers


def _batch_ensemble_predict(ens: Any, X: pd.DataFrame, eval_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    per_model_probs: dict[str, np.ndarray] = {}
    per_model_moves: dict[str, np.ndarray] = {}
    for mkey, model in ens.models.items():
        if isinstance(model, LGBMHorizonModel):
            p_arr, m_arr = model.predict(X.iloc[eval_idx])
            per_model_probs[mkey] = p_arr
            per_model_moves[mkey] = m_arr
        elif isinstance(model, TcnGruHorizonModel):
            p_arr, m_arr, valid_pos = model.predict_indices(X, eval_idx)
            if len(valid_pos) == len(eval_idx):
                per_model_probs[mkey] = p_arr
                per_model_moves[mkey] = m_arr

    if not per_model_probs:
        raise ValueError("No ensemble member produced valid predictions for backtest window.")

    w_sum = sum(ens.weights.get(k, 0.0) for k in per_model_probs) or 1.0
    norm_weights = {k: ens.weights.get(k, 0.0) / w_sum for k in per_model_probs}

    ens_probs = np.zeros((len(eval_idx), 3), dtype=float)
    ens_moves = np.zeros(len(eval_idx), dtype=float)
    for k in per_model_probs:
        ens_probs += norm_weights[k] * per_model_probs[k]
        ens_moves += norm_weights[k] * per_model_moves[k]
    return ens_probs, ens_moves, per_model_probs


def _walk_forward_1h_predict(
    X_1h: pd.DataFrame,
    labels_1h: pd.DataFrame,
    eval_1h_idx: np.ndarray,
    *,
    block_bars: int = 720,
    embargo: int = 4,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """
    Strictly zero-lookahead expanding-window walk-forward 1H predictions.
    Splits `eval_1h_idx` into consecutive ~30-day (`720` 1H bar) blocks.
    For each block, trains a fresh LightGBM strictly on rows BEFORE `block_start - embargo`,
    with a chronological 10% early-stopping tail inside that past-only window.
    """
    valid_mask = labels_1h["y_class"].notna() & X_1h["dist_ema_50_atr"].notna()
    feature_names = [c for c in X_1h.columns if X_1h[c].notna().any()]
    X_clean = X_1h[feature_names]
    y_all = labels_1h["y_class"].to_numpy()
    r_all = labels_1h["r_usd"].to_numpy(dtype=float)

    n_eval = len(eval_1h_idx)
    probs_out = np.zeros((n_eval, 3), dtype=float)
    moves_out = np.zeros(n_eval, dtype=float)

    for offset in range(0, n_eval, block_bars):
        block_slice = slice(offset, min(offset + block_bars, n_eval))
        b_idx = eval_1h_idx[block_slice]
        cutoff = int(b_idx[0]) - embargo
        past_idx = np.asarray([i for i in range(0, max(cutoff, 0)) if valid_mask.iloc[i]], dtype=int)
        if len(past_idx) < 400:
            probs_out[block_slice] = np.array([0.33, 0.34, 0.33])
            moves_out[block_slice] = 0.0
            continue
        split = int(len(past_idx) * 0.90)
        tr_i = past_idx[:split]
        va_i = past_idx[split:]
        model = LGBMHorizonModel(feature_names=feature_names, seed=42 + offset)
        model.fit(
            X_clean.iloc[tr_i],
            y_all[tr_i].astype(int),
            r_all[tr_i],
            X_clean.iloc[va_i],
            y_all[va_i].astype(int),
            r_all[va_i],
        )
        p_b, m_b = model.predict(X_clean.iloc[b_idx])
        probs_out[block_slice] = p_b
        moves_out[block_slice] = m_b

    return probs_out, moves_out, {"lgbm_wf": probs_out}


def run_two_stage_backtest(
    *,
    days: int = 30,
    min_hourly_directional_prob: float = 0.54,
    initial_balance_usd: float = 10_000.0,
    risk_per_trade_pct: float = 3.0,
    max_hold_bars_15m: int = 8,
    walk_forward: bool | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """
    Two-Stage Hierarchical Backtest (strictly causal, zero look-ahead):
      Stage 1: 1H ML Bias Engine sets direction using ONLY completed 1H bars
               whose close_time (ts_1h + 1h) <= current 15m bar close_time.
               When `days > 30` (or `walk_forward=True`), runs expanding-window monthly
               walk-forward retraining so every bar is 100% unseen out-of-sample!
      Stage 2: 15m Sniper Trigger (Liquidity Sweep + Displacement, FVG Retracement,
               Session VWAP Pullback, or 15m MSS) enters with tight 15m SL & 1H TP.
    """
    settings = get_settings()
    if not registry_cache.status_summary()["horizons"]:
        registry_cache.reload_from_db()

    ens_1h = registry_cache.get("1h")
    if ens_1h is None:
        raise ValueError("No trained 1H champion ensemble loaded for Two-Stage backtest.")

    use_wf = (days > 30) if walk_forward is None else walk_forward
    warmup_15m = 260
    warmup_1h = 260
    target_15m = max(96, int(days * 96))
    target_1h = max(48, int(days * 24) + 12)

    df_15m = load_candles("15min", limit=target_15m + warmup_15m)
    # When walk_forward=True, load ALL available 1H history so early folds have deep training history
    df_1h = load_candles("1h") if use_wf else load_candles("1h", limit=target_1h + warmup_1h)
    df_1d = load_candles("1d") if use_wf else load_candles("1d", limit=max(320, days + 260))

    if len(df_15m) < warmup_15m + 30 or len(df_1h) < warmup_1h + 20:
        raise ValueError("Insufficient completed 15m or 1h candles for Two-Stage backtest.")

    # Stage 1: Batch 1H features, indicators & strictly out-of-sample predictions
    X_1h, schema_hash = build_feature_matrix(
        df_1h, horizon="1h", assumed_spread_usd=settings.ASSUMED_SPREAD_USD, df_1d_context=df_1d
    )
    labels_1h = build_labels(
        df_1h, horizon="1h", assumed_spread_usd=settings.ASSUMED_SPREAD_USD, assumed_slippage_usd=settings.ASSUMED_SLIPPAGE_USD, atr_k=0.25
    )
    ind_1h, _ = compute_indicators(df_1h, timeframe="1h", assumed_spread_usd=settings.ASSUMED_SPREAD_USD)

    h_start = max(warmup_1h, len(df_1h) - target_1h)
    eval_1h_idx = np.asarray(
        [i for i in range(h_start, len(df_1h) - 1) if pd.notna(labels_1h["y_class"].iloc[i]) and pd.notna(ind_1h["atr_14"].iloc[i])],
        dtype=int,
    )
    if use_wf:
        h_probs, h_moves, h_per_model = _walk_forward_1h_predict(X_1h, labels_1h, eval_1h_idx)
    else:
        h_probs, h_moves, h_per_model = _batch_ensemble_predict(ens_1h, X_1h, eval_1h_idx)

    y_true_1h = labels_1h["y_class"].iloc[eval_1h_idx].to_numpy(dtype=int)
    r_true_1h = labels_1h["r_usd"].iloc[eval_1h_idx].to_numpy(dtype=float)
    ml_metrics = evaluate_predictions(y_true_1h, h_probs, r_true_1h, h_moves)
    train_prior = labels_1h["y_class"].iloc[:h_start].dropna().to_numpy(dtype=int)
    baselines = compute_baselines(X_1h.iloc[eval_1h_idx], train_prior if len(train_prior) else y_true_1h, y_true_1h, r_true_1h)

    # Map completed 1H candle close time -> index into h_probs
    # A 1H bar with open timestamp `ts_1h` completes at `ts_1h + 1h`.
    h_close_times = (df_1h.index[eval_1h_idx] + pd.Timedelta(hours=1)).asi8
    h_member_keys = list(h_per_model.keys())

    # Stage 2: 15m indicators & regimes
    ind_15m, _ = compute_indicators(df_15m, timeframe="15min", assumed_spread_usd=settings.ASSUMED_SPREAD_USD)
    regimes_15m = classify_market_regime(df_15m, ind_15m)

    start_15m = max(warmup_15m, len(df_15m) - target_15m)
    end_15m = len(df_15m) - max_hold_bars_15m - 1
    if end_15m <= start_15m:
        raise ValueError("Insufficient 15m evaluation range.")

    equity = float(initial_balance_usd)
    peak_equity = equity
    max_dd_pct = 0.0
    total_costs_usd = 0.0
    spread_assumed_count = 0

    trades: list[dict[str, Any]] = []
    equity_curve: list[dict[str, Any]] = []
    regime_stats: dict[str, dict[str, Any]] = {}
    trigger_stats: dict[str, dict[str, Any]] = {}
    trade_returns_pct: list[float] = []

    bars_evaluated = end_15m - start_15m
    step_sample = max(1, bars_evaluated // 180)
    busy_until_pos = -1

    for idx_offset, pos in enumerate(range(start_15m, end_15m)):
        ts_15m = df_15m.index[pos]
        ts_15m_close_ns = (ts_15m + pd.Timedelta(minutes=15)).value
        regime = str(regimes_15m["primary_regime"].iloc[pos]) if "primary_regime" in regimes_15m else "SIDEWAYS"
        rs = regime_stats.setdefault(regime, {"bars": 0, "trades": 0, "wins": 0, "net_pnl_usd": 0.0})
        rs["bars"] += 1

        # Strictly causal lookup: latest completed 1H candle whose close_time <= ts_15m_close
        h_pos = int(np.searchsorted(h_close_times, ts_15m_close_ns, side="right")) - 1
        if h_pos >= 0 and pos > busy_until_pos and pd.notna(ind_15m["atr_14"].iloc[pos]):
            h_bar_idx = eval_1h_idx[h_pos]
            probs_1h = h_probs[h_pos]
            move_1h = float(h_moves[h_pos])
            disagreement_1h = jensen_shannon_disagreement([h_per_model[mk][h_pos] for mk in h_member_keys])
            atr_1h = float(ind_1h["atr_14"].iloc[h_bar_idx])
            atr_15m = float(ind_15m["atr_14"].iloc[pos])
            ref_price = float(df_15m["close"].iloc[pos])

            p_dn, p_up = float(probs_1h[0]), float(probs_1h[2])
            h_dir_prob = max(p_up, p_dn) / max(p_up + p_dn, 1e-6)
            bias_dir: Literal["BULLISH", "BEARISH", "NEUTRAL"] = (
                ("BULLISH" if p_up >= p_dn else "BEARISH") if h_dir_prob >= min_hourly_directional_prob else "NEUTRAL"
            )

            sniper = evaluate_15m_sniper_triggers(df_15m, ind_15m, bias_direction=bias_dir, bar_idx=pos)
            dec = build_two_stage_decision(
                reference_price=ref_price,
                atr_15m=atr_15m,
                atr_1h=atr_1h,
                hourly_probs=probs_1h,
                hourly_expected_move_usd=move_1h,
                hourly_conformal_q80_usd=ens_1h.conformal_q80_usd,
                hourly_disagreement=disagreement_1h,
                sniper_15m=sniper,
                regime=regime,
                min_hourly_directional_prob=min_hourly_directional_prob,
            )

            if dec["decision"] in ("BUY", "SELL") and dec["trade_setup"]:
                setup = dec["trade_setup"]
                entry = float(setup["entry_price"])
                sl = float(setup["stop_loss"])
                tp1 = float(setup["take_profit_1"])
                sl_dist = max(abs(entry - sl), 0.5)

                raw_spread = df_15m["spread_close"].iloc[pos] if "spread_close" in df_15m.columns else None
                is_assumed = raw_spread is None or pd.isna(raw_spread)
                if is_assumed:
                    spread_assumed_count += 1
                spread_usd = settings.ASSUMED_SPREAD_USD if is_assumed else float(raw_spread)
                cost_per_oz = spread_usd + 2.0 * settings.ASSUMED_SLIPPAGE_USD

                risk_budget = max(equity * (risk_per_trade_pct / 100.0), 0.0)
                oz = risk_budget / (sl_dist + cost_per_oz)
                lots = round(oz / 100.0, 2)
                oz_actual = max(lots, 0.01) * 100.0

                # Simulate multi-bar hold up to `max_hold_bars_15m` (SL checked conservatively before TP1)
                exit_price = float(df_15m["close"].iloc[pos + max_hold_bars_15m])
                exit_reason = f"TIME_{max_hold_bars_15m * 15}M"
                exit_pos = pos + max_hold_bars_15m

                for fwd in range(1, max_hold_bars_15m + 1):
                    fb = df_15m.iloc[pos + fwd]
                    fh, fl = float(fb["high"]), float(fb["low"])
                    if dec["decision"] == "BUY":
                        if fl <= sl:
                            exit_price, exit_reason, exit_pos = sl, "SL", pos + fwd
                            break
                        if fh >= tp1:
                            exit_price, exit_reason, exit_pos = tp1, "TP1", pos + fwd
                            break
                    else:
                        if fh >= sl:
                            exit_price, exit_reason, exit_pos = sl, "SL", pos + fwd
                            break
                        if fl <= tp1:
                            exit_price, exit_reason, exit_pos = tp1, "TP1", pos + fwd
                            break

                busy_until_pos = exit_pos
                raw_move = (exit_price - entry) if dec["decision"] == "BUY" else (entry - exit_price)
                trade_cost = cost_per_oz * oz_actual
                net_pnl = (raw_move * oz_actual) - trade_cost
                total_costs_usd += trade_cost

                prev_eq = equity
                equity = max(0.0, equity + net_pnl)
                if equity > peak_equity:
                    peak_equity = equity
                dd_pct = ((peak_equity - equity) / peak_equity * 100.0) if peak_equity > 0 else 0.0
                if dd_pct > max_dd_pct:
                    max_dd_pct = dd_pct

                trade_returns_pct.append((net_pnl / prev_eq * 100.0) if prev_eq > 0 else 0.0)
                rs["trades"] += 1
                if net_pnl > 0:
                    rs["wins"] += 1
                rs["net_pnl_usd"] = round(rs["net_pnl_usd"] + net_pnl, 2)

                tkey = str(setup.get("trigger_key") or "UNKNOWN")
                ts_stat = trigger_stats.setdefault(tkey, {"trades": 0, "wins": 0, "net_pnl_usd": 0.0})
                ts_stat["trades"] += 1
                if net_pnl > 0:
                    ts_stat["wins"] += 1
                ts_stat["net_pnl_usd"] = round(ts_stat["net_pnl_usd"] + net_pnl, 2)

                trades.append(
                    {
                        "timestamp": ts_15m.isoformat().replace("+00:00", "Z"),
                        "direction": dec["decision"],
                        "entry_price": round(entry, 2),
                        "exit_price": round(exit_price, 2),
                        "stop_loss": round(sl, 2),
                        "take_profit": round(tp1, 2),
                        "lots": round(oz_actual / 100.0, 2),
                        "exit_reason": f"{tkey} → {exit_reason}",
                        "regime": regime,
                        "confidence_score": dec["confidence_score"],
                        "expected_move_usd": dec["expected_move_usd"],
                        "net_pnl_usd": round(net_pnl, 2),
                        "cost_usd": round(trade_cost, 2),
                        "equity_after": round(equity, 2),
                    }
                )

        if idx_offset % step_sample == 0 or pos == end_15m - 1:
            dd_now = ((peak_equity - equity) / peak_equity * 100.0) if peak_equity > 0 else 0.0
            equity_curve.append(
                {
                    "timestamp": ts_15m.isoformat().replace("+00:00", "Z"),
                    "equity": round(equity, 2),
                    "drawdown_pct": round(dd_now, 2),
                }
            )

    total_trades = len(trades)
    wins = [t for t in trades if t["net_pnl_usd"] > 0]
    losses = [t for t in trades if t["net_pnl_usd"] <= 0]
    gross_profit = sum(t["net_pnl_usd"] for t in wins)
    gross_loss = abs(sum(t["net_pnl_usd"] for t in losses))
    profit_factor = round(gross_profit / gross_loss, 2) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)
    win_rate_pct = round(len(wins) / total_trades * 100.0, 1) if total_trades > 0 else 0.0
    net_pnl_usd = round(equity - initial_balance_usd, 2)
    net_return_pct = round((net_pnl_usd / initial_balance_usd) * 100.0, 2) if initial_balance_usd > 0 else 0.0
    expectancy_usd = round(net_pnl_usd / total_trades, 2) if total_trades > 0 else 0.0
    abstention_rate_pct = round((1.0 - total_trades / max(bars_evaluated, 1)) * 100.0, 1)

    sharpe = 0.0
    if len(trade_returns_pct) >= 3:
        arr = np.asarray(trade_returns_pct, dtype=float)
        std = float(np.std(arr, ddof=1))
        if std > 1e-9:
            sharpe = round(float(np.mean(arr) / std * np.sqrt(min(len(arr), 252))), 2)

    regime_list = []
    for rname, rdata in sorted(regime_stats.items(), key=lambda x: -x[1]["bars"]):
        t_cnt = rdata["trades"]
        regime_list.append(
            {
                "regime": rname,
                "bars": rdata["bars"],
                "trades": t_cnt,
                "win_rate_pct": round(rdata["wins"] / t_cnt * 100.0, 1) if t_cnt > 0 else 0.0,
                "net_pnl_usd": round(rdata["net_pnl_usd"], 2),
            }
        )

    metrics = {
        "strategy": "TWO_STAGE_1H_BIAS_15M_SNIPER",
        "bars_evaluated": int(bars_evaluated),
        "window_start": df_15m.index[start_15m].isoformat().replace("+00:00", "Z"),
        "window_end": df_15m.index[end_15m - 1].isoformat().replace("+00:00", "Z"),
        "total_trades": total_trades,
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "win_rate_pct": win_rate_pct,
        "net_pnl_usd": net_pnl_usd,
        "net_return_pct": net_return_pct,
        "final_equity_usd": round(equity, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "profit_factor": profit_factor,
        "expectancy_usd": expectancy_usd,
        "sharpe_ratio": sharpe,
        "abstention_rate_pct": abstention_rate_pct,
        "total_costs_usd": round(total_costs_usd, 2),
        "ml_directional_accuracy_pct": round(ml_metrics["directional_accuracy"] * 100.0, 2),
        "ml_balanced_accuracy_pct": round(ml_metrics["balanced_accuracy"] * 100.0, 2),
        "ml_log_loss": ml_metrics["log_loss"],
        "ml_brier_score": ml_metrics["brier_score"],
        "ml_mae_usd": ml_metrics["mae_usd"],
        "ml_rmse_usd": ml_metrics["rmse_usd"],
        "trigger_breakdown": trigger_stats,
    }

    run_id = str(uuid.uuid4())
    spread_is_assumed = spread_assumed_count > (max(total_trades, 1) * 0.5)
    trades_sample = trades[-50:][::-1]
    created_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    result = {
        "id": run_id,
        "horizon": "15min",
        "days": days,
        "min_directional_prob": min_hourly_directional_prob,
        "min_expected_move_usd": 0.0,
        "initial_balance_usd": initial_balance_usd,
        "risk_per_trade_pct": risk_per_trade_pct,
        "model_version": f"walk-forward-OOS (1H→15m)" if use_wf else f"{ens_1h.version} (1H→15m)",
        "feature_schema_hash": schema_hash,
        "spread_is_assumed": spread_is_assumed,
        "metrics": metrics,
        "baselines": baselines,
        "regime_breakdown": regime_list,
        "equity_curve": equity_curve,
        "trades_sample": trades_sample,
        "created_at": created_at,
    }

    if persist:
        engine = get_engine()
        if engine is not None:
            with engine.begin() as conn:
                conn.execute(
                    text(
                        """
                        INSERT INTO ml_backtests (
                          id, horizon, days, min_directional_prob, min_expected_move_usd,
                          initial_balance_usd, risk_per_trade_pct, model_version, spread_is_assumed,
                          metrics, baselines, regime_breakdown, equity_curve, trades_sample
                        ) VALUES (
                          :id, '15min', :days, :mdp, 0.0, :bal, :risk, :ver, :sa,
                          CAST(:m AS jsonb), CAST(:b AS jsonb), CAST(:rb AS jsonb),
                          CAST(:ec AS jsonb), CAST(:ts AS jsonb)
                        )
                        """
                    ),
                    {
                        "id": run_id,
                        "days": days,
                        "mdp": min_hourly_directional_prob,
                        "bal": initial_balance_usd,
                        "risk": risk_per_trade_pct,
                        "ver": result["model_version"],
                        "sa": spread_is_assumed,
                        "m": json.dumps(metrics),
                        "b": json.dumps(baselines),
                        "rb": json.dumps(regime_list),
                        "ec": json.dumps(equity_curve),
                        "ts": json.dumps(trades_sample),
                    },
                )

    return result


def run_historical_backtest(
    *,
    horizon: Literal["15min", "1h"] = "15min",
    days: int = 30,
    min_directional_prob: float = 0.54,
    min_expected_move_usd: float = 0.0,
    initial_balance_usd: float = 10_000.0,
    risk_per_trade_pct: float = 3.0,
    persist: bool = True,
) -> dict[str, Any]:
    """
    Dispatches:
      - horizon='15min' -> Two-Stage 1H ML Bias + 15m Institutional Sniper Execution
      - horizon='1h'    -> Standalone 1H ML Bias Backtest
    """
    if horizon == "15min":
        return run_two_stage_backtest(
            days=days,
            min_hourly_directional_prob=min_directional_prob,
            initial_balance_usd=initial_balance_usd,
            risk_per_trade_pct=risk_per_trade_pct,
            persist=persist,
        )

    settings = get_settings()
    if not registry_cache.status_summary()["horizons"]:
        registry_cache.reload_from_db()

    ens = registry_cache.get("1h")
    if ens is None:
        raise ValueError("No trained champion ensemble loaded for horizon '1h'.")

    warmup = 260
    target_bars = max(48, int(days * 24))
    df = load_candles("1h", limit=target_bars + warmup)
    df_1d = load_candles("1d", limit=max(320, days + 260))

    X_raw, schema_hash = build_feature_matrix(
        df, horizon="1h", assumed_spread_usd=settings.ASSUMED_SPREAD_USD, df_1d_context=df_1d
    )
    labels = build_labels(
        df, horizon="1h", assumed_spread_usd=settings.ASSUMED_SPREAD_USD, assumed_slippage_usd=settings.ASSUMED_SLIPPAGE_USD, atr_k=0.25
    )
    ind, _ = compute_indicators(df, timeframe="1h", assumed_spread_usd=settings.ASSUMED_SPREAD_USD)
    regimes_df = classify_market_regime(df, ind)

    start_pos = max(warmup, len(df) - target_bars)
    eval_idx = np.asarray(
        [i for i in range(start_pos, len(df) - 1) if pd.notna(labels["y_class"].iloc[i]) and pd.notna(ind["atr_14"].iloc[i])],
        dtype=int,
    )
    ens_probs, ens_moves, per_model_probs = _batch_ensemble_predict(ens, X_raw, eval_idx)
    y_true = labels["y_class"].iloc[eval_idx].to_numpy(dtype=int)
    r_true = labels["r_usd"].iloc[eval_idx].to_numpy(dtype=float)
    ml_metrics = evaluate_predictions(y_true, ens_probs, r_true, ens_moves)
    train_y_prior = labels["y_class"].iloc[:start_pos].dropna().to_numpy(dtype=int)
    baselines = compute_baselines(X_raw.iloc[eval_idx], train_y_prior if len(train_y_prior) else y_true, y_true, r_true)

    roll_low_24 = df["low"].rolling(24, min_periods=6).min()
    roll_high_24 = df["high"].rolling(24, min_periods=6).max()

    equity = float(initial_balance_usd)
    peak_equity = equity
    max_dd_pct = 0.0
    total_costs_usd = 0.0
    spread_assumed_count = 0
    trades: list[dict[str, Any]] = []
    equity_curve: list[dict[str, Any]] = []
    regime_stats: dict[str, dict[str, Any]] = {}
    trade_returns_pct: list[float] = []
    member_keys = list(per_model_probs.keys())
    step_sample = max(1, len(eval_idx) // 180)

    for k_idx, bar_pos in enumerate(eval_idx):
        ts = df.index[bar_pos]
        next_bar = df.iloc[bar_pos + 1]
        ref_price = float(df["close"].iloc[bar_pos])
        atr_14 = float(ind["atr_14"].iloc[bar_pos])
        regime = str(regimes_df["primary_regime"].iloc[bar_pos]) if "primary_regime" in regimes_df else "SIDEWAYS"
        raw_spread = df["spread_close"].iloc[bar_pos] if "spread_close" in df.columns else None
        is_assumed = raw_spread is None or pd.isna(raw_spread)
        if is_assumed:
            spread_assumed_count += 1
        spread_usd = settings.ASSUMED_SPREAD_USD if is_assumed else float(raw_spread)
        disagreement = jensen_shannon_disagreement([per_model_probs[mk][k_idx] for mk in member_keys])
        dec = build_decision_and_setup(
            horizon="1h",
            reference_price=ref_price,
            atr_14=atr_14,
            probs=ens_probs[k_idx],
            expected_move_usd=float(ens_moves[k_idx]),
            conformal_q80_usd=ens.conformal_q80_usd,
            disagreement=disagreement,
            live_spread_usd=spread_usd,
            spread_is_assumed=is_assumed,
            slippage_usd=settings.ASSUMED_SLIPPAGE_USD,
            regime=regime,
            nearest_support=float(roll_low_24.iloc[bar_pos]) if pd.notna(roll_low_24.iloc[bar_pos]) else None,
            nearest_resistance=float(roll_high_24.iloc[bar_pos]) if pd.notna(roll_high_24.iloc[bar_pos]) else None,
            min_directional_prob=min_directional_prob,
            min_expected_move_usd=min_expected_move_usd,
        )
        rs = regime_stats.setdefault(regime, {"bars": 0, "trades": 0, "wins": 0, "net_pnl_usd": 0.0})
        rs["bars"] += 1

        if dec["decision"] in ("BUY", "SELL") and dec["trade_setup"]:
            setup = dec["trade_setup"]
            entry, sl, tp1 = float(setup["entry_price"]), float(setup["stop_loss"]), float(setup["take_profit_1"])
            sl_dist = max(abs(entry - sl), 0.5)
            cost_per_oz = spread_usd + 2.0 * settings.ASSUMED_SLIPPAGE_USD
            oz_actual = max(round((equity * (risk_per_trade_pct / 100.0)) / (sl_dist + cost_per_oz) / 100.0, 2), 0.01) * 100.0
            nh, nl, nc = float(next_bar["high"]), float(next_bar["low"]), float(next_bar["close"])
            if dec["decision"] == "BUY":
                exit_price, exit_reason = (sl, "SL") if nl <= sl else ((tp1, "TP1") if nh >= tp1 else (nc, "CANDLE_CLOSE"))
                raw_move = exit_price - entry
            else:
                exit_price, exit_reason = (sl, "SL") if nh >= sl else ((tp1, "TP1") if nl <= tp1 else (nc, "CANDLE_CLOSE"))
                raw_move = entry - exit_price
            trade_cost = cost_per_oz * oz_actual
            net_pnl = (raw_move * oz_actual) - trade_cost
            total_costs_usd += trade_cost
            prev_eq = equity
            equity = max(0.0, equity + net_pnl)
            peak_equity = max(peak_equity, equity)
            max_dd_pct = max(max_dd_pct, ((peak_equity - equity) / peak_equity * 100.0) if peak_equity > 0 else 0.0)
            trade_returns_pct.append((net_pnl / prev_eq * 100.0) if prev_eq > 0 else 0.0)
            rs["trades"] += 1
            if net_pnl > 0:
                rs["wins"] += 1
            rs["net_pnl_usd"] = round(rs["net_pnl_usd"] + net_pnl, 2)
            trades.append({
                "timestamp": ts.isoformat().replace("+00:00", "Z"),
                "direction": dec["decision"],
                "entry_price": round(entry, 2),
                "exit_price": round(exit_price, 2),
                "stop_loss": round(sl, 2),
                "take_profit": round(tp1, 2),
                "lots": round(oz_actual / 100.0, 2),
                "exit_reason": exit_reason,
                "regime": regime,
                "confidence_score": dec["confidence_score"],
                "expected_move_usd": dec["expected_move_usd"],
                "net_pnl_usd": round(net_pnl, 2),
                "cost_usd": round(trade_cost, 2),
                "equity_after": round(equity, 2),
            })

        if k_idx % step_sample == 0 or k_idx == len(eval_idx) - 1:
            dd_now = ((peak_equity - equity) / peak_equity * 100.0) if peak_equity > 0 else 0.0
            equity_curve.append({"timestamp": ts.isoformat().replace("+00:00", "Z"), "equity": round(equity, 2), "drawdown_pct": round(dd_now, 2)})

    total_trades = len(trades)
    wins = [t for t in trades if t["net_pnl_usd"] > 0]
    losses = [t for t in trades if t["net_pnl_usd"] <= 0]
    gp = sum(t["net_pnl_usd"] for t in wins)
    gl = abs(sum(t["net_pnl_usd"] for t in losses))
    pf = round(gp / gl, 2) if gl > 0 else (99.0 if gp > 0 else 0.0)
    net_pnl_usd = round(equity - initial_balance_usd, 2)
    sharpe = 0.0
    if len(trade_returns_pct) >= 3:
        arr = np.asarray(trade_returns_pct, dtype=float)
        if np.std(arr, ddof=1) > 1e-9:
            sharpe = round(float(np.mean(arr) / np.std(arr, ddof=1) * np.sqrt(min(len(arr), 252))), 2)

    regime_list = [
        {"regime": rn, "bars": rd["bars"], "trades": rd["trades"], "win_rate_pct": round(rd["wins"] / rd["trades"] * 100.0, 1) if rd["trades"] else 0.0, "net_pnl_usd": round(rd["net_pnl_usd"], 2)}
        for rn, rd in sorted(regime_stats.items(), key=lambda x: -x[1]["bars"])
    ]
    metrics = {
        "strategy": "STANDALONE_1H",
        "bars_evaluated": int(len(eval_idx)),
        "window_start": df.index[eval_idx[0]].isoformat().replace("+00:00", "Z"),
        "window_end": df.index[eval_idx[-1]].isoformat().replace("+00:00", "Z"),
        "total_trades": total_trades,
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "win_rate_pct": round(len(wins) / total_trades * 100.0, 1) if total_trades else 0.0,
        "net_pnl_usd": net_pnl_usd,
        "net_return_pct": round((net_pnl_usd / initial_balance_usd) * 100.0, 2),
        "final_equity_usd": round(equity, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "profit_factor": pf,
        "expectancy_usd": round(net_pnl_usd / total_trades, 2) if total_trades else 0.0,
        "sharpe_ratio": sharpe,
        "abstention_rate_pct": round((1.0 - total_trades / len(eval_idx)) * 100.0, 1),
        "total_costs_usd": round(total_costs_usd, 2),
        "ml_directional_accuracy_pct": round(ml_metrics["directional_accuracy"] * 100.0, 2),
        "ml_balanced_accuracy_pct": round(ml_metrics["balanced_accuracy"] * 100.0, 2),
        "ml_log_loss": ml_metrics["log_loss"],
        "ml_brier_score": ml_metrics["brier_score"],
        "ml_mae_usd": ml_metrics["mae_usd"],
        "ml_rmse_usd": ml_metrics["rmse_usd"],
    }
    run_id = str(uuid.uuid4())
    result = {
        "id": run_id,
        "horizon": "1h",
        "days": days,
        "min_directional_prob": min_directional_prob,
        "min_expected_move_usd": min_expected_move_usd,
        "initial_balance_usd": initial_balance_usd,
        "risk_per_trade_pct": risk_per_trade_pct,
        "model_version": ens.version,
        "feature_schema_hash": schema_hash,
        "spread_is_assumed": spread_assumed_count > (len(eval_idx) * 0.5),
        "metrics": metrics,
        "baselines": baselines,
        "regime_breakdown": regime_list,
        "equity_curve": equity_curve,
        "trades_sample": trades[-50:][::-1],
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    if persist:
        engine = get_engine()
        if engine is not None:
            with engine.begin() as conn:
                conn.execute(
                    text(
                        """
                        INSERT INTO ml_backtests (
                          id, horizon, days, min_directional_prob, min_expected_move_usd,
                          initial_balance_usd, risk_per_trade_pct, model_version, spread_is_assumed,
                          metrics, baselines, regime_breakdown, equity_curve, trades_sample
                        ) VALUES (
                          :id, '1h', :days, :mdp, :mem, :bal, :risk, :ver, :sa,
                          CAST(:m AS jsonb), CAST(:b AS jsonb), CAST(:rb AS jsonb),
                          CAST(:ec AS jsonb), CAST(:ts AS jsonb)
                        )
                        """
                    ),
                    {
                        "id": run_id,
                        "days": days,
                        "mdp": min_directional_prob,
                        "mem": min_expected_move_usd,
                        "bal": initial_balance_usd,
                        "risk": risk_per_trade_pct,
                        "ver": ens.version,
                        "sa": result["spread_is_assumed"],
                        "m": json.dumps(metrics),
                        "b": json.dumps(baselines),
                        "rb": json.dumps(regime_list),
                        "ec": json.dumps(equity_curve),
                        "ts": json.dumps(result["trades_sample"]),
                    },
                )
    return result
