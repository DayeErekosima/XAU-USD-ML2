"""Standalone Event-Driven EUR/USD Out-of-Sample Backtesting Engine.

Completely decoupled from the ML model. Consumes strictly point-in-time predictions from
Acclaimed Backtest and executes a deterministic 17-step chronological simulation with:
  - Explicit Bid/Ask pricing (Long: Ask entry / Bid exit; Short: Bid entry / Ask exit)
  - Configurable spread (with rollover widening), slippage, commission, swap, & latency
  - Weekend gap fill simulation & conservative intrabar SL-before-TP ordering
  - Full account accounting: balance, equity, realized/unrealized P&L, used/free margin, DD
  - Complete decision ledger (BUY, SELL, HOLD, and rejected trades) + chronological event feed
  - Full profitability, risk (Sharpe/Sortino/Calmar), & behavioural analytics
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from app.backtest_engine.model_registry import PROVENANCE_DISCLOSURE, load_model_instance
from app.backtest_engine.point_in_time import PointInTimeDataFeed
from app.data.candles import load_candles
from app.data.fundamentals import load_fundamentals
from app.ml.macro_swing_engine import MacroGateConfig, evaluate_5gate_decision, predict_macro_prob


@dataclass
class ExecutionConfig:
    spread_pips: float = 1.2
    rollover_spread_mult: float = 2.5
    slippage_pips: float = 0.3
    commission_per_lot_rt: float = 0.0  # USD per 100k round-trip (0 for spread-only OANDA)
    swap_pips_per_day: float = 0.4      # conservative overnight financing cost
    latency_bars: int = 0               # 0 = next-tick/open fill with slippage, 1 = 1-bar delayed fill


@dataclass
class RiskConfig:
    initial_capital: float = 10000.0
    account_currency: str = "USD"
    leverage: float = 30.0
    risk_pct_per_trade: float = 1.0
    fixed_lot_size: float | None = None
    max_open_positions: int = 1
    max_daily_loss_pct: float = 3.0
    max_drawdown_pct: float = 15.0
    max_exposure_lots: float = 5.0


@dataclass
class OpenPosition:
    trade_id: int
    side: Literal["BUY", "SELL"]
    entry_time: pd.Timestamp
    entry_price: float
    units: int  # EUR units (100,000 = 1.0 standard lot)
    stop_loss: float
    take_profit: float
    max_exit_time: pd.Timestamp
    risk_usd: float
    size_mult: float
    confidence_pct: float
    entry_cost_usd: float
    session: str
    weekday: str
    vol_regime: str
    swap_accrued_usd: float = 0.0


def classify_session(ts: pd.Timestamp) -> str:
    h = ts.hour
    m = ts.minute
    mins = h * 60 + m
    if (21 * 60 + 45) <= mins < (23 * 60 + 15):
        return "ROLLOVER"
    if 0 <= h < 7:
        return "ASIA"
    if 7 <= h < 12:
        return "LONDON"
    if 12 <= h < 16:
        return "NY_OVERLAP"
    return "NY_LATE"


def audit_market_data(df: pd.DataFrame) -> dict[str, Any]:
    dup_count = int(df.index.duplicated().sum())
    null_count = int(df[["open", "high", "low", "close"]].isna().sum().sum())
    diffs = df.index.to_series().diff().dropna()
    weekend_gaps = int((diffs >= pd.Timedelta(hours=36)).sum())
    unexpected_gaps = int(((diffs > pd.Timedelta(hours=4)) & (diffs < pd.Timedelta(hours=36))).sum())
    return {
        "bars": int(len(df)),
        "start_utc": df.index.min().isoformat(),
        "end_utc": df.index.max().isoformat(),
        "duplicate_timestamps": dup_count,
        "null_ohlc": null_count,
        "weekend_gaps": weekend_gaps,
        "unexpected_gaps": unexpected_gaps,
    }


def _bid_ask(mid: float, spread_pips: float, session: str, rollover_mult: float) -> tuple[float, float, float]:
    eff_pips = spread_pips * (rollover_mult if session == "ROLLOVER" else 1.0)
    half = eff_pips * 0.0001 * 0.5
    return mid - half, mid + half, eff_pips


def _compute_analytics(
    trades: list[dict[str, Any]],
    equity_series: list[dict[str, Any]],
    initial_capital: float,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> dict[str, Any]:
    eq_vals = np.asarray([e["equity"] for e in equity_series], dtype=float)
    dd_vals = np.asarray([e["drawdown_pct"] for e in equity_series], dtype=float)
    final_eq = float(eq_vals[-1]) if len(eq_vals) else initial_capital
    net_profit = final_eq - initial_capital
    tot_ret_pct = (net_profit / initial_capital) * 100.0
    max_dd_pct = float(dd_vals.max()) if len(dd_vals) else 0.0

    # Daily equity returns for Sharpe / Sortino / Volatility (proper annualization = sqrt(252))
    eq_df = pd.DataFrame(equity_series)
    eq_df["dt"] = pd.to_datetime(eq_df["timestamp"], utc=True)
    daily_eq = eq_df.set_index("dt")["equity"].resample("1D").last().dropna()
    d_ret = daily_eq.pct_change().dropna()
    ann_vol = float(d_ret.std(ddof=1) * math.sqrt(252) * 100.0) if len(d_ret) > 2 else 0.0
    sharpe = float((d_ret.mean() / (d_ret.std(ddof=1) + 1e-12)) * math.sqrt(252)) if len(d_ret) > 2 else 0.0
    downside = d_ret[d_ret < 0]
    sortino = float((d_ret.mean() / (downside.std(ddof=1) + 1e-12)) * math.sqrt(252)) if len(downside) > 2 else 0.0
    yrs = max((end_ts - start_ts).days / 365.25, 0.25)
    cagr_pct = ((final_eq / initial_capital) ** (1.0 / yrs) - 1.0) * 100.0 if final_eq > 0 else -100.0
    calmar = float(cagr_pct / max(max_dd_pct, 0.1))

    # Monthly returns
    mo_eq = daily_eq.resample("ME").last().pct_change().dropna() * 100.0
    monthly = [{"month": ts.strftime("%Y-%m"), "return_pct": round(float(v), 2)} for ts, v in mo_eq.items()]

    if not trades:
        return {
            "profitability": {"trades": 0, "net_profit_usd": 0.0, "total_return_pct": 0.0, "win_rate_pct": 0.0, "profit_factor": 0.0, "gross_profit_usd": 0.0, "gross_loss_usd": 0.0, "avg_win_usd": 0.0, "avg_loss_usd": 0.0, "expectancy_usd": 0.0, "expectancy_r": 0.0, "total_costs_usd": 0.0},
            "risk": {"max_drawdown_pct": round(max_dd_pct, 2), "sharpe_ratio": 0.0, "sortino_ratio": 0.0, "calmar_ratio": 0.0, "annual_vol_pct": round(ann_vol, 2)},
            "behaviour": {"avg_hold_hours": 0.0, "trades_per_month": 0.0, "max_consec_wins": 0, "max_consec_losses": 0, "long_vs_short": {}, "by_session": {}, "by_weekday": {}, "by_vol_regime": {}},
            "monthly_returns": monthly,
        }

    pnls = np.asarray([t["net_pnl_usd"] for t in trades], dtype=float)
    r_arr = np.asarray([t["r_mult"] for t in trades], dtype=float)
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    gross_p = float(wins.sum()) if len(wins) else 0.0
    gross_l = float(abs(losses.sum())) if len(losses) else 0.0
    pf = float(gross_p / gross_l) if gross_l > 0 else 9.99

    # Consecutive wins / losses
    max_cw = max_cl = cw = cl = 0
    for p in pnls:
        if p > 0:
            cw += 1
            cl = 0
        else:
            cl += 1
            cw = 0
        max_cw = max(max_cw, cw)
        max_cl = max(max_cl, cl)

    def _group_stats(key: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for t in trades:
            k = str(t[key])
            out.setdefault(k, []).append(t)
        res = {}
        for k, grp in out.items():
            gp = np.asarray([x["net_pnl_usd"] for x in grp])
            res[k] = {
                "trades": len(grp),
                "win_rate_pct": round(float((gp > 0).mean() * 100.0), 1),
                "net_pnl_usd": round(float(gp.sum()), 2),
            }
        return res

    return {
        "profitability": {
            "trades": len(trades),
            "winning_trades": int(len(wins)),
            "losing_trades": int(len(losses)),
            "net_profit_usd": round(net_profit, 2),
            "total_return_pct": round(tot_ret_pct, 2),
            "cagr_pct": round(cagr_pct, 2),
            "win_rate_pct": round(float((pnls > 0).mean() * 100.0), 2),
            "profit_factor": round(pf, 2),
            "gross_profit_usd": round(gross_p, 2),
            "gross_loss_usd": round(gross_l, 2),
            "avg_win_usd": round(float(wins.mean()), 2) if len(wins) else 0.0,
            "avg_loss_usd": round(float(losses.mean()), 2) if len(losses) else 0.0,
            "expectancy_usd": round(float(pnls.mean()), 2),
            "expectancy_r": round(float(r_arr.mean()), 3),
            "total_costs_usd": round(float(sum(t["total_cost_usd"] for t in trades)), 2),
        },
        "risk": {
            "max_drawdown_pct": round(max_dd_pct, 2),
            "sharpe_ratio": round(sharpe, 2),
            "sortino_ratio": round(sortino, 2),
            "calmar_ratio": round(calmar, 2),
            "annual_vol_pct": round(ann_vol, 2),
        },
        "behaviour": {
            "avg_hold_hours": round(float(np.mean([t["hold_hours"] for t in trades])), 1),
            "trades_per_month": round(len(trades) / max(yrs * 12.0, 1.0), 2),
            "max_consec_wins": max_cw,
            "max_consec_losses": max_cl,
            "long_vs_short": _group_stats("side"),
            "by_session": _group_stats("session"),
            "by_weekday": _group_stats("weekday"),
            "by_vol_regime": _group_stats("vol_regime"),
        },
        "monthly_returns": monthly,
    }


def run_event_driven_backtest(
    *,
    model_id: Literal["acclaimed_backtest", "acclaimed_original"] = "acclaimed_backtest",
    start_date: str = "2025-01-01",
    end_date: str = "2026-12-19",
    exec_cfg: ExecutionConfig | None = None,
    risk_cfg: RiskConfig | None = None,
    include_full_frames: bool = True,
) -> dict[str, Any]:
    """Execute the strict 17-step chronological EUR/USD out-of-sample simulation."""
    ecfg = exec_cfg or ExecutionConfig()
    rcfg = risk_cfg or RiskConfig()
    bundle = load_model_instance(model_id)
    cfg: MacroGateConfig = bundle["config"]
    feat_names: list[str] = bundle["feature_names"]

    df_1d = load_candles("1d")
    df_4h = load_candles("4h")
    df_1h = load_candles("1h")
    fund = load_fundamentals()

    pit = PointInTimeDataFeed(df_1d=df_1d, df_4h=df_4h, df_1h=df_1h, df_15m=None, fundamentals=fund)

    # Replay clock = completed 4H bars within [start_date, end_date]
    start_ts = pd.Timestamp(start_date, tz="UTC")
    end_ts = pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(hours=23, minutes=59, seconds=59)
    sim_bars = df_4h[(df_4h.index >= start_ts) & (df_4h.index <= end_ts) & (df_4h["high"] > df_4h["low"])].copy()
    data_audit = audit_market_data(sim_bars)

    # Pre-cache daily observations keyed by last completed 1D bar timestamp (strictly causal —
    # exact same result as recomputing on every 4H bar, just avoids redundant 6x/day identical compute!)
    daily_obs_cache: dict[pd.Timestamp, tuple[dict[str, float], pd.Series, float, str]] = {}

    balance = rcfg.initial_capital
    peak_equity = balance
    max_dd_pct = 0.0
    position: OpenPosition | None = None
    pending_order: dict[str, Any] | None = None
    trade_counter = 0
    day_start_equity = balance
    last_calendar_day: str | None = None

    trades: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    equity_curve: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []

    def log_event(ts: pd.Timestamp, kind: str, message: str, detail: dict[str, Any] | None = None) -> None:
        events.append({
            "timestamp": ts.isoformat().replace("+00:00", "Z"),
            "time_label": ts.strftime("%Y-%m-%d %H:%M"),
            "kind": kind,
            "message": message,
            "detail": detail or {},
        })

    slip_price = ecfg.slippage_pips * 0.0001
    bars_idx = sim_bars.index
    bars_open = sim_bars["open"].to_numpy(dtype=float)
    bars_high = sim_bars["high"].to_numpy(dtype=float)
    bars_low = sim_bars["low"].to_numpy(dtype=float)
    bars_close = sim_bars["close"].to_numpy(dtype=float)
    bars_vol = sim_bars["volume"].to_numpy(dtype=float)

    for idx in range(len(sim_bars)):
        # Step 1 & 2: Advance simulated time to bar close & release newly available bar
        bar_open_ts = bars_idx[idx]
        sim_now = bar_open_ts + pd.Timedelta(hours=4)
        o_px, h_px, l_px, c_px = bars_open[idx], bars_high[idx], bars_low[idx], bars_close[idx]
        session = classify_session(sim_now)
        bid_c, ask_c, eff_spread_pips = _bid_ask(c_px, ecfg.spread_pips, session, ecfg.rollover_spread_mult)
        bid_o, ask_o, _ = _bid_ask(o_px, ecfg.spread_pips, session, ecfg.rollover_spread_mult)

        cal_day = sim_now.strftime("%Y-%m-%d")
        if last_calendar_day != cal_day:
            day_start_equity = balance + (0.0 if position is None else (
                (bid_o - position.entry_price) * position.units if position.side == "BUY" else (position.entry_price - ask_o) * position.units
            ))
            # Accrue daily swap on open overnight position
            if position is not None and last_calendar_day is not None:
                swap_usd = ecfg.swap_pips_per_day * 0.0001 * position.units
                position.swap_accrued_usd += swap_usd
            last_calendar_day = cal_day

        # Step 11 (Latency=1 pending order fill at current bar open)
        if pending_order is not None and position is None:
            side = pending_order["side"]
            fill_px = (ask_o + slip_price) if side == "BUY" else (bid_o - slip_price)
            sl_dist = pending_order["sl_dist"]
            tp_dist = pending_order["tp_dist"]
            sl_px = fill_px - sl_dist if side == "BUY" else fill_px + sl_dist
            tp_px = fill_px + tp_dist if side == "BUY" else fill_px - tp_dist
            trade_counter += 1
            position = OpenPosition(
                trade_id=trade_counter,
                side=side,
                entry_time=bar_open_ts,
                entry_price=fill_px,
                units=pending_order["units"],
                stop_loss=sl_px,
                take_profit=tp_px,
                max_exit_time=bar_open_ts + pd.Timedelta(days=int(cfg.horizon_days * 1.45)),
                risk_usd=pending_order["risk_usd"],
                size_mult=pending_order["size_mult"],
                confidence_pct=pending_order["confidence_pct"],
                entry_cost_usd=pending_order["entry_cost_usd"],
                session=session,
                weekday=sim_now.strftime("%a"),
                vol_regime=pending_order["vol_regime"],
            )
            log_event(bar_open_ts, "EXECUTION", f"Delayed {side} order filled @ {fill_px:.5f} ({position.units:,} units, SL {sl_px:.5f}, TP {tp_px:.5f})")
            pending_order = None

        # Step 12 & 13: Update open position & evaluate SL / TP / Time-Stop (conservative SL-before-TP!)
        closed_trade_this_bar: dict[str, Any] | None = None
        if position is not None:
            half_sp = (eff_spread_pips * 0.0001) * 0.5
            exit_reason: str | None = None
            exit_px = 0.0
            if position.side == "BUY":
                # Long exits at BID
                bar_bid_o, bar_bid_h, bar_bid_l, bar_bid_c = o_px - half_sp, h_px - half_sp, l_px - half_sp, c_px - half_sp
                if bar_bid_o <= position.stop_loss:
                    exit_reason, exit_px = "SL_GAP", bar_bid_o - slip_price
                elif bar_bid_o >= position.take_profit:
                    exit_reason, exit_px = "TP_GAP", bar_bid_o
                elif bar_bid_l <= position.stop_loss:
                    exit_reason, exit_px = "SL", position.stop_loss - slip_price
                elif bar_bid_h >= position.take_profit:
                    exit_reason, exit_px = "TP", position.take_profit
                elif sim_now >= position.max_exit_time:
                    exit_reason, exit_px = "TIME_STOP", bar_bid_c - slip_price
            else:
                # Short exits at ASK
                bar_ask_o, bar_ask_h, bar_ask_l, bar_ask_c = o_px + half_sp, h_px + half_sp, l_px + half_sp, c_px + half_sp
                if bar_ask_o >= position.stop_loss:
                    exit_reason, exit_px = "SL_GAP", bar_ask_o + slip_price
                elif bar_ask_o <= position.take_profit:
                    exit_reason, exit_px = "TP_GAP", bar_ask_o
                elif bar_ask_h >= position.stop_loss:
                    exit_reason, exit_px = "SL", position.stop_loss + slip_price
                elif bar_ask_l <= position.take_profit:
                    exit_reason, exit_px = "TP", position.take_profit
                elif sim_now >= position.max_exit_time:
                    exit_reason, exit_px = "TIME_STOP", bar_ask_c + slip_price

            if exit_reason is not None:
                d_sign = 1.0 if position.side == "BUY" else -1.0
                gross_pnl = d_sign * (exit_px - position.entry_price) * position.units
                comm_usd = ecfg.commission_per_lot_rt * (position.units / 100000.0)
                total_cost = position.entry_cost_usd + comm_usd + position.swap_accrued_usd
                net_pnl = gross_pnl - comm_usd - position.swap_accrued_usd
                balance += net_pnl
                hold_hrs = max((sim_now - position.entry_time).total_seconds() / 3600.0, 4.0)
                r_mult = net_pnl / max(position.risk_usd, 1.0)
                pips_net = d_sign * (exit_px - position.entry_price) * 10000.0
                closed_trade_this_bar = {
                    "trade_id": position.trade_id,
                    "side": position.side,
                    "entry_time": position.entry_time.isoformat().replace("+00:00", "Z"),
                    "exit_time": sim_now.isoformat().replace("+00:00", "Z"),
                    "entry_date": position.entry_time.strftime("%Y-%m-%d %H:%M"),
                    "exit_date": sim_now.strftime("%Y-%m-%d %H:%M"),
                    "entry_price": round(position.entry_price, 5),
                    "exit_price": round(exit_px, 5),
                    "stop_loss": round(position.stop_loss, 5),
                    "take_profit": round(position.take_profit, 5),
                    "units": position.units,
                    "lots": round(position.units / 100000.0, 3),
                    "size_mult": position.size_mult,
                    "confidence_pct": position.confidence_pct,
                    "exit_reason": exit_reason,
                    "pips": round(pips_net, 1),
                    "gross_pnl_usd": round(gross_pnl, 2),
                    "total_cost_usd": round(total_cost, 2),
                    "net_pnl_usd": round(net_pnl, 2),
                    "r_mult": round(r_mult, 2),
                    "hold_hours": round(hold_hrs, 1),
                    "session": position.session,
                    "weekday": position.weekday,
                    "vol_regime": position.vol_regime,
                    "balance_after": round(balance, 2),
                }
                trades.append(closed_trade_this_bar)
                log_event(sim_now, "CLOSE", f"Position #{position.trade_id} ({position.side}) closed via {exit_reason} @ {exit_px:.5f} | Net ${net_pnl:+.2f} ({pips_net:+.1f}p, {r_mult:+.2f}R)")
                position = None

        # Step 3, 4, 5: Causal indicators, PIT observation & model prediction
        d1_vis = pit.get_completed_candles("1d", sim_now)
        last_d1_ts = d1_vis.index[-1]
        if last_d1_ts not in daily_obs_cache:
            df_d1_clean, X_vis = pit.build_observation_as_of(sim_now, feat_names)
            probs = predict_macro_prob(bundle, X_vis)
            latest_feat = X_vis.iloc[-1].copy()
            atr_1d = float(df_d1_clean["atr_14"].iloc[-1])
            vr = float(latest_feat.get("vol_ratio_20_60", 1.0))
            v_reg = "HIGH_VOL" if vr >= 1.15 else ("LOW_VOL" if vr <= 0.85 else "NORMAL_VOL")
            daily_obs_cache[last_d1_ts] = (probs, latest_feat, atr_1d, v_reg)

        probs, latest_feat, atr_1d, vol_regime = daily_obs_cache[last_d1_ts]
        h4_dir = pit.get_completed_ema_direction("4h", sim_now)
        h1_dir = pit.get_completed_ema_direction("1h", sim_now)
        d1_dir = pit.get_completed_ema_direction("1d", sim_now)

        # Step 6, 7, 8: Decision Engine (BUY / SELL / HOLD — completely separate from raw model prediction!)
        dec_out = evaluate_5gate_decision(
            probs=probs,
            latest_features=latest_feat,
            ref_price=c_px,
            atr_1d=atr_1d,
            h4_direction=h4_dir,  # type: ignore[arg-type]
            d1_direction=d1_dir,  # type: ignore[arg-type]
            h1_direction=h1_dir,  # type: ignore[arg-type]
            m15_direction=h1_dir, # type: ignore[arg-type]
            cfg=cfg,
        )
        raw_signal = dec_out["decision"]  # BUY, SELL, or NO_TRADE
        final_action: Literal["BUY", "SELL", "HOLD"] = "HOLD"
        risk_status = "NOT_EVALUATED"
        rejection_reasons = list(dec_out["rejection_codes"])
        order_details: dict[str, Any] | None = None

        # Step 14: Mark-to-market equity & margin BEFORE risk validation
        unrealized = 0.0
        used_margin = 0.0
        if position is not None:
            if position.side == "BUY":
                unrealized = (bid_c - position.entry_price) * position.units
            else:
                unrealized = (position.entry_price - ask_c) * position.units
            used_margin = (position.units * c_px) / rcfg.leverage
        equity = balance + unrealized
        free_margin = equity - used_margin
        peak_equity = max(peak_equity, equity)
        curr_dd_pct = ((peak_equity - equity) / peak_equity * 100.0) if peak_equity > 0 else 0.0
        max_dd_pct = max(max_dd_pct, curr_dd_pct)
        daily_pnl_pct = ((equity - day_start_equity) / max(day_start_equity, 1.0)) * 100.0

        # Step 9 & 10: Independent Risk Validation & Order Submission
        if raw_signal in ("BUY", "SELL"):
            if session == "ROLLOVER":
                risk_status = "REJECTED"
                rejection_reasons.append("NY_ROLLOVER_HALT")
            elif position is not None or pending_order is not None:
                risk_status = "REJECTED"
                rejection_reasons.append("MAX_OPEN_POSITIONS_REACHED")
            elif daily_pnl_pct <= -rcfg.max_daily_loss_pct:
                risk_status = "REJECTED"
                rejection_reasons.append("MAX_DAILY_LOSS_BREACHED")
            elif curr_dd_pct >= rcfg.max_drawdown_pct:
                risk_status = "REJECTED"
                rejection_reasons.append("MAX_DRAWDOWN_BREAKER")
            else:
                sl_dist = cfg.sl_atr_mult * atr_1d
                tp_dist = cfg.tp_atr_mult * atr_1d
                sz_mult = float(dec_out["size_multiplier"])
                risk_usd = equity * (rcfg.risk_pct_per_trade / 100.0) * sz_mult
                if rcfg.fixed_lot_size is not None:
                    units = int(round(rcfg.fixed_lot_size * 100000.0))
                else:
                    units = int(round((risk_usd / max(sl_dist, 0.0010)) / 100.0) * 100)
                units = max(1000, min(units, int(rcfg.max_exposure_lots * 100000.0)))
                req_margin = (units * c_px) / rcfg.leverage
                if req_margin > free_margin * 0.90:
                    risk_status = "REJECTED"
                    rejection_reasons.append("INSUFFICIENT_FREE_MARGIN")
                else:
                    risk_status = "PASSED"
                    final_action = raw_signal  # type: ignore[assignment]
                    entry_cost_usd = (eff_spread_pips * 0.0001 * 0.5 + slip_price) * units
                    order_details = {
                        "side": final_action,
                        "units": units,
                        "lots": round(units / 100000.0, 3),
                        "risk_usd": round(risk_usd, 2),
                        "size_mult": sz_mult,
                        "sl_dist_pips": round(sl_dist * 10000.0, 1),
                        "tp_dist_pips": round(tp_dist * 10000.0, 1),
                        "req_margin_usd": round(req_margin, 2),
                    }
                    if ecfg.latency_bars >= 1:
                        pending_order = {
                            "side": final_action, "units": units, "sl_dist": sl_dist, "tp_dist": tp_dist,
                            "risk_usd": risk_usd, "size_mult": sz_mult, "confidence_pct": dec_out["directional_prob_pct"],
                            "entry_cost_usd": entry_cost_usd, "vol_regime": vol_regime,
                        }
                        log_event(sim_now, "ORDER", f"{final_action} signal passed risk ({dec_out['directional_prob_pct']}%, {sz_mult}x) — queued for next-bar fill (latency={ecfg.latency_bars})")
                    else:
                        fill_px = (ask_c + slip_price) if final_action == "BUY" else (bid_c - slip_price)
                        sl_px = fill_px - sl_dist if final_action == "BUY" else fill_px + sl_dist
                        tp_px = fill_px + tp_dist if final_action == "BUY" else fill_px - tp_dist
                        trade_counter += 1
                        position = OpenPosition(
                            trade_id=trade_counter,
                            side=final_action,
                            entry_time=sim_now,
                            entry_price=fill_px,
                            units=units,
                            stop_loss=sl_px,
                            take_profit=tp_px,
                            max_exit_time=sim_now + pd.Timedelta(days=int(cfg.horizon_days * 1.45)),
                            risk_usd=risk_usd,
                            size_mult=sz_mult,
                            confidence_pct=dec_out["directional_prob_pct"],
                            entry_cost_usd=entry_cost_usd,
                            session=session,
                            weekday=sim_now.strftime("%a"),
                            vol_regime=vol_regime,
                        )
                        order_details["execution_price"] = round(fill_px, 5)
                        order_details["stop_loss"] = round(sl_px, 5)
                        order_details["take_profit"] = round(tp_px, 5)
                        used_margin = (position.units * c_px) / rcfg.leverage
                        free_margin = equity - used_margin
                        log_event(sim_now, "EXECUTION", f"Position #{trade_counter} {final_action} filled @ {fill_px:.5f} ({units:,} units, {sz_mult}x, SL {sl_px:.5f}, TP {tp_px:.5f})")

        # Record EVERY decision (BUY, SELL, HOLD, & Rejected)
        dec_record = {
            "step": idx,
            "timestamp": sim_now.isoformat().replace("+00:00", "Z"),
            "time_label": sim_now.strftime("%Y-%m-%d %H:%M"),
            "spot_price": round(c_px, 5),
            "bid": round(bid_c, 5),
            "ask": round(ask_c, 5),
            "spread_pips": round(eff_spread_pips, 2),
            "session": session,
            "p_up": dec_out["p_up"],
            "direction": dec_out["direction"],
            "confidence_pct": dec_out["directional_prob_pct"],
            "expected_move_pips": dec_out["expected_move_pips"],
            "raw_signal": raw_signal,
            "decision": final_action,
            "risk_validation": risk_status,
            "rejection_reasons": rejection_reasons,
            "size_multiplier": dec_out["size_multiplier"],
            "gates": dec_out["gates"],
            "confluence": dec_out["confluence"],
            "features_snapshot": {k: round(float(latest_feat[k]), 4) for k in feat_names if pd.notna(latest_feat[k])},
            "order_details": order_details,
        }
        decisions.append(dec_record)

        # Record equity & frame for interactive terminal replay
        eq_row = {
            "time": int(sim_now.timestamp()),
            "timestamp": sim_now.isoformat().replace("+00:00", "Z"),
            "balance": round(balance, 2),
            "equity": round(equity, 2),
            "unrealized_pnl": round(unrealized, 2),
            "used_margin": round(used_margin, 2),
            "free_margin": round(free_margin, 2),
            "drawdown_pct": round(curr_dd_pct, 2),
        }
        equity_curve.append(eq_row)

        if include_full_frames:
            frames.append({
                "step": idx,
                "time": int(sim_now.timestamp()),
                "time_label": sim_now.strftime("%Y-%m-%d %H:%M"),
                "open": round(o_px, 5),
                "high": round(h_px, 5),
                "low": round(l_px, 5),
                "close": round(c_px, 5),
                "volume": float(bars_vol[idx]),
                "bid": round(bid_c, 5),
                "ask": round(ask_c, 5),
                "session": session,
                "p_up": dec_out["p_up"],
                "direction": dec_out["direction"],
                "confidence_pct": dec_out["directional_prob_pct"],
                "predicted_price": dec_out["predicted_close"],
                "expected_move_pips": dec_out["expected_move_pips"],
                "decision": final_action,
                "raw_signal": raw_signal,
                "rejection_reasons": rejection_reasons,
                "size_multiplier": dec_out["size_multiplier"],
                "balance": round(balance, 2),
                "equity": round(equity, 2),
                "unrealized_pnl": round(unrealized, 2),
                "daily_pnl_pct": round(daily_pnl_pct, 2),
                "drawdown_pct": round(curr_dd_pct, 2),
                "max_dd_pct": round(max_dd_pct, 2),
                "open_position": None if position is None else {
                    "trade_id": position.trade_id,
                    "side": position.side,
                    "entry_price": round(position.entry_price, 5),
                    "stop_loss": round(position.stop_loss, 5),
                    "take_profit": round(position.take_profit, 5),
                    "units": position.units,
                    "unrealized_pnl": round(unrealized, 2),
                },
                "closed_trade": closed_trade_this_bar,
            })

    analytics = _compute_analytics(trades, equity_curve, rcfg.initial_capital, start_ts, end_ts)
    return {
        "ok": True,
        "model_id": model_id,
        "provenance_disclosure": PROVENANCE_DISCLOSURE,
        "test_period": {"start": start_date, "end": end_date},
        "execution_config": asdict(ecfg),
        "risk_config": asdict(rcfg),
        "data_audit": data_audit,
        "analytics": analytics,
        "trades": trades,
        "decisions_summary": {
            "total_steps": len(decisions),
            "buy_executed": sum(1 for d in decisions if d["decision"] == "BUY"),
            "sell_executed": sum(1 for d in decisions if d["decision"] == "SELL"),
            "hold_or_rejected": sum(1 for d in decisions if d["decision"] == "HOLD"),
        },
        "decisions": decisions,
        "events": events,
        "equity_curve": equity_curve,
        "frames": frames,
    }


def run_sensitivity_analysis() -> list[dict[str, Any]]:
    """Run controlled sensitivity tests across spread, slippage, latency, and risk (no optimization)."""
    scenarios = [
        ("Baseline (1.2p sp, 0.3p slip, 0 lat, 1% risk)", ExecutionConfig(1.2, 2.5, 0.3, 0.0, 0.4, 0), RiskConfig(risk_pct_per_trade=1.0)),
        ("ECN Raw Spread (0.6p sp, 0.2p slip)", ExecutionConfig(0.6, 2.0, 0.2, 7.0, 0.4, 0), RiskConfig(risk_pct_per_trade=1.0)),
        ("Wide Spread Stress (2.2p sp, 0.6p slip)", ExecutionConfig(2.2, 2.5, 0.6, 0.0, 0.6, 0), RiskConfig(risk_pct_per_trade=1.0)),
        ("Execution Latency (+1 bar / 4H delay)", ExecutionConfig(1.2, 2.5, 0.3, 0.0, 0.4, 1), RiskConfig(risk_pct_per_trade=1.0)),
        ("Conservative Risk (0.5% per trade)", ExecutionConfig(1.2, 2.5, 0.3, 0.0, 0.4, 0), RiskConfig(risk_pct_per_trade=0.5)),
        ("Aggressive Risk (2.0% per trade)", ExecutionConfig(1.2, 2.5, 0.3, 0.0, 0.4, 0), RiskConfig(risk_pct_per_trade=2.0)),
    ]
    rows = []
    for name, ec, rc in scenarios:
        res = run_event_driven_backtest(model_id="acclaimed_backtest", exec_cfg=ec, risk_cfg=rc, include_full_frames=False)
        p = res["analytics"]["profitability"]
        r = res["analytics"]["risk"]
        rows.append({
            "scenario": name,
            "trades": p["trades"],
            "win_rate_pct": p["win_rate_pct"],
            "profit_factor": p["profit_factor"],
            "total_return_pct": p["total_return_pct"],
            "max_dd_pct": r["max_drawdown_pct"],
            "sharpe": r["sharpe_ratio"],
            "total_costs_usd": p["total_costs_usd"],
        })
    return rows
