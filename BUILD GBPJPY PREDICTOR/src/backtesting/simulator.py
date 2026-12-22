"""Conservative event-driven bid/ask simulator and sequential non-overlapping event labeler.

Execution guarantees:
  - Signal at bar i close -> entry at bar i+1 open (Ask + slip for Long, Bid - slip for Short).
  - Conservative intrabar ordering: if both SL and TP are touched inside one H1 candle, SL ALWAYS wins.
  - Hard vertical time-stop at max_hold_bars (48h default).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtesting.metrics import summarize_portfolio
from src.config import PIP_SIZE, RiskConfig, StrategyConfig
from src.risk.risk_engine import validate_and_size


def simulate_sequential_events(df: pd.DataFrame, sides: np.ndarray, cfg: StrategyConfig = StrategyConfig()) -> pd.DataFrame:
    """Produces strictly non-overlapping trade events matching 1-position-at-a-time execution for ML labeling."""
    half_sp = cfg.spread_pips * PIP_SIZE * 0.5
    slip = cfg.slippage_pips * PIP_SIZE
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    bid_o, ask_o = o - half_sp, o + half_sp
    bid_h, bid_l, bid_c = h - half_sp, l - half_sp, c - half_sp
    ask_h, ask_l, ask_c = h + half_sp, l + half_sp, c + half_sp
    atrs = df["atr14"].values
    times = df.index

    rows = []
    n = len(df)
    i = 220
    while i < n - cfg.max_hold_bars - 2:
        s = int(sides[i])
        if s == 0 or not np.isfinite(atrs[i]) or atrs[i] < 4 * PIP_SIZE:
            i += 1
            continue
        r_dist = cfg.sl_atr * atrs[i]
        tp_dist = cfg.tp_atr * atrs[i]
        entry = (ask_o[i + 1] + slip) if s == 1 else (bid_o[i + 1] - slip)
        sl = entry - r_dist if s == 1 else entry + r_dist
        tp = entry + tp_dist if s == 1 else entry - tp_dist

        exit_px = None
        exit_idx = i + 1 + cfg.max_hold_bars
        reason = "TIME"
        for j in range(i + 1, exit_idx + 1):
            if s == 1:
                if bid_l[j] <= sl:
                    exit_px, exit_idx, reason = sl - slip, j, "SL"; break
                if bid_h[j] >= tp:
                    exit_px, exit_idx, reason = tp, j, "TP"; break
            else:
                if ask_h[j] >= sl:
                    exit_px, exit_idx, reason = sl + slip, j, "SL"; break
                if ask_l[j] <= tp:
                    exit_px, exit_idx, reason = tp, j, "TP"; break
        if exit_px is None:
            exit_px = (bid_c[exit_idx] - slip) if s == 1 else (ask_c[exit_idx] + slip)

        net_pips = (exit_px - entry) / PIP_SIZE * s
        net_r = net_pips / (r_dist / PIP_SIZE)
        rows.append((i, times[i], times[i + 1], times[exit_idx], s, r_dist / PIP_SIZE, net_pips, net_r, int(net_pips > 0), reason))
        i = exit_idx + 1

    return pd.DataFrame(
        rows,
        columns=["idx", "signal_time", "entry_time", "exit_time", "side", "sl_pips", "net_pips", "net_r", "y", "reason"],
    ).set_index("signal_time")


def run_portfolio_backtest(
    df: pd.DataFrame,
    sides: np.ndarray,
    cfg: StrategyConfig = StrategyConfig(),
    risk_cfg: RiskConfig = RiskConfig(),
    prob_gate: np.ndarray | None = None,
    prob_threshold: float = 0.0,
) -> dict:
    """Full chronological portfolio backtest with independent RiskEngine enforcement."""
    half_sp = cfg.spread_pips * PIP_SIZE * 0.5
    slip = cfg.slippage_pips * PIP_SIZE
    est_cost_pips = cfg.spread_pips + 2.0 * cfg.slippage_pips

    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    bid_o, ask_o = o - half_sp, o + half_sp
    bid_h, bid_l, bid_c = h - half_sp, l - half_sp, c - half_sp
    ask_h, ask_l, ask_c = h + half_sp, l + half_sp, c + half_sp
    atrs = df["atr14"].values
    times = df.index

    equity = risk_cfg.initial_capital
    peak_equity = equity
    max_dd_pct = 0.0
    cur_day = None
    cur_week = None
    day_start_eq = equity
    week_start_eq = equity
    daily_pnl = 0.0
    weekly_pnl = 0.0
    consec_losses = 0
    paused_until = None

    pos = None
    trades: list[dict] = []
    rejections: dict[str, int] = {}
    daily_eq: dict = {}

    for i in range(220, len(df) - 1):
        ts = times[i]
        d_i = ts.date()
        w_i = (ts.isocalendar().year, ts.isocalendar().week)
        if d_i != cur_day:
            if cur_day is not None:
                daily_eq[cur_day] = equity
            cur_day, day_start_eq, daily_pnl = d_i, equity, 0.0
        if w_i != cur_week:
            cur_week, week_start_eq, weekly_pnl = w_i, equity, 0.0

        if pos is not None:
            s, entry, sl, tp, eidx, lots, r_pips, etime, p_val = pos
            exit_px, reason = None, None
            if s == 1:
                if bid_l[i] <= sl:
                    exit_px, reason = sl - slip, "SL"
                elif bid_h[i] >= tp:
                    exit_px, reason = tp, "TP"
            else:
                if ask_h[i] >= sl:
                    exit_px, reason = sl + slip, "SL"
                elif ask_l[i] <= tp:
                    exit_px, reason = tp, "TP"
            if exit_px is None and (i - eidx) >= cfg.max_hold_bars:
                exit_px = (bid_c[i] - slip) if s == 1 else (ask_c[i] + slip)
                reason = "TIME"

            if exit_px is not None:
                net_pips = (exit_px - entry) / PIP_SIZE * s
                pnl_usd = net_pips * (lots * risk_cfg.usd_per_pip_per_lot)
                equity += pnl_usd
                daily_pnl += pnl_usd
                weekly_pnl += pnl_usd
                if equity > peak_equity:
                    peak_equity = equity
                dd = (peak_equity - equity) / peak_equity * 100.0 if peak_equity > 0 else 0.0
                if dd > max_dd_pct:
                    max_dd_pct = dd

                if pnl_usd <= 0:
                    consec_losses += 1
                    if consec_losses >= risk_cfg.max_consecutive_losses:
                        paused_until = ts + pd.Timedelta(hours=risk_cfg.pause_hours_after_streak)
                        consec_losses = 0
                else:
                    consec_losses = 0

                trades.append(
                    {
                        "entry_time": etime, "exit_time": ts, "side": "BUY" if s == 1 else "SELL",
                        "lots": lots, "prob": round(float(p_val), 4),
                        "net_pips": round(float(net_pips), 2), "net_r": round(float(net_pips / r_pips), 3),
                        "pnl_usd": round(float(pnl_usd), 2), "reason": reason, "bars_held": int(i - eidx),
                    }
                )
                pos = None
            continue

        s = int(sides[i])
        if s == 0 or not np.isfinite(atrs[i]) or atrs[i] < 4 * PIP_SIZE:
            continue
        p_val = float(prob_gate[i]) if prob_gate is not None else 1.0
        if prob_gate is not None and p_val < prob_threshold:
            rejections["ML_BELOW_THRESHOLD"] = rejections.get("ML_BELOW_THRESHOLD", 0) + 1
            continue

        r_dist = cfg.sl_atr * atrs[i]
        sl_pips = r_dist / PIP_SIZE
        allowed, lots, rej = validate_and_size(
            cfg=risk_cfg, equity=equity, peak_equity=peak_equity,
            daily_pnl=daily_pnl, day_start_equity=day_start_eq,
            weekly_pnl=weekly_pnl, week_start_equity=week_start_eq,
            open_positions=0, sl_pips=sl_pips, est_cost_pips=est_cost_pips,
            paused_until_ts=paused_until, now_ts=ts,
        )
        if not allowed:
            rejections[rej] = rejections.get(rej, 0) + 1
            continue

        entry = (ask_o[i + 1] + slip) if s == 1 else (bid_o[i + 1] - slip)
        sl = entry - r_dist if s == 1 else entry + r_dist
        tp = entry + cfg.tp_atr * atrs[i] if s == 1 else entry - cfg.tp_atr * atrs[i]
        pos = (s, entry, sl, tp, i + 1, lots, sl_pips, times[i + 1], p_val)

    if cur_day is not None:
        daily_eq[cur_day] = equity

    metrics = summarize_portfolio(trades, daily_eq, risk_cfg.initial_capital, max_dd_pct, df, rejections)
    return {"metrics": metrics, "trades": trades}
