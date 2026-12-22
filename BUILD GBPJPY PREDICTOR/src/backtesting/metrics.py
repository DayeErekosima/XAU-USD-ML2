"""Performance analytics: Win Rate + 95% Wilson CI, Profit Factor, Expectancy, Sharpe, Sortino, Max DD."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def wilson_95_ci(wins: int, total: int) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    z = 1.96
    p = wins / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denom
    return round((center - half) * 100.0, 1), round((center + half) * 100.0, 1)


def summarize_portfolio(
    trades: list[dict],
    daily_equity: dict,
    initial_capital: float,
    max_dd_pct: float,
    df: pd.DataFrame,
    rejections: dict[str, int],
) -> dict:
    if not trades:
        return {
            "trades": 0, "tpm": 0.0, "win_rate": 0.0, "wilson_95_ci": [0.0, 0.0],
            "pf": 0.0, "return_pct": 0.0, "max_dd_pct": 0.0, "rejections": rejections,
        }
    tdf = pd.DataFrame(trades)
    wins = int((tdf["pnl_usd"] > 0).sum())
    n = len(tdf)
    ci_lo, ci_hi = wilson_95_ci(wins, n)
    gp = float(tdf[tdf["pnl_usd"] > 0]["pnl_usd"].sum())
    gl = float(-tdf[tdf["pnl_usd"] <= 0]["pnl_usd"].sum())
    pf = gp / gl if gl > 0 else 99.0
    net_usd = float(tdf["pnl_usd"].sum())
    months = max(1.0, (df.index[-1] - df.index[0]).days / 30.4375)

    eq_s = pd.Series(daily_equity).sort_index()
    rets = eq_s.pct_change().dropna()
    sharpe = float(rets.mean() / rets.std() * np.sqrt(252)) if len(rets) > 2 and rets.std() > 0 else 0.0
    down = rets[rets < 0]
    sortino = float(rets.mean() / down.std() * np.sqrt(252)) if len(down) > 2 and down.std() > 0 else 0.0

    def _side_stats(side_name: str) -> dict:
        sub = tdf[tdf["side"] == side_name]
        if sub.empty:
            return {"n": 0, "wr": 0.0, "pf": 0.0}
        w_s = float(sub[sub["pnl_usd"] > 0]["pnl_usd"].sum())
        l_s = float(-sub[sub["pnl_usd"] <= 0]["pnl_usd"].sum())
        return {
            "n": int(len(sub)),
            "wr": round(float((sub["pnl_usd"] > 0).mean() * 100.0), 1),
            "pf": round(w_s / l_s, 2) if l_s > 0 else 99.0,
        }

    return {
        "trades": n,
        "tpm": round(n / months, 1),
        "win_rate": round(wins / n * 100.0, 1),
        "wilson_95_ci": [ci_lo, ci_hi],
        "pf": round(pf, 2),
        "exp_pips": round(float(tdf["net_pips"].mean()), 2),
        "exp_r": round(float(tdf["net_r"].mean()), 3),
        "net_pips": round(float(tdf["net_pips"].sum()), 1),
        "net_usd": round(net_usd, 2),
        "return_pct": round(net_usd / initial_capital * 100.0, 2),
        "max_dd_pct": round(float(max_dd_pct), 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "long": _side_stats("BUY"),
        "short": _side_stats("SELL"),
        "exit_reasons": tdf["reason"].value_counts().to_dict(),
        "rejections": rejections,
    }
