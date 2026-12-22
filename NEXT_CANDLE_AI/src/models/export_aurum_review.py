"""Export live/latest 3-Decision (BUY / SELL / NO TRADE) Human-Review Snapshot for AURUM UI & Phone Alerts.

Reads the cached 5-model cross-family probabilities (15m & 4H) + datasets and produces
`NEXT_CANDLE_AI/data/datasets/aurum_review_snapshot.json` consumed by AURUM's AI Review tab.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.config import DATASETS_DIR
from src.models.gold_3decision_aurum import decide_3class

SNAPSHOT_PATH = DATASETS_DIR / "aurum_review_snapshot.json"


def _trade_levels(side: int, price: float, atr_usd: float, sl_atr: float, tp_atr: float, pullback_atr: float = 0.0) -> dict | None:
    if side == 0 or not np.isfinite(atr_usd) or atr_usd <= 0:
        return None
    entry = price - pullback_atr * atr_usd if side == 1 else price + pullback_atr * atr_usd
    r_dist = sl_atr * atr_usd
    tp_dist = tp_atr * atr_usd
    sl = entry - r_dist if side == 1 else entry + r_dist
    tp1 = entry + r_dist * side  # +1.0R 50% Partial TP + Breakeven trigger
    tp2 = entry + tp_dist * side
    return {
        "entry_type": f"{pullback_atr:.2f}x ATR Pullback Limit" if pullback_atr > 0 else "Next Candle Open (Market)",
        "entry": round(float(entry), 2),
        "sl": round(float(sl), 2),
        "partial_tp_50": round(float(tp1), 2),
        "full_tp": round(float(tp2), 2),
        "atr_usd": round(float(atr_usd), 2),
    }


def _recent_cards(df_sub: pd.DataFrame, probs: np.ndarray, reg: np.ndarray, lbl: np.ndarray, atr_u: np.ndarray, sl_atr: float, tp_atr: float, pullback_atr: float, limit: int = 12) -> list[dict]:
    out = []
    n = len(df_sub)
    start = max(0, n - limit)
    for k in range(n - 1, start - 1, -1):
        ts = df_sub.index[k]
        px = float(df_sub["price_now"].iloc[k])
        side = 1 if lbl[k] == "BUY" else (-1 if lbl[k] == "SELL" else 0)
        out.append({
            "timestamp": ts.isoformat(),
            "price_now": round(px, 2),
            "p_down": round(float(probs[k, 0] * 100.0), 1),
            "p_flat": round(float(probs[k, 1] * 100.0), 1),
            "p_up": round(float(probs[k, 2] * 100.0), 1),
            "regime_ok": bool(reg[k]),
            "adx14": round(float(df_sub["adx14"].iloc[k] * 100.0), 1),
            "atr_ratio": round(float(df_sub["atr_ratio_med"].iloc[k]), 2),
            "decision": str(lbl[k]),
            "levels": _trade_levels(side, px, float(atr_u[k]), sl_atr, tp_atr, pullback_atr),
        })
    return out


def build_snapshot() -> dict:
    # --- 15m Dataset & Cached Ensemble Probs ---
    df15 = pd.read_pickle(DATASETS_DIR / "xauusd_15m_dataset.pkl").dropna(subset=["target_next_close", "target_next_log_ret"]).copy()
    z15 = np.load(DATASETS_DIR / "gold_15m_3class_probs.npz")
    va15, te15 = z15["va_ens"], z15["te_ens"]
    df15_te = df15.iloc[-len(te15):]
    reg15 = (df15_te["adx14"].values >= 0.20) & (df15_te["atr_ratio_med"].values >= 0.85)
    atr15 = df15_te["atr14_pct"].values * df15_te["price_now"].values
    ema_trend15 = np.sign(df15_te["ema20_50_sep_atr"].values)
    h1s = np.sign(df15_te["h1_ema20_dist"].values)
    h4s = np.sign(df15_te["h4_ema20_dist"].values)
    mtf_both = np.where(h1s == h4s, h1s, 0)

    va15_max = np.maximum(va15[:, 0], va15[:, 2])
    q95_15 = float(np.quantile(va15_max, 0.95))
    q98_15 = float(np.quantile(va15_max, 0.98))

    sig_15_trend, lbl_15_trend = decide_3class(te15, reg15, thr=q95_15, margin=0.05, flat_cap=0.45, trend_dir=ema_trend15)
    sig_15_sniper, lbl_15_sniper = decide_3class(te15, reg15, thr=q98_15, margin=0.08, flat_cap=0.40)
    sig_15_mtf, lbl_15_mtf = decide_3class(te15, reg15, thr=q95_15, margin=0.05, flat_cap=0.45, trend_dir=mtf_both)

    # --- 4H Dataset & Cached Ensemble Probs ---
    df4 = pd.read_pickle(DATASETS_DIR / "xauusd_4h_dataset.pkl").dropna(subset=["target_next_close", "target_next_log_ret"]).copy()
    z4 = np.load(DATASETS_DIR / "gold_4h_3class_probs.npz")
    va4, te4 = z4["va_ens"], z4["te_ens"]
    df4_te = df4.iloc[-len(te4):]
    reg4 = (df4_te["adx14"].values >= 0.20) & (df4_te["atr_ratio_med"].values >= 0.85)
    atr4 = df4_te["atr14_pct"].values * df4_te["price_now"].values

    va4_max = np.maximum(va4[:, 0], va4[:, 2])
    q90_4 = float(np.quantile(va4_max, 0.90))
    sig_4_sniper, lbl_4_sniper = decide_3class(te4, reg4, thr=q90_4, margin=0.08, flat_cap=0.42)

    def _last_active(df_sub, lbl, probs, atr_u, sl_atr, tp_atr, pullback_atr):
        idx = np.where(lbl != "NO TRADE")[0]
        if len(idx) == 0:
            return None
        k = int(idx[-1])
        px = float(df_sub["price_now"].iloc[k])
        side = 1 if lbl[k] == "BUY" else -1
        return {
            "timestamp": df_sub.index[k].isoformat(),
            "decision": str(lbl[k]),
            "price_now": round(px, 2),
            "confidence": round(float(max(probs[k, 0], probs[k, 2]) * 100.0), 1),
            "levels": _trade_levels(side, px, float(atr_u[k]), sl_atr, tp_atr, pullback_atr),
        }

    engines = [
        {
            "id": "m15_trend_pullback",
            "name": "15m Trend-Aligned Pullback",
            "timeframe": "15m",
            "role": "Primary 15m Dip Entry",
            "description": "5-model ensemble Q95 + EMA20/50 trend alignment + 0.25x ATR pullback limit + AURUM 50% partial TP & BE.",
            "stats": {"win_rate": 56.2, "profit_factor": 1.48, "max_dd": 2.49, "return_pct": 10.03, "freq_per_mo": 7.6, "dir_acc": 53.2},
            "current": _recent_cards(df15_te, te15, reg15, lbl_15_trend, atr15, 1.8, 3.6, 0.25, limit=1)[0],
            "last_signal": _last_active(df15_te, lbl_15_trend, te15, atr15, 1.8, 3.6, 0.25),
        },
        {
            "id": "m15_mtf_h1_h4",
            "name": "MTF H1 + H4 → 15m Pullback",
            "timeframe": "H1/H4 → 15m",
            "role": "Lowest-Drawdown Confluence",
            "description": "Requires both 1H and 4H EMA20 trend alignment before allowing a 15m Q95 0.25x ATR pullback limit.",
            "stats": {"win_rate": 54.2, "profit_factor": 1.45, "max_dd": 2.17, "return_pct": 7.36, "freq_per_mo": 5.7, "dir_acc": 54.2},
            "current": _recent_cards(df15_te, te15, reg15, lbl_15_mtf, atr15, 1.8, 3.6, 0.25, limit=1)[0],
            "last_signal": _last_active(df15_te, lbl_15_mtf, te15, atr15, 1.8, 3.6, 0.25),
            "h1_bias": "BULLISH" if h1s[-1] > 0 else "BEARISH",
            "h4_bias": "BULLISH" if h4s[-1] > 0 else "BEARISH",
        },
        {
            "id": "m15_sniper_bounce",
            "name": "15m Sniper Q98 Bounce",
            "timeframe": "15m",
            "role": "High-Accuracy 15m Exhaustion Alert",
            "description": "Extreme Q98 + 8% probability margin. 65.1% next-15m directional accuracy (BUY 64.4%, SELL 69.4%).",
            "stats": {"win_rate": 51.4, "profit_factor": 1.14, "max_dd": 4.15, "return_pct": 4.60, "freq_per_mo": 11.0, "dir_acc": 65.1},
            "current": _recent_cards(df15_te, te15, reg15, lbl_15_sniper, atr15, 1.8, 3.6, 0.25, limit=1)[0],
            "last_signal": _last_active(df15_te, lbl_15_sniper, te15, atr15, 1.8, 3.6, 0.25),
        },
        {
            "id": "h4_macro_sniper",
            "name": "4H Macro Sniper Q90",
            "timeframe": "4H",
            "role": "Macro High-Conviction Confirmation",
            "description": "4H 5-model ensemble Q90 + 8% margin. 66.7% next-4H directional accuracy, PF 1.81, 1.65% Max DD.",
            "stats": {"win_rate": 60.0, "profit_factor": 1.81, "max_dd": 1.65, "return_pct": 4.39, "freq_per_mo": 1.0, "dir_acc": 66.7},
            "current": _recent_cards(df4_te, te4, reg4, lbl_4_sniper, atr4, 1.5, 3.0, 0.0, limit=1)[0],
            "last_signal": _last_active(df4_te, lbl_4_sniper, te4, atr4, 1.5, 3.0, 0.0),
        },
    ]

    snapshot = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "instrument": "XAU/USD",
        "model_family": "5-Model Cross-Family 3-Class Ensemble (FastTCN + TFT + PatchTST + LightGBM + XGBoost)",
        "aurum_rules": {
            "skip_sideways": "ADX14 < 20",
            "skip_low_vol": "ATR Ratio < 0.85",
            "partial_tp": "50% at +1.0R + Move SL to Breakeven (+$0.20)",
        },
        "engines": engines,
        "recent_15m": _recent_cards(df15_te, te15, reg15, lbl_15_trend, atr15, 1.8, 3.6, 0.25, limit=12),
        "recent_4h": _recent_cards(df4_te, te4, reg4, lbl_4_sniper, atr4, 1.5, 3.0, 0.0, limit=8),
    }

    SNAPSHOT_PATH.write_text(json.dumps(snapshot, indent=2))
    print(f"Exported AURUM review snapshot -> {SNAPSHOT_PATH} ({len(engines)} engines)")
    for e in engines:
        c = e["current"]
        ls = e["last_signal"]
        print(f"  [{e['id']:18s}] Now={c['decision']:8s} (Up={c['p_up']}% Dn={c['p_down']}%) | LastSignal={ls['decision'] if ls else 'NONE'} @ {ls['timestamp'][:16] if ls else '-'}")
    return snapshot


if __name__ == "__main__":
    build_snapshot()
