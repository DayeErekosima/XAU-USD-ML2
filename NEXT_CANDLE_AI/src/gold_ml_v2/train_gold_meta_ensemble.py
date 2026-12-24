"""Phase 2: Rule-Event Meta-Labeling Ensemble for Gold (XAU/USD) Across 15m, 30m, 1h, 4h.

Instead of drowning rare price-action setups in 98% random chop bars, trains 4 independent
calibrated ensembles (LightGBM + XGBoost + HistGradientBoosting) ONLY on structured Event Bars
(Zone interaction, FVG, Sweep, Engulfing, BOS, Displacement, H&S/Inv H&S) using the exact
Gold partial-TP/BE trade outcome (+0.70R partial + BE, +1.50R TP vs -1.0R SL) as target.

Strict chronological split:
  - Train : 2020-01-01 -> 2024-06-30
  - Val   : 2024-07-01 -> 2024-12-31
  - Test  : 2025-01-01 -> 2026-12-22 (100% unseen out-of-sample!)

Saves models to: NEXT_CANDLE_AI/models/gold_ml_v2/meta_ensemble_{tf}.joblib
"""
from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.gold_ml_v2.train_gold_ml_ensemble import DROP_COLS, fit_side_ensemble

warnings.filterwarnings("ignore")

ROOT = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR")
RAW_DIR = ROOT / "NEXT_CANDLE_AI" / "data" / "raw"
DATA_DIR = ROOT / "NEXT_CANDLE_AI" / "data" / "gold_ml_v2"
MODEL_DIR = ROOT / "NEXT_CANDLE_AI" / "models" / "gold_ml_v2"


def compute_partial_be_outcome(
    ohlc: pd.DataFrame, idx_positions: np.ndarray, side: str,
    sl_pct: float, part_pct: float, tp_pct: float, max_bars: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact realistic trade outcome (is_win, net_r) with 50% Partial TP + BE."""
    o = ohlc["open"].values.astype(float)
    h = ohlc["high"].values.astype(float)
    l = ohlc["low"].values.astype(float)
    c = ohlc["close"].values.astype(float)
    n = len(o)
    ho, slip, be_buf = 0.175, 0.15, 0.20

    y_win = np.zeros(len(idx_positions), dtype=np.int8)
    y_r = np.zeros(len(idx_positions), dtype=np.float64)

    for k, i in enumerate(idx_positions):
        if i + 2 >= n:
            continue
        entry = (o[i + 1] + ho + slip) if side == "BUY" else (o[i + 1] - ho - slip)
        sd = entry * (sl_pct / 100.0)
        pd_d = entry * (part_pct / 100.0)
        td = entry * (tp_pct / 100.0)
        sl = (entry - sd) if side == "BUY" else (entry + sd)
        tp = (entry + td) if side == "BUY" else (entry - td)
        p_px = (entry + pd_d) if side == "BUY" else (entry - pd_d)

        p_done, real_r, rem, cur_sl = False, 0.0, 1.0, sl
        ej = min(n - 1, i + 1 + max_bars)
        ep = None
        for j in range(i + 1, ej + 1):
            if side == "BUY":
                blo, bhi = l[j] - ho, h[j] - ho
                if blo <= cur_sl: ep = cur_sl - slip; ej = j; break
                if bhi >= tp: ep = tp; ej = j; break
                if not p_done and bhi >= p_px:
                    real_r += 0.5 * (pd_d / sd); rem = 0.5; p_done = True; cur_sl = entry + be_buf
            else:
                alo, ahi = l[j] + ho, h[j] + ho
                if ahi >= cur_sl: ep = cur_sl + slip; ej = j; break
                if alo <= tp: ep = tp; ej = j; break
                if not p_done and alo <= p_px:
                    real_r += 0.5 * (pd_d / sd); rem = 0.5; p_done = True; cur_sl = entry - be_buf
        if ep is None:
            ep = (c[ej] - ho - slip) if side == "BUY" else (c[ej] + ho + slip)
        r_val = real_r + rem * (((ep - entry) if side == "BUY" else (entry - ep)) / sd)
        y_r[k] = r_val
        y_win[k] = 1 if r_val > 0 else 0
    return y_win, y_r


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df4 = pd.read_pickle(RAW_DIR / "xauusd_4h.pkl").sort_index()
    df1 = pd.read_pickle(RAW_DIR / "xauusd_1h.pkl").sort_index()
    df15 = pd.read_pickle(RAW_DIR / "xauusd_15m.pkl").sort_index()
    df30 = df15.resample("30min", label="left", closed="left").agg({
        "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
    }).dropna(subset=["open", "close"])

    tf_cfg = {
        # tf: (ohlc, buy_sl, buy_part, buy_tp, buy_bars, sell_sl, sell_part, sell_tp, sell_bars)
        "4h":  (df4,  0.80, 0.56, 1.60, 18, 0.80, 0.56, 2.00, 18),
        "1h":  (df1,  0.40, 0.25, 0.60, 24, 0.60, 0.42, 1.50, 72),
        "30m": (df30, 0.40, 0.25, 0.60, 48, 0.50, 0.35, 1.25, 60),
        "15m": (df15, 0.40, 0.25, 0.60, 96, 0.45, 0.315, 1.125, 96),
    }

    print("=====================================================================================================")
    print("  GOLD (XAU/USD) RULE-EVENT META-LABELING ENSEMBLES (UNSEEN OOS TEST: 2025-2026)")
    print("=====================================================================================================")

    for tf in ("4h", "1h", "30m", "15m"):
        ohlc, b_sl, b_p, b_tp, b_hb, s_sl, s_p, s_tp, s_hb = tf_cfg[tf]
        df = pd.read_csv(DATA_DIR / f"gold_ml_{tf}.csv", parse_dates=["timestamp"]).set_index("timestamp").sort_index()
        feature_cols = [c for c in df.columns if c not in DROP_COLS]
        X_all = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

        # Event filter: only bars where at least 1 rule signal fires!
        ev_bull = df["rule_bull_score"].values >= 1
        ev_bear = df["rule_bear_score"].values >= 1

        print(f"\n--- [{tf.upper()}] Event Bars: BUY={int(ev_bull.sum()):,} | SELL={int(ev_bear.sum()):,} ---", flush=True)
        bundle = {"timeframe": tf, "feature_cols": feature_cols}

        for side, ev_mask, slp, pp, tpp, hb, seed in [
            ("BUY",  ev_bull, b_sl, b_p, b_tp, b_hb, 42),
            ("SELL", ev_bear, s_sl, s_p, s_tp, s_hb, 142),
        ]:
            sub_df = df[ev_mask]
            sub_X = X_all[ev_mask]
            pos = ohlc.index.searchsorted(sub_df.index)
            y_win, y_r = compute_partial_be_outcome(ohlc, pos, side, slp, pp, tpp, hb)

            m_tr = sub_df.index < "2024-07-01"
            m_va = (sub_df.index >= "2024-07-01") & (sub_df.index < "2025-01-01")
            m_te = sub_df.index >= "2025-01-01"

            if m_tr.sum() < 150 or m_va.sum() < 30 or m_te.sum() < 30:
                print(f"    [{tf.upper()} {side:<4}] Too few event bars (tr={m_tr.sum()}, va={m_va.sum()}, te={m_te.sum()})")
                continue

            res = fit_side_ensemble(sub_X[m_tr], y_win[m_tr], sub_X[m_va], y_win[m_va], sub_X[m_te], seed=seed)
            p_te = res["p_te"]
            yw_te = y_win[m_te]
            yr_te = y_r[m_te]
            auc = roc_auc_score(yw_te, p_te)
            base_wr = yw_te.mean() * 100.0
            base_pf = yr_te[yr_te > 0].sum() / max(-yr_te[yr_te <= 0].sum(), 1e-6)
            print(f"    [{tf.upper()} {side:<4}] OOS 25-26: n={len(yw_te):4d} | Base WR={base_wr:5.1f}% PF={base_pf:4.2f} Net={yr_te.sum():+6.1f}R | ML AUC={auc:.4f}")
            for thr in (0.60, 0.65, 0.70, 0.75):
                mk = p_te >= thr
                cn = int(mk.sum())
                if cn < 8:
                    continue
                cwr = yw_te[mk].mean() * 100.0
                cr = yr_te[mk]
                cpf = cr[cr > 0].sum() / max(-cr[cr <= 0].sum(), 1e-6)
                print(f"      ML P >= {int(thr*100)}% : n={cn:4d} | WR={cwr:5.1f}% | PF={cpf:4.2f} | Net={cr.sum():+6.1f}R")
            top5 = ", ".join(f"{k}({v*100:.0f}%)" for k, v in res["fi"].head(5).items())
            print(f"      Top Features: {top5}")
            bundle[side.lower()] = {k: res[k] for k in ("lgb", "xgb", "hgb", "cal", "weights")}

        joblib.dump(bundle, MODEL_DIR / f"meta_ensemble_{tf}.joblib")


if __name__ == "__main__":
    main()
