"""Gold ML v2 Upgrades:
  1. Quarterly Walk-Forward Retraining (Rolling 18-Month Window) across 15m, 30m, 1H, 4H (OOS 2025-2026)
  2. Surgical A+ Setup Confidence Scorer trained EXCLUSIVELY on audited Gold rule setups (OOS 2024-2026 & 2025-2026)

Saves latest production-ready walk-forward models (trained on the most recent 18 months up to Dec 2026)
and the Surgical Setup Scorer to: NEXT_CANDLE_AI/models/gold_ml_v2/
"""
from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.gold_ml_v2.train_gold_ml_ensemble import DROP_COLS

warnings.filterwarnings("ignore")

ROOT = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR")
DATA_DIR = ROOT / "NEXT_CANDLE_AI" / "data" / "gold_ml_v2"
AUDIT_DIR = ROOT / "NEXT_CANDLE_AI" / "data" / "audit"
MODEL_DIR = ROOT / "NEXT_CANDLE_AI" / "models" / "gold_ml_v2"


def fit_fast_wf_model(X_tr: pd.DataFrame, y_tr: np.ndarray, seed: int = 42):
    m = lgb.LGBMClassifier(
        n_estimators=220,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=4,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_alpha=1.5,
        reg_lambda=6.0,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    m.fit(X_tr, y_tr)
    return m


def run_walkforward_4tfs() -> None:
    print("=====================================================================================================")
    print("  UPGRADE 1: QUARTERLY WALK-FORWARD RETRAINING (ROLLING 18-MONTH WINDOW | OOS 2025-2026)")
    print("=====================================================================================================")

    quarters = [
        ("2025-01-01", "2025-04-01"),
        ("2025-04-01", "2025-07-01"),
        ("2025-07-01", "2025-10-01"),
        ("2025-10-01", "2026-01-01"),
        ("2026-01-01", "2026-04-01"),
        ("2026-04-01", "2026-07-01"),
        ("2026-07-01", "2026-10-01"),
        ("2026-10-01", "2027-01-01"),
    ]

    for tf in ("4h", "1h", "30m", "15m"):
        df = pd.read_csv(DATA_DIR / f"gold_ml_{tf}.csv", parse_dates=["timestamp"]).set_index("timestamp").sort_index()
        fcols = [c for c in df.columns if c not in DROP_COLS]
        X = df[fcols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

        p_bull_all, y_bull_all = [], []
        p_bear_all, y_bear_all = [], []

        for q_start, q_end in quarters:
            t_start = pd.Timestamp(q_start, tz="UTC")
            t_end = pd.Timestamp(q_end, tz="UTC")
            tr_start = t_start - pd.DateOffset(months=18)

            m_tr = (df.index >= tr_start) & (df.index < t_start)
            m_te = (df.index >= t_start) & (df.index < t_end)
            if m_te.sum() == 0 or m_tr.sum() < 200:
                continue

            mb = fit_fast_wf_model(X[m_tr], df.loc[m_tr, "target_bull"].values, seed=42)
            ms = fit_fast_wf_model(X[m_tr], df.loc[m_tr, "target_bear"].values, seed=142)

            p_bull_all.append(mb.predict_proba(X[m_te])[:, 1])
            y_bull_all.append(df.loc[m_te, "target_bull"].values)
            p_bear_all.append(ms.predict_proba(X[m_te])[:, 1])
            y_bear_all.append(df.loc[m_te, "target_bear"].values)

        pb = np.concatenate(p_bull_all); yb = np.concatenate(y_bull_all)
        ps = np.concatenate(p_bear_all); ys = np.concatenate(y_bear_all)
        auc_b = roc_auc_score(yb, pb)
        auc_s = roc_auc_score(ys, ps)

        print(f"\n--- [{tf.upper()}] Rolling 18m Walk-Forward OOS (2025-2026, n={len(yb):,}) ---")
        print(f"    BUY  AUC={auc_b:.4f} | SELL AUC={auc_s:.4f}")
        for side_lbl, probs, ytrue in [("BUY ", pb, yb), ("SELL", ps, ys)]:
            for thr in (0.50, 0.55, 0.60):
                mk = probs >= thr
                n = int(mk.sum())
                if n < 10:
                    continue
                wr = ytrue[mk].mean() * 100.0
                wins = int(ytrue[mk].sum())
                pf = (wins * 1.25) / max(n - wins, 1)
                print(f"      {side_lbl} P >= {int(thr*100)}% : n={n:5d} | WR={wr:5.1f}% | Est PF={pf:4.2f}")

        # Save latest live 18-month model (up to latest bar!) for live inference
        latest_cut = df.index[-1] - pd.DateOffset(months=18)
        m_live = df.index >= latest_cut
        live_bull = fit_fast_wf_model(X[m_live], df.loc[m_live, "target_bull"].values, seed=42)
        live_bear = fit_fast_wf_model(X[m_live], df.loc[m_live, "target_bear"].values, seed=142)
        joblib.dump(
            {"timeframe": tf, "feature_cols": fcols, "bull": live_bull, "bear": live_bear, "trained_through": str(df.index[-1])},
            MODEL_DIR / f"wf18m_{tf}.joblib",
        )


def run_surgical_setup_scorer() -> None:
    print("\n=====================================================================================================")
    print("  UPGRADE 2: SURGICAL A+ SETUP CONFIDENCE SCORER (AUDITED GOLD SETUPS ONLY | WALK-FORWARD OOS)")
    print("=====================================================================================================")
    l = pd.read_csv(AUDIT_DIR / "2020_2026_losses_audit.csv")
    w = pd.read_csv(AUDIT_DIR / "2020_2026_wins_audit.csv")
    trades = pd.concat([l, w], ignore_index=True)
    trades = trades[trades["market"] == "XAU_USD"].copy()
    # Apply the live Late-NY Short Block so we score the exact live Gold system!
    trades = trades[~((trades["rule"] == "GOLD_SELL_4SIG") & (trades["hour_utc"] >= 17) & (trades["hour_utc"] <= 23))].copy()
    trades["entry_dt"] = pd.to_datetime(trades["entry_ts"], utc=True)
    trades = trades.sort_values("entry_dt").reset_index(drop=True)
    trades["win"] = (trades["r_result"] > 0).astype(int)

    # Join exact causal 1H features from gold_ml_1h.csv (bar immediately preceding entry!)
    f1h = pd.read_csv(DATA_DIR / "gold_ml_1h.csv", parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    keep_1h = [
        "atr_pct", "rng_atr", "body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_pos",
        "is_marubozu", "same_color_streak", "ret_1_atr", "ret_3_atr", "ret_6_atr",
        "ema20_dist_atr", "ema50_dist_atr", "ema200_dist_atr", "ema20_gt_50",
        "rsi_14", "rsi_slope_3", "bb_pos",
        "h4_dist_sup_atr", "h4_dist_res_atr", "h4_sup_score", "h4_res_score",
        "h1_dist_sup_atr", "h1_dist_res_atr", "htf_h4_ema_bull", "htf_h4_rsi14",
        "rule_bull_score", "rule_bear_score",
    ]
    idx_pos = np.clip(f1h.index.searchsorted(trades["entry_dt"]) - 1, 0, len(f1h) - 1)
    joined = f1h.iloc[idx_pos][keep_1h].reset_index(drop=True)

    # Add trade-specific causal features (side, rule one-hot, hour/session)
    joined["is_buy"] = (trades["side"] == "BUY").astype(int)
    joined["hour_sin"] = np.sin(2 * np.pi * trades["hour_utc"] / 24.0)
    joined["hour_cos"] = np.cos(2 * np.pi * trades["hour_utc"] / 24.0)
    joined["is_asia"] = (trades["session"] == "ASIA").astype(int)
    joined["is_ny_pm"] = (trades["session"] == "NY_PM").astype(int)
    # Opposing wick & aligned trend directly encoded
    joined["opp_wick"] = np.where(joined["is_buy"] == 1, joined["upper_wick_ratio"], joined["lower_wick_ratio"])
    joined["with_h4_trend"] = np.where(joined["is_buy"] == 1, joined["htf_h4_ema_bull"], 1 - joined["htf_h4_ema_bull"])
    joined["abs_streak"] = np.abs(joined["same_color_streak"])
    for rname in ["GOLD_SELL_4SIG", "GOLD_BUY_A_ENG", "GOLD_BUY_B_REJ", "GOLD_BUY_C_WICK", "GOLD_BUY_D_IHS"]:
        joined[f"rule_{rname}"] = (trades["rule"] == rname).astype(int)

    X = joined.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = trades["win"].values
    r_vals = trades["r_result"].values
    years = trades["year"].values

    # Expanding-window walk-forward OOS scoring for 2024, 2025, 2026 (zero look-ahead!)
    oos_probs = np.full(len(trades), np.nan)
    for test_yr in (2024, 2025, 2026):
        m_tr = years < test_yr
        m_te = years == test_yr
        if m_tr.sum() < 100 or m_te.sum() == 0:
            continue

        # Blend shallow LightGBM + L2 LogisticRegression (great on ~300-400 high-signal setups!)
        sc = StandardScaler()
        Xtr_s = sc.fit_transform(X[m_tr])
        Xte_s = sc.transform(X[m_te])
        lr = LogisticRegression(C=0.15, max_iter=500)
        lr.fit(Xtr_s, y[m_tr])
        p_lr = lr.predict_proba(Xte_s)[:, 1]

        m_lgb = lgb.LGBMClassifier(
            n_estimators=80, learning_rate=0.03, num_leaves=7, max_depth=3,
            min_child_samples=25, subsample=0.8, colsample_bytree=0.7,
            reg_alpha=2.0, reg_lambda=8.0, random_state=42, verbose=-1,
        )
        m_lgb.fit(X[m_tr], y[m_tr])
        p_lgb = m_lgb.predict_proba(X[m_te])[:, 1]

        oos_probs[m_te] = 0.55 * p_lr + 0.45 * p_lgb

    for span_lbl, mask_yr in [("2024-2026 (3Y OOS)", years >= 2024), ("2025-2026 (2Y OOS)", years >= 2025)]:
        valid = mask_yr & np.isfinite(oos_probs)
        p_v, y_v, r_v = oos_probs[valid], y[valid], r_vals[valid]
        auc = roc_auc_score(y_v, p_v)
        print(f"\n  >>> {span_lbl}: n={len(y_v)} | Base WR={y_v.mean()*100:.1f}% | Base Net={r_v.sum():+.1f}R | Scorer AUC={auc:.4f}")
        for tier_lbl, tmask in [
            ("A+ Tier  (ML Conf >= 70%)", p_v >= 0.70),
            ("A  Tier  (ML Conf 60-70%)", (p_v >= 0.60) & (p_v < 0.70)),
            ("B  Tier  (ML Conf <  60%)", p_v < 0.60),
            ("Skip Low (ML Conf >= 60%)", p_v >= 0.60),
        ]:
            n = int(tmask.sum())
            if n == 0:
                continue
            wr = y_v[tmask].mean() * 100.0
            rt = r_v[tmask]
            pf = rt[rt > 0].sum() / max(-rt[rt <= 0].sum(), 1e-6)
            print(f"      {tier_lbl:<26} : n={n:3d} | WR={wr:5.1f}% | PF={pf:4.2f} | Net={rt.sum():+6.1f}R")

    # Fit final production Surgical Setup Scorer on all 2020-2026 Gold setups & save
    sc_all = StandardScaler()
    X_s = sc_all.fit_transform(X)
    lr_all = LogisticRegression(C=0.15, max_iter=500).fit(X_s, y)
    lgb_all = lgb.LGBMClassifier(
        n_estimators=80, learning_rate=0.03, num_leaves=7, max_depth=3,
        min_child_samples=25, subsample=0.8, colsample_bytree=0.7,
        reg_alpha=2.0, reg_lambda=8.0, random_state=42, verbose=-1,
    ).fit(X, y)
    joblib.dump(
        {"feature_cols": list(X.columns), "scaler": sc_all, "lr": lr_all, "lgb": lgb_all},
        MODEL_DIR / "gold_surgical_setup_scorer.joblib",
    )
    print(f"\n  Saved production scorer -> {MODEL_DIR / 'gold_surgical_setup_scorer.joblib'}")


if __name__ == "__main__":
    run_walkforward_4tfs()
    run_surgical_setup_scorer()
