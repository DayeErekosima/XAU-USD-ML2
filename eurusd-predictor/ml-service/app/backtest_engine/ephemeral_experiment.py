"""Ephemeral Clean-Slate Experiment Runner for EUR/USD.

For every experiment instance:
  1. Deletes any existing ephemeral model directory (zero carryover / zero bias).
  2. Trains a brand-new TCN-GRU + Tabular instance from scratch strictly on data <= cutoff_date.
  3. Evaluates it strictly out-of-sample on the target test window (e.g. January 2025).
  4. Promotes to `models/acclaimed_backtest/` ONLY if validation accuracy beats the current benchmark
     by >= promote_margin_pct; otherwise deletes the ephemeral model directory cleanly.
"""

from __future__ import annotations

import json
import shutil
import time
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

from app.backtest_engine.event_engine import ExecutionConfig, RiskConfig, run_event_driven_backtest
from app.backtest_engine.model_registry import BACKTEST_DIR, MODELS_ROOT, ORIGINAL_DIR, sha256_file
from app.data.candles import load_candles
from app.data.fundamentals import load_fundamentals
from app.ml.macro_swing_engine import (
    MacroGateConfig,
    TcnGruMacroNet,
    load_macro_bundle,
    make_macro_sequences,
    predict_macro_prob,
    save_macro_bundle,
)
from app.ml.swing_features import build_core_eurusd_dataset

EPHEMERAL_DIR = MODELS_ROOT / "ephemeral_experiment"


def run_clean_slate_experiment(
    *,
    train_cutoff: str = "2024-12-31",
    test_start: str = "2025-01-01",
    test_end: str = "2025-01-31",
    seed: int = 101,
    promote_margin_pct: float = 2.0,
) -> dict[str, Any]:
    t0 = time.time()

    # 1. Delete any prior ephemeral experiment model (guaranteed clean slate)
    if EPHEMERAL_DIR.exists():
        shutil.rmtree(EPHEMERAL_DIR)
        print(f"[clean-slate] Deleted previous ephemeral model at {EPHEMERAL_DIR}", flush=True)

    orig_meta = json.loads((ORIGINAL_DIR / "manifest.json").read_text(encoding="utf-8"))
    cfg = MacroGateConfig(**orig_meta["config"])
    feat_names: list[str] = list(orig_meta["feature_names"])

    # Load current benchmark validation accuracy (if exists)
    curr_val_acc = 0.0
    if (BACKTEST_DIR / "manifest.json").exists():
        curr_meta = json.loads((BACKTEST_DIR / "manifest.json").read_text(encoding="utf-8"))
        curr_val_acc = float(curr_meta["metrics"].get("val_acc_tcn_gru_pct", 0.0))

    # 2. Load data & enforce hard pre-cutoff isolation
    df_1d_full, X_full = build_core_eurusd_dataset(load_candles("1d"), load_fundamentals())
    cutoff_ts = pd.Timestamp(train_cutoff, tz="UTC") + pd.Timedelta(hours=23, minutes=59, seconds=59)
    df_pre = df_1d_full.loc[df_1d_full.index <= cutoff_ts].copy()
    X_pre = X_full.loc[df_pre.index, feat_names].copy()

    h = cfg.horizon_days
    y_pre = pd.Series(np.where(df_pre["close"].shift(-h) > df_pre["close"], 1.0, 0.0), index=df_pre.index)
    y_pre.iloc[-h:] = np.nan

    valid = X_pre.notna().all(axis=1).to_numpy()
    raw = X_pre.to_numpy(dtype=np.float32)
    y_np = y_pre.to_numpy(dtype=np.float32)

    all_idx = np.array(
        [i for i in range(cfg.seq_len, len(df_pre)) if valid[i - cfg.seq_len + 1 : i + 1].all() and np.isfinite(y_np[i])],
        dtype=int,
    )
    sp = int(len(all_idx) * 0.85)
    tr_idx = all_idx[: max(300, sp - (h + 5))]
    va_idx = all_idx[sp:]

    sc = StandardScaler().fit(raw[tr_idx])
    scaled = np.clip(sc.transform(np.nan_to_num(raw, nan=0.0)), -5.0, 5.0).astype(np.float32)

    lr_clf = LogisticRegression(C=0.05, max_iter=500).fit(scaled[tr_idx], y_np[tr_idx].astype(int))
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=150, learning_rate=0.03, num_leaves=7, min_child_samples=80,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=2.0, reg_lambda=5.0,
        random_state=seed, n_jobs=1, verbose=-1,
    ).fit(X_pre.iloc[tr_idx], y_np[tr_idx].astype(int))

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    net = TcnGruMacroNet(len(feat_names), hidden=32, dropout=0.25)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=5e-3)
    bce = nn.BCEWithLogitsLoss()

    Xt = make_macro_sequences(scaled, tr_idx, cfg.seq_len)
    Xv = make_macro_sequences(scaled, va_idx, cfg.seq_len)
    best_l, best_st = 1e9, None
    for _ in range(12):
        net.train()
        perm = np.random.permutation(len(Xt))
        for s0 in range(0, len(Xt), 256):
            b = perm[s0 : s0 + 256]
            opt.zero_grad()
            bce(net(torch.from_numpy(Xt[b])), torch.from_numpy(y_np[tr_idx][b])).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(bce(net(torch.from_numpy(Xv)), torch.from_numpy(y_np[va_idx])).item())
            if vl < best_l:
                best_l = vl
                best_st = {k: v.detach().clone() for k, v in net.state_dict().items()}
    assert best_st is not None
    net.load_state_dict(best_st)
    net.eval()

    with torch.no_grad():
        p_va = 1.0 / (1.0 + np.exp(-np.clip(net(torch.from_numpy(Xv)).numpy(), -15.0, 15.0)))
    new_val_acc = float(((p_va >= 0.5) == (y_np[va_idx] == 1.0)).mean() * 100.0)

    metrics = {
        "version": f"ephemeral_seed{seed}",
        "cutoff_date": train_cutoff,
        "val_ll_tcn_gru": round(best_l, 4),
        "val_acc_tcn_gru_pct": round(new_val_acc, 2),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    ep_manifest = save_macro_bundle(
        EPHEMERAL_DIR, tcn_gru=net, scaler=sc, logistic=lr_clf, lgbm=lgb_clf,
        feature_names=feat_names, config=cfg, metrics=metrics,
    )
    ep_bundle = load_macro_bundle(ep_manifest)

    # 3. Evaluate strictly out-of-sample on [test_start, test_end] (e.g. January 2025)
    # 3a) Daily prediction accuracy on test window
    y_full = pd.Series(np.where(df_1d_full["close"].shift(-h) > df_1d_full["close"], 1.0, 0.0), index=df_1d_full.index)
    jan_mask = (df_1d_full.index >= pd.Timestamp(test_start, tz="UTC")) & (df_1d_full.index <= pd.Timestamp(test_end, tz="UTC") + pd.Timedelta(hours=23, minutes=59))
    jan_dates = df_1d_full.index[jan_mask]

    daily_preds = []
    for dt in jan_dates:
        X_slice = X_full.loc[:dt, feat_names]
        pr = predict_macro_prob(ep_bundle, X_slice)
        p_up = pr["p_tcn_gru"]
        yt = int(y_full.loc[dt])
        pred_up = 1 if p_up >= 0.5 else 0
        daily_preds.append({
            "date": dt.strftime("%Y-%m-%d"),
            "close": round(float(df_1d_full.loc[dt, "close"]), 5),
            "p_up_pct": round(p_up * 100.0, 1),
            "pred": "BULLISH" if pred_up == 1 else "BEARISH",
            "actual_20d": "UP" if yt == 1 else "DOWN",
            "correct": bool(pred_up == yt),
        })

    tp = sum(1 for r in daily_preds if r["pred"] == "BULLISH" and r["actual_20d"] == "UP")
    fp = sum(1 for r in daily_preds if r["pred"] == "BULLISH" and r["actual_20d"] == "DOWN")
    tn = sum(1 for r in daily_preds if r["pred"] == "BEARISH" and r["actual_20d"] == "DOWN")
    fn = sum(1 for r in daily_preds if r["pred"] == "BEARISH" and r["actual_20d"] == "UP")
    jan_acc = (tp + tn) / max(len(daily_preds), 1) * 100.0

    # 3b) Event-driven 4H trading simulation on January 2025 (temporarily load ephemeral bundle)
    # Monkey-swap loader cleanly via a local wrapper without touching models/acclaimed_backtest/
    import app.backtest_engine.event_engine as ee
    orig_loader = ee.load_model_instance
    ee.load_model_instance = lambda _id: ep_bundle  # type: ignore[assignment]
    try:
        # Extend end_date by 30 days ONLY for closing trades opened in January?
        # Keep strict Jan 1 -> Jan 31 test window as requested!
        sim_jan = run_event_driven_backtest(
            model_id="acclaimed_backtest",
            start_date=test_start,
            end_date=test_end,
            exec_cfg=ExecutionConfig(spread_pips=1.2, slippage_pips=0.3),
            risk_cfg=RiskConfig(initial_capital=10000.0, risk_pct_per_trade=1.0),
            include_full_frames=False,
        )
    finally:
        ee.load_model_instance = orig_loader

    # 4. Promote ONLY if pre-2025 validation accuracy beats current benchmark by >= promote_margin_pct;
    #    otherwise DELETE ephemeral model completely so zero bias persists!
    promoted = False
    if new_val_acc >= curr_val_acc + promote_margin_pct:
        promoted = True
        print(f"[clean-slate] NEW MODEL BEAT BENCHMARK ({new_val_acc:.2f}% vs {curr_val_acc:.2f}%, +{new_val_acc-curr_val_acc:.2f}%) — promoting!", flush=True)
        shutil.copy2(EPHEMERAL_DIR / "tcn_gru_macro.pt", BACKTEST_DIR / "tcn_gru_macro.pt")
        shutil.copy2(EPHEMERAL_DIR / "tabular_macro.pkl", BACKTEST_DIR / "tabular_macro.pkl")
        bmeta = json.loads((BACKTEST_DIR / "manifest.json").read_text(encoding="utf-8"))
        bmeta["metrics"]["val_acc_tcn_gru_pct"] = round(new_val_acc, 2)
        bmeta["metrics"]["val_ll_tcn_gru"] = round(best_l, 4)
        bmeta["sha256"]["tcn_gru_macro.pt"] = sha256_file(BACKTEST_DIR / "tcn_gru_macro.pt")
        bmeta["sha256"]["tabular_macro.pkl"] = sha256_file(BACKTEST_DIR / "tabular_macro.pkl")
        (BACKTEST_DIR / "manifest.json").write_text(json.dumps(bmeta, indent=2), encoding="utf-8")

    # Always delete the ephemeral directory after the experiment
    if EPHEMERAL_DIR.exists():
        shutil.rmtree(EPHEMERAL_DIR)
        print(f"[clean-slate] Deleted ephemeral model directory {EPHEMERAL_DIR} (promoted={promoted}).", flush=True)

    return {
        "promoted": promoted,
        "pre2025_val_acc_new": round(new_val_acc, 2),
        "pre2025_val_acc_prev": round(curr_val_acc, 2),
        "jan2025_days": len(daily_preds),
        "jan2025_pred_acc_pct": round(jan_acc, 1),
        "jan2025_confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "jan2025_daily_sample": daily_preds,
        "jan2025_trading": {
            "bars_4h": sim_jan["data_audit"]["bars"],
            "decisions": sim_jan["decisions_summary"],
            "profitability": sim_jan["analytics"]["profitability"],
            "risk": sim_jan["analytics"]["risk"],
            "trades": sim_jan["trades"],
            "final_equity": sim_jan["equity_curve"][-1]["equity"] if sim_jan["equity_curve"] else 10000.0,
            "final_unrealized_pnl": sim_jan["equity_curve"][-1]["unrealized_pnl"] if sim_jan["equity_curve"] else 0.0,
        },
    }


if __name__ == "__main__":
    res = run_clean_slate_experiment()
    print("\n=== CLEAN-SLATE JANUARY 2025 EXPERIMENT REPORT ===")
    print(f"Pre-2025 Val Acc: New={res['pre2025_val_acc_new']}% vs Current={res['pre2025_val_acc_prev']}% | Promoted={res['promoted']}")
    print(f"Jan 2025 Daily Prediction Acc: {res['jan2025_pred_acc_pct']}% ({res['jan2025_days']} days) | Confusion={res['jan2025_confusion']}")
    tr = res["jan2025_trading"]
    print(f"Jan 2025 Event-Driven Trading ({tr['bars_4h']} 4H bars): Decisions={tr['decisions']}")
    print(f"  Final Equity: ${tr['final_equity']:.2f} (Unrealized at Jan 31: ${tr['final_unrealized_pnl']:+.2f})")
    print(f"  Closed Trades: {len(tr['trades'])} | Profit: {tr['profitability']} | Risk: {tr['risk']}")
    for t in tr["trades"]:
        print(f"    Trade #{t['trade_id']}: {t['side']} {t['entry_date']} -> {t['exit_date']} @ {t['entry_price']} -> {t['exit_price']} | {t['pips']:+.1f}p | Net ${t['net_pnl_usd']:+.2f} ({t['exit_reason']})")
    print("\n  Jan 2025 Daily Predictions (First 10 & Last 5 days):")
    for r in res["jan2025_daily_sample"][:10] + res["jan2025_daily_sample"][-5:]:
        print(f"    {r['date']} | Close {r['close']:.5f} | p_up={r['p_up_pct']:5.1f}% ({r['pred']:7s}) | Actual 20D={r['actual_20d']:4s} | {'OK' if r['correct'] else 'MISS'}")
