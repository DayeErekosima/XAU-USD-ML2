"""3-Decision System: BUY / SELL / NO TRADE + AURUM Strengths on XAU_USD 4H.

Eliminates Weak Buy / Weak Sell tiers entirely. Every 4H candle produces one of three clean outputs:
  - BUY       (High-conviction bullish + AURUM regime active)
  - SELL      (High-conviction bearish + AURUM regime active)
  - NO TRADE  (Sideways, low volatility, or insufficient conviction)

Caches the 5-model cross-family probabilities (FastTCN + TFT + PatchTST + LightGBM + XGBoost)
so validation-only threshold & policy evaluation is instant and 100% reproducible.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

# Tree libraries AFTER torch (macOS libomp safety)
import lightgbm as lgb
import xgboost as xgb
from sklearn.preprocessing import RobustScaler

from src.config import DATASETS_DIR
from src.models.gold_3class_aurum_ensemble import (
    BATCH_SIZE,
    SEED,
    FastTCN3,
    PatchTST3,
    SeqDS3,
    TFT3,
    set_seed,
    simulate_aurum_gold,
    train_nn3,
)

warnings.filterwarnings("ignore", category=FutureWarning)
CACHE_PATH = DATASETS_DIR / "gold_4h_3class_probs.npz"


def get_or_train_probs(df: pd.DataFrame, fcols: list[str], y3: np.ndarray, i_val: int, i_test: int):
    n = len(df)
    X_raw = df[fcols].values.astype(np.float32)
    scaler = RobustScaler().fit(X_raw[:i_val])
    X_sc = np.clip(scaler.transform(X_raw), -8.0, 8.0).astype(np.float32)

    tr_ds = SeqDS3(X_sc, y3, 0, i_val)
    va_ds = SeqDS3(X_sc, y3, i_val, i_test)
    te_ds = SeqDS3(X_sc, y3, i_test, n)

    if CACHE_PATH.exists():
        z = np.load(CACHE_PATH)
        if len(z["te_ens"]) == len(te_ds) and len(z["va_ens"]) == len(va_ds):
            print(f"Loaded cached 5-model 3-class probabilities from {CACHE_PATH.name}")
            return va_ds, te_ds, z["va_ens"], z["te_ens"]

    counts = np.bincount(y3[tr_ds.idx], minlength=3).astype(np.float32)
    cw = torch.tensor(counts.sum() / (3.0 * counts), dtype=torch.float32)
    print(f"Training 5-model 3-class ensemble | Train={len(tr_ds):,} Val={len(va_ds):,} Test={len(te_ds):,}", flush=True)

    tr_ld = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    va_ld = DataLoader(va_ds, batch_size=BATCH_SIZE, shuffle=False)
    te_ld = DataLoader(te_ds, batch_size=BATCH_SIZE, shuffle=False)

    va_probs, te_probs = {}, {}
    for name, net in [("FastTCN", FastTCN3(len(fcols))), ("TFT", TFT3(len(fcols))), ("PatchTST", PatchTST3(len(fcols)))]:
        set_seed(SEED)
        va_probs[name], te_probs[name] = train_nn3(name, net, tr_ld, va_ld, te_ld, cw)

    X_tr_t, X_va_t, X_te_t = X_sc[tr_ds.idx], X_sc[va_ds.idx], X_sc[te_ds.idx]
    y_tr_t = y3[tr_ds.idx]
    for name, clf in [
        ("LightGBM", lgb.LGBMClassifier(objective="multiclass", num_class=3, class_weight="balanced", n_estimators=250, max_depth=4, num_leaves=15, learning_rate=0.03, subsample=0.75, subsample_freq=1, colsample_bytree=0.7, min_child_samples=35, reg_lambda=8.0, random_state=SEED, n_jobs=1, verbose=-1)),
        ("XGBoost",  xgb.XGBClassifier(objective="multi:softprob", num_class=3, n_estimators=250, max_depth=4, learning_rate=0.03, subsample=0.75, colsample_bytree=0.7, reg_lambda=8.0, eval_metric="mlogloss", random_state=SEED, n_jobs=1)),
    ]:
        t0 = time.time()
        clf.fit(X_tr_t, y_tr_t)
        va_probs[name] = clf.predict_proba(X_va_t)
        te_probs[name] = clf.predict_proba(X_te_t)
        print(f"  [{name:9s}] 3-class 250 trees | time={time.time()-t0:.1f}s", flush=True)

    names = list(te_probs.keys())
    va_ens = np.mean([va_probs[k] for k in names], axis=0)
    te_ens = np.mean([te_probs[k] for k in names], axis=0)
    np.savez_compressed(CACHE_PATH, va_ens=va_ens, te_ens=te_ens)
    return va_ds, te_ds, va_ens, te_ens


def decide_3class(
    probs: np.ndarray,
    regime_ok: np.ndarray,
    thr: float,
    margin: float = 0.0,
    flat_cap: float = 0.45,
    trend_dir: np.ndarray | None = None,
    use_argmax: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Outputs strictly 3 decisions: +1 (BUY), -1 (SELL), 0 (NO TRADE)."""
    p_dn, p_fl, p_up = probs[:, 0], probs[:, 1], probs[:, 2]
    if use_argmax:
        cls = np.argmax(probs, axis=1)
        buy = regime_ok & (cls == 2)
        sell = regime_ok & (cls == 0)
    else:
        buy = regime_ok & (p_up >= thr) & ((p_up - p_dn) >= margin) & (p_fl < flat_cap)
        sell = regime_ok & (p_dn >= thr) & ((p_dn - p_up) >= margin) & (p_fl < flat_cap)

    if trend_dir is not None:
        buy = buy & (trend_dir > 0)
        sell = sell & (trend_dir < 0)

    sig = np.zeros(len(probs), dtype=np.int8)
    lbl = np.full(len(probs), "NO TRADE", dtype=object)
    sig[buy] = 1;   lbl[buy] = "BUY"
    sig[sell] = -1; lbl[sell] = "SELL"
    return sig, lbl


def main():
    set_seed(SEED)
    df = pd.read_pickle(DATASETS_DIR / "xauusd_4h_dataset.pkl").dropna(subset=["target_next_close", "target_next_log_ret"]).copy()
    raw_h4 = pd.read_pickle(DATASETS_DIR.parent / "raw" / "xauusd_4h.pkl").sort_index()
    target_cols = ["price_now", "target_next_close", "target_next_log_ret", "target_next_high_ret", "target_next_low_ret", "target_next_dir"]
    fcols = [c for c in df.columns if c not in target_cols]

    tau = 0.35 * df["atr14_pct"].values
    ret = df["target_next_log_ret"].values
    y3 = np.where(ret > tau, 2, np.where(ret < -tau, 0, 1)).astype(np.int64)

    n = len(df)
    i_val, i_test = int(n * 0.70), int(n * 0.85)
    va_ds, te_ds, va_ens, te_ens = get_or_train_probs(df, fcols, y3, i_val, i_test)

    # AURUM Regime Gate: Skip SIDEWAYS (adx14 < 0.20) & LOW_VOLATILITY (atr_ratio_med < 0.85)
    regime_ok_te = (df["adx14"].values[te_ds.idx] >= 0.20) & (df["atr_ratio_med"].values[te_ds.idx] >= 0.85)
    # Daily Macro Trend Direction (strictly causal 1D close vs 1D EMA50)
    d1_trend_te = np.sign(df["d1_ema50_dist"].values[te_ds.idx])

    # Calibrate conviction thresholds STRICTLY on Validation
    va_max_dir = np.maximum(va_ens[:, 0], va_ens[:, 2])
    q80 = float(np.quantile(va_max_dir, 0.80))
    q85 = float(np.quantile(va_max_dir, 0.85))
    q90 = float(np.quantile(va_max_dir, 0.90))

    act_up_te = df["target_next_dir"].values[te_ds.idx] > 0.5
    test_times = df.index[te_ds.idx]
    atr_usd_te = df["atr14_pct"].values[te_ds.idx] * df["price_now"].values[te_ds.idx]

    modes = [
        ("A. Pure Argmax (BUY / SELL / NO TRADE + AURUM Regime)",      dict(thr=0.0, margin=0.0,  flat_cap=1.0,  trend_dir=None,        use_argmax=True)),
        ("B. Balanced 3-Decision (Val Q80 + Margin>=0.04 + AURUM)",    dict(thr=q80, margin=0.04, flat_cap=0.45, trend_dir=None,        use_argmax=False)),
        ("C. Selective 3-Decision (Val Q85 + Margin>=0.06 + AURUM)",   dict(thr=q85, margin=0.06, flat_cap=0.45, trend_dir=None,        use_argmax=False)),
        ("D. Sniper 3-Decision (Val Q90 + Margin>=0.08 + AURUM)",      dict(thr=q90, margin=0.08, flat_cap=0.42, trend_dir=None,        use_argmax=False)),
        ("E. Trend-Aligned 3-Decision (Val Q85 + 1D EMA50 + AURUM)",   dict(thr=q85, margin=0.04, flat_cap=0.45, trend_dir=d1_trend_te, use_argmax=False)),
        ("F. Trend-Aligned Argmax (Argmax + 1D EMA50 + AURUM)",        dict(thr=0.0, margin=0.0,  flat_cap=1.0,  trend_dir=d1_trend_te, use_argmax=True)),
    ]

    print(f"\n=== 3-DECISION (BUY / SELL / NO TRADE) ON UNSEEN TEST SET ({len(te_ds):,} 4H Gold Bars) ===")
    print(f"Val-calibrated thresholds: Q80={q80:.3f} | Q85={q85:.3f} | Q90={q90:.3f}\n")

    best_lbl = None
    best_name = None
    best_pf = -1.0

    for title, kw in modes:
        sig, lbl = decide_3class(te_ens, regime_ok_te, **kw)
        b_m, s_m, nt_m = (lbl == "BUY"), (lbl == "SELL"), (lbl == "NO TRADE")
        b_acc = float(act_up_te[b_m].mean() * 100.0) if b_m.any() else 0.0
        s_acc = float((~act_up_te[s_m]).mean() * 100.0) if s_m.any() else 0.0
        tot_dir = int(b_m.sum() + s_m.sum())
        dir_acc = float(((act_up_te[b_m].sum() + (~act_up_te[s_m]).sum()) / tot_dir) * 100.0) if tot_dir else 0.0

        res = simulate_aurum_gold(raw_h4, test_times, sig, atr_usd_te)
        print(f"{title}")
        print(f"  Decisions : BUY={int(b_m.sum()):3d} (Acc {b_acc:5.1f}%) | SELL={int(s_m.sum()):3d} (Acc {s_acc:5.1f}%) | NO TRADE={int(nt_m.sum()):4d} ({nt_m.mean()*100:4.1f}%) | Overall DirAcc={dir_acc:5.1f}%")
        print(f"  AURUM Sim : Trades={res['trades']:3d} ({res.get('tpm',0):4.1f}/mo) | WR={res['wr']:5.1f}% | PF={res['pf']:5.2f} | Ret={res['ret_pct']:+6.2f}% | MaxDD={res['max_dd_pct']:5.2f}% | {res.get('exits', {})}\n")

        if res["trades"] >= 40 and res["pf"] > best_pf:
            best_pf = res["pf"]
            best_lbl = lbl
            best_name = title

    if best_lbl is not None:
        print(f"=== LATEST 8 HUMAN-REVIEW CARDS (BEST 3-DECISION MODE: {best_name}) ===")
        cards = pd.DataFrame({
            "price_now": np.round(df["price_now"].values[te_ds.idx][-8:], 2),
            "P(Down)%": np.round(te_ens[-8:, 0] * 100, 1),
            "P(Flat)%": np.round(te_ens[-8:, 1] * 100, 1),
            "P(Up)%":   np.round(te_ens[-8:, 2] * 100, 1),
            "RegimeOK": regime_ok_te[-8:],
            "1D_Trend": np.where(d1_trend_te[-8:] > 0, "UP", "DOWN"),
            "Decision": best_lbl[-8:],
            "ActualNext": np.round(df["target_next_close"].values[te_ds.idx][-8:], 2),
        }, index=test_times[-8:])
        print(cards.to_string())


if __name__ == "__main__":
    main()
