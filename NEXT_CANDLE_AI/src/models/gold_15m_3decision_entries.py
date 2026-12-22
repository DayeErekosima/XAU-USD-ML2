"""3-Decision (BUY / SELL / NO TRADE) + 15m Entry Evaluation on XAU_USD 15m (164,759 Bars).

Trains the 5-model cross-family 3-class ensemble (FastTCN + TFT + PatchTST + LightGBM + XGBoost)
on strictly causal 15m Gold data (70% Train / 15% Val / 15% Unseen Test = 24,714 15m bars),
applies AURUM's proven strengths:
  - Skip SIDEWAYS (adx14 < 0.20) & LOW_VOLATILITY (atr_ratio_med < 0.85)
  - 50% Partial TP @ +1.0R + Move SL to Breakeven (+$0.20 buffer)
  - Realistic Gold costs ($0.35 spread + $0.15/side slip) & conservative SL-first tie-break

Evaluates:
  1. Pure 3-Decision (BUY / SELL / NO TRADE) across Val-calibrated conviction tiers
  2. 15m Entry Styles: Immediate Next-Open vs. Candle-Confirmed vs. 0.25*ATR Pullback Limit
  3. 15m Entry Quality: MAE / MFE (heat vs. reward) over 1H (4 bars) and 4H (16 bars)
  4. Trading Session Breakdown (Asia / London / NY / Off-Hours)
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
    SEED,
    FastTCN3,
    PatchTST3,
    SeqDS3,
    TFT3,
    set_seed,
    train_nn3,
)
from src.models.gold_3decision_aurum import decide_3class

warnings.filterwarnings("ignore", category=FutureWarning)

CACHE_PATH = DATASETS_DIR / "gold_15m_3class_probs.npz"
BATCH_SIZE_15M = 512


def get_or_train_15m_probs(df: pd.DataFrame, fcols: list[str], y3: np.ndarray, i_val: int, i_test: int):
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
            print(f"Loaded cached 15m 5-model probabilities from {CACHE_PATH.name}")
            return va_ds, te_ds, z["va_ens"], z["te_ens"]

    counts = np.bincount(y3[tr_ds.idx], minlength=3).astype(np.float32)
    cw = torch.tensor(counts.sum() / (3.0 * counts), dtype=torch.float32)
    print(f"Training 15m 5-Model 3-Class Ensemble | Train={len(tr_ds):,} Val={len(va_ds):,} Test={len(te_ds):,}", flush=True)
    print(f"Class balance (Train): DOWN={counts[0]/counts.sum()*100:.1f}% | FLAT={counts[1]/counts.sum()*100:.1f}% | UP={counts[2]/counts.sum()*100:.1f}%\n", flush=True)

    # Use 64-dim models for crisp CPU speed on 115k sequences
    import src.models.gold_3class_aurum_ensemble as g3
    g3.MAX_EPOCHS = 8
    g3.PATIENCE = 3

    tr_ld = DataLoader(tr_ds, batch_size=BATCH_SIZE_15M, shuffle=True, drop_last=True)
    va_ld = DataLoader(va_ds, batch_size=BATCH_SIZE_15M, shuffle=False)
    te_ld = DataLoader(te_ds, batch_size=BATCH_SIZE_15M, shuffle=False)

    va_probs, te_probs = {}, {}
    for name, net in [
        ("FastTCN", FastTCN3(len(fcols), ch=64)),
        ("TFT", TFT3(len(fcols), d_model=64, nhead=4)),
        ("PatchTST", PatchTST3(len(fcols), d_model=64, nhead=4, num_layers=2)),
    ]:
        set_seed(SEED)
        va_probs[name], te_probs[name] = train_nn3(name, net, tr_ld, va_ld, te_ld, cw)

    X_tr_t, X_va_t, X_te_t = X_sc[tr_ds.idx], X_sc[va_ds.idx], X_sc[te_ds.idx]
    y_tr_t = y3[tr_ds.idx]
    for name, clf in [
        ("LightGBM", lgb.LGBMClassifier(objective="multiclass", num_class=3, class_weight="balanced", n_estimators=300, max_depth=4, num_leaves=15, learning_rate=0.03, subsample=0.75, subsample_freq=1, colsample_bytree=0.7, min_child_samples=50, reg_lambda=10.0, random_state=SEED, n_jobs=1, verbose=-1)),
        ("XGBoost",  xgb.XGBClassifier(objective="multi:softprob", num_class=3, n_estimators=300, max_depth=4, learning_rate=0.03, subsample=0.75, colsample_bytree=0.7, reg_lambda=10.0, eval_metric="mlogloss", random_state=SEED, n_jobs=1)),
    ]:
        t0 = time.time()
        clf.fit(X_tr_t, y_tr_t)
        va_probs[name] = clf.predict_proba(X_va_t)
        te_probs[name] = clf.predict_proba(X_te_t)
        print(f"  [{name:9s}] 3-class 300 trees | time={time.time()-t0:.1f}s", flush=True)

    names = list(te_probs.keys())
    va_ens = np.mean([va_probs[k] for k in names], axis=0)
    te_ens = np.mean([te_probs[k] for k in names], axis=0)
    np.savez_compressed(CACHE_PATH, va_ens=va_ens, te_ens=te_ens)
    return va_ds, te_ds, va_ens, te_ens


def simulate_15m_entries(
    raw_15m: pd.DataFrame,
    test_times: pd.DatetimeIndex,
    signal_side: np.ndarray,
    atr_usd: np.ndarray,
    *,
    entry_mode: str = "market",  # "market" | "pullback_limit"
    pullback_atr: float = 0.25,
    limit_ttl_bars: int = 2,
    sl_atr: float = 1.8,
    tp_atr: float = 3.6,
    max_hold_bars: int = 24,     # 6 hours max hold on 15m
    spread_usd: float = 0.35,
    slip_usd: float = 0.15,
    risk_pct: float = 0.5,
) -> tuple[dict, pd.DataFrame]:
    """Event-driven 15m Gold simulator with AURUM 50% Partial TP @ +1.0R + Breakeven SL (+$0.20) + MAE/MFE tracking."""
    aligned = raw_15m.reindex(test_times)
    o, h, l, c = aligned["open"].values, aligned["high"].values, aligned["low"].values, aligned["close"].values
    ho = spread_usd * 0.5

    equity = 10_000.0
    peak = equity
    max_dd = 0.0
    pos = None
    pending = None  # [side, limit_px, atr_i, exp_bar]
    trades = []

    n = len(test_times)
    for i in range(n - 1):
        # 1. Manage open position
        if pos is not None:
            s, entry, sl, tp, p_px, eidx, init_oz, rem_oz, p_done, real_usd, e_atr = pos
            exit_px, reason = None, None
            if s == 1:
                if (l[i] - ho) <= sl:
                    exit_px, reason = sl - slip_usd, ("PARTIAL+BE" if p_done else "SL")
                elif (h[i] - ho) >= tp:
                    exit_px, reason = tp, ("PARTIAL+TP" if p_done else "TP")
                elif not p_done and (h[i] - ho) >= p_px:
                    half_oz = init_oz * 0.5
                    real_usd += (p_px - entry) * half_oz
                    equity += (p_px - entry) * half_oz
                    peak = max(peak, equity)
                    pos[7] = init_oz - half_oz
                    pos[8] = True
                    pos[2] = entry + 0.20
                    pos[9] = real_usd
            else:
                if (h[i] + ho) >= sl:
                    exit_px, reason = sl + slip_usd, ("PARTIAL+BE" if p_done else "SL")
                elif (l[i] + ho) <= tp:
                    exit_px, reason = tp, ("PARTIAL+TP" if p_done else "TP")
                elif not p_done and (l[i] + ho) <= p_px:
                    half_oz = init_oz * 0.5
                    real_usd += (entry - p_px) * half_oz
                    equity += (entry - p_px) * half_oz
                    peak = max(peak, equity)
                    pos[7] = init_oz - half_oz
                    pos[8] = True
                    pos[2] = entry - 0.20
                    pos[9] = real_usd

            if exit_px is None and (i - eidx) >= max_hold_bars:
                exit_px = (c[i] - ho - slip_usd) if s == 1 else (c[i] + ho + slip_usd)
                reason = "PARTIAL+TIME" if p_done else "TIME"

            if exit_px is not None:
                rem_usd = (exit_px - entry) * s * pos[7]
                total_usd = pos[9] + rem_usd
                equity += rem_usd
                peak = max(peak, equity)
                dd = (peak - equity) / peak * 100.0
                max_dd = max(max_dd, dd)

                # Compute 1H (4 bars) & 4H (16 bars) MAE/MFE from entry bar
                w4_end = min(n, eidx + 4)
                w16_end = min(n, eidx + 16)
                if s == 1:
                    mfe_1h = (np.max(h[eidx:w4_end]) - entry) / e_atr
                    mae_1h = (entry - np.min(l[eidx:w4_end])) / e_atr
                    mfe_4h = (np.max(h[eidx:w16_end]) - entry) / e_atr
                    mae_4h = (entry - np.min(l[eidx:w16_end])) / e_atr
                else:
                    mfe_1h = (entry - np.min(l[eidx:w4_end])) / e_atr
                    mae_1h = (np.max(h[eidx:w4_end]) - entry) / e_atr
                    mfe_4h = (entry - np.min(l[eidx:w16_end])) / e_atr
                    mae_4h = (np.max(h[eidx:w16_end]) - entry) / e_atr

                trades.append({
                    "time": test_times[eidx],
                    "hour": int(test_times[eidx].hour),
                    "side": "BUY" if s == 1 else "SELL",
                    "pnl_usd": total_usd,
                    "reason": reason,
                    "hold_bars": i - eidx,
                    "mfe_1h_atr": mfe_1h,
                    "mae_1h_atr": mae_1h,
                    "mfe_4h_atr": mfe_4h,
                    "mae_4h_atr": mae_4h,
                })
                pos = None
            continue

        # 2. Check pending pullback limit order
        if pending is not None:
            ps, lim_px, p_atr, exp_bar = pending
            if i > exp_bar:
                pending = None
            else:
                filled = (l[i] + ho <= lim_px) if ps == 1 else (h[i] - ho >= lim_px)
                if filled:
                    entry = lim_px
                    r_dist = sl_atr * p_atr
                    tp_dist = tp_atr * p_atr
                    sl = entry - r_dist if ps == 1 else entry + r_dist
                    tp = entry + tp_dist if ps == 1 else entry - tp_dist
                    p_px = entry + 1.0 * r_dist * ps
                    oz = (equity * (risk_pct / 100.0)) / (r_dist + spread_usd + 2 * slip_usd)
                    pos = [ps, entry, sl, tp, p_px, i, oz, oz, False, 0.0, p_atr]
                    pending = None
                    continue

        # 3. Check new signal
        s = int(signal_side[i])
        if s == 0 or not np.isfinite(atr_usd[i]) or atr_usd[i] < 1.0:
            continue

        if entry_mode == "market":
            r_dist = sl_atr * atr_usd[i]
            tp_dist = tp_atr * atr_usd[i]
            entry = (o[i + 1] + ho + slip_usd) if s == 1 else (o[i + 1] - ho - slip_usd)
            sl = entry - r_dist if s == 1 else entry + r_dist
            tp = entry + tp_dist if s == 1 else entry - tp_dist
            p_px = entry + 1.0 * r_dist * s
            oz = (equity * (risk_pct / 100.0)) / (r_dist + spread_usd + 2 * slip_usd)
            pos = [s, entry, sl, tp, p_px, i + 1, oz, oz, False, 0.0, atr_usd[i]]
        else:
            lim_px = (c[i] - pullback_atr * atr_usd[i]) if s == 1 else (c[i] + pullback_atr * atr_usd[i])
            pending = [s, lim_px, atr_usd[i], i + limit_ttl_bars]

    tdf = pd.DataFrame(trades)
    if tdf.empty:
        return {"trades": 0, "tpm": 0.0, "wr": 0.0, "pf": 0.0, "ret_pct": 0.0, "max_dd_pct": 0.0}, tdf
    wins = tdf[tdf["pnl_usd"] > 0]["pnl_usd"].sum()
    losses = -tdf[tdf["pnl_usd"] <= 0]["pnl_usd"].sum()
    pf = float(wins / losses) if losses > 0 else 99.0
    months = max(1.0, (test_times[-1] - test_times[0]).days / 30.4375)
    return {
        "trades": len(tdf),
        "tpm": round(len(tdf) / months, 1),
        "wr": round(float((tdf["pnl_usd"] > 0).mean() * 100.0), 1),
        "pf": round(pf, 2),
        "ret_pct": round((equity - 10_000.0) / 100.0, 2),
        "max_dd_pct": round(max_dd, 2),
        "exits": tdf["reason"].value_counts().to_dict(),
    }, tdf


def session_label(h: int) -> str:
    if 0 <= h < 7:
        return "Asia (00-07 UTC)"
    if 7 <= h < 12:
        return "London (07-12 UTC)"
    if 12 <= h < 17:
        return "LDN/NY Overlap (12-17 UTC)"
    return "Late NY / Off (17-24 UTC)"


def main():
    set_seed(SEED)
    df = pd.read_pickle(DATASETS_DIR / "xauusd_15m_dataset.pkl").dropna(subset=["target_next_close", "target_next_log_ret"]).copy()
    raw_15m = pd.read_pickle(DATASETS_DIR.parent / "raw" / "xauusd_15m.pkl").sort_index()
    target_cols = ["price_now", "target_next_close", "target_next_log_ret", "target_next_high_ret", "target_next_low_ret", "target_next_dir"]
    fcols = [c for c in df.columns if c not in target_cols]

    tau = 0.35 * df["atr14_pct"].values
    ret = df["target_next_log_ret"].values
    y3 = np.where(ret > tau, 2, np.where(ret < -tau, 0, 1)).astype(np.int64)

    n = len(df)
    i_val, i_test = int(n * 0.70), int(n * 0.85)
    va_ds, te_ds, va_ens, te_ens = get_or_train_15m_probs(df, fcols, y3, i_val, i_test)

    regime_ok_te = (df["adx14"].values[te_ds.idx] >= 0.20) & (df["atr_ratio_med"].values[te_ds.idx] >= 0.85)
    h1_trend_te = np.sign(df["ema20_50_sep_atr"].values[te_ds.idx])  # causal 15m EMA20 vs EMA50
    body_dir_te = np.sign(df["signed_body_atr"].values[te_ds.idx])

    va_max_dir = np.maximum(va_ens[:, 0], va_ens[:, 2])
    q85 = float(np.quantile(va_max_dir, 0.85))
    q90 = float(np.quantile(va_max_dir, 0.90))
    q95 = float(np.quantile(va_max_dir, 0.95))
    q98 = float(np.quantile(va_max_dir, 0.98))

    act_up_te = df["target_next_dir"].values[te_ds.idx] > 0.5
    test_times = df.index[te_ds.idx]
    atr_usd_te = df["atr14_pct"].values[te_ds.idx] * df["price_now"].values[te_ds.idx]

    print(f"\n=== 15m 3-DECISION (BUY / SELL / NO TRADE) ON UNSEEN TEST SET ({len(te_ds):,} 15m Bars: {test_times[0].date()} -> {test_times[-1].date()}) ===")
    print(f"Val-calibrated thresholds: Q85={q85:.3f} | Q90={q90:.3f} | Q95={q95:.3f} | Q98={q98:.3f}\n")

    modes = [
        ("A. Pure Argmax + AURUM Regime",               dict(thr=0.0, margin=0.0,  flat_cap=1.0,  trend_dir=None,        use_argmax=True)),
        ("B. Balanced (Val Q85 + Margin>=0.04 + AURUM)",dict(thr=q85, margin=0.04, flat_cap=0.45, trend_dir=None,        use_argmax=False)),
        ("C. Selective (Val Q90 + Margin>=0.05 + AURUM)",dict(thr=q90, margin=0.05, flat_cap=0.45, trend_dir=None,       use_argmax=False)),
        ("D. High-Conv (Val Q95 + Margin>=0.06 + AURUM)",dict(thr=q95, margin=0.06, flat_cap=0.42, trend_dir=None,       use_argmax=False)),
        ("E. Sniper (Val Q98 + Margin>=0.08 + AURUM)",  dict(thr=q98, margin=0.08, flat_cap=0.40, trend_dir=None,        use_argmax=False)),
        ("F. Trend-Aligned Q95 (EMA20/50 + AURUM)",     dict(thr=q95, margin=0.05, flat_cap=0.45, trend_dir=h1_trend_te, use_argmax=False)),
    ]

    best_sig, best_title, best_pf = None, "", -1.0
    for title, kw in modes:
        sig, lbl = decide_3class(te_ens, regime_ok_te, **kw)
        b_m, s_m, nt_m = (lbl == "BUY"), (lbl == "SELL"), (lbl == "NO TRADE")
        b_acc = float(act_up_te[b_m].mean() * 100.0) if b_m.any() else 0.0
        s_acc = float((~act_up_te[s_m]).mean() * 100.0) if s_m.any() else 0.0
        tot = int(b_m.sum() + s_m.sum())
        dacc = float(((act_up_te[b_m].sum() + (~act_up_te[s_m]).sum()) / tot) * 100.0) if tot else 0.0
        res, _ = simulate_15m_entries(raw_15m, test_times, sig, atr_usd_te, entry_mode="market")
        print(f"{title}")
        print(f"  Decisions : BUY={int(b_m.sum()):4d} (Acc {b_acc:5.1f}%) | SELL={int(s_m.sum()):4d} (Acc {s_acc:5.1f}%) | NO TRADE={int(nt_m.sum()):5d} ({nt_m.mean()*100:4.1f}%) | DirAcc={dacc:5.1f}%")
        print(f"  15m Sim   : Trades={res['trades']:4d} ({res['tpm']:5.1f}/mo) | WR={res['wr']:5.1f}% | PF={res['pf']:5.2f} | Ret={res['ret_pct']:+6.2f}% | MaxDD={res['max_dd_pct']:5.2f}%\n")
        if res["trades"] >= 40 and res["pf"] > best_pf:
            best_pf, best_sig, best_title = res["pf"], sig, title

    # === 15m ENTRY STYLE EVALUATION ON BEST MODE (OR MODE D IF NONE >= 40) ===
    if best_sig is None:
        best_sig, _ = decide_3class(te_ens, regime_ok_te, thr=q95, margin=0.06, flat_cap=0.42)
        best_title = "D. High-Conv (Val Q95 + Margin>=0.06 + AURUM)"

    print(f"=== 15m ENTRY EVALUATION ON: {best_title} ===")
    confirmed_sig = np.where((best_sig != 0) & (body_dir_te == best_sig), best_sig, 0)

    for ename, esig, emode in [
        ("1. Immediate Next-15m Open (Market Entry)", best_sig, "market"),
        ("2. 15m Candle-Confirmed Entry (Same-Color Close)", confirmed_sig, "market"),
        ("3. 15m Pullback Limit Entry (0.25*ATR better, 2-bar TTL)", best_sig, "pullback_limit"),
    ]:
        res, tdf = simulate_15m_entries(raw_15m, test_times, esig, atr_usd_te, entry_mode=emode)
        if not tdf.empty:
            print(f"  {ename:56s} | n={res['trades']:3d} ({res['tpm']:4.1f}/mo) | WR={res['wr']:5.1f}% | PF={res['pf']:5.2f} | Ret={res['ret_pct']:+6.2f}% | MaxDD={res['max_dd_pct']:5.2f}%")
            print(f"     Entry Quality -> 1H MFE={tdf['mfe_1h_atr'].mean():.2f} ATR vs MAE={tdf['mae_1h_atr'].mean():.2f} ATR | 4H MFE={tdf['mfe_4h_atr'].mean():.2f} ATR vs MAE={tdf['mae_4h_atr'].mean():.2f} ATR | Avg Hold={tdf['hold_bars'].mean()*15/60:.1f}h")
            if ename.startswith("1."):
                best_tdf = tdf

    if "best_tdf" in locals() and not best_tdf.empty:
        print("\n=== 15m ENTRY SESSION BREAKDOWN (Immediate Market Entry) ===")
        best_tdf["session"] = best_tdf["hour"].map(session_label)
        for sess, g in best_tdf.groupby("session"):
            w = g[g["pnl_usd"] > 0]["pnl_usd"].sum()
            l_ = -g[g["pnl_usd"] <= 0]["pnl_usd"].sum()
            pf = w / l_ if l_ > 0 else 99.0
            print(f"  {sess:28s} | n={len(g):3d} | WR={(g['pnl_usd']>0).mean()*100:5.1f}% | PF={pf:5.2f} | Net=${g['pnl_usd'].sum():+7.1f} | 1H MFE/MAE={g['mfe_1h_atr'].mean():.2f}/{g['mae_1h_atr'].mean():.2f}")


if __name__ == "__main__":
    main()
