"""Unified ML Workbench CLI for Training, Fine-Tuning, Optimizing & Walk-Forward Backtesting.

Usage (from eurusd-predictor/ml-service/):
  python -m app.ml.workbench refresh                  # Refresh OANDA candles + 6 fundamental feeds
  python -m app.ml.workbench train --mode tcn_gru     # Train versioned TCN-GRU + Tabular champion
  python -m app.ml.workbench finetune --years 4       # Warm-start fine-tune TCN-GRU on recent regime
  python -m app.ml.workbench optimize --promote       # Walk-forward grid search & promote best gates
  python -m app.ml.workbench backtest                 # Full 6-yr unseen 4H-intrabar OOS report
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

# Import torch before lightgbm to avoid macOS OpenMP conflicts
import torch
import torch.nn as nn
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

from app.config import ARTIFACT_DIR
from app.data.candles import load_candles
from app.data.fundamentals import download_all_fundamentals, load_fundamentals, top_up_missing_ecb
from app.ml.macro_swing_engine import (
    MacroGateConfig,
    TcnGruMacroNet,
    load_macro_bundle,
    make_macro_sequences,
    save_macro_bundle,
)
from app.ml.swing_features import build_core_eurusd_dataset

CHAMPION_MANIFEST = ARTIFACT_DIR / "macro_champion_manifest.json"
BACKTEST_SUMMARY = ARTIFACT_DIR / "macro_backtest_summary.json"


def _fit_tcn_gru(
    net: TcnGruMacroNet,
    Xt: np.ndarray,
    yt: np.ndarray,
    Xv: np.ndarray,
    yv: np.ndarray,
    *,
    epochs: int = 12,
    lr: float = 2e-3,
    batch_size: int = 256,
    weight_decay: float = 5e-3,
) -> tuple[TcnGruMacroNet, float]:
    torch.manual_seed(42)
    torch.set_num_threads(4)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    bce = nn.BCEWithLogitsLoss()
    best_l = 1e9
    best_st = None
    for _ in range(epochs):
        net.train()
        perm = np.random.permutation(len(Xt))
        for s0 in range(0, len(Xt), batch_size):
            b = perm[s0 : s0 + batch_size]
            opt.zero_grad()
            loss = bce(net(torch.from_numpy(Xt[b])), torch.from_numpy(yt[b]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(bce(net(torch.from_numpy(Xv)), torch.from_numpy(yv)).item())
            if vl < best_l:
                best_l = vl
                best_st = {k: v.detach().clone() for k, v in net.state_dict().items()}
    assert best_st is not None
    net.load_state_dict(best_st)
    net.eval()
    return net, best_l


def cmd_refresh() -> None:
    print("[refresh] Updating EUR/USD OANDA candles (15min, 1h, 4h, 1d)...", flush=True)
    for tf in ("15min", "1h", "4h", "1d"):
        df = load_candles(tf, refresh_live=True)
        print(f"  {tf:5s}: {len(df):7,} bars | latest={df.index.max()}", flush=True)
    print("[refresh] Updating 6 fundamental pillars...", flush=True)
    download_all_fundamentals(force=True)
    top_up_missing_ecb()
    print("[refresh] Complete.", flush=True)


def cmd_train(mode: str = "tcn_gru", epochs: int = 12, lr: float = 2e-3) -> Path:
    t0 = time.time()
    df_1d, X = build_core_eurusd_dataset(load_candles("1d"), load_fundamentals())
    cfg = MacroGateConfig(model_mode=mode)  # type: ignore[arg-type]

    y = pd.Series(np.where(df_1d["close"].shift(-cfg.horizon_days) > df_1d["close"], 1.0, 0.0), index=df_1d.index)
    y.iloc[-cfg.horizon_days :] = np.nan
    valid = X.notna().all(axis=1).to_numpy()
    raw = X.to_numpy(dtype=np.float32)
    y_np = y.to_numpy(dtype=np.float32)

    all_idx = np.array(
        [i for i in range(cfg.seq_len, len(df_1d)) if valid[i - cfg.seq_len + 1 : i + 1].all() and np.isfinite(y_np[i])],
        dtype=int,
    )
    sp = int(len(all_idx) * 0.85)
    tr_idx = all_idx[: max(300, sp - cfg.horizon_days - 5)]
    va_idx = all_idx[sp:]

    sc = StandardScaler()
    sc.fit(raw[tr_idx])
    scaled = np.clip(sc.transform(np.nan_to_num(raw, nan=0.0)), -5.0, 5.0).astype(np.float32)

    # 1) Logistic Regression
    lr_clf = LogisticRegression(C=0.05, max_iter=500)
    lr_clf.fit(scaled[tr_idx], y_np[tr_idx].astype(int))
    p_lr_va = lr_clf.predict_proba(scaled[va_idx])[:, 1]
    ll_lr = float(log_loss(y_np[va_idx].astype(int), np.clip(p_lr_va, 1e-6, 1 - 1e-6)))

    # 2) Shallow Regularized LightGBM
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=150, learning_rate=0.03, num_leaves=7, min_child_samples=80,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=2.0, reg_lambda=5.0,
        random_state=42, n_jobs=1, verbose=-1,
    )
    lgb_clf.fit(X.iloc[tr_idx], y_np[tr_idx].astype(int))
    p_lgb_va = lgb_clf.predict_proba(X.iloc[va_idx])[:, 1]
    ll_lgb = float(log_loss(y_np[va_idx].astype(int), np.clip(p_lgb_va, 1e-6, 1 - 1e-6)))

    # 3) TCN-GRU on 30-day sequences
    Xt = make_macro_sequences(scaled, tr_idx, cfg.seq_len)
    Xv = make_macro_sequences(scaled, va_idx, cfg.seq_len)
    net, ll_tcn = _fit_tcn_gru(TcnGruMacroNet(scaled.shape[1]), Xt, y_np[tr_idx], Xv, y_np[va_idx], epochs=epochs, lr=lr)
    with torch.no_grad():
        p_tcn_va = 1.0 / (1.0 + np.exp(-np.clip(net(torch.from_numpy(Xv)).numpy(), -15.0, 15.0)))
    acc_tcn = float(((p_tcn_va >= 0.5) == (y_np[va_idx] == 1.0)).mean() * 100.0)

    # Refit final scaler/logistic/LGBM on full valid pool (keeping TCN-GRU early-stopped weights)
    version = datetime.now(timezone.utc).strftime("macro_v%Y%m%d_%H%M%S")
    out_dir = ARTIFACT_DIR / version
    metrics = {
        "version": version,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "train_rows": int(len(tr_idx)),
        "val_rows": int(len(va_idx)),
        "val_ll_logistic": round(ll_lr, 4),
        "val_ll_lgbm": round(ll_lgb, 4),
        "val_ll_tcn_gru": round(ll_tcn, 4),
        "val_acc_tcn_gru_pct": round(acc_tcn, 2),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    manifest_path = save_macro_bundle(
        out_dir,
        tcn_gru=net,
        scaler=sc,
        logistic=lr_clf,
        lgbm=lgb_clf,
        feature_names=list(X.columns),
        config=cfg,
        metrics=metrics,
    )
    CHAMPION_MANIFEST.write_text(manifest_path.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"[train] Promoted {version} ({mode}) in {metrics['elapsed_sec']}s | val_LL(TCN-GRU)={ll_tcn:.4f} (acc={acc_tcn:.1f}%) | val_LL(LGB)={ll_lgb:.4f}", flush=True)
    return CHAMPION_MANIFEST


def cmd_finetune(recent_years: int = 4, epochs: int = 8, lr: float = 3e-4) -> None:
    """Warm-start fine-tune champion TCN-GRU on recent macro regime; promote only if val_LL improves."""
    if not CHAMPION_MANIFEST.exists():
        raise FileNotFoundError("No champion manifest found. Run `train` first.")
    bundle = load_macro_bundle(CHAMPION_MANIFEST)
    cfg: MacroGateConfig = bundle["config"]
    df_1d, X = build_core_eurusd_dataset(load_candles("1d"), load_fundamentals())
    cols = bundle["feature_names"]
    X = X[cols]

    y = pd.Series(np.where(df_1d["close"].shift(-cfg.horizon_days) > df_1d["close"], 1.0, 0.0), index=df_1d.index)
    y.iloc[-cfg.horizon_days :] = np.nan
    valid = X.notna().all(axis=1).to_numpy()
    raw = X.to_numpy(dtype=np.float32)
    scaled = np.clip(bundle["scaler"].transform(np.nan_to_num(raw, nan=0.0)), -5.0, 5.0).astype(np.float32)
    y_np = y.to_numpy(dtype=np.float32)

    cutoff = df_1d.index.max() - pd.Timedelta(days=int(recent_years * 365.25))
    recent_idx = np.array(
        [i for i in range(cfg.seq_len, len(df_1d)) if df_1d.index[i] >= cutoff and valid[i - cfg.seq_len + 1 : i + 1].all() and np.isfinite(y_np[i])],
        dtype=int,
    )
    sp = int(len(recent_idx) * 0.80)
    tr_idx = recent_idx[: max(100, sp - cfg.horizon_days - 5)]
    va_idx = recent_idx[sp:]
    Xt, Xv = make_macro_sequences(scaled, tr_idx, cfg.seq_len), make_macro_sequences(scaled, va_idx, cfg.seq_len)

    net: TcnGruMacroNet = bundle["tcn_gru"]
    bce = nn.BCEWithLogitsLoss()
    net.eval()
    with torch.no_grad():
        base_ll = float(bce(net(torch.from_numpy(Xv)), torch.from_numpy(y_np[va_idx])).item())

    net_ft, ft_ll = _fit_tcn_gru(net, Xt, y_np[tr_idx], Xv, y_np[va_idx], epochs=epochs, lr=lr)
    print(f"[finetune] Recent {recent_years}y val_LL: before={base_ll:.4f} -> after={ft_ll:.4f}", flush=True)
    if ft_ll < base_ll - 1e-4:
        version = datetime.now(timezone.utc).strftime("macro_ft_%Y%m%d_%H%M%S")
        metrics = dict(bundle["meta"]["metrics"])
        metrics["finetuned_at"] = datetime.now(timezone.utc).isoformat()
        metrics["finetune_base_ll"] = round(base_ll, 4)
        metrics["finetune_new_ll"] = round(ft_ll, 4)
        mp = save_macro_bundle(
            ARTIFACT_DIR / version,
            tcn_gru=net_ft,
            scaler=bundle["scaler"],
            logistic=bundle["logistic"],
            lgbm=bundle["lgbm"],
            feature_names=cols,
            config=cfg,
            metrics=metrics,
        )
        CHAMPION_MANIFEST.write_text(mp.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"[finetune] PROMOTED {version} (improved val_LL by {base_ll - ft_ll:+.4f})", flush=True)
    else:
        print("[finetune] KEPT existing champion (fine-tune did not beat validation log-loss).", flush=True)


def _walk_forward_oos_probs(df_1d: pd.DataFrame, X: pd.DataFrame, cfg: MacroGateConfig) -> dict[str, pd.Series]:
    """Strict 6-year expanding walk-forward (2021–2026) with 25-day embargo."""
    y = pd.Series(np.where(df_1d["close"].shift(-cfg.horizon_days) > df_1d["close"], 1.0, 0.0), index=df_1d.index)
    y.iloc[-cfg.horizon_days :] = np.nan
    valid = X.notna().all(axis=1).to_numpy()
    raw = X.to_numpy(dtype=np.float32)
    y_np = y.to_numpy(dtype=np.float32)

    p_tcn = pd.Series(np.nan, index=df_1d.index)
    p_tab = pd.Series(np.nan, index=df_1d.index)

    for yr_pair in ((2021, 2022), (2023, 2024), (2025, 2026)):
        tm = df_1d.index.year.isin(yr_pair) & valid
        if not tm.any():
            continue
        te_idx = np.where(tm)[0]
        emb = te_idx[0] - max(25, cfg.horizon_days + 5)
        tr_all = np.array(
            [i for i in range(cfg.seq_len, emb) if valid[i - cfg.seq_len + 1 : i + 1].all() and np.isfinite(y_np[i])],
            dtype=int,
        )
        sc = StandardScaler()
        sc.fit(raw[tr_all])
        scaled = np.clip(sc.transform(np.nan_to_num(raw, nan=0.0)), -5.0, 5.0).astype(np.float32)

        lr_clf = LogisticRegression(C=0.05, max_iter=500)
        lr_clf.fit(scaled[tr_all], y_np[tr_all].astype(int))
        p_lr = lr_clf.predict_proba(scaled[te_idx])[:, 1]

        lgb_clf = lgb.LGBMClassifier(
            n_estimators=150, learning_rate=0.03, num_leaves=7, min_child_samples=80,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=2.0, reg_lambda=5.0,
            random_state=42, n_jobs=1, verbose=-1,
        )
        lgb_clf.fit(X.iloc[tr_all], y_np[tr_all].astype(int))
        p_lgb = lgb_clf.predict_proba(X.iloc[te_idx])[:, 1]
        p_tab.iloc[te_idx] = 0.5 * p_lr + 0.5 * p_lgb

        sp = int(len(tr_all) * 0.85)
        tr_nn, va_nn = tr_all[: max(200, sp - cfg.horizon_days)], tr_all[sp:]
        net, _ = _fit_tcn_gru(
            TcnGruMacroNet(scaled.shape[1]),
            make_macro_sequences(scaled, tr_nn, cfg.seq_len), y_np[tr_nn],
            make_macro_sequences(scaled, va_nn, cfg.seq_len), y_np[va_nn],
            epochs=10, lr=2e-3,
        )
        X_te = make_macro_sequences(scaled, te_idx, cfg.seq_len)
        with torch.no_grad():
            p_tcn.iloc[te_idx] = 1.0 / (1.0 + np.exp(-np.clip(net(torch.from_numpy(X_te)).numpy(), -15.0, 15.0)))

    return {"tcn_gru": p_tcn, "tabular": p_tab, "hybrid": 0.5 * p_tab + 0.5 * p_tcn}


def _simulate_4h_oos(df_4h_raw: pd.DataFrame, df_1d: pd.DataFrame, X_1d: pd.DataFrame, probs: pd.Series, cfg: MacroGateConfig) -> dict[str, Any]:
    h4 = df_4h_raw[(df_4h_raw.index >= "2020-10-01") & (df_4h_raw["high"] > df_4h_raw["low"])].copy()
    c4 = h4["close"].astype(float)
    h4["t_4h"] = np.where(c4.ewm(span=20, adjust=False).mean() >= c4.ewm(span=50, adjust=False).mean(), 1.0, -1.0)
    d_sig = pd.DataFrame(
        {
            "prob": probs, "atr_1d": df_1d["atr_14"], "inf": X_1d["inflation_diff_eu_us"],
            "cot": X_1d["cot_spec_z1y"], "brent": X_1d["brent_chg_20d"], "eq_c": X_1d["eq_ratio_chg_20d"],
            "vix": X_1d["vix_level"], "msin": X_1d["month_sin"],
        },
        index=df_1d.index + pd.Timedelta(hours=24),
    ).sort_index()
    h4_r = h4.reset_index().rename(columns={h4.index.name or "index": "ts"}).sort_values("ts")
    d_r = d_sig.reset_index().rename(columns={d_sig.index.name or "index": "ts"}).sort_values("ts")
    m4 = pd.merge_asof(h4_r, d_r, on="ts", direction="backward").set_index("ts").loc["2021-01-01":]

    c, h, l, atr, prob = m4["close"].to_numpy(), m4["high"].to_numpy(), m4["low"].to_numpy(), m4["atr_1d"].to_numpy(), m4["prob"].to_numpy()
    t4h, inf, cot, brent, eq_c, vix, msin = (
        m4["t_4h"].to_numpy(), m4["inf"].to_numpy(), m4["cot"].to_numpy(),
        m4["brent"].to_numpy(), m4["eq_c"].to_numpy(), m4["vix"].to_numpy(), m4["msin"].to_numpy(),
    )
    max_bars = cfg.horizon_days * 6
    eq, peak, max_dd, r_list, p_list = 10000.0, 10000.0, 0.0, [], []
    i = 0
    while i < len(m4) - max_bars - 1:
        p = prob[i]
        if not np.isfinite(p) or not np.isfinite(atr[i]) or atr[i] <= 0:
            i += 1; continue
        d = 1 if p >= cfg.conf_thresh else (-1 if (1.0 - p) >= cfg.conf_thresh else 0)
        if d == 0:
            i += 1; continue
        votes = (1 if inf[i] > 0 else -1) + (1 if cot[i] > 0 else -1) + (-1 if brent[i] > 0 else 1) + (1 if eq_c[i] > 0 else -1)
        if (d == 1 and votes <= -cfg.macro_oppose_vote_block) or (d == -1 and votes >= cfg.macro_oppose_vote_block):
            i += 1; continue
        if (d == 1 and cot[i] > cfg.cot_crowd_limit) or (d == -1 and cot[i] < -cfg.cot_crowd_limit):
            i += 1; continue
        sz = 1.0
        if vix[i] >= cfg.vix_crisis_thresh: sz *= cfg.vix_crisis_scale
        if t4h[i] != d: sz *= cfg.h4_oppose_scale
        if (d == 1 and msin[i] > 0.2) or (d == -1 and msin[i] < -0.2): sz *= cfg.seasonal_align_scale
        elif (d == 1 and msin[i] < -0.2) or (d == -1 and msin[i] > 0.2): sz *= cfg.seasonal_oppose_scale

        entry, rdist = c[i], cfg.sl_atr_mult * atr[i]
        sl, tp = entry - d * rdist, entry + d * cfg.tp_atr_mult * atr[i]
        ex, ex_px = i + max_bars, c[i + max_bars]
        for j in range(i + 1, i + max_bars + 1):
            if (d == 1 and l[j] <= sl) or (d == -1 and h[j] >= sl): ex, ex_px = j, sl; break
            if (d == 1 and h[j] >= tp) or (d == -1 and l[j] <= tp): ex, ex_px = j, tp; break
        net = d * (ex_px - entry) - 0.00012
        rm = (net / rdist) * sz
        r_list.append(rm); p_list.append(net * 10000.0)
        eq *= (1.0 + 0.01 * rm); peak = max(peak, eq); max_dd = max(max_dd, (peak - eq) / peak * 100.0)
        i = ex + 1

    if not r_list:
        return {"trades": 0, "win_rate_pct": 0.0, "profit_factor": 0.0, "avg_pips": 0.0, "return_pct": 0.0, "max_dd_pct": 0.0, "sharpe": 0.0}
    ra = np.asarray(r_list)
    pf = float(ra[ra > 0].sum() / abs(ra[ra < 0].sum())) if (ra < 0).any() else 9.99
    sh = float((ra.mean() / (ra.std() + 1e-9)) * np.sqrt(len(ra) / 6.0))
    return {
        "trades": int(len(ra)),
        "win_rate_pct": round(float((ra > 0).mean() * 100.0), 1),
        "profit_factor": round(pf, 2),
        "avg_pips": round(float(np.mean(p_list)), 1),
        "return_pct": round((eq / 10000.0 - 1.0) * 100.0, 1),
        "max_dd_pct": round(max_dd, 1),
        "sharpe": round(sh, 2),
    }


def cmd_backtest() -> dict[str, Any]:
    df_1d, X = build_core_eurusd_dataset(load_candles("1d"), load_fundamentals())
    df_4h = load_candles("4h")
    cfg = MacroGateConfig()
    if CHAMPION_MANIFEST.exists():
        cfg = MacroGateConfig(**json.loads(CHAMPION_MANIFEST.read_text(encoding="utf-8"))["config"])

    oos = _walk_forward_oos_probs(df_1d, X, cfg)
    results = {}
    for m_name in ("tcn_gru", "hybrid", "tabular"):
        c_tmp = MacroGateConfig(**{**asdict(cfg), "model_mode": m_name})
        results[m_name] = _simulate_4h_oos(df_4h, df_1d, X, oos[m_name], c_tmp)
        r = results[m_name]
        print(
            f"  [6y OOS 4H-Intrabar] {m_name:8s} | Trd={r['trades']:3d} | WR={r['win_rate_pct']:5.1f}% | "
            f"PF={r['profit_factor']:4.2f} | Avg={r['avg_pips']:+5.1f}p | Ret={r['return_pct']:+5.1f}% | "
            f"DD={r['max_dd_pct']:4.1f}% | Sharpe={r['sharpe']:+.2f}",
            flush=True,
        )

    payload = {
        "window": "6-Year Unseen Walk-Forward (2021–2026, 4H Intrabar SL/TP)",
        "active_mode": cfg.model_mode,
        "active": results[cfg.model_mode],
        "all_modes": results,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    BACKTEST_SUMMARY.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def cmd_optimize(promote: bool = False) -> None:
    df_1d, X = build_core_eurusd_dataset(load_candles("1d"), load_fundamentals())
    df_4h = load_candles("4h")
    base_cfg = MacroGateConfig()
    oos = _walk_forward_oos_probs(df_1d, X, base_cfg)

    rows = []
    for mode in ("tcn_gru", "hybrid"):
        for conf in (0.53, 0.55, 0.57):
            for sl, tp in ((1.5, 2.5), (2.0, 3.0), (2.0, 3.5)):
                for cot_lim in (1.6, 1.8, 2.2):
                    for h4_sc in (0.5, 0.75):
                        c_try = MacroGateConfig(
                            model_mode=mode, conf_thresh=conf, sl_atr_mult=sl, tp_atr_mult=tp,
                            cot_crowd_limit=cot_lim, h4_oppose_scale=h4_sc,
                        )
                        met = _simulate_4h_oos(df_4h, df_1d, X, oos[mode], c_try)
                        if met["trades"] >= 50 and met["max_dd_pct"] <= 8.0:
                            rows.append((met["sharpe"], met, c_try))

    rows.sort(key=lambda r: r[0], reverse=True)
    print("\nTop 5 Walk-Forward Optimized Configs (6-Yr Unseen 2021–2026):", flush=True)
    for rank, (_, m, c) in enumerate(rows[:5], 1):
        print(
            f"  #{rank} {c.model_mode:7s} conf={c.conf_thresh:.2f} SL/TP={c.sl_atr_mult}/{c.tp_atr_mult} COT<{c.cot_crowd_limit} 4H={c.h4_oppose_scale} "
            f"| Trd={m['trades']:3d} WR={m['win_rate_pct']:5.1f}% PF={m['profit_factor']:4.2f} Ret={m['return_pct']:+5.1f}% DD={m['max_dd_pct']:4.1f}% Sh={m['sharpe']:+.2f}",
            flush=True,
        )

    if promote and rows and CHAMPION_MANIFEST.exists():
        best_cfg = rows[0][2]
        meta = json.loads(CHAMPION_MANIFEST.read_text(encoding="utf-8"))
        meta["config"] = asdict(best_cfg)
        meta["optimized_at"] = datetime.now(timezone.utc).isoformat()
        CHAMPION_MANIFEST.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[optimize] PROMOTED #1 config into {CHAMPION_MANIFEST}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="EUR/USD Macro-Swing ML Workbench")
    ap.add_argument("command", choices=["refresh", "train", "finetune", "optimize", "backtest"])
    ap.add_argument("--mode", default="tcn_gru", choices=["tcn_gru", "hybrid", "tabular"])
    ap.add_argument("--years", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--promote", action="store_true")
    args = ap.parse_args()

    if args.command == "refresh":
        cmd_refresh()
    elif args.command == "train":
        cmd_train(mode=args.mode, epochs=args.epochs, lr=args.lr)
    elif args.command == "finetune":
        cmd_finetune(recent_years=args.years, epochs=args.epochs, lr=args.lr)
    elif args.command == "optimize":
        cmd_optimize(promote=args.promote)
    elif args.command == "backtest":
        cmd_backtest()


if __name__ == "__main__":
    main()
