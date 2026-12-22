"""3-Class (UP / SIDEWAYS / DOWN) Cross-Family Ensemble + 5-Tier Human Review Layer + AURUM Strengths.

Combines:
  1. 3-Class Classification (DOWN / FLAT / UP using causal +-0.35*ATR14 dead-zone so models ignore noise)
  2. Cross-Family Ensemble: LightGBM + XGBoost + TFT + PatchTST + Fast-TCN (torch imported BEFORE trees!)
  3. 5-Tier Human-Readable Explanation Layer: STRONG BUY / WEAK BUY / FLAT / WEAK SELL / STRONG SELL
  4. Proven Gold AURUM Strengths:
       - Skip SIDEWAYS (ADX14 < 20) & LOW_VOLATILITY (atr_ratio_med < 0.85)
       - 50% Partial Take-Profit at +1.0R + Move SL to Breakeven (+$0.20 buffer)
       - Conservative intrabar SL-first tie-break & realistic Gold cost ($0.35 spread + $0.15/side slip)
  5. Direct Apples-to-Apples Evaluation on Unseen Test Set (15% = 3,918 4H Gold candles).
"""
from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Tree libraries AFTER torch (macOS libomp safety)
import lightgbm as lgb
import xgboost as xgb
from sklearn.preprocessing import RobustScaler

from src.config import DATASETS_DIR

warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 42
SEQ_LEN = 32
BATCH_SIZE = 256
MAX_EPOCHS = 14
PATIENCE = 4


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# ==================== 3 FAST DEEP SEQUENCE 3-CLASS MODELS ====================

class FastTCN3(nn.Module):
    def __init__(self, n_feat: int, ch: int = 96, drop: float = 0.25):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(n_feat, ch), nn.LayerNorm(ch), nn.GELU())
        self.c1 = nn.Conv1d(ch, ch, 3, dilation=1)
        self.c2 = nn.Conv1d(ch, ch, 3, dilation=2)
        self.c3 = nn.Conv1d(ch, ch, 3, dilation=4)
        self.n1, self.n2, self.n3 = nn.LayerNorm(ch), nn.LayerNorm(ch), nn.LayerNorm(ch)
        self.drop = nn.Dropout(drop)
        self.head = nn.Sequential(nn.Linear(ch, 48), nn.GELU(), nn.Dropout(drop), nn.Linear(48, 3))

    def forward(self, x):
        h = self.proj(x)
        for conv, norm, pad in ((self.c1, self.n1, 2), (self.c2, self.n2, 4), (self.c3, self.n3, 8)):
            z = F.pad(h.transpose(1, 2), (pad, 0))
            h = h + self.drop(F.gelu(norm(conv(z).transpose(1, 2))))
        return self.head(h[:, -1, :])


class TFT3(nn.Module):
    def __init__(self, n_feat: int, d_model: int = 96, nhead: int = 4, drop: float = 0.25):
        super().__init__()
        self.vsn_v = nn.Linear(n_feat, d_model)
        self.vsn_g = nn.Linear(n_feat, d_model)
        self.vsn_n = nn.LayerNorm(d_model)
        self.lstm = nn.LSTM(d_model, d_model, num_layers=1, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=drop, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(drop)
        self.head = nn.Sequential(nn.Linear(d_model, 48), nn.GELU(), nn.Dropout(drop), nn.Linear(48, 3))

    def forward(self, x):
        v = self.vsn_n(self.drop(F.gelu(self.vsn_v(x)) * torch.sigmoid(self.vsn_g(x))))
        lo, _ = self.lstm(v)
        h = self.ln1(v + self.drop(lo))
        ao, _ = self.attn(h, h, h, need_weights=False)
        h = self.ln2(h + self.drop(ao))
        return self.head(h[:, -1, :])


class PatchTST3(nn.Module):
    def __init__(self, n_feat: int, seq_len: int = SEQ_LEN, patch_len: int = 4, stride: int = 2,
                 d_model: int = 96, nhead: int = 4, num_layers: int = 2, drop: float = 0.25):
        super().__init__()
        self.patch_len, self.stride = patch_len, stride
        n_p = (seq_len - patch_len) // stride + 1
        self.proj = nn.Linear(patch_len * n_feat, d_model)
        self.pos = nn.Parameter(torch.randn(1, n_p, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model, nhead, d_model * 2, drop, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model * 2, 64), nn.GELU(), nn.Dropout(drop), nn.Linear(64, 3))

    def forward(self, x):
        patches = x.unfold(1, self.patch_len, self.stride)
        B, P, F_, L = patches.shape
        h = self.norm(self.enc(self.proj(patches.reshape(B, P, F_ * L)) + self.pos[:, :P, :]))
        return self.head(torch.cat([h.mean(dim=1), h[:, -1, :]], dim=-1))


class SeqDS3(Dataset):
    def __init__(self, X, y, s, e):
        self.X, self.y = X, y
        self.idx = np.arange(max(SEQ_LEN - 1, s), e)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        t = self.idx[k]
        return torch.from_numpy(self.X[t - SEQ_LEN + 1 : t + 1]), torch.tensor(self.y[t], dtype=torch.long)


def train_nn3(name: str, model: nn.Module, tr_ld, va_ld, te_ld, class_weights: torch.Tensor):
    t0 = time.time()
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=1e-5)
    crit = nn.CrossEntropyLoss(weight=class_weights)
    best_vl, wait, best_state = float("inf"), 0, None

    for _ in range(MAX_EPOCHS):
        model.train()
        for xb, yb in tr_ld:
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        vl, vn = 0.0, 0
        with torch.no_grad():
            for xb, yb in va_ld:
                vl += crit(model(xb), yb).item() * len(xb)
                vn += len(xb)
        vl /= vn
        if vl < best_vl:
            best_vl, wait = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    model.load_state_dict(best_state)
    model.eval()

    def _pred(ld):
        ps = []
        with torch.no_grad():
            for xb, _ in ld:
                ps.append(torch.softmax(model(xb), dim=-1).numpy())
        return np.vstack(ps)

    vp, tp = _pred(va_ld), _pred(te_ld)
    print(f"  [{name:9s}] best_val_ce={best_vl:.4f} | time={time.time()-t0:.1f}s", flush=True)
    return vp, tp


def classify_5tier(probs: np.ndarray, regime_ok: np.ndarray, strong_thr: float, weak_thr: float) -> tuple[np.ndarray, np.ndarray]:
    """Converts 3-class [P(Down), P(Flat), P(Up)] + AURUM regime gate into 5 human-readable tiers:
      +2 STRONG BUY, +1 WEAK BUY, 0 FLAT, -1 WEAK SELL, -2 STRONG SELL.
    """
    p_dn, p_fl, p_up = probs[:, 0], probs[:, 1], probs[:, 2]
    edge = p_up - p_dn
    tier = np.zeros(len(probs), dtype=np.int8)
    label = np.full(len(probs), "FLAT", dtype=object)

    sb = regime_ok & (p_up >= strong_thr) & (p_up > p_dn) & (p_fl < 0.45)
    wb = regime_ok & ~sb & (p_up >= weak_thr) & (p_up > p_dn) & (p_fl < 0.50)
    ss = regime_ok & (p_dn >= strong_thr) & (p_dn > p_up) & (p_fl < 0.45)
    ws = regime_ok & ~ss & (p_dn >= weak_thr) & (p_dn > p_up) & (p_fl < 0.50)

    tier[sb] = 2;  label[sb] = "STRONG BUY"
    tier[wb] = 1;  label[wb] = "WEAK BUY"
    tier[ss] = -2; label[ss] = "STRONG SELL"
    tier[ws] = -1; label[ws] = "WEAK SELL"
    return tier, label


def simulate_aurum_gold(
    raw_h4: pd.DataFrame,
    test_times: pd.DatetimeIndex,
    signal_side: np.ndarray,
    atr_usd: np.ndarray,
    *,
    sl_atr: float = 1.5,
    tp_atr: float = 3.0,
    max_hold_bars: int = 12,
    spread_usd: float = 0.35,
    slip_usd: float = 0.15,
    risk_pct: float = 0.5,
) -> dict:
    """Event-driven Gold 4H simulation with AURUM's 50% Partial TP @ +1.0R + Breakeven SL (+$0.20)."""
    aligned = raw_h4.reindex(test_times)
    o, h, l, c = aligned["open"].values, aligned["high"].values, aligned["low"].values, aligned["close"].values
    ho = spread_usd * 0.5

    equity = 10_000.0
    peak = equity
    max_dd = 0.0
    pos = None
    trades = []

    n = len(test_times)
    for i in range(n - 1):
        if pos is not None:
            s, entry, sl, tp, p_px, eidx, init_oz, rem_oz, p_done, be_armed, real_usd = pos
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
                    pos[9] = True
                    pos[2] = entry + 0.20  # Move SL to breakeven (+$0.20 buffer) for next bar!
                    pos[10] = real_usd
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
                    pos[9] = True
                    pos[2] = entry - 0.20
                    pos[10] = real_usd

            if exit_px is None and (i - eidx) >= max_hold_bars:
                exit_px = (c[i] - ho - slip_usd) if s == 1 else (c[i] + ho + slip_usd)
                reason = "PARTIAL+TIME" if p_done else "TIME"

            if exit_px is not None:
                rem_usd = (exit_px - entry) * s * pos[7]
                total_usd = pos[10] + rem_usd
                equity += rem_usd
                peak = max(peak, equity)
                dd = (peak - equity) / peak * 100.0
                max_dd = max(max_dd, dd)
                trades.append({"time": test_times[eidx], "side": "BUY" if s == 1 else "SELL", "pnl_usd": total_usd, "reason": reason})
                pos = None
            continue

        s = int(signal_side[i])
        if s == 0 or not np.isfinite(atr_usd[i]) or atr_usd[i] < 2.0:
            continue
        r_dist = sl_atr * atr_usd[i]
        tp_dist = tp_atr * atr_usd[i]
        entry = (o[i + 1] + ho + slip_usd) if s == 1 else (o[i + 1] - ho - slip_usd)
        sl = entry - r_dist if s == 1 else entry + r_dist
        tp = entry + tp_dist if s == 1 else entry - tp_dist
        p_px = entry + 1.0 * r_dist * s  # +1.0R partial TP & BE trigger
        oz = (equity * (risk_pct / 100.0)) / (r_dist + spread_usd + 2 * slip_usd)
        pos = [s, entry, sl, tp, p_px, i + 1, oz, oz, False, False, 0.0]

    if not trades:
        return {"trades": 0, "wr": 0.0, "pf": 0.0, "ret_pct": 0.0, "max_dd_pct": 0.0}
    tdf = pd.DataFrame(trades)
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
    }


def main():
    set_seed(SEED)
    df = pd.read_pickle(DATASETS_DIR / "xauusd_4h_dataset.pkl").dropna(subset=["target_next_close", "target_next_log_ret"]).copy()
    raw_h4 = pd.read_pickle(DATASETS_DIR.parent / "raw" / "xauusd_4h.pkl").sort_index()
    target_cols = ["price_now", "target_next_close", "target_next_log_ret", "target_next_high_ret", "target_next_low_ret", "target_next_dir"]
    fcols = [c for c in df.columns if c not in target_cols]

    # Define 3-class target using causal ATR14_pct dead-zone: +-0.35 * ATR14_pct
    tau = 0.35 * df["atr14_pct"].values
    ret = df["target_next_log_ret"].values
    y3 = np.where(ret > tau, 2, np.where(ret < -tau, 0, 1)).astype(np.int64)  # 0=DOWN, 1=FLAT, 2=UP

    n = len(df)
    i_val, i_test = int(n * 0.70), int(n * 0.85)
    X_raw = df[fcols].values.astype(np.float32)
    scaler = RobustScaler().fit(X_raw[:i_val])
    X_sc = np.clip(scaler.transform(X_raw), -8.0, 8.0).astype(np.float32)

    tr_ds = SeqDS3(X_sc, y3, 0, i_val)
    va_ds = SeqDS3(X_sc, y3, i_val, i_test)
    te_ds = SeqDS3(X_sc, y3, i_test, n)

    counts = np.bincount(y3[tr_ds.idx], minlength=3).astype(np.float32)
    cw = torch.tensor(counts.sum() / (3.0 * counts), dtype=torch.float32)
    print(f"XAU_USD 4H 3-Class (DOWN / FLAT / UP) | Train={len(tr_ds):,} Val={len(va_ds):,} Test={len(te_ds):,}")
    print(f"Class balance (Train): DOWN={counts[0]/counts.sum()*100:.1f}% | FLAT={counts[1]/counts.sum()*100:.1f}% | UP={counts[2]/counts.sum()*100:.1f}%\n")

    tr_ld = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    va_ld = DataLoader(va_ds, batch_size=BATCH_SIZE, shuffle=False)
    te_ld = DataLoader(te_ds, batch_size=BATCH_SIZE, shuffle=False)

    va_probs, te_probs = {}, {}

    # 3 Deep Neural Networks (3-class)
    for name, net in [("FastTCN", FastTCN3(len(fcols))), ("TFT", TFT3(len(fcols))), ("PatchTST", PatchTST3(len(fcols)))]:
        set_seed(SEED)
        vp, tp = train_nn3(name, net, tr_ld, va_ld, te_ld, cw)
        va_probs[name], te_probs[name] = vp, tp

    # 2 Tree Models (3-class)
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

    # Cross-Family 5-Model Soft Ensemble (Equal Weight across FastTCN + TFT + PatchTST + LightGBM + XGBoost)
    names = list(te_probs.keys())
    va_ens = np.mean([va_probs[k] for k in names], axis=0)
    te_ens = np.mean([te_probs[k] for k in names], axis=0)

    # AURUM Regime Filter: Skip SIDEWAYS (adx14 < 0.20) & LOW_VOLATILITY (atr_ratio_med < 0.85)
    adx_te = df["adx14"].values[te_ds.idx]
    atr_r_te = df["atr_ratio_med"].values[te_ds.idx]
    regime_ok_te = (adx_te >= 0.20) & (atr_r_te >= 0.85)

    # Choose weak & strong thresholds STRICTLY from Validation (70th and 85th percentiles of max(P_up, P_dn))
    va_max_dir = np.maximum(va_ens[:, 0], va_ens[:, 2])
    weak_thr = float(np.quantile(va_max_dir, 0.70))
    strong_thr = float(np.quantile(va_max_dir, 0.88))

    tier_te, label_te = classify_5tier(te_ens, regime_ok_te, strong_thr, weak_thr)
    act_up_te = df["target_next_dir"].values[te_ds.idx] > 0.5
    act_move_te = df["target_next_close"].values[te_ds.idx] - df["price_now"].values[te_ds.idx]

    print(f"\n=== 5-TIER HUMAN-REVIEW ACCURACY ON UNSEEN TEST SET ({len(te_ds):,} 4H Gold Bars) ===")
    print(f"Thresholds (from Val only): WEAK >= {weak_thr:.3f} | STRONG >= {strong_thr:.3f} | AURUM Regime Gate Active")
    for lbl in ("STRONG BUY", "WEAK BUY", "FLAT", "WEAK SELL", "STRONG SELL"):
        m = label_te == lbl
        cnt = int(m.sum())
        if cnt == 0:
            print(f"  {lbl:12s} | n=   0")
            continue
        if "BUY" in lbl:
            acc = float(act_up_te[m].mean() * 100.0)
            avg_mv = float(act_move_te[m].mean())
        elif "SELL" in lbl:
            acc = float((~act_up_te[m]).mean() * 100.0)
            avg_mv = float((-act_move_te[m]).mean())
        else:
            acc = float((y3[te_ds.idx][m] == 1).mean() * 100.0)
            avg_mv = float(np.abs(act_move_te[m]).mean())
        print(f"  {lbl:12s} | n={cnt:4d} ({cnt/len(te_ds)*100:5.1f}%) | Directional Acc={acc:5.1f}% | Avg Next-4H Move=${avg_mv:+6.2f}")

    # Now simulate AURUM Trade Management (50% Partial TP @ +1.0R + Breakeven SL) on Unseen Test Set!
    test_times = df.index[te_ds.idx]
    atr_usd_te = df["atr14_pct"].values[te_ds.idx] * df["price_now"].values[te_ds.idx]

    print("\n=== AURUM-STYLE TRADING SIMULATION (50% Partial TP @ +1R + Breakeven, $0.35 Spread + $0.15 Slip) ===")
    for title, sig in [
        ("STRONG ONLY (STRONG BUY / STRONG SELL + AURUM Regime)", np.where(tier_te == 2, 1, np.where(tier_te == -2, -1, 0))),
        ("STRONG + WEAK (All 4 Active Tiers + AURUM Regime)",     np.sign(tier_te)),
        ("STRONG + Cross-Family >=4/5 Models Agree + AURUM",
         np.where((tier_te == 2) & (sum(te_probs[k][:, 2] > te_probs[k][:, 0] for k in names) >= 4), 1,
         np.where((tier_te == -2) & (sum(te_probs[k][:, 0] > te_probs[k][:, 2] for k in names) >= 4), -1, 0))),
    ]:
        res = simulate_aurum_gold(raw_h4, test_times, sig, atr_usd_te)
        print(f"  {title:54s} | n={res['trades']:3d} ({res.get('tpm',0):4.1f}/mo) | WR={res['wr']:5.1f}% | PF={res['pf']:5.2f} | Ret={res['ret_pct']:+6.2f}% | MaxDD={res['max_dd_pct']:5.2f}% | {res.get('exits', {})}")

    # Show last 8 Human-Review Cards
    print("\n=== SAMPLE HUMAN-REVIEW CARDS (LATEST 8 UNSEEN 4H GOLD CANDLES) ===")
    cards = pd.DataFrame({
        "price_now": np.round(df["price_now"].values[te_ds.idx][-8:], 2),
        "P(Down)%": np.round(te_ens[-8:, 0] * 100, 1),
        "P(Flat)%": np.round(te_ens[-8:, 1] * 100, 1),
        "P(Up)%":   np.round(te_ens[-8:, 2] * 100, 1),
        "RegimeOK": regime_ok_te[-8:],
        "Decision": label_te[-8:],
        "ActualNext": np.round(df["target_next_close"].values[te_ds.idx][-8:], 2),
    }, index=test_times[-8:])
    print(cards.to_string())


if __name__ == "__main__":
    main()
