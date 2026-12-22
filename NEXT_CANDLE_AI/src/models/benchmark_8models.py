"""8-Model Head-to-Head Benchmark + Ensemble + Agreement Logic on XAU_USD 4H Next-Candle Forecasting.

IMPORTANT: Imports torch BEFORE lightgbm/xgboost to prevent macOS dual-libomp conflicts.
Models compared on IDENTICAL 70% Train / 15% Val / 15% Unseen Test chronological split (train-only RobustScaler):
  1. LSTM
  2. GRU
  3. TCN (Multi-scale causal dilated Conv1D)
  4. TCN-GRU (Causal dilated TCN stem + GRU)
  5. TFT (Temporal Fusion Transformer: Gated Variable Selection + LSTM + Multi-Head Attention + GRN)
  6. PatchTST (Patched 1D Temporal Transformer Encoder)
  7. XGBoost (Regressor + Classifier)
  8. LightGBM (Regressor + Classifier)

Plus Ensembles (Equal-Weight, Val-Optimized Ridge Blend, Cross-Family Top-4) and Agreement Logic Tiers.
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

# Import tree libraries AFTER torch (macOS libomp safety)
import lightgbm as lgb
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import RobustScaler

from src.config import DATASETS_DIR

warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 42
SEQ_LEN = 32
BATCH_SIZE = 256
MAX_EPOCHS = 12
PATIENCE = 4


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# ==================== 6 DEEP SEQUENCE ARCHITECTURES ====================

class CausalConvBlock(nn.Module):
    def __init__(self, ch: int, k: int = 3, d: int = 1, drop: float = 0.2):
        super().__init__()
        self.pad = (k - 1) * d
        self.c1 = nn.Conv1d(ch, ch, k, dilation=d)
        self.c2 = nn.Conv1d(ch, ch, k, dilation=d)
        self.n1, self.n2 = nn.LayerNorm(ch), nn.LayerNorm(ch)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(x.transpose(1, 2), (self.pad, 0))
        h = self.drop(F.gelu(self.n1(self.c1(h).transpose(1, 2))))
        h = F.pad(h.transpose(1, 2), (self.pad, 0))
        h = self.drop(F.gelu(self.n2(self.c2(h).transpose(1, 2))))
        return x + h


class DualHead(nn.Module):
    def __init__(self, dim: int, drop: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, dim // 2), nn.LayerNorm(dim // 2), nn.GELU(), nn.Dropout(drop), nn.Linear(dim // 2, 2))

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(h)
        return out[:, 0], out[:, 1]  # (log_ret, dir_logit)


class LSTMNet(nn.Module):
    def __init__(self, n_feat: int, hidden: int = 128, drop: float = 0.25):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(n_feat, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.rnn = nn.LSTM(hidden, hidden, num_layers=2, batch_first=True, dropout=drop)
        self.head = DualHead(hidden, drop)

    def forward(self, x):
        h, _ = self.rnn(self.proj(x))
        return self.head(h[:, -1, :])


class GRUNet(nn.Module):
    def __init__(self, n_feat: int, hidden: int = 128, drop: float = 0.25):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(n_feat, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.rnn = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, dropout=drop)
        self.head = DualHead(hidden, drop)

    def forward(self, x):
        h, _ = self.rnn(self.proj(x))
        return self.head(h[:, -1, :])


class TCNNet(nn.Module):
    def __init__(self, n_feat: int, ch: int = 128, drop: float = 0.25):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(n_feat, ch), nn.LayerNorm(ch), nn.GELU())
        self.blocks = nn.Sequential(
            CausalConvBlock(ch, 3, 1, drop),
            CausalConvBlock(ch, 3, 2, drop),
            CausalConvBlock(ch, 3, 4, drop),
            CausalConvBlock(ch, 3, 8, drop),
        )
        self.head = DualHead(ch, drop)

    def forward(self, x):
        h = self.blocks(self.proj(x))
        return self.head(h[:, -1, :])


class TCNGRUNet(nn.Module):
    def __init__(self, n_feat: int, ch: int = 128, drop: float = 0.25):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(n_feat, ch), nn.LayerNorm(ch), nn.GELU())
        self.tcn = nn.Sequential(CausalConvBlock(ch, 3, 1, drop), CausalConvBlock(ch, 3, 2, drop), CausalConvBlock(ch, 3, 4, drop))
        self.gru = nn.GRU(ch, ch, num_layers=2, batch_first=True, dropout=drop)
        self.head = DualHead(ch, drop)

    def forward(self, x):
        h = self.tcn(self.proj(x))
        h, _ = self.gru(h)
        return self.head(h[:, -1, :])


class TFTNet(nn.Module):
    """Compact Temporal Fusion Transformer: Gated Variable Selection + LSTM + Multi-Head Self-Attention + GRN."""
    def __init__(self, n_feat: int, d_model: int = 128, nhead: int = 4, drop: float = 0.25):
        super().__init__()
        # Gated Variable Selection projection
        self.vsn_val = nn.Linear(n_feat, d_model)
        self.vsn_gate = nn.Linear(n_feat, d_model)
        self.vsn_norm = nn.LayerNorm(d_model)
        # Local temporal encoder (LSTM)
        self.lstm = nn.LSTM(d_model, d_model, num_layers=1, batch_first=True)
        self.lstm_norm = nn.LayerNorm(d_model)
        # Interpretable Multi-Head Self-Attention
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=drop, batch_first=True)
        self.attn_norm = nn.LayerNorm(d_model)
        # Gated Residual Network (GRN)
        self.grn_fc1 = nn.Linear(d_model, d_model * 2)
        self.grn_fc2 = nn.Linear(d_model, d_model)
        self.grn_norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(drop)
        self.head = DualHead(d_model, drop)

    def forward(self, x):
        v = self.vsn_norm(self.drop(F.gelu(self.vsn_val(x)) * torch.sigmoid(self.vsn_gate(x))))
        l_out, _ = self.lstm(v)
        h = self.lstm_norm(v + self.drop(l_out))
        a_out, _ = self.attn(h, h, h, need_weights=False)
        h = self.attn_norm(h + self.drop(a_out))
        # GRN on last timestep
        last = h[:, -1, :]
        g1, g2 = self.grn_fc1(last).chunk(2, dim=-1)
        g = self.grn_norm(last + self.drop(self.grn_fc2(F.gelu(g1) * torch.sigmoid(g2))))
        return self.head(g)


class PatchTSTNet(nn.Module):
    """Patched Time-Series Transformer: splits sequence into overlapping temporal patches -> Transformer Encoder."""
    def __init__(self, n_feat: int, seq_len: int = SEQ_LEN, patch_len: int = 4, stride: int = 2,
                 d_model: int = 128, nhead: int = 4, num_layers: int = 3, drop: float = 0.25):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        n_patches = (seq_len - patch_len) // stride + 1
        self.patch_proj = nn.Linear(patch_len * n_feat, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model, nhead, d_model * 2, drop, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = DualHead(d_model * 2, drop)

    def forward(self, x):
        # x: (B, T, F) -> unfold into (B, n_patches, patch_len * F)
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.stride)  # (B, P, F, patch_len)
        B, P, F_, L = patches.shape
        patches = patches.reshape(B, P, F_ * L)
        h = self.patch_proj(patches) + self.pos_emb[:, :P, :]
        h = self.norm(self.encoder(h))
        pooled = torch.cat([h.mean(dim=1), h[:, -1, :]], dim=-1)
        return self.head(pooled)


class SeqDS(Dataset):
    def __init__(self, X, y_ret, y_dir, s, e):
        self.X, self.yr, self.yd = X, y_ret, y_dir
        self.idx = np.arange(max(SEQ_LEN - 1, s), e)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        t = self.idx[k]
        return (
            torch.from_numpy(self.X[t - SEQ_LEN + 1 : t + 1]),
            torch.tensor(self.yr[t]),
            torch.tensor(self.yd[t]),
        )


def train_pytorch_model(name: str, model: nn.Module, tr_loader, va_loader, te_loader, device):
    t0 = time.time()
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=1e-5)
    huber = nn.SmoothL1Loss(beta=0.005)
    bce = nn.BCEWithLogitsLoss()

    best_loss, wait, best_state = float("inf"), 0, None
    for ep in range(1, MAX_EPOCHS + 1):
        model.train()
        for xb, yr, yd in tr_loader:
            xb, yr, yd = xb.to(device), yr.to(device), yd.to(device)
            opt.zero_grad(set_to_none=True)
            pr, pd_l = model(xb)
            loss = huber(pr, yr) + 0.25 * bce(pd_l, yd)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        vl, vn = 0.0, 0
        with torch.no_grad():
            for xb, yr, yd in va_loader:
                xb, yr, yd = xb.to(device), yr.to(device), yd.to(device)
                pr, pd_l = model(xb)
                vl += (huber(pr, yr) + 0.25 * bce(pd_l, yd)).item() * len(xb)
                vn += len(xb)
        vl /= vn
        if vl < best_loss:
            best_loss, wait = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    model.load_state_dict(best_state)
    model.eval()

    def _pred(loader):
        rs, ps = [], []
        with torch.no_grad():
            for xb, _, _ in loader:
                pr, pd_l = model(xb.to(device))
                rs.append(pr.cpu().numpy())
                ps.append(torch.sigmoid(pd_l).cpu().numpy())
        return np.concatenate(rs), np.concatenate(ps)

    va_ret, va_prob = _pred(va_loader)
    te_ret, te_prob = _pred(te_loader)
    n_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  [{name:9s}] params={n_p:7,d} | best_val_loss={best_loss:.5f} | time={time.time()-t0:.1f}s", flush=True)
    return va_ret, va_prob, te_ret, te_prob, n_p


def eval_preds(cur_px, act_px, pred_ret, pred_prob) -> dict:
    pred_px = cur_px * np.exp(pred_ret)
    mae = float(np.mean(np.abs(pred_px - act_px)))
    rmse = float(np.sqrt(np.mean((pred_px - act_px) ** 2)))
    # Direction from probability head
    actual_up = act_px > cur_px
    dir_acc = float(np.mean((pred_prob > 0.5) == actual_up) * 100.0)
    # Top 25% conviction
    conv = np.abs(pred_prob - 0.5)
    m25 = conv >= np.quantile(conv, 0.75)
    dir_top25 = float(np.mean((pred_prob[m25] > 0.5) == actual_up[m25]) * 100.0)
    return {"mae": round(mae, 3), "rmse": round(rmse, 3), "dir_acc": round(dir_acc, 2), "dir_top25": round(dir_top25, 2)}


def main():
    set_seed(SEED)
    device = torch.device("cpu")  # Sandbox-safe deterministic 8-core CPU execution
    df = pd.read_pickle(DATASETS_DIR / "xauusd_4h_dataset.pkl").dropna(subset=["target_next_close", "target_next_log_ret"]).copy()
    target_cols = ["price_now", "target_next_close", "target_next_log_ret", "target_next_high_ret", "target_next_low_ret", "target_next_dir"]
    fcols = [c for c in df.columns if c not in target_cols]

    n = len(df)
    i_val, i_test = int(n * 0.70), int(n * 0.85)
    X_raw = df[fcols].values.astype(np.float32)
    scaler = RobustScaler().fit(X_raw[:i_val])
    X_sc = np.clip(scaler.transform(X_raw), -8.0, 8.0).astype(np.float32)

    y_ret = df["target_next_log_ret"].values.astype(np.float32)
    y_dir = df["target_next_dir"].values.astype(np.float32)
    prices = df["price_now"].values.astype(np.float64)
    next_px = df["target_next_close"].values.astype(np.float64)

    tr_ds = SeqDS(X_sc, y_ret, y_dir, 0, i_val)
    va_ds = SeqDS(X_sc, y_ret, y_dir, i_val, i_test)
    te_ds = SeqDS(X_sc, y_ret, y_dir, i_test, n)

    tr_ld = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    va_ld = DataLoader(va_ds, batch_size=BATCH_SIZE, shuffle=False)
    te_ld = DataLoader(te_ds, batch_size=BATCH_SIZE, shuffle=False)

    cur_te, act_te = prices[te_ds.idx], next_px[te_ds.idx]
    naive_mae = float(np.mean(np.abs(cur_te - act_te)))
    naive_rmse = float(np.sqrt(np.mean((cur_te - act_te) ** 2)))
    base_up = float(np.mean(act_te > cur_te) * 100.0)
    print(f"XAU_USD 4H Benchmark ({device}) | Train={len(tr_ds):,} Val={len(va_ds):,} Test={len(te_ds):,} ({len(fcols)} features)")
    print(f"NAIVE BASELINE (pred = price_now): MAE=${naive_mae:.3f} | RMSE=${naive_rmse:.3f} | Base Up%={base_up:.2f}%\n")

    va_rets, va_probs, te_rets, te_probs, metrics = {}, {}, {}, {}, {}

    # 1-6: Deep Neural Networks
    nn_specs = [
        ("LSTM",     LSTMNet(len(fcols), hidden=96)),
        ("GRU",      GRUNet(len(fcols), hidden=96)),
        ("TCN",      TCNNet(len(fcols), ch=96)),
        ("TCN_GRU",  TCNGRUNet(len(fcols), ch=96)),
        ("TFT",      TFTNet(len(fcols), d_model=96)),
        ("PatchTST", PatchTSTNet(len(fcols), d_model=96, num_layers=2)),
    ]
    for name, net in nn_specs:
        set_seed(SEED)
        vr, vp, tr_p, tp, n_p = train_pytorch_model(name, net, tr_ld, va_ld, te_ld, device)
        va_rets[name], va_probs[name], te_rets[name], te_probs[name] = vr, vp, tr_p, tp
        metrics[name] = {**eval_preds(cur_te, act_te, tr_p, tp), "params": n_p}

    # 7-8: Tabular Gradient Boosted Trees (using exact same Train / Val / Test indices!)
    X_tr_t, X_va_t, X_te_t = X_sc[tr_ds.idx], X_sc[va_ds.idx], X_sc[te_ds.idx]
    yr_tr, yr_va = y_ret[tr_ds.idx], y_ret[va_ds.idx]
    yd_tr, yd_va = y_dir[tr_ds.idx], y_dir[va_ds.idx]

    for name, reg, clf in [
        ("XGBoost",
         xgb.XGBRegressor(n_estimators=250, max_depth=4, learning_rate=0.03, subsample=0.75, colsample_bytree=0.7, reg_lambda=8.0, random_state=SEED, n_jobs=1),
         xgb.XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.03, subsample=0.75, colsample_bytree=0.7, reg_lambda=8.0, eval_metric="logloss", random_state=SEED, n_jobs=1)),
        ("LightGBM",
         lgb.LGBMRegressor(n_estimators=250, max_depth=4, num_leaves=15, learning_rate=0.03, subsample=0.75, subsample_freq=1, colsample_bytree=0.7, min_child_samples=35, reg_lambda=8.0, random_state=SEED, n_jobs=1, verbose=-1),
         lgb.LGBMClassifier(n_estimators=250, max_depth=4, num_leaves=15, learning_rate=0.03, subsample=0.75, subsample_freq=1, colsample_bytree=0.7, min_child_samples=35, reg_lambda=8.0, random_state=SEED, n_jobs=1, verbose=-1)),
    ]:
        t0 = time.time()
        reg.fit(X_tr_t, yr_tr)
        clf.fit(X_tr_t, yd_tr)
        vr, tr_p = reg.predict(X_va_t), reg.predict(X_te_t)
        vp, tp = clf.predict_proba(X_va_t)[:, 1], clf.predict_proba(X_te_t)[:, 1]
        va_rets[name], va_probs[name], te_rets[name], te_probs[name] = vr, vp, tr_p, tp
        metrics[name] = {**eval_preds(cur_te, act_te, tr_p, tp), "params": 0}
        print(f"  [{name:9s}] tabular 250 trees | time={time.time()-t0:.1f}s", flush=True)

    # ==================== ENSEMBLES (FITTED STRICTLY ON VAL) ====================
    names = list(metrics.keys())
    V_ret = np.column_stack([va_rets[k] for k in names])
    T_ret = np.column_stack([te_rets[k] for k in names])
    V_prb = np.column_stack([va_probs[k] for k in names])
    T_prb = np.column_stack([te_probs[k] for k in names])

    # 1. Equal-Weight All-8 Ensemble
    eq_ret = T_ret.mean(axis=1)
    eq_prb = T_prb.mean(axis=1)
    metrics["ENS_All8_Equal"] = eval_preds(cur_te, act_te, eq_ret, eq_prb)

    # 2. Val-Weighted Ridge Stacking Ensemble
    ridge_r = Ridge(alpha=10.0, positive=True).fit(V_ret, yr_va)
    ridge_p = Ridge(alpha=10.0, positive=True).fit(V_prb, yd_va)
    w_r = ridge_r.coef_ / (ridge_r.coef_.sum() + 1e-9)
    w_p = ridge_p.coef_ / (ridge_p.coef_.sum() + 1e-9)
    metrics["ENS_Val_Ridge"] = eval_preds(cur_te, act_te, T_ret @ w_r, np.clip(T_prb @ w_p, 0, 1))

    # 3. Cross-Family Top-4 (TCN_GRU + PatchTST + TFT + LightGBM)
    cf_cols = ["TCN_GRU", "PatchTST", "TFT", "LightGBM"]
    cf_ret = np.mean([te_rets[k] for k in cf_cols], axis=0)
    cf_prb = np.mean([te_probs[k] for k in cf_cols], axis=0)
    metrics["ENS_CrossFamily4"] = eval_preds(cur_te, act_te, cf_ret, cf_prb)

    print("\n================ UNSEEN TEST SET LEADERBOARD (XAU_USD 4H) ================")
    print(f"  {'Model':18s} | {'MAE ($)':8s} | {'RMSE ($)':8s} | {'DirAcc All':10s} | {'DirAcc Top25%':13s}")
    print("-" * 72)
    print(f"  {'NAIVE (No Change)':18s} | {naive_mae:8.3f} | {naive_rmse:8.3f} | {base_up:9.2f}% | {'—':>13s}")
    for k, m in metrics.items():
        print(f"  {k:18s} | {m['mae']:8.3f} | {m['rmse']:8.3f} | {m['dir_acc']:9.2f}% | {m['dir_top25']:12.2f}%")

    # ==================== AGREEMENT LOGIC FOR HUMAN REVIEW ====================
    votes_up = (T_prb > 0.5).sum(axis=1)  # 0..8
    actual_up = act_te > cur_te
    agree_rows = []
    print("\n================ AGREEMENT LOGIC (HUMAN-REVIEW CONVICTION TIERS) ================")
    for label, mask, pred_up in [
        ("Supermajority >= 6/8 agree", (votes_up >= 6) | (votes_up <= 2), votes_up >= 6),
        ("Strong        >= 7/8 agree", (votes_up >= 7) | (votes_up <= 1), votes_up >= 7),
        ("Unanimous      8/8 agree",   (votes_up == 8) | (votes_up == 0), votes_up == 8),
        ("CrossFamily 4/4 (TCN_GRU+PatchTST+TFT+LGBM)",
         (((te_probs["TCN_GRU"]>0.5)&(te_probs["PatchTST"]>0.5)&(te_probs["TFT"]>0.5)&(te_probs["LightGBM"]>0.5)) |
          ((te_probs["TCN_GRU"]<0.5)&(te_probs["PatchTST"]<0.5)&(te_probs["TFT"]<0.5)&(te_probs["LightGBM"]<0.5))),
         te_probs["TCN_GRU"] > 0.5),
        ("CrossFamily 4/4 + |Ens Move| >= $4",
         ((((te_probs["TCN_GRU"]>0.5)&(te_probs["PatchTST"]>0.5)&(te_probs["TFT"]>0.5)&(te_probs["LightGBM"]>0.5)) |
           ((te_probs["TCN_GRU"]<0.5)&(te_probs["PatchTST"]<0.5)&(te_probs["TFT"]<0.5)&(te_probs["LightGBM"]<0.5))) &
          (np.abs(cur_te * np.exp(cf_ret) - cur_te) >= 4.0)),
         te_probs["TCN_GRU"] > 0.5),
    ]:
        cnt = int(mask.sum())
        cov = cnt / len(actual_up) * 100.0
        acc = float(np.mean(pred_up[mask] == actual_up[mask]) * 100.0) if cnt > 0 else 0.0
        avg_mv = float(np.mean(np.where(pred_up[mask], act_te[mask] - cur_te[mask], cur_te[mask] - act_te[mask]))) if cnt > 0 else 0.0
        agree_rows.append({"tier": label, "n": cnt, "cov_pct": round(cov, 1), "dir_acc": round(acc, 2), "avg_signed_move_usd": round(avg_mv, 2)})
        print(f"  {label:46s} | n={cnt:4d} ({cov:5.1f}% cov) | DirAcc={acc:5.2f}% | Avg Move=${avg_mv:+5.2f}")

    out = {
        "naive": {"mae": round(naive_mae, 3), "rmse": round(naive_rmse, 3), "base_up_pct": round(base_up, 2)},
        "models": metrics,
        "ridge_prob_weights": {k: round(float(w), 3) for k, w in zip(names, w_p)},
        "agreement_tiers": agree_rows,
    }
    (DATASETS_DIR / "benchmark_8models_4h.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {DATASETS_DIR / 'benchmark_8models_4h.json'}")


if __name__ == "__main__":
    main()
