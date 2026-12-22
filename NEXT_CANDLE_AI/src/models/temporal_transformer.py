"""Multi-Million-Parameter Deep Time-Series Forecasting Architecture (~5.3M parameters):
  TemporalTransformerNet = Gated Input Projection (GRN)
                         + Multi-Scale Causal Dilated TCN Stem (dilations 1, 2, 4)
                         + 6-Layer Pre-LN Transformer Encoder (d_model=256, nhead=8, FFN=1024)
                         + Attention Pooling + Last-Step Fusion
                         + Multi-Task Next-Candle Forecasting Head:
                             * pred_log_ret   -> reconstructed next-candle Close price
                             * pred_high_ret  -> expected next-candle High
                             * pred_low_ret   -> expected next-candle Low
                             * pred_dir_logit -> P(Next Candle Up)
                             * pred_log_sigma -> learned uncertainty / confidence score

Designed for Google Colab GPU training (T4 16GB / L4 / A100) with strong regularization
(Dropout, Weight Decay, Input Gaussian Noise, Residual LayerNorm) to resist overfitting.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedResidualProjection(nn.Module):
    """Variable-selection style gated projection (inspired by Temporal Fusion Transformer)."""

    def __init__(self, in_features: int, d_model: int, dropout: float = 0.2):
        super().__init__()
        self.proj = nn.Linear(in_features, d_model)
        self.gate = nn.Linear(in_features, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.proj(x))
        g = torch.sigmoid(self.gate(x))
        return self.norm(self.drop(h * g))


class CausalConvBlock(nn.Module):
    """Strictly causal 1D dilated convolution block (left-padded only -> zero future leakage)."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.2):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        res = x
        h = x.transpose(1, 2)  # (B, C, T)
        h = F.pad(h, (self.pad, 0))
        h = self.conv1(h).transpose(1, 2)
        h = self.drop(F.gelu(self.norm1(h)))

        h = h.transpose(1, 2)
        h = F.pad(h, (self.pad, 0))
        h = self.conv2(h).transpose(1, 2)
        h = self.drop(F.gelu(self.norm2(h)))
        return res + h


class TemporalTransformerNet(nn.Module):
    def __init__(
        self,
        num_features: int,
        seq_len: int = 64,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 1024,
        dropout: float = 0.25,
        input_noise_std: float = 0.03,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.input_noise_std = input_noise_std

        self.input_proj = GatedResidualProjection(num_features, d_model, dropout=dropout)
        self.tcn_stem = nn.Sequential(
            CausalConvBlock(d_model, kernel_size=3, dilation=1, dropout=dropout),
            CausalConvBlock(d_model, kernel_size=3, dilation=2, dropout=dropout),
            CausalConvBlock(d_model, kernel_size=3, dilation=4, dropout=dropout),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.emb_drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)

        # Attention pooling over the sequence + fusion with the latest candle representation
        self.attn_pool = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 5),  # [log_ret, high_ret, low_ret, dir_logit, log_sigma]
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        # x: (B, T, F)
        if self.training and self.input_noise_std > 0:
            x = x + torch.randn_like(x) * self.input_noise_std

        h = self.input_proj(x)
        h = self.tcn_stem(h)
        h = self.emb_drop(h + self.pos_emb[:, : h.size(1), :])
        h = self.final_norm(self.transformer(h))

        # Combine attention-pooled sequence context + most recent bar state
        w = torch.softmax(self.attn_pool(h), dim=1)
        pooled = (h * w).sum(dim=1)
        last = h[:, -1, :]
        out = self.head(torch.cat([pooled, last], dim=-1))

        return {
            "log_ret": out[:, 0],
            "high_ret": F.softplus(out[:, 1]),      # next high >= current close (or >= 0 log-ret)
            "low_ret": -F.softplus(out[:, 2]),      # next low  <= current close
            "dir_logit": out[:, 3],
            "log_sigma": out[:, 4].clamp(-6.0, 2.0),
        }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class MultiTaskNextCandleLoss(nn.Module):
    """Combines Huber regression + Gaussian NLL uncertainty + High/Low range + Direction BCE."""

    def __init__(self, dir_weight: float = 0.35, range_weight: float = 0.4, nll_weight: float = 0.15):
        super().__init__()
        self.dir_weight = dir_weight
        self.range_weight = range_weight
        self.nll_weight = nll_weight
        self.huber = nn.SmoothL1Loss(beta=0.005)
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, preds: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]) -> torch.Tensor:
        y_ret = targets["log_ret"]
        y_hi = targets["high_ret"]
        y_lo = targets["low_ret"]
        y_dir = targets["dir"]

        loss_ret = self.huber(preds["log_ret"], y_ret)
        loss_range = 0.5 * (self.huber(preds["high_ret"], y_hi) + self.huber(preds["low_ret"], y_lo))
        loss_dir = self.bce(preds["dir_logit"], y_dir)

        # Heteroscedastic Gaussian NLL: encourages higher sigma on noisy bars, lower sigma on clean trends
        var = torch.exp(2.0 * preds["log_sigma"]) + 1e-6
        loss_nll = (0.5 * ((y_ret - preds["log_ret"]) ** 2 / var + 2.0 * preds["log_sigma"])).mean()

        return loss_ret + self.range_weight * loss_range + self.dir_weight * loss_dir + self.nll_weight * loss_nll
