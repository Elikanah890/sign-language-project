"""Full-body encoder + ArcFace head for 6,975-class retrieval."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.features.full_normalize import FULL_FEATURE_DIM


class ArcMarginProduct(nn.Module):
    def __init__(self, n_classes: int, emb_dim: int = 128, margin: float = 0.3, scale: float = 30.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_classes, emb_dim))
        nn.init.xavier_uniform_(self.weight)
        self.margin = margin
        self.scale = scale

    def forward(self, emb: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        cosine = F.linear(F.normalize(emb), F.normalize(self.weight))
        if labels is None or self.margin <= 0:
            return cosine * self.scale
        theta = torch.acos(cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7))
        target = torch.cos(theta + self.margin)
        one_hot = F.one_hot(labels, num_classes=self.weight.shape[0]).to(cosine.dtype)
        return (cosine + one_hot * (target - cosine)) * self.scale


class FullSignNet(nn.Module):
    def __init__(
        self,
        n_classes: int,
        in_dim: int = FULL_FEATURE_DIM,
        proj_dim: int = 256,
        hidden: int = 128,
        emb_dim: int = 128,
        dropout: float = 0.3,
        margin: float = 0.3,
        scale: float = 30.0,
    ):
        super().__init__()
        self.input_norm = nn.LayerNorm(in_dim)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cnn = nn.Sequential(
            nn.Conv1d(proj_dim, proj_dim, 5, padding=2, bias=False),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(inplace=True),
        )
        self.gru = nn.GRU(
            proj_dim, hidden // 2, num_layers=2, batch_first=True,
            bidirectional=True, dropout=dropout,
        )
        self.drop = nn.Dropout(dropout)
        self.embed = nn.Linear(hidden * 2, emb_dim)
        self.arc = ArcMarginProduct(n_classes, emb_dim, margin=margin, scale=scale)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x)
        x = self.proj(x)
        x = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        x, _ = self.gru(x)
        pooled = torch.cat([x.mean(dim=1), x.amax(dim=1)], dim=-1)
        return F.normalize(self.embed(self.drop(pooled)), p=2, dim=-1)

    def forward(self, x: torch.Tensor, labels: torch.Tensor | None = None):
        emb = self.encode(x)
        return emb, self.arc(emb, labels)


def soft_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return -(targets * F.log_softmax(logits, dim=1)).sum(dim=1).mean()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
