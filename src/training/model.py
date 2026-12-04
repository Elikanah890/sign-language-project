"""Small, CPU-friendly temporal classifier for normalized sign landmarks.

~0.4-0.6 M parameters. Input (B, T, 169) -> logits (B, C) + L2 embedding (B, E).
Backbones: ``cnn_bigru`` (default), ``bigru``, ``cnn``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.features.normalize import FEATURE_DIM


class SignNet(nn.Module):
    def __init__(
        self,
        n_classes: int,
        in_dim: int = FEATURE_DIM,
        hidden: int = 128,
        backbone: str = "cnn_bigru",
        dropout: float = 0.35,
        embedding_dim: int = 128,
    ):
        super().__init__()
        if backbone not in {"cnn_bigru", "bigru", "cnn"}:
            raise ValueError(f"unknown backbone {backbone}")
        self.backbone = backbone
        self.input_norm = nn.LayerNorm(in_dim)

        self.cnn: nn.Sequential | None = None
        gru_in = in_dim
        if backbone in {"cnn", "cnn_bigru"}:
            self.cnn = nn.Sequential(
                nn.Conv1d(in_dim, hidden, kernel_size=5, padding=2, bias=False),
                nn.BatchNorm1d(hidden),
                nn.ReLU(inplace=True),
                nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, bias=False),
                nn.BatchNorm1d(hidden),
                nn.ReLU(inplace=True),
            )
            gru_in = hidden

        self.gru: nn.GRU | None = None
        feat_dim = hidden
        if backbone in {"cnn_bigru", "bigru"}:
            self.gru = nn.GRU(
                gru_in, hidden // 2, num_layers=2, batch_first=True,
                bidirectional=True, dropout=dropout if hidden > 2 else 0.0,
            )
            feat_dim = hidden

        self.drop = nn.Dropout(dropout)
        self.embed = nn.Linear(feat_dim * 2, embedding_dim)
        self.classifier = nn.Linear(embedding_dim, n_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.input_norm(x)
        if self.cnn is not None:
            x = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        if self.gru is not None:
            x, _ = self.gru(x)
        pooled = torch.cat([x.mean(dim=1), x.amax(dim=1)], dim=-1)
        pooled = self.drop(pooled)
        emb = F.normalize(self.embed(pooled), p=2, dim=-1)
        logits = self.classifier(self.drop(emb))
        return logits, emb


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
