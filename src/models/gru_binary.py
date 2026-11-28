"""Mask-aware GRU model for participant-level binary classification."""

from __future__ import annotations

import torch
from torch import nn


class MaskedGRUClassifier(nn.Module):
    """GRU encoder with masked temporal pooling and a single-logit classifier head."""

    def __init__(
        self,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.0,
        hour_emb_dim: int = 8,
        day_emb_dim: int = 4,
    ) -> None:
        super().__init__()

        input_size = 1 + hour_emb_dim + day_emb_dim
        self.hour_embedding = nn.Embedding(num_embeddings=24, embedding_dim=hour_emb_dim)
        self.day_embedding = nn.Embedding(num_embeddings=7, embedding_dim=day_emb_dim)
        self.recurrent = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # Keep a different module name from the age regressor so checkpoint warm-start
        # reuses the encoder without accidentally reusing the regression head.
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(
        self,
        intensity: torch.Tensor,
        hour_idx: torch.Tensor,
        day_idx: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        intensity = intensity.unsqueeze(-1)
        hour_emb = self.hour_embedding(hour_idx)
        day_emb = self.day_embedding(day_idx)

        z = torch.cat([intensity, hour_emb, day_emb], dim=-1)
        h_seq, _ = self.recurrent(z)

        pool_mask = mask.unsqueeze(-1)
        masked_h = h_seq * pool_mask
        denom = pool_mask.sum(dim=1).clamp(min=1.0)
        pooled = masked_h.sum(dim=1) / denom
        return self.classifier(pooled).squeeze(-1)
