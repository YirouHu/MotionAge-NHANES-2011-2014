"""Shared mask-aware recurrent models for participant-level age regression."""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn

RecurrentType = Literal["gru", "lstm"]


class MaskedRecurrentRegressor(nn.Module):
    """
    Recurrent encoder with categorical time embeddings and masked temporal pooling.

    Inputs:
        intensity: float tensor [B, T]
        hour_idx: long tensor [B, T], expected 0..23
        day_idx: long tensor [B, T], expected 0..6
        mask: float tensor [B, T], 1=valid timestep, 0=ignore
    """

    def __init__(
        self,
        recurrent_type: RecurrentType,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.0,
        hour_emb_dim: int = 8,
        day_emb_dim: int = 4,
    ) -> None:
        super().__init__()

        recurrent_type = recurrent_type.lower()
        if recurrent_type not in {"gru", "lstm"}:
            raise ValueError(f"Unsupported recurrent_type '{recurrent_type}'. Expected one of: gru, lstm.")

        input_size = 1 + hour_emb_dim + day_emb_dim
        self.recurrent_type = recurrent_type

        self.hour_embedding = nn.Embedding(num_embeddings=24, embedding_dim=hour_emb_dim)
        self.day_embedding = nn.Embedding(num_embeddings=7, embedding_dim=day_emb_dim)

        recurrent_cls: type[nn.Module]
        if recurrent_type == "gru":
            recurrent_cls = nn.GRU
        else:
            recurrent_cls = nn.LSTM

        self.recurrent = recurrent_cls(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(
        self,
        intensity: torch.Tensor,
        hour_idx: torch.Tensor,
        day_idx: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        intensity = intensity.unsqueeze(-1)  # [B,T,1]
        hour_emb = self.hour_embedding(hour_idx)
        day_emb = self.day_embedding(day_idx)

        z = torch.cat([intensity, hour_emb, day_emb], dim=-1)
        h_seq, _ = self.recurrent(z)  # [B,T,H]

        # Mask-aware mean pooling over timesteps.
        mask = mask.unsqueeze(-1)
        masked_h = h_seq * mask
        denom = mask.sum(dim=1).clamp(min=1.0)
        h_agg = masked_h.sum(dim=1) / denom

        return self.head(h_agg).squeeze(-1)
