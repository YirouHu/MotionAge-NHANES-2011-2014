"""Helpers for converting dataloader batches into model forward kwargs."""

from __future__ import annotations

from typing import Any

import torch


def build_model_inputs(
    batch: dict[str, Any],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Move a batch to device and keep optional static covariates when present."""
    inputs = {
        "intensity": batch["intensity"].to(device),
        "hour_idx": batch["hour_idx"].to(device),
        "day_idx": batch["day_idx"].to(device),
        "mask": batch["mask"].to(device),
    }
    for key in ("static_num", "static_cat", "static_num_missing"):
        if key in batch:
            inputs[key] = batch[key].to(device)
    return inputs
