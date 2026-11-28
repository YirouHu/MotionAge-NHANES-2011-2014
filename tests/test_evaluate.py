"""Unit tests for evaluation helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from src.data.dataset import FitbitSequenceDataset
from src.training.evaluate import aggregate_to_participant, align_meta_to_predictions, evaluate_all_splits


class _FirstStepLogitModel(torch.nn.Module):
    def forward(self, intensity, hour_idx, day_idx, mask):  # type: ignore[override]
        return intensity[:, 0]


def test_align_meta_to_predictions_accepts_exact_length() -> None:
    meta = pd.DataFrame({"id": [101, 101, 102], "start_idx": [0, 2, 0], "end_idx": [2, 4, 2]})

    aligned = align_meta_to_predictions(meta, sample_count=3)

    assert aligned.equals(meta)


def test_align_meta_to_predictions_slices_prefix_when_allowed() -> None:
    meta = pd.DataFrame({"id": [101, 101, 102, 102], "start_idx": [0, 2, 0, 2], "end_idx": [2, 4, 2, 4]})

    aligned = align_meta_to_predictions(meta, sample_count=3, allow_prefix=True)

    assert len(aligned) == 3
    assert aligned["id"].tolist() == [101, 101, 102]
    assert aligned.index.tolist() == [0, 1, 2]


def test_aggregate_to_participant_rejects_unaligned_metadata() -> None:
    preds = np.asarray([0.2, 0.4, 0.8], dtype=np.float32)
    targets = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
    meta = pd.DataFrame({"id": [101, 101, 102, 102], "start_idx": [0, 2, 0, 2], "end_idx": [2, 4, 2, 4]})

    with pytest.raises(ValueError, match="Window metadata length must match"):
        aggregate_to_participant(preds, targets, meta)


def test_evaluate_all_splits_uses_provided_threshold_without_validation_split() -> None:
    dataset = FitbitSequenceDataset(
        intensity=np.asarray(
            [
                [2.0, 0.0],
                [-2.0, 0.0],
                [1.0, 0.0],
                [-1.0, 0.0],
            ],
            dtype=np.float32,
        ),
        hour_idx=np.zeros((4, 2), dtype=np.int64),
        day_idx=np.zeros((4, 2), dtype=np.int64),
        mask=np.ones((4, 2), dtype=np.float32),
        targets=np.asarray([1.0, 0.0, 1.0, 0.0], dtype=np.float32),
    )
    train_loader = DataLoader(dataset, batch_size=2, shuffle=False)
    test_loader = DataLoader(dataset, batch_size=2, shuffle=False)
    model = _FirstStepLogitModel()

    results = evaluate_all_splits(
        model,
        {"train": train_loader, "test": test_loader},
        {"train": {"meta": None}, "test": {"meta": None}},
        torch.device("cpu"),
        task_type="binary_classification",
        threshold_metric="balanced_accuracy",
        selected_threshold=0.7,
        selected_threshold_score=0.83,
        threshold_selection_source="winner_validation_selected_threshold",
    )

    assert results["meta"]["selected_threshold"] == 0.7
    assert results["meta"]["selected_threshold_score"] == 0.83
    assert results["meta"]["threshold_selection_source"] == "winner_validation_selected_threshold"
    assert results["train"]["threshold"] == 0.7
    assert results["test"]["threshold"] == 0.7
