"""Model evaluation with optional participant-level aggregation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch

from src.training.model_inputs import build_model_inputs
from src.utils.metrics import compute_all_metrics, logits_to_probabilities, select_binary_threshold


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    limit_batches: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference on a DataLoader and return (predictions, targets)."""
    model.eval()
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for batch_idx, batch in enumerate(loader):
        if limit_batches is not None and batch_idx >= limit_batches:
            break
        pred = model(**build_model_inputs(batch, device))
        all_preds.append(pred.cpu().numpy())
        all_targets.append(batch["y"].numpy())

    return np.concatenate(all_preds), np.concatenate(all_targets)


def aggregate_to_participant(
    preds: np.ndarray,
    targets: np.ndarray,
    meta: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Average per-window predictions back to participant level."""
    preds_arr = np.asarray(preds).reshape(-1)
    targets_arr = np.asarray(targets).reshape(-1)
    if preds_arr.shape[0] != targets_arr.shape[0]:
        raise ValueError(
            "Predictions and targets must have the same length for participant aggregation "
            f"(got preds={preds_arr.shape[0]}, targets={targets_arr.shape[0]})."
        )

    aligned_meta = align_meta_to_predictions(meta, preds_arr.shape[0])
    df = pd.DataFrame({"pred": preds_arr, "target": targets_arr, "id": aligned_meta["id"].values})
    grouped = df.groupby("id").agg({"pred": "mean", "target": "first"}).reset_index()
    return grouped["pred"].values, grouped["target"].values


def align_meta_to_predictions(
    meta: pd.DataFrame,
    sample_count: int,
    *,
    allow_prefix: bool = False,
) -> pd.DataFrame:
    """Align window metadata to the number of predicted samples."""
    if sample_count < 0:
        raise ValueError(f"sample_count must be non-negative, got {sample_count}.")

    meta_len = len(meta)
    if meta_len == sample_count:
        return meta
    if allow_prefix and meta_len > sample_count:
        return meta.iloc[:sample_count].reset_index(drop=True).copy()

    raise ValueError(
        "Window metadata length must match the number of predictions "
        f"(got meta={meta_len}, predictions={sample_count}, allow_prefix={allow_prefix})."
    )


def evaluate_split(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    meta: pd.DataFrame | None = None,
    *,
    task_type: str = "regression",
    threshold: float | None = None,
) -> dict[str, float]:
    """Predict + compute metrics. Aggregates to participant if meta is provided."""
    preds, targets = predict(model, loader, device)
    if task_type == "binary_classification":
        preds = logits_to_probabilities(preds)
    if meta is not None and len(meta) > 0:
        preds, targets = aggregate_to_participant(preds, targets, meta)
    return compute_all_metrics(targets, preds, task_type=task_type, threshold=threshold)


def prepare_binary_split_probabilities(
    model: torch.nn.Module,
    loaders: dict[str, torch.utils.data.DataLoader],
    arrays: dict[str, dict[str, Any]],
    device: torch.device,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Predict binary probabilities for each split and aggregate to participant level when needed."""
    prepared: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for split_name, loader in loaders.items():
        preds, targets = predict(model, loader, device)
        probs = logits_to_probabilities(preds)
        meta = arrays[split_name].get("meta")
        if meta is not None and len(meta) > 0:
            probs, targets = aggregate_to_participant(probs, targets, meta)
        prepared[split_name] = (probs, targets)
    return prepared


def prepare_binary_split_prediction_frames(
    model: torch.nn.Module,
    loaders: dict[str, torch.utils.data.DataLoader],
    arrays: dict[str, dict[str, Any]],
    device: torch.device,
) -> dict[str, pd.DataFrame]:
    """Prepare per-split participant-level probability frames for binary tasks."""
    prepared: dict[str, pd.DataFrame] = {}
    for split_name, loader in loaders.items():
        preds, targets = predict(model, loader, device)
        probs = logits_to_probabilities(preds).reshape(-1)
        targets_arr = np.asarray(targets).reshape(-1)
        meta = arrays[split_name].get("meta")
        if meta is not None and len(meta) > 0:
            aligned = align_meta_to_predictions(meta, probs.shape[0])
            frame = pd.DataFrame(
                {
                    "id": aligned["id"].to_numpy(),
                    "probability": probs,
                    "target": targets_arr,
                }
            )
            frame = frame.groupby("id", as_index=False).agg(
                probability=("probability", "mean"),
                target=("target", "first"),
            )
        else:
            frame = pd.DataFrame(
                {
                    "id": np.arange(probs.shape[0], dtype=np.int64),
                    "probability": probs,
                    "target": targets_arr,
                }
            )
        frame["split"] = split_name
        prepared[split_name] = frame
    return prepared


def evaluate_all_splits(
    model: torch.nn.Module,
    loaders: dict[str, torch.utils.data.DataLoader],
    arrays: dict[str, dict[str, Any]],
    device: torch.device,
    *,
    task_type: str = "regression",
    threshold_metric: str = "balanced_accuracy",
    selected_threshold: float | None = None,
    selected_threshold_score: float | None = None,
    threshold_selection_source: str | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate on train/val/test and return nested metrics dict."""
    if task_type != "binary_classification":
        results: dict[str, dict[str, float]] = {}
        for split_name, loader in loaders.items():
            meta = arrays[split_name].get("meta")
            results[split_name] = evaluate_split(model, loader, device, meta=meta, task_type=task_type)
        return results

    prepared = prepare_binary_split_probabilities(model, loaders, arrays, device)

    threshold = 0.5
    threshold_score = float("nan")
    selection_source = threshold_selection_source or "default_0.5"
    if selected_threshold is not None:
        threshold = float(selected_threshold)
        if selected_threshold_score is not None:
            threshold_score = float(selected_threshold_score)
        selection_source = threshold_selection_source or "provided_threshold"
    elif "val" in prepared:
        threshold, threshold_score = select_binary_threshold(
            prepared["val"][1],
            prepared["val"][0],
            metric=threshold_metric,
        )
        selection_source = threshold_selection_source or "validation"

    results = {
        split_name: compute_all_metrics(targets, probs, task_type=task_type, threshold=threshold)
        for split_name, (probs, targets) in prepared.items()
    }
    results["meta"] = {
        "task_type": task_type,
        "threshold_metric": threshold_metric,
        "selected_threshold": float(threshold),
        "selected_threshold_score": float(threshold_score),
        "threshold_selection_source": str(selection_source),
    }
    return results
