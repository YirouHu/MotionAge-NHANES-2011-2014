"""Binary-classification analysis helpers for experiment/tuning outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence

import torch

from src.training.evaluate import (
    prepare_binary_split_prediction_frames,
    prepare_binary_split_probabilities,
)
from src.utils.metrics import (
    binary_precision_recall_curve_rows,
    binary_roc_curve_rows,
    binary_threshold_metrics,
    binary_threshold_sweep,
    compute_all_metrics,
    select_binary_threshold,
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = list(rows[0].keys()) if rows else []
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        if rows:
            writer.writerows(rows)


def write_binary_analysis_artifacts(
    *,
    model: torch.nn.Module,
    loaders: dict[str, torch.utils.data.DataLoader],
    arrays: dict[str, dict[str, Any]],
    device: torch.device,
    metrics_dir: Path,
    probability_meta: dict[str, Any] | None = None,
    threshold_context: dict[str, Any] | None = None,
    threshold_metrics: Sequence[str] = ("balanced_accuracy", "f1"),
    selected_threshold: float | None = None,
    selected_threshold_metric: str | None = None,
    selected_threshold_score: float | None = None,
    threshold_selection_source: str | None = None,
    export_participant_predictions: bool = False,
    participant_id_column: str = "id",
) -> dict[str, Path]:
    """Write threshold-free and threshold-sensitive binary-analysis artifacts."""
    prepared = prepare_binary_split_probabilities(model, loaders, arrays, device)

    probability_metrics = {
        split_name: compute_all_metrics(targets, probs, task_type="binary_classification")
        for split_name, (probs, targets) in prepared.items()
    }
    probability_metrics["meta"] = {
        "task_type": "binary_classification",
        **(probability_meta or {}),
    }
    probability_path = metrics_dir / "binary_probability_metrics.json"
    _write_json(probability_path, probability_metrics)

    threshold_analysis: dict[str, Any] = {
        "selection_context": dict(threshold_context or {}),
        "threshold_selection_results": {},
    }
    threshold_sweep_path = metrics_dir / "val_threshold_sweep.csv"
    pr_curve_path = metrics_dir / "val_pr_curve.csv"
    roc_curve_path = metrics_dir / "val_roc_curve.csv"

    if "val" in prepared:
        val_probs, val_targets = prepared["val"]
        threshold_rows = binary_threshold_sweep(val_targets, val_probs)
        _write_csv(threshold_sweep_path, threshold_rows)
        threshold_analysis["validation_threshold_sweep_file"] = str(threshold_sweep_path)

        pr_rows = binary_precision_recall_curve_rows(val_targets, val_probs)
        _write_csv(pr_curve_path, pr_rows)
        threshold_analysis["validation_pr_curve_file"] = str(pr_curve_path)

        roc_rows = binary_roc_curve_rows(val_targets, val_probs)
        _write_csv(roc_curve_path, roc_rows)
        threshold_analysis["validation_roc_curve_file"] = str(roc_curve_path)

    if selected_threshold is not None:
        metric_name = str(selected_threshold_metric or "provided_threshold")
        threshold_analysis["threshold_selection_results"][metric_name] = {
            "threshold": float(selected_threshold),
            "validation_score_for_selection_metric": float(selected_threshold_score)
            if selected_threshold_score is not None
            else float("nan"),
            "threshold_selection_source": str(threshold_selection_source or "provided_threshold"),
            "splits": {},
        }
        for split_name, (probs, targets) in prepared.items():
            threshold_analysis["threshold_selection_results"][metric_name]["splits"][split_name] = {
                key: float(value)
                for key, value in binary_threshold_metrics(targets, probs, float(selected_threshold)).items()
            }
    elif "val" in prepared:
        for metric_name in threshold_metrics:
            threshold, score = select_binary_threshold(val_targets, val_probs, metric=str(metric_name))
            threshold_analysis["threshold_selection_results"][str(metric_name)] = {
                "threshold": float(threshold),
                "validation_score_for_selection_metric": float(score),
                "threshold_selection_source": str(threshold_selection_source or "validation"),
                "splits": {},
            }
            for split_name, (probs, targets) in prepared.items():
                threshold_analysis["threshold_selection_results"][str(metric_name)]["splits"][split_name] = {
                    key: float(value)
                    for key, value in binary_threshold_metrics(targets, probs, threshold).items()
                }

    threshold_path = metrics_dir / "binary_threshold_analysis.json"
    _write_json(threshold_path, threshold_analysis)

    artifact_paths = {
        "binary_probability_metrics": probability_path,
        "binary_threshold_analysis": threshold_path,
        "val_threshold_sweep": threshold_sweep_path,
        "val_pr_curve": pr_curve_path,
        "val_roc_curve": roc_curve_path,
    }
    if export_participant_predictions:
        prediction_frames = prepare_binary_split_prediction_frames(model, loaders, arrays, device)
        rows: list[dict[str, Any]] = []
        for split_name, frame in prediction_frames.items():
            for row in frame.itertuples(index=False):
                rows.append(
                    {
                        participant_id_column: int(row.id),
                        "split": str(split_name),
                        "target": int(row.target),
                        "probability": float(row.probability),
                    }
                )
        participant_predictions_path = metrics_dir / "participant_predictions.csv"
        _write_csv(participant_predictions_path, rows)
        artifact_paths["participant_predictions"] = participant_predictions_path

    return artifact_paths
