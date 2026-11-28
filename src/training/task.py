"""Task-type helpers for shared training and evaluation code."""

from __future__ import annotations

from typing import Any, Literal

TaskType = Literal["regression", "binary_classification"]

REGRESSION: TaskType = "regression"
BINARY_CLASSIFICATION: TaskType = "binary_classification"
_BINARY_SELECTION_METRIC_DIRECTIONS: dict[str, Literal["minimize", "maximize"]] = {
    "auroc": "maximize",
    "auprc": "maximize",
    "logloss": "minimize",
    "brier": "minimize",
}


def resolve_task_type(config: dict[str, Any]) -> TaskType:
    """Resolve task type from config, defaulting to regression for backward compatibility."""
    task_cfg = config.get("task")
    if not isinstance(task_cfg, dict):
        return REGRESSION

    raw = str(task_cfg.get("type", REGRESSION)).strip().lower()
    if raw in {"regression", "continuous"}:
        return REGRESSION
    if raw in {"binary", "binary_classification", "classification"}:
        return BINARY_CLASSIFICATION
    raise ValueError(f"Unsupported task.type '{raw}'.")


def is_binary_classification(config: dict[str, Any]) -> bool:
    return resolve_task_type(config) == BINARY_CLASSIFICATION


def selection_metric_name(config: dict[str, Any]) -> str:
    """Primary validation metric used for checkpointing and tuning."""
    if is_binary_classification(config):
        task_cfg = config.get("task")
        if not isinstance(task_cfg, dict):
            return "auroc"
        metric = str(task_cfg.get("selection_metric", "auroc")).strip().lower()
        if metric not in _BINARY_SELECTION_METRIC_DIRECTIONS:
            raise ValueError(
                f"Unsupported binary task.selection_metric '{metric}'. "
                f"Choose one of: {sorted(_BINARY_SELECTION_METRIC_DIRECTIONS)}."
            )
        return metric
    return "mae"


def selection_metric_direction(config: dict[str, Any]) -> Literal["minimize", "maximize"]:
    if is_binary_classification(config):
        return _BINARY_SELECTION_METRIC_DIRECTIONS[selection_metric_name(config)]
    return "minimize"


def scheduler_mode(config: dict[str, Any]) -> Literal["min", "max"]:
    if is_binary_classification(config):
        return "max" if selection_metric_direction(config) == "maximize" else "min"
    return "min"


def threshold_metric_name(config: dict[str, Any]) -> str:
    """Threshold-selection utility for binary tasks."""
    task_cfg = config.get("task")
    if not isinstance(task_cfg, dict):
        return "balanced_accuracy"
    return str(task_cfg.get("threshold_metric", "balanced_accuracy"))
