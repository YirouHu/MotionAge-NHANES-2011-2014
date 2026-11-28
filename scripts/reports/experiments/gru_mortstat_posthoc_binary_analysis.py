"""Generate post-hoc binary-analysis artifacts for a gru_mortstat tuning run.

This script does not retrain models. It reuses existing tuning artifacts:
  - tuning_summary.json
  - trial_<n>/config.yaml
  - trial_<n>/checkpoints/best_model.pt

Outputs:
  - <tuning_dir>/binary_model_selection_summary.json
  - <tuning_dir>/posthoc_model_selection_summary.json
  - <tuning_dir>/trial_<winner>/metrics/binary_probability_metrics.json
  - <tuning_dir>/trial_<winner>/metrics/posthoc_probability_metrics.json
  - <tuning_dir>/trial_<winner>/metrics/binary_threshold_analysis.json
  - <tuning_dir>/trial_<winner>/metrics/posthoc_threshold_comparison.json
  - <tuning_dir>/trial_<winner>/metrics/val_threshold_sweep.csv
  - <tuning_dir>/trial_<winner>/metrics/val_pr_curve.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from src.training.data_pipeline import (  # noqa: E402
    apply_data_artifacts_to_config,
    build_all_dataloaders,
    build_eval_dataloaders,
    load_and_merge,
    split_ids,
)
from src.training.evaluate import aggregate_to_participant, predict  # noqa: E402
from src.training.trainer import build_model, get_device  # noqa: E402
from src.utils.config import load_yaml_config  # noqa: E402
from src.utils.metrics import (  # noqa: E402
    binary_threshold_metrics,
    compute_all_metrics,
    logits_to_probabilities,
    select_binary_threshold,
)

DEFAULT_TUNING_ROOT = "experiments/gru_mortstat_60m/scratch_tuning"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_latest_tuning_dir(root: Path) -> Path:
    candidates = [path for path in root.iterdir() if path.is_dir() and (path / "optuna.db").exists()]
    if not candidates:
        raise FileNotFoundError(f"No tuning runs with optuna.db found under {root}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def load_completed_trials(tuning_dir: Path) -> pd.DataFrame:
    df = pd.DataFrame(load_json(tuning_dir / "tuning_summary.json"))
    if df.empty:
        raise ValueError(f"Completed-trial summary is empty in {tuning_dir}")
    return df


def sort_trials(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    if metric not in df.columns:
        raise KeyError(f"Metric '{metric}' not found in tuning summary columns: {list(df.columns)}")
    ascending = metric in {"val_logloss"}
    secondary = "objective_value" if metric != "objective_value" else "val_auprc"
    secondary_ascending = secondary in {"val_logloss"}
    return df.sort_values([metric, secondary], ascending=[ascending, secondary_ascending]).reset_index(drop=True)


def prepare_split_predictions(trial_dir: Path) -> tuple[dict[str, Any], dict[str, tuple[np.ndarray, np.ndarray]]]:
    config = load_yaml_config(trial_dir / "config.yaml")
    device = get_device(config)
    df = load_and_merge(config)
    id_splits = split_ids(df, config)
    data = build_all_dataloaders(df, id_splits, config, device_is_cuda=device.type == "cuda")
    config = apply_data_artifacts_to_config(config, data.get("artifacts", {}))
    arrays = data["arrays"]
    eval_loaders = build_eval_dataloaders(arrays, config, device_is_cuda=device.type == "cuda")

    model = build_model(config).to(device)
    raw_ckpt = torch.load(trial_dir / "checkpoints" / "best_model.pt", map_location=device, weights_only=True)
    state = raw_ckpt["model_state_dict"] if isinstance(raw_ckpt, dict) and "model_state_dict" in raw_ckpt else raw_ckpt
    model.load_state_dict(state, strict=True)

    prepared: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for split_name in ("train", "val", "test"):
        preds, targets = predict(model, eval_loaders[split_name], device)
        probs = logits_to_probabilities(preds)
        meta = arrays[split_name].get("meta")
        if meta is not None and len(meta) > 0:
            probs, targets = aggregate_to_participant(probs, targets, meta)
        prepared[split_name] = (probs, targets)

    return config, prepared


def save_csv(path: Path, rows: list[dict[str, float]]) -> None:
    if not rows:
        raise ValueError(f"No rows to save for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate post-hoc binary-analysis artifacts for a gru_mortstat tuning run.")
    parser.add_argument(
        "--tuning-dir",
        type=str,
        default=None,
        help="Path to a tuning run directory. Defaults to the latest run under experiments/gru_mortstat/scratch_tuning.",
    )
    parser.add_argument(
        "--ranking-metric",
        type=str,
        default="val_auprc",
        choices=["val_auprc", "objective_value", "val_logloss"],
        help="Metric used to pick the post-hoc research winner.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="How many top trials to record in summary tables.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    if args.tuning_dir:
        tuning_dir = (repo_root / args.tuning_dir).resolve()
    else:
        tuning_dir = resolve_latest_tuning_dir((repo_root / DEFAULT_TUNING_ROOT).resolve())

    if not tuning_dir.exists():
        raise FileNotFoundError(f"Tuning dir does not exist: {tuning_dir}")

    tuning_df = load_completed_trials(tuning_dir)
    by_auroc = sort_trials(tuning_df, "objective_value")
    by_auprc = sort_trials(tuning_df, "val_auprc")
    by_logloss = sort_trials(tuning_df, "val_logloss")

    ranking_map = {
        "objective_value": ("val_auroc", by_auroc),
        "val_auprc": ("val_auprc", by_auprc),
        "val_logloss": ("val_logloss", by_logloss),
    }
    ranking_label, ranked_df = ranking_map[args.ranking_metric]
    analysis_trial = int(ranked_df.iloc[0]["trial"])

    selection_summary = {
        "run_dir": str(tuning_dir),
        "completed_trials": int(len(tuning_df)),
        "official_selection_metric": "val_auroc",
        "posthoc_primary_model_ranking_metric": ranking_label,
        "analysis_trial": analysis_trial,
        "winner_by_val_auroc": {
            "trial": int(by_auroc.iloc[0]["trial"]),
            "val_auroc": float(by_auroc.iloc[0]["objective_value"]),
            "val_auprc": float(by_auroc.iloc[0]["val_auprc"]),
            "val_logloss": float(by_auroc.iloc[0]["val_logloss"]),
        },
        "winner_by_val_auprc": {
            "trial": int(by_auprc.iloc[0]["trial"]),
            "val_auroc": float(by_auprc.iloc[0]["objective_value"]),
            "val_auprc": float(by_auprc.iloc[0]["val_auprc"]),
            "val_logloss": float(by_auprc.iloc[0]["val_logloss"]),
        },
        "winner_by_val_logloss": {
            "trial": int(by_logloss.iloc[0]["trial"]),
            "val_auroc": float(by_logloss.iloc[0]["objective_value"]),
            "val_auprc": float(by_logloss.iloc[0]["val_auprc"]),
            "val_logloss": float(by_logloss.iloc[0]["val_logloss"]),
        },
        "top_trials_by_val_auprc": [
            {
                "rank": idx + 1,
                "trial": int(row["trial"]),
                "val_auroc": float(row["objective_value"]),
                "val_auprc": float(row["val_auprc"]),
                "val_logloss": float(row["val_logloss"]),
            }
            for idx, row in by_auprc.head(args.top_k).iterrows()
        ],
    }
    for summary_name in ("binary_model_selection_summary.json", "posthoc_model_selection_summary.json"):
        (tuning_dir / summary_name).write_text(json.dumps(selection_summary, indent=2), encoding="utf-8")

    trial_dir = tuning_dir / f"trial_{analysis_trial}"
    if not trial_dir.exists():
        raise FileNotFoundError(f"Selected analysis trial directory does not exist: {trial_dir}")

    config, prepared = prepare_split_predictions(trial_dir)
    probability_metrics = {
        split_name: compute_all_metrics(targets, probs, task_type="binary_classification")
        for split_name, (probs, targets) in prepared.items()
    }
    probability_metrics["meta"] = {
        "task_type": "binary_classification",
        "analysis_trial": analysis_trial,
        "posthoc_primary_model_ranking_metric": ranking_label,
        "original_threshold_metric": str(config.get("task", {}).get("threshold_metric", "balanced_accuracy")),
    }
    for metrics_name in ("binary_probability_metrics.json", "posthoc_probability_metrics.json"):
        (trial_dir / "metrics" / metrics_name).write_text(json.dumps(probability_metrics, indent=2), encoding="utf-8")

    val_probs, val_targets = prepared["val"]
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], np.asarray(val_probs).reshape(-1))))
    threshold_rows: list[dict[str, float]] = []
    for threshold in candidates:
        metrics = binary_threshold_metrics(val_targets, val_probs, float(threshold))
        threshold_rows.append(
            {
                "threshold": float(threshold),
                "accuracy": float(metrics["accuracy"]),
                "balanced_accuracy": float(metrics["balanced_accuracy"]),
                "precision": float(metrics["precision"]),
                "recall": float(metrics["recall"]),
                "f1": float(metrics["f1"]),
            }
        )
    threshold_rows.sort(key=lambda row: row["threshold"])
    save_csv(trial_dir / "metrics" / "val_threshold_sweep.csv", threshold_rows)

    precision, recall, thresholds = precision_recall_curve(np.asarray(val_targets).reshape(-1), np.asarray(val_probs).reshape(-1))
    pr_rows: list[dict[str, float]] = []
    for idx in range(len(precision)):
        pr_rows.append(
            {
                "precision": float(precision[idx]),
                "recall": float(recall[idx]),
                "threshold": float(thresholds[idx]) if idx < len(thresholds) else float("nan"),
            }
        )
    save_csv(trial_dir / "metrics" / "val_pr_curve.csv", pr_rows)

    threshold_selection_results: dict[str, Any] = {}
    for metric_name in ("balanced_accuracy", "f1"):
        threshold, score = select_binary_threshold(val_targets, val_probs, metric=metric_name)
        threshold_selection_results[metric_name] = {
            "threshold": float(threshold),
            "validation_score_for_selection_metric": float(score),
            "splits": {},
        }
        for split_name, (probs, targets) in prepared.items():
            threshold_selection_results[metric_name]["splits"][split_name] = {
                key: float(value)
                for key, value in binary_threshold_metrics(targets, probs, threshold).items()
            }

    threshold_summary = {
        "trial": analysis_trial,
        "selection_context": {
            "official_checkpoint_selection_metric": "val_auroc",
            "posthoc_primary_model_ranking_metric": ranking_label,
            "original_threshold_metric_in_run": str(config.get("task", {}).get("threshold_metric", "balanced_accuracy")),
        },
        "threshold_selection_results": threshold_selection_results,
        "validation_threshold_sweep_file": str(trial_dir / "metrics" / "val_threshold_sweep.csv"),
        "validation_pr_curve_file": str(trial_dir / "metrics" / "val_pr_curve.csv"),
    }
    for threshold_name in ("binary_threshold_analysis.json", "posthoc_threshold_comparison.json"):
        (trial_dir / "metrics" / threshold_name).write_text(json.dumps(threshold_summary, indent=2), encoding="utf-8")

    print(f"Selection summary: {tuning_dir / 'binary_model_selection_summary.json'}")
    print(f"Probability metrics: {trial_dir / 'metrics' / 'binary_probability_metrics.json'}")
    print(f"Threshold comparison: {trial_dir / 'metrics' / 'binary_threshold_analysis.json'}")
    print(f"Threshold sweep CSV: {trial_dir / 'metrics' / 'val_threshold_sweep.csv'}")
    print(f"PR curve CSV: {trial_dir / 'metrics' / 'val_pr_curve.csv'}")


if __name__ == "__main__":
    main()
