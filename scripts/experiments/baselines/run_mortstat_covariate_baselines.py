#!/usr/bin/env python3
"""Run fixed covariate-only mortality baselines."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.mortstat_activity_signal import (
    compute_gru_valid_split_ids,
    default_gru_population_reference_trial_dir,
)
from src.baselines.mortstat_covariates import default_baseline_specs, run_baseline
from src.data.splits import load_precomputed_id_splits

STUDY_ID = "mortstat_covariate_baselines_60m_core_v1"
STUDY_DIR = REPO_ROOT / "experiments" / "mortstat_covariate_baselines_60m" / "core_v1"
MANIFEST_PATH = STUDY_DIR / "study_manifest.json"
SUMMARY_CSV_PATH = STUDY_DIR / "study_summary.csv"
COMPARISON_CSV_PATH = STUDY_DIR / "comparison_with_existing_models.csv"
COMPARISON_MD_PATH = STUDY_DIR / "comparison_with_existing_models.md"
DEFAULT_SPLIT_DIR = REPO_ROOT / "data" / "splits" / "gru_mortstat_seed42"
DEFAULT_MATCH_GRU_TRIAL_DIR = default_gru_population_reference_trial_dir(REPO_ROOT)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fixed covariate-only mortality baselines.")
    parser.add_argument(
        "--variants",
        nargs="*",
        default=None,
        help="Optional subset of variant IDs to execute.",
    )
    parser.add_argument(
        "--split-dir",
        type=str,
        default=str(DEFAULT_SPLIT_DIR),
        help="Precomputed split directory shared with the comparison experiments.",
    )
    parser.add_argument(
        "--threshold-metric",
        type=str,
        default="balanced_accuracy",
        help="Validation metric used to select the reporting threshold.",
    )
    parser.add_argument(
        "--rerun-existing",
        action="store_true",
        help="Create fresh run directories even if a completed run already exists for a variant.",
    )
    parser.add_argument(
        "--match-gru-trial-dir",
        type=str,
        default=str(DEFAULT_MATCH_GRU_TRIAL_DIR),
        help="GRU trial used to define the activity-valid participant population for a fair comparison.",
    )
    return parser.parse_args()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def selected_specs(requested: list[str] | None) -> list[Any]:
    specs = list(default_baseline_specs())
    if not requested:
        return specs
    requested_set = set(requested)
    selected = [spec for spec in specs if spec.variant_id in requested_set]
    missing = sorted(requested_set.difference(spec.variant_id for spec in selected))
    if missing:
        raise ValueError(f"Unknown variant IDs: {missing}")
    return selected


def find_latest_completed_run(
    variant_dir: Path,
    *,
    expected_population_filter: dict[str, Any] | None = None,
) -> Path | None:
    if not variant_dir.exists():
        return None
    candidates: list[Path] = []
    for child in variant_dir.iterdir():
        if not child.is_dir():
            continue
        manifest_path = child / "run_manifest.json"
        if (child / "metrics" / "final_metrics_eval_only.json").exists() and manifest_path.exists():
            if expected_population_filter is not None:
                manifest = load_json(manifest_path)
                if manifest.get("population_filter") != expected_population_filter:
                    continue
            candidates.append(child)
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_cached_run(run_dir: Path) -> dict[str, Any]:
    manifest = load_json(run_dir / "run_manifest.json")
    metrics = load_json(run_dir / "metrics" / "final_metrics_eval_only.json")
    probability_metrics = load_json(run_dir / "metrics" / "binary_probability_metrics.json")
    return {
        "variant_id": manifest["variant_id"],
        "label": manifest["label"],
        "description": manifest["description"],
        "order": next(
            spec.order for spec in default_baseline_specs() if spec.variant_id == manifest["variant_id"]
        ),
        "output_dir": str(run_dir),
        "status": "completed",
        "feature_selection": manifest["feature_selection"],
        "population_filter": manifest.get("population_filter", {"mode": "full_precomputed_split"}),
        "split_counts": manifest["split_counts"],
        "pos_weight": manifest["pos_weight"],
        "metrics": metrics,
        "probability_metrics": probability_metrics,
        "selected_threshold": manifest["selected_threshold"],
        "selected_threshold_score": manifest["selected_threshold_score"],
    }


def build_summary_rows(variant_summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for variant in sorted(variant_summaries, key=lambda item: item["order"]):
        metrics = variant["metrics"]
        row = {
            "order": variant["order"],
            "variant_id": variant["variant_id"],
            "label": variant["label"],
            "status": variant["status"],
            "output_dir": variant["output_dir"],
            "feature_levels": json.dumps(variant["feature_selection"]["selected_feature_levels"]),
            "population_mode": str(variant["population_filter"].get("mode", "unknown")),
            "numeric_features": len(variant["feature_selection"]["numeric_columns"]),
            "categorical_features": len(variant["feature_selection"]["categorical_columns"]),
            "train_n": int(variant["split_counts"]["train"]["n_ids"]),
            "val_n": int(variant["split_counts"]["val"]["n_ids"]),
            "test_n": int(variant["split_counts"]["test"]["n_ids"]),
            "selected_threshold": float(variant["selected_threshold"]),
            "val_auroc": float(metrics["val"]["auroc"]),
            "val_auprc": float(metrics["val"]["auprc"]),
            "val_accuracy": float(metrics["val"]["accuracy"]),
            "val_balanced_accuracy": float(metrics["val"]["balanced_accuracy"]),
            "test_auroc": float(metrics["test"]["auroc"]),
            "test_auprc": float(metrics["test"]["auprc"]),
            "test_accuracy": float(metrics["test"]["accuracy"]),
            "test_balanced_accuracy": float(metrics["test"]["balanced_accuracy"]),
            "test_logloss": float(metrics["test"]["logloss"]),
            "test_brier": float(metrics["test"]["brier"]),
        }
        rows.append(row)
    return rows


def write_summary_csv(rows: list[dict[str, Any]]) -> None:
    SUMMARY_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        SUMMARY_CSV_PATH.write_text("", encoding="utf-8")
        return
    with SUMMARY_CSV_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_manifest(
    variant_summaries: list[dict[str, Any]],
    *,
    split_dir: str,
    threshold_metric: str,
    population_filter: dict[str, Any],
) -> dict[str, Any]:
    return {
        "study_id": STUDY_ID,
        "generated_at": datetime.now().astimezone().isoformat(),
        "study_dir": str(STUDY_DIR),
        "split_dir": split_dir,
        "threshold_metric": threshold_metric,
        "population_filter": population_filter,
        "variants": variant_summaries,
    }


def build_population_filter(
    *,
    split_dir: str,
    match_gru_trial_dir: str,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    original_split_ids = load_precomputed_id_splits(split_dir, id_column="SEQN")
    matched_split_ids, summary = compute_gru_valid_split_ids(match_gru_trial_dir)
    filtered_split_ids: dict[str, np.ndarray] = {}
    for split_name in ("train", "val", "test"):
        allowed_set = set(np.asarray(matched_split_ids[split_name]).tolist())
        filtered = [
            participant_id
            for participant_id in np.asarray(original_split_ids[split_name]).tolist()
            if participant_id in allowed_set
        ]
        filtered_split_ids[split_name] = np.asarray(filtered)

    population_filter = {
        "mode": "match_gru_valid_participants",
        "source_trial_dir": str(Path(match_gru_trial_dir).resolve()),
        "original_split_counts": {
            split_name: int(len(original_split_ids[split_name]))
            for split_name in ("train", "val", "test")
        },
        "matched_split_counts": {
            split_name: int(len(filtered_split_ids[split_name]))
            for split_name in ("train", "val", "test")
        },
        "windowing_summary": summary,
    }
    return filtered_split_ids, population_filter


def build_comparison_rows(
    variant_summaries: list[dict[str, Any]],
    *,
    population_filter: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for variant in sorted(variant_summaries, key=lambda item: item["order"]):
        metrics = variant["metrics"]
        rows.append(
            {
                "model_group": "covariate_only",
                "model_name": f"Logistic {variant['variant_id']}",
                "variant_id": variant["variant_id"],
                "source_path": str(Path(variant["output_dir"]) / "metrics" / "final_metrics_eval_only.json"),
                "population_mode": str(population_filter["mode"]),
                "val_n": int(variant["split_counts"]["val"]["n_ids"]),
                "test_n": int(variant["split_counts"]["test"]["n_ids"]),
                "val_auroc": float(metrics["val"]["auroc"]),
                "val_auprc": float(metrics["val"]["auprc"]),
                "val_logloss": float(metrics["val"]["logloss"]),
                "val_brier": float(metrics["val"]["brier"]),
                "val_accuracy": float(metrics["val"]["accuracy"]),
                "val_balanced_accuracy": float(metrics["val"]["balanced_accuracy"]),
                "val_precision": float(metrics["val"]["precision"]),
                "val_recall": float(metrics["val"]["recall"]),
                "val_f1": float(metrics["val"]["f1"]),
                "val_threshold": float(variant["selected_threshold"]),
                "test_auroc": float(metrics["test"]["auroc"]),
                "test_auprc": float(metrics["test"]["auprc"]),
                "test_logloss": float(metrics["test"]["logloss"]),
                "test_brier": float(metrics["test"]["brier"]),
                "test_accuracy": float(metrics["test"]["accuracy"]),
                "test_balanced_accuracy": float(metrics["test"]["balanced_accuracy"]),
                "test_precision": float(metrics["test"]["precision"]),
                "test_recall": float(metrics["test"]["recall"]),
                "test_f1": float(metrics["test"]["f1"]),
                "test_threshold": float(variant["selected_threshold"]),
            }
        )

    sequence_specs = [
        (
            "GRU activity_only",
            "gru_activity_only",
            REPO_ROOT / "experiments" / "gru_mortstat_60m" / "scratch_tuning",
        ),
        (
            "GRU activity_plus_l1_latefusion",
            "gru_l1_latefusion",
            REPO_ROOT / "experiments" / "gru_mortstat_covariates_60m" / "core_v1" / "level1_latefusion_scratch",
        ),
        (
            "GRU activity_plus_l1_residual",
            "gru_l1_residual",
            REPO_ROOT / "experiments" / "gru_mortstat_covariates_60m" / "core_v1" / "level1_residual_fusion_scratch",
        ),
    ]
    val_n = int(population_filter["matched_split_counts"]["val"])
    test_n = int(population_filter["matched_split_counts"]["test"])
    for model_name, variant_id, tuning_root in sequence_specs:
        metrics_path = _find_latest_sequence_metrics_path(tuning_root)
        if metrics_path is None:
            continue
        metrics = load_json(metrics_path)
        rows.append(
            {
                "model_group": "sequence_model",
                "model_name": model_name,
                "variant_id": variant_id,
                "source_path": str(metrics_path),
                "population_mode": str(population_filter["mode"]),
                "val_n": val_n,
                "test_n": test_n,
                "val_auroc": float(metrics["val"]["auroc"]),
                "val_auprc": float(metrics["val"]["auprc"]),
                "val_logloss": float(metrics["val"]["logloss"]),
                "val_brier": float(metrics["val"]["brier"]),
                "val_accuracy": float(metrics["val"]["accuracy"]),
                "val_balanced_accuracy": float(metrics["val"]["balanced_accuracy"]),
                "val_precision": float(metrics["val"]["precision"]),
                "val_recall": float(metrics["val"]["recall"]),
                "val_f1": float(metrics["val"]["f1"]),
                "val_threshold": float(metrics["meta"]["selected_threshold"]),
                "test_auroc": float(metrics["test"]["auroc"]),
                "test_auprc": float(metrics["test"]["auprc"]),
                "test_logloss": float(metrics["test"]["logloss"]),
                "test_brier": float(metrics["test"]["brier"]),
                "test_accuracy": float(metrics["test"]["accuracy"]),
                "test_balanced_accuracy": float(metrics["test"]["balanced_accuracy"]),
                "test_precision": float(metrics["test"]["precision"]),
                "test_recall": float(metrics["test"]["recall"]),
                "test_f1": float(metrics["test"]["f1"]),
                "test_threshold": float(metrics["meta"]["selected_threshold"]),
            }
        )
    return rows


def write_comparison_artifacts(rows: list[dict[str, Any]], *, population_filter: dict[str, Any]) -> None:
    if not rows:
        return
    COMPARISON_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with COMPARISON_CSV_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    header = [
        "# Mortality Model Comparison",
        "",
        "Labeling: `I(mortstat = 1 and permth_int <= 60)`",
        "",
        f"Population mode: `{population_filter['mode']}`",
        "",
        "Matched split counts:",
        "",
        f"- train: `{population_filter['matched_split_counts']['train']}`",
        f"- val: `{population_filter['matched_split_counts']['val']}`",
        f"- test: `{population_filter['matched_split_counts']['test']}`",
        "",
        f"Source CSV: `{COMPARISON_CSV_PATH.relative_to(REPO_ROOT)}`",
        "",
        "| Model | Test AUPRC | Test AUROC | Test Accuracy | Test Bal Acc | Threshold |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    display_rows = sorted(rows, key=lambda row: float(row["test_auprc"]), reverse=True)
    for row in display_rows:
        header.append(
            f"| {row['model_name']} | {float(row['test_auprc']):.4f} | {float(row['test_auroc']):.4f} | "
            f"{float(row['test_accuracy']):.4f} | {float(row['test_balanced_accuracy']):.4f} | {float(row['test_threshold']):.4f} |"
        )
    COMPARISON_MD_PATH.write_text("\n".join(header) + "\n", encoding="utf-8")


def _find_latest_sequence_trial_dir(tuning_root: Path) -> Path | None:
    if not tuning_root.exists():
        return None
    candidates = [
        candidate.parent.parent
        for candidate in tuning_root.rglob("metrics/final_metrics_eval_only.json")
        if candidate.parent.parent.name.startswith("trial_")
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _find_rank1_topk_metrics_path(tuning_root: Path) -> Path | None:
    """Return the rank-1 post-eval metrics file when a tuning run saved top-k summaries."""
    if not tuning_root.exists():
        return None

    summaries = sorted(
        tuning_root.rglob("topk_eval_summary.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for summary_path in summaries:
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, list):
            continue
        for row in payload:
            if not isinstance(row, dict) or int(row.get("rank", -1)) != 1:
                continue
            metrics_file = row.get("metrics_file")
            if not metrics_file:
                continue
            metrics_path = Path(metrics_file)
            if metrics_path.exists():
                return metrics_path
    return None


def _find_latest_sequence_metrics_path(tuning_root: Path) -> Path | None:
    metrics_path = _find_rank1_topk_metrics_path(tuning_root)
    if metrics_path is not None:
        return metrics_path
    trial_dir = _find_latest_sequence_trial_dir(tuning_root)
    if trial_dir is None:
        return None
    return trial_dir / "metrics" / "final_metrics_eval_only.json"


def main() -> None:
    args = parse_args()
    STUDY_DIR.mkdir(parents=True, exist_ok=True)
    split_dir = str(Path(args.split_dir).resolve())
    matched_split_ids, population_filter = build_population_filter(
        split_dir=split_dir,
        match_gru_trial_dir=str(Path(args.match_gru_trial_dir).resolve()),
    )
    variant_summaries: list[dict[str, Any]] = []

    for spec in selected_specs(args.variants):
        variant_dir = STUDY_DIR / spec.variant_id
        existing = None if args.rerun_existing else find_latest_completed_run(
            variant_dir,
            expected_population_filter=population_filter,
        )
        if existing is not None:
            summary = summarize_cached_run(existing)
        else:
            run_name = f"seed42_{datetime.now().strftime('%Y%m%d%H%M%S')}"
            run_dir = variant_dir / run_name
            summary = run_baseline(
                spec,
                split_dir=split_dir,
                output_dir=run_dir,
                split_ids=matched_split_ids,
                population_filter=population_filter,
                threshold_metric=args.threshold_metric,
            )
        variant_summaries.append(summary)
        write_json(
            MANIFEST_PATH,
            build_manifest(
                variant_summaries,
                split_dir=split_dir,
                threshold_metric=args.threshold_metric,
                population_filter=population_filter,
            ),
        )
        write_summary_csv(build_summary_rows(variant_summaries))

    write_json(
        MANIFEST_PATH,
        build_manifest(
            variant_summaries,
            split_dir=split_dir,
            threshold_metric=args.threshold_metric,
            population_filter=population_filter,
        ),
    )
    write_summary_csv(build_summary_rows(variant_summaries))
    write_comparison_artifacts(
        build_comparison_rows(variant_summaries, population_filter=population_filter),
        population_filter=population_filter,
    )
    print(f"Study manifest: {MANIFEST_PATH}")
    print(f"Study summary: {SUMMARY_CSV_PATH}")
    print(f"Comparison CSV: {COMPARISON_CSV_PATH}")
    print(f"Comparison markdown: {COMPARISON_MD_PATH}")


if __name__ == "__main__":
    main()
