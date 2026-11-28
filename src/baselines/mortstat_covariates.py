"""Covariate-only mortality baseline utilities."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression

from src.data.splits import load_precomputed_id_splits
from src.preprocessing.covariates import (
    StaticCovariatePreprocessor,
    build_static_covariate_table,
    fit_static_covariate_preprocessor,
    transform_static_covariates,
)
from src.utils.metrics import (
    binary_precision_recall_curve_rows,
    binary_threshold_metrics,
    binary_threshold_sweep,
    compute_all_metrics,
    select_binary_threshold,
)


FeatureMode = Literal["age_only", "metadata"]


@dataclass(frozen=True)
class BaselineSpec:
    """Fixed covariate-only mortality baseline variant."""

    variant_id: str
    label: str
    description: str
    parquet_path: str
    metadata_path: str
    feature_mode: FeatureMode
    order: int


@dataclass(frozen=True)
class FeatureSelection:
    """Resolved feature columns for a baseline."""

    id_column: str
    target_column: str
    numeric_columns: list[str]
    categorical_columns: list[str]
    selected_feature_levels: list[int]
    source_parquet: str
    source_metadata_path: str


def default_baseline_specs() -> tuple[BaselineSpec, ...]:
    """Return the fixed baseline family."""
    base_dir = "data/processed/nhanes_mortality_covariates"
    return (
        BaselineSpec(
            variant_id="age_only",
            label="Age only",
            description="Participant-level logistic regression using only RIDAGEYR.",
            parquet_path=f"{base_dir}/nhanes_mortality_covariates_l1.parquet",
            metadata_path=f"{base_dir}/metadata_l1.yaml",
            feature_mode="age_only",
            order=1,
        ),
        BaselineSpec(
            variant_id="age_plus_l1",
            label="Age + L1",
            description="Participant-level logistic regression using age plus level-1 mortality covariates.",
            parquet_path=f"{base_dir}/nhanes_mortality_covariates_l1.parquet",
            metadata_path=f"{base_dir}/metadata_l1.yaml",
            feature_mode="metadata",
            order=2,
        ),
        BaselineSpec(
            variant_id="age_plus_l12",
            label="Age + L1+2",
            description="Participant-level logistic regression using age plus level-1+2 mortality covariates.",
            parquet_path=f"{base_dir}/nhanes_mortality_covariates_l12.parquet",
            metadata_path=f"{base_dir}/metadata_l12.yaml",
            feature_mode="metadata",
            order=3,
        ),
        BaselineSpec(
            variant_id="age_plus_l3_filtered",
            label="Age + L3 filtered",
            description="Participant-level logistic regression using age plus filtered level-3 mortality covariates.",
            parquet_path=f"{base_dir}/nhanes_mortality_covariates_l3_miss20_top16.parquet",
            metadata_path=f"{base_dir}/metadata_l3_miss20_top16.yaml",
            feature_mode="metadata",
            order=4,
        ),
    )


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping from disk."""
    loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping at {path}")
    return loaded


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Write a JSON file with standard formatting."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def resolve_feature_selection(spec: BaselineSpec) -> FeatureSelection:
    """Resolve the numeric and categorical feature lists for a baseline spec."""
    metadata = load_yaml(spec.metadata_path)
    id_column = str(metadata.get("id_column", "SEQN"))
    target_column = str(metadata.get("target_column", "mortstat"))
    selected_levels = [int(level) for level in metadata.get("selected_feature_levels", [])]

    if spec.feature_mode == "age_only":
        numeric_columns = ["RIDAGEYR"]
        categorical_columns: list[str] = []
    else:
        numeric_columns = [str(column) for column in metadata.get("selected_numeric_columns", [])]
        categorical_columns = [str(column) for column in metadata.get("selected_categorical_columns", [])]
        if "RIDAGEYR" not in numeric_columns:
            numeric_columns = ["RIDAGEYR", *numeric_columns]
        numeric_columns = _dedupe_preserve_order(numeric_columns)
        categorical_columns = _dedupe_preserve_order(categorical_columns)

    return FeatureSelection(
        id_column=id_column,
        target_column=target_column,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        selected_feature_levels=selected_levels,
        source_parquet=str(spec.parquet_path),
        source_metadata_path=str(spec.metadata_path),
    )


def run_baseline(
    spec: BaselineSpec,
    *,
    split_dir: str | Path,
    output_dir: str | Path,
    split_ids: dict[str, np.ndarray] | None = None,
    population_filter: dict[str, Any] | None = None,
    threshold_metric: str = "balanced_accuracy",
    threshold_metrics: tuple[str, ...] = ("balanced_accuracy", "f1"),
    random_seed: int = 42,
) -> dict[str, Any]:
    """Execute one covariate-only mortality baseline and write artifacts."""
    output_dir = Path(output_dir)
    metrics_dir = output_dir / "metrics"
    artifacts_dir = output_dir / "artifacts"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    feature_selection = resolve_feature_selection(spec)
    raw = pd.read_parquet(spec.parquet_path)
    resolved_split_ids = (
        _clone_split_ids(split_ids)
        if split_ids is not None
        else load_precomputed_id_splits(split_dir, id_column=feature_selection.id_column)
    )
    split_tables = prepare_split_tables(
        raw,
        split_ids=resolved_split_ids,
        id_column=feature_selection.id_column,
        target_column=feature_selection.target_column,
        numeric_columns=feature_selection.numeric_columns,
        categorical_columns=feature_selection.categorical_columns,
    )

    feature_only_train = split_tables["train"][
        [feature_selection.id_column, *feature_selection.numeric_columns, *feature_selection.categorical_columns]
    ].copy()
    preprocessor = fit_static_covariate_preprocessor(
        feature_only_train,
        id_column=feature_selection.id_column,
        numeric_columns=feature_selection.numeric_columns,
        categorical_columns=feature_selection.categorical_columns,
    )
    transformed = {
        split_name: transform_static_covariates(
            split_table[
                [
                    feature_selection.id_column,
                    *feature_selection.numeric_columns,
                    *feature_selection.categorical_columns,
                ]
            ],
            preprocessor,
        )
        for split_name, split_table in split_tables.items()
    }

    design_by_split: dict[str, np.ndarray] = {}
    targets_by_split: dict[str, np.ndarray] = {}
    ids_by_split: dict[str, np.ndarray] = {}
    for split_name, split_table in split_tables.items():
        design_matrix, feature_names = build_design_matrix(
            transformed[split_name],
            preprocessor=preprocessor,
        )
        design_by_split[split_name] = design_matrix
        ids_by_split[split_name] = split_table[feature_selection.id_column].to_numpy()
        targets_by_split[split_name] = (
            pd.to_numeric(split_table[feature_selection.target_column], errors="coerce")
            .to_numpy(dtype=np.int64)
        )

    y_train = targets_by_split["train"]
    positive_count = int(np.sum(y_train == 1))
    negative_count = int(np.sum(y_train == 0))
    if positive_count == 0 or negative_count == 0:
        raise ValueError("Train split must include both mortality classes for logistic regression.")
    pos_weight = float(negative_count / positive_count)

    model = LogisticRegression(
        penalty="l2",
        solver="lbfgs",
        max_iter=5000,
        class_weight={0: 1.0, 1: pos_weight},
        random_state=random_seed,
    )
    model.fit(design_by_split["train"], y_train)

    probabilities = {
        split_name: model.predict_proba(matrix)[:, 1].astype(np.float64)
        for split_name, matrix in design_by_split.items()
    }
    selected_threshold, selected_score = select_binary_threshold(
        targets_by_split["val"],
        probabilities["val"],
        metric=threshold_metric,
    )

    probability_metrics = {
        split_name: compute_all_metrics(
            targets_by_split[split_name],
            probabilities[split_name],
            task_type="binary_classification",
        )
        for split_name in ("train", "val", "test")
    }
    probability_metrics["meta"] = {
        "task_type": "binary_classification",
        "analysis_scope": "covariate_only_baseline",
        "variant_id": spec.variant_id,
        "selection_metric": None,
        "original_threshold_metric": threshold_metric,
    }

    final_metrics = {
        split_name: compute_all_metrics(
            targets_by_split[split_name],
            probabilities[split_name],
            task_type="binary_classification",
            threshold=selected_threshold,
        )
        for split_name in ("train", "val", "test")
    }
    final_metrics["meta"] = {
        "task_type": "binary_classification",
        "threshold_metric": threshold_metric,
        "selected_threshold": float(selected_threshold),
        "selected_threshold_score": float(selected_score),
        "variant_id": spec.variant_id,
    }

    threshold_analysis = build_threshold_analysis(
        probabilities=probabilities,
        targets_by_split=targets_by_split,
        threshold_metric=threshold_metric,
        threshold_metrics=threshold_metrics,
        variant_id=spec.variant_id,
    )

    write_json(metrics_dir / "binary_probability_metrics.json", probability_metrics)
    write_json(metrics_dir / "final_metrics_eval_only.json", final_metrics)
    write_json(metrics_dir / "binary_threshold_analysis.json", threshold_analysis)
    write_csv_rows(
        metrics_dir / "val_threshold_sweep.csv",
        binary_threshold_sweep(targets_by_split["val"], probabilities["val"]),
    )
    write_csv_rows(
        metrics_dir / "val_pr_curve.csv",
        binary_precision_recall_curve_rows(targets_by_split["val"], probabilities["val"]),
    )
    participant_probability_path = metrics_dir / "participant_probabilities.csv"
    write_participant_probabilities_csv(
        participant_probability_path,
        ids_by_split=ids_by_split,
        targets_by_split=targets_by_split,
        probabilities=probabilities,
        threshold=selected_threshold,
        id_column=feature_selection.id_column,
    )
    write_coefficients_csv(
        artifacts_dir / "coefficients.csv",
        model=model,
        feature_names=feature_names,
    )

    preprocessor_path = artifacts_dir / "static_covariate_preprocessor.yaml"
    preprocessor_path.write_text(yaml.safe_dump(asdict(preprocessor), sort_keys=False), encoding="utf-8")

    run_manifest = {
        "variant_id": spec.variant_id,
        "label": spec.label,
        "description": spec.description,
        "output_dir": str(output_dir),
        "random_seed": random_seed,
        "split_dir": str(Path(split_dir)),
        "threshold_metric": threshold_metric,
        "selected_threshold": float(selected_threshold),
        "selected_threshold_score": float(selected_score),
        "pos_weight": pos_weight,
        "population_filter": dict(population_filter or {"mode": "full_precomputed_split"}),
        "feature_selection": asdict(feature_selection),
        "split_counts": {
            split_name: {
                "n_ids": int(len(split_tables[split_name])),
                "positive_count": int(np.sum(targets_by_split[split_name] == 1)),
                "negative_count": int(np.sum(targets_by_split[split_name] == 0)),
            }
            for split_name in ("train", "val", "test")
        },
        "feature_dimensions": {
            "numeric": len(feature_selection.numeric_columns),
            "categorical": len(feature_selection.categorical_columns),
            "design_matrix_columns": int(design_by_split["train"].shape[1]),
        },
        "metrics_files": {
            "final_metrics_eval_only": str(metrics_dir / "final_metrics_eval_only.json"),
            "binary_probability_metrics": str(metrics_dir / "binary_probability_metrics.json"),
            "binary_threshold_analysis": str(metrics_dir / "binary_threshold_analysis.json"),
            "val_threshold_sweep": str(metrics_dir / "val_threshold_sweep.csv"),
            "val_pr_curve": str(metrics_dir / "val_pr_curve.csv"),
            "participant_probabilities_csv": str(participant_probability_path),
            "coefficients_csv": str(artifacts_dir / "coefficients.csv"),
            "preprocessor_yaml": str(preprocessor_path),
        },
    }
    write_json(output_dir / "run_manifest.json", run_manifest)

    return {
        "variant_id": spec.variant_id,
        "label": spec.label,
        "description": spec.description,
        "order": spec.order,
        "output_dir": str(output_dir),
        "status": "completed",
        "feature_selection": asdict(feature_selection),
        "population_filter": dict(population_filter or {"mode": "full_precomputed_split"}),
        "split_counts": run_manifest["split_counts"],
        "pos_weight": pos_weight,
        "metrics": final_metrics,
        "probability_metrics": probability_metrics,
        "selected_threshold": float(selected_threshold),
        "selected_threshold_score": float(selected_score),
    }


def prepare_split_tables(
    raw: pd.DataFrame,
    *,
    split_ids: dict[str, np.ndarray],
    id_column: str,
    target_column: str,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> dict[str, pd.DataFrame]:
    """Subset a mortality covariate artifact to the precomputed split IDs."""
    requested = [id_column, target_column, *numeric_columns, *categorical_columns]
    missing = [column for column in requested if column not in raw.columns]
    if missing:
        raise KeyError(f"Missing required columns in covariate artifact: {missing}")

    table = raw[requested].copy()
    if table[id_column].duplicated().any():
        raise ValueError(f"Covariate artifact must be one row per participant for id column '{id_column}'.")

    indexed = table.set_index(id_column, drop=False)
    split_tables: dict[str, pd.DataFrame] = {}
    for split_name in ("train", "val", "test"):
        ids = pd.Index(split_ids[split_name].tolist(), name=id_column)
        missing_ids = ids.difference(indexed.index)
        if not missing_ids.empty:
            raise ValueError(
                f"Split '{split_name}' contains participant IDs missing from the covariate artifact: "
                f"{missing_ids[:5].tolist()}"
            )
        split_table = indexed.loc[ids].reset_index(drop=True)
        feature_table = build_static_covariate_table(
            split_table[[id_column, *numeric_columns, *categorical_columns]],
            id_column=id_column,
            numeric_columns=numeric_columns,
            categorical_columns=categorical_columns,
        )
        split_targets = pd.to_numeric(split_table[target_column], errors="coerce")
        if not split_targets.isin([0, 1]).all():
            raise ValueError(
                f"Split '{split_name}' contains non-binary target values after coercion "
                f"for target column '{target_column}'."
            )
        split_tables[split_name] = feature_table.merge(
            split_table[[id_column, target_column]],
            on=id_column,
            how="inner",
        )
    return split_tables


def build_design_matrix(
    transformed: dict[str, np.ndarray],
    *,
    preprocessor: StaticCovariatePreprocessor,
) -> tuple[np.ndarray, list[str]]:
    """Build a logistic-regression-ready design matrix from transformed covariates."""
    static_num = np.asarray(transformed["static_num"], dtype=np.float32)
    static_num_missing = np.asarray(transformed["static_num_missing"], dtype=np.float32)
    sample_count = static_num.shape[0]
    parts: list[np.ndarray] = []
    feature_names: list[str] = []

    if static_num.shape[1] > 0:
        parts.append(static_num)
        feature_names.extend([f"num::{column}" for column in preprocessor.numeric_columns])
        parts.append(static_num_missing)
        feature_names.extend([f"num_missing::{column}" for column in preprocessor.numeric_columns])

    static_cat = np.asarray(transformed["static_cat"], dtype=np.int64)
    for column_idx, column in enumerate(preprocessor.categorical_columns):
        mapping = preprocessor.categorical_maps[column]
        width = len(mapping) + 1
        values = static_cat[:, column_idx] if static_cat.size else np.zeros((sample_count,), dtype=np.int64)
        one_hot = np.zeros((sample_count, width), dtype=np.float32)
        if sample_count > 0:
            one_hot[np.arange(sample_count), values] = 1.0
        parts.append(one_hot)
        reverse_map = {encoded: key for key, encoded in mapping.items()}
        feature_names.append(f"cat::{column}=<missing_or_unseen>")
        for encoded in range(1, width):
            feature_names.append(f"cat::{column}={reverse_map[encoded]}")

    if not parts:
        raise ValueError("Design matrix requires at least one numeric or categorical covariate.")
    design_matrix = np.concatenate(parts, axis=1).astype(np.float32, copy=False)
    return design_matrix, feature_names


def build_threshold_analysis(
    *,
    probabilities: dict[str, np.ndarray],
    targets_by_split: dict[str, np.ndarray],
    threshold_metric: str,
    threshold_metrics: tuple[str, ...],
    variant_id: str,
) -> dict[str, Any]:
    """Build a JSON-serializable threshold analysis payload."""
    analysis: dict[str, Any] = {
        "selection_context": {
            "analysis_scope": "covariate_only_baseline",
            "variant_id": variant_id,
            "original_threshold_metric_in_run": threshold_metric,
        },
        "threshold_selection_results": {},
    }
    for metric_name in threshold_metrics:
        threshold, score = select_binary_threshold(
            targets_by_split["val"],
            probabilities["val"],
            metric=metric_name,
        )
        analysis["threshold_selection_results"][metric_name] = {
            "threshold": float(threshold),
            "validation_score_for_selection_metric": float(score),
            "splits": {
                split_name: {
                    key: float(value)
                    for key, value in binary_threshold_metrics(
                        targets_by_split[split_name],
                        probabilities[split_name],
                        threshold,
                    ).items()
                }
                for split_name in ("train", "val", "test")
            },
        }
    return analysis


def write_coefficients_csv(
    path: str | Path,
    *,
    model: LogisticRegression,
    feature_names: list[str],
) -> None:
    """Write logistic regression coefficients in descending absolute value order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    coefficients = model.coef_.reshape(-1)
    rows = [
        {
            "feature": feature_name,
            "coefficient": float(coefficient),
            "abs_coefficient": float(abs(coefficient)),
        }
        for feature_name, coefficient in zip(feature_names, coefficients, strict=True)
    ]
    rows.sort(key=lambda row: row["abs_coefficient"], reverse=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["feature", "coefficient", "abs_coefficient"])
        writer.writeheader()
        writer.writerows(rows)


def write_participant_probabilities_csv(
    path: str | Path,
    *,
    ids_by_split: dict[str, np.ndarray],
    targets_by_split: dict[str, np.ndarray],
    probabilities: dict[str, np.ndarray],
    threshold: float,
    id_column: str,
) -> None:
    """Write participant-level probabilities for train, val, and test."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for split_name in ("train", "val", "test"):
        for participant_id, target, probability in zip(
            ids_by_split[split_name],
            targets_by_split[split_name],
            probabilities[split_name],
            strict=True,
        ):
            rows.append(
                {
                    id_column: participant_id,
                    "split": split_name,
                    "mortstat": int(target),
                    "probability": float(probability),
                    "predicted_label": int(float(probability) >= float(threshold)),
                    "threshold": float(threshold),
                }
            )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[id_column, "split", "mortstat", "probability", "predicted_label", "threshold"],
        )
        writer.writeheader()
        writer.writerows(rows)


def write_csv_rows(path: str | Path, rows: list[dict[str, float]]) -> None:
    """Write a list of dict rows to CSV."""
    path = Path(path)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    """Remove duplicates from a list while preserving the original order."""
    deduped: list[str] = []
    for value in values:
        if value not in deduped:
            deduped.append(value)
    return deduped


def _clone_split_ids(split_ids: dict[str, np.ndarray] | None) -> dict[str, np.ndarray]:
    """Copy split arrays for safe downstream use."""
    if split_ids is None:
        raise ValueError("split_ids must not be None")
    return {split_name: np.asarray(ids).copy() for split_name, ids in split_ids.items()}

