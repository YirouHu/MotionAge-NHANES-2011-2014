#!/usr/bin/env python3
"""Aggregate fixed-parameter mortality CV fold metrics and cohort slices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.config import load_yaml_config
from src.utils.metrics import compute_all_metrics


DEFAULT_COHORT_CONFIG = Path("configs/experiments/mortstat_cv/cohorts_60m.yaml")
DEFAULT_COVARIATES_PARQUET = Path(
    "data/processed/nhanes_mortality_covariates/nhanes_mortality_covariates_l1.parquet"
)


def summarize_fold_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby(["model_id", "stage2_experiment_id"], as_index=False).agg(
        fold_count=("fold", "nunique"),
        is_official=("is_official", "max"),
        test_auroc_mean=("test_auroc", "mean"),
        test_auroc_std=("test_auroc", "std"),
        test_auprc_mean=("test_auprc", "mean"),
        test_auprc_std=("test_auprc", "std"),
        test_logloss_mean=("test_logloss", "mean"),
        test_logloss_std=("test_logloss", "std"),
        test_brier_mean=("test_brier", "mean"),
        test_brier_std=("test_brier", "std"),
    )
    return grouped.sort_values(["is_official", "test_auprc_mean"], ascending=[False, False]).reset_index(drop=True)


def load_cohort_registry(path: Path) -> list[dict[str, Any]]:
    config = load_yaml_config(path)
    return list(config.get("cohorts", []))


def load_active_model_ids(path: Path) -> set[str]:
    config = load_yaml_config(path)
    return {str(row["model_id"]) for row in config.get("models", [])}


def collect_fold_metrics(cv_root: Path, *, allowed_model_ids: set[str] | None = None) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for summary_path in sorted(cv_root.glob("*/fold_*/fold_summary.json")):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        model_id = str(summary["model_id"])
        if allowed_model_ids is not None and model_id not in allowed_model_ids:
            continue
        metrics_path = Path(summary["stage2_metrics_path"])
        metrics_df = pd.read_csv(metrics_path)
        for row in metrics_df.to_dict(orient="records"):
            feature_set = str(row["feature_set"])
            rows.append(
                {
                    "model_id": model_id,
                    "fold": summary["fold"],
                    "stage2_experiment_id": feature_set,
                    "is_official": feature_set == summary["official_feature_set"],
                    "test_auroc": float(row["test_auroc"]),
                    "test_auprc": float(row["test_auprc"]),
                    "test_logloss": float(row["test_logloss"]),
                    "test_brier": float(row["test_brier"]),
                    "metrics_path": str(metrics_path),
                }
            )
    return pd.DataFrame(rows)


def collect_cohort_fold_metrics(
    *,
    cv_root: Path,
    cohort_registry: list[dict[str, Any]],
    covariates_parquet: Path,
    allowed_model_ids: set[str] | None = None,
) -> pd.DataFrame:
    covariates = pd.read_parquet(covariates_parquet)
    rows: list[dict[str, Any]] = []
    for prediction_path in sorted(cv_root.glob("*/fold_*/motionage_no_clamp/secondary_models/participant_predictions.csv")):
        model_id = prediction_path.parents[3].name
        if allowed_model_ids is not None and model_id not in allowed_model_ids:
            continue
        predictions = pd.read_csv(prediction_path)
        test_predictions = predictions[predictions["split"] == "test"].copy()
        if test_predictions.empty:
            continue
        merged = test_predictions.merge(covariates, on="SEQN", how="left", validate="many_to_one")
        for feature_set, feature_df in merged.groupby("feature_set", sort=True):
            for cohort in cohort_registry:
                cohort_id = str(cohort["cohort_id"])
                subset = apply_cohort_filters(feature_df, cohort.get("filters", []))
                metrics = compute_cohort_metrics(subset)
                rows.append(
                    {
                        "model_id": model_id,
                        "fold": prediction_path.parents[2].name,
                        "stage2_experiment_id": str(feature_set),
                        "cohort_id": cohort_id,
                        **metrics,
                    }
                )
    return pd.DataFrame(rows)


def summarize_cohort_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "model_id",
                "stage2_experiment_id",
                "cohort_id",
                "fold_count",
                "n_mean",
                "n_std",
                "auroc_mean",
                "auroc_std",
                "auprc_mean",
                "auprc_std",
            ]
        )
    grouped = frame.groupby(["model_id", "stage2_experiment_id", "cohort_id"], as_index=False).agg(
        fold_count=("fold", "nunique"),
        n_mean=("n", "mean"),
        n_std=("n", "std"),
        auroc_mean=("auroc", "mean"),
        auroc_std=("auroc", "std"),
        auprc_mean=("auprc", "mean"),
        auprc_std=("auprc", "std"),
    )
    return grouped.sort_values(["cohort_id", "auprc_mean"], ascending=[True, False]).reset_index(drop=True)


def apply_cohort_filters(frame: pd.DataFrame, filters: list[dict[str, Any]]) -> pd.DataFrame:
    subset = frame.copy()
    for filter_spec in filters:
        column = str(filter_spec["column"])
        op = str(filter_spec["op"])
        value = filter_spec["value"]
        if op == "eq":
            subset = subset[subset[column] == value]
        elif op == "lt":
            subset = subset[subset[column] < value]
        elif op == "le":
            subset = subset[subset[column] <= value]
        elif op == "gt":
            subset = subset[subset[column] > value]
        elif op == "ge":
            subset = subset[subset[column] >= value]
        else:
            raise ValueError(f"Unsupported cohort filter op: {op}")
    return subset.copy()


def compute_cohort_metrics(frame: pd.DataFrame) -> dict[str, float | int]:
    if frame.empty:
        return {"n": 0, "auroc": float("nan"), "auprc": float("nan")}
    metrics = compute_all_metrics(
        frame["target"].to_numpy(),
        frame["probability"].to_numpy(),
        task_type="binary_classification",
    )
    return {
        "n": int(len(frame)),
        "auroc": float(metrics["auroc"]),
        "auprc": float(metrics["auprc"]),
    }


def write_summary_markdown(
    *,
    cv_root: Path,
    model_summary: pd.DataFrame,
    cohort_summary: pd.DataFrame,
) -> Path:
    summary_path = cv_root / "summary.md"
    lines = [
        "# Mortality CV Summary",
        "",
        f"- Models summarized: {int(model_summary.shape[0])}",
        f"- Cohort summaries: {int(cohort_summary.shape[0])}",
        "",
        "## Model Summary",
        "",
        model_summary.to_markdown(index=False) if not model_summary.empty else "_No completed fold metrics found._",
        "",
        "## Cohort Summary",
        "",
        cohort_summary.to_markdown(index=False) if not cohort_summary.empty else "_No cohort metrics found._",
        "",
    ]
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate mortality CV fold metrics and cohort slices.")
    parser.add_argument("--cv-root", type=Path, required=True)
    parser.add_argument("--study-config", type=Path, default=None)
    parser.add_argument("--cohort-config", type=Path, default=DEFAULT_COHORT_CONFIG)
    parser.add_argument("--covariates-parquet", type=Path, default=DEFAULT_COVARIATES_PARQUET)
    args = parser.parse_args()

    cv_root = args.cv_root.resolve()
    allowed_model_ids = None
    if args.study_config is not None:
        allowed_model_ids = load_active_model_ids(args.study_config.resolve())
    cohort_registry = load_cohort_registry(args.cohort_config.resolve())
    fold_metrics = collect_fold_metrics(cv_root, allowed_model_ids=allowed_model_ids)
    model_summary = summarize_fold_metrics(fold_metrics) if not fold_metrics.empty else pd.DataFrame()
    cohort_fold_metrics = collect_cohort_fold_metrics(
        cv_root=cv_root,
        cohort_registry=cohort_registry,
        covariates_parquet=args.covariates_parquet.resolve(),
        allowed_model_ids=allowed_model_ids,
    )
    cohort_summary = summarize_cohort_metrics(cohort_fold_metrics)

    fold_metrics_path = cv_root / "fold_metrics.csv"
    model_summary_path = cv_root / "model_summary.csv"
    cohort_fold_metrics_path = cv_root / "cohort_fold_metrics.csv"
    cohort_summary_path = cv_root / "cohort_summary.csv"

    fold_metrics.to_csv(fold_metrics_path, index=False)
    model_summary.to_csv(model_summary_path, index=False)
    cohort_fold_metrics.to_csv(cohort_fold_metrics_path, index=False)
    cohort_summary.to_csv(cohort_summary_path, index=False)
    write_summary_markdown(cv_root=cv_root, model_summary=model_summary, cohort_summary=cohort_summary)

    print(f"Wrote fold metrics to {fold_metrics_path}")
    print(f"Wrote model summary to {model_summary_path}")
    print(f"Wrote model summary with {int(model_summary.shape[0])} models")
    print(f"Wrote cohort summary to {cohort_summary_path}")
    print(f"Wrote cohort summary with {int(cohort_summary['cohort_id'].nunique()) if not cohort_summary.empty else 0} cohorts")


if __name__ == "__main__":
    main()
