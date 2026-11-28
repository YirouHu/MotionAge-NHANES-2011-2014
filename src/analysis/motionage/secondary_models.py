"""Second-stage evaluation for MotionAge representations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.analysis.motionage.schema import normalize_partitions, validate_participant_frame
from src.utils.metrics import binary_probability_metrics


def run_secondary_evaluation(
    participants: pd.DataFrame,
    *,
    fit_partitions: list[str],
    estimator_config: dict[str, Any],
    feature_sets: list[dict[str, Any]],
    target_column: str,
    id_column: str,
    carry_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Fit second-stage mortality models and score them on the test partition."""
    validate_participant_frame(
        participants,
        required_columns=[id_column, "split", target_column],
    )
    carry_columns = [str(column) for column in (carry_columns or []) if str(column) in participants.columns]
    fit_partitions = normalize_partitions(fit_partitions)
    train_df = participants[participants["split"].isin(fit_partitions)].copy()
    test_df = participants[participants["split"] == "test"].copy()
    if train_df.empty or test_df.empty:
        raise ValueError("Secondary evaluation requires non-empty train/validation fit rows and test rows.")

    rows: list[dict[str, Any]] = []
    prediction_tables: dict[str, pd.DataFrame] = {}
    for feature_spec in feature_sets:
        if not bool(feature_spec.get("enabled", True)):
            continue

        feature_name = str(feature_spec["name"])
        feature_columns = [str(column) for column in feature_spec.get("columns", [])]
        ordered_feature_columns = list(dict.fromkeys(feature_columns))
        output_carry_columns = list(dict.fromkeys(carry_columns))
        required = list(
            dict.fromkeys([id_column, "split", target_column, *ordered_feature_columns, *output_carry_columns])
        )
        validate_participant_frame(train_df, required_columns=required)
        validate_participant_frame(test_df, required_columns=required)

        train_subset = train_df[required].dropna().copy()
        test_subset = test_df[required].dropna().copy()
        if train_subset.empty or test_subset.empty:
            raise ValueError(f"Secondary feature set '{feature_name}' produced empty train or test rows.")

        estimator = _build_estimator(estimator_config)
        estimator.fit(train_subset[ordered_feature_columns], train_subset[target_column])

        train_prob = estimator.predict_proba(train_subset[ordered_feature_columns])[:, 1]
        test_prob = estimator.predict_proba(test_subset[ordered_feature_columns])[:, 1]
        train_metrics = binary_probability_metrics(train_subset[target_column].to_numpy(), train_prob)
        test_metrics = binary_probability_metrics(test_subset[target_column].to_numpy(), test_prob)

        prediction_columns = [id_column, "split", target_column, "feature_set", "probability", *output_carry_columns]
        prediction_tables[feature_name] = pd.concat(
            [
                train_subset[[id_column, "split", target_column, *output_carry_columns]].assign(
                    feature_set=feature_name,
                    probability=train_prob,
                ),
                test_subset[[id_column, "split", target_column, *output_carry_columns]].assign(
                    feature_set=feature_name,
                    probability=test_prob,
                ),
            ],
            ignore_index=True,
        )[prediction_columns]
        rows.append(
            {
                "feature_set": feature_name,
                "feature_columns": ",".join(ordered_feature_columns),
                "train_participants": int(train_subset.shape[0]),
                "test_participants": int(test_subset.shape[0]),
                "train_auroc": float(train_metrics["auroc"]),
                "train_auprc": float(train_metrics["auprc"]),
                "test_auroc": float(test_metrics["auroc"]),
                "test_auprc": float(test_metrics["auprc"]),
                "test_logloss": float(test_metrics["logloss"]),
                "test_brier": float(test_metrics["brier"]),
                "test_positive_rate": float(test_metrics["positive_rate"]),
            }
        )

    metrics_df = pd.DataFrame(rows)
    if metrics_df.empty:
        return metrics_df, prediction_tables

    metrics_df = metrics_df.sort_values("test_auroc", ascending=False).reset_index(drop=True)
    if not metrics_df.empty and "chronological_age_baseline" in set(metrics_df["feature_set"].tolist()):
        baseline = float(metrics_df.loc[metrics_df["feature_set"] == "chronological_age_baseline", "test_auroc"].iloc[0])
        metrics_df["delta_vs_chronological_age_baseline"] = metrics_df["test_auroc"] - baseline
    return metrics_df, prediction_tables


def _build_estimator(estimator_config: dict[str, Any]) -> LogisticRegression:
    estimator_type = str(estimator_config.get("type", "logistic_regression")).strip().lower()
    if estimator_type != "logistic_regression":
        raise ValueError(f"Unsupported secondary estimator '{estimator_type}'.")

    params = dict(estimator_config.get("params") or {})
    params.setdefault("max_iter", 1000)
    return LogisticRegression(**params)
