#!/usr/bin/env python3
"""Build a representative-fold AUROC comparison figure from mortality CV runs."""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.motionage.artifacts import write_csv, write_json  # noqa: E402
from src.utils.config import load_yaml_config  # noqa: E402
from src.visualization.motionage import plot_experiment_family_auroc_bars  # noqa: E402


logger = logging.getLogger(__name__)

DEFAULT_STUDY_CONFIG = REPO_ROOT / "configs" / "experiments" / "mortstat_cv" / "deep_models_primary_60m.yaml"
DEFAULT_CV_ROOT = REPO_ROOT / "experiments" / "mortality_cv_60m" / "mortality_cv_primary_60m"
DEFAULT_FOLD_ROOT = REPO_ROOT / "data" / "splits" / "mortstat_60m_cv_seed42"
DEFAULT_COVARIATES_PARQUET = (
    REPO_ROOT / "data" / "processed" / "nhanes_mortality_covariates" / "nhanes_mortality_covariates_l1.parquet"
)
DEFAULT_OUTPUT_DIR = (
    REPO_ROOT / "experiments" / "age_representation_comparison_60m" / "cv_representative_folds"
)

FOLD_DIR_PATTERN = re.compile(r"^fold_(\d+)$")
REQUIRED_FEATURE_SETS = (
    "chronological_age_baseline",
    "motionage_raw",
    "motionage_accel",
    "stage1_probability",
)
BASELINE_MODEL_ID = "baseline_age_gender"
BASELINE_PLOT_LABEL = "Base"
BASELINE_COLOR = "#E3A36E"

FEATURE_TO_AUC_COLUMN = {
    "chronological_age_baseline": "chronological_age_baseline_auroc",
    "motionage_raw": "motionage_raw_auroc",
    "motionage_accel": "motionage_accel_auroc",
    "stage1_probability": "stage1_probability_auroc",
}
PLOT_METRIC_TO_FEATURE_SET = {
    "raw_stage1": "stage1_probability",
    "raw_age": "motionage_raw",
    "age_accel": "motionage_accel",
}

PLOT_LABELS = {
    "gru_fitbit_only": "GRU-F",
    "gru_age_only_latefusion": "GRU-A-LF",
    "gru_age_only_residual": "GRU-A-RF",
    "gru_level1_latefusion": "GRU-RC-LF",
    "gru_level1_residual": "GRU-RC-RF",
    "transformer_fitbit_only": "Tr-F",
    "transformer_age_only_latefusion": "Tr-A-LF",
    "transformer_age_only_residual": "Tr-A-RF",
    "transformer_level1_latefusion": "Tr-RC-LF",
    "transformer_level1_residual": "Tr-RC-RF",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Select one representative CV fold per model based on AUROC proximity to the model summary, "
            "then draw a comparison figure from the selected folds."
        )
    )
    parser.add_argument("--cv-root", type=Path, default=DEFAULT_CV_ROOT)
    parser.add_argument("--study-config", type=Path, default=DEFAULT_STUDY_CONFIG)
    parser.add_argument("--fold-root", type=Path, default=DEFAULT_FOLD_ROOT)
    parser.add_argument("--covariates-parquet", type=Path, default=DEFAULT_COVARIATES_PARQUET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--expected-folds", type=int, default=5)
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional ordered subset of model_ids to include. Defaults to complete models in study-config order.",
    )
    parser.add_argument(
        "--aggregation-mode",
        type=str,
        default="pooled_test_folds",
        choices=("pooled_test_folds", "representative_fold"),
        help="Whether to pool all out-of-fold test predictions or select one representative fold per model.",
    )
    parser.add_argument(
        "--selection-feature-set",
        type=str,
        default=None,
        choices=tuple(FEATURE_TO_AUC_COLUMN.keys()),
        help="Feature set used to pick the representative fold. Defaults to study.official_feature_set.",
    )
    parser.add_argument(
        "--selection-rule",
        type=str,
        default="closest_to_mean",
        choices=("closest_to_mean", "min", "max"),
    )
    parser.add_argument("--n-resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--xmin", type=float, default=0.80)
    parser.add_argument("--xmax", type=float, default=1.00)
    parser.add_argument("--title", type=str, default="")
    parser.add_argument("--subtitle", type=str, default=None)
    parser.add_argument("--no-baseline", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    requested_model_ids = args.models or _load_model_order(args.study_config)

    model_fold_metrics = collect_model_fold_aurocs(
        args.cv_root,
        expected_folds=args.expected_folds,
        model_ids=requested_model_ids,
        require_all=bool(args.models),
    )
    if model_fold_metrics.empty:
        raise ValueError(f"No complete {args.expected_folds}-fold model runs were found in {args.cv_root}.")

    baseline_fold_metrics: pd.DataFrame | None = None
    if not args.no_baseline:
        baseline_fold_metrics = collect_baseline_fold_aurocs(
            fold_root=args.fold_root,
            covariates_parquet=args.covariates_parquet,
            expected_folds=args.expected_folds,
        )

    selection_df: pd.DataFrame | None = None
    if args.aggregation_mode == "representative_fold":
        selection_feature_set = args.selection_feature_set or _load_official_feature_set(args.study_config)
        selection_column = _resolve_auc_column(selection_feature_set)
        model_selection = select_representative_folds(
            model_fold_metrics,
            score_column=selection_column,
            selection_rule=args.selection_rule,
        )

        baseline_selection: pd.DataFrame | None = None
        if baseline_fold_metrics is not None and not baseline_fold_metrics.empty:
            baseline_selection = select_representative_folds(
                baseline_fold_metrics,
                score_column="baseline_age_gender_auroc",
                selection_rule=args.selection_rule,
            )

        summary = build_representative_plot_summary(
            model_selection,
            baseline_selection=baseline_selection,
            n_resamples=args.n_resamples,
            seed=args.seed,
        )
        selection_rows = [model_selection]
        if baseline_selection is not None and not baseline_selection.empty:
            selection_rows.insert(0, baseline_selection)
        selection_df = pd.concat(selection_rows, ignore_index=True)
        row_order = []
        if baseline_selection is not None and not baseline_selection.empty:
            row_order.append(BASELINE_PLOT_LABEL)
        row_order.extend(model_selection["label"].drop_duplicates().tolist())
        output_prefix = "cv_representative"
        logger.info("Aggregation mode: representative_fold")
        logger.info("Selection metric: %s (%s)", selection_feature_set, args.selection_rule)
    else:
        summary = build_pooled_plot_summary(
            model_fold_metrics,
            baseline_fold_metrics=baseline_fold_metrics,
            n_resamples=args.n_resamples,
            seed=args.seed,
        )
        row_order = []
        if baseline_fold_metrics is not None and not baseline_fold_metrics.empty:
            row_order.append(BASELINE_PLOT_LABEL)
        row_order.extend(model_fold_metrics["label"].drop_duplicates().tolist())
        output_prefix = "cv_pooled"
        logger.info("Aggregation mode: pooled_test_folds")

    if summary.empty:
        raise ValueError("AUROC summary is empty.")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_experiment_family_auroc_bars(
        summary,
        output_path=output_dir / f"{output_prefix}_auroc_comparison.png",
        row_order=row_order,
        title=args.title,
        subtitle=args.subtitle,
        xmin=args.xmin,
        xmax=args.xmax,
    )

    write_csv(output_dir / f"{output_prefix}_model_fold_metrics.csv", model_fold_metrics)
    if baseline_fold_metrics is not None and not baseline_fold_metrics.empty:
        write_csv(output_dir / f"{output_prefix}_baseline_fold_metrics.csv", baseline_fold_metrics)
    if selection_df is not None and not selection_df.empty:
        write_csv(output_dir / f"{output_prefix}_fold_selection.csv", selection_df)
        write_json(output_dir / f"{output_prefix}_fold_selection.json", selection_df.to_dict(orient="records"))
    write_csv(output_dir / f"{output_prefix}_auroc_summary.csv", summary)
    write_json(output_dir / f"{output_prefix}_auroc_summary.json", summary.to_dict(orient="records"))

    logger.info("Wrote figure to %s", output_dir / f"{output_prefix}_auroc_comparison.png")


def collect_model_fold_aurocs(
    cv_root: Path,
    *,
    expected_folds: int = 5,
    model_ids: list[str] | None = None,
    require_all: bool = False,
) -> pd.DataFrame:
    cv_root = Path(cv_root).resolve()
    model_to_folds = _resolve_complete_models(cv_root, expected_folds=expected_folds)

    if model_ids is None:
        ordered_model_ids = sorted(model_to_folds.keys())
    else:
        ordered_model_ids = []
        missing = []
        for model_id in model_ids:
            if model_id in model_to_folds:
                ordered_model_ids.append(model_id)
            else:
                missing.append(model_id)
        if missing:
            message = (
                f"Requested model_ids are missing or incomplete under {cv_root}: {', '.join(missing)}"
            )
            if require_all:
                raise ValueError(message)
            logger.info(message)

    rows: list[dict[str, object]] = []
    for model_id in ordered_model_ids:
        for fold_dir in model_to_folds[model_id]:
            fold_index = _parse_fold_index(fold_dir)
            predictions_path = _participant_predictions_path(fold_dir)
            metrics = _compute_model_fold_aurocs(pd.read_csv(predictions_path))
            rows.append(
                {
                    "model_id": model_id,
                    "label": _plot_label_for_model(model_id),
                    "family": _plot_family_for_model(model_id),
                    "color": _plot_color_for_model(model_id),
                    "fold_index": fold_index,
                    "participant_predictions_path": str(predictions_path),
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def collect_baseline_fold_aurocs(
    *,
    fold_root: Path,
    covariates_parquet: Path,
    expected_folds: int = 5,
) -> pd.DataFrame:
    covariates = _load_covariates(Path(covariates_parquet).resolve())
    rows: list[dict[str, object]] = []

    for fold_dir in _resolve_complete_fold_splits(Path(fold_root).resolve(), expected_folds=expected_folds):
        scored_test = _score_baseline_fold(covariates, fold_dir)
        rows.append(
            {
                "model_id": BASELINE_MODEL_ID,
                "label": BASELINE_PLOT_LABEL,
                "family": "baseline",
                "color": BASELINE_COLOR,
                "fold_index": _parse_fold_index(fold_dir),
                "fold_dir": str(fold_dir),
                "covariates_parquet": str(Path(covariates_parquet).resolve()),
                "baseline_age_gender_auroc": _binary_auroc(scored_test["target"], scored_test["probability"]),
            }
        )
    return pd.DataFrame(rows)


def select_representative_folds(
    fold_metrics: pd.DataFrame,
    *,
    score_column: str,
    selection_rule: str = "closest_to_mean",
) -> pd.DataFrame:
    if fold_metrics.empty:
        return fold_metrics.copy()
    if score_column not in fold_metrics.columns:
        raise KeyError(f"Fold-metrics dataframe is missing score column: {score_column}")

    rows: list[dict[str, object]] = []
    for _, group in fold_metrics.groupby("model_id", sort=False):
        numeric_scores = pd.to_numeric(group[score_column], errors="coerce")
        finite_scores = numeric_scores[np.isfinite(numeric_scores.to_numpy(dtype=float))]
        if finite_scores.empty:
            raise ValueError(f"Model {group.iloc[0]['model_id']} has no finite scores in {score_column}.")

        if selection_rule == "closest_to_mean":
            reference_value = float(finite_scores.mean())
        elif selection_rule == "min":
            reference_value = float(finite_scores.min())
        elif selection_rule == "max":
            reference_value = float(finite_scores.max())
        else:
            raise ValueError(f"Unsupported selection_rule: {selection_rule}")

        ranked = group.copy()
        ranked["_score_value"] = numeric_scores.to_numpy(dtype=float)
        ranked["_selection_abs_delta"] = np.abs(ranked["_score_value"] - reference_value)
        selected = ranked.sort_values(["_selection_abs_delta", "fold_index"], kind="mergesort").iloc[0].to_dict()
        selected["selection_column"] = score_column
        selected["selection_rule"] = selection_rule
        selected["selection_reference_value"] = reference_value
        selected["selection_abs_delta"] = float(selected.pop("_selection_abs_delta"))
        selected["selection_score_value"] = float(selected.pop("_score_value"))
        rows.append(selected)

    return pd.DataFrame(rows)


def build_representative_plot_summary(
    selected_model_folds: pd.DataFrame,
    *,
    baseline_selection: pd.DataFrame | None = None,
    n_resamples: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for selection in selected_model_folds.itertuples(index=False):
        predictions = pd.read_csv(selection.participant_predictions_path)
        test_rows = _test_rows(predictions)
        for metric_name, feature_set in PLOT_METRIC_TO_FEATURE_SET.items():
            feature_rows = test_rows[test_rows["feature_set"] == feature_set].copy()
            if feature_rows.empty:
                continue
            summary = _bootstrap_auroc(
                feature_rows["target"],
                feature_rows["probability"],
                n_resamples=n_resamples,
                seed=seed + int(selection.fold_index),
            )
            rows.append(
                {
                    "model_id": selection.model_id,
                    "label": selection.label,
                    "family": selection.family,
                    "metric": metric_name,
                    "auc": summary["auc"],
                    "ci_lower": summary["ci_lower"],
                    "ci_upper": summary["ci_upper"],
                    "color": selection.color,
                    "fold_index": int(selection.fold_index),
                    "selection_column": selection.selection_column,
                    "selection_rule": selection.selection_rule,
                    "source_path": selection.participant_predictions_path,
                }
            )

    if baseline_selection is not None and not baseline_selection.empty:
        for selection in baseline_selection.itertuples(index=False):
            covariates = _load_covariates(Path(selection.covariates_parquet))
            scored_test = _score_baseline_fold(covariates, Path(selection.fold_dir))
            summary = _bootstrap_auroc(
                scored_test["target"],
                scored_test["probability"],
                n_resamples=n_resamples,
                seed=seed + int(selection.fold_index),
            )
            rows.append(
                {
                    "model_id": selection.model_id,
                    "label": selection.label,
                    "family": selection.family,
                    "metric": "single_bar",
                    "auc": summary["auc"],
                    "ci_lower": summary["ci_lower"],
                    "ci_upper": summary["ci_upper"],
                    "color": selection.color,
                    "fold_index": int(selection.fold_index),
                    "selection_column": selection.selection_column,
                    "selection_rule": selection.selection_rule,
                    "source_path": selection.fold_dir,
                }
            )

    return pd.DataFrame(rows)


def build_pooled_plot_summary(
    model_fold_metrics: pd.DataFrame,
    *,
    baseline_fold_metrics: pd.DataFrame | None = None,
    n_resamples: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for model_index, (_, group) in enumerate(model_fold_metrics.groupby("model_id", sort=False)):
        pooled_test_rows = pd.concat(
            [_test_rows(pd.read_csv(path)) for path in group["participant_predictions_path"].tolist()],
            ignore_index=True,
        )
        _validate_no_duplicate_rows(
            pooled_test_rows,
            subset=["SEQN", "feature_set"],
            context=f"pooled test rows for {group.iloc[0]['label']}",
        )

        for metric_offset, (metric_name, feature_set) in enumerate(PLOT_METRIC_TO_FEATURE_SET.items()):
            feature_rows = pooled_test_rows[pooled_test_rows["feature_set"] == feature_set].copy()
            if feature_rows.empty:
                continue
            summary = _bootstrap_auroc(
                feature_rows["target"],
                feature_rows["probability"],
                n_resamples=n_resamples,
                seed=seed + model_index * 10 + metric_offset,
            )
            rows.append(
                {
                    "model_id": group.iloc[0]["model_id"],
                    "label": group.iloc[0]["label"],
                    "family": group.iloc[0]["family"],
                    "metric": metric_name,
                    "auc": summary["auc"],
                    "ci_lower": summary["ci_lower"],
                    "ci_upper": summary["ci_upper"],
                    "color": group.iloc[0]["color"],
                    "fold_count": int(group["fold_index"].nunique()),
                    "n_test_rows": int(feature_rows.shape[0]),
                    "n_test_participants": int(feature_rows["SEQN"].nunique()),
                    "aggregation_mode": "pooled_test_folds",
                    "source_path": ";".join(group["participant_predictions_path"].tolist()),
                }
            )

    if baseline_fold_metrics is not None and not baseline_fold_metrics.empty:
        for baseline_index, (_, group) in enumerate(baseline_fold_metrics.groupby("model_id", sort=False)):
            covariates = _load_covariates(Path(group.iloc[0]["covariates_parquet"]))
            pooled_scored_test = pd.concat(
                [_score_baseline_fold(covariates, Path(fold_dir)) for fold_dir in group["fold_dir"].tolist()],
                ignore_index=True,
            )
            _validate_no_duplicate_rows(
                pooled_scored_test,
                subset=["SEQN"],
                context=f"pooled baseline test rows for {group.iloc[0]['label']}",
            )
            summary = _bootstrap_auroc(
                pooled_scored_test["target"],
                pooled_scored_test["probability"],
                n_resamples=n_resamples,
                seed=seed + 1000 + baseline_index,
            )
            rows.append(
                {
                    "model_id": group.iloc[0]["model_id"],
                    "label": group.iloc[0]["label"],
                    "family": group.iloc[0]["family"],
                    "metric": "single_bar",
                    "auc": summary["auc"],
                    "ci_lower": summary["ci_lower"],
                    "ci_upper": summary["ci_upper"],
                    "color": group.iloc[0]["color"],
                    "fold_count": int(group["fold_index"].nunique()),
                    "n_test_rows": int(pooled_scored_test.shape[0]),
                    "n_test_participants": int(pooled_scored_test["SEQN"].nunique()),
                    "aggregation_mode": "pooled_test_folds",
                    "source_path": ";".join(group["fold_dir"].tolist()),
                }
            )

    return pd.DataFrame(rows)


def _resolve_complete_models(cv_root: Path, *, expected_folds: int) -> dict[str, list[Path]]:
    model_to_folds: dict[str, list[Path]] = {}
    for model_dir in sorted(path for path in cv_root.iterdir() if path.is_dir()):
        fold_dirs = []
        for child in sorted(path for path in model_dir.iterdir() if path.is_dir()):
            if FOLD_DIR_PATTERN.fullmatch(child.name) is None:
                continue
            if not (child / "fold_summary.json").exists():
                continue
            if not _participant_predictions_path(child).exists():
                continue
            fold_dirs.append(child)
        if len(fold_dirs) == expected_folds:
            model_to_folds[model_dir.name] = sorted(fold_dirs, key=_parse_fold_index)
    return model_to_folds


def _participant_predictions_path(fold_dir: Path) -> Path:
    return fold_dir / "motionage_no_clamp" / "secondary_models" / "participant_predictions.csv"


def _compute_model_fold_aurocs(predictions: pd.DataFrame) -> dict[str, float]:
    test_rows = _test_rows(predictions)
    present = set(test_rows["feature_set"].dropna().unique().tolist())
    missing = [feature_set for feature_set in REQUIRED_FEATURE_SETS if feature_set not in present]
    if missing:
        raise KeyError(f"Missing required feature sets in participant predictions: {missing}")

    metrics = {}
    for feature_set, column_name in FEATURE_TO_AUC_COLUMN.items():
        feature_rows = test_rows[test_rows["feature_set"] == feature_set].copy()
        metrics[column_name] = _binary_auroc(feature_rows["target"], feature_rows["probability"])
    return metrics


def _test_rows(predictions: pd.DataFrame) -> pd.DataFrame:
    test_rows = predictions[predictions["split"] == "test"].copy()
    if test_rows.empty:
        raise ValueError("Participant predictions do not include any test rows.")
    return test_rows


def _validate_no_duplicate_rows(frame: pd.DataFrame, *, subset: list[str], context: str) -> None:
    duplicated = frame.duplicated(subset=subset, keep=False)
    if duplicated.any():
        raise ValueError(
            f"Found duplicated pooled test rows for {context} on keys {subset}; folds do not look disjoint."
        )


def _resolve_complete_fold_splits(fold_root: Path, *, expected_folds: int) -> list[Path]:
    fold_dirs = []
    for child in sorted(path for path in fold_root.iterdir() if path.is_dir()):
        if FOLD_DIR_PATTERN.fullmatch(child.name) is None:
            continue
        if not (child / "train_ids.csv").exists() or not (child / "test_ids.csv").exists():
            continue
        fold_dirs.append(child)
    if len(fold_dirs) != expected_folds:
        raise ValueError(
            f"Expected {expected_folds} complete fold split directories in {fold_root}, found {len(fold_dirs)}."
        )
    return sorted(fold_dirs, key=_parse_fold_index)


def _load_covariates(covariates_parquet: Path) -> pd.DataFrame:
    covariates = pd.read_parquet(covariates_parquet)
    required_columns = ["SEQN", "mortstat", "RIDAGEYR", "RIAGENDR"]
    missing = [column for column in required_columns if column not in covariates.columns]
    if missing:
        raise KeyError(f"Covariates parquet missing required columns: {missing}")
    return (
        covariates[required_columns]
        .dropna()
        .drop_duplicates(subset=["SEQN"])
        .assign(
            SEQN=lambda frame: pd.to_numeric(frame["SEQN"], errors="raise").astype("int64"),
            mortstat=lambda frame: pd.to_numeric(frame["mortstat"], errors="raise").astype("int64"),
            RIDAGEYR=lambda frame: pd.to_numeric(frame["RIDAGEYR"], errors="raise"),
            RIAGENDR=lambda frame: pd.to_numeric(frame["RIAGENDR"], errors="raise"),
        )
        .reset_index(drop=True)
    )


def _score_baseline_fold(covariates: pd.DataFrame, fold_dir: Path) -> pd.DataFrame:
    train_ids = pd.read_csv(fold_dir / "train_ids.csv")
    test_ids = pd.read_csv(fold_dir / "test_ids.csv")
    if "SEQN" not in train_ids.columns or "SEQN" not in test_ids.columns:
        raise KeyError(f"Fold split files in {fold_dir} must include an SEQN column.")

    train_df = train_ids[["SEQN"]].merge(covariates, on="SEQN", how="left", validate="one_to_one").dropna().copy()
    test_df = test_ids[["SEQN"]].merge(covariates, on="SEQN", how="left", validate="one_to_one").dropna().copy()
    if train_df.empty or test_df.empty:
        raise ValueError(f"Baseline fold {fold_dir.name} produced empty train or test data.")
    if train_df["mortstat"].nunique() < 2:
        raise ValueError(f"Baseline fold {fold_dir.name} needs both mortality classes in training data.")

    estimator = LogisticRegression(max_iter=1000)
    estimator.fit(train_df[["RIDAGEYR", "RIAGENDR"]], train_df["mortstat"])
    test_df["target"] = test_df["mortstat"].astype(int)
    test_df["probability"] = estimator.predict_proba(test_df[["RIDAGEYR", "RIAGENDR"]])[:, 1]
    return test_df[["SEQN", "target", "RIDAGEYR", "RIAGENDR", "probability"]].reset_index(drop=True)


def _binary_auroc(y_true: pd.Series, y_score: pd.Series) -> float:
    y_true_arr = pd.Series(y_true).to_numpy(dtype=float)
    y_score_arr = pd.Series(y_score).to_numpy(dtype=float)
    valid_mask = np.isfinite(y_true_arr) & np.isfinite(y_score_arr)
    y_true_arr = y_true_arr[valid_mask]
    y_score_arr = y_score_arr[valid_mask]
    if pd.Series(y_true_arr).nunique() < 2:
        return float("nan")
    return float(roc_auc_score(y_true_arr, y_score_arr))


def _bootstrap_auroc(
    y_true: pd.Series,
    y_score: pd.Series,
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    y_true_arr = pd.Series(y_true).to_numpy(dtype=float)
    y_score_arr = pd.Series(y_score).to_numpy(dtype=float)
    valid_mask = np.isfinite(y_true_arr) & np.isfinite(y_score_arr)
    y_true_arr = y_true_arr[valid_mask]
    y_score_arr = y_score_arr[valid_mask]
    auc = _binary_auroc(pd.Series(y_true_arr), pd.Series(y_score_arr))

    rng = np.random.default_rng(seed)
    idx = np.arange(y_true_arr.size)
    aucs: list[float] = []
    for _ in range(n_resamples):
        sample = rng.choice(idx, size=idx.size, replace=True)
        sampled_true = y_true_arr[sample]
        if pd.Series(sampled_true).nunique() < 2:
            continue
        aucs.append(float(roc_auc_score(sampled_true, y_score_arr[sample])))
    if not aucs:
        raise ValueError("Bootstrap failed to produce any valid AUROC resamples.")
    quantiles = np.asarray(aucs, dtype=float)
    return {
        "auc": auc,
        "ci_lower": float(np.quantile(quantiles, 0.025)),
        "ci_upper": float(np.quantile(quantiles, 0.975)),
    }


def _load_model_order(study_config_path: Path) -> list[str]:
    config = load_yaml_config(Path(study_config_path))
    return [str(entry["model_id"]) for entry in config.get("models", []) if "model_id" in entry]


def _load_official_feature_set(study_config_path: Path) -> str:
    config = load_yaml_config(Path(study_config_path))
    study = config.get("study", {})
    feature_set = study.get("official_feature_set")
    if feature_set is None:
        raise KeyError(f"study.official_feature_set is missing from {study_config_path}")
    return str(feature_set)


def _resolve_auc_column(feature_set: str) -> str:
    if feature_set not in FEATURE_TO_AUC_COLUMN:
        raise KeyError(f"Unsupported selection feature set: {feature_set}")
    return FEATURE_TO_AUC_COLUMN[feature_set]


def _parse_fold_index(fold_dir: Path) -> int:
    match = FOLD_DIR_PATTERN.fullmatch(fold_dir.name)
    if match is None:
        raise ValueError(f"Could not parse fold index from {fold_dir}")
    return int(match.group(1))


def _plot_label_for_model(model_id: str) -> str:
    if model_id in PLOT_LABELS:
        return PLOT_LABELS[model_id]
    return model_id.replace("_", " ")


def _plot_family_for_model(model_id: str) -> str:
    if model_id.startswith("gru"):
        return "gru"
    if model_id.startswith("transformer"):
        return "transformer"
    return "other"


def _plot_color_for_model(model_id: str) -> str:
    if model_id.startswith("gru"):
        if "level1" in model_id:
            return "#A38AD6"
        if "age_only" in model_id:
            return "#6F9FD8"
        return "#63B7C6"
    if model_id.startswith("transformer"):
        if "level1" in model_id:
            return "#7B6FD6"
        if "age_only" in model_id:
            return "#3FA7A3"
        return "#2A9D8F"
    return "#8A8A8A"


if __name__ == "__main__":
    main()
