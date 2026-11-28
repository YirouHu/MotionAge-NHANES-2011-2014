"""Helpers for mortstat activity-signal analysis."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from src.data.splits import load_precomputed_id_splits
from src.preprocessing.covariates import (
    StaticCovariatePreprocessor,
    build_static_covariate_table,
    fit_static_covariate_preprocessor,
    transform_static_covariates,
)
from src.training.data_pipeline import (
    apply_data_artifacts_to_config,
    build_all_dataloaders,
    build_eval_dataloaders,
    load_and_merge,
    split_ids,
)
from src.training.evaluate import align_meta_to_predictions, predict
from src.training.trainer import build_model, get_device
from src.utils.config import load_yaml_config
from src.utils.metrics import compute_all_metrics, logits_to_probabilities, select_binary_threshold


ModelKind = Literal["logistic_baseline", "gru_trial"]


@dataclass(frozen=True)
class AnalysisModelSpec:
    """Specification for one model included in the analysis."""

    model_id: str
    probability_column: str
    label: str
    kind: ModelKind
    source_path: str


@dataclass(frozen=True)
class BaselineFeatureSelection:
    """Resolved feature columns for a logistic baseline."""

    id_column: str
    target_column: str
    numeric_columns: list[str]
    categorical_columns: list[str]
    source_parquet: str


@dataclass(frozen=True)
class ModelOutput:
    """Participant-level probabilities plus model metadata."""

    spec: AnalysisModelSpec
    probabilities: pd.DataFrame
    selected_threshold: float
    overall_metrics: pd.DataFrame
    source_summary: dict[str, Any]


def default_model_specs(repo_root: str | Path) -> tuple[AnalysisModelSpec, ...]:
    """Return the fixed model family for the activity-signal analysis."""
    root = Path(repo_root)
    baseline_root = root / "experiments" / "mortstat_covariate_baselines_60m" / "core_v1"
    return (
        AnalysisModelSpec(
            model_id="age_only",
            probability_column="prob_age_only",
            label="Logistic age_only",
            kind="logistic_baseline",
            source_path=str(_find_latest_completed_baseline_run(baseline_root / "age_only")),
        ),
        AnalysisModelSpec(
            model_id="age_l1",
            probability_column="prob_age_l1",
            label="Logistic age_plus_l1",
            kind="logistic_baseline",
            source_path=str(_find_latest_completed_baseline_run(baseline_root / "age_plus_l1")),
        ),
        AnalysisModelSpec(
            model_id="activity_only",
            probability_column="prob_activity_only",
            label="GRU activity_only",
            kind="gru_trial",
            source_path=str(
                _resolve_latest_analysis_trial_dir(
                    root / "experiments" / "gru_mortstat_60m" / "scratch_tuning"
                )
            ),
        ),
        AnalysisModelSpec(
            model_id="activity_l1_latefusion",
            probability_column="prob_activity_l1_latefusion",
            label="GRU activity_plus_l1_latefusion",
            kind="gru_trial",
            source_path=str(
                _resolve_latest_analysis_trial_dir(
                    root
                    / "experiments"
                    / "gru_mortstat_covariates_60m"
                    / "core_v1"
                    / "level1_latefusion_scratch"
                )
            ),
        ),
        AnalysisModelSpec(
            model_id="activity_l1_residual",
            probability_column="prob_activity_l1_residual",
            label="GRU activity_plus_l1_residual",
            kind="gru_trial",
            source_path=str(
                _resolve_latest_analysis_trial_dir(
                    root
                    / "experiments"
                    / "gru_mortstat_covariates_60m"
                    / "core_v1"
                    / "level1_residual_fusion_scratch"
                )
            ),
        ),
    )


def default_gru_population_reference_trial_dir(repo_root: str | Path) -> Path:
    """Return the GRU trial used to define the activity-valid participant population."""
    root = Path(repo_root)
    try:
        return _resolve_latest_analysis_trial_dir(
            root / "experiments" / "gru_mortstat_60m" / "scratch_tuning"
        )
    except FileNotFoundError:
        return (
            root
            / "experiments"
            / "gru_mortstat"
            / "scratch_tuning"
            / "formal_tuning_202603300128"
            / "trial_0"
        )


def compute_gru_valid_split_ids(
    trial_dir: str | Path,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, int]]]:
    """Compute the participant IDs that survive GRU windowing for each split."""
    trial_dir = Path(trial_dir).resolve()
    config = load_yaml_config(trial_dir / "config.yaml")
    device = get_device(config)
    df = load_and_merge(config)
    requested_split_ids = split_ids(df, config)
    data = build_all_dataloaders(df, requested_split_ids, config, device_is_cuda=device.type == "cuda")
    arrays = data["arrays"]

    valid_split_ids: dict[str, np.ndarray] = {}
    population_summary: dict[str, dict[str, int]] = {}
    for split_name in ("train", "val", "test"):
        meta = arrays[split_name].get("meta")
        if meta is None or "id" not in meta.columns:
            raise KeyError(f"Expected window metadata with an 'id' column for split '{split_name}' in {trial_dir}")
        valid_ids = np.unique(meta["id"].to_numpy())
        valid_split_ids[split_name] = valid_ids
        population_summary[split_name] = {
            "requested_ids": int(len(requested_split_ids[split_name])),
            "valid_ids": int(len(valid_ids)),
            "dropped_ids": int(len(requested_split_ids[split_name]) - len(valid_ids)),
        }
    return valid_split_ids, population_summary


def run_activity_signal_analysis(
    *,
    repo_root: str | Path,
    output_dir: str | Path,
    split_dir: str | Path,
    bootstrap_samples: int = 1000,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Run the full activity-signal analysis and write outputs."""
    repo_root = Path(repo_root).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    specs = default_model_specs(repo_root)
    population_trial_dir = default_gru_population_reference_trial_dir(repo_root)
    matched_split_ids, population_summary = compute_gru_valid_split_ids(population_trial_dir)
    outputs = [
        load_model_output(
            spec,
            repo_root=repo_root,
            split_dir=split_dir,
            random_seed=random_seed,
            matched_split_ids=matched_split_ids,
        )
        for spec in specs
    ]

    participant_table = build_participant_prediction_table(
        model_outputs=outputs,
        split_ids=matched_split_ids,
        age_parquet=repo_root / "data" / "processed" / "nhanes_mortality_covariates" / "nhanes_mortality_covariates_l1.parquet",
    )
    age_band_edges = compute_train_age_band_edges(participant_table)
    participant_table["age_band"] = assign_age_bands(participant_table["RIDAGEYR"], age_band_edges)

    threshold_map = {
        output.spec.probability_column: float(output.selected_threshold)
        for output in outputs
    }
    label_map = {
        output.spec.probability_column: output.spec.label
        for output in outputs
    }

    overall_metrics = build_overall_metrics_table(participant_table, outputs, threshold_map)
    within_age_band = build_within_age_band_summary(
        participant_table,
        probability_columns=[spec.probability_column for spec in specs],
        label_map=label_map,
        threshold_map=threshold_map,
    )
    delta_summary = build_delta_over_static_baseline_summary(
        participant_table,
        reference_column="prob_age_l1",
        comparison_columns=["prob_activity_l1_latefusion", "prob_activity_l1_residual"],
        label_map=label_map,
        threshold_map=threshold_map,
    )
    class_delta = build_class_conditional_delta_summary(
        participant_table,
        reference_column="prob_age_l1",
        comparison_columns=["prob_activity_l1_latefusion", "prob_activity_l1_residual"],
        label_map=label_map,
    )
    top_risk = build_top_risk_capture_summary(
        participant_table,
        reference_column="prob_age_l1",
        comparison_columns=["prob_activity_l1_latefusion", "prob_activity_l1_residual"],
        label_map=label_map,
    )
    bootstrap_summary = build_bootstrap_delta_summary(
        participant_table,
        reference_column="prob_age_l1",
        comparison_columns=["prob_activity_l1_latefusion", "prob_activity_l1_residual"],
        label_map=label_map,
        threshold_map=threshold_map,
        bootstrap_samples=bootstrap_samples,
        random_seed=random_seed,
    )
    sanity_check = build_sanity_check_table(outputs)

    _write_dataframe(output_dir / "participant_predictions.csv", participant_table)
    participant_table.to_parquet(output_dir / "participant_predictions.parquet", index=False)
    _write_dataframe(output_dir / "overall_model_metrics.csv", overall_metrics)
    _write_dataframe(output_dir / "within_age_band_summary.csv", within_age_band)
    _write_dataframe(output_dir / "delta_over_static_baseline_summary.csv", delta_summary)
    _write_dataframe(output_dir / "class_conditional_delta_summary.csv", class_delta)
    _write_dataframe(output_dir / "top_risk_capture_summary.csv", top_risk)
    _write_dataframe(output_dir / "bootstrap_delta_summary.csv", bootstrap_summary)
    _write_dataframe(output_dir / "sanity_check_metrics.csv", sanity_check)

    _write_markdown_table(output_dir / "overall_model_metrics.md", overall_metrics)
    _write_markdown_table(output_dir / "within_age_band_summary.md", within_age_band)
    _write_markdown_table(output_dir / "delta_over_static_baseline_summary.md", delta_summary)
    _write_markdown_table(output_dir / "class_conditional_delta_summary.md", class_delta)
    _write_markdown_table(output_dir / "top_risk_capture_summary.md", top_risk)
    _write_markdown_table(output_dir / "bootstrap_delta_summary.md", bootstrap_summary)
    _write_markdown_table(output_dir / "sanity_check_metrics.md", sanity_check)

    manifest = {
        "analysis_scope": "mortstat_activity_signal_analysis_60m",
        "output_dir": str(output_dir),
        "split_dir": str(Path(split_dir).resolve()),
        "bootstrap_samples": int(bootstrap_samples),
        "random_seed": int(random_seed),
        "population_mode": "match_gru_valid_participants",
        "population_reference_trial_dir": str(population_trial_dir),
        "population_summary": population_summary,
        "age_band_edges": [float(edge) for edge in age_band_edges],
        "age_band_labels": age_band_labels(age_band_edges),
        "models": [
            {
                **asdict(output.spec),
                "selected_threshold": float(output.selected_threshold),
                "source_summary": output.source_summary,
            }
            for output in outputs
        ],
        "outputs": {
            "participant_predictions_csv": str(output_dir / "participant_predictions.csv"),
            "participant_predictions_parquet": str(output_dir / "participant_predictions.parquet"),
            "overall_model_metrics_csv": str(output_dir / "overall_model_metrics.csv"),
            "within_age_band_summary_csv": str(output_dir / "within_age_band_summary.csv"),
            "delta_over_static_baseline_summary_csv": str(output_dir / "delta_over_static_baseline_summary.csv"),
            "class_conditional_delta_summary_csv": str(output_dir / "class_conditional_delta_summary.csv"),
            "top_risk_capture_summary_csv": str(output_dir / "top_risk_capture_summary.csv"),
            "bootstrap_delta_summary_csv": str(output_dir / "bootstrap_delta_summary.csv"),
            "sanity_check_metrics_csv": str(output_dir / "sanity_check_metrics.csv"),
        },
    }
    _write_json(output_dir / "analysis_manifest.json", manifest)
    _write_summary_markdown(
        output_dir / "summary.md",
        overall_metrics=overall_metrics,
        delta_summary=delta_summary,
        bootstrap_summary=bootstrap_summary,
        age_band_edges=age_band_edges,
        population_summary=population_summary,
    )
    return manifest


def load_model_output(
    spec: AnalysisModelSpec,
    *,
    repo_root: Path,
    split_dir: str | Path,
    random_seed: int,
    matched_split_ids: dict[str, np.ndarray] | None = None,
) -> ModelOutput:
    """Load participant-level probabilities for one analysis model."""
    if spec.kind == "logistic_baseline":
        return _fit_logistic_baseline(
            spec,
            split_dir=split_dir,
            random_seed=random_seed,
            matched_split_ids=matched_split_ids,
        )
    return _load_gru_trial_output(spec, repo_root=repo_root)


def _fit_logistic_baseline(
    spec: AnalysisModelSpec,
    *,
    split_dir: str | Path,
    random_seed: int,
    matched_split_ids: dict[str, np.ndarray] | None = None,
) -> ModelOutput:
    """Refit a logistic baseline using the locked baseline manifest."""
    run_manifest = _load_json(Path(spec.source_path) / "run_manifest.json")
    feature_selection = _baseline_feature_selection(run_manifest)
    split_ids = (
        _clone_split_ids(matched_split_ids)
        if matched_split_ids is not None
        else load_precomputed_id_splits(split_dir, id_column=feature_selection.id_column)
    )
    raw = pd.read_parquet(feature_selection.source_parquet)

    split_tables = _prepare_baseline_split_tables(
        raw,
        split_ids=split_ids,
        feature_selection=feature_selection,
    )
    preprocessor = fit_static_covariate_preprocessor(
        split_tables["train"][
            [feature_selection.id_column, *feature_selection.numeric_columns, *feature_selection.categorical_columns]
        ],
        id_column=feature_selection.id_column,
        numeric_columns=feature_selection.numeric_columns,
        categorical_columns=feature_selection.categorical_columns,
    )

    transformed = {
        split_name: transform_static_covariates(
            split_tables[split_name][
                [feature_selection.id_column, *feature_selection.numeric_columns, *feature_selection.categorical_columns]
            ],
            preprocessor,
        )
        for split_name in ("train", "val", "test")
    }

    design_by_split: dict[str, np.ndarray] = {}
    targets_by_split: dict[str, np.ndarray] = {}
    ids_by_split: dict[str, np.ndarray] = {}
    for split_name, split_table in split_tables.items():
        matrix, _ = _build_logistic_design_matrix(transformed[split_name], preprocessor=preprocessor)
        design_by_split[split_name] = matrix
        ids_by_split[split_name] = split_table[feature_selection.id_column].to_numpy()
        targets_by_split[split_name] = pd.to_numeric(
            split_table[feature_selection.target_column],
            errors="coerce",
        ).to_numpy(dtype=np.int64)

    y_train = targets_by_split["train"]
    positive_count = int(np.sum(y_train == 1))
    negative_count = int(np.sum(y_train == 0))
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
        split_name: model.predict_proba(design_by_split[split_name])[:, 1].astype(np.float64)
        for split_name in ("train", "val", "test")
    }
    selected_threshold, _ = select_binary_threshold(
        targets_by_split["val"],
        probabilities["val"],
        metric=str(run_manifest.get("threshold_metric", "balanced_accuracy")),
    )

    rows: list[pd.DataFrame] = []
    overall_rows: list[dict[str, Any]] = []
    for split_name in ("train", "val", "test"):
        frame = pd.DataFrame(
            {
                "SEQN": ids_by_split[split_name],
                "split": split_name,
                "mortstat": targets_by_split[split_name],
                spec.probability_column: probabilities[split_name],
            }
        )
        rows.append(frame)
        metrics = compute_all_metrics(
            targets_by_split[split_name],
            probabilities[split_name],
            task_type="binary_classification",
            threshold=selected_threshold,
        )
        overall_rows.append(
            {
                "model": spec.label,
                "split": split_name,
                "n_participants": int(len(frame)),
                "positive_count": int(np.sum(targets_by_split[split_name] == 1)),
                "threshold": float(selected_threshold),
                **{key: float(value) for key, value in metrics.items()},
            }
        )

    return ModelOutput(
        spec=spec,
        probabilities=pd.concat(rows, ignore_index=True),
        selected_threshold=float(selected_threshold),
        overall_metrics=pd.DataFrame(overall_rows),
        source_summary={
            "source_type": "baseline_run_manifest",
            "run_dir": str(Path(spec.source_path).resolve()),
            "selected_threshold_in_source_run": float(run_manifest["selected_threshold"]),
            "threshold_metric": str(run_manifest["threshold_metric"]),
            "population_mode": "match_gru_valid_participants" if matched_split_ids is not None else "full_precomputed_split",
        },
    )


def _load_gru_trial_output(
    spec: AnalysisModelSpec,
    *,
    repo_root: Path,
) -> ModelOutput:
    """Run inference from an existing GRU trial checkpoint and aggregate to participant level."""
    trial_dir = Path(spec.source_path).resolve()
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

    rows: list[pd.DataFrame] = []
    overall_rows: list[dict[str, Any]] = []
    selected_threshold = _load_selected_threshold(trial_dir / "metrics" / "final_metrics_eval_only.json")

    for split_name in ("train", "val", "test"):
        preds, targets = predict(model, eval_loaders[split_name], device)
        probs = logits_to_probabilities(preds)
        meta = arrays[split_name].get("meta")
        if meta is None or len(meta) == 0:
            raise ValueError(f"Expected non-empty window metadata for split '{split_name}' in {trial_dir}")
        frame = aggregate_probabilities_with_ids(
            probs=probs,
            targets=targets,
            meta=meta,
            probability_column=spec.probability_column,
            id_column="SEQN",
        )
        frame.insert(1, "split", split_name)
        rows.append(frame)

        metrics = compute_all_metrics(
            frame["mortstat"].to_numpy(),
            frame[spec.probability_column].to_numpy(),
            task_type="binary_classification",
            threshold=selected_threshold,
        )
        overall_rows.append(
            {
                "model": spec.label,
                "split": split_name,
                "n_participants": int(len(frame)),
                "positive_count": int(np.sum(frame["mortstat"].to_numpy() == 1)),
                "threshold": float(selected_threshold),
                **{key: float(value) for key, value in metrics.items()},
            }
        )

    return ModelOutput(
        spec=spec,
        probabilities=pd.concat(rows, ignore_index=True),
        selected_threshold=float(selected_threshold),
        overall_metrics=pd.DataFrame(overall_rows),
        source_summary={
            "source_type": "gru_trial",
            "trial_dir": str(trial_dir),
            "config_path": str(trial_dir / "config.yaml"),
            "checkpoint_path": str(trial_dir / "checkpoints" / "best_model.pt"),
        },
    )


def aggregate_probabilities_with_ids(
    *,
    probs: np.ndarray,
    targets: np.ndarray,
    meta: pd.DataFrame,
    probability_column: str,
    id_column: str = "SEQN",
) -> pd.DataFrame:
    """Average window probabilities back to participant level while preserving IDs."""
    probs_arr = np.asarray(probs, dtype=np.float64).reshape(-1)
    targets_arr = np.asarray(targets, dtype=np.int64).reshape(-1)
    aligned_meta = align_meta_to_predictions(meta, probs_arr.shape[0])
    frame = pd.DataFrame(
        {
            id_column: aligned_meta["id"].to_numpy(),
            probability_column: probs_arr,
            "mortstat": targets_arr,
        }
    )
    aggregated = (
        frame.groupby(id_column, sort=True)
        .agg(
            **{
                probability_column: (probability_column, "mean"),
                "mortstat": ("mortstat", "first"),
            }
        )
        .reset_index()
    )
    return aggregated


def build_participant_prediction_table(
    *,
    model_outputs: list[ModelOutput],
    split_ids: dict[str, np.ndarray],
    age_parquet: str | Path,
) -> pd.DataFrame:
    """Join all model probability columns onto a shared participant table."""
    base_rows: list[pd.DataFrame] = []
    age_df = pd.read_parquet(age_parquet, columns=["SEQN", "RIDAGEYR", "mortstat"]).drop_duplicates(subset=["SEQN"])

    for split_name in ("train", "val", "test"):
        split_frame = pd.DataFrame({"SEQN": split_ids[split_name]})
        split_frame["split"] = split_name
        base_rows.append(split_frame)
    participant_table = pd.concat(base_rows, ignore_index=True).merge(age_df, on="SEQN", how="left", validate="one_to_one")

    for output in model_outputs:
        joined = output.probabilities[["SEQN", "split", "mortstat", output.spec.probability_column]].copy()
        target_check_column = f"target_check::{output.spec.probability_column}"
        joined = joined.rename(columns={"mortstat": target_check_column})
        participant_table = participant_table.merge(
            joined,
            on=["SEQN", "split"],
            how="left",
            validate="one_to_one",
        )
        available_mask = participant_table[output.spec.probability_column].notna()
        comparison_mask = available_mask & participant_table[target_check_column].notna()
        mismatch_mask = pd.Series(False, index=participant_table.index)
        mismatch_mask.loc[comparison_mask] = (
            participant_table.loc[comparison_mask, "mortstat"].astype(int)
            != participant_table.loc[comparison_mask, target_check_column].astype(int)
        )
        if bool(mismatch_mask.any()):
            raise ValueError(f"Target mismatch detected while joining {output.spec.label}")
        participant_table = participant_table.drop(columns=[target_check_column])

    probability_columns = [output.spec.probability_column for output in model_outputs]
    if participant_table[probability_columns].isna().any().any():
        missing_columns = [column for column in probability_columns if participant_table[column].isna().any()]
        raise ValueError(f"Missing participant probabilities after join for columns: {missing_columns}")

    participant_table = participant_table.sort_values(["split", "SEQN"]).reset_index(drop=True)
    return participant_table


def build_overall_metrics_table(
    participant_table: pd.DataFrame,
    model_outputs: list[ModelOutput],
    threshold_map: dict[str, float],
) -> pd.DataFrame:
    """Compute overall participant-level metrics for all models."""
    rows: list[dict[str, Any]] = []
    for output in model_outputs:
        probability_column = output.spec.probability_column
        for split_name in ("train", "val", "test"):
            frame = participant_table[
                (participant_table["split"] == split_name) & participant_table[probability_column].notna()
            ]
            metrics = compute_all_metrics(
                frame["mortstat"].to_numpy(),
                frame[probability_column].to_numpy(),
                task_type="binary_classification",
                threshold=threshold_map[probability_column],
            )
            rows.append(
                {
                    "model": output.spec.label,
                    "split": split_name,
                    "n_participants": int(len(frame)),
                    "positive_count": int(np.sum(frame["mortstat"].to_numpy() == 1)),
                    "threshold": float(threshold_map[probability_column]),
                    **{key: float(value) for key, value in metrics.items()},
                }
            )
    return pd.DataFrame(rows)


def compute_train_age_band_edges(participant_table: pd.DataFrame) -> list[float]:
    """Compute stable 3-band edges from the training split age distribution."""
    train_ages = participant_table.loc[participant_table["split"] == "train", "RIDAGEYR"].astype(float)
    quantiles = train_ages.quantile([0.0, 0.5, 0.75, 1.0]).to_numpy(dtype=float).tolist()
    edges: list[float] = []
    for value in quantiles:
        if not edges or value > edges[-1]:
            edges.append(float(value))
    if len(edges) != 4:
        raise ValueError(f"Expected 4 monotonic age-band edges, got {edges}")
    return edges


def age_band_labels(edges: list[float]) -> list[str]:
    """Return display labels for age-band edges."""
    labels: list[str] = []
    for idx in range(len(edges) - 1):
        left = int(round(edges[idx]))
        right = int(round(edges[idx + 1]))
        display_left = left if idx == 0 else left + 1
        labels.append(f"{display_left}-{right}")
    return labels


def assign_age_bands(ages: pd.Series, edges: list[float]) -> pd.Categorical:
    """Assign each participant to a display-ready age band."""
    labels = age_band_labels(edges)
    return pd.cut(
        pd.to_numeric(ages, errors="coerce"),
        bins=edges,
        labels=labels,
        include_lowest=True,
        right=True,
    )


def build_within_age_band_summary(
    participant_table: pd.DataFrame,
    *,
    probability_columns: list[str],
    label_map: dict[str, str],
    threshold_map: dict[str, float],
) -> pd.DataFrame:
    """Summarize model performance within fixed age bands."""
    rows: list[dict[str, Any]] = []
    for split_name in ("val", "test"):
        split_frame = participant_table[participant_table["split"] == split_name].copy()
        for age_band, band_frame in split_frame.groupby("age_band", observed=False):
            if pd.isna(age_band):
                continue
            for probability_column in probability_columns:
                eval_frame = band_frame[band_frame[probability_column].notna()]
                if eval_frame.empty:
                    continue
                y_true = eval_frame["mortstat"].to_numpy()
                positive_count = int(np.sum(y_true == 1))
                metrics = compute_all_metrics(
                    y_true,
                    eval_frame[probability_column].to_numpy(),
                    task_type="binary_classification",
                    threshold=threshold_map[probability_column],
                )
                rows.append(
                    {
                        "split": split_name,
                        "age_band": str(age_band),
                        "model": label_map[probability_column],
                        "n_participants": int(len(eval_frame)),
                        "positive_count": positive_count,
                        "positive_rate": float(positive_count / len(eval_frame)),
                        "threshold": float(threshold_map[probability_column]),
                        **{key: float(value) for key, value in metrics.items()},
                    }
                )
    return pd.DataFrame(rows)


def build_delta_over_static_baseline_summary(
    participant_table: pd.DataFrame,
    *,
    reference_column: str,
    comparison_columns: list[str],
    label_map: dict[str, str],
    threshold_map: dict[str, float],
) -> pd.DataFrame:
    """Compare multimodal models against the static age+L1 baseline."""
    rows: list[dict[str, Any]] = []
    tracked_metrics = ("auprc", "auroc", "accuracy", "balanced_accuracy", "precision", "recall", "f1")
    for split_name in ("val", "test"):
        for comparison_column in comparison_columns:
            frame = participant_table[
                (participant_table["split"] == split_name)
                & participant_table[reference_column].notna()
                & participant_table[comparison_column].notna()
            ]
            if frame.empty:
                continue
            y_true = frame["mortstat"].to_numpy()
            reference_metrics = compute_all_metrics(
                y_true,
                frame[reference_column].to_numpy(),
                task_type="binary_classification",
                threshold=threshold_map[reference_column],
            )
            comparison_metrics = compute_all_metrics(
                y_true,
                frame[comparison_column].to_numpy(),
                task_type="binary_classification",
                threshold=threshold_map[comparison_column],
            )
            row: dict[str, Any] = {
                "split": split_name,
                "reference_model": label_map[reference_column],
                "comparison_model": label_map[comparison_column],
                "n_participants": int(len(frame)),
                "positive_count": int(np.sum(y_true == 1)),
                "reference_threshold": float(threshold_map[reference_column]),
                "comparison_threshold": float(threshold_map[comparison_column]),
            }
            for metric_name in tracked_metrics:
                row[f"reference_{metric_name}"] = float(reference_metrics[metric_name])
                row[f"comparison_{metric_name}"] = float(comparison_metrics[metric_name])
                row[f"delta_{metric_name}"] = float(comparison_metrics[metric_name] - reference_metrics[metric_name])
            rows.append(row)
    return pd.DataFrame(rows)


def build_class_conditional_delta_summary(
    participant_table: pd.DataFrame,
    *,
    reference_column: str,
    comparison_columns: list[str],
    label_map: dict[str, str],
) -> pd.DataFrame:
    """Summarize participant-level probability deltas by true outcome."""
    rows: list[dict[str, Any]] = []
    quantiles = (0.1, 0.25, 0.5, 0.75, 0.9)
    outcome_label_map = {0: "survivor", 1: "death"}
    for split_name in ("val", "test"):
        for comparison_column in comparison_columns:
            frame = participant_table[
                (participant_table["split"] == split_name)
                & participant_table[reference_column].notna()
                & participant_table[comparison_column].notna()
            ]
            if frame.empty:
                continue
            delta = frame[comparison_column].to_numpy() - frame[reference_column].to_numpy()
            delta_frame = pd.DataFrame(
                {
                    "mortstat": frame["mortstat"].to_numpy(),
                    "delta_p": delta,
                }
            )
            for outcome, outcome_frame in delta_frame.groupby("mortstat"):
                values = outcome_frame["delta_p"].to_numpy(dtype=np.float64)
                row = {
                    "split": split_name,
                    "reference_model": label_map[reference_column],
                    "comparison_model": label_map[comparison_column],
                    "outcome_group": outcome_label_map[int(outcome)],
                    "n_participants": int(len(values)),
                    "mean_delta_p": float(np.mean(values)),
                    "median_delta_p": float(np.median(values)),
                }
                for quantile in quantiles:
                    row[f"q{int(quantile * 100):02d}_delta_p"] = float(np.quantile(values, quantile))
                rows.append(row)
    return pd.DataFrame(rows)


def build_top_risk_capture_summary(
    participant_table: pd.DataFrame,
    *,
    reference_column: str,
    comparison_columns: list[str],
    label_map: dict[str, str],
    fractions: tuple[float, ...] = (0.1, 0.2),
) -> pd.DataFrame:
    """Measure high-risk capture changes relative to the static baseline."""
    rows: list[dict[str, Any]] = []
    for split_name in ("val", "test"):
        split_frame = participant_table[participant_table["split"] == split_name].copy()
        if split_frame.empty:
            continue
        for fraction in fractions:
            for comparison_column in comparison_columns:
                frame = split_frame[
                    split_frame[reference_column].notna() & split_frame[comparison_column].notna()
                ].copy()
                if frame.empty:
                    continue
                total_deaths = int(frame["mortstat"].sum())
                top_k = max(1, int(math.ceil(len(frame) * fraction)))
                reference_top = _top_risk_members(frame, reference_column, top_k)
                reference_deaths = int(reference_top["mortstat"].sum())
                reference_ids = set(reference_top["SEQN"].tolist())
                comparison_top = _top_risk_members(frame, comparison_column, top_k)
                comparison_deaths = int(comparison_top["mortstat"].sum())
                comparison_ids = set(comparison_top["SEQN"].tolist())
                entrants = comparison_ids.difference(reference_ids)
                removed = reference_ids.difference(comparison_ids)
                entrant_deaths = int(frame[frame["SEQN"].isin(entrants)]["mortstat"].sum())
                removed_deaths = int(frame[frame["SEQN"].isin(removed)]["mortstat"].sum())
                rows.append(
                    {
                        "split": split_name,
                        "reference_model": label_map[reference_column],
                        "comparison_model": label_map[comparison_column],
                        "risk_fraction": float(fraction),
                        "top_k": int(top_k),
                        "total_deaths": total_deaths,
                        "reference_deaths_captured": reference_deaths,
                        "comparison_deaths_captured": comparison_deaths,
                        "reference_capture_rate": float(reference_deaths / total_deaths) if total_deaths else float("nan"),
                        "comparison_capture_rate": float(comparison_deaths / total_deaths) if total_deaths else float("nan"),
                        "delta_deaths_captured": int(comparison_deaths - reference_deaths),
                        "delta_capture_rate": float((comparison_deaths - reference_deaths) / total_deaths) if total_deaths else float("nan"),
                        "entrants": int(len(entrants)),
                        "removed": int(len(removed)),
                        "entrant_deaths": entrant_deaths,
                        "removed_deaths": removed_deaths,
                    }
                )
    return pd.DataFrame(rows)


def build_bootstrap_delta_summary(
    participant_table: pd.DataFrame,
    *,
    reference_column: str,
    comparison_columns: list[str],
    label_map: dict[str, str],
    threshold_map: dict[str, float],
    bootstrap_samples: int,
    random_seed: int,
) -> pd.DataFrame:
    """Bootstrap uncertainty for delta metrics on the test split."""
    rng = np.random.default_rng(random_seed)
    tracked_metrics = ("auprc", "auroc", "balanced_accuracy")
    rows: list[dict[str, Any]] = []

    for comparison_column in comparison_columns:
        frame = participant_table[
            (participant_table["split"] == "test")
            & participant_table[reference_column].notna()
            & participant_table[comparison_column].notna()
        ].reset_index(drop=True)
        if frame.empty:
            continue
        y_true = frame["mortstat"].to_numpy(dtype=np.int64)
        observed_reference = compute_all_metrics(
            y_true,
            frame[reference_column].to_numpy(),
            task_type="binary_classification",
            threshold=threshold_map[reference_column],
        )
        observed_comparison = compute_all_metrics(
            y_true,
            frame[comparison_column].to_numpy(),
            task_type="binary_classification",
            threshold=threshold_map[comparison_column],
        )
        delta_samples = {metric_name: [] for metric_name in tracked_metrics}

        for _ in range(int(bootstrap_samples)):
            indices = rng.integers(0, len(frame), size=len(frame))
            sample_y = y_true[indices]
            sample_reference = compute_all_metrics(
                sample_y,
                frame[reference_column].to_numpy()[indices],
                task_type="binary_classification",
                threshold=threshold_map[reference_column],
            )
            sample_comparison = compute_all_metrics(
                sample_y,
                frame[comparison_column].to_numpy()[indices],
                task_type="binary_classification",
                threshold=threshold_map[comparison_column],
            )
            for metric_name in tracked_metrics:
                delta_samples[metric_name].append(sample_comparison[metric_name] - sample_reference[metric_name])

        for metric_name in tracked_metrics:
            samples = np.asarray(delta_samples[metric_name], dtype=np.float64)
            rows.append(
                {
                    "split": "test",
                    "reference_model": label_map[reference_column],
                    "comparison_model": label_map[comparison_column],
                    "metric": metric_name,
                    "observed_reference": float(observed_reference[metric_name]),
                    "observed_comparison": float(observed_comparison[metric_name]),
                    "observed_delta": float(observed_comparison[metric_name] - observed_reference[metric_name]),
                    "bootstrap_mean_delta": float(np.mean(samples)),
                    "ci95_lower": float(np.quantile(samples, 0.025)),
                    "ci95_upper": float(np.quantile(samples, 0.975)),
                    "bootstrap_samples": int(bootstrap_samples),
                }
            )
    return pd.DataFrame(rows)


def build_sanity_check_table(model_outputs: list[ModelOutput]) -> pd.DataFrame:
    """Compare recomputed metrics against source run metrics when available."""
    rows: list[dict[str, Any]] = []
    for output in model_outputs:
        if output.spec.kind == "gru_trial":
            source_metrics_path = Path(output.spec.source_path) / "metrics" / "final_metrics_eval_only.json"
        else:
            source_metrics_path = Path(output.spec.source_path) / "metrics" / "final_metrics_eval_only.json"
        source_metrics = _load_json(source_metrics_path)
        for split_name in ("train", "val", "test"):
            source_split = source_metrics[split_name]
            recomputed_row = output.overall_metrics[output.overall_metrics["split"] == split_name].iloc[0]
            for metric_name in ("auprc", "auroc", "accuracy", "balanced_accuracy"):
                rows.append(
                    {
                        "model": output.spec.label,
                        "split": split_name,
                        "metric": metric_name,
                        "source_value": float(source_split[metric_name]),
                        "recomputed_value": float(recomputed_row[metric_name]),
                        "abs_diff": float(abs(float(source_split[metric_name]) - float(recomputed_row[metric_name]))),
                    }
                )
    return pd.DataFrame(rows)


def _baseline_feature_selection(run_manifest: dict[str, Any]) -> BaselineFeatureSelection:
    """Extract baseline feature-selection info from a stored run manifest."""
    selection = run_manifest["feature_selection"]
    return BaselineFeatureSelection(
        id_column=str(selection["id_column"]),
        target_column=str(selection["target_column"]),
        numeric_columns=[str(value) for value in selection["numeric_columns"]],
        categorical_columns=[str(value) for value in selection["categorical_columns"]],
        source_parquet=str(selection["source_parquet"]),
    )


def _prepare_baseline_split_tables(
    raw: pd.DataFrame,
    *,
    split_ids: dict[str, np.ndarray],
    feature_selection: BaselineFeatureSelection,
) -> dict[str, pd.DataFrame]:
    """Subset a baseline covariate artifact to the precomputed split IDs."""
    requested = [
        feature_selection.id_column,
        feature_selection.target_column,
        *feature_selection.numeric_columns,
        *feature_selection.categorical_columns,
    ]
    missing = [column for column in requested if column not in raw.columns]
    if missing:
        raise KeyError(f"Missing required columns in baseline covariate artifact: {missing}")

    table = raw[requested].copy()
    if table[feature_selection.id_column].duplicated().any():
        raise ValueError(
            f"Covariate artifact must be one row per participant for '{feature_selection.id_column}'."
        )

    indexed = table.set_index(feature_selection.id_column, drop=False)
    split_tables: dict[str, pd.DataFrame] = {}
    for split_name in ("train", "val", "test"):
        ids = pd.Index(split_ids[split_name].tolist(), name=feature_selection.id_column)
        split_table = indexed.loc[ids].reset_index(drop=True)
        feature_table = build_static_covariate_table(
            split_table[
                [
                    feature_selection.id_column,
                    *feature_selection.numeric_columns,
                    *feature_selection.categorical_columns,
                ]
            ],
            id_column=feature_selection.id_column,
            numeric_columns=feature_selection.numeric_columns,
            categorical_columns=feature_selection.categorical_columns,
        )
        split_targets = pd.to_numeric(split_table[feature_selection.target_column], errors="coerce")
        if not split_targets.isin([0, 1]).all():
            raise ValueError(
                f"Split '{split_name}' contains non-binary target values after coercion for "
                f"target column '{feature_selection.target_column}'."
            )
        split_tables[split_name] = feature_table.merge(
            split_table[[feature_selection.id_column, feature_selection.target_column]],
            on=feature_selection.id_column,
            how="inner",
        )
    return split_tables


def _build_logistic_design_matrix(
    transformed: dict[str, np.ndarray],
    *,
    preprocessor: StaticCovariatePreprocessor,
) -> tuple[np.ndarray, list[str]]:
    """Create a logistic-regression-ready design matrix from transformed covariates."""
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

    design_matrix = np.concatenate(parts, axis=1).astype(np.float32, copy=False)
    return design_matrix, feature_names


def _top_risk_members(frame: pd.DataFrame, probability_column: str, top_k: int) -> pd.DataFrame:
    """Return the highest-risk participants for one model."""
    ranked = frame.sort_values([probability_column, "SEQN"], ascending=[False, True]).reset_index(drop=True)
    return ranked.head(top_k).copy()


def _load_selected_threshold(metrics_path: Path) -> float:
    """Read the selected global validation threshold from final metrics."""
    metrics = _load_json(metrics_path)
    return float(metrics["meta"]["selected_threshold"])


def _find_latest_completed_baseline_run(variant_dir: Path) -> Path:
    """Locate the latest completed baseline run under one variant directory."""
    candidates = [
        child
        for child in variant_dir.iterdir()
        if child.is_dir() and (child / "run_manifest.json").exists() and (child / "metrics" / "final_metrics_eval_only.json").exists()
    ]
    if not candidates:
        raise FileNotFoundError(f"No completed baseline run found under {variant_dir}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _resolve_latest_analysis_trial_dir(tuning_root: Path) -> Path:
    """Resolve the trial directory that should represent one tuning family in downstream analysis."""
    tuning_dir = _find_latest_completed_tuning_dir(tuning_root)
    trial_number = _resolve_analysis_trial_number(tuning_dir)
    trial_dir = tuning_dir / f"trial_{trial_number}"
    if not trial_dir.exists():
        raise FileNotFoundError(f"Analysis trial directory not found: {trial_dir}")
    return trial_dir


def _find_latest_completed_tuning_dir(tuning_root: Path) -> Path:
    """Locate the latest completed tuning study under one experiment root."""
    candidates = [
        child
        for child in tuning_root.iterdir()
        if child.is_dir() and (child / "tuning_summary.json").exists()
    ]
    if not candidates:
        raise FileNotFoundError(f"No completed tuning run found under {tuning_root}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _resolve_analysis_trial_number(tuning_dir: Path) -> int:
    """Choose the trial used for downstream analysis from one tuning directory."""
    for filename in ("binary_model_selection_summary.json", "posthoc_model_selection_summary.json"):
        candidate = tuning_dir / filename
        if not candidate.exists():
            continue
        loaded = json.loads(candidate.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            continue
        if "analysis_trial" in loaded:
            return int(loaded["analysis_trial"])
        for key in ("winner_by_val_auprc", "winner_by_val_auroc"):
            winner = loaded.get(key)
            if isinstance(winner, dict) and "trial" in winner:
                return int(winner["trial"])

    topk_path = tuning_dir / "topk_eval_summary.json"
    if topk_path.exists():
        loaded = json.loads(topk_path.read_text(encoding="utf-8"))
        if isinstance(loaded, list) and loaded:
            ranked = sorted(loaded, key=lambda row: int(row.get("rank", 1_000_000)))
            return int(ranked[0]["trial"])

    tuning_summary_path = tuning_dir / "tuning_summary.json"
    if tuning_summary_path.exists():
        loaded = json.loads(tuning_summary_path.read_text(encoding="utf-8"))
        if isinstance(loaded, list) and loaded:
            best = max(loaded, key=lambda row: float(row.get("objective_value", float("-inf"))))
            return int(best["trial"])

    raise FileNotFoundError(f"Could not resolve analysis trial under {tuning_dir}")


def _load_json(path: str | Path) -> dict[str, Any]:
    """Load a JSON mapping from disk."""
    loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected JSON mapping at {path}")
    return loaded


def _clone_split_ids(split_ids: dict[str, np.ndarray] | None) -> dict[str, np.ndarray]:
    """Copy split-id arrays so downstream code can mutate safely."""
    if split_ids is None:
        raise ValueError("split_ids must not be None")
    return {
        split_name: np.asarray(ids).copy()
        for split_name, ids in split_ids.items()
    }


def _write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Write a JSON payload with standard formatting."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_dataframe(path: str | Path, frame: pd.DataFrame) -> None:
    """Write a dataframe to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _write_markdown_table(path: str | Path, frame: pd.DataFrame) -> None:
    """Render a dataframe as a simple markdown table."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if frame.empty:
        path.write_text("| empty |\n| --- |\n| true |\n", encoding="utf-8")
        return

    display = frame.copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(lambda value: _format_float(float(value)))
        else:
            display[column] = display[column].map(str)

    header = "| " + " | ".join(display.columns.tolist()) + " |"
    separator = "| " + " | ".join(["---"] * len(display.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in display.astype(str).values.tolist()]
    path.write_text("\n".join([header, separator, *rows]) + "\n", encoding="utf-8")


def _write_summary_markdown(
    path: str | Path,
    *,
    overall_metrics: pd.DataFrame,
    delta_summary: pd.DataFrame,
    bootstrap_summary: pd.DataFrame,
    age_band_edges: list[float],
    population_summary: dict[str, dict[str, int]],
) -> None:
    """Write a compact narrative summary for the analysis run."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    test_overall = overall_metrics[overall_metrics["split"] == "test"].copy()
    test_delta = delta_summary[delta_summary["split"] == "test"].copy()
    bootstrap_test = bootstrap_summary.copy()

    lines = [
        "# Mortstat Activity Signal Analysis",
        "",
        "Population mode: `match_gru_valid_participants`",
        "",
        (
            "Matched split counts: "
            f"train={population_summary['train']['valid_ids']}, "
            f"val={population_summary['val']['valid_ids']}, "
            f"test={population_summary['test']['valid_ids']}"
        ),
        "",
        f"Age bands: {', '.join(age_band_labels(age_band_edges))}",
        "",
        "## Test Overall Metrics",
        "",
        _markdown_table_string(test_overall),
        "",
        "## Test Delta Over Age + L1",
        "",
        _markdown_table_string(test_delta),
        "",
        "## Test Bootstrap Delta",
        "",
        _markdown_table_string(bootstrap_test),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _markdown_table_string(frame: pd.DataFrame) -> str:
    """Return a markdown table string."""
    if frame.empty:
        return "| empty |\n| --- |\n| true |"

    display = frame.copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(lambda value: _format_float(float(value)))
        else:
            display[column] = display[column].map(str)

    header = "| " + " | ".join(display.columns.tolist()) + " |"
    separator = "| " + " | ".join(["---"] * len(display.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in display.astype(str).values.tolist()]
    return "\n".join([header, separator, *rows])


def _format_float(value: float) -> str:
    """Format floats compactly for markdown tables."""
    if math.isnan(value):
        return "nan"
    return f"{value:.6f}"
