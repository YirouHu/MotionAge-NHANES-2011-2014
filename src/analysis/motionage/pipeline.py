"""Reusable MotionAge analysis pipeline."""

from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.analysis.motionage.artifacts import ensure_output_layout, write_csv, write_json, write_yaml
from src.analysis.motionage.bootstrap import bootstrap_binary_auroc
from src.analysis.motionage.mapping import apply_motionage_mapping, fit_motionage_mapping, mapping_to_jsonable
from src.analysis.motionage.schema import load_motionage_analysis_config
from src.analysis.motionage.secondary_models import run_secondary_evaluation
from src.analysis.motionage.source_models import export_participant_predictions
from src.visualization.motionage import (
    plot_mapping_diagnostics,
    plot_motionage_accel_distribution,
    plot_motionage_mapping,
    plot_motionage_vs_age,
    plot_secondary_figure3_style,
)

logger = logging.getLogger(__name__)


def run_motionage_analysis_from_config(config_path: str | Path) -> dict[str, Any]:
    """Run MotionAge end-to-end from an analysis YAML path."""
    analysis_config, analysis_config_path = load_motionage_analysis_config(config_path)
    output_dir = Path(analysis_config["analysis"]["output_dir"]).resolve()
    output_dirs = ensure_output_layout(output_dir)

    logger.info("MotionAge analysis config: %s", analysis_config_path)
    logger.info("Output directory: %s", output_dir)
    write_yaml(output_dir / "analysis_config.yaml", analysis_config)

    representation_name = str(analysis_config["analysis"].get("representation_name", "MotionAge"))
    accel_name = str(analysis_config["analysis"].get("accel_name", f"{representation_name}Accel"))
    representation_slug = _slugify_name(representation_name)

    participant_df, source_info = export_participant_predictions(
        analysis_config,
        analysis_config_path=analysis_config_path,
    )
    participant_df = _apply_cohort_filter(
        participant_df,
        cohort_filter=analysis_config["participant_predictions"].get("cohort_filter"),
        id_column=str(source_info["id_column"]),
    )
    write_csv(output_dirs["inputs"] / "participant_predictions.csv", participant_df)
    logger.info("Exported participant-level predictions: %d rows", len(participant_df))

    mapping_cfg = analysis_config["mapping"]
    mapping, diagnostics = fit_motionage_mapping(
        participant_df,
        fit_partitions=list(mapping_cfg["fit_partitions"]),
        representative_probability=str(mapping_cfg.get("representative_probability", "median")),
        clip_eps=float(mapping_cfg.get("clip_eps", 1.0e-4)),
        weighted_fit=bool(mapping_cfg.get("weighted_fit", True)),
        clamp_output_to_fit_age_range=bool(mapping_cfg.get("clamp_output_to_fit_age_range", False)),
        require_positive_beta=bool(mapping_cfg.get("require_positive_beta", True)),
    )
    mapped_participants = apply_motionage_mapping(
        participant_df,
        mapping,
        motionage_column=representation_name,
        accel_column=accel_name,
    )

    write_json(output_dirs["mapping"] / "mapping_parameters.json", mapping_to_jsonable(mapping))
    write_csv(output_dirs["mapping"] / "mapping_diagnostics.csv", diagnostics)
    write_csv(output_dirs["mapping"] / f"participant_{representation_slug}.csv", mapped_participants)
    write_json(
        output_dirs["mapping"] / f"{representation_slug}_summary.json",
        _representation_summary(
            mapped_participants,
            representation_column=representation_name,
            accel_column=accel_name,
            age_column=mapping.age_column,
        ),
    )
    logger.info("Fitted %s mapping for %d sex groups", representation_name, len(mapping.groups))

    secondary_cfg = analysis_config["secondary_evaluation"]
    carry_columns = [
        column
        for column in [
            "RIDAGEYR",
            "RIAGENDR",
            representation_name,
            accel_name,
            "participant_probability",
            "participant_logit",
        ]
        if column in mapped_participants.columns
    ]
    metrics_df, prediction_tables = run_secondary_evaluation(
        mapped_participants,
        fit_partitions=list(mapping_cfg["fit_partitions"]),
        estimator_config=dict(secondary_cfg["estimator"]),
        feature_sets=list(secondary_cfg.get("feature_sets", [])),
        target_column=str(source_info["target_column"]),
        id_column=str(source_info["id_column"]),
        carry_columns=carry_columns,
    )

    bootstrap_cfg = analysis_config["bootstrap"]
    bootstrap_rows: list[dict[str, Any]] = []
    if bool(bootstrap_cfg.get("enabled", True)):
        for feature_name, prediction_table in prediction_tables.items():
            test_predictions = prediction_table[prediction_table["split"] == "test"].copy()
            result = bootstrap_binary_auroc(
                test_predictions[str(source_info["target_column"])].to_numpy(dtype=int),
                test_predictions["probability"].to_numpy(dtype=float),
                n_resamples=int(bootstrap_cfg.get("n_resamples", 1000)),
                ci_level=float(bootstrap_cfg.get("ci_level", 0.95)),
                random_seed=int(analysis_config["analysis"].get("random_seed", 42)),
            )
            bootstrap_rows.append({"feature_set": feature_name, **result})
    bootstrap_df = pd.DataFrame(bootstrap_rows)
    if not bootstrap_df.empty:
        metrics_df = metrics_df.merge(bootstrap_df, on="feature_set", how="left", validate="one_to_one")
    else:
        metrics_df["observed_auroc"] = metrics_df["test_auroc"]
        metrics_df["bootstrap_mean_auroc"] = metrics_df["test_auroc"]
        metrics_df["ci_lower"] = metrics_df["test_auroc"]
        metrics_df["ci_upper"] = metrics_df["test_auroc"]

    write_csv(output_dirs["secondary_models"] / "secondary_metrics.csv", metrics_df)
    write_json(output_dirs["secondary_models"] / "secondary_metrics.json", metrics_df.to_dict(orient="records"))
    write_json(output_dirs["secondary_models"] / "bootstrap_ci.json", bootstrap_rows)
    if prediction_tables:
        secondary_prediction_table = pd.concat(prediction_tables.values(), ignore_index=True)
        secondary_prediction_table = secondary_prediction_table.rename(
            columns={str(source_info["target_column"]): "target"}
        )
        write_csv(output_dirs["secondary_models"] / "participant_predictions.csv", secondary_prediction_table)
    logger.info("Completed secondary evaluation for %d feature sets", len(metrics_df))

    plot_cfg = analysis_config["plots"]
    plot_paths: dict[str, str] = {}
    if bool(plot_cfg.get("enabled", True)):
        if bool(plot_cfg.get("mapping_diagnostics", True)):
            plot_paths["mapping_diagnostics"] = str(
                plot_mapping_diagnostics(
                    diagnostics,
                    output_path=output_dirs["plots"] / "mapping_diagnostics.png",
                    representation_name=representation_name,
                )
            )
            plot_paths["motionage_mapping"] = str(
                plot_motionage_mapping(
                    diagnostics,
                    output_path=output_dirs["plots"] / f"{representation_slug}_mapping.png",
                    representation_name=representation_name,
                )
            )
        if bool(plot_cfg.get("motionage_summary_plots", True)):
            plot_paths["motionage_vs_age"] = str(
                plot_motionage_vs_age(
                    mapped_participants,
                    output_path=output_dirs["plots"] / f"{representation_slug}_vs_age.png",
                    representation_column=representation_name,
                    representation_name=representation_name,
                    age_column=mapping.age_column,
                )
            )
            plot_paths["motionage_accel_distribution"] = str(
                plot_motionage_accel_distribution(
                    mapped_participants,
                    output_path=output_dirs["plots"] / f"{representation_slug}_accel_distribution.png",
                    accel_column=accel_name,
                    representation_name=representation_name,
                )
            )
        if bool(plot_cfg.get("secondary_auroc_barplot", True)) and not metrics_df.empty:
            ordered_feature_names = [
                str(spec["name"])
                for spec in secondary_cfg.get("feature_sets", [])
                if bool(spec.get("enabled", True))
            ]
            plot_paths["motionage_auroc_comparison"] = str(
                plot_secondary_figure3_style(
                    metrics_df,
                    output_path=output_dirs["plots"] / f"{representation_slug}_auroc_comparison.png",
                    feature_order=ordered_feature_names,
                    feature_labels=_default_feature_labels(
                        ordered_feature_names,
                        representation_name=representation_name,
                        accel_name=accel_name,
                    ),
                )
            )

    manifest = {
        "analysis_name": str(analysis_config["analysis"]["name"]),
        "analysis_config_path": str(analysis_config_path),
        "output_dir": str(output_dir),
        "timestamp": datetime.now().isoformat(),
        "source_model": source_info,
        "mapping_fit_partitions": list(mapping.fit_partitions),
        "secondary_feature_sets": metrics_df["feature_set"].tolist(),
        "plot_paths": plot_paths,
    }
    write_json(output_dir / "manifest.json", manifest)
    logger.info("MotionAge analysis complete.")
    return {
        "analysis_config": analysis_config,
        "analysis_config_path": analysis_config_path,
        "output_dir": output_dir,
        "mapped_participants": mapped_participants,
        "diagnostics": diagnostics,
        "metrics_df": metrics_df,
        "manifest": manifest,
    }


def _representation_summary(
    participants: pd.DataFrame,
    *,
    representation_column: str,
    accel_column: str,
    age_column: str,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for split_name, split_df in participants.groupby("split", sort=True):
        rows.append(
            {
                "split": str(split_name),
                "participants": int(split_df.shape[0]),
                "representation_mean": float(split_df[representation_column].mean()),
                "representation_std": float(split_df[representation_column].std(ddof=0)),
                "representation_accel_mean": float(split_df[accel_column].mean()),
                "representation_accel_std": float(split_df[accel_column].std(ddof=0)),
                "chronological_age_mean": float(split_df[age_column].mean()),
            }
        )
    return {"by_split": rows}


def _slugify_name(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", value.strip()).strip("_").lower()
    return slug or "age_representation"


def _default_feature_labels(
    feature_names: list[str],
    *,
    representation_name: str,
    accel_name: str,
) -> dict[str, str]:
    labels: dict[str, str] = {}
    for feature_name in feature_names:
        if feature_name == "chronological_age_baseline":
            labels[feature_name] = "Chronological age"
        elif feature_name.endswith("_raw"):
            labels[feature_name] = representation_name
        elif feature_name.endswith("_accel"):
            labels[feature_name] = accel_name
        elif feature_name == "stage1_probability":
            labels[feature_name] = "Stage-1 probability"
        elif feature_name == "stage1_logit":
            labels[feature_name] = "Stage-1 logit"
        else:
            labels[feature_name] = feature_name
    return labels


def _apply_cohort_filter(
    participants: pd.DataFrame,
    *,
    cohort_filter: dict[str, Any] | None,
    id_column: str,
) -> pd.DataFrame:
    if not cohort_filter:
        return participants

    path_value = cohort_filter.get("path")
    if path_value in (None, "", "null"):
        raise KeyError("participant_predictions.cohort_filter requires 'path'.")
    filter_path = Path(path_value)
    filter_id_column = str(cohort_filter.get("id_column", id_column))

    if filter_path.suffix.lower() == ".parquet":
        filter_df = pd.read_parquet(filter_path)
    else:
        filter_df = pd.read_csv(filter_path)
    if filter_id_column not in filter_df.columns:
        raise KeyError(f"Cohort filter file '{filter_path}' is missing id column '{filter_id_column}'.")

    keep_ids = pd.Index(filter_df[filter_id_column].dropna().unique().tolist())
    filtered = participants[participants[id_column].isin(keep_ids)].copy()
    logger.info(
        "Applied cohort filter from %s: kept %d/%d participant rows",
        filter_path,
        len(filtered),
        len(participants),
    )
    return filtered
