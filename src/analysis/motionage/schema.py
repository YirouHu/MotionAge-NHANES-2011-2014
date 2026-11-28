"""Configuration and dataframe helpers for MotionAge analysis."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.config import load_yaml_config

PARTITION_ALIASES = {
    "train": "train",
    "validation": "validation",
    "val": "validation",
    "test": "test",
}


def load_motionage_analysis_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    """Load the MotionAge analysis config and resolve path-valued fields."""
    config_path = Path(path).resolve()
    raw = load_yaml_config(config_path)
    resolved = copy.deepcopy(raw)

    _require_sections(
        resolved,
        sections=(
            "analysis",
            "source_model",
            "participant_predictions",
            "mapping",
            "secondary_evaluation",
            "bootstrap",
            "plots",
        ),
    )

    source_model = resolved["source_model"]
    if "stage1_config_path" in source_model:
        source_model["stage1_config_path"] = str(
            resolve_reference_path(source_model["stage1_config_path"], config_path=config_path)
        )
    if "checkpoint_path" in source_model:
        source_model["checkpoint_path"] = str(
            resolve_reference_path(source_model["checkpoint_path"], config_path=config_path)
        )
    if "run_manifest_path" in source_model:
        source_model["run_manifest_path"] = str(
            resolve_reference_path(source_model["run_manifest_path"], config_path=config_path)
        )

    output_dir = resolved["analysis"].get("output_dir")
    if output_dir not in (None, "", "null"):
        resolved["analysis"]["output_dir"] = str(
            resolve_reference_path(output_dir, config_path=config_path)
        )
    else:
        checkpoint_path = Path(source_model["checkpoint_path"])
        resolved["analysis"]["output_dir"] = str(checkpoint_path.parent.parent / "motionage")

    fit_partitions = resolved["mapping"].get("fit_partitions", [])
    resolved["mapping"]["fit_partitions"] = normalize_partitions(fit_partitions)

    prediction_cfg = resolved.get("participant_predictions", {})
    metadata_sources = prediction_cfg.get("metadata_sources", [])
    normalized_sources: list[dict[str, Any]] = []
    for source in metadata_sources:
        if not isinstance(source, dict):
            raise TypeError("participant_predictions.metadata_sources entries must be mappings.")
        normalized = copy.deepcopy(source)
        if "parquet_path" in normalized:
            normalized["parquet_path"] = str(
                resolve_reference_path(normalized["parquet_path"], config_path=config_path)
            )
        normalized_sources.append(normalized)
    if metadata_sources:
        prediction_cfg["metadata_sources"] = normalized_sources

    cohort_filter = prediction_cfg.get("cohort_filter")
    if isinstance(cohort_filter, dict):
        normalized_filter = copy.deepcopy(cohort_filter)
        if "path" in normalized_filter:
            normalized_filter["path"] = str(
                resolve_reference_path(normalized_filter["path"], config_path=config_path)
            )
        prediction_cfg["cohort_filter"] = normalized_filter

    return resolved, config_path


def resolve_reference_path(reference: str | Path, *, config_path: Path) -> Path:
    """Resolve a path relative to the config file first, then the cwd."""
    candidate = Path(reference)
    if candidate.is_absolute():
        return candidate.resolve()

    for base in (config_path.parent, Path.cwd()):
        resolved = (base / candidate).resolve()
        if resolved.exists():
            return resolved
    return (Path.cwd() / candidate).resolve()


def normalize_partition_name(name: str) -> str:
    """Normalize split aliases to canonical MotionAge partition names."""
    key = str(name).strip().lower()
    if key not in PARTITION_ALIASES:
        raise ValueError(f"Unsupported partition name '{name}'.")
    return PARTITION_ALIASES[key]


def normalize_partitions(names: list[str] | tuple[str, ...]) -> list[str]:
    """Normalize a list of partition names while preserving order."""
    normalized: list[str] = []
    for name in names:
        canonical = normalize_partition_name(name)
        if canonical not in normalized:
            normalized.append(canonical)
    if not normalized:
        raise ValueError("At least one fit partition must be provided.")
    return normalized


def validate_participant_frame(
    df: pd.DataFrame,
    *,
    required_columns: list[str],
) -> None:
    """Validate that the participant-level table contains required columns."""
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise KeyError(f"Participant table is missing required columns: {missing}")


def combined_partition_label(partitions: list[str]) -> str:
    """Return a readable label for a combined partition set."""
    return "+".join(normalize_partitions(partitions))


def _require_sections(config: dict[str, Any], *, sections: tuple[str, ...]) -> None:
    missing = [section for section in sections if section not in config]
    if missing:
        raise KeyError(f"MotionAge config is missing required sections: {missing}")
