#!/usr/bin/env python3
"""Export a stable participant-level NHANES covariate parquet artifact."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.preprocessing.covariates import build_static_covariate_table
from src.preprocessing.load_data import load_nhanes_covariates
from src.preprocessing.nhanes_features import (
    EXCLUDED_COLUMNS,
    ID_COLUMN,
    get_feature_names,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare participant-level NHANES covariates")
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=Path("data/raw/NHANES_filtered_final.csv"),
        help="Raw participant-level NHANES covariate CSV",
    )
    parser.add_argument(
        "--output-parquet",
        type=Path,
        default=Path("data/processed/nhanes_covariates/nhanes_covariates.parquet"),
        help="Output parquet path",
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=Path("data/processed/nhanes_covariates/metadata.yaml"),
        help="Output metadata path",
    )
    parser.add_argument(
        "--id-column",
        type=str,
        default=ID_COLUMN,
        help="Participant ID column",
    )
    parser.add_argument(
        "--levels",
        type=int,
        nargs="+",
        default=[1],
        choices=[1, 2, 3],
        help="NHANES feature levels to include, for example --levels 1 2",
    )
    return parser.parse_args()


def resolve_requested_feature_columns(levels: list[int]) -> tuple[list[int], list[str], list[str]]:
    """Return normalized levels plus numeric/categorical columns for export."""
    normalized_levels = _normalize_levels(levels)
    requested_numeric = list(get_feature_names(levels=normalized_levels, kind="numeric"))
    requested_categorical = list(get_feature_names(levels=normalized_levels, kind="categorical"))
    return normalized_levels, requested_numeric, requested_categorical


def _normalize_levels(levels: list[int]) -> list[int]:
    """Normalize feature levels while preserving order and removing duplicates."""
    normalized: list[int] = []
    for raw_level in levels:
        level = int(raw_level)
        if level not in {1, 2, 3}:
            raise ValueError(f"Unsupported NHANES level: {level}")
        if level not in normalized:
            normalized.append(level)
    if not normalized:
        raise ValueError("At least one NHANES feature level must be selected.")
    return normalized


def main() -> None:
    args = parse_args()
    raw = load_nhanes_covariates(args.input_csv)

    selected_levels, requested_numeric, requested_categorical = resolve_requested_feature_columns(args.levels)
    missing_requested = [column for column in [*requested_numeric, *requested_categorical] if column not in raw.columns]
    if missing_requested:
        raise KeyError(f"Feature spec references columns missing from raw NHANES CSV: {missing_requested}")

    covariate_table = build_static_covariate_table(
        raw[[args.id_column, *requested_numeric, *requested_categorical]].copy(),
        id_column=args.id_column,
        numeric_columns=requested_numeric,
        categorical_columns=requested_categorical,
    )

    args.output_parquet.parent.mkdir(parents=True, exist_ok=True)
    args.metadata_path.parent.mkdir(parents=True, exist_ok=True)
    covariate_table.to_parquet(args.output_parquet, index=False)

    metadata = {
        "source_csv": str(args.input_csv),
        "output_parquet": str(args.output_parquet),
        "id_column": args.id_column,
        "row_count": int(len(covariate_table)),
        "selected_feature_levels": selected_levels,
        "selected_numeric_columns": requested_numeric,
        "selected_categorical_columns": requested_categorical,
        "excluded_columns": list(EXCLUDED_COLUMNS),
        "feature_spec_path": "src/preprocessing/nhanes_features.py",
    }
    args.metadata_path.write_text(yaml.safe_dump(metadata, sort_keys=False), encoding="utf-8")

    print(
        "Wrote "
        f"{len(covariate_table)} participant rows to {args.output_parquet} "
        f"(levels={selected_levels}, numeric={len(requested_numeric)}, categorical={len(requested_categorical)})"
    )


if __name__ == "__main__":
    main()
