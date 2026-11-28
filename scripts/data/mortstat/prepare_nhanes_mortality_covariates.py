#!/usr/bin/env python3
"""Prepare participant-level NHANES covariate artifacts for mortality modeling."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd
import yaml

from src.preprocessing.covariates import build_static_covariate_table
from src.preprocessing.mortality import (
    DEFAULT_FOLLOWUP_MONTH_COLUMN,
    DEFAULT_FOLLOWUP_MONTHS,
    build_fixed_horizon_mortality_table,
    fixed_horizon_target_definition,
    normalize_id_column,
)


DEFAULT_FEATURE_CSV = Path("data/raw/NHANES_filtered_final.csv")
DEFAULT_MORTALITY_CSV = Path("data/raw/NHANES_total.csv")
DEFAULT_BASE_METADATA_DIR = Path("data/processed/nhanes_covariates")
DEFAULT_OUTPUT_DIR = Path("data/processed/nhanes_mortality_covariates")
DEFAULT_ID_COLUMN = "SEQN"
DEFAULT_TARGET_COLUMN = "mortstat"
DEFAULT_AGE_FEATURE_COLUMN = "RIDAGEYR"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare mortality-ready NHANES covariate artifacts by reusing existing feature selections."
    )
    parser.add_argument(
        "--feature-csv",
        type=Path,
        default=DEFAULT_FEATURE_CSV,
        help="Raw participant-level NHANES feature CSV",
    )
    parser.add_argument(
        "--mortality-csv",
        type=Path,
        default=DEFAULT_MORTALITY_CSV,
        help="Raw participant-level NHANES CSV containing mortstat",
    )
    parser.add_argument(
        "--base-metadata-dir",
        type=Path,
        default=DEFAULT_BASE_METADATA_DIR,
        help="Directory containing the existing nhanes_covariates metadata_*.yaml files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the mortality covariate artifacts",
    )
    parser.add_argument(
        "--id-column",
        type=str,
        default=DEFAULT_ID_COLUMN,
        help="Participant ID column",
    )
    parser.add_argument(
        "--target-column",
        type=str,
        default=DEFAULT_TARGET_COLUMN,
        help="Raw mortality status column used to derive the binary horizon target",
    )
    parser.add_argument(
        "--age-feature-column",
        type=str,
        default=DEFAULT_AGE_FEATURE_COLUMN,
        help="Age column to include as a numeric feature for mortality modeling",
    )
    parser.add_argument(
        "--followup-month-column",
        type=str,
        default=DEFAULT_FOLLOWUP_MONTH_COLUMN,
        help="Follow-up months column used to derive the mortality target",
    )
    parser.add_argument(
        "--followup-months",
        type=int,
        default=DEFAULT_FOLLOWUP_MONTHS,
        help="Derived target horizon in months, for example 60 for 5-year mortality",
    )
    return parser.parse_args()


def _build_target_table(
    mortality_raw: pd.DataFrame,
    *,
    id_column: str,
    target_column: str,
    followup_month_column: str,
    followup_months: int,
) -> pd.DataFrame:
    return build_fixed_horizon_mortality_table(
        mortality_raw,
        id_column=id_column,
        mortality_column=target_column,
        followup_month_column=followup_month_column,
        followup_months=followup_months,
    )


def _load_metadata_paths(base_metadata_dir: Path) -> list[Path]:
    metadata_paths = sorted(base_metadata_dir.glob("metadata_*.yaml"))
    if not metadata_paths:
        raise FileNotFoundError(f"No metadata_*.yaml files found in {base_metadata_dir}")
    return metadata_paths


def _artifact_suffix(metadata_path: Path) -> str:
    stem = metadata_path.stem
    if not stem.startswith("metadata_"):
        raise ValueError(f"Unexpected metadata filename: {metadata_path.name}")
    return stem.removeprefix("metadata_")


def _load_yaml(path: Path) -> dict[str, object]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected mapping metadata in {path}")
    return loaded


def _prepend_age_feature(age_feature_column: str, numeric_columns: list[str]) -> list[str]:
    deduped = [column for column in numeric_columns if column != age_feature_column]
    return [age_feature_column, *deduped]


def build_mortality_covariate_artifact(
    feature_raw: pd.DataFrame,
    mortality_raw: pd.DataFrame,
    base_metadata: dict[str, object],
    *,
    id_column: str,
    target_column: str,
    age_feature_column: str,
    followup_month_column: str,
    followup_months: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    numeric_columns = _prepend_age_feature(
        age_feature_column,
        [str(column) for column in base_metadata.get("selected_numeric_columns", [])],
    )
    categorical_columns = [str(column) for column in base_metadata.get("selected_categorical_columns", [])]

    requested_columns = [id_column, age_feature_column, *numeric_columns[1:], *categorical_columns]
    missing_features = [column for column in requested_columns if column not in feature_raw.columns]
    if missing_features:
        raise KeyError(f"Feature CSV is missing selected feature columns: {missing_features}")

    feature_table = build_static_covariate_table(
        normalize_id_column(feature_raw[[id_column, *numeric_columns, *categorical_columns]], id_column=id_column),
        id_column=id_column,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    )
    target_table = _build_target_table(
        mortality_raw,
        id_column=id_column,
        target_column=target_column,
        followup_month_column=followup_month_column,
        followup_months=followup_months,
    )

    artifact = target_table.merge(feature_table, on=id_column, how="inner")
    artifact = artifact[[id_column, target_column, followup_month_column, *numeric_columns, *categorical_columns]].copy()

    metadata: dict[str, object] = {
        "id_column": id_column,
        "target_column": target_column,
        "target_valid_values": [0, 1],
        "followup_month_column": followup_month_column,
        "followup_months": int(followup_months),
        "target_definition": fixed_horizon_target_definition(
            mortality_column=target_column,
            followup_month_column=followup_month_column,
            followup_months=followup_months,
        ),
        "feature_source_row_count": int(len(feature_table)),
        "mortality_source_valid_target_row_count": int(len(target_table)),
        "row_count": int(len(artifact)),
        "selected_feature_levels": list(base_metadata.get("selected_feature_levels", [])),
        "selected_numeric_columns": numeric_columns,
        "selected_categorical_columns": categorical_columns,
        "age_feature_column": age_feature_column,
        "feature_spec_path": base_metadata.get("feature_spec_path"),
    }
    if "selection_rule" in base_metadata:
        metadata["source_selection_rule"] = base_metadata["selection_rule"]
    if "review_scope" in base_metadata:
        metadata["source_review_scope"] = base_metadata["review_scope"]
    return artifact, metadata


def main() -> None:
    args = parse_args()

    feature_raw = pd.read_csv(args.feature_csv, low_memory=False)
    mortality_raw = pd.read_csv(args.mortality_csv, low_memory=False)
    metadata_paths = _load_metadata_paths(args.base_metadata_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for metadata_path in metadata_paths:
        base_metadata = _load_yaml(metadata_path)
        suffix = _artifact_suffix(metadata_path)
        artifact, metadata = build_mortality_covariate_artifact(
            feature_raw,
            mortality_raw,
            base_metadata,
            id_column=args.id_column,
            target_column=args.target_column,
            age_feature_column=args.age_feature_column,
            followup_month_column=args.followup_month_column,
            followup_months=args.followup_months,
        )

        output_parquet = args.output_dir / f"nhanes_mortality_covariates_{suffix}.parquet"
        output_metadata = args.output_dir / f"metadata_{suffix}.yaml"

        artifact.to_parquet(output_parquet, index=False)

        metadata.update(
            {
                "source_feature_csv": str(args.feature_csv),
                "source_mortality_csv": str(args.mortality_csv),
                "source_covariate_metadata": str(metadata_path),
                "output_parquet": str(output_parquet),
            }
        )

        source_selection_csv = base_metadata.get("selection_csv")
        if source_selection_csv:
            source_selection_path = Path(str(source_selection_csv))
            copied_selection_path = args.output_dir / source_selection_path.name
            shutil.copy2(source_selection_path, copied_selection_path)
            metadata["selection_csv"] = str(copied_selection_path)
            metadata["source_selection_csv"] = str(source_selection_path)

        output_metadata.write_text(yaml.safe_dump(metadata, sort_keys=False), encoding="utf-8")

        print(
            f"Wrote {len(artifact)} rows to {output_parquet} "
            f"(horizon_months={args.followup_months}, "
            f"numeric={len(metadata['selected_numeric_columns'])}, "
            f"categorical={len(metadata['selected_categorical_columns'])})"
        )


if __name__ == "__main__":
    main()
