#!/usr/bin/env python3
"""Prepare a full participant-level mortality covariate CSV with all L1/L2/L3 NHANES features."""

from __future__ import annotations

import argparse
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
from src.preprocessing.nhanes_features import get_feature_names


DEFAULT_FEATURE_CSV = Path("data/raw/NHANES_filtered_final.csv")
DEFAULT_MORTALITY_CSV = Path("data/raw/NHANES_total.csv")
DEFAULT_OUTPUT_CSV = Path("data/processed/nhanes_mortality_covariates/nhanes_mortality_covariates_all_features.csv")
DEFAULT_METADATA_PATH = Path("data/processed/nhanes_mortality_covariates/metadata_all_features.yaml")
DEFAULT_ID_COLUMN = "SEQN"
DEFAULT_TARGET_COLUMN = "mortstat"
DEFAULT_AGE_FEATURE_COLUMN = "RIDAGEYR"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare a full mortality-ready NHANES feature CSV with all L1/L2/L3 features."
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
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Output CSV path",
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=DEFAULT_METADATA_PATH,
        help="Output metadata YAML path",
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
        help="Age column to include as a feature",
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


def resolve_all_feature_columns(age_feature_column: str) -> tuple[list[str], list[str]]:
    numeric_columns = [age_feature_column, *get_feature_names(levels=[1, 2, 3], kind="numeric")]
    categorical_columns = list(get_feature_names(levels=[1, 2, 3], kind="categorical"))
    return numeric_columns, categorical_columns


def build_full_mortality_feature_table(
    feature_raw: pd.DataFrame,
    mortality_raw: pd.DataFrame,
    *,
    id_column: str,
    target_column: str,
    age_feature_column: str,
    followup_month_column: str,
    followup_months: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    required_columns = [id_column, target_column, age_feature_column]
    missing_required = [column for column in [id_column, age_feature_column] if column not in feature_raw.columns]
    if missing_required:
        raise KeyError(f"Feature CSV is missing required columns: {missing_required}")
    missing_target = [column for column in [id_column, target_column] if column not in mortality_raw.columns]
    if missing_target:
        raise KeyError(f"Mortality CSV is missing required columns: {missing_target}")

    numeric_columns, categorical_columns = resolve_all_feature_columns(age_feature_column)
    requested_columns = [id_column, *numeric_columns, *categorical_columns]
    missing_features = [column for column in requested_columns if column not in feature_raw.columns]
    if missing_features:
        raise KeyError(f"Feature CSV is missing full feature columns: {missing_features}")

    feature_table = build_static_covariate_table(
        normalize_id_column(feature_raw[requested_columns], id_column=id_column),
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

    metadata = {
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
        "selected_feature_levels": [1, 2, 3],
        "selected_numeric_columns": numeric_columns,
        "selected_categorical_columns": categorical_columns,
        "age_feature_column": age_feature_column,
        "source_feature_csv": None,
        "source_mortality_csv": None,
        "output_csv": None,
    }
    return artifact, metadata


def main() -> None:
    args = parse_args()

    feature_raw = pd.read_csv(args.feature_csv, low_memory=False)
    mortality_raw = pd.read_csv(args.mortality_csv, low_memory=False)
    artifact, metadata = build_full_mortality_feature_table(
        feature_raw,
        mortality_raw,
        id_column=args.id_column,
        target_column=args.target_column,
        age_feature_column=args.age_feature_column,
        followup_month_column=args.followup_month_column,
        followup_months=args.followup_months,
    )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.metadata_path.parent.mkdir(parents=True, exist_ok=True)

    artifact.to_csv(args.output_csv, index=False)
    metadata["source_feature_csv"] = str(args.feature_csv)
    metadata["source_mortality_csv"] = str(args.mortality_csv)
    metadata["output_csv"] = str(args.output_csv)
    args.metadata_path.write_text(yaml.safe_dump(metadata, sort_keys=False), encoding="utf-8")

    print(
        f"Wrote {len(artifact)} rows and {len(artifact.columns)} columns "
        f"to {args.output_csv} | horizon_months={args.followup_months}"
    )


if __name__ == "__main__":
    main()
