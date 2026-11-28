#!/usr/bin/env python3
"""Export a filtered participant-level NHANES covariate parquet artifact."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.preprocessing.covariates import build_static_covariate_table
from src.preprocessing.load_data import load_nhanes_covariates
from src.preprocessing.nhanes_features import (
    EXCLUDED_COLUMNS,
    ID_COLUMN,
    TARGET_COLUMN,
    FEATURE_SPECS_BY_NAME,
    get_feature_names,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare filtered participant-level NHANES covariates")
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=Path("data/raw/NHANES_filtered_final.csv"),
        help="Raw participant-level NHANES covariate CSV",
    )
    parser.add_argument(
        "--output-parquet",
        type=Path,
        default=Path("data/processed/nhanes_covariates/nhanes_covariates_l3_filtered.parquet"),
        help="Output parquet path",
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=Path("data/processed/nhanes_covariates/metadata_l3_filtered.yaml"),
        help="Output metadata path",
    )
    parser.add_argument(
        "--selection-csv",
        type=Path,
        default=Path("data/processed/nhanes_covariates/selection_l3_filtered.csv"),
        help="Output CSV describing the full feature review and the selected subset",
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
        default=[3],
        choices=[1, 2, 3],
        help="NHANES feature levels to review before filtering",
    )
    parser.add_argument(
        "--wearable-parquet",
        type=Path,
        default=None,
        help="Optional wearable parquet used to restrict missingness review to the actual wearable cohort",
    )
    parser.add_argument(
        "--max-missing-rate",
        type=float,
        default=0.20,
        help="Maximum allowed missingness rate for a selected feature",
    )
    parser.add_argument(
        "--min-abs-spearman",
        type=float,
        default=0.25,
        help="Minimum absolute Spearman correlation with age for a selected feature",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Optional cap on the number of selected features after thresholding, ranked by |Spearman(age)|",
    )
    return parser.parse_args()


def build_feature_review(
    raw: pd.DataFrame,
    *,
    levels: list[int],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    requested_numeric = list(get_feature_names(levels=levels, kind="numeric"))
    requested_categorical = list(get_feature_names(levels=levels, kind="categorical"))

    for column in [*requested_numeric, *requested_categorical]:
        if column not in raw.columns:
            continue

        spec = FEATURE_SPECS_BY_NAME[column]
        missing_rate = float(raw[column].isna().mean())

        numeric = pd.to_numeric(raw[column], errors="coerce")
        if numeric.notna().sum() > 1:
            spearman = float(numeric.corr(raw[TARGET_COLUMN], method="spearman"))
        else:
            spearman = float("nan")

        rows.append(
            {
                "feature": column,
                "level": int(spec.level),
                "kind": spec.kind,
                "definition": spec.definition,
                "file_location": spec.file_location,
                "missing_rate": missing_rate,
                "abs_spearman_age": abs(spearman) if pd.notna(spearman) else float("nan"),
                "spearman_age": spearman,
            }
        )

    review = pd.DataFrame(rows)
    if review.empty:
        raise ValueError(f"No requested feature columns found for levels={levels}")
    return review.sort_values(["missing_rate", "abs_spearman_age"], ascending=[True, False]).reset_index(drop=True)


def select_features(
    review: pd.DataFrame,
    *,
    max_missing_rate: float,
    min_abs_spearman: float,
    top_k: int | None,
) -> pd.DataFrame:
    selected = review[
        (review["missing_rate"] <= max_missing_rate)
        & (review["abs_spearman_age"] >= min_abs_spearman)
    ].copy()
    if selected.empty:
        raise ValueError(
            "Filtering removed all features. "
            f"Try relaxing --max-missing-rate={max_missing_rate} or --min-abs-spearman={min_abs_spearman}."
        )
    selected = selected.sort_values("abs_spearman_age", ascending=False).reset_index(drop=True)
    if top_k is not None:
        if top_k <= 0:
            raise ValueError(f"--top-k must be positive when provided, got {top_k}")
        selected = selected.head(top_k).reset_index(drop=True)
    return selected


def main() -> None:
    args = parse_args()
    raw = load_nhanes_covariates(args.input_csv)
    if TARGET_COLUMN not in raw.columns:
        raise KeyError(f"Missing target column '{TARGET_COLUMN}' in {args.input_csv}")

    review_df = raw
    wearable_cohort_size: int | None = None
    if args.wearable_parquet is not None:
        wearable = pd.read_parquet(args.wearable_parquet, columns=[args.id_column])
        wearable_ids = pd.Index(wearable[args.id_column].dropna().unique())
        wearable_cohort_size = int(len(wearable_ids))
        review_df = raw[raw[args.id_column].isin(wearable_ids)].copy()

    review = build_feature_review(review_df, levels=list(args.levels))
    selected = select_features(
        review,
        max_missing_rate=float(args.max_missing_rate),
        min_abs_spearman=float(args.min_abs_spearman),
        top_k=args.top_k,
    )

    numeric_columns = selected.loc[selected["kind"] == "numeric", "feature"].tolist()
    categorical_columns = selected.loc[selected["kind"] == "categorical", "feature"].tolist()

    covariate_table = build_static_covariate_table(
        raw[[args.id_column, *numeric_columns, *categorical_columns]].copy(),
        id_column=args.id_column,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    )

    args.output_parquet.parent.mkdir(parents=True, exist_ok=True)
    args.metadata_path.parent.mkdir(parents=True, exist_ok=True)
    args.selection_csv.parent.mkdir(parents=True, exist_ok=True)

    covariate_table.to_parquet(args.output_parquet, index=False)

    selection = review.merge(
        selected[["feature"]].assign(selected=True),
        on="feature",
        how="left",
    )
    selection["selected"] = selection["selected"].notna()
    selection.to_csv(args.selection_csv, index=False)

    metadata = {
        "source_csv": str(args.input_csv),
        "output_parquet": str(args.output_parquet),
        "selection_csv": str(args.selection_csv),
        "id_column": args.id_column,
        "row_count": int(len(covariate_table)),
        "selected_feature_levels": [int(level) for level in args.levels],
        "selected_numeric_columns": numeric_columns,
        "selected_categorical_columns": categorical_columns,
        "excluded_columns": list(EXCLUDED_COLUMNS),
        "feature_spec_path": "src/preprocessing/nhanes_features.py",
        "selection_rule": {
            "max_missing_rate": float(args.max_missing_rate),
            "min_abs_spearman_age": float(args.min_abs_spearman),
            "top_k": int(args.top_k) if args.top_k is not None else None,
            "target_column": TARGET_COLUMN,
        },
        "review_scope": {
            "wearable_parquet": str(args.wearable_parquet) if args.wearable_parquet is not None else None,
            "wearable_cohort_size": wearable_cohort_size,
        },
    }
    args.metadata_path.write_text(yaml.safe_dump(metadata, sort_keys=False), encoding="utf-8")

    print(
        "Wrote "
        f"{len(covariate_table)} participant rows to {args.output_parquet} "
        f"(selected numeric={len(numeric_columns)}, categorical={len(categorical_columns)})"
    )


if __name__ == "__main__":
    main()
