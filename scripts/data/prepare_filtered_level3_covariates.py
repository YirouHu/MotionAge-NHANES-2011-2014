#!/usr/bin/env python3
"""Prepare a filtered level-3 NHANES covariate artifact after missingness review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.preprocessing.covariates import build_static_covariate_table
from src.preprocessing.load_data import load_nhanes_covariates
from src.preprocessing.nhanes_features import ID_COLUMN, NHANES_FEATURE_SPECS, TARGET_COLUMN


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare filtered level-3 NHANES covariate artifact")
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
        help="Filtered level-3 parquet path",
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=Path("data/processed/nhanes_covariates/metadata_l3_filtered.yaml"),
        help="Metadata output path",
    )
    parser.add_argument(
        "--review-csv",
        type=Path,
        default=Path("data/processed/nhanes_covariates/level3_feature_review.csv"),
        help="Feature review CSV output path",
    )
    parser.add_argument(
        "--min-coverage",
        type=float,
        default=0.8,
        help="Minimum non-missing participant coverage required to keep a feature",
    )
    parser.add_argument(
        "--min-abs-spearman",
        type=float,
        default=0.25,
        help="Minimum absolute Spearman correlation with age required to keep a feature",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=16,
        help="Optional cap on selected features after sorting by absolute age correlation",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw = load_nhanes_covariates(args.input_csv)

    level3_specs = [spec for spec in NHANES_FEATURE_SPECS if spec.level == 3 and spec.kind == "numeric"]
    rows: list[dict[str, object]] = []
    for spec in level3_specs:
        series = pd.to_numeric(raw[spec.name], errors="coerce")
        coverage = float(series.notna().mean())
        spearman_age = float(series.corr(raw[TARGET_COLUMN], method="spearman")) if series.notna().sum() >= 3 else float("nan")
        rows.append(
            {
                "name": spec.name,
                "coverage": coverage,
                "missing_pct": 100.0 * (1.0 - coverage),
                "spearman_age": spearman_age,
                "abs_spearman_age": abs(spearman_age),
                "file_location": spec.file_location,
                "definition": spec.definition,
            }
        )

    review_df = pd.DataFrame(rows).sort_values(
        ["abs_spearman_age", "coverage", "name"],
        ascending=[False, False, True],
    )
    selected_df = review_df[
        (review_df["coverage"] >= float(args.min_coverage))
        & (review_df["abs_spearman_age"] >= float(args.min_abs_spearman))
    ].copy()
    max_features = int(args.max_features)
    if max_features > 0:
        selected_df = selected_df.head(max_features)

    selected_numeric = selected_df["name"].tolist()
    if not selected_numeric:
        raise ValueError("Level-3 filter kept zero features; relax the thresholds.")

    covariate_table = build_static_covariate_table(
        raw[[ID_COLUMN, *selected_numeric]].copy(),
        id_column=ID_COLUMN,
        numeric_columns=selected_numeric,
        categorical_columns=[],
    )

    args.output_parquet.parent.mkdir(parents=True, exist_ok=True)
    args.metadata_path.parent.mkdir(parents=True, exist_ok=True)
    args.review_csv.parent.mkdir(parents=True, exist_ok=True)

    covariate_table.to_parquet(args.output_parquet, index=False)
    review_df.to_csv(args.review_csv, index=False)

    metadata = {
        "source_csv": str(args.input_csv),
        "output_parquet": str(args.output_parquet),
        "review_csv": str(args.review_csv),
        "id_column": ID_COLUMN,
        "row_count": int(len(covariate_table)),
        "selected_feature_levels": [3],
        "selected_numeric_columns": selected_numeric,
        "selected_categorical_columns": [],
        "filter_rules": {
            "min_coverage": float(args.min_coverage),
            "min_abs_spearman": float(args.min_abs_spearman),
            "max_features": max_features,
        },
        "selection_preview": json.loads(
            selected_df[["name", "coverage", "spearman_age", "file_location"]]
            .to_json(orient="records")
        ),
        "feature_spec_path": "src/preprocessing/nhanes_features.py",
    }
    args.metadata_path.write_text(yaml.safe_dump(metadata, sort_keys=False), encoding="utf-8")

    print(
        "Wrote "
        f"{len(covariate_table)} participant rows to {args.output_parquet} "
        f"with {len(selected_numeric)} filtered level-3 features."
    )


if __name__ == "__main__":
    main()
