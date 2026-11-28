#!/usr/bin/env python3
"""Run the fold-wise PhenoAge benchmark on the current mortality CV split family."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.analysis.phenoage_benchmark import build_phenoage_input_table, run_phenoage_benchmark_cv

DEFAULT_BACKBONE_CSV = Path(
    "data/processed/nhanes_mortality_covariates/nhanes_mortality_covariates_all_features.csv"
)
DEFAULT_NHANES_TOTAL_CSV = Path("data/raw/NHANES_total.csv")
DEFAULT_MCV_XPTS = (Path("data/raw/L25_C.xpt"), Path("data/raw/CBC_D.xpt"))
DEFAULT_FOLD_ROOT = Path("data/splits/mortstat_60m_cv_seed42")
DEFAULT_OUTPUT_ROOT = Path("experiments/mortality_cv_60m/phenoage_benchmark_60m")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the PhenoAge CV benchmark.")
    parser.add_argument("--backbone-csv", type=Path, default=DEFAULT_BACKBONE_CSV)
    parser.add_argument("--nhanes-total-csv", type=Path, default=DEFAULT_NHANES_TOTAL_CSV)
    parser.add_argument("--mcv-xpt", type=Path, action="append", default=None)
    parser.add_argument("--fold-root", type=Path, default=DEFAULT_FOLD_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--age-threshold", type=int, default=40)
    parser.add_argument("--fold-limit", type=int, default=None)
    parser.add_argument(
        "--imputation-strategy",
        choices=("median", "age_sex_median", "complete_case"),
        default="median",
        help="PhenoAge input handling for the main output root.",
    )
    parser.add_argument(
        "--include-age-sex-median",
        action="store_true",
        help="Also run age/sex-stratified train-median sensitivity under output-root/age_sex_median.",
    )
    parser.add_argument(
        "--include-complete-case",
        action="store_true",
        help="Also run complete-case sensitivity under output-root/complete_case.",
    )
    parser.add_argument(
        "--skip-missingness",
        action="store_true",
        help="Do not write pre-imputation missingness artifacts.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mcv_paths = list(args.mcv_xpt or DEFAULT_MCV_XPTS)

    backbone = pd.read_csv(args.backbone_csv, low_memory=False)
    nhanes_total = pd.read_csv(args.nhanes_total_csv, low_memory=False)
    mcv_frames = [pd.read_sas(path, format="xport") for path in mcv_paths]

    participants = build_phenoage_input_table(backbone, nhanes_total, mcv_frames)
    summary = run_phenoage_benchmark_cv(
        participants,
        fold_root=args.fold_root,
        output_root=args.output_root,
        age_threshold=int(args.age_threshold),
        fold_limit=args.fold_limit,
        imputation_strategy=str(args.imputation_strategy),
        write_missingness=not bool(args.skip_missingness),
    )

    print(f"Wrote benchmark artifacts to {args.output_root}")
    print(f"Wrote summary with {len(summary)} rows to {args.output_root / 'summary.csv'}")

    if bool(args.include_age_sex_median) and str(args.imputation_strategy) != "age_sex_median":
        age_sex_root = args.output_root / "age_sex_median"
        age_sex_summary = run_phenoage_benchmark_cv(
            participants,
            fold_root=args.fold_root,
            output_root=age_sex_root,
            age_threshold=int(args.age_threshold),
            fold_limit=args.fold_limit,
            imputation_strategy="age_sex_median",
            write_missingness=False,
        )
        print(f"Wrote age/sex median artifacts to {age_sex_root}")
        print(f"Wrote age/sex median summary with {len(age_sex_summary)} rows to {age_sex_root / 'summary.csv'}")

    if bool(args.include_complete_case) and str(args.imputation_strategy) != "complete_case":
        complete_case_root = args.output_root / "complete_case"
        complete_case_summary = run_phenoage_benchmark_cv(
            participants,
            fold_root=args.fold_root,
            output_root=complete_case_root,
            age_threshold=int(args.age_threshold),
            fold_limit=args.fold_limit,
            imputation_strategy="complete_case",
            write_missingness=False,
        )
        print(f"Wrote complete-case artifacts to {complete_case_root}")
        print(f"Wrote complete-case summary with {len(complete_case_summary)} rows to {complete_case_root / 'summary.csv'}")


if __name__ == "__main__":
    main()
