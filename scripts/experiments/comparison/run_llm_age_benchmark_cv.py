#!/usr/bin/env python3
"""Run the fold-wise LLM-age benchmark on the current mortality CV split family."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.analysis.llm_age_benchmark import load_llm_age_participants, run_llm_age_benchmark_cv

DEFAULT_LLM_AGE_CSV = Path("data/processed/llm_age/nhanes_llm_predictions_8979_modified.csv")
DEFAULT_FOLD_ROOT = Path("data/splits/mortstat_60m_cv_seed42")
DEFAULT_OUTPUT_ROOT = Path("experiments/mortality_cv_60m/llm_age_benchmark_60m")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the LLM-age CV benchmark.")
    parser.add_argument("--llm-age-csv", type=Path, default=DEFAULT_LLM_AGE_CSV)
    parser.add_argument("--fold-root", type=Path, default=DEFAULT_FOLD_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--age-threshold", type=int, default=40)
    parser.add_argument("--fold-limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    participants = load_llm_age_participants(args.llm_age_csv)
    summary = run_llm_age_benchmark_cv(
        participants,
        fold_root=args.fold_root,
        output_root=args.output_root,
        age_threshold=int(args.age_threshold),
        fold_limit=args.fold_limit,
    )

    print(f"Wrote benchmark artifacts to {args.output_root}")
    print(f"Wrote summary with {len(summary)} rows to {args.output_root / 'summary.csv'}")


if __name__ == "__main__":
    main()
