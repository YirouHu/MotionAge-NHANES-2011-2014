#!/usr/bin/env python3
"""Run the mortstat activity-signal analysis."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.mortstat_activity_signal import run_activity_signal_analysis


DEFAULT_OUTPUT_DIR = REPO_ROOT / "experiments" / "mortstat_activity_signal_analysis_60m" / "core_v1"
DEFAULT_SPLIT_DIR = REPO_ROOT / "data" / "splits" / "gru_mortstat_seed42"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the mortstat activity-signal analysis.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Independent output directory for analysis artifacts.",
    )
    parser.add_argument(
        "--split-dir",
        type=str,
        default=str(DEFAULT_SPLIT_DIR),
        help="Precomputed participant split shared with the mortality experiments.",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=1000,
        help="Bootstrap resamples for uncertainty intervals on test deltas.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed used for bootstrap resampling and logistic fitting.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = run_activity_signal_analysis(
        repo_root=REPO_ROOT,
        output_dir=args.output_dir,
        split_dir=args.split_dir,
        bootstrap_samples=args.bootstrap_samples,
        random_seed=args.random_seed,
    )
    print(f"Analysis manifest: {Path(manifest['output_dir']) / 'analysis_manifest.json'}")
    print(f"Participant predictions: {Path(manifest['output_dir']) / 'participant_predictions.parquet'}")
    print(f"Summary markdown: {Path(manifest['output_dir']) / 'summary.md'}")


if __name__ == "__main__":
    main()
