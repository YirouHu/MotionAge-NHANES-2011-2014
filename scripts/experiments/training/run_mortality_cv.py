#!/usr/bin/env python3
"""Run fixed-parameter 5-fold CV for 60-month mortality studies."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.mortality_cv import run_cv_study  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fixed-parameter 5-fold CV for 60m mortality models.")
    parser.add_argument("--study-config", type=str, required=True)
    parser.add_argument("--fold-root", type=str, required=True)
    parser.add_argument("--model-id", action="append", default=[])
    parser.add_argument("--fold", action="append", default=[])
    parser.add_argument("--training-seed", type=int, default=42)
    parser.add_argument("--fixed-epochs-override", type=int, default=None)
    parser.add_argument("--device-override", type=str, default=None)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--rerun-existing", action="store_true")
    parser.add_argument("--resume-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.rerun_existing and args.resume_existing:
        parser.error("--rerun-existing and --resume-existing are mutually exclusive.")

    run_cv_study(
        study_config_path=Path(args.study_config),
        fold_root=Path(args.fold_root),
        model_ids=list(args.model_id),
        fold_names=list(args.fold),
        training_seed=int(args.training_seed),
        fixed_epochs_override=args.fixed_epochs_override,
        device_override=args.device_override,
        max_workers=int(args.max_workers),
        rerun_existing=bool(args.rerun_existing),
        resume_existing=bool(args.resume_existing),
        dry_run=bool(args.dry_run),
    )


if __name__ == "__main__":
    main()
