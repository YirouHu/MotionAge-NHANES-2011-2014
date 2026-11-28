"""Run fixed-parameter refit + MotionAge analysis on a new precomputed split."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.motionage import (  # noqa: E402
    build_gru_batch_summary,
    default_gru_family_specs,
    run_fixedparam_refit_and_motionage,
)

logger = logging.getLogger(__name__)


def _resolve_path(path: str) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate.resolve()
    return (PROJECT_ROOT / candidate).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Refit fixed seed42-selected parameters on a new split, then run MotionAge."
    )
    parser.add_argument(
        "--split-dir",
        type=str,
        required=True,
        help="Precomputed split directory to use for train/validation/test membership.",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        action="append",
        default=[],
        help="Optional GRU model ID(s) to run. Defaults to all registered GRU family specs.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="experiments/fixedparam_age_analysis/gru",
        help="Root directory under which split- and model-specific outputs are written.",
    )
    parser.add_argument(
        "--training-seed",
        type=int,
        default=42,
        help="Random seed used for refit training. Defaults to 42 to preserve original training randomness.",
    )
    parser.add_argument(
        "--fixed-epochs",
        type=int,
        default=None,
        help="Optional override for the stage-1 fixed epoch budget. Useful for smoke tests.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Optional override for training.num_workers during refit.",
    )
    args = parser.parse_args()

    split_dir = _resolve_path(args.split_dir)
    if not split_dir.exists():
        raise FileNotFoundError(f"Split dir does not exist: {split_dir}")
    output_root = _resolve_path(args.output_root) / split_dir.name
    output_root.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(output_root / f"fixedparam_age_analysis_{datetime.now().strftime('%Y%m%d%H%M%S')}.log"),
        ],
    )

    registry = {spec.model_id: spec for spec in default_gru_family_specs(PROJECT_ROOT)}
    requested_ids = list(args.model_id) if args.model_id else list(registry.keys())
    missing = [model_id for model_id in requested_ids if model_id not in registry]
    if missing:
        raise KeyError(f"Unknown GRU model_id(s): {missing}")

    rows: list[dict[str, object]] = []
    for model_id in requested_ids:
        spec = registry[model_id]
        model_output_root = output_root / model_id
        model_output_root.mkdir(parents=True, exist_ok=True)
        logger.info("Running fixed-parameter age analysis | model_id=%s split=%s", model_id, split_dir.name)
        result = run_fixedparam_refit_and_motionage(
            spec=spec,
            split_dir=split_dir,
            output_root=model_output_root,
            training_seed=int(args.training_seed),
            fixed_epochs_override=args.fixed_epochs,
            num_workers_override=args.num_workers,
            active_logger=logger,
        )
        rows.append(result["summary"])

    summary_path = build_gru_batch_summary(rows, output_dir=output_root)
    logger.info("Batch summary written to %s", summary_path)


if __name__ == "__main__":
    main()
