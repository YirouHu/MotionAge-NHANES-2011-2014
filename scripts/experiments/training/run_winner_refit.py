"""Run a separate train+val fixed-epoch refit from a completed tuning run."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.winner_refit import _resolve_final_refit_config, run_winner_refit
from src.utils.config import load_yaml_config
from scripts.experiments._shared.report_hooks import generate_tuning_report_if_supported

logger = logging.getLogger(__name__)


def _resolve_tuning_dir(path: str) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = (PROJECT_ROOT / candidate).resolve()
    return candidate


def _resolve_config_path(path: str) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = (PROJECT_ROOT / candidate).resolve()
    return candidate


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a separate winner train+val refit from a tuning run.")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Original experiment YAML that contains top-level final_refit settings.",
    )
    parser.add_argument("--tuning-dir", type=str, required=True, help="Path to a completed tuning run directory.")
    parser.add_argument("--trial", type=int, default=None, help="Optional explicit winner trial number.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional override for the fixed epoch budget.")
    parser.add_argument(
        "--output-subdir",
        type=str,
        default=None,
        help="Optional override for the refit output subdirectory under the tuning run.",
    )
    parser.add_argument(
        "--skip-report",
        action="store_true",
        help="Skip automatic refresh of the parent tuning HTML report.",
    )
    args = parser.parse_args()

    tuning_dir = _resolve_tuning_dir(args.tuning_dir)
    if not tuning_dir.exists():
        raise FileNotFoundError(f"Tuning dir does not exist: {tuning_dir}")
    config_path = _resolve_config_path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Config does not exist: {config_path}")

    raw_config = load_yaml_config(config_path)
    final_refit_cfg = _resolve_final_refit_config(raw_config)
    if args.epochs is not None:
        final_refit_cfg["epochs"] = int(args.epochs)
    if args.output_subdir is not None:
        final_refit_cfg["output_subdir"] = str(args.output_subdir)
    if int(final_refit_cfg["epochs"]) < 1:
        raise ValueError(f"final refit epochs must be >= 1, got {final_refit_cfg['epochs']}.")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(tuning_dir / f"winner_refit_{datetime.now().strftime('%Y%m%d%H%M%S')}.log"),
        ],
    )

    refit_result = run_winner_refit(
        raw_config=raw_config,
        config_path=config_path,
        tuning_dir=tuning_dir,
        explicit_trial=args.trial,
        epochs=args.epochs,
        output_subdir=args.output_subdir,
        active_logger=logger,
    )
    if not args.skip_report:
        generate_tuning_report_if_supported(refit_result["refit_config"], tuning_dir, logger)


if __name__ == "__main__":
    main()
