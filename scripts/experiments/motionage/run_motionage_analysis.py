"""Run MotionAge posthoc analysis from a dedicated analysis YAML."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.motionage.pipeline import run_motionage_analysis_from_config  # noqa: E402


logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MotionAge posthoc analysis from an analysis YAML.")
    parser.add_argument("--config", type=str, required=True, help="Path to MotionAge analysis YAML.")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    output_dir = _peek_output_dir(config_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(output_dir / "motionage.log"),
        ],
    )
    run_motionage_analysis_from_config(config_path)


def _peek_output_dir(config_path: Path) -> Path:
    import yaml

    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    analysis = dict(payload.get("analysis", {}))
    raw_output_dir = analysis.get("output_dir")
    if raw_output_dir in (None, "", "null"):
        raise KeyError(f"MotionAge analysis config is missing analysis.output_dir: {config_path}")
    candidate = Path(str(raw_output_dir))
    if candidate.is_absolute():
        return candidate.resolve()
    for base in (config_path.parent, Path.cwd()):
        resolved = (base / candidate).resolve()
        if resolved.exists():
            return resolved
    return (Path.cwd() / candidate).resolve()


if __name__ == "__main__":
    main()
