"""Batch helpers for MotionAge analysis."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.utils.config import load_yaml_config


@dataclass(frozen=True)
class MotionAgeBatchTarget:
    """Single stage-1 refit run eligible for MotionAge analysis."""

    root_dir: Path
    tuning_dir: Path
    refit_dir: Path
    stage1_config_path: Path
    checkpoint_path: Path
    summary_path: Path

    @property
    def rel_id(self) -> str:
        relative_refit = self.refit_dir.relative_to(self.root_dir).as_posix()
        return relative_refit.replace("/", "__")

    @property
    def default_output_dir(self) -> Path:
        return self.refit_dir / "motionage_no_clamp"

    def output_dir(self, *, clamp_output_to_fit_age_range: bool) -> Path:
        suffix = "clamped" if clamp_output_to_fit_age_range else "no_clamp"
        return self.refit_dir / f"motionage_{suffix}"


def discover_motionage_targets(root_dir: str | Path) -> list[MotionAgeBatchTarget]:
    """Find all refit runs under a study root that have a saved config and checkpoint."""
    root = Path(root_dir).resolve()
    candidates = sorted(root.rglob("winner_refit_trainval/config.yaml"))
    targets: list[MotionAgeBatchTarget] = []
    for config_path in candidates:
        refit_dir = config_path.parent
        checkpoint_path = refit_dir / "checkpoints" / "best_model.pt"
        summary_path = refit_dir / "run_manifest.json"
        if not (checkpoint_path.exists() and summary_path.exists()):
            continue
        tuning_dir = refit_dir.parent
        targets.append(
            MotionAgeBatchTarget(
                root_dir=root,
                tuning_dir=tuning_dir,
                refit_dir=refit_dir,
                stage1_config_path=config_path.resolve(),
                checkpoint_path=checkpoint_path.resolve(),
                summary_path=summary_path.resolve(),
            )
        )
    return targets


def build_motionage_batch_config(
    *,
    template_path: str | Path,
    target: MotionAgeBatchTarget,
    output_dir: str | Path,
    clamp_output_to_fit_age_range: bool,
    analysis_name: str | None = None,
) -> dict[str, Any]:
    """Load a MotionAge template and specialize it for one stage-1 run."""
    template = load_yaml_config(Path(template_path))
    resolved = _specialize_template(
        template,
        target=target,
        output_dir=output_dir,
        clamp_output_to_fit_age_range=clamp_output_to_fit_age_range,
        analysis_name=analysis_name,
    )
    return resolved


def _specialize_template(
    template: dict[str, Any],
    *,
    target: MotionAgeBatchTarget,
    output_dir: str | Path,
    clamp_output_to_fit_age_range: bool,
    analysis_name: str | None,
) -> dict[str, Any]:
    resolved = copy.deepcopy(template)
    analysis = dict(resolved.get("analysis", {}))
    source_model = dict(resolved.get("source_model", {}))
    mapping = dict(resolved.get("mapping", {}))
    analysis["name"] = analysis_name or _default_analysis_name(target, clamp_output_to_fit_age_range)
    analysis["output_dir"] = str(Path(output_dir).resolve())
    source_model["stage1_config_path"] = str(Path(target.stage1_config_path).resolve())
    source_model["checkpoint_path"] = str(Path(target.checkpoint_path).resolve())
    mapping["clamp_output_to_fit_age_range"] = bool(clamp_output_to_fit_age_range)
    resolved["analysis"] = analysis
    resolved["source_model"] = source_model
    resolved["mapping"] = mapping
    return resolved


def _default_analysis_name(target: MotionAgeBatchTarget, clamp_output_to_fit_age_range: bool) -> str:
    suffix = "clamped" if clamp_output_to_fit_age_range else "no_clamp"
    return f"motionage_{target.rel_id}_{suffix}"
