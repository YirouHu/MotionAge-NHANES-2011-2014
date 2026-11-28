"""Utilities for fixed-parameter 5-fold mortality CV studies."""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.analysis.motionage.fixedparam_refit import FixedParamModelSpec, run_fixedparam_refit_and_motionage
from src.utils.config import load_yaml_config


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class MortalityCVModelSpec:
    model_id: str
    family: str
    source_config_path: Path
    analysis_template_path: Path
    official_feature_set: str


@dataclass(frozen=True)
class MortalityCVFoldSpec:
    model_id: str
    family: str
    fold_name: str
    source_config_path: Path
    analysis_template_path: Path
    official_feature_set: str
    fold_dir: Path
    output_root: Path
    training_seed: int


def build_fold_refit_spec(
    *,
    model_id: str,
    family: str,
    source_config_path: Path,
    analysis_template_path: Path,
    official_feature_set: str,
    fold_dir: Path,
    output_root: Path,
    training_seed: int,
) -> MortalityCVFoldSpec:
    return MortalityCVFoldSpec(
        model_id=model_id,
        family=family,
        fold_name=fold_dir.name,
        source_config_path=source_config_path,
        analysis_template_path=analysis_template_path,
        official_feature_set=official_feature_set,
        fold_dir=fold_dir,
        output_root=output_root / model_id / fold_dir.name,
        training_seed=int(training_seed),
    )


def run_cv_study(
    *,
    study_config_path: Path,
    fold_root: Path,
    model_ids: list[str],
    fold_names: list[str],
    training_seed: int,
    fixed_epochs_override: int | None,
    device_override: str | None,
    max_workers: int,
    rerun_existing: bool,
    resume_existing: bool,
    dry_run: bool,
) -> list[dict[str, Any]]:
    study_config_path = study_config_path.resolve()
    fold_root = fold_root.resolve()
    study_cfg = load_yaml_config(study_config_path)
    study = dict(study_cfg.get("study", {}))
    study_id = str(study["study_id"])
    models = _load_model_specs(study_cfg, selected_model_ids=model_ids)
    folds = _resolve_fold_dirs(fold_root, selected_fold_names=fold_names)
    output_root = Path("experiments") / "mortality_cv_60m" / study_id

    print(f"Loaded {len(models)} model specs")
    print(f"Resolved folds: {', '.join(fold.name for fold in folds)}")
    print(f"Runtime device override: {device_override or 'inherit'}")
    if fixed_epochs_override is not None:
        print(f"Fixed epochs override: {int(fixed_epochs_override)}")
    print(f"Parallel workers: {int(max_workers)}")

    fold_specs = [
        build_fold_refit_spec(
            model_id=model.model_id,
            family=model.family,
            source_config_path=model.source_config_path,
            analysis_template_path=model.analysis_template_path,
            official_feature_set=model.official_feature_set,
            fold_dir=fold_dir,
            output_root=output_root,
            training_seed=int(training_seed),
        )
        for model in models
        for fold_dir in folds
    ]

    if dry_run:
        print("Dry run complete")
        return [
            {
                "model_id": spec.model_id,
                "fold": spec.fold_name,
                "output_root": str(spec.output_root),
                "source_config_path": str(spec.source_config_path),
                "analysis_template_path": str(spec.analysis_template_path),
                "official_feature_set": spec.official_feature_set,
            }
            for spec in fold_specs
        ]

    print(f"Submitted {len(fold_specs)} fold job{'s' if len(fold_specs) != 1 else ''}")
    max_workers = max(1, int(max_workers))
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                _run_fold_job,
                spec=spec,
                device_override=device_override,
                fixed_epochs_override=fixed_epochs_override,
                rerun_existing=rerun_existing,
                resume_existing=resume_existing,
            ): spec
            for spec in fold_specs
        }
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            if result["status"] == "completed":
                print(f"Finished fixed-parameter refit for {result['model_id']} {result['fold']}")
                print(f"Wrote fold summary to {result['fold_summary_path']}")
            elif result["status"] == "skipped":
                print(f"Skipped existing fold output for {result['model_id']} {result['fold']}")
            else:
                print(f"Failed fixed-parameter refit for {result['model_id']} {result['fold']}")

    completed = sum(1 for row in results if row["status"] == "completed")
    skipped = sum(1 for row in results if row["status"] == "skipped")
    failed = sum(1 for row in results if row["status"] == "failed")
    print(f"completed={completed} failed={failed}" + (f" skipped={skipped}" if skipped else ""))
    print(f"Study root: {output_root}")
    return sorted(results, key=lambda row: (str(row["model_id"]), str(row["fold"])))


def _load_model_specs(
    study_cfg: dict[str, Any],
    *,
    selected_model_ids: list[str],
) -> list[MortalityCVModelSpec]:
    study_defaults = dict(study_cfg.get("study", {}))
    analysis_template_path = Path(str(study_defaults["analysis_template_path"])).resolve()
    official_feature_set = str(study_defaults["official_feature_set"])
    models = [
        MortalityCVModelSpec(
            model_id=str(row["model_id"]),
            family=str(row["family"]),
            source_config_path=Path(str(row["source_config_path"])).resolve(),
            analysis_template_path=analysis_template_path,
            official_feature_set=official_feature_set,
        )
        for row in study_cfg.get("models", [])
    ]
    if not selected_model_ids:
        return models

    requested = set(selected_model_ids)
    filtered = [model for model in models if model.model_id in requested]
    missing = sorted(requested - {model.model_id for model in filtered})
    if missing:
        raise KeyError(f"Unknown model_id selection(s): {missing}")
    return filtered


def _resolve_fold_dirs(fold_root: Path, *, selected_fold_names: list[str]) -> list[Path]:
    if not fold_root.exists():
        raise FileNotFoundError(f"Fold root does not exist: {fold_root}")
    all_folds = sorted(
        [path for path in fold_root.iterdir() if path.is_dir() and path.name.startswith("fold_")],
        key=lambda path: path.name,
    )
    if not selected_fold_names:
        return all_folds

    requested = set(selected_fold_names)
    filtered = [fold_dir for fold_dir in all_folds if fold_dir.name in requested]
    missing = sorted(requested - {fold_dir.name for fold_dir in filtered})
    if missing:
        raise KeyError(f"Unknown fold selection(s): {missing}")
    return filtered


def _run_fold_job(
    *,
    spec: MortalityCVFoldSpec,
    device_override: str | None,
    fixed_epochs_override: int | None,
    rerun_existing: bool,
    resume_existing: bool,
) -> dict[str, Any]:
    spec.output_root.mkdir(parents=True, exist_ok=True)
    summary_path = spec.output_root / "fold_summary.json"
    log_path = spec.output_root / "fold.log"

    if summary_path.exists() and not rerun_existing:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        payload["status"] = "skipped"
        payload["fold_summary_path"] = str(summary_path)
        payload["log_path"] = str(log_path)
        return payload

    started_at = time.time()
    log_mode = "a" if resume_existing and log_path.exists() else "w"
    with log_path.open(log_mode, encoding="utf-8") as handle, redirect_stdout(handle), redirect_stderr(handle):
        logger = _configure_fold_logging(handle, logger_name=f"mortality_cv.{spec.model_id}.{spec.fold_name}")
        try:
            two_stage_result = run_fixedparam_refit_and_motionage(
                spec=FixedParamModelSpec(
                    model_id=spec.model_id,
                    source_stage1_config_path=spec.source_config_path,
                    analysis_template_path=spec.analysis_template_path,
                ),
                split_dir=spec.fold_dir,
                output_root=spec.output_root,
                training_seed=spec.training_seed,
                fixed_epochs_override=fixed_epochs_override,
                device_override=device_override,
                resume_existing=resume_existing,
                active_logger=logger,
            )
            elapsed_seconds = float(time.time() - started_at)
            stage1_manifest = dict((two_stage_result.get("stage1_refit") or {}).get("manifest", {}))
            payload = {
                **two_stage_result["summary"],
                "status": "completed",
                "device": str(stage1_manifest.get("device", device_override or "unknown")),
                "elapsed_seconds": elapsed_seconds,
                "fold_summary_path": str(summary_path),
                "log_path": str(log_path),
                "output_root": str(spec.output_root),
                "source_config_path": str(spec.source_config_path),
                "analysis_template_path": str(spec.analysis_template_path),
            }
        except Exception as exc:
            elapsed_seconds = float(time.time() - started_at)
            payload = {
                "model_id": spec.model_id,
                "fold": spec.fold_name,
                "status": "failed",
                "device": str(device_override or "inherit"),
                "elapsed_seconds": elapsed_seconds,
                "metrics_path": "",
                "participant_predictions_path": "",
                "fold_summary_path": str(summary_path),
                "log_path": str(log_path),
                "output_root": str(spec.output_root),
                "source_config_path": str(spec.source_config_path),
                "error": repr(exc),
            }
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _configure_fold_logging(handle: Any, *, logger_name: str) -> logging.Logger:
    """Route fold-local logs from all modules into the fold log file."""
    handler = logging.StreamHandler(handle)
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    return logger
