#!/usr/bin/env python3
"""Batch-run MotionAge analysis across eligible winner-refit runs."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.motionage.artifacts import write_json, write_yaml  # noqa: E402
from src.analysis.motionage.batch import (  # noqa: E402
    MotionAgeBatchTarget,
    build_motionage_batch_config,
    discover_motionage_targets,
)

RUN_MOTIONAGE_SCRIPT = REPO_ROOT / "scripts" / "experiments" / "motionage" / "run_motionage_analysis.py"
DEFAULT_TEMPLATE_CONFIG = (
    REPO_ROOT / "configs" / "analysis" / "motionage" / "winner_refit_binary_60m_no_clamp.yaml"
)
DEFAULT_ROOT = REPO_ROOT / "experiments" / "gru_mortstat_covariates_60m" / "core_v1"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BatchResult:
    """Outcome for one MotionAge batch target."""

    rel_id: str
    status: str
    clamp_output_to_fit_age_range: bool
    analysis_name: str
    stage1_config_path: str
    checkpoint_path: str
    summary_path: str
    generated_config_path: str
    output_dir: str
    log_path: str
    command: list[str]
    returncode: int | None
    elapsed_seconds: float
    manifest_path: str | None = None
    motionage_raw_test_auroc: float | None = None
    motionage_accel_test_auroc: float | None = None
    stage1_probability_test_auroc: float | None = None
    chronological_age_baseline_test_auroc: float | None = None
    error: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch-run MotionAge analysis across eligible refit runs.")
    parser.add_argument(
        "--root",
        type=str,
        default=str(DEFAULT_ROOT),
        help="Root folder containing experiment families to scan for winner_refit_trainval runs.",
    )
    parser.add_argument(
        "--template-config",
        type=str,
        default=str(DEFAULT_TEMPLATE_CONFIG),
        help="Base MotionAge analysis YAML used as the template for generated per-run configs.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=None,
        help="Optional override for the batch workspace directory.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Maximum number of MotionAge subprocesses to run in parallel.",
    )
    parser.add_argument(
        "--clamp-output-to-fit-age-range",
        action="store_true",
        help="Enable clamping for generated MotionAge configs. The default is no-clamp.",
    )
    parser.add_argument(
        "--rerun-existing",
        action="store_true",
        help="Rerun targets even if their MotionAge output directory already contains a manifest.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Discover targets and write generated configs, but do not execute MotionAge analyses.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root_dir = _resolve_repo_path(args.root)
    template_path = _resolve_repo_path(args.template_config)
    if not root_dir.exists():
        raise FileNotFoundError(f"Root directory does not exist: {root_dir}")
    if not template_path.exists():
        raise FileNotFoundError(f"Template config does not exist: {template_path}")

    targets = discover_motionage_targets(root_dir)
    targets = sorted(targets, key=lambda target: target.refit_dir.relative_to(root_dir).as_posix())
    if not targets:
        raise ValueError(f"No eligible winner_refit_trainval runs were found under {root_dir}.")

    clamp_output_to_fit_age_range = bool(args.clamp_output_to_fit_age_range)
    workspace_root = (
        _resolve_repo_path(args.output_root)
        if args.output_root is not None
        else root_dir / f"motionage_batch_{'clamped' if clamp_output_to_fit_age_range else 'no_clamp'}"
    )
    workspace_root.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(workspace_root / "motionage_batch.log"),
        ],
    )

    logger.info("MotionAge batch root: %s", root_dir)
    logger.info("Template config: %s", template_path)
    logger.info("Batch workspace: %s", workspace_root)
    logger.info("Clamp output to fit age range: %s", clamp_output_to_fit_age_range)
    logger.info("Eligible targets discovered: %d", len(targets))

    planned = [
        _plan_target(
            target,
            template_path=template_path,
            workspace_root=workspace_root,
            clamp_output_to_fit_age_range=clamp_output_to_fit_age_range,
        )
        for target in targets
    ]

    if args.dry_run:
        manifest = _build_batch_manifest(
            planned,
            root_dir=root_dir,
            template_path=template_path,
            workspace_root=workspace_root,
            clamp_output_to_fit_age_range=clamp_output_to_fit_age_range,
            dry_run=True,
        )
        write_json(workspace_root / "batch_manifest.json", manifest)
        _write_summary_csv(workspace_root / "batch_summary.csv", planned)
        for row in planned:
            logger.info("DRY RUN: %s -> %s", row["rel_id"], row["output_dir"])
        return

    max_workers = int(args.workers) if args.workers is not None else min(4, len(planned))
    max_workers = max(1, min(max_workers, len(planned)))
    logger.info("Parallel workers: %d", max_workers)

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_target = {
            executor.submit(
                _run_target,
                target,
                template_path=template_path,
                workspace_root=workspace_root,
                clamp_output_to_fit_age_range=clamp_output_to_fit_age_range,
                rerun_existing=bool(args.rerun_existing),
            ): target
            for target in targets
        }
        for future in as_completed(future_to_target):
            result = future.result()
            results.append(result)
            logger.info("[%s] %s", result["rel_id"], result["status"])

    results = sorted(results, key=lambda item: item["rel_id"])
    manifest = _build_batch_manifest(
        results,
        root_dir=root_dir,
        template_path=template_path,
        workspace_root=workspace_root,
        clamp_output_to_fit_age_range=clamp_output_to_fit_age_range,
        dry_run=False,
    )
    write_json(workspace_root / "batch_manifest.json", manifest)
    _write_summary_csv(workspace_root / "batch_summary.csv", results)

    failures = [row for row in results if row["status"] != "completed" and row["status"] != "skipped"]
    logger.info("Batch complete. completed=%d skipped=%d failed=%d", len(results) - len(failures), len([r for r in results if r["status"] == "skipped"]), len(failures))
    if failures:
        raise RuntimeError(
            "MotionAge batch finished with failures: "
            + ", ".join(f"{row['rel_id']}({row['status']})" for row in failures)
        )


def _plan_target(
    target: MotionAgeBatchTarget,
    *,
    template_path: Path,
    workspace_root: Path,
    clamp_output_to_fit_age_range: bool,
) -> dict[str, Any]:
    output_dir = target.output_dir(clamp_output_to_fit_age_range=clamp_output_to_fit_age_range)
    generated_config = build_motionage_batch_config(
        template_path=template_path,
        target=target,
        output_dir=output_dir,
        clamp_output_to_fit_age_range=clamp_output_to_fit_age_range,
    )
    analysis_name = str(generated_config["analysis"]["name"])
    config_path = workspace_root / target.rel_id / "analysis_config.yaml"
    log_path = workspace_root / target.rel_id / "motionage.log"
    return {
        "rel_id": target.rel_id,
        "analysis_name": analysis_name,
        "stage1_config_path": str(target.stage1_config_path),
        "checkpoint_path": str(target.checkpoint_path),
        "summary_path": str(target.summary_path),
        "generated_config_path": str(config_path),
        "output_dir": str(output_dir),
        "log_path": str(log_path),
        "command": [
            sys.executable,
            str(RUN_MOTIONAGE_SCRIPT),
            "--config",
            str(config_path),
        ],
    }


def _run_target(
    target: MotionAgeBatchTarget,
    *,
    template_path: Path,
    workspace_root: Path,
    clamp_output_to_fit_age_range: bool,
    rerun_existing: bool,
) -> dict[str, Any]:
    started_at = time.time()
    planned = _plan_target(
        target,
        template_path=template_path,
        workspace_root=workspace_root,
        clamp_output_to_fit_age_range=clamp_output_to_fit_age_range,
    )
    generated_config_path = Path(planned["generated_config_path"])
    output_dir = Path(planned["output_dir"])
    log_path = Path(planned["log_path"])
    analysis_name = str(planned["analysis_name"])
    config = build_motionage_batch_config(
        template_path=template_path,
        target=target,
        output_dir=output_dir,
        clamp_output_to_fit_age_range=clamp_output_to_fit_age_range,
        analysis_name=analysis_name,
    )
    write_yaml(generated_config_path, config)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists() and not rerun_existing:
        metrics = _load_secondary_metrics(output_dir)
        result = BatchResult(
            rel_id=target.rel_id,
            status="skipped",
            clamp_output_to_fit_age_range=clamp_output_to_fit_age_range,
            analysis_name=analysis_name,
            stage1_config_path=str(target.stage1_config_path),
            checkpoint_path=str(target.checkpoint_path),
            summary_path=str(target.summary_path),
            generated_config_path=str(generated_config_path),
            output_dir=str(output_dir),
            log_path=str(log_path),
            command=planned["command"],
            returncode=0,
            elapsed_seconds=round(time.time() - started_at, 3),
            manifest_path=str(manifest_path),
            **metrics,
        )
        return asdict(result)

    logger.info("[%s] starting MotionAge analysis -> %s", target.rel_id, output_dir)
    completed = subprocess.run(
        planned["command"],
        cwd=REPO_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    log_path.write_text(completed.stdout or "", encoding="utf-8")
    elapsed = round(time.time() - started_at, 3)
    status = "completed" if completed.returncode == 0 else "failed"
    result = BatchResult(
        rel_id=target.rel_id,
        status=status,
        clamp_output_to_fit_age_range=clamp_output_to_fit_age_range,
        analysis_name=analysis_name,
        stage1_config_path=str(target.stage1_config_path),
        checkpoint_path=str(target.checkpoint_path),
        summary_path=str(target.summary_path),
        generated_config_path=str(generated_config_path),
        output_dir=str(output_dir),
        log_path=str(log_path),
        command=planned["command"],
        returncode=int(completed.returncode),
        elapsed_seconds=elapsed,
        manifest_path=str(manifest_path) if manifest_path.exists() else None,
    )
    if status == "completed":
        metrics = _load_secondary_metrics(output_dir)
        result = BatchResult(
            **{
                **asdict(result),
                **metrics,
            }
        )
    else:
        tail = _tail_text(log_path, lines=60)
        result = BatchResult(
            **{
                **asdict(result),
                "error": f"MotionAge analysis failed with exit code {completed.returncode}. Tail:\\n{tail}",
            }
        )
    return asdict(result)


def _load_secondary_metrics(output_dir: Path) -> dict[str, Any]:
    metrics_path = output_dir / "secondary_models" / "secondary_metrics.csv"
    if not metrics_path.exists():
        return {}
    frame = pd.read_csv(metrics_path)
    if frame.empty:
        return {}
    metrics = {}
    for feature_set in ("motionage_raw", "motionage_accel", "stage1_probability", "chronological_age_baseline"):
        subset = frame[frame["feature_set"] == feature_set]
        if subset.empty:
            continue
        metrics[f"{feature_set}_test_auroc"] = float(subset["test_auroc"].iloc[0])
    return {
        "motionage_raw_test_auroc": metrics.get("motionage_raw_test_auroc"),
        "motionage_accel_test_auroc": metrics.get("motionage_accel_test_auroc"),
        "stage1_probability_test_auroc": metrics.get("stage1_probability_test_auroc"),
        "chronological_age_baseline_test_auroc": metrics.get("chronological_age_baseline_test_auroc"),
    }


def _build_batch_manifest(
    rows: list[dict[str, Any]],
    *,
    root_dir: Path,
    template_path: Path,
    workspace_root: Path,
    clamp_output_to_fit_age_range: bool,
    dry_run: bool,
) -> dict[str, Any]:
    return {
        "batch_name": "motionage_batch",
        "generated_at": datetime.now().astimezone().isoformat(),
        "root_dir": str(root_dir),
        "template_config": str(template_path),
        "workspace_root": str(workspace_root),
        "clamp_output_to_fit_age_range": bool(clamp_output_to_fit_age_range),
        "dry_run": bool(dry_run),
        "targets": rows,
    }


def _write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)


def _resolve_repo_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate.resolve()
    return (REPO_ROOT / candidate).resolve()


def _tail_text(path: Path, *, lines: int = 40) -> str:
    if not path.exists():
        return ""
    content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(content[-lines:])


if __name__ == "__main__":
    main()
