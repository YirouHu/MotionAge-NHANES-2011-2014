#!/usr/bin/env python3
"""Run the GRU covariates core study and generate a comparison report."""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

STUDY_ID = "gru_covariates_core_v1"
STUDY_DIR = REPO_ROOT / "experiments" / "gru_covariates" / "core_v1"
MANIFEST_PATH = STUDY_DIR / "study_manifest.json"
SUMMARY_CSV_PATH = STUDY_DIR / "study_summary.csv"
REPORT_SCRIPT = REPO_ROOT / "scripts" / "reports" / "experiments" / "gru_covariates_core_v1_report.py"
BASELINE_METRICS_PATH = REPO_ROOT / "experiments" / "gru_age" / "tuning" / "trial_15" / "metrics" / "final_metrics_eval_only.json"


@dataclass(frozen=True)
class VariantSpec:
    variant_id: str
    label: str
    description: str
    config_path: str
    order: int


VARIANTS: tuple[VariantSpec, ...] = (
    VariantSpec(
        variant_id="latefusion_lvl1_scratch",
        label="Level 1 late fusion from scratch",
        description="Wearable encoder plus level-1 static covariates with late fusion and no warm start.",
        config_path="configs/experiments/gru_covariates/latefusion_lvl1_fitbit.yaml",
        order=1,
    ),
    VariantSpec(
        variant_id="residual_lvl1_scratch",
        label="Level 1 residual fusion from scratch",
        description="Residual static-branch correction with level-1 covariates, trained from scratch.",
        config_path="configs/experiments/gru_covariates/level1_residual_fusion_scratch.yaml",
        order=2,
    ),
    VariantSpec(
        variant_id="residual_lvl1_warmstart",
        label="Level 1 residual fusion with warm start",
        description="Residual static-branch correction with level-1 covariates warm-started from the GRU wearable anchor.",
        config_path="configs/experiments/gru_covariates/finetune.yaml",
        order=3,
    ),
    VariantSpec(
        variant_id="residual_lvl12_warmstart",
        label="Level 1+2 residual fusion with warm start",
        description="Residual static-branch correction with combined level-1 and level-2 covariates warm-started from the GRU wearable anchor.",
        config_path="configs/experiments/gru_covariates/lvl12_finetune.yaml",
        order=4,
    ),
    VariantSpec(
        variant_id="residual_lvl3_filtered_warmstart",
        label="Filtered level-3 residual fusion with warm start",
        description="Residual static-branch correction using a missingness-reviewed filtered level-3 covariate subset warm-started from the GRU wearable anchor.",
        config_path="configs/experiments/gru_covariates/lvl3_filtered_finetune.yaml",
        order=5,
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the GRU covariates core study.")
    parser.add_argument(
        "--variants",
        nargs="*",
        default=None,
        help="Optional subset of variant IDs to run.",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Skip experiment execution and rebuild the study report from existing artifacts.",
    )
    parser.add_argument(
        "--rerun-existing",
        action="store_true",
        help="Rerun variants even if completed run artifacts already exist.",
    )
    parser.add_argument(
        "--skip-report",
        action="store_true",
        help="Run experiments only and skip report generation.",
    )
    parser.add_argument(
        "--refresh-artifacts",
        action="store_true",
        help="Rebuild the L1+2 and filtered L3 covariate artifacts before running.",
    )
    return parser.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def ensure_covariate_artifacts(refresh: bool) -> dict[str, str]:
    outputs = {
        "l12_parquet": "data/processed/nhanes_covariates/nhanes_covariates_l12.parquet",
        "l12_metadata": "data/processed/nhanes_covariates/metadata_l12.yaml",
        "l3_filtered_parquet": "data/processed/nhanes_covariates/nhanes_covariates_l3_filtered.parquet",
        "l3_filtered_metadata": "data/processed/nhanes_covariates/metadata_l3_filtered.yaml",
        "l3_review_csv": "data/processed/nhanes_covariates/level3_feature_review.csv",
    }

    l12_parquet = REPO_ROOT / outputs["l12_parquet"]
    l12_metadata = REPO_ROOT / outputs["l12_metadata"]
    if refresh or not (l12_parquet.exists() and l12_metadata.exists()):
        _run_simple_command(
            [
                sys.executable,
                "scripts/data/prepare_nhanes_covariates.py",
                "--levels",
                "1",
                "2",
                "--output-parquet",
                outputs["l12_parquet"],
                "--metadata-path",
                outputs["l12_metadata"],
            ]
        )

    l3_filtered_parquet = REPO_ROOT / outputs["l3_filtered_parquet"]
    l3_filtered_metadata = REPO_ROOT / outputs["l3_filtered_metadata"]
    l3_review_csv = REPO_ROOT / outputs["l3_review_csv"]
    if refresh or not (l3_filtered_parquet.exists() and l3_filtered_metadata.exists() and l3_review_csv.exists()):
        _run_simple_command(
            [
                sys.executable,
                "scripts/data/prepare_filtered_level3_covariates.py",
                "--output-parquet",
                outputs["l3_filtered_parquet"],
                "--metadata-path",
                outputs["l3_filtered_metadata"],
                "--review-csv",
                outputs["l3_review_csv"],
            ]
        )

    return outputs


def _run_simple_command(command: list[str]) -> None:
    completed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.stdout:
        print(completed.stdout, end="")
    if completed.stderr:
        print(completed.stderr, end="", file=sys.stderr)
    if completed.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {completed.returncode}: {' '.join(command)}")


def find_latest_completed_run(config: dict[str, Any]) -> Path | None:
    base_dir = (REPO_ROOT / config["experiment"]["output_dir"]).resolve()
    if not base_dir.exists():
        return None

    completed: list[Path] = []
    for child in base_dir.iterdir():
        if not child.is_dir():
            continue
        metrics_path = child / "metrics" / "final_metrics.json"
        training_path = child / "metrics" / "training_log.csv"
        if metrics_path.exists() and training_path.exists():
            completed.append(child)

    if not completed:
        return None
    return max(completed, key=lambda path: path.stat().st_mtime)


def run_variant(spec: VariantSpec) -> dict[str, Any]:
    config_path = (REPO_ROOT / spec.config_path).resolve()
    config = load_yaml(config_path)
    logs_dir = STUDY_DIR / "monitor"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"{spec.variant_id}.log"

    command = [
        sys.executable,
        "scripts/experiments/training/run_experiment.py",
        "--config",
        spec.config_path,
        "--run-name",
        spec.variant_id,
    ]

    output_dir: Path | None = None
    output_re = re.compile(r"Output directory:\s+(.+)$")
    started_at = datetime.now().astimezone()
    started = time.monotonic()

    with log_path.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            handle.write(line)
            match = output_re.search(line)
            if match:
                raw_output_dir = match.group(1).strip()
                candidate = Path(raw_output_dir)
                output_dir = candidate if candidate.is_absolute() else (REPO_ROOT / candidate).resolve()
        return_code = process.wait()

    duration_sec = time.monotonic() - started
    ended_at = datetime.now().astimezone()

    if output_dir is None:
        output_dir = find_latest_completed_run(config)

    summary = summarize_variant_run(
        spec=spec,
        config_path=config_path,
        output_dir=output_dir,
        return_code=return_code,
        duration_sec=duration_sec,
        log_path=log_path,
        started_at=started_at.isoformat(),
        ended_at=ended_at.isoformat(),
    )
    if return_code != 0:
        raise RuntimeError(f"Variant {spec.variant_id} failed. See {log_path}")
    return summary


def summarize_variant_run(
    *,
    spec: VariantSpec,
    config_path: Path,
    output_dir: Path | None,
    return_code: int,
    duration_sec: float,
    log_path: Path,
    started_at: str,
    ended_at: str,
) -> dict[str, Any]:
    config = load_yaml(config_path)
    summary: dict[str, Any] = {
        "variant_id": spec.variant_id,
        "label": spec.label,
        "description": spec.description,
        "order": spec.order,
        "config_path": str(config_path),
        "output_dir": str(output_dir) if output_dir is not None else None,
        "status": "completed" if return_code == 0 else "failed",
        "return_code": return_code,
        "duration_sec": round(duration_sec, 3),
        "duration_min": round(duration_sec / 60.0, 3),
        "started_at": started_at,
        "ended_at": ended_at,
        "monitor_log": str(log_path),
        "artifacts_ok": False,
        "missing_required_files": [],
        "experiment": {
            "prediction_mode": config["model"]["prediction_mode"],
            "warmstart": config["experiment"]["init_checkpoint"] not in (None, "", "null"),
            "output_dir_base": config["experiment"]["output_dir"],
        },
    }

    if output_dir is None:
        summary["missing_required_files"] = ["output_dir"]
        return summary

    metrics_path = output_dir / "metrics" / "final_metrics.json"
    training_log_path = output_dir / "metrics" / "training_log.csv"
    artifact_path = output_dir / "artifacts" / "static_covariates.yaml"
    required_plot_paths = [
        output_dir / "plots" / "loss_curves.png",
        output_dir / "plots" / "scatter_test.png",
        output_dir / "plots" / "residuals.png",
        output_dir / "plots" / "error_distribution.png",
    ]

    required_paths = [metrics_path, training_log_path, artifact_path, *required_plot_paths]
    missing_required_files = [str(path) for path in required_paths if not path.exists()]
    summary["missing_required_files"] = missing_required_files
    summary["artifacts_ok"] = not missing_required_files

    if missing_required_files:
        return summary

    metrics = load_json(metrics_path)
    training_df = pd.read_csv(training_log_path)
    artifact = load_yaml(artifact_path)

    best_epoch_idx = int(training_df["val_mae"].idxmin())
    best_epoch_row = training_df.iloc[best_epoch_idx]
    freeze_stages = []
    if "freeze_stage" in training_df.columns:
        freeze_stages = [str(value) for value in training_df["freeze_stage"].dropna().unique().tolist()]

    summary["metrics"] = metrics
    summary["training"] = {
        "epochs_trained": int(len(training_df)),
        "best_epoch": int(best_epoch_row["epoch"]),
        "best_val_mae_loop": float(best_epoch_row["val_mae"]),
        "best_val_r2_loop": float(best_epoch_row["val_r2"]),
        "freeze_stages": freeze_stages,
    }
    summary["covariates"] = {
        "selected_feature_levels": artifact.get("selected_feature_levels"),
        "numeric_columns": artifact.get("numeric_columns", []),
        "categorical_columns": artifact.get("categorical_columns", []),
        "feature_dims": artifact.get("feature_dims", {}),
        "source_metadata_path": artifact.get("source_metadata_path"),
        "source_parquet": artifact.get("source_parquet"),
    }
    summary["scorecard"] = {
        "train_mae": float(metrics["train"]["mae"]),
        "val_mae": float(metrics["val"]["mae"]),
        "test_mae": float(metrics["test"]["mae"]),
        "train_r2": float(metrics["train"]["r2"]),
        "val_r2": float(metrics["val"]["r2"]),
        "test_r2": float(metrics["test"]["r2"]),
        "test_c_index": float(metrics["test"].get("c_index", float("nan"))),
        "test_median_ae": float(metrics["test"]["median_ae"]),
    }
    return summary


def build_summary_rows(variant_summaries: list[dict[str, Any]], baseline_metrics: dict[str, Any]) -> list[dict[str, Any]]:
    baseline_test = baseline_metrics["test"]
    rows: list[dict[str, Any]] = []
    for variant in sorted(variant_summaries, key=lambda item: item["order"]):
        row: dict[str, Any] = {
            "order": variant["order"],
            "variant_id": variant["variant_id"],
            "label": variant["label"],
            "status": variant["status"],
            "output_dir": variant.get("output_dir"),
            "duration_min": variant.get("duration_min"),
            "prediction_mode": variant["experiment"]["prediction_mode"],
            "warmstart": variant["experiment"]["warmstart"],
        }
        if "scorecard" in variant:
            score = variant["scorecard"]
            covariates = variant["covariates"]
            row.update(
                {
                    "feature_levels": json.dumps(covariates.get("selected_feature_levels")),
                    "numeric_features": len(covariates.get("numeric_columns", [])),
                    "categorical_features": len(covariates.get("categorical_columns", [])),
                    "val_mae": score["val_mae"],
                    "test_mae": score["test_mae"],
                    "val_r2": score["val_r2"],
                    "test_r2": score["test_r2"],
                    "test_c_index": score["test_c_index"],
                    "delta_vs_anchor_test_mae": score["test_mae"] - float(baseline_test["mae"]),
                    "delta_vs_anchor_test_r2": score["test_r2"] - float(baseline_test["r2"]),
                    "delta_vs_anchor_test_c_index": score["test_c_index"] - float(baseline_test["c_index"]),
                    "best_epoch": variant["training"]["best_epoch"],
                    "epochs_trained": variant["training"]["epochs_trained"],
                    "artifacts_ok": variant["artifacts_ok"],
                }
            )
        else:
            row["artifacts_ok"] = variant.get("artifacts_ok", False)
        rows.append(row)
    return rows


def write_summary_csv(rows: list[dict[str, Any]]) -> None:
    SUMMARY_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        SUMMARY_CSV_PATH.write_text("", encoding="utf-8")
        return

    fieldnames = list(rows[0].keys())
    with SUMMARY_CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def selected_variants(requested: list[str] | None) -> list[VariantSpec]:
    if not requested:
        return list(VARIANTS)
    requested_set = set(requested)
    matched = [variant for variant in VARIANTS if variant.variant_id in requested_set]
    missing = sorted(requested_set.difference(variant.variant_id for variant in matched))
    if missing:
        raise ValueError(f"Unknown variant IDs: {missing}")
    return matched


def build_manifest(
    *,
    variant_summaries: list[dict[str, Any]],
    baseline_metrics: dict[str, Any],
    artifact_paths: dict[str, str],
    report_path: str | None,
) -> dict[str, Any]:
    return {
        "study_id": STUDY_ID,
        "generated_at": datetime.now().astimezone().isoformat(),
        "study_dir": str(STUDY_DIR),
        "baseline_metrics_path": str(BASELINE_METRICS_PATH),
        "baseline_metrics": baseline_metrics,
        "artifact_paths": artifact_paths,
        "report_path": report_path,
        "variants": variant_summaries,
    }


def generate_report() -> Path:
    output_path = STUDY_DIR / "reports" / "gru_covariates_core_v1_study_report.html"
    _run_simple_command(
        [
            sys.executable,
            str(REPORT_SCRIPT.relative_to(REPO_ROOT)),
            "--study-dir",
            str(STUDY_DIR.relative_to(REPO_ROOT)),
            "--output",
            str(output_path),
        ]
    )
    return output_path


def main() -> None:
    args = parse_args()
    STUDY_DIR.mkdir(parents=True, exist_ok=True)
    baseline_metrics = load_json(BASELINE_METRICS_PATH)
    artifact_paths = ensure_covariate_artifacts(refresh=args.refresh_artifacts)

    variants = selected_variants(args.variants)
    variant_summaries: list[dict[str, Any]] = []

    if args.report_only:
        if not MANIFEST_PATH.exists():
            raise FileNotFoundError(f"Cannot rebuild report; manifest does not exist: {MANIFEST_PATH}")
        manifest = load_json(MANIFEST_PATH)
        variant_summaries = manifest.get("variants", [])
    else:
        for spec in variants:
            config = load_yaml((REPO_ROOT / spec.config_path).resolve())
            existing_run = find_latest_completed_run(config)
            if existing_run is not None and not args.rerun_existing:
                summary = summarize_variant_run(
                    spec=spec,
                    config_path=(REPO_ROOT / spec.config_path).resolve(),
                    output_dir=existing_run,
                    return_code=0,
                    duration_sec=0.0,
                    log_path=STUDY_DIR / "monitor" / f"{spec.variant_id}.log",
                    started_at="cached",
                    ended_at="cached",
                )
            else:
                summary = run_variant(spec)
            variant_summaries.append(summary)

            summary_rows = build_summary_rows(variant_summaries, baseline_metrics)
            write_summary_csv(summary_rows)
            write_json(
                MANIFEST_PATH,
                build_manifest(
                    variant_summaries=variant_summaries,
                    baseline_metrics=baseline_metrics,
                    artifact_paths=artifact_paths,
                    report_path=None,
                ),
            )

    report_path: Path | None = None
    if not args.skip_report:
        report_path = generate_report()

    write_json(
        MANIFEST_PATH,
        build_manifest(
            variant_summaries=variant_summaries,
            baseline_metrics=baseline_metrics,
            artifact_paths=artifact_paths,
            report_path=str(report_path) if report_path is not None else None,
        ),
    )
    write_summary_csv(build_summary_rows(variant_summaries, baseline_metrics))

    print(f"Study manifest: {MANIFEST_PATH}")
    print(f"Study summary: {SUMMARY_CSV_PATH}")
    if report_path is not None:
        print(f"Study report: {report_path}")


if __name__ == "__main__":
    main()
