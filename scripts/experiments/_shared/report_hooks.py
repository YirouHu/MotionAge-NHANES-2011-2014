"""Helpers for auto-generating experiment/tuning HTML reports."""

from __future__ import annotations

import logging
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class ReportSpec:
    script_relative_path: str
    output_filename: str
    label: str
    extra_args: tuple[str, ...] = ()


def _normalized_text(value: Any) -> str:
    if isinstance(value, dict) and "default" in value:
        value = value.get("default")
    return str(value or "").strip().lower()


def _project_relative_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path.resolve())


def _run_report_command(
    *,
    command: list[str],
    logger: logging.Logger,
    label: str,
    output_path: Path,
) -> Path | None:
    logger.info("Generating %s: %s", label, " ".join(command))
    try:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    except subprocess.CalledProcessError as exc:
        logger.warning("Failed to generate %s (exit=%s).", label, exc.returncode)
        return None
    if output_path.exists():
        logger.info("Generated %s at %s", label, output_path)
        return output_path
    logger.warning("%s completed without producing expected output: %s", label, output_path)
    return None


def infer_tuning_report_spec(config: dict[str, Any]) -> ReportSpec | None:
    experiment_cfg = config.get("experiment", {})
    model_cfg = config.get("model", {})
    model_type = _normalized_text(model_cfg.get("type"))
    output_dir = _normalized_text(experiment_cfg.get("output_dir"))
    prediction_mode = _normalized_text(model_cfg.get("prediction_mode"))

    if model_type == "gru_binary" and "gru_mortstat" in output_dir and "scratch_tuning" in output_dir:
        return ReportSpec(
            script_relative_path="scripts/reports/experiments/gru_mortstat_tuning_report.py",
            output_filename="gru_mortstat_scratch_tuning_summary.html",
            label="GRU mortstat tuning report",
        )

    if model_type == "transformer_binary" and "transformer_mortstat_60m" in output_dir and "scratch_tuning" in output_dir:
        return ReportSpec(
            script_relative_path="scripts/reports/experiments/transformer_mortstat_tuning_report.py",
            output_filename="transformer_mortstat_60m_scratch_tuning_summary.html",
            label="Transformer mortstat tuning report",
        )

    if model_type == "gru_covariates_binary" and "gru_mortstat_covariates" in output_dir:
        if prediction_mode == "late_fusion":
            return ReportSpec(
                script_relative_path="scripts/reports/experiments/gru_mortstat_covariates_latefusion_report.py",
                output_filename="gru_mortstat_covariates_60m_latefusion_summary.html",
                label="GRU mortstat covariates late-fusion report",
                extra_args=("--prediction-mode", "late_fusion"),
            )
        if prediction_mode == "residual":
            return ReportSpec(
                script_relative_path="scripts/reports/experiments/gru_mortstat_covariates_latefusion_report.py",
                output_filename="gru_mortstat_covariates_60m_residual_summary.html",
                label="GRU mortstat covariates residual-fusion report",
                extra_args=("--prediction-mode", "residual"),
            )

    if model_type == "transformer_covariates_binary" and "transformer_mortstat_covariates_60m" in output_dir:
        family = "level1"
        if "age_only" in output_dir:
            family = "age_only"
        elif "level123" in output_dir:
            family = "level123"
        elif "level12" in output_dir:
            family = "level12"
        if prediction_mode == "late_fusion":
            return ReportSpec(
                script_relative_path="scripts/reports/experiments/transformer_mortstat_covariates_report.py",
                output_filename=f"transformer_mortstat_covariates_60m_{family}_late_fusion_summary.html",
                label="Transformer mortstat covariates late-fusion report",
            )
        if prediction_mode == "residual":
            return ReportSpec(
                script_relative_path="scripts/reports/experiments/transformer_mortstat_covariates_report.py",
                output_filename=f"transformer_mortstat_covariates_60m_{family}_residual_summary.html",
                label="Transformer mortstat covariates residual-fusion report",
            )

    if model_type == "gru" and "experiments/gru_age" in output_dir:
        return ReportSpec(
            script_relative_path="scripts/reports/experiments/gru_tuning_best_trial_report.py",
            output_filename="gru_tuning_best_trial_experiment_notes.html",
            label="GRU tuning report",
        )

    if model_type == "lstm" and "experiments/lstm_age" in output_dir:
        return ReportSpec(
            script_relative_path="scripts/reports/experiments/lstm_tuning_best_trial_report.py",
            output_filename="lstm_tuning_best_trial_experiment_notes.html",
            label="LSTM tuning report",
        )

    return None


def generate_tuning_report_if_supported(
    config: dict[str, Any],
    tuning_dir: Path,
    logger: logging.Logger,
) -> Path | None:
    spec = infer_tuning_report_spec(config)
    if spec is None:
        return None

    output_path = tuning_dir / "reports" / spec.output_filename
    command = [
        sys.executable,
        spec.script_relative_path,
        *spec.extra_args,
        "--tuning-dir",
        _project_relative_path(tuning_dir),
        "--output",
        str(output_path),
    ]
    return _run_report_command(
        command=command,
        logger=logger,
        label=spec.label,
        output_path=output_path,
    )


def infer_run_report_spec(config: dict[str, Any]) -> ReportSpec | None:
    experiment_cfg = config.get("experiment", {})
    model_cfg = config.get("model", {})
    model_type = _normalized_text(model_cfg.get("type"))
    output_dir = _normalized_text(experiment_cfg.get("output_dir"))

    if model_type == "gru_covariates" and "experiments/gru_covariates" in output_dir:
        return ReportSpec(
            script_relative_path="scripts/reports/experiments/gru_covariates_run_report.py",
            output_filename="gru_covariates_run_experiment_notes.html",
            label="GRU covariates single-run report",
        )

    return None


def generate_run_report_if_supported(
    config: dict[str, Any],
    run_dir: Path,
    logger: logging.Logger,
) -> Path | None:
    spec = infer_run_report_spec(config)
    if spec is None:
        return None

    output_path = run_dir / "reports" / spec.output_filename
    command = [
        sys.executable,
        spec.script_relative_path,
        "--run-dir",
        _project_relative_path(run_dir),
        "--output",
        str(output_path),
    ]
    return _run_report_command(
        command=command,
        logger=logger,
        label=spec.label,
        output_path=output_path,
    )
