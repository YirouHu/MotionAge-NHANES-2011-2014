"""Fixed-parameter stage-1 refit helpers for split-sensitivity MotionAge analyses."""

from __future__ import annotations

import copy
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.analysis.motionage.artifacts import write_csv, write_json, write_yaml
from src.analysis.motionage.pipeline import run_motionage_analysis_from_config
from src.analysis.motionage.source_models import _resolve_stage1_runtime_paths
from src.data.splits import load_precomputed_id_splits
from src.training.binary_analysis import write_binary_analysis_artifacts
from src.training.data_pipeline import (
    apply_data_artifacts_to_config,
    build_all_dataloaders,
    build_eval_dataloaders,
    load_and_merge,
    save_data_artifacts,
)
from src.training.evaluate import evaluate_all_splits
from src.training.initialization import initialize_model_from_config
from src.training.runtime import configure_torch_cpu_threads
from src.training.task import resolve_task_type, threshold_metric_name
from src.training.trainer import Trainer, build_model, build_optimizer_and_scheduler, get_device
from src.utils.config import load_yaml_config, save_resolved_config
from src.visualization.training_plots import plot_loss_curves

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FixedParamModelSpec:
    """Single source winner-refit config used as fixed hyperparameter source."""

    model_id: str
    source_stage1_config_path: Path
    analysis_template_path: Path
    representation_name: str = "MotionAge"
    accel_name: str = "MotionAgeAccel"


def default_gru_family_specs(repo_root: str | Path) -> list[FixedParamModelSpec]:
    """Return the fixed-parameter GRU mortality family specs."""
    root = Path(repo_root).resolve()
    template = root / "configs" / "analysis" / "motionage" / "winner_refit_binary_60m_no_clamp.yaml"
    entries = [
        (
            "gru_fitbit_only",
            "experiments/gru_mortstat_60m/scratch_tuning/formal_tuning_60m_seq_202604022318/winner_refit_trainval/config.yaml",
        ),
        (
            "gru_age_only_latefusion",
            "experiments/gru_mortstat_covariates_60m/core_v1/age_only_latefusion_scratch/formal_tuning_60m_age_only_202604032318/winner_refit_trainval/config.yaml",
        ),
        (
            "gru_age_only_residual",
            "experiments/gru_mortstat_covariates_60m/core_v1/age_only_residual_fusion_scratch/formal_tuning_60m_age_only_202604032318/winner_refit_trainval/config.yaml",
        ),
        (
            "gru_level1_latefusion",
            "experiments/gru_mortstat_covariates_60m/core_v1/level1_latefusion_scratch/formal_tuning_60m_seq_202604030148/winner_refit_trainval/config.yaml",
        ),
        (
            "gru_level1_residual",
            "experiments/gru_mortstat_covariates_60m/core_v1/level1_residual_fusion_scratch/formal_tuning_60m_seq_202604030148/winner_refit_trainval/config.yaml",
        ),
        (
            "gru_level12_latefusion",
            "experiments/gru_mortstat_covariates_60m/core_v1/level12_latefusion_scratch/formal_tuning_60m_level12_latefusion_202604051520/winner_refit_trainval/config.yaml",
        ),
        (
            "gru_level12_residual",
            "experiments/gru_mortstat_covariates_60m/core_v1/level12_residual_fusion_scratch/formal_tuning_60m_level12_residual_202604051721/winner_refit_trainval/config.yaml",
        ),
        (
            "gru_level3_latefusion",
            "experiments/gru_mortstat_covariates_60m/core_v1/level3_latefusion_scratch/formal_tuning_60m_level3_latefusion_202604052225/winner_refit_trainval/config.yaml",
        ),
        (
            "gru_level3_residual",
            "experiments/gru_mortstat_covariates_60m/core_v1/level3_residual_fusion_scratch/formal_tuning_60m_level3_residual_202604060032/winner_refit_trainval/config.yaml",
        ),
    ]
    return [
        FixedParamModelSpec(
            model_id=model_id,
            source_stage1_config_path=(root / rel_path).resolve(),
            analysis_template_path=template,
        )
        for model_id, rel_path in entries
    ]


def run_fixedparam_refit_and_motionage(
    *,
    spec: FixedParamModelSpec,
    split_dir: str | Path,
    output_root: str | Path,
    training_seed: int = 42,
    fixed_epochs_override: int | None = None,
    num_workers_override: int | None = None,
    device_override: str | None = None,
    resume_existing: bool = False,
    active_logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Refit a fixed-parameter stage-1 model on a new split, then run MotionAge."""
    active_logger = active_logger or logger
    split_dir = Path(split_dir).resolve()
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    stage1_refit_dir = output_root / "stage1_refit"
    motionage_dir = output_root / "motionage_no_clamp"

    if resume_existing:
        existing_summary = _load_completed_two_stage_output(output_root)
        if existing_summary is not None:
            active_logger.info("Reusing completed two-stage output from %s", output_root)
            return {
                "spec": spec,
                "split_dir": split_dir,
                "output_root": output_root,
                "stage1_refit": None,
                "motionage": None,
                "summary": existing_summary,
                "resumed": True,
                "skipped_existing_two_stage": True,
            }

    refit_result = run_fixedparam_stage1_refit(
        source_stage1_config_path=spec.source_stage1_config_path,
        split_dir=split_dir,
        output_dir=stage1_refit_dir,
        training_seed=training_seed,
        fixed_epochs_override=fixed_epochs_override,
        num_workers_override=num_workers_override,
        device_override=device_override,
        resume_existing=resume_existing,
        active_logger=active_logger,
    )
    analysis_config = build_fixedparam_motionage_config(
        spec=spec,
        stage1_refit_config_path=stage1_refit_dir / "config.yaml",
        stage1_checkpoint_path=stage1_refit_dir / "checkpoints" / "best_model.pt",
        output_dir=motionage_dir,
        split_dir=split_dir,
    )
    analysis_config_path = output_root / "motionage_analysis.yaml"
    write_yaml(analysis_config_path, analysis_config)
    motionage_result = run_motionage_analysis_from_config(analysis_config_path)
    official_feature_set = str(analysis_config["analysis"].get("official_feature_set", "motionage_accel"))

    summary_row = _build_summary_row(
        spec=spec,
        split_dir=split_dir,
        training_seed=training_seed,
        refit_result=refit_result,
        motionage_output_dir=motionage_dir,
        motionage_metrics=motionage_result["metrics_df"],
        official_feature_set=official_feature_set,
    )
    write_csv(output_root / "summary.csv", pd.DataFrame([summary_row]))
    write_json(output_root / "summary.json", summary_row)
    return {
        "spec": spec,
        "split_dir": split_dir,
        "output_root": output_root,
        "stage1_refit": refit_result,
        "motionage": motionage_result,
        "summary": summary_row,
    }


def run_fixedparam_stage1_refit(
    *,
    source_stage1_config_path: str | Path,
    split_dir: str | Path,
    output_dir: str | Path,
    training_seed: int = 42,
    fixed_epochs_override: int | None = None,
    num_workers_override: int | None = None,
    device_override: str | None = None,
    resume_existing: bool = False,
    active_logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Refit a saved winner-refit config on a different precomputed split."""
    active_logger = active_logger or logger
    source_stage1_config_path = Path(source_stage1_config_path).resolve()
    split_dir = Path(split_dir).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if resume_existing:
        existing_result = _load_completed_stage1_refit(output_dir)
        if existing_result is not None:
            active_logger.info("Reusing completed fixed-parameter stage1 refit from %s", output_dir)
            return existing_result

    source_config = load_yaml_config(source_stage1_config_path)
    source_config = _resolve_stage1_runtime_paths(source_config, config_path=source_stage1_config_path)
    task_type = resolve_task_type(source_config)
    if task_type != "binary_classification":
        raise ValueError("Fixed-parameter refit currently supports only binary classification source models.")

    fixed_epochs = int(
        fixed_epochs_override
        if fixed_epochs_override is not None
        else source_config.get("refit", {}).get("fixed_epochs", 18)
    )
    if fixed_epochs < 1:
        raise ValueError(f"fixed_epochs must be >= 1, got {fixed_epochs}.")

    refit_config = copy.deepcopy(source_config)
    refit_config.setdefault("split", {})
    refit_config["split"]["mode"] = "precomputed"
    refit_config["split"]["precomputed_dir"] = str(split_dir)
    refit_config["split"]["random_seed"] = int(training_seed)
    if device_override is not None:
        refit_config["device"] = str(device_override)
    if num_workers_override is not None:
        refit_config.setdefault("training", {})
        refit_config["training"]["num_workers"] = int(num_workers_override)

    exp_cfg = dict(refit_config.get("experiment", {}))
    exp_cfg["name"] = f"{exp_cfg.get('name', 'experiment')}_{split_dir.name}_fixedparam_refit_trainval"
    exp_cfg["output_dir"] = str(output_dir.parent)
    refit_config["experiment"] = exp_cfg

    configure_torch_cpu_threads(refit_config, active_logger, allow_interop_runtime_error=True)
    torch.manual_seed(int(training_seed))
    np.random.seed(int(training_seed))
    device = get_device(refit_config)
    active_logger.info("Fixed-parameter refit | source=%s", source_stage1_config_path)
    active_logger.info("Fixed-parameter refit | split=%s", split_dir)
    active_logger.info("Fixed-parameter refit | output=%s", output_dir)
    active_logger.info(
        "Fixed-parameter refit | seed=%d fixed_epochs=%d device=%s",
        training_seed,
        fixed_epochs,
        device,
    )

    df = load_and_merge(refit_config)
    original_splits = _load_refit_split_ids(split_dir, str(refit_config["data"]["id_column"]))
    if "val" in original_splits:
        refit_id_splits = _build_trainval_refit_splits(original_splits)
        combine_train_val = True
        fit_mode = "train_plus_val_fixed_epochs_fixedparams"
    else:
        refit_id_splits = {
            "train": np.sort(np.unique(np.asarray(original_splits["train"]))),
            "test": np.sort(np.unique(np.asarray(original_splits["test"]))),
        }
        combine_train_val = False
        fit_mode = "train_only_fixed_epochs_fixedparams"
    refit_config["refit"] = {
        "enabled": True,
        "fit_mode": fit_mode,
        "fixed_epochs": fixed_epochs,
        "source_stage1_config_path": str(source_stage1_config_path),
        "source_split_precomputed_dir": str(source_config.get("split", {}).get("precomputed_dir", "")),
        "target_split_precomputed_dir": str(split_dir),
        "combine_train_val": combine_train_val,
        "training_seed": int(training_seed),
    }

    refit_data = build_all_dataloaders(
        df,
        refit_id_splits,
        refit_config,
        device_is_cuda=device.type == "cuda",
    )
    hydrated_config = apply_data_artifacts_to_config(refit_config, refit_data.get("artifacts", {}))
    hydrated_config["experiment"] = dict(hydrated_config.get("experiment", {}))
    hydrated_config["experiment"]["name"] = exp_cfg["name"]
    hydrated_config["refit"] = dict(refit_config["refit"])
    save_resolved_config(hydrated_config, output_dir / "config.yaml")
    for path in save_data_artifacts(refit_data.get("artifacts", {}), output_dir):
        active_logger.info("Saved fixed-parameter refit data artifact: %s", path)

    model = build_model(hydrated_config).to(device)
    init_summary = initialize_model_from_config(model, hydrated_config, device)
    if init_summary.applied:
        active_logger.info(
            "Applied model initialization from %s | loaded tensors=%d | loaded params=%d",
            init_summary.checkpoint_path,
            init_summary.loaded_tensor_count,
            init_summary.loaded_param_count,
        )

    optimizer, scheduler = build_optimizer_and_scheduler(model, hydrated_config)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        config=hydrated_config,
        output_dir=output_dir,
    )
    refit_summary = trainer.fit(
        refit_data["loaders"]["train"],
        None,
        fixed_epochs=fixed_epochs,
        resume_from_checkpoint=resume_existing,
    )
    plot_loss_curves(trainer.training_log, output_dir / "plots")

    eval_loaders = build_eval_dataloaders(
        refit_data["arrays"],
        hydrated_config,
        device_is_cuda=device.type == "cuda",
    )
    metrics = evaluate_all_splits(
        model,
        eval_loaders,
        refit_data["arrays"],
        device,
        task_type=task_type,
        threshold_metric=threshold_metric_name(hydrated_config),
    )

    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / "final_metrics_eval_only.json"
    write_json(metrics_path, metrics)
    write_json(metrics_dir / "final_metrics.json", metrics)

    binary_artifact_paths = write_binary_analysis_artifacts(
        model=model,
        loaders=eval_loaders,
        arrays=refit_data["arrays"],
        device=device,
        metrics_dir=metrics_dir,
        probability_meta={
            "analysis_scope": "fixedparam_refit_trainval",
            "source_stage1_config_path": str(source_stage1_config_path),
            "target_split_precomputed_dir": str(split_dir),
        },
        threshold_context={
            "analysis_scope": "fixedparam_refit_trainval",
            "threshold_policy": "default_0.5_without_validation",
        },
        export_participant_predictions=True,
        participant_id_column=str(hydrated_config["data"]["id_column"]),
    )

    manifest = {
        "analysis_scope": "fixedparam_refit_trainval",
        "source_stage1_config_path": str(source_stage1_config_path),
        "source_split_precomputed_dir": str(source_config.get("split", {}).get("precomputed_dir", "")),
        "target_split_precomputed_dir": str(split_dir),
        "training_seed": int(training_seed),
        "fixed_epochs": fixed_epochs,
        "device": device.type,
        "fit_mode": fit_mode,
        "combine_train_val": combine_train_val,
        "split_counts": {
            "original_train_participants": int(len(original_splits["train"])),
            "original_val_participants": int(len(original_splits.get("val", np.asarray([])))),
            "refit_train_plus_val_participants": int(len(refit_id_splits["train"])),
            "test_participants": int(len(refit_id_splits["test"])),
        },
        "refit_summary": refit_summary,
        "metrics_path": str(metrics_path),
        "binary_probability_metrics_path": str(binary_artifact_paths.get("binary_probability_metrics", "")),
        "binary_threshold_analysis_path": str(binary_artifact_paths.get("binary_threshold_analysis", "")),
        "participant_predictions_path": str(binary_artifact_paths.get("participant_predictions", "")),
    }
    write_json(output_dir / "run_manifest.json", manifest)
    return {
        "refit_dir": output_dir,
        "config_path": output_dir / "config.yaml",
        "checkpoint_path": output_dir / "checkpoints" / "best_model.pt",
        "manifest": manifest,
        "metrics": metrics,
    }


def _load_completed_two_stage_output(output_root: Path) -> dict[str, Any] | None:
    summary_path = output_root / "summary.json"
    summary_csv_path = output_root / "summary.csv"
    if not summary_path.exists() or not summary_csv_path.exists():
        return None
    return json.loads(summary_path.read_text(encoding="utf-8"))


def _load_completed_stage1_refit(output_dir: Path) -> dict[str, Any] | None:
    manifest_path = output_dir / "run_manifest.json"
    config_path = output_dir / "config.yaml"
    checkpoint_path = output_dir / "checkpoints" / "best_model.pt"
    metrics_path = output_dir / "metrics" / "final_metrics_eval_only.json"
    required_paths = [manifest_path, config_path, checkpoint_path, metrics_path]
    if not all(path.exists() for path in required_paths):
        return None

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return {
        "refit_dir": output_dir,
        "config_path": config_path,
        "checkpoint_path": checkpoint_path,
        "manifest": manifest,
        "metrics": metrics,
        "resumed": True,
        "skipped_existing_stage1": True,
    }


def build_fixedparam_motionage_config(
    *,
    spec: FixedParamModelSpec,
    stage1_refit_config_path: str | Path,
    stage1_checkpoint_path: str | Path,
    output_dir: str | Path,
    split_dir: str | Path,
) -> dict[str, Any]:
    """Specialize a generic MotionAge template for a new fixed-parameter refit."""
    template = load_yaml_config(spec.analysis_template_path)
    resolved = copy.deepcopy(template)
    split_dir = Path(split_dir).resolve()
    resolved.setdefault("analysis", {})
    resolved["analysis"]["name"] = f"{spec.model_id}_{split_dir.name}_motionage"
    resolved["analysis"]["output_dir"] = str(Path(output_dir).resolve())
    resolved["analysis"]["representation_name"] = spec.representation_name
    resolved["analysis"]["accel_name"] = spec.accel_name
    resolved.setdefault("source_model", {})
    resolved["source_model"]["stage1_config_path"] = str(Path(stage1_refit_config_path).resolve())
    resolved["source_model"]["checkpoint_path"] = str(Path(stage1_checkpoint_path).resolve())
    return resolved


def build_gru_batch_summary(rows: list[dict[str, Any]], *, output_dir: str | Path) -> Path:
    """Write a compact summary table for a GRU split-sensitivity batch run."""
    output_dir = Path(output_dir).resolve()
    frame = pd.DataFrame(rows)
    if not frame.empty:
        sort_columns = [column for column in ("ageaccel_test_auroc", "stage1_test_auroc") if column in frame.columns]
        if sort_columns:
            frame = frame.sort_values(sort_columns, ascending=False).reset_index(drop=True)
    path = output_dir / "batch_summary.csv"
    write_csv(path, frame)
    return path


def _build_trainval_refit_splits(id_splits: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    if "train" not in id_splits or "val" not in id_splits or "test" not in id_splits:
        raise KeyError("train+val refit requires train, val, and test participant splits.")
    train_val_ids = np.sort(np.unique(np.concatenate([id_splits["train"], id_splits["val"]])))
    return {
        "train": train_val_ids,
        "test": np.sort(np.unique(np.asarray(id_splits["test"]))),
    }


def _load_refit_split_ids(split_dir: Path, id_column: str) -> dict[str, np.ndarray]:
    train_csv = split_dir / "train_ids.csv"
    test_csv = split_dir / "test_ids.csv"
    val_csv = split_dir / "val_ids.csv"

    if train_csv.exists() and test_csv.exists() and not val_csv.exists():
        return {
            "train": pd.read_csv(train_csv)[id_column].to_numpy(),
            "test": pd.read_csv(test_csv)[id_column].to_numpy(),
        }
    return load_precomputed_id_splits(split_dir, id_column=id_column)


def _build_summary_row(
    *,
    spec: FixedParamModelSpec,
    split_dir: Path,
    training_seed: int,
    refit_result: dict[str, Any],
    motionage_output_dir: Path,
    motionage_metrics: pd.DataFrame,
    official_feature_set: str,
) -> dict[str, Any]:
    metrics_lookup = {str(row["feature_set"]): row for row in motionage_metrics.to_dict(orient="records")}
    official = metrics_lookup.get(official_feature_set, {})
    motionage_raw = metrics_lookup.get("motionage_raw", {})
    motionage_accel = metrics_lookup.get("motionage_accel", {})
    chrono = metrics_lookup.get("chronological_age_baseline", {})
    stage1_prob = metrics_lookup.get("stage1_probability", {})
    return {
        "model_id": spec.model_id,
        "fold": split_dir.name,
        "training_seed": int(training_seed),
        "fixed_epochs": int(refit_result["manifest"]["fixed_epochs"]),
        "official_feature_set": official_feature_set,
        "official_test_auroc": float(official.get("test_auroc", float("nan"))),
        "official_test_auprc": float(official.get("test_auprc", float("nan"))),
        "official_test_logloss": float(official.get("test_logloss", float("nan"))),
        "official_test_brier": float(official.get("test_brier", float("nan"))),
        "stage1_metrics_path": str(refit_result["manifest"]["metrics_path"]),
        "stage1_participant_predictions_path": str(refit_result["manifest"]["participant_predictions_path"]),
        "stage2_metrics_path": str(motionage_output_dir / "secondary_models" / "secondary_metrics.csv"),
        "stage2_participant_predictions_path": str(
            motionage_output_dir / "secondary_models" / "participant_predictions.csv"
        ),
        "chrono_test_auroc": float(chrono.get("test_auroc", float("nan"))),
        "motionage_raw_test_auroc": float(motionage_raw.get("test_auroc", float("nan"))),
        "motionage_accel_test_auroc": float(motionage_accel.get("test_auroc", float("nan"))),
        "stage1_probability_test_auroc": float(stage1_prob.get("test_auroc", float("nan"))),
        "stage1_test_auroc": float(refit_result["metrics"].get("test", {}).get("auroc", float("nan"))),
    }
