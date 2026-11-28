"""Shared winner-refit utilities used by tuning and standalone refit entrypoints."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.training.binary_analysis import write_binary_analysis_artifacts
from src.training.data_pipeline import (
    apply_data_artifacts_to_config,
    build_all_dataloaders,
    build_eval_dataloaders,
    load_and_merge,
    save_data_artifacts,
    split_ids,
)
from src.training.evaluate import evaluate_all_splits
from src.training.initialization import initialize_model_from_config
from src.training.runtime import configure_torch_cpu_threads
from src.training.task import resolve_task_type, selection_metric_name, threshold_metric_name
from src.training.trainer import Trainer, build_model, build_optimizer_and_scheduler, get_device
from src.utils.config import load_yaml_config, save_resolved_config
from src.visualization.training_plots import plot_loss_curves

logger = logging.getLogger(__name__)


def _extract_state_dict(raw: object) -> dict[str, torch.Tensor]:
    if isinstance(raw, dict) and "model_state_dict" in raw:
        state = raw["model_state_dict"]
        if not isinstance(state, dict):
            raise TypeError("checkpoint['model_state_dict'] is not a dict")
        return state
    if isinstance(raw, dict):
        return raw
    raise TypeError(f"Unsupported checkpoint payload type: {type(raw)}")


def _resolve_final_refit_config(
    raw_config: dict[str, Any],
    *,
    require_enabled: bool = True,
) -> dict[str, Any]:
    refit_cfg = raw_config.get("final_refit")
    if not isinstance(refit_cfg, dict):
        if require_enabled:
            raise ValueError(
                "Config must define top-level final_refit.enabled=true for the standalone final refit step."
            )
        return {"enabled": False, "run_after_tuning": False}

    enabled = bool(refit_cfg.get("enabled", False))
    if require_enabled and not enabled:
        raise ValueError(
            "Config must define top-level final_refit.enabled=true for the standalone final refit step."
        )
    if not enabled:
        return {"enabled": False, "run_after_tuning": False}

    epochs = int(refit_cfg.get("epochs", 18))
    if epochs < 1:
        raise ValueError(f"final_refit.epochs must be >= 1, got {epochs}.")

    return {
        "enabled": True,
        "run_after_tuning": bool(refit_cfg.get("run_after_tuning", True)),
        "epochs": epochs,
        "output_subdir": str(refit_cfg.get("output_subdir", "winner_refit_trainval")),
        "combine_train_val": bool(refit_cfg.get("combine_train_val", True)),
        "use_winner_threshold": bool(refit_cfg.get("use_winner_threshold", True)),
    }


def _resolve_winner_trial(tuning_dir: Path, explicit_trial: int | None) -> int:
    if explicit_trial is not None:
        return int(explicit_trial)

    binary_summary_path = tuning_dir / "binary_model_selection_summary.json"
    if binary_summary_path.exists():
        payload = json.loads(binary_summary_path.read_text(encoding="utf-8"))
        if "analysis_trial" in payload:
            return int(payload["analysis_trial"])

    topk_path = tuning_dir / "topk_eval_summary.json"
    if topk_path.exists():
        rows = json.loads(topk_path.read_text(encoding="utf-8"))
        if rows:
            ranked = sorted(rows, key=lambda row: int(row.get("rank", 999999)))
            return int(ranked[0]["trial"])

    summary_path = tuning_dir / "tuning_summary.json"
    if summary_path.exists():
        rows = json.loads(summary_path.read_text(encoding="utf-8"))
        if rows:
            best = max(rows, key=lambda row: float(row.get("objective_value", float("-inf"))))
            return int(best["trial"])

    raise FileNotFoundError(
        "Could not infer a winner trial. Provide --trial explicitly or ensure the tuning run contains "
        "binary_model_selection_summary.json, topk_eval_summary.json, or tuning_summary.json."
    )


def _build_trainval_refit_splits(id_splits: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    if "train" not in id_splits or "val" not in id_splits or "test" not in id_splits:
        raise KeyError("train+val refit requires train, val, and test participant splits.")

    train_val_ids = np.sort(np.unique(np.concatenate([id_splits["train"], id_splits["val"]])))
    return {
        "train": train_val_ids,
        "test": np.sort(np.unique(np.asarray(id_splits["test"]))),
    }


def _load_or_recover_winner_metrics(
    *,
    tuning_dir: Path,
    winner_trial: int,
    winner_config: dict[str, Any],
    df: Any,
    id_splits: dict[str, np.ndarray],
    device: torch.device,
    active_logger: logging.Logger,
) -> dict[str, Any]:
    winner_trial_dir = tuning_dir / f"trial_{winner_trial}"
    metrics_dir = winner_trial_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / "final_metrics_eval_only.json"
    if metrics_path.exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    ckpt_path = winner_trial_dir / "checkpoints" / "best_model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Winner checkpoint not found: {ckpt_path}")

    active_logger.info(
        "Winner metrics missing for trial %d; evaluating winner checkpoint to recover validation threshold.",
        winner_trial,
    )
    data = build_all_dataloaders(df, id_splits, winner_config, device_is_cuda=device.type == "cuda")
    arrays = data["arrays"]
    eval_loaders = build_eval_dataloaders(arrays, winner_config, device_is_cuda=device.type == "cuda")

    model = build_model(winner_config).to(device)
    raw_ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(_extract_state_dict(raw_ckpt), strict=True)

    metrics = evaluate_all_splits(
        model,
        eval_loaders,
        arrays,
        device,
        task_type=resolve_task_type(winner_config),
        threshold_metric=threshold_metric_name(winner_config),
    )
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    if resolve_task_type(winner_config) == "binary_classification":
        write_binary_analysis_artifacts(
            model=model,
            loaders=eval_loaders,
            arrays=arrays,
            device=device,
            metrics_dir=metrics_dir,
            probability_meta={
                "analysis_scope": "winner_threshold_recovery",
                "trial": winner_trial,
                "selection_metric": selection_metric_name(winner_config),
                "original_threshold_metric": threshold_metric_name(winner_config),
            },
            threshold_context={
                "analysis_scope": "winner_threshold_recovery",
                "trial": winner_trial,
                "official_checkpoint_selection_metric": selection_metric_name(winner_config),
                "original_threshold_metric_in_run": threshold_metric_name(winner_config),
            },
        )
    return metrics


def run_winner_refit(
    *,
    raw_config: dict[str, Any],
    config_path: Path | None,
    tuning_dir: Path,
    explicit_trial: int | None = None,
    epochs: int | None = None,
    output_subdir: str | None = None,
    active_logger: logging.Logger | None = None,
) -> dict[str, Any]:
    active_logger = active_logger or logger
    if not tuning_dir.exists():
        raise FileNotFoundError(f"Tuning dir does not exist: {tuning_dir}")

    final_refit_cfg = _resolve_final_refit_config(raw_config, require_enabled=True)
    if epochs is not None:
        final_refit_cfg["epochs"] = int(epochs)
    if output_subdir is not None:
        final_refit_cfg["output_subdir"] = str(output_subdir)
    if int(final_refit_cfg["epochs"]) < 1:
        raise ValueError(f"final refit epochs must be >= 1, got {final_refit_cfg['epochs']}.")

    winner_trial = _resolve_winner_trial(tuning_dir, explicit_trial)
    winner_trial_dir = tuning_dir / f"trial_{winner_trial}"
    winner_cfg_path = winner_trial_dir / "config.yaml"
    if not winner_cfg_path.exists():
        raise FileNotFoundError(f"Winner config not found: {winner_cfg_path}")

    winner_config = load_yaml_config(winner_cfg_path)
    task_type = resolve_task_type(winner_config)
    device = get_device(winner_config)
    configure_torch_cpu_threads(
        winner_config,
        active_logger,
        allow_interop_runtime_error=True,
    )
    torch.manual_seed(int(winner_config["split"]["random_seed"]))
    np.random.seed(int(winner_config["split"]["random_seed"]))

    active_logger.info("Tuning dir: %s", tuning_dir)
    active_logger.info("Winner trial: %d", winner_trial)
    active_logger.info("Refit epochs: %d", int(final_refit_cfg["epochs"]))
    active_logger.info("Device: %s", device)

    df = load_and_merge(winner_config)
    id_splits = split_ids(df, winner_config)
    winner_metrics = _load_or_recover_winner_metrics(
        tuning_dir=tuning_dir,
        winner_trial=winner_trial,
        winner_config=winner_config,
        df=df,
        id_splits=id_splits,
        device=device,
        active_logger=active_logger,
    )

    selected_threshold = None
    selected_threshold_score = None
    threshold_selection_source = None
    if task_type == "binary_classification" and bool(final_refit_cfg.get("use_winner_threshold", True)):
        winner_meta = winner_metrics.get("meta", {})
        raw_threshold = winner_meta.get("selected_threshold")
        if raw_threshold is not None:
            selected_threshold = float(raw_threshold)
            raw_score = winner_meta.get("selected_threshold_score")
            selected_threshold_score = float(raw_score) if raw_score is not None else None
            threshold_selection_source = "winner_validation_selected_threshold"
        else:
            active_logger.warning(
                "Winner metrics do not include selected_threshold; refit evaluation will fall back to the default threshold policy."
            )

    if bool(final_refit_cfg.get("combine_train_val", True)):
        refit_id_splits = _build_trainval_refit_splits(id_splits)
    else:
        refit_id_splits = {
            "train": np.sort(np.unique(np.asarray(id_splits["train"]))),
            "test": np.sort(np.unique(np.asarray(id_splits["test"]))),
        }

    refit_dir = tuning_dir / str(final_refit_cfg["output_subdir"])
    refit_dir.mkdir(parents=True, exist_ok=True)

    refit_data = build_all_dataloaders(
        df,
        refit_id_splits,
        winner_config,
        device_is_cuda=device.type == "cuda",
    )
    refit_config = apply_data_artifacts_to_config(winner_config, refit_data.get("artifacts", {}))
    refit_experiment_cfg = dict(refit_config.get("experiment", {}))
    refit_experiment_cfg["name"] = f"{refit_experiment_cfg.get('name', 'experiment')}_winner_refit_trainval"
    refit_config["experiment"] = refit_experiment_cfg
    refit_config["refit"] = {
        "enabled": True,
        "fit_mode": "train_plus_val_fixed_epochs",
        "fixed_epochs": int(final_refit_cfg["epochs"]),
        "source_tuning_dir": str(tuning_dir),
        "source_trial": winner_trial,
        "combine_train_val": bool(final_refit_cfg.get("combine_train_val", True)),
        "source_config_path": str(config_path) if config_path is not None else None,
    }
    save_resolved_config(refit_config, refit_dir / "config.yaml")
    for path in save_data_artifacts(refit_data.get("artifacts", {}), refit_dir):
        active_logger.info("Winner refit saved data artifact: %s", path)

    refit_model = build_model(refit_config).to(device)
    init_summary = initialize_model_from_config(refit_model, refit_config, device)
    if init_summary.applied:
        active_logger.info(
            (
                "Refit init from %s | loaded tensors=%d/%d source, target_tensors=%d, "
                "untouched_target=%d | loaded params=%d | skipped missing=%d | skipped shape=%d"
            ),
            init_summary.checkpoint_path,
            init_summary.loaded_tensor_count,
            init_summary.source_tensor_count,
            init_summary.target_tensor_count,
            init_summary.untouched_target_count,
            init_summary.loaded_param_count,
            init_summary.skipped_missing_count,
            init_summary.skipped_shape_count,
        )

    optimizer, scheduler = build_optimizer_and_scheduler(refit_model, refit_config)
    trainer = Trainer(
        model=refit_model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        config=refit_config,
        output_dir=refit_dir,
    )
    refit_summary = trainer.fit(
        refit_data["loaders"]["train"],
        None,
        fixed_epochs=int(final_refit_cfg["epochs"]),
    )
    active_logger.info("Winner refit complete: %s", refit_summary)
    plot_loss_curves(trainer.training_log, refit_dir / "plots")
    active_logger.info("Saved winner refit training loss curves to %s/plots/", refit_dir)

    refit_eval_loaders = build_eval_dataloaders(
        refit_data["arrays"],
        refit_config,
        device_is_cuda=device.type == "cuda",
    )
    refit_metrics = evaluate_all_splits(
        refit_model,
        refit_eval_loaders,
        refit_data["arrays"],
        device,
        task_type=task_type,
        threshold_metric=threshold_metric_name(refit_config),
        selected_threshold=selected_threshold,
        selected_threshold_score=selected_threshold_score,
        threshold_selection_source=threshold_selection_source,
    )

    metrics_dir = refit_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / "final_metrics_eval_only.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(refit_metrics, handle, indent=2)
    with (metrics_dir / "final_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(refit_metrics, handle, indent=2)

    binary_artifact_paths: dict[str, Path] = {}
    if task_type == "binary_classification":
        binary_artifact_paths = write_binary_analysis_artifacts(
            model=refit_model,
            loaders=refit_eval_loaders,
            arrays=refit_data["arrays"],
            device=device,
            metrics_dir=metrics_dir,
            probability_meta={
                "analysis_scope": "winner_refit_trainval",
                "source_trial": winner_trial,
                "selection_metric": selection_metric_name(refit_config),
                "original_threshold_metric": threshold_metric_name(refit_config),
            },
            threshold_context={
                "analysis_scope": "winner_refit_trainval",
                "source_trial": winner_trial,
                "threshold_source_trial_metrics": str(winner_trial_dir / "metrics" / "final_metrics_eval_only.json"),
                "original_threshold_metric_in_run": threshold_metric_name(refit_config),
            },
            selected_threshold=selected_threshold,
            selected_threshold_metric=threshold_metric_name(refit_config) if selected_threshold is not None else None,
            selected_threshold_score=selected_threshold_score,
            threshold_selection_source=threshold_selection_source,
        )

    manifest = {
        "analysis_scope": "winner_refit_trainval",
        "source_tuning_dir": str(tuning_dir),
        "source_trial": winner_trial,
        "source_trial_dir": str(winner_trial_dir),
        "source_trial_metrics_path": str(winner_trial_dir / "metrics" / "final_metrics_eval_only.json"),
        "fixed_epochs": int(final_refit_cfg["epochs"]),
        "fit_mode": "train_plus_val_fixed_epochs",
        "combine_train_val": bool(final_refit_cfg.get("combine_train_val", True)),
        "source_config_path": str(config_path) if config_path is not None else None,
        "selection_metric": selection_metric_name(refit_config),
        "threshold_metric": threshold_metric_name(refit_config) if task_type == "binary_classification" else None,
        "selected_threshold": selected_threshold,
        "selected_threshold_score": selected_threshold_score,
        "threshold_selection_source": threshold_selection_source,
        "split_counts": {
            "original_train_participants": int(len(id_splits["train"])),
            "original_val_participants": int(len(id_splits["val"])),
            "refit_train_plus_val_participants": int(len(refit_id_splits["train"])),
            "test_participants": int(len(refit_id_splits["test"])),
        },
        "refit_summary": refit_summary,
        "metrics_path": str(metrics_path),
        "binary_probability_metrics_path": str(binary_artifact_paths.get("binary_probability_metrics", "")),
        "binary_threshold_analysis_path": str(binary_artifact_paths.get("binary_threshold_analysis", "")),
    }
    with (refit_dir / "run_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    with (tuning_dir / "winner_refit_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    active_logger.info("Winner refit artifacts saved to %s", refit_dir)
    return {
        "manifest": manifest,
        "refit_dir": refit_dir,
        "metrics_path": metrics_path,
        "winner_trial": winner_trial,
        "refit_config": refit_config,
    }
