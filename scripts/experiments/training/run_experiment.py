"""Single training run — config-driven."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.data_pipeline import (
    apply_data_artifacts_to_config,
    build_all_dataloaders,
    build_eval_dataloaders,
    load_and_merge,
    save_data_artifacts,
    split_ids,
)
from src.training.binary_analysis import write_binary_analysis_artifacts
from src.training.evaluate import evaluate_all_splits, predict
from src.training.initialization import initialize_model_from_config
from src.training.runtime import configure_torch_cpu_threads
from src.training.task import resolve_task_type, selection_metric_name, threshold_metric_name
from src.training.trainer import (
    Trainer,
    build_model,
    build_optimizer_and_scheduler,
    get_device,
)
from src.utils.config import (
    apply_overrides,
    load_yaml_config,
    resolve_config,
    save_resolved_config,
)
from scripts.experiments._shared.report_hooks import generate_run_report_if_supported

logger = logging.getLogger(__name__)


def _validate_checkpoint_requirements(config: dict) -> None:
    experiment_cfg = config.get("experiment", {})
    require_init = bool(experiment_cfg.get("require_init_checkpoint", False))
    init_checkpoint = experiment_cfg.get("init_checkpoint")
    if require_init and init_checkpoint in (None, "", "null"):
        raise ValueError(
            "experiment.require_init_checkpoint=true but experiment.init_checkpoint is not set. "
            "Point it to the selected scratch checkpoint before running this config."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a single sequence-model training experiment")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--overrides", nargs="*", default=[], help="HP overrides: key=value")
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Custom run name (timestamp suffix YYYYMMDDHHMM is auto-appended)",
    )
    parser.add_argument(
        "--skip-report",
        action="store_true",
        help="Skip automatic HTML report generation for supported single-run families.",
    )
    args = parser.parse_args()

    # --- Config ---
    raw_config = load_yaml_config(args.config)
    config = resolve_config(raw_config, trial=None)
    if args.overrides:
        config = apply_overrides(config, args.overrides)
    _validate_checkpoint_requirements(config)
    task_type = resolve_task_type(config)

    # --- Output directory ---
    timestamp_suffix = datetime.now().strftime("%Y%m%d%H%M")
    run_name = f"{args.run_name}_{timestamp_suffix}" if args.run_name else timestamp_suffix
    output_dir = Path(config["experiment"]["output_dir"]) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Logging ---
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(output_dir / "train.log"),
        ],
    )

    logger.info("Output directory: %s", output_dir)
    logger.info("Task type: %s", task_type)
    configure_torch_cpu_threads(config, logger)

    def maybe_generate_report() -> None:
        if args.skip_report:
            return
        generate_run_report_if_supported(config, output_dir, logger)

    # --- Reproducibility ---
    torch.manual_seed(config["split"]["random_seed"])
    np.random.seed(config["split"]["random_seed"])

    # --- Device ---
    device = get_device(config)
    logger.info("Device: %s", device)

    # --- Data ---
    df = load_and_merge(config)
    id_splits = split_ids(df, config)
    data = build_all_dataloaders(df, id_splits, config, device_is_cuda=device.type == "cuda")
    config = apply_data_artifacts_to_config(config, data.get("artifacts", {}))
    save_resolved_config(config, output_dir / "config.yaml")
    train_loaders = data["loaders"]
    arrays = data["arrays"]
    for path in save_data_artifacts(data.get("artifacts", {}), output_dir):
        logger.info("Saved data artifact: %s", path)
    covariate_artifact = data.get("artifacts", {}).get("covariates")
    if covariate_artifact is not None:
        feature_dims = covariate_artifact["feature_dims"]
        logger.info(
            (
                "Static covariates enabled | levels=%s | numeric=%d | categorical=%d "
                "| categorical_cardinalities=%s"
            ),
            covariate_artifact.get("selected_feature_levels"),
            int(feature_dims["static_num"]),
            int(feature_dims["static_cat"]),
            covariate_artifact.get("categorical_cardinalities", []),
        )
    eval_loaders = build_eval_dataloaders(arrays, config, device_is_cuda=device.type == "cuda")

    # --- Model ---
    model = build_model(config).to(device)
    model_type = str(config.get("model", {}).get("type", "gru")).lower()
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Model type: %s", model_type)
    logger.info("Model parameters: %s", f"{param_count:,}")
    init_summary = initialize_model_from_config(model, config, device)
    if init_summary.applied:
        logger.info(
            (
                "Initialized model from %s | loaded tensors=%d/%d source, target_tensors=%d, "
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

    # --- Optimizer & Scheduler ---
    optimizer, scheduler = build_optimizer_and_scheduler(model, config)

    # --- Train ---
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        config=config,
        output_dir=output_dir,
    )
    summary = trainer.fit(
        train_loaders["train"],
        train_loaders["val"],
        val_meta=arrays["val"].get("meta"),
    )
    logger.info("Training complete: %s", summary)

    if config["experiment"].get("skip_final_eval", False):
        metrics_dir = output_dir / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)
        if task_type == "binary_classification":
            selection_metric = selection_metric_name(config)
            reverse = selection_metric not in {"logloss", "brier"}
            best_record = sorted(
                trainer.training_log,
                key=lambda row: float(row.get(f"val_{selection_metric}", row.get("selection_metric_value", float("nan")))),
                reverse=reverse,
            )[0]
        else:
            best_record = min(
                trainer.training_log,
                key=lambda row: float(row.get("val_mae", float("inf"))),
            )
        metrics = {
            "train": {},
            "val": {},
            "test": {},
            "meta": {
                "skip_final_eval": True,
                "task_type": task_type,
                "best_epoch": int(summary["best_epoch"]),
                "epochs_trained": int(summary["epochs_trained"]),
            },
        }
        if task_type == "binary_classification":
            metrics["val"] = {
                "auroc": float(best_record["val_auroc"]) if "val_auroc" in best_record else None,
                "auprc": float(best_record["val_auprc"]) if "val_auprc" in best_record else None,
                "logloss": float(best_record["val_logloss"]) if "val_logloss" in best_record else None,
                "brier": float(best_record["val_brier"]) if "val_brier" in best_record else None,
            }
        else:
            metrics["train"] = {
                "mae": float(best_record["train_mae"]) if "train_mae" in best_record else None,
            }
            metrics["val"] = {
                "mae": float(best_record["val_mae"]) if "val_mae" in best_record else None,
                "r2": float(best_record["val_r2"]) if "val_r2" in best_record else None,
            }
        metrics_path = metrics_dir / "final_metrics_eval_only.json"
        with metrics_path.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        from src.visualization.training_plots import plot_loss_curves

        plot_loss_curves(trainer.training_log, output_dir / "plots")
        logger.info("Saved training-only metrics to %s", metrics_path)
        logger.info("Saved training loss curves to %s/plots/", output_dir)
        maybe_generate_report()
        logger.info("Skipping final evaluation and full prediction plots (experiment.skip_final_eval=true)")
        return

    # --- Evaluate ---
    metrics = evaluate_all_splits(
        model,
        eval_loaders,
        arrays,
        device,
        task_type=task_type,
        threshold_metric=threshold_metric_name(config),
    )

    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with (metrics_dir / "final_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    if task_type == "binary_classification":
        write_binary_analysis_artifacts(
            model=model,
            loaders=eval_loaders,
            arrays=arrays,
            device=device,
            metrics_dir=metrics_dir,
            probability_meta={
                "analysis_scope": "single_run",
                "selection_metric": selection_metric_name(config),
                "original_threshold_metric": threshold_metric_name(config),
            },
            threshold_context={
                "analysis_scope": "single_run",
                "selection_metric": selection_metric_name(config),
                "original_threshold_metric_in_run": threshold_metric_name(config),
            },
        )

    for split_name, m in metrics.items():
        if split_name == "meta":
            logger.info("%s: %s", split_name, m)
            continue
        logger.info("%s: %s", split_name, {k: f"{v:.4f}" for k, v in m.items()})

    # --- Plots ---
    if task_type == "binary_classification":
        from src.visualization.training_plots import plot_loss_curves

        plot_loss_curves(trainer.training_log, output_dir / "plots")
        logger.info("Saved classification training loss curves to %s/plots/", output_dir)
        maybe_generate_report()
        logger.info("Skipping regression-only prediction plots for binary classification task.")
        return

    predictions = {}
    for split_name, loader in eval_loaders.items():
        preds, targets = predict(model, loader, device)
        predictions[split_name] = (targets, preds)

    from src.visualization.training_plots import plot_all

    plot_all(trainer.training_log, predictions, metrics, output_dir)
    logger.info("Plots saved to %s/plots/", output_dir)
    maybe_generate_report()


if __name__ == "__main__":
    main()
