"""Optuna hyperparameter tuning — same config as run_experiment.py."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

import optuna

from src.training.data_pipeline import (
    apply_data_artifacts_to_config,
    build_all_dataloaders,
    build_eval_dataloaders,
    load_and_merge,
    save_data_artifacts,
    split_ids,
)
from src.training.binary_analysis import write_binary_analysis_artifacts
from src.training.evaluate import evaluate_all_splits
from src.training.initialization import initialize_model_from_config
from src.training.runtime import configure_torch_cpu_threads
from src.training.task import (
    resolve_task_type,
    selection_metric_name,
    selection_metric_direction,
    threshold_metric_name,
)
from src.training.winner_refit import _resolve_final_refit_config, run_winner_refit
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
from src.visualization.tuning_plots import plot_study
from scripts.experiments._shared.report_hooks import generate_tuning_report_if_supported

logger = logging.getLogger(__name__)


def _remaining_trial_budget(*, requested_n_trials: int, existing_trial_count: int) -> int:
    """Return how many new trials may run while respecting a total trial budget."""
    return max(int(requested_n_trials) - int(existing_trial_count), 0)


def _validate_checkpoint_requirements(config: dict) -> None:
    experiment_cfg = config.get("experiment", {})
    require_init = bool(experiment_cfg.get("require_init_checkpoint", False))
    init_checkpoint = experiment_cfg.get("init_checkpoint")
    if require_init and init_checkpoint in (None, "", "null"):
        raise ValueError(
            "experiment.require_init_checkpoint=true but experiment.init_checkpoint is not set. "
            "Point it to the selected scratch checkpoint before running this config."
        )


def _extract_state_dict(raw: object) -> dict[str, torch.Tensor]:
    if isinstance(raw, dict) and "model_state_dict" in raw:
        state = raw["model_state_dict"]
        if not isinstance(state, dict):
            raise TypeError("checkpoint['model_state_dict'] is not a dict")
        return state
    if isinstance(raw, dict):
        return raw
    raise TypeError(f"Unsupported checkpoint payload type: {type(raw)}")


def _find_latest_tuning_dir(experiment_output_dir: Path, base_run_name: str) -> Path | None:
    """Return the most recently modified run dir that contains optuna.db."""
    if not experiment_output_dir.exists():
        return None

    exact_candidates: list[Path] = []
    prefixed_candidates: list[Path] = []
    for path in experiment_output_dir.iterdir():
        if not path.is_dir():
            continue
        if not (path / "optuna.db").exists():
            continue
        if path.name.startswith(f"{base_run_name}_"):
            prefixed_candidates.append(path)
        elif path.name == base_run_name:
            exact_candidates.append(path)

    if prefixed_candidates:
        return max(prefixed_candidates, key=lambda p: p.stat().st_mtime)
    if exact_candidates:
        return max(exact_candidates, key=lambda p: p.stat().st_mtime)
    return None


def _resolve_output_dir(args: argparse.Namespace, base_config: dict) -> Path:
    experiment_output_dir = PROJECT_ROOT / base_config["experiment"]["output_dir"]
    timestamp_suffix = datetime.now().strftime("%Y%m%d%H%M")
    base_run_name = args.run_name or "tuning"

    if args.resume:
        if args.run_name:
            exact_dir = experiment_output_dir / args.run_name
            if exact_dir.exists():
                return exact_dir
        latest_dir = _find_latest_tuning_dir(experiment_output_dir, base_run_name)
        if latest_dir is not None:
            return latest_dir
        return experiment_output_dir / base_run_name

    return experiment_output_dir / f"{base_run_name}_{timestamp_suffix}"


def _sort_binary_trial_rows(summary_data: list[dict[str, object]], metric: str) -> list[dict[str, object]]:
    if not summary_data:
        return []
    ascending = metric in {"val_logloss", "val_brier"}
    secondary = "objective_value" if metric != "objective_value" else "val_auprc"
    secondary_ascending = secondary in {"val_logloss", "val_brier"}

    def _value(row: dict[str, object], key: str, *, ascending_order: bool) -> float:
        raw = row.get(key)
        if raw is None:
            return float("inf") if ascending_order else float("-inf")
        return float(raw)

    return sorted(
        summary_data,
        key=lambda row: (
            _value(row, metric, ascending_order=ascending) if ascending else -_value(row, metric, ascending_order=False),
            (
                _value(row, secondary, ascending_order=secondary_ascending)
                if secondary_ascending
                else -_value(row, secondary, ascending_order=False)
            ),
        ),
    )


def _write_binary_model_selection_summary(
    output_dir: Path,
    summary_data: list[dict[str, object]],
    *,
    primary_metric: str,
    top_k: int,
) -> None:
    if not summary_data:
        return

    by_auroc = _sort_binary_trial_rows(summary_data, "objective_value")
    by_auprc = _sort_binary_trial_rows(summary_data, "val_auprc")
    by_logloss = _sort_binary_trial_rows(summary_data, "val_logloss")
    primary_sorted = _sort_binary_trial_rows(summary_data, primary_metric if primary_metric != "auroc" else "objective_value")

    payload = {
        "run_dir": str(output_dir),
        "completed_trials": len(summary_data),
        "official_selection_metric": primary_metric,
        "posthoc_primary_model_ranking_metric": primary_metric,
        "analysis_trial": int(primary_sorted[0]["trial"]),
        "winner_by_val_auroc": {
            "trial": int(by_auroc[0]["trial"]),
            "val_auroc": float(by_auroc[0]["objective_value"]),
            "val_auprc": float(by_auroc[0]["val_auprc"]),
            "val_logloss": float(by_auroc[0]["val_logloss"]),
        },
        "winner_by_val_auprc": {
            "trial": int(by_auprc[0]["trial"]),
            "val_auroc": float(by_auprc[0]["objective_value"]),
            "val_auprc": float(by_auprc[0]["val_auprc"]),
            "val_logloss": float(by_auprc[0]["val_logloss"]),
        },
        "winner_by_val_logloss": {
            "trial": int(by_logloss[0]["trial"]),
            "val_auroc": float(by_logloss[0]["objective_value"]),
            "val_auprc": float(by_logloss[0]["val_auprc"]),
            "val_logloss": float(by_logloss[0]["val_logloss"]),
        },
        "top_trials_by_val_auprc": [
            {
                "rank": idx + 1,
                "trial": int(row["trial"]),
                "val_auroc": float(row["objective_value"]),
                "val_auprc": float(row["val_auprc"]),
                "val_logloss": float(row["val_logloss"]),
            }
            for idx, row in enumerate(by_auprc[:top_k])
        ],
    }
    with (output_dir / "binary_model_selection_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Optuna HP sweep for sequence age models")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--overrides", nargs="*", default=[], help="Config overrides: key=value")
    parser.add_argument("--resume", action="store_true", help="Resume from existing study")
    parser.add_argument(
        "--skip-report",
        action="store_true",
        help="Skip automatic HTML report generation for supported tuning families.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help=(
            "Custom tuning run name. For new runs, YYYYMMDDHHMM is auto-appended. "
            "For --resume, this resumes from <output_dir>/<run_name> if it exists; "
            "otherwise it falls back to the latest matching run folder."
        ),
    )
    args = parser.parse_args()

    raw_config = load_yaml_config(args.config)
    if args.overrides:
        raw_config = apply_overrides(raw_config, args.overrides)
    tuning_cfg = raw_config["tuning"]

    # Fixed config values (for data loading / splitting)
    base_config = resolve_config(raw_config, trial=None)
    _validate_checkpoint_requirements(base_config)
    task_type = resolve_task_type(base_config)
    objective_direction = selection_metric_direction(base_config)
    device = get_device(base_config)
    seed = base_config["split"]["random_seed"]
    n_jobs = int(tuning_cfg.get("n_jobs", 1))
    if n_jobs < 1:
        n_jobs = 1
    if device.type != "cpu" and n_jobs > 1:
        logger.warning(
            "n_jobs=%d with device=%s usually causes contention; forcing n_jobs=1.",
            n_jobs,
            device,
        )
        n_jobs = 1

    output_dir = _resolve_output_dir(args, base_config)
    output_dir.mkdir(parents=True, exist_ok=True)

    storage_cfg = str(tuning_cfg.get("storage", "auto")).strip()
    if not storage_cfg or storage_cfg.lower() == "auto":
        storage_path = output_dir / "optuna.db"
    else:
        cfg_path = Path(storage_cfg)
        storage_path = cfg_path if cfg_path.is_absolute() else PROJECT_ROOT / cfg_path
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{storage_path}"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(output_dir / "tuning.log"),
        ],
    )
    logger.info("Run directory: %s", output_dir)
    logger.info("Optuna storage: %s", storage_path)
    logger.info("Study name: %s", tuning_cfg["study_name"])
    logger.info("Task type: %s | objective direction: %s", task_type, objective_direction)
    configure_torch_cpu_threads(base_config, logger)

    # --- Data (loaded once) ---
    df = load_and_merge(base_config)
    id_splits = split_ids(df, base_config)

    # Cache windowed data keyed by (seq_len, stride_ratio)
    _window_cache: dict[tuple, dict] = {}
    _cache_lock = threading.Lock()

    def get_dataloaders(config: dict) -> dict:
        win_cfg = config["windowing"]
        cache_key = (
            win_cfg["seq_len"],
            win_cfg["stride_ratio"],
            win_cfg["target_mode"],
            win_cfg["min_attention_ratio"],
            bool(config["data"].get("normalize_intensity", False)),
            int(config["training"]["batch_size"]),
            int(config["training"]["num_workers"]),
            json.dumps(config["data"].get("covariates", {}), sort_keys=True, default=str),
        )
        with _cache_lock:
            cached = _window_cache.get(cache_key)
        if cached is not None:
            return cached

        built = build_all_dataloaders(
            df,
            id_splits,
            config,
            device_is_cuda=device.type == "cuda",
        )
        with _cache_lock:
            _window_cache.setdefault(cache_key, built)
            return _window_cache[cache_key]

    # --- Pruner ---
    pruner_cfg = tuning_cfg["pruner"]
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=pruner_cfg["n_startup_trials"],
        n_warmup_steps=pruner_cfg["n_warmup_steps"],
    )

    # --- Study ---
    study = optuna.create_study(
        study_name=tuning_cfg["study_name"],
        storage=storage,
        direction=objective_direction,
        pruner=pruner,
        load_if_exists=args.resume,
    )

    if args.resume:
        stale_running = [t for t in study.trials if t.state == optuna.trial.TrialState.RUNNING]
        for stale_trial in stale_running:
            logger.warning(
                "Marking stale RUNNING trial as FAIL on resume: trial=%d started=%s last_step=%s",
                stale_trial.number,
                stale_trial.datetime_start,
                stale_trial.last_step,
            )
            study._storage.set_trial_state_values(stale_trial._trial_id, optuna.trial.TrialState.FAIL)

    requested_n_trials = int(tuning_cfg["n_trials"])
    n_trials_to_run = requested_n_trials
    if args.resume:
        existing_trial_count = len(study.trials)
        n_trials_to_run = _remaining_trial_budget(
            requested_n_trials=requested_n_trials,
            existing_trial_count=existing_trial_count,
        )
        logger.info(
            "Resume trial budget: target_total=%d existing_trials=%d remaining_trials=%d",
            requested_n_trials,
            existing_trial_count,
            n_trials_to_run,
        )

    def objective(trial: optuna.Trial) -> float:
        torch.manual_seed(seed)
        np.random.seed(seed)

        config = resolve_config(raw_config, trial=trial)

        # Re-use cached dataloaders when windowing params match
        data = get_dataloaders(config)
        config = apply_data_artifacts_to_config(config, data.get("artifacts", {}))
        loaders = data["loaders"]
        arrays = data["arrays"]

        model = build_model(config).to(device)
        init_summary = initialize_model_from_config(model, config, device)
        if init_summary.applied:
            logger.info(
                (
                    "Trial %d init from %s | loaded tensors=%d/%d source, target_tensors=%d, "
                    "untouched_target=%d | loaded params=%d | skipped missing=%d | skipped shape=%d"
                ),
                trial.number,
                init_summary.checkpoint_path,
                init_summary.loaded_tensor_count,
                init_summary.source_tensor_count,
                init_summary.target_tensor_count,
                init_summary.untouched_target_count,
                init_summary.loaded_param_count,
                init_summary.skipped_missing_count,
                init_summary.skipped_shape_count,
            )
        optimizer, scheduler = build_optimizer_and_scheduler(model, config)

        trial_dir = output_dir / f"trial_{trial.number}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        save_resolved_config(config, trial_dir / "config.yaml")
        for path in save_data_artifacts(data.get("artifacts", {}), trial_dir):
            logger.info("Trial %d saved data artifact: %s", trial.number, path)

        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            config=config,
            output_dir=trial_dir,
            trial=trial,
        )

        try:
            summary = trainer.fit(
                loaders["train"],
                loaders["val"],
                val_meta=arrays["val"].get("meta"),
            )
            logger.info(
                "Trial %d fit complete | %s=%.4f | best_epoch=%d",
                trial.number,
                summary["selection_metric_name"],
                summary["best_val_metric"],
                summary["best_epoch"],
            )
            trial.set_user_attr("task_type", summary["task_type"])
            trial.set_user_attr("selection_metric_name", summary["selection_metric_name"])
            trial.set_user_attr("best_val_metric", float(summary["best_val_metric"]))
            trial.set_user_attr("best_epoch", int(summary["best_epoch"]))
            if summary["task_type"] == "regression":
                trial.set_user_attr("best_val_r2", float(summary["best_val_r2"]))
            else:
                trial.set_user_attr("best_val_auprc", float(summary["best_val_auprc"]))
                trial.set_user_attr("best_val_logloss", float(summary["best_val_logloss"]))
                trial.set_user_attr("best_val_brier", float(summary["best_val_brier"]))

            # Save trial metrics (full split metrics are optional for speed)
            if tuning_cfg.get("save_trial_metrics", False):
                logger.info("Trial %d starting full split evaluation", trial.number)
                eval_loaders = build_eval_dataloaders(arrays, config, device_is_cuda=device.type == "cuda")
                metrics = evaluate_all_splits(
                    model,
                    eval_loaders,
                    arrays,
                    device,
                    task_type=resolve_task_type(config),
                    threshold_metric=threshold_metric_name(config),
                )
                logger.info("Trial %d full split evaluation complete", trial.number)
            else:
                metrics = {
                    "val": {
                        summary["selection_metric_name"]: summary["best_val_metric"],
                    },
                    "meta": {
                        "task_type": summary["task_type"],
                    },
                }

            metrics_path = trial_dir / "metrics.json"
            logger.info("Trial %d writing metrics to %s", trial.number, metrics_path)
            with metrics_path.open("w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2)

            logger.info("Trial %d returning objective value %.4f", trial.number, summary["best_val_metric"])
            return float(summary["best_val_metric"])
        except optuna.TrialPruned:
            logger.info("Trial %d pruned", trial.number)
            raise
        except Exception:
            logger.error("Trial %d failed after/within fit:\n%s", trial.number, traceback.format_exc())
            raise

    # --- Run ---
    logger.info(
        "Starting tuning: n_trials=%d, n_jobs=%d, device=%s",
        n_trials_to_run,
        n_jobs,
        device,
    )
    if n_trials_to_run > 0:
        study.optimize(
            objective,
            n_trials=n_trials_to_run,
            timeout=tuning_cfg.get("timeout"),
            n_jobs=n_jobs,
        )
    else:
        logger.info("No new trials scheduled on resume; proceeding to summary/finalization.")

    # --- Results ---
    best_metric_name = str(study.best_trial.user_attrs.get("selection_metric_name", "objective"))
    logger.info("Best trial: #%d, %s=%.4f", study.best_trial.number, best_metric_name, study.best_trial.value)
    if task_type == "regression":
        best_r2 = study.best_trial.user_attrs.get("best_val_r2")
        if best_r2 is not None:
            logger.info("Best trial val_r2: %.4f", best_r2)
    else:
        best_auprc = study.best_trial.user_attrs.get("best_val_auprc")
        if best_auprc is not None:
            logger.info("Best trial val_auprc: %.4f", best_auprc)
        best_brier = study.best_trial.user_attrs.get("best_val_brier")
        if best_brier is not None:
            logger.info("Best trial val_brier: %.4f", best_brier)
    logger.info("Best params: %s", study.best_trial.params)

    # Save best config
    best_config = resolve_config(raw_config, trial=None)
    # Override with best params
    for key, value in study.best_trial.params.items():
        keys = key.split(".")
        d = best_config
        for k in keys[:-1]:
            d = d[k]
        d[keys[-1]] = value
    best_data = get_dataloaders(best_config)
    best_config = apply_data_artifacts_to_config(best_config, best_data.get("artifacts", {}))
    save_resolved_config(best_config, output_dir / "best_config.yaml")

    # Save tuning summary
    summary_data = []
    for t in study.trials:
        if t.state == optuna.trial.TrialState.COMPLETE:
            row = {
                "trial": t.number,
                "objective_value": t.value,
                "selection_metric_name": t.user_attrs.get("selection_metric_name"),
                "best_epoch": t.user_attrs.get("best_epoch"),
                **t.params,
            }
            if task_type == "regression":
                row["val_r2"] = t.user_attrs.get("best_val_r2")
            else:
                row["val_auprc"] = t.user_attrs.get("best_val_auprc")
                row["val_logloss"] = t.user_attrs.get("best_val_logloss")
                row["val_brier"] = t.user_attrs.get("best_val_brier")
            summary_data.append(row)
    with (output_dir / "tuning_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    post_eval_top_k = int(tuning_cfg.get("post_eval_top_k", 0) or 0)
    if task_type == "binary_classification":
        _write_binary_model_selection_summary(
            output_dir,
            summary_data,
            primary_metric=selection_metric_name(base_config),
            top_k=max(post_eval_top_k, 5),
        )

    # --- Post-tuning full eval (top-k only, includes c-index) ---
    if post_eval_top_k > 0:
        completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None]
        completed.sort(key=lambda t: float(t.value), reverse=(objective_direction == "maximize"))
        selected = completed[:post_eval_top_k]
        logger.info(
            "Post-tuning full evaluation enabled: top_k=%d (selected=%d).",
            post_eval_top_k,
            len(selected),
        )

        topk_eval_summary: list[dict[str, object]] = []
        for rank, trial in enumerate(selected, start=1):
            trial_dir = output_dir / f"trial_{trial.number}"
            cfg_path = trial_dir / "config.yaml"
            ckpt_path = trial_dir / "checkpoints" / "best_model.pt"
            if not cfg_path.exists() or not ckpt_path.exists():
                logger.warning(
                    "Skip post-eval for trial %d (missing cfg/checkpoint): %s | %s",
                    trial.number,
                    cfg_path.exists(),
                    ckpt_path.exists(),
                )
                continue

            trial_config = load_yaml_config(cfg_path)
            data = get_dataloaders(trial_config)
            arrays = data["arrays"]
            eval_loaders = build_eval_dataloaders(arrays, trial_config, device_is_cuda=device.type == "cuda")

            model = build_model(trial_config).to(device)
            raw_ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
            model.load_state_dict(_extract_state_dict(raw_ckpt), strict=True)

            metrics = evaluate_all_splits(
                model,
                eval_loaders,
                arrays,
                device,
                task_type=resolve_task_type(trial_config),
                threshold_metric=threshold_metric_name(trial_config),
            )
            metrics_dir = trial_dir / "metrics"
            metrics_dir.mkdir(parents=True, exist_ok=True)
            metrics_path = metrics_dir / "final_metrics_eval_only.json"
            with metrics_path.open("w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2)

            binary_artifact_paths: dict[str, Path] = {}
            if task_type == "binary_classification":
                binary_artifact_paths = write_binary_analysis_artifacts(
                    model=model,
                    loaders=eval_loaders,
                    arrays=arrays,
                    device=device,
                    metrics_dir=metrics_dir,
                    probability_meta={
                        "analysis_scope": "tuning_post_eval_topk",
                        "trial": int(trial.number),
                        "selection_metric": selection_metric_name(trial_config),
                        "original_threshold_metric": threshold_metric_name(trial_config),
                    },
                    threshold_context={
                        "analysis_scope": "tuning_post_eval_topk",
                        "trial": int(trial.number),
                        "official_checkpoint_selection_metric": selection_metric_name(trial_config),
                        "posthoc_primary_model_ranking_metric": selection_metric_name(base_config),
                        "original_threshold_metric_in_run": threshold_metric_name(trial_config),
                    },
                )

            summary_row: dict[str, object] = {
                "rank": rank,
                "trial": trial.number,
                "objective_value": float(trial.value),
                "selection_metric_name": trial.user_attrs.get("selection_metric_name"),
                "metrics_file": str(metrics_path),
            }
            if task_type == "regression":
                summary_row.update(
                    {
                        "val_r2": trial.user_attrs.get("best_val_r2"),
                        "test_mae": float(metrics.get("test", {}).get("mae", float("nan"))),
                        "test_r2": float(metrics.get("test", {}).get("r2", float("nan"))),
                        "test_c_index": float(metrics.get("test", {}).get("c_index", float("nan"))),
                    }
                )
            else:
                summary_row.update(
                    {
                        "val_auprc": trial.user_attrs.get("best_val_auprc"),
                        "val_brier": trial.user_attrs.get("best_val_brier"),
                        "test_auroc": float(metrics.get("test", {}).get("auroc", float("nan"))),
                        "test_auprc": float(metrics.get("test", {}).get("auprc", float("nan"))),
                        "test_logloss": float(metrics.get("test", {}).get("logloss", float("nan"))),
                        "selected_threshold": metrics.get("meta", {}).get("selected_threshold"),
                        "binary_probability_metrics_file": str(binary_artifact_paths.get("binary_probability_metrics", "")),
                        "binary_threshold_analysis_file": str(binary_artifact_paths.get("binary_threshold_analysis", "")),
                    }
                )
            topk_eval_summary.append(summary_row)
            logger.info(
                "Post-eval rank=%d trial=%d saved: %s",
                rank,
                trial.number,
                metrics_path,
            )

        with (output_dir / "topk_eval_summary.json").open("w", encoding="utf-8") as f:
            json.dump(topk_eval_summary, f, indent=2)

    final_refit_cfg = _resolve_final_refit_config(raw_config, require_enabled=False)
    if final_refit_cfg.get("enabled", False) and final_refit_cfg.get("run_after_tuning", False):
        logger.info(
            "Starting final winner refit after tuning | epochs=%d | output_subdir=%s",
            int(final_refit_cfg["epochs"]),
            final_refit_cfg["output_subdir"],
        )
        run_winner_refit(
            raw_config=raw_config,
            config_path=(PROJECT_ROOT / args.config).resolve() if not Path(args.config).is_absolute() else Path(args.config),
            tuning_dir=output_dir,
            active_logger=logger,
        )

    # --- Tuning plots ---
    plot_study(study, output_dir)
    if not args.skip_report:
        generate_tuning_report_if_supported(best_config, output_dir, logger)
    logger.info("Tuning complete. Results in %s", output_dir)


if __name__ == "__main__":
    main()
