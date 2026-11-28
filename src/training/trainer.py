"""Training loop with early stopping, checkpointing, and optional Optuna pruning."""

from __future__ import annotations

import csv
import logging
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.training.evaluate import aggregate_to_participant, align_meta_to_predictions, predict
from src.training.model_inputs import build_model_inputs
from src.training.task import (
    BINARY_CLASSIFICATION,
    REGRESSION,
    resolve_task_type,
    scheduler_mode,
    selection_metric_direction,
    selection_metric_name,
)
from src.utils.metrics import compute_all_metrics, logits_to_probabilities

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FreezeStage:
    """Single staged-freezing configuration."""

    start_epoch: int
    freeze_module_prefixes: tuple[str, ...]
    label: str


@dataclass(frozen=True)
class OptimizerGroupSummary:
    """Human-readable summary of an optimizer parameter group."""

    name: str
    lr: float
    weight_decay: float
    param_count: int
    tensor_count: int
    module_prefixes: tuple[str, ...]


class Trainer:
    """Encapsulates the train / validate loop with early stopping."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
        device: torch.device,
        config: dict[str, Any],
        output_dir: Path,
        trial: Any = None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config
        self.output_dir = output_dir
        self.trial = trial

        train_cfg = config["training"]
        self.max_epochs = train_cfg["max_epochs"]
        self.patience = train_cfg["early_stopping_patience"]
        self.grad_clip = train_cfg["grad_clip_norm"]
        self.limit_train_batches = _to_optional_positive_int(train_cfg.get("limit_train_batches"))
        self.limit_val_batches = _to_optional_positive_int(train_cfg.get("limit_val_batches"))
        self.task_type = resolve_task_type(config)
        self.selection_metric_name = selection_metric_name(config)
        self.selection_metric_direction = selection_metric_direction(config)
        self.criterion = self._build_criterion()
        self.best_val_metric = float("-inf") if self.selection_metric_direction == "maximize" else float("inf")
        self.best_eval_metrics: dict[str, float] = {}
        self.best_val_loss = float("nan")
        self.best_val_mae = float("inf")
        self.best_val_r2 = float("nan")
        self.best_val_auroc = float("-inf")
        self.best_val_auprc = float("nan")
        self.best_val_logloss = float("nan")
        self.best_val_brier = float("nan")
        self.best_epoch = 0
        self.patience_counter = 0
        self.training_log: list[dict[str, Any]] = []
        self.freeze_schedule = parse_freeze_schedule(train_cfg.get("freeze_schedule"))
        self.active_freeze_stage: FreezeStage | None = None

        self.ckpt_dir = output_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        if self.freeze_schedule:
            logger.info("Freeze schedule configured with %d stage(s):", len(self.freeze_schedule))
            for stage in self.freeze_schedule:
                logger.info(
                    "  epoch >= %d | label=%s | freeze=%s",
                    stage.start_epoch,
                    stage.label,
                    list(stage.freeze_module_prefixes),
                )

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        *,
        val_meta: Any = None,
        fixed_epochs: int | None = None,
        resume_from_checkpoint: bool = False,
    ) -> dict[str, Any]:
        """Run the full training loop. Returns summary dict."""
        if val_loader is None:
            return self._fit_fixed_epochs(
                train_loader,
                fixed_epochs=fixed_epochs,
                resume_from_checkpoint=resume_from_checkpoint,
            )
        if resume_from_checkpoint:
            raise ValueError("resume_from_checkpoint is currently supported only for fixed-epoch refits.")

        for epoch in range(1, self.max_epochs + 1):
            freeze_stage = self._apply_freeze_stage_for_epoch(epoch)
            train_metrics = self._train_epoch(train_loader)
            val_metrics, val_loss = self._validate(val_loader, meta=val_meta)
            selection_value = float(val_metrics[self.selection_metric_name])

            lr_values = [float(group["lr"]) for group in self.optimizer.param_groups]
            lr_min = min(lr_values)
            lr_max = max(lr_values)
            self.scheduler.step(selection_value)
            self._restore_frozen_group_lrs()
            row = self._build_log_row(
                epoch=epoch,
                freeze_stage=freeze_stage,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                val_loss=val_loss,
                lr_min=lr_min,
                lr_max=lr_max,
            )
            self.training_log.append(row)
            self._log_epoch(row)

            # Optuna pruning
            if self.trial is not None:
                import optuna

                self.trial.report(selection_value, epoch)
                if self.trial.should_prune():
                    raise optuna.TrialPruned()

            # Early stopping
            if self._metric_improved(selection_value):
                self.best_val_metric = selection_value
                self.best_eval_metrics = dict(val_metrics)
                self.best_val_loss = val_loss
                if self.task_type == REGRESSION:
                    self.best_val_mae = float(val_metrics.get("mae", float("inf")))
                    self.best_val_r2 = float(val_metrics.get("r2", float("nan")))
                else:
                    self.best_val_auroc = float(val_metrics.get("auroc", float("-inf")))
                    self.best_val_auprc = float(val_metrics.get("auprc", float("nan")))
                    self.best_val_logloss = float(val_metrics.get("logloss", float("nan")))
                    self.best_val_brier = float(val_metrics.get("brier", float("nan")))
                self.best_epoch = epoch
                self.patience_counter = 0
                self._save_checkpoint(epoch)
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    logger.info("Early stopping at epoch %d", epoch)
                    break

        self._load_best_checkpoint()
        self._save_training_log()
        summary: dict[str, Any] = {
            "task_type": self.task_type,
            "selection_metric_name": self.selection_metric_name,
            "selection_metric_direction": self.selection_metric_direction,
            "best_val_metric": self.best_val_metric,
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "epochs_trained": len(self.training_log),
        }
        if self.task_type == REGRESSION:
            summary.update(
                {
                    "best_val_mae": self.best_val_mae,
                    "best_val_r2": self.best_val_r2,
                }
            )
        else:
            summary.update(
                {
                    "best_val_auroc": self.best_val_auroc,
                    "best_val_auprc": self.best_val_auprc,
                    "best_val_logloss": self.best_val_logloss,
                    "best_val_brier": self.best_val_brier,
                }
            )
        return summary

    def _fit_fixed_epochs(
        self,
        train_loader: DataLoader,
        *,
        fixed_epochs: int | None = None,
        resume_from_checkpoint: bool = False,
    ) -> dict[str, Any]:
        """Train for a fixed epoch budget without validation-driven early stopping."""
        epoch_budget = int(fixed_epochs if fixed_epochs is not None else self.max_epochs)
        if epoch_budget < 1:
            raise ValueError(f"fixed_epochs must be >= 1, got {epoch_budget}.")

        resumed_from_epoch = 0
        start_epoch = 1
        if resume_from_checkpoint:
            resumed_from_epoch = self._load_latest_checkpoint_for_resume()
            if resumed_from_epoch > 0:
                start_epoch = resumed_from_epoch + 1
                logger.info(
                    "Resuming fixed-epoch refit from epoch %d (target=%d)",
                    resumed_from_epoch,
                    epoch_budget,
                )

        nan_metrics = self._nan_val_metrics()
        for epoch in range(start_epoch, epoch_budget + 1):
            freeze_stage = self._apply_freeze_stage_for_epoch(epoch)
            train_metrics = self._train_epoch(train_loader)

            lr_values = [float(group["lr"]) for group in self.optimizer.param_groups]
            row = self._build_log_row(
                epoch=epoch,
                freeze_stage=freeze_stage,
                train_metrics=train_metrics,
                val_metrics=nan_metrics,
                val_loss=float("nan"),
                lr_min=min(lr_values),
                lr_max=max(lr_values),
            )
            self.training_log.append(row)
            self._log_epoch(row)
            self._save_latest_checkpoint(epoch)

        self._set_fixed_epoch_terminal_metrics(epoch_budget)

        self._save_checkpoint(epoch_budget)
        self._save_latest_checkpoint(epoch_budget)
        self._load_best_checkpoint()
        self._save_training_log()
        summary = self._build_fixed_epoch_summary(
            epoch_budget=epoch_budget,
            start_epoch=start_epoch,
            resumed_from_epoch=resumed_from_epoch,
        )
        return summary

    def _set_fixed_epoch_terminal_metrics(self, epoch_budget: int) -> None:
        self.best_epoch = epoch_budget
        self.best_val_metric = float("nan")
        self.best_eval_metrics = {}
        self.best_val_loss = float("nan")
        if self.task_type == REGRESSION:
            self.best_val_mae = float("nan")
            self.best_val_r2 = float("nan")
        else:
            self.best_val_auroc = float("nan")
            self.best_val_auprc = float("nan")
            self.best_val_logloss = float("nan")
            self.best_val_brier = float("nan")

    def _build_fixed_epoch_summary(
        self,
        *,
        epoch_budget: int,
        start_epoch: int,
        resumed_from_epoch: int,
    ) -> dict[str, Any]:
        summary: dict[str, Any] = {
            "task_type": self.task_type,
            "selection_metric_name": self.selection_metric_name,
            "selection_metric_direction": self.selection_metric_direction,
            "best_val_metric": self.best_val_metric,
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "epochs_trained": len(self.training_log),
            "fit_mode": "fixed_epochs_no_validation",
            "fixed_epochs": epoch_budget,
            "start_epoch": int(start_epoch),
            "resumed_from_epoch": int(resumed_from_epoch),
        }
        if self.task_type == REGRESSION:
            summary.update(
                {
                    "best_val_mae": self.best_val_mae,
                    "best_val_r2": self.best_val_r2,
                }
            )
        else:
            summary.update(
                {
                    "best_val_auroc": self.best_val_auroc,
                    "best_val_auprc": self.best_val_auprc,
                    "best_val_logloss": self.best_val_logloss,
                    "best_val_brier": self.best_val_brier,
                }
            )
        return summary

    def _build_criterion(self) -> nn.Module:
        """Create a task-aware loss function."""
        if self.task_type == BINARY_CLASSIFICATION:
            task_cfg = self.config.get("task", {})
            pos_weight = task_cfg.get("pos_weight") if isinstance(task_cfg, dict) else None
            if pos_weight is None:
                return nn.BCEWithLogitsLoss()
            return nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor(float(pos_weight), device=self.device, dtype=torch.float32)
            )
        return nn.MSELoss()

    def _nan_val_metrics(self) -> dict[str, float]:
        """Return a metric dict with NaNs for validation-free fixed-epoch refits."""
        if self.task_type == REGRESSION:
            metrics = {
                "mae": float("nan"),
                "r2": float("nan"),
            }
        else:
            metrics = {
                "auroc": float("nan"),
                "auprc": float("nan"),
                "logloss": float("nan"),
                "brier": float("nan"),
            }
        metrics[self.selection_metric_name] = float("nan")
        return metrics

    def _metric_improved(self, value: float) -> bool:
        if self.selection_metric_direction == "maximize":
            return value > self.best_val_metric
        return value < self.best_val_metric

    def _build_log_row(
        self,
        *,
        epoch: int,
        freeze_stage: FreezeStage,
        train_metrics: dict[str, float],
        val_metrics: dict[str, float],
        val_loss: float,
        lr_min: float,
        lr_max: float,
    ) -> dict[str, Any]:
        row: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "avg_grad_norm": train_metrics["avg_grad_norm"],
            "val_loss": val_loss,
            "lr_min": lr_min,
            "lr_max": lr_max,
            "freeze_stage": freeze_stage.label,
            "trainable_param_count": count_trainable_parameters(self.model),
            "selection_metric_name": self.selection_metric_name,
            "selection_metric_value": float(val_metrics[self.selection_metric_name]),
        }
        if self.task_type == REGRESSION:
            row.update(
                {
                    "train_mae": train_metrics["mae"],
                    "val_mae": float(val_metrics["mae"]),
                    "val_r2": float(val_metrics["r2"]),
                }
            )
        else:
            row.update(
                {
                    "val_auroc": float(val_metrics["auroc"]),
                    "val_auprc": float(val_metrics["auprc"]),
                    "val_logloss": float(val_metrics["logloss"]),
                    "val_brier": float(val_metrics["brier"]),
                }
            )
        return row

    def _log_epoch(self, row: dict[str, Any]) -> None:
        if self.task_type == REGRESSION:
            logger.info(
                (
                    "Epoch %3d | stage=%s | train_loss=%.4f | train_mae=%.2f | val_loss=%.4f "
                    "| val_mae=%.2f | val_r2=%.4f | grad_norm=%.4f | lr=[%.2e, %.2e] | trainable=%s"
                ),
                row["epoch"],
                row["freeze_stage"],
                row["train_loss"],
                row["train_mae"],
                row["val_loss"],
                row["val_mae"],
                row["val_r2"],
                row["avg_grad_norm"],
                row["lr_min"],
                row["lr_max"],
                f"{row['trainable_param_count']:,}",
            )
            return

        logger.info(
            (
                "Epoch %3d | stage=%s | train_loss=%.4f | val_loss=%.4f | val_auroc=%.4f "
                "| val_auprc=%.4f | val_logloss=%.4f | grad_norm=%.4f | lr=[%.2e, %.2e] | trainable=%s"
            ),
            row["epoch"],
            row["freeze_stage"],
            row["train_loss"],
            row["val_loss"],
            row["val_auroc"],
            row["val_auprc"],
            row["val_logloss"],
            row["avg_grad_norm"],
            row["lr_min"],
            row["lr_max"],
            f"{row['trainable_param_count']:,}",
        )

    def _train_epoch(self, loader: DataLoader) -> dict[str, float]:
        self.model.train()
        total_loss = 0.0
        total_abs_error = 0.0
        total_grad_norm = 0.0
        total_targets = 0
        n_batches = 0

        for batch_idx, batch in enumerate(loader):
            if self.limit_train_batches is not None and batch_idx >= self.limit_train_batches:
                break
            self.optimizer.zero_grad()
            inputs = build_model_inputs(batch, self.device)
            targets = batch["y"].to(self.device)
            pred = self.model(**inputs)
            loss = self.criterion(pred, targets)
            loss.backward()
            trainable_params = [param for param in self.model.parameters() if param.requires_grad]
            if trainable_params:
                grad_norm = float(nn.utils.clip_grad_norm_(trainable_params, max_norm=self.grad_clip))
            else:
                grad_norm = 0.0
            self.optimizer.step()

            total_loss += loss.item()
            if self.task_type == REGRESSION:
                total_abs_error += torch.abs(pred.detach() - targets).sum().item()
            total_grad_norm += grad_norm
            total_targets += int(targets.numel())
            n_batches += 1

        batch_count = max(n_batches, 1)
        metrics = {
            "loss": total_loss / batch_count,
            "avg_grad_norm": total_grad_norm / batch_count,
        }
        if self.task_type == REGRESSION:
            target_count = max(total_targets, 1)
            metrics["mae"] = total_abs_error / target_count
        return metrics

    def _validate(
        self,
        loader: DataLoader,
        *,
        meta: Any = None,
    ) -> tuple[dict[str, float], float]:
        preds, targets = predict(
            self.model,
            loader,
            self.device,
            limit_batches=self.limit_val_batches,
        )
        if self.task_type == BINARY_CLASSIFICATION:
            logits_tensor = torch.as_tensor(preds, dtype=torch.float32, device=self.device)
            targets_tensor = torch.as_tensor(targets, dtype=torch.float32, device=self.device)
            val_loss = float(self.criterion(logits_tensor, targets_tensor).item())
            probs = logits_to_probabilities(preds)
            if meta is not None and len(meta) > 0:
                meta = align_meta_to_predictions(
                    meta,
                    sample_count=len(targets),
                    allow_prefix=self.limit_val_batches is not None,
                )
                probs, targets = aggregate_to_participant(probs, targets, meta)
            return compute_all_metrics(targets, probs, task_type=self.task_type), val_loss

        if meta is not None and len(meta) > 0:
            meta = align_meta_to_predictions(
                meta,
                sample_count=len(targets),
                allow_prefix=self.limit_val_batches is not None,
            )
            preds, targets = aggregate_to_participant(preds, targets, meta)
        val_metrics = compute_all_metrics(targets, preds, task_type=self.task_type)
        val_loss = float(np.mean((targets - preds) ** 2))
        return val_metrics, val_loss

    def _save_checkpoint(self, epoch: int) -> None:
        path = self.ckpt_dir / "best_model.pt"
        payload = self._build_checkpoint_payload(epoch)
        torch.save(payload, path)

    def _save_latest_checkpoint(self, epoch: int) -> None:
        path = self.ckpt_dir / "latest_checkpoint.pt"
        payload = self._build_checkpoint_payload(epoch)
        torch.save(payload, path)

    def _build_checkpoint_payload(self, epoch: int) -> dict[str, Any]:
        payload = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "task_type": self.task_type,
            "selection_metric_name": self.selection_metric_name,
            "selection_metric_direction": self.selection_metric_direction,
            "best_val_metric": self.best_val_metric,
            "best_val_loss": self.best_val_loss,
            "best_eval_metrics": self.best_eval_metrics,
            "best_epoch": self.best_epoch,
            "patience_counter": self.patience_counter,
            "training_log": self.training_log,
        }
        if self.task_type == REGRESSION:
            payload.update(
                {
                    "val_mae": self.best_val_mae,
                    "val_r2": self.best_val_r2,
                }
            )
        else:
            payload.update(
                {
                    "val_auroc": self.best_val_auroc,
                    "val_auprc": self.best_val_auprc,
                    "val_logloss": self.best_val_logloss,
                    "val_brier": self.best_val_brier,
                }
            )
        return payload

    def _load_best_checkpoint(self) -> None:
        path = self.ckpt_dir / "best_model.pt"
        if path.exists():
            ckpt = torch.load(path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(ckpt["model_state_dict"])
            if self.task_type == REGRESSION:
                logger.info(
                    "Restored best checkpoint (epoch %d, val_mae=%.2f, val_r2=%.4f)",
                    ckpt["epoch"],
                    ckpt["val_mae"],
                    ckpt.get("val_r2", float("nan")),
                )
            else:
                logger.info(
                    "Restored best checkpoint (epoch %d, %s=%.4f, val_auroc=%.4f, val_auprc=%.4f)",
                    ckpt["epoch"],
                    ckpt.get("selection_metric_name", "selection_metric"),
                    ckpt.get("best_val_metric", float("nan")),
                    ckpt.get("val_auroc", float("nan")),
                    ckpt.get("val_auprc", float("nan")),
                )

    def _load_latest_checkpoint_for_resume(self) -> int:
        path = self.ckpt_dir / "latest_checkpoint.pt"
        if not path.exists():
            return 0

        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        self.best_val_metric = float(ckpt.get("best_val_metric", self.best_val_metric))
        self.best_val_loss = float(ckpt.get("best_val_loss", self.best_val_loss))
        self.best_eval_metrics = dict(ckpt.get("best_eval_metrics", self.best_eval_metrics))
        self.best_epoch = int(ckpt.get("best_epoch", self.best_epoch))
        self.patience_counter = int(ckpt.get("patience_counter", self.patience_counter))
        if self.task_type == REGRESSION:
            self.best_val_mae = float(ckpt.get("val_mae", self.best_val_mae))
            self.best_val_r2 = float(ckpt.get("val_r2", self.best_val_r2))
        else:
            self.best_val_auroc = float(ckpt.get("val_auroc", self.best_val_auroc))
            self.best_val_auprc = float(ckpt.get("val_auprc", self.best_val_auprc))
            self.best_val_logloss = float(ckpt.get("val_logloss", self.best_val_logloss))
            self.best_val_brier = float(ckpt.get("val_brier", self.best_val_brier))
        self.training_log = [dict(row) for row in ckpt.get("training_log", [])]
        return int(ckpt.get("epoch", 0))

    def _save_training_log(self) -> None:
        metrics_dir = self.output_dir / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)
        path = metrics_dir / "training_log.csv"
        if not self.training_log:
            return
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.training_log[0].keys())
            writer.writeheader()
            writer.writerows(self.training_log)

    def _apply_freeze_stage_for_epoch(self, epoch: int) -> FreezeStage:
        if not self.freeze_schedule:
            return FreezeStage(start_epoch=1, freeze_module_prefixes=tuple(), label="all_trainable")

        stage = resolve_freeze_stage(self.freeze_schedule, epoch)
        if self.active_freeze_stage == stage:
            self._restore_frozen_group_lrs()
            return stage

        summary = apply_freeze_stage(self.model, stage)
        self._restore_frozen_group_lrs()
        self._reset_scheduler_for_stage_transition()
        self.active_freeze_stage = stage
        logger.info(
            (
                "Applied freeze stage at epoch %d | label=%s | frozen=%s | "
                "frozen_tensors=%d | trainable_tensors=%d | trainable_params=%s"
            ),
            epoch,
            stage.label,
            list(stage.freeze_module_prefixes),
            summary["frozen_tensor_count"],
            summary["trainable_tensor_count"],
            f"{summary['trainable_param_count']:,}",
        )
        return stage

    def _restore_frozen_group_lrs(self) -> None:
        """Keep fully frozen parameter groups at their configured initial learning rate."""
        for group in self.optimizer.param_groups:
            initial_lr = group.get("initial_lr")
            params = group.get("params", [])
            if initial_lr is None or not params:
                continue
            if all(not param.requires_grad for param in params):
                group["lr"] = float(initial_lr)

    def _reset_scheduler_for_stage_transition(self) -> None:
        """Reset plateau tracking when a new freeze stage becomes active."""
        if not isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            return

        self.scheduler.best = self.scheduler.mode_worse
        self.scheduler.num_bad_epochs = 0
        self.scheduler.cooldown_counter = 0
        self.scheduler._last_lr = [float(group["lr"]) for group in self.optimizer.param_groups]


def build_model(config: dict[str, Any]) -> nn.Module:
    """Instantiate a registered model from resolved config."""
    from src.models.factory import build_model as build_registered_model

    return build_registered_model(config)


def build_optimizer_and_scheduler(
    model: nn.Module,
    config: dict[str, Any],
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.ReduceLROnPlateau]:
    """Create AdamW optimizer and task-aware ReduceLROnPlateau scheduler."""
    train_cfg = config["training"]
    param_groups, group_summaries = build_optimizer_parameter_groups(model, config)
    optimizer = torch.optim.AdamW(param_groups)
    logger.info("Optimizer parameter groups:")
    for summary in group_summaries:
        logger.info(
            "  %s | lr=%.2e | weight_decay=%.2e | tensors=%d | params=%s | prefixes=%s",
            summary.name,
            summary.lr,
            summary.weight_decay,
            summary.tensor_count,
            f"{summary.param_count:,}",
            list(summary.module_prefixes),
        )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=scheduler_mode(config),
        patience=train_cfg["scheduler_patience"],
        factor=train_cfg["scheduler_factor"],
    )
    return optimizer, scheduler


def get_device(config: dict[str, Any]) -> torch.device:
    """Resolve device from config ('auto', 'cpu', 'cuda', 'mps')."""
    device_str = str(config.get("device", "auto")).lower()
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.backends.mps.is_built():
            logger.warning(
                "MPS backend is built but unavailable; falling back to CPU. %s",
                _mps_diagnostics(),
            )
        return torch.device("cpu")
    if device_str == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested device=cuda but CUDA is not available.")
        return torch.device("cuda")
    if device_str == "mps":
        if not torch.backends.mps.is_built():
            raise RuntimeError("Requested device=mps but this PyTorch build was not compiled with MPS support.")
        if not torch.backends.mps.is_available():
            raise RuntimeError(
                "Requested device=mps but MPS is unavailable. "
                f"{_mps_diagnostics()} "
                "Try upgrading torch/torchvision/torchaudio in pyproject.toml and re-syncing the .venv with uv."
            )
        return torch.device("mps")
    if device_str == "cpu":
        return torch.device("cpu")
    return torch.device(device_str)


def _to_optional_positive_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _mps_diagnostics() -> str:
    mac_ver = platform.mac_ver()[0] or "unknown"
    return (
        f"macOS={mac_ver}, torch={torch.__version__}, "
        f"mps_built={torch.backends.mps.is_built()}, "
        f"mps_available={torch.backends.mps.is_available()}"
    )


def build_optimizer_parameter_groups(
    model: nn.Module,
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[OptimizerGroupSummary]]:
    """Build AdamW parameter groups from optional module-prefix configuration."""
    train_cfg = config["training"]
    base_lr = float(train_cfg["learning_rate"])
    base_weight_decay = float(train_cfg["weight_decay"])
    raw_groups = train_cfg.get("parameter_groups")
    named_params = list(model.named_parameters())
    module_names = [name for name, _ in model.named_modules()]

    if not raw_groups:
        default_params = [param for _, param in named_params]
        return (
            [
                {
                    "params": default_params,
                    "lr": base_lr,
                    "weight_decay": base_weight_decay,
                    "initial_lr": base_lr,
                }
            ],
            [
                OptimizerGroupSummary(
                    name="default",
                    lr=base_lr,
                    weight_decay=base_weight_decay,
                    param_count=int(sum(param.numel() for param in default_params)),
                    tensor_count=len(default_params),
                    module_prefixes=tuple(),
                )
            ],
        )

    if not isinstance(raw_groups, list):
        raise ValueError("training.parameter_groups must be a list when provided.")

    assigned_names: set[str] = set()
    param_groups: list[dict[str, Any]] = []
    summaries: list[OptimizerGroupSummary] = []

    for index, raw_group in enumerate(raw_groups):
        if not isinstance(raw_group, dict):
            raise ValueError(f"training.parameter_groups[{index}] must be a mapping.")

        prefixes = _normalize_prefixes(raw_group.get("module_prefixes"))
        if not prefixes:
            raise ValueError(
                f"training.parameter_groups[{index}] must define at least one module_prefix."
            )

        matches = [
            (name, param)
            for name, param in named_params
            if any(_matches_module_prefix(name, prefix) for prefix in prefixes)
        ]
        _validate_prefix_matches(
            prefixes=prefixes,
            names=[name for name, _ in named_params],
            module_names=module_names,
            context=f"training.parameter_groups[{index}]",
        )

        duplicate_names = [name for name, _ in matches if name in assigned_names]
        if duplicate_names:
            raise ValueError(
                f"training.parameter_groups[{index}] reuses parameters already assigned to another group: "
                f"{duplicate_names[:5]}"
            )

        params = [param for _, param in matches]
        name = str(raw_group.get("name", f"group_{index}"))
        lr = float(raw_group["lr"]) if "lr" in raw_group else base_lr * float(raw_group.get("lr_scale", 1.0))
        weight_decay = float(raw_group.get("weight_decay", base_weight_decay))

        param_groups.append(
            {
                "params": params,
                "lr": lr,
                "weight_decay": weight_decay,
                "initial_lr": lr,
            }
        )
        summaries.append(
            OptimizerGroupSummary(
                name=name,
                lr=lr,
                weight_decay=weight_decay,
                param_count=int(sum(param.numel() for param in params)),
                tensor_count=len(params),
                module_prefixes=prefixes,
            )
        )
        assigned_names.update(name for name, _ in matches)

    remaining = [(name, param) for name, param in named_params if name not in assigned_names]
    if remaining:
        params = [param for _, param in remaining]
        param_groups.append(
            {
                "params": params,
                "lr": base_lr,
                "weight_decay": base_weight_decay,
                "initial_lr": base_lr,
            }
        )
        summaries.append(
            OptimizerGroupSummary(
                name="default",
                lr=base_lr,
                weight_decay=base_weight_decay,
                param_count=int(sum(param.numel() for param in params)),
                tensor_count=len(params),
                module_prefixes=tuple(),
            )
        )

    return param_groups, summaries


def parse_freeze_schedule(raw_schedule: Any) -> tuple[FreezeStage, ...]:
    """Normalize an optional staged-freezing config into sorted FreezeStage items."""
    if raw_schedule in (None, [], ()):
        return tuple()
    if not isinstance(raw_schedule, list):
        raise ValueError("training.freeze_schedule must be a list when provided.")

    stages: list[FreezeStage] = []
    seen_epochs: set[int] = set()
    for index, raw_stage in enumerate(raw_schedule):
        if not isinstance(raw_stage, dict):
            raise ValueError(f"training.freeze_schedule[{index}] must be a mapping.")

        start_epoch = int(raw_stage.get("start_epoch", 1))
        if start_epoch < 1:
            raise ValueError("training.freeze_schedule start_epoch must be >= 1.")
        if start_epoch in seen_epochs:
            raise ValueError(f"Duplicate freeze schedule start_epoch detected: {start_epoch}")
        seen_epochs.add(start_epoch)

        prefixes = _normalize_prefixes(
            raw_stage.get("freeze_module_prefixes", raw_stage.get("freeze_modules"))
        )
        label = str(raw_stage.get("label") or _default_freeze_stage_label(prefixes))
        stages.append(
            FreezeStage(
                start_epoch=start_epoch,
                freeze_module_prefixes=prefixes,
                label=label,
            )
        )

    stages.sort(key=lambda stage: stage.start_epoch)
    return tuple(stages)


def resolve_freeze_stage(
    freeze_schedule: Sequence[FreezeStage],
    epoch: int,
) -> FreezeStage:
    """Resolve the active freeze stage for a given epoch."""
    active = FreezeStage(start_epoch=1, freeze_module_prefixes=tuple(), label="all_trainable")
    for stage in freeze_schedule:
        if stage.start_epoch <= epoch:
            active = stage
        else:
            break
    return active


def apply_freeze_stage(
    model: nn.Module,
    stage: FreezeStage,
) -> dict[str, int]:
    """Apply a freeze stage by toggling requires_grad on matching module prefixes."""
    named_params = list(model.named_parameters())
    names = [name for name, _ in named_params]
    module_names = [name for name, _ in model.named_modules()]
    _validate_prefix_matches(
        prefixes=stage.freeze_module_prefixes,
        names=names,
        module_names=module_names,
        context=f"freeze stage '{stage.label}'",
    )

    frozen_param_count = 0
    frozen_tensor_count = 0
    trainable_param_count = 0
    trainable_tensor_count = 0

    for name, param in named_params:
        should_freeze = any(
            _matches_module_prefix(name, prefix) for prefix in stage.freeze_module_prefixes
        )
        param.requires_grad = not should_freeze
        if should_freeze:
            frozen_param_count += int(param.numel())
            frozen_tensor_count += 1
        else:
            trainable_param_count += int(param.numel())
            trainable_tensor_count += 1

    return {
        "frozen_param_count": frozen_param_count,
        "frozen_tensor_count": frozen_tensor_count,
        "trainable_param_count": trainable_param_count,
        "trainable_tensor_count": trainable_tensor_count,
    }


def count_trainable_parameters(model: nn.Module) -> int:
    """Count trainable parameters on the current model."""
    return int(sum(param.numel() for param in model.parameters() if param.requires_grad))


def _normalize_prefixes(raw_prefixes: Any) -> tuple[str, ...]:
    if raw_prefixes in (None, "", "null"):
        return tuple()
    if isinstance(raw_prefixes, str):
        values = [raw_prefixes]
    else:
        values = list(raw_prefixes)

    normalized: list[str] = []
    for raw_prefix in values:
        prefix = str(raw_prefix).strip()
        if prefix and prefix not in normalized:
            normalized.append(prefix)
    return tuple(normalized)


def _matches_module_prefix(parameter_name: str, prefix: str) -> bool:
    return parameter_name == prefix or parameter_name.startswith(f"{prefix}.")


def _validate_prefix_matches(
    *,
    prefixes: Sequence[str],
    names: Sequence[str],
    module_names: Sequence[str],
    context: str,
) -> None:
    unmatched = [
        prefix for prefix in prefixes
        if not any(_matches_module_prefix(name, prefix) for name in names)
        and prefix not in module_names
    ]
    if unmatched:
        raise ValueError(f"{context} references unknown module prefixes: {unmatched}")


def _default_freeze_stage_label(prefixes: Sequence[str]) -> str:
    if not prefixes:
        return "all_trainable"
    return "freeze_" + "_".join(prefix.replace(".", "_") for prefix in prefixes)
