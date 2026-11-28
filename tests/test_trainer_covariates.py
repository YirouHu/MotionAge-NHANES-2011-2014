"""Trainer regressions for covariate-aware GRU runs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset import FitbitSequenceWithCovariatesDataset
from src.training.trainer import (
    Trainer,
    apply_freeze_stage,
    build_model,
    build_optimizer_and_scheduler,
    build_optimizer_parameter_groups,
    parse_freeze_schedule,
    resolve_freeze_stage,
)


def _config() -> dict:
    return {
        "model": {
            "type": "gru_covariates",
            "hidden_size": 8,
            "num_layers": 1,
            "dropout": 0.0,
            "hour_emb_dim": 4,
            "day_emb_dim": 2,
            "num_numeric_features": 4,
            "categorical_cardinalities": [4, 3],
            "categorical_embedding_dim": 3,
            "covariate_hidden_dim": 16,
            "covariate_output_dim": 8,
            "fusion_hidden_dim": 12,
            "fusion_dropout": 0.0,
            "prediction_mode": "residual",
            "zero_init_residual": True,
        },
        "training": {
            "max_epochs": 2,
            "batch_size": 2,
            "eval_batch_size": 2,
            "learning_rate": 1.0e-3,
            "weight_decay": 1.0e-4,
            "scheduler_patience": 2,
            "scheduler_factor": 0.5,
            "early_stopping_patience": 5,
            "grad_clip_norm": 1.0,
            "num_workers": 0,
            "limit_train_batches": None,
            "limit_val_batches": None,
            "parameter_groups": [
                {
                    "name": "backbone",
                    "module_prefixes": ["hour_embedding", "day_embedding", "recurrent", "head"],
                    "lr_scale": 0.25,
                },
                {
                    "name": "covariate_modules",
                    "module_prefixes": ["categorical_embeddings", "covariate_encoder", "fusion_mlp"],
                    "lr_scale": 1.0,
                },
            ],
            "freeze_schedule": [
                {
                    "start_epoch": 1,
                    "label": "new_modules_only",
                    "freeze_module_prefixes": ["hour_embedding", "day_embedding", "recurrent", "head"],
                },
                {
                    "start_epoch": 2,
                    "label": "full_finetune",
                    "freeze_module_prefixes": [],
                },
            ],
        },
        "device": "cpu",
    }


def _loader() -> DataLoader:
    rng = np.random.default_rng(0)
    sample_count = 6
    seq_len = 5
    dataset = FitbitSequenceWithCovariatesDataset(
        intensity=rng.normal(size=(sample_count, seq_len)).astype(np.float32),
        hour_idx=np.tile(np.arange(seq_len, dtype=np.int64), (sample_count, 1)) % 24,
        day_idx=np.zeros((sample_count, seq_len), dtype=np.int64),
        mask=np.ones((sample_count, seq_len), dtype=np.float32),
        targets=np.linspace(40.0, 60.0, sample_count, dtype=np.float32),
        static_num=rng.normal(size=(sample_count, 4)).astype(np.float32),
        static_cat=np.column_stack(
            [
                rng.integers(low=0, high=4, size=sample_count, dtype=np.int64),
                rng.integers(low=0, high=3, size=sample_count, dtype=np.int64),
            ]
        ),
        static_num_missing=np.zeros((sample_count, 4), dtype=np.float32),
    )
    return DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0, drop_last=False)


def _binary_config() -> dict:
    return {
        "task": {
            "type": "binary_classification",
            "selection_metric": "auprc",
            "threshold_metric": "balanced_accuracy",
        },
        "model": {
            "type": "gru_covariates_binary",
            "hidden_size": 8,
            "num_layers": 1,
            "dropout": 0.0,
            "hour_emb_dim": 4,
            "day_emb_dim": 2,
            "num_numeric_features": 4,
            "categorical_cardinalities": [4, 3],
            "categorical_embedding_dim": 3,
            "covariate_hidden_dim": 16,
            "covariate_output_dim": 8,
            "fusion_hidden_dim": 12,
            "fusion_dropout": 0.0,
            "prediction_mode": "late_fusion",
            "zero_init_residual": False,
        },
        "training": {
            "max_epochs": 2,
            "batch_size": 2,
            "eval_batch_size": 2,
            "learning_rate": 1.0e-3,
            "weight_decay": 1.0e-4,
            "scheduler_patience": 2,
            "scheduler_factor": 0.5,
            "early_stopping_patience": 5,
            "grad_clip_norm": 1.0,
            "num_workers": 0,
            "limit_train_batches": None,
            "limit_val_batches": None,
        },
        "device": "cpu",
    }


def _binary_loader() -> DataLoader:
    rng = np.random.default_rng(7)
    sample_count = 8
    seq_len = 5
    dataset = FitbitSequenceWithCovariatesDataset(
        intensity=rng.normal(size=(sample_count, seq_len)).astype(np.float32),
        hour_idx=np.tile(np.arange(seq_len, dtype=np.int64), (sample_count, 1)) % 24,
        day_idx=np.zeros((sample_count, seq_len), dtype=np.int64),
        mask=np.ones((sample_count, seq_len), dtype=np.float32),
        targets=np.asarray([0, 1, 0, 1, 0, 0, 1, 1], dtype=np.float32),
        static_num=rng.normal(size=(sample_count, 4)).astype(np.float32),
        static_cat=np.column_stack(
            [
                rng.integers(low=0, high=4, size=sample_count, dtype=np.int64),
                rng.integers(low=0, high=3, size=sample_count, dtype=np.int64),
            ]
        ),
        static_num_missing=np.zeros((sample_count, 4), dtype=np.float32),
    )
    return DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0, drop_last=False)


def test_covariate_optimizer_groups_and_freeze_schedule_cover_expected_modules() -> None:
    config = _config()
    model = build_model(config)

    _, summaries = build_optimizer_parameter_groups(model, config)
    assert [summary.name for summary in summaries] == ["backbone", "covariate_modules"]
    assert summaries[0].lr == config["training"]["learning_rate"] * 0.25
    assert summaries[1].lr == config["training"]["learning_rate"]

    stages = parse_freeze_schedule(config["training"]["freeze_schedule"])
    stage1 = resolve_freeze_stage(stages, epoch=1)
    summary1 = apply_freeze_stage(model, stage1)
    assert stage1.label == "new_modules_only"
    assert not model.recurrent.weight_ih_l0.requires_grad
    assert not model.head.weight.requires_grad
    assert model.fusion_mlp[0].weight.requires_grad
    assert summary1["frozen_tensor_count"] > 0

    stage2 = resolve_freeze_stage(stages, epoch=2)
    summary2 = apply_freeze_stage(model, stage2)
    assert stage2.label == "full_finetune"
    assert model.recurrent.weight_ih_l0.requires_grad
    assert model.head.weight.requires_grad
    assert summary2["trainable_tensor_count"] > summary1["trainable_tensor_count"]


def test_trainer_fit_logs_covariate_metrics_and_freeze_stage(tmp_path: Path) -> None:
    config = _config()
    model = build_model(config)
    optimizer, scheduler = build_optimizer_and_scheduler(model, config)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=torch.device("cpu"),
        config=config,
        output_dir=tmp_path / "run",
    )

    train_loader = _loader()
    val_loader = _loader()
    summary = trainer.fit(train_loader, val_loader)

    assert summary["epochs_trained"] == 2
    assert trainer.training_log[0]["freeze_stage"] == "new_modules_only"
    assert trainer.training_log[1]["freeze_stage"] == "full_finetune"
    assert "train_mae" in trainer.training_log[0]
    assert "avg_grad_norm" in trainer.training_log[0]
    assert "lr_min" in trainer.training_log[0]
    assert "lr_max" in trainer.training_log[0]
    assert (tmp_path / "run" / "metrics" / "training_log.csv").exists()


def test_trainer_fit_supports_fixed_epoch_refit_without_validation(tmp_path: Path) -> None:
    config = _binary_config()
    config["training"]["max_epochs"] = 9
    model = build_model(config)
    optimizer, scheduler = build_optimizer_and_scheduler(model, config)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=torch.device("cpu"),
        config=config,
        output_dir=tmp_path / "run_refit",
    )

    train_loader = _binary_loader()
    summary = trainer.fit(train_loader, None, fixed_epochs=3)

    assert summary["fit_mode"] == "fixed_epochs_no_validation"
    assert summary["fixed_epochs"] == 3
    assert summary["best_epoch"] == 3
    assert summary["epochs_trained"] == 3
    assert np.isnan(summary["best_val_auprc"])
    assert np.isnan(trainer.training_log[0]["val_auprc"])
    assert (tmp_path / "run_refit" / "checkpoints" / "best_model.pt").exists()
    assert (tmp_path / "run_refit" / "metrics" / "training_log.csv").exists()


def test_trainer_fit_resumes_fixed_epoch_refit_from_latest_checkpoint(tmp_path: Path) -> None:
    config = _binary_config()
    config["training"]["max_epochs"] = 9
    output_dir = tmp_path / "run_refit_resume"
    train_loader = _binary_loader()

    model = build_model(config)
    optimizer, scheduler = build_optimizer_and_scheduler(model, config)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=torch.device("cpu"),
        config=config,
        output_dir=output_dir,
    )
    trainer.fit(train_loader, None, fixed_epochs=1)

    latest_checkpoint = output_dir / "checkpoints" / "latest_checkpoint.pt"
    assert latest_checkpoint.exists()

    resumed_model = build_model(config)
    resumed_optimizer, resumed_scheduler = build_optimizer_and_scheduler(resumed_model, config)
    resumed_trainer = Trainer(
        model=resumed_model,
        optimizer=resumed_optimizer,
        scheduler=resumed_scheduler,
        device=torch.device("cpu"),
        config=config,
        output_dir=output_dir,
    )

    call_count = {"train_epoch": 0}
    original_train_epoch = resumed_trainer._train_epoch

    def counted_train_epoch(loader: DataLoader) -> dict[str, float]:
        call_count["train_epoch"] += 1
        return original_train_epoch(loader)

    resumed_trainer._train_epoch = counted_train_epoch  # type: ignore[method-assign]
    summary = resumed_trainer.fit(
        train_loader,
        None,
        fixed_epochs=3,
        resume_from_checkpoint=True,
    )

    training_log = pd.read_csv(output_dir / "metrics" / "training_log.csv")
    assert call_count["train_epoch"] == 2
    assert summary["fit_mode"] == "fixed_epochs_no_validation"
    assert summary["start_epoch"] == 2
    assert summary["resumed_from_epoch"] == 1
    assert summary["epochs_trained"] == 3
    assert training_log["epoch"].tolist() == [1, 2, 3]


def test_frozen_backbone_lr_is_restored_while_stage_is_fully_frozen(tmp_path: Path) -> None:
    config = _config()
    config["training"]["scheduler_patience"] = 0
    model = build_model(config)
    optimizer, scheduler = build_optimizer_and_scheduler(model, config)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=torch.device("cpu"),
        config=config,
        output_dir=tmp_path / "run_lr_restore",
    )

    trainer._apply_freeze_stage_for_epoch(1)
    backbone_lr = float(optimizer.param_groups[0]["lr"])
    covariate_lr = float(optimizer.param_groups[1]["lr"])

    scheduler.step(1.0)
    trainer._restore_frozen_group_lrs()
    scheduler.step(1.0)
    trainer._restore_frozen_group_lrs()

    assert float(optimizer.param_groups[0]["lr"]) == backbone_lr
    assert float(optimizer.param_groups[1]["lr"]) < covariate_lr


def test_stage_transition_resets_plateau_scheduler_state(tmp_path: Path) -> None:
    config = _config()
    config["training"]["scheduler_patience"] = 0
    model = build_model(config)
    optimizer, scheduler = build_optimizer_and_scheduler(model, config)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=torch.device("cpu"),
        config=config,
        output_dir=tmp_path / "run_stage_reset",
    )

    trainer._apply_freeze_stage_for_epoch(1)
    scheduler.step(1.0)
    trainer._restore_frozen_group_lrs()
    scheduler.step(1.0)
    trainer._restore_frozen_group_lrs()
    reduced_covariate_lr = float(optimizer.param_groups[1]["lr"])

    trainer._apply_freeze_stage_for_epoch(2)
    scheduler.step(1.0)

    assert float(optimizer.param_groups[1]["lr"]) == reduced_covariate_lr


def test_numeric_only_covariates_allow_empty_categorical_module_prefixes() -> None:
    config = _config()
    config["model"]["num_numeric_features"] = 2
    config["model"]["categorical_cardinalities"] = []
    model = build_model(config)

    _, summaries = build_optimizer_parameter_groups(model, config)
    assert [summary.name for summary in summaries] == ["backbone", "covariate_modules"]
    assert summaries[1].param_count > 0

    stages = parse_freeze_schedule(config["training"]["freeze_schedule"])
    stage1 = resolve_freeze_stage(stages, epoch=1)
    summary1 = apply_freeze_stage(model, stage1)

    assert stage1.label == "new_modules_only"
    assert not model.recurrent.weight_ih_l0.requires_grad
    assert model.fusion_mlp[0].weight.requires_grad
    assert summary1["trainable_tensor_count"] > 0


def test_binary_covariate_trainer_fit_logs_binary_metrics(tmp_path: Path) -> None:
    config = _binary_config()
    model = build_model(config)
    optimizer, scheduler = build_optimizer_and_scheduler(model, config)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=torch.device("cpu"),
        config=config,
        output_dir=tmp_path / "run_binary",
    )

    train_loader = _binary_loader()
    val_loader = _binary_loader()
    summary = trainer.fit(train_loader, val_loader)

    assert summary["task_type"] == "binary_classification"
    assert "best_val_auprc" in summary
    assert "val_auroc" in trainer.training_log[0]
    assert "val_auprc" in trainer.training_log[0]
    assert (tmp_path / "run_binary" / "metrics" / "training_log.csv").exists()
