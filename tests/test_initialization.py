"""Unit tests for checkpoint initialization utilities."""

from __future__ import annotations

from pathlib import Path

import torch

from src.models.factory import build_model
from src.training.initialization import (
    initialize_model_from_checkpoint,
)


def _build_config(model_type: str, hidden_size: int = 8) -> dict:
    return {
        "model": {
            "type": model_type,
            "hidden_size": hidden_size,
            "num_layers": 1,
            "dropout": 0.0,
            "hour_emb_dim": 4,
            "day_emb_dim": 2,
        }
    }


def _build_covariate_config(hidden_size: int = 8) -> dict:
    config = _build_config("gru", hidden_size=hidden_size)
    config["model"].update(
        {
            "type": "gru_covariates",
            "num_numeric_features": 4,
            "categorical_cardinalities": [5, 3],
            "categorical_embedding_dim": 3,
            "covariate_hidden_dim": 16,
            "covariate_output_dim": 8,
            "fusion_hidden_dim": 12,
            "fusion_dropout": 0.0,
            "prediction_mode": "residual",
            "zero_init_residual": True,
        }
    )
    return config


def _build_binary_config(hidden_size: int = 8) -> dict:
    config = _build_config("gru", hidden_size=hidden_size)
    config["model"]["type"] = "gru_binary"
    return config


def _build_binary_covariate_config(hidden_size: int = 8, prediction_mode: str = "residual") -> dict:
    config = _build_config("gru", hidden_size=hidden_size)
    config["model"].update(
        {
            "type": "gru_covariates_binary",
            "num_numeric_features": 4,
            "categorical_cardinalities": [5, 3],
            "categorical_embedding_dim": 3,
            "covariate_hidden_dim": 16,
            "covariate_output_dim": 8,
            "fusion_hidden_dim": 12,
            "fusion_dropout": 0.0,
            "prediction_mode": prediction_mode,
            "zero_init_residual": True,
        }
    )
    return config


def _build_transformer_config(model_type: str = "transformer_binary", d_model: int = 16) -> dict:
    return {
        "model": {
            "type": model_type,
            "d_model": d_model,
            "nhead": 4,
            "num_layers": 2,
            "dim_feedforward": 32,
            "dropout": 0.0,
            "hour_emb_dim": 4,
            "day_emb_dim": 2,
            "intensity_proj_dim": 8,
            "max_seq_len": 16,
        }
    }


def _build_transformer_binary_covariate_config(
    d_model: int = 16,
    prediction_mode: str = "residual",
) -> dict:
    config = _build_transformer_config("transformer_covariates_binary", d_model=d_model)
    config["model"].update(
        {
            "num_numeric_features": 4,
            "categorical_cardinalities": [5, 3],
            "categorical_embedding_dim": 3,
            "covariate_hidden_dim": 16,
            "covariate_output_dim": 8,
            "fusion_hidden_dim": 12,
            "fusion_dropout": 0.0,
            "prediction_mode": prediction_mode,
            "zero_init_residual": True,
        }
    )
    return config


def test_initialize_model_from_checkpoint_gru_to_gru(tmp_path: Path) -> None:
    src = build_model(_build_config("gru"))
    src_path = tmp_path / "gru.pt"
    torch.save({"model_state_dict": src.state_dict()}, src_path)

    dst = build_model(_build_config("gru"))
    summary = initialize_model_from_checkpoint(dst, src_path, device=torch.device("cpu"), strict=False)

    assert summary.applied
    assert summary.loaded_tensor_count == summary.source_tensor_count
    assert summary.skipped_missing_count == 0
    assert summary.skipped_shape_count == 0


def test_initialize_model_from_checkpoint_gru_to_lstm_partial(tmp_path: Path) -> None:
    src = build_model(_build_config("gru"))
    src_path = tmp_path / "gru.pt"
    torch.save({"model_state_dict": src.state_dict()}, src_path)

    dst = build_model(_build_config("lstm"))
    summary = initialize_model_from_checkpoint(dst, src_path, device=torch.device("cpu"), strict=False)

    assert summary.applied
    assert summary.loaded_tensor_count > 0
    assert summary.loaded_tensor_count < summary.source_tensor_count
    assert summary.skipped_shape_count > 0


def test_initialize_model_from_legacy_gru_key_prefix(tmp_path: Path) -> None:
    src = build_model(_build_config("gru"))
    legacy_state = {k.replace("recurrent.", "gru."): v for k, v in src.state_dict().items()}
    src_path = tmp_path / "legacy_gru.pt"
    torch.save({"model_state_dict": legacy_state}, src_path)

    dst = build_model(_build_config("gru"))
    summary = initialize_model_from_checkpoint(dst, src_path, device=torch.device("cpu"), strict=False)

    assert summary.applied
    assert summary.loaded_tensor_count == summary.source_tensor_count
    assert summary.skipped_missing_count == 0
    assert summary.skipped_shape_count == 0


def test_initialize_model_from_checkpoint_gru_to_gru_covariates_preserves_new_modules(
    tmp_path: Path,
) -> None:
    src = build_model(_build_config("gru"))
    src_path = tmp_path / "gru.pt"
    torch.save({"model_state_dict": src.state_dict()}, src_path)

    dst = build_model(_build_covariate_config())
    fusion_before = dst.fusion_mlp[0].weight.detach().clone()
    encoder_before = dst.covariate_encoder[0].weight.detach().clone()

    summary = initialize_model_from_checkpoint(dst, src_path, device=torch.device("cpu"), strict=False)

    assert summary.applied
    assert summary.loaded_tensor_count == summary.source_tensor_count
    assert summary.target_tensor_count > summary.source_tensor_count
    assert summary.untouched_target_count > 0
    assert summary.skipped_missing_count == 0
    assert summary.skipped_shape_count == 0
    assert torch.allclose(dst.hour_embedding.weight, src.hour_embedding.weight)
    assert torch.allclose(dst.recurrent.weight_ih_l0, src.recurrent.weight_ih_l0)
    assert torch.allclose(dst.head.weight, src.head.weight)
    assert torch.allclose(dst.fusion_mlp[0].weight, fusion_before)
    assert torch.allclose(dst.covariate_encoder[0].weight, encoder_before)


def test_initialize_model_from_checkpoint_gru_to_gru_binary_skips_classifier_head(tmp_path: Path) -> None:
    src = build_model(_build_config("gru"))
    src_path = tmp_path / "gru.pt"
    torch.save({"model_state_dict": src.state_dict()}, src_path)

    dst = build_model(_build_binary_config())
    classifier_before = dst.classifier.weight.detach().clone()

    summary = initialize_model_from_checkpoint(dst, src_path, device=torch.device("cpu"), strict=False)

    assert summary.applied
    assert summary.loaded_tensor_count < summary.target_tensor_count
    assert summary.untouched_target_count > 0
    assert summary.skipped_missing_count > 0
    assert torch.allclose(dst.hour_embedding.weight, src.hour_embedding.weight)
    assert torch.allclose(dst.recurrent.weight_ih_l0, src.recurrent.weight_ih_l0)
    assert torch.allclose(dst.classifier.weight, classifier_before)


def test_initialize_model_from_checkpoint_gru_binary_to_gru_covariates_binary_preserves_new_modules(
    tmp_path: Path,
) -> None:
    src = build_model(_build_binary_config())
    src_path = tmp_path / "gru_binary.pt"
    torch.save({"model_state_dict": src.state_dict()}, src_path)

    dst = build_model(_build_binary_covariate_config())
    fusion_before = dst.fusion_mlp[0].weight.detach().clone()
    encoder_before = dst.covariate_encoder[0].weight.detach().clone()
    assert dst.classifier is not None
    classifier_before = dst.classifier.weight.detach().clone()

    summary = initialize_model_from_checkpoint(dst, src_path, device=torch.device("cpu"), strict=False)

    assert summary.applied
    assert summary.loaded_tensor_count == summary.source_tensor_count
    assert summary.target_tensor_count > summary.source_tensor_count
    assert summary.untouched_target_count > 0
    assert summary.skipped_missing_count == 0
    assert summary.skipped_shape_count == 0
    assert torch.allclose(dst.hour_embedding.weight, src.hour_embedding.weight)
    assert torch.allclose(dst.recurrent.weight_ih_l0, src.recurrent.weight_ih_l0)
    assert torch.allclose(dst.classifier.weight, src.classifier.weight)
    assert not torch.allclose(dst.classifier.weight, classifier_before)
    assert torch.allclose(dst.fusion_mlp[0].weight, fusion_before)
    assert torch.allclose(dst.covariate_encoder[0].weight, encoder_before)


def test_initialize_model_from_checkpoint_transformer_binary_to_transformer_covariates_binary_preserves_new_modules(
    tmp_path: Path,
) -> None:
    src = build_model(_build_transformer_config())
    src_path = tmp_path / "transformer_binary.pt"
    torch.save({"model_state_dict": src.state_dict()}, src_path)

    dst = build_model(_build_transformer_binary_covariate_config())
    fusion_before = dst.fusion_mlp[0].weight.detach().clone()
    encoder_before = dst.covariate_encoder[0].weight.detach().clone()
    assert dst.classifier is not None
    classifier_before = dst.classifier.weight.detach().clone()

    summary = initialize_model_from_checkpoint(dst, src_path, device=torch.device("cpu"), strict=False)

    assert summary.applied
    assert summary.loaded_tensor_count == summary.source_tensor_count
    assert summary.target_tensor_count > summary.source_tensor_count
    assert summary.untouched_target_count > 0
    assert summary.skipped_missing_count == 0
    assert summary.skipped_shape_count == 0
    assert torch.allclose(dst.hour_embedding.weight, src.hour_embedding.weight)
    assert torch.allclose(dst.intensity_projection.weight, src.intensity_projection.weight)
    assert torch.allclose(dst.encoder.layers[0].linear1.weight, src.encoder.layers[0].linear1.weight)
    assert torch.allclose(dst.classifier.weight, src.classifier.weight)
    assert not torch.allclose(dst.classifier.weight, classifier_before)
    assert torch.allclose(dst.fusion_mlp[0].weight, fusion_before)
    assert torch.allclose(dst.covariate_encoder[0].weight, encoder_before)
