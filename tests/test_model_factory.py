"""Unit tests for model factory and recurrent model wiring."""

from __future__ import annotations

import copy

import pytest
import torch

from src.models.factory import build_model
from src.models.gru_binary import MaskedGRUClassifier
from src.models.gru_covariate_age import MaskedGRUCovariateRegressor
from src.models.gru_covariate_binary import MaskedGRUCovariateClassifier
from src.models.gru_age import MaskedGRURegressor
from src.models.lstm_age import MaskedLSTMRegressor
from src.models.transformer_binary import MaskedTransformerClassifier
from src.models.transformer_age import MaskedTransformerRegressor
from src.models.transformer_covariate_binary import MaskedTransformerCovariateClassifier


def _base_config() -> dict:
    return {
        "model": {
            "hidden_size": 16,
            "num_layers": 2,
            "dropout": 0.1,
            "hour_emb_dim": 4,
            "day_emb_dim": 2,
        }
    }


def _covariate_config() -> dict:
    config = _base_config()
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


def _binary_covariate_config(prediction_mode: str = "late_fusion") -> dict:
    config = _base_config()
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


def _transformer_config(model_type: str = "transformer") -> dict:
    return {
        "model": {
            "type": model_type,
            "d_model": 32,
            "nhead": 4,
            "num_layers": 2,
            "dim_feedforward": 64,
            "dropout": 0.1,
            "hour_emb_dim": 4,
            "day_emb_dim": 2,
            "intensity_proj_dim": 8,
            "max_seq_len": 32,
        }
    }


def _transformer_binary_covariate_config(prediction_mode: str = "late_fusion") -> dict:
    config = _transformer_config(model_type="transformer_covariates_binary")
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


def test_build_model_defaults_to_gru() -> None:
    model = build_model(_base_config())
    assert isinstance(model, MaskedGRURegressor)


def test_build_model_lstm() -> None:
    config = _base_config()
    config["model"]["type"] = "lstm"
    model = build_model(config)
    assert isinstance(model, MaskedLSTMRegressor)


def test_build_model_gru_binary() -> None:
    config = _base_config()
    config["model"]["type"] = "gru_binary"
    model = build_model(config)
    assert isinstance(model, MaskedGRUClassifier)


@pytest.mark.parametrize("model_type", ["gru", "gru_binary", "lstm"])
def test_recurrent_models_forward_shape(model_type: str) -> None:
    config = _base_config()
    config["model"]["type"] = model_type
    model = build_model(config)

    batch_size, seq_len = 3, 12
    output = model(
        intensity=torch.rand(batch_size, seq_len),
        hour_idx=torch.randint(low=0, high=24, size=(batch_size, seq_len)),
        day_idx=torch.randint(low=0, high=7, size=(batch_size, seq_len)),
        mask=torch.ones(batch_size, seq_len),
    )

    assert output.shape == (batch_size,)


def test_build_model_transformer() -> None:
    model = build_model(_transformer_config())
    assert isinstance(model, MaskedTransformerRegressor)


def test_build_model_transformer_binary() -> None:
    model = build_model(_transformer_config(model_type="transformer_binary"))
    assert isinstance(model, MaskedTransformerClassifier)


def test_build_model_gru_covariates() -> None:
    model = build_model(_covariate_config())
    assert isinstance(model, MaskedGRUCovariateRegressor)


def test_build_model_gru_covariates_binary() -> None:
    model = build_model(_binary_covariate_config())
    assert isinstance(model, MaskedGRUCovariateClassifier)


def test_build_model_transformer_covariates_binary() -> None:
    model = build_model(_transformer_binary_covariate_config())
    assert isinstance(model, MaskedTransformerCovariateClassifier)


@pytest.mark.parametrize("model_type", ["transformer", "transformer_binary"])
def test_transformer_family_does_not_treat_mask_as_padding(
    monkeypatch: pytest.MonkeyPatch,
    model_type: str,
) -> None:
    model = build_model(_transformer_config(model_type=model_type))
    captured: dict[str, object] = {}

    original_forward = model.encoder.forward

    def spy_forward(*args, **kwargs):  # type: ignore[no-untyped-def]
        captured["kwargs"] = dict(kwargs)
        return original_forward(*args, **kwargs)

    monkeypatch.setattr(model.encoder, "forward", spy_forward)

    batch_size, seq_len = 2, 8
    output = model(
        intensity=torch.rand(batch_size, seq_len),
        hour_idx=torch.randint(low=0, high=24, size=(batch_size, seq_len)),
        day_idx=torch.randint(low=0, high=7, size=(batch_size, seq_len)),
        mask=torch.tensor([[1, 1, 1, 0, 0, 1, 1, 1], [1, 0, 1, 0, 1, 0, 1, 1]], dtype=torch.float32),
    )

    assert output.shape == (batch_size,)
    kwargs = captured["kwargs"]
    assert "src_key_padding_mask" not in kwargs


def test_transformer_covariates_binary_does_not_treat_mask_as_padding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = build_model(_transformer_binary_covariate_config())
    captured: dict[str, object] = {}

    original_forward = model.encoder.forward

    def spy_forward(*args, **kwargs):  # type: ignore[no-untyped-def]
        captured["kwargs"] = dict(kwargs)
        return original_forward(*args, **kwargs)

    monkeypatch.setattr(model.encoder, "forward", spy_forward)

    batch_size, seq_len = 2, 8
    output = model(
        intensity=torch.rand(batch_size, seq_len),
        hour_idx=torch.randint(low=0, high=24, size=(batch_size, seq_len)),
        day_idx=torch.randint(low=0, high=7, size=(batch_size, seq_len)),
        mask=torch.tensor([[1, 1, 0, 1, 0, 1, 1, 1], [1, 0, 1, 1, 1, 0, 1, 1]], dtype=torch.float32),
        static_num=torch.rand(batch_size, 4),
        static_cat=torch.randint(low=0, high=3, size=(batch_size, 2)),
        static_num_missing=torch.zeros(batch_size, 4),
    )

    assert output.shape == (batch_size,)
    kwargs = captured["kwargs"]
    assert "src_key_padding_mask" not in kwargs


@pytest.mark.parametrize("model_type", ["gru", "gru_binary", "lstm", "transformer", "transformer_binary"])
def test_model_forward_shape(model_type: str) -> None:
    if model_type in {"transformer", "transformer_binary"}:
        config = _transformer_config(model_type=model_type)
        config["model"]["max_seq_len"] = 16
    else:
        config = _base_config()
        config["model"]["type"] = model_type
    model = build_model(config)

    batch_size, seq_len = 3, 12
    output = model(
        intensity=torch.rand(batch_size, seq_len),
        hour_idx=torch.randint(low=0, high=24, size=(batch_size, seq_len)),
        day_idx=torch.randint(low=0, high=7, size=(batch_size, seq_len)),
        mask=torch.ones(batch_size, seq_len),
    )

    assert output.shape == (batch_size,)


def test_gru_covariates_forward_shape() -> None:
    model = build_model(_covariate_config())

    batch_size, seq_len = 3, 12
    output = model(
        intensity=torch.rand(batch_size, seq_len),
        hour_idx=torch.randint(low=0, high=24, size=(batch_size, seq_len)),
        day_idx=torch.randint(low=0, high=7, size=(batch_size, seq_len)),
        mask=torch.ones(batch_size, seq_len),
        static_num=torch.rand(batch_size, 4),
        static_cat=torch.randint(low=0, high=3, size=(batch_size, 2)),
        static_num_missing=torch.zeros(batch_size, 4),
    )

    assert output.shape == (batch_size,)


@pytest.mark.parametrize("prediction_mode", ["late_fusion", "residual"])
def test_gru_covariates_binary_forward_shape(prediction_mode: str) -> None:
    model = build_model(_binary_covariate_config(prediction_mode=prediction_mode))

    batch_size, seq_len = 3, 12
    output = model(
        intensity=torch.rand(batch_size, seq_len),
        hour_idx=torch.randint(low=0, high=24, size=(batch_size, seq_len)),
        day_idx=torch.randint(low=0, high=7, size=(batch_size, seq_len)),
        mask=torch.ones(batch_size, seq_len),
        static_num=torch.rand(batch_size, 4),
        static_cat=torch.randint(low=0, high=3, size=(batch_size, 2)),
        static_num_missing=torch.zeros(batch_size, 4),
    )

    assert output.shape == (batch_size,)


@pytest.mark.parametrize("prediction_mode", ["late_fusion", "residual"])
def test_transformer_covariates_binary_forward_shape(prediction_mode: str) -> None:
    model = build_model(_transformer_binary_covariate_config(prediction_mode=prediction_mode))

    batch_size, seq_len = 3, 12
    output = model(
        intensity=torch.rand(batch_size, seq_len),
        hour_idx=torch.randint(low=0, high=24, size=(batch_size, seq_len)),
        day_idx=torch.randint(low=0, high=7, size=(batch_size, seq_len)),
        mask=torch.ones(batch_size, seq_len),
        static_num=torch.rand(batch_size, 4),
        static_cat=torch.randint(low=0, high=3, size=(batch_size, 2)),
        static_num_missing=torch.zeros(batch_size, 4),
    )

    assert output.shape == (batch_size,)


def test_unknown_model_type_raises() -> None:
    config = _base_config()
    config["model"]["type"] = "unknown"
    with pytest.raises(ValueError, match="Unknown model.type"):
        build_model(config)


def test_model_params_nested_config_is_supported() -> None:
    config = {
        "model": {
            "type": "lstm",
            "params": copy.deepcopy(_base_config()["model"]),
        }
    }
    model = build_model(config)
    assert isinstance(model, MaskedLSTMRegressor)
