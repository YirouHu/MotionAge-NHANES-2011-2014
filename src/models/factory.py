"""Model registry and factory utilities."""

from __future__ import annotations

from typing import Any, Callable

from torch import nn

from src.models.gru_binary import MaskedGRUClassifier
from src.models.gru_covariate_age import MaskedGRUCovariateRegressor
from src.models.gru_covariate_binary import MaskedGRUCovariateClassifier
from src.models.gru_age import MaskedGRURegressor
from src.models.lstm_age import MaskedLSTMRegressor
from src.models.transformer_binary import MaskedTransformerClassifier
from src.models.transformer_age import MaskedTransformerRegressor
from src.models.transformer_covariate_binary import MaskedTransformerCovariateClassifier

ModelBuilder = Callable[[dict[str, Any]], nn.Module]


def _extract_model_params(model_cfg: dict[str, Any]) -> dict[str, Any]:
    if "params" in model_cfg:
        params = model_cfg["params"]
        if not isinstance(params, dict):
            raise ValueError("model.params must be a dictionary when provided.")
        return params
    return {k: v for k, v in model_cfg.items() if k != "type"}


def _required_kwargs(model_cfg: dict[str, Any], required: tuple[str, ...]) -> dict[str, Any]:
    missing = [key for key in required if key not in model_cfg]
    if missing:
        raise KeyError(f"Missing model config key(s): {', '.join(missing)}")
    return {key: model_cfg[key] for key in required}


def _build_gru(model_cfg: dict[str, Any]) -> nn.Module:
    return MaskedGRURegressor(
        **_required_kwargs(model_cfg, ("hidden_size", "num_layers", "dropout", "hour_emb_dim", "day_emb_dim"))
    )


def _build_gru_binary(model_cfg: dict[str, Any]) -> nn.Module:
    return MaskedGRUClassifier(
        **_required_kwargs(model_cfg, ("hidden_size", "num_layers", "dropout", "hour_emb_dim", "day_emb_dim"))
    )


def _build_gru_covariates(model_cfg: dict[str, Any]) -> nn.Module:
    required = (
        "hidden_size",
        "num_layers",
        "dropout",
        "hour_emb_dim",
        "day_emb_dim",
        "num_numeric_features",
        "categorical_cardinalities",
    )
    optional_defaults = {
        "categorical_embedding_dim": 4,
        "covariate_hidden_dim": 64,
        "covariate_output_dim": 32,
        "fusion_hidden_dim": 64,
        "fusion_dropout": 0.1,
        "prediction_mode": "residual",
        "zero_init_residual": True,
    }
    kwargs = _required_kwargs(model_cfg, required)
    for key, default in optional_defaults.items():
        kwargs[key] = model_cfg.get(key, default)
    return MaskedGRUCovariateRegressor(**kwargs)


def _build_gru_covariates_binary(model_cfg: dict[str, Any]) -> nn.Module:
    required = (
        "hidden_size",
        "num_layers",
        "dropout",
        "hour_emb_dim",
        "day_emb_dim",
        "num_numeric_features",
        "categorical_cardinalities",
    )
    optional_defaults = {
        "categorical_embedding_dim": 4,
        "covariate_hidden_dim": 64,
        "covariate_output_dim": 32,
        "fusion_hidden_dim": 64,
        "fusion_dropout": 0.1,
        "prediction_mode": "late_fusion",
        "zero_init_residual": True,
    }
    kwargs = _required_kwargs(model_cfg, required)
    for key, default in optional_defaults.items():
        kwargs[key] = model_cfg.get(key, default)
    return MaskedGRUCovariateClassifier(**kwargs)


def _build_lstm(model_cfg: dict[str, Any]) -> nn.Module:
    return MaskedLSTMRegressor(
        **_required_kwargs(model_cfg, ("hidden_size", "num_layers", "dropout", "hour_emb_dim", "day_emb_dim"))
    )


def _build_transformer(model_cfg: dict[str, Any]) -> nn.Module:
    return MaskedTransformerRegressor(
        **_required_kwargs(
            model_cfg,
            (
                "d_model",
                "nhead",
                "num_layers",
                "dim_feedforward",
                "dropout",
                "hour_emb_dim",
                "day_emb_dim",
                "intensity_proj_dim",
                "max_seq_len",
            ),
        )
    )


def _build_transformer_binary(model_cfg: dict[str, Any]) -> nn.Module:
    return MaskedTransformerClassifier(
        **_required_kwargs(
            model_cfg,
            (
                "d_model",
                "nhead",
                "num_layers",
                "dim_feedforward",
                "dropout",
                "hour_emb_dim",
                "day_emb_dim",
                "intensity_proj_dim",
                "max_seq_len",
            ),
        )
    )


def _build_transformer_covariates_binary(model_cfg: dict[str, Any]) -> nn.Module:
    required = (
        "d_model",
        "nhead",
        "num_layers",
        "dim_feedforward",
        "dropout",
        "hour_emb_dim",
        "day_emb_dim",
        "intensity_proj_dim",
        "max_seq_len",
        "num_numeric_features",
        "categorical_cardinalities",
    )
    optional_defaults = {
        "categorical_embedding_dim": 4,
        "covariate_hidden_dim": 64,
        "covariate_output_dim": 32,
        "fusion_hidden_dim": 64,
        "fusion_dropout": 0.1,
        "prediction_mode": "late_fusion",
        "zero_init_residual": True,
    }
    kwargs = _required_kwargs(model_cfg, required)
    for key, default in optional_defaults.items():
        kwargs[key] = model_cfg.get(key, default)
    return MaskedTransformerCovariateClassifier(**kwargs)


_MODEL_REGISTRY: dict[str, ModelBuilder] = {
    "gru": _build_gru,
    "gru_binary": _build_gru_binary,
    "gru_covariates": _build_gru_covariates,
    "gru_covariates_binary": _build_gru_covariates_binary,
    "lstm": _build_lstm,
    "transformer": _build_transformer,
    "transformer_binary": _build_transformer_binary,
    "transformer_covariates_binary": _build_transformer_covariates_binary,
}


def list_available_model_types() -> tuple[str, ...]:
    """Return sorted available model type keys."""
    return tuple(sorted(_MODEL_REGISTRY.keys()))


def resolve_model_type(config: dict[str, Any]) -> str:
    """Resolve and validate model.type from config."""
    model_cfg = config.get("model")
    if not isinstance(model_cfg, dict):
        raise ValueError("Config must include a 'model' dictionary.")

    model_type = str(model_cfg.get("type", "gru")).lower()
    if model_type not in _MODEL_REGISTRY:
        available = ", ".join(list_available_model_types())
        raise ValueError(f"Unknown model.type '{model_type}'. Available: {available}")
    return model_type


def build_model(config: dict[str, Any]) -> nn.Module:
    """Instantiate a registered model from resolved config."""
    model_cfg = config["model"]
    model_type = resolve_model_type(config)
    params = _extract_model_params(model_cfg)
    return _MODEL_REGISTRY[model_type](params)
