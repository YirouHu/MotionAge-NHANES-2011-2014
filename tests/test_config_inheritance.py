from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.utils.config import load_yaml_config


def _write_yaml(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def test_load_yaml_config_inherits_windowing_and_wearable_model_keys(tmp_path: Path) -> None:
    anchor_dir = tmp_path / "anchor_run"
    checkpoint_path = anchor_dir / "checkpoints" / "best_model.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_bytes(b"")

    _write_yaml(
        anchor_dir / "config.yaml",
        {
            "windowing": {
                "seq_len": 2016,
                "stride_ratio": 0.5,
                "target_mode": "participant",
                "min_attention_ratio": 0.3,
            },
            "model": {
                "hidden_size": 256,
                "num_layers": 3,
                "dropout": 0.21,
                "hour_emb_dim": 16,
                "day_emb_dim": 8,
            },
        },
    )

    config_path = tmp_path / "cfg.yaml"
    _write_yaml(
        config_path,
        {
            "experiment": {
                "init_checkpoint": str(checkpoint_path),
                "inherit_from_anchor": {
                    "windowing": True,
                    "model_keys": [
                        "hidden_size",
                        "num_layers",
                        "dropout",
                        "hour_emb_dim",
                        "day_emb_dim",
                    ],
                },
            },
            "model": {
                "type": "gru_covariates",
                "categorical_embedding_dim": 4,
            },
        },
    )

    loaded = load_yaml_config(config_path)

    assert loaded["windowing"] == {
        "seq_len": 2016,
        "stride_ratio": 0.5,
        "target_mode": "participant",
        "min_attention_ratio": 0.3,
    }
    assert loaded["model"]["hidden_size"] == 256
    assert loaded["model"]["num_layers"] == 3
    assert loaded["model"]["dropout"] == 0.21
    assert loaded["model"]["hour_emb_dim"] == 16
    assert loaded["model"]["day_emb_dim"] == 8
    assert loaded["model"]["categorical_embedding_dim"] == 4


def test_load_yaml_config_raises_on_anchor_inheritance_conflict(tmp_path: Path) -> None:
    anchor_dir = tmp_path / "anchor_run"
    checkpoint_path = anchor_dir / "checkpoints" / "best_model.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_bytes(b"")

    _write_yaml(
        anchor_dir / "config.yaml",
        {
            "windowing": {"seq_len": 2016, "stride_ratio": 0.5},
            "model": {"hidden_size": 256, "num_layers": 3, "dropout": 0.21, "hour_emb_dim": 16, "day_emb_dim": 8},
        },
    )

    config_path = tmp_path / "cfg_conflict.yaml"
    _write_yaml(
        config_path,
        {
            "experiment": {
                "init_checkpoint": str(checkpoint_path),
                "inherit_from_anchor": {
                    "windowing": True,
                    "model_keys": ["hidden_size", "num_layers", "dropout", "hour_emb_dim", "day_emb_dim"],
                },
            },
            "windowing": {"seq_len": 1008},
            "model": {"type": "gru_covariates", "hidden_size": 128},
        },
    )

    with pytest.raises(ValueError, match="conflict"):
        load_yaml_config(config_path)


def test_load_yaml_config_resolves_init_checkpoint_relative_to_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project_dir = tmp_path / "project"
    config_dir = project_dir / "configs"
    checkpoint_path = project_dir / "runs" / "anchor" / "checkpoints" / "best_model.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_bytes(b"")

    config_path = config_dir / "cfg.yaml"
    _write_yaml(
        config_path,
        {
            "experiment": {
                "init_checkpoint": "../runs/anchor/checkpoints/best_model.pt",
            },
        },
    )

    monkeypatch.chdir(tmp_path)
    loaded = load_yaml_config(config_path)

    assert loaded["experiment"]["init_checkpoint"] == str(checkpoint_path.resolve())


@pytest.mark.parametrize("model_type", ["gru_covariates", "transformer_covariates_binary"])
def test_load_yaml_config_validates_wearable_data_contract_for_covariate_models(
    tmp_path: Path,
    model_type: str,
) -> None:
    anchor_dir = tmp_path / "anchor_run"
    checkpoint_path = anchor_dir / "checkpoints" / "best_model.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_bytes(b"")

    _write_yaml(
        anchor_dir / "config.yaml",
        {
            "data": {
                "feature_columns": ["intensity_mean", "PAXHOUR", "PAXDAY", "attention_flag"],
                "normalize_intensity": True,
            },
            "windowing": {"seq_len": 2016},
            "model": {
                "hidden_size": 256,
                "num_layers": 3,
                "dropout": 0.21,
                "hour_emb_dim": 16,
                "day_emb_dim": 8,
            },
        },
    )

    config_path = tmp_path / "cfg_conflict_data.yaml"
    _write_yaml(
        config_path,
        {
            "experiment": {
                "init_checkpoint": str(checkpoint_path),
                "inherit_from_anchor": {
                    "windowing": True,
                    "model_keys": ["hidden_size", "num_layers", "dropout", "hour_emb_dim", "day_emb_dim"],
                },
            },
            "data": {
                "feature_columns": ["PAXHOUR", "intensity_mean", "PAXDAY", "attention_flag"],
                "normalize_intensity": True,
            },
            "model": {"type": model_type},
        },
    )

    with pytest.raises(ValueError, match="feature_columns"):
        load_yaml_config(config_path)
