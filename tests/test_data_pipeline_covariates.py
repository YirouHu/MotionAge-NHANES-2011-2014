"""Unit tests for covariate-aware data pipeline behavior."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.training.data_pipeline import (
    apply_data_artifacts_to_config,
    build_all_dataloaders,
    save_data_artifacts,
)


def test_build_all_dataloaders_attaches_split_fitted_covariates_and_saves_artifact(tmp_path: Path) -> None:
    covariate_path = tmp_path / "nhanes_covariates.parquet"
    covariates = pd.DataFrame(
        {
            "SEQN": [1, 3],
            "BMXBMI": [22.0, 31.0],
            "BMXWAIST": [80.0, 95.0],
            "BPXDI": [70.0, 78.0],
            "BPXSY": [118.0, 135.0],
            "INDHHINC": [3, 5],
            "RIAGENDR": [1, 2],
        }
    )
    covariates.to_parquet(covariate_path, index=False)

    rows: list[dict[str, float | int]] = []
    for participant_id, age in [(1, 41.0), (2, 52.0), (3, 63.0)]:
        for paxn in range(4):
            rows.append(
                {
                    "SEQN": participant_id,
                    "intensity_mean": float(participant_id * 10 + paxn),
                    "PAXHOUR": paxn,
                    "PAXDAY": 1,
                    "PAXMINUT": 0,
                    "PAXN": paxn,
                    "attention_flag": 1.0,
                    "RIDAGEYR": age,
                }
            )
    df = pd.DataFrame(rows)

    config = {
        "data": {
            "id_column": "SEQN",
            "feature_columns": ["intensity_mean", "PAXHOUR", "PAXDAY", "attention_flag"],
            "target_column": "RIDAGEYR",
            "normalize_intensity": False,
            "covariates": {
                "enabled": True,
                "parquet_path": str(covariate_path),
            },
        },
        "windowing": {
            "seq_len": 2,
            "stride_ratio": 0.5,
            "target_mode": "participant",
            "min_attention_ratio": 0.0,
        },
        "training": {
            "batch_size": 2,
            "num_workers": 0,
        },
    }
    id_splits = {
        "train": np.asarray([1]),
        "val": np.asarray([2]),
        "test": np.asarray([3]),
    }

    built = build_all_dataloaders(df, id_splits, config, device_is_cuda=False)

    train_arrays = built["arrays"]["train"]
    val_arrays = built["arrays"]["val"]
    assert train_arrays["static_num"].shape == (3, 4)
    assert train_arrays["static_cat"].shape == (3, 2)
    assert train_arrays["static_num_missing"].shape == (3, 4)
    assert np.all(train_arrays["static_num_missing"] == 0.0)

    assert val_arrays["static_num"].shape == (3, 4)
    assert np.all(val_arrays["static_num_missing"] == 1.0)
    assert np.all(val_arrays["static_cat"] == 0)

    batch = next(iter(built["loaders"]["train"]))
    assert set(batch.keys()) == {
        "intensity",
        "hour_idx",
        "day_idx",
        "mask",
        "static_num",
        "static_cat",
        "static_num_missing",
        "y",
    }

    output_dir = tmp_path / "run"
    written_paths = save_data_artifacts(built["artifacts"], output_dir)
    assert written_paths == [
        output_dir / "artifacts" / "static_covariates.yaml",
        output_dir / "artifacts" / "target_stats.yaml",
    ]

    saved_artifact = yaml.safe_load((output_dir / "artifacts" / "static_covariates.yaml").read_text(encoding="utf-8"))
    assert saved_artifact["numeric_columns"] == ["BMXBMI", "BMXWAIST", "BPXDI", "BPXSY"]
    assert saved_artifact["categorical_columns"] == ["INDHHINC", "RIAGENDR"]
    assert saved_artifact["participant_counts"] == {"train": 1, "val": 1, "test": 1}
    assert saved_artifact["participants_with_any_covariate"] == {"train": 1, "val": 0, "test": 1}

    saved_target_stats = yaml.safe_load((output_dir / "artifacts" / "target_stats.yaml").read_text(encoding="utf-8"))
    assert saved_target_stats["train"]["sample_count"] == 3


def test_build_all_dataloaders_uses_metadata_selected_columns_for_multilevel_artifact(tmp_path: Path) -> None:
    covariate_dir = tmp_path / "nhanes_covariates_l12"
    covariate_dir.mkdir()
    covariate_path = covariate_dir / "nhanes_covariates.parquet"
    metadata_path = covariate_dir / "metadata.yaml"

    covariates = pd.DataFrame(
        {
            "SEQN": [1, 3],
            "BMXBMI": [22.0, 31.0],
            "BMXWAIST": [80.0, 95.0],
            "BPXDI": [70.0, 78.0],
            "BPXSY": [118.0, 135.0],
            "INDHHINC": [3, 5],
            "RIAGENDR": [1, 2],
            "DIQ010": [1, 2],
            "MCQ010": [2, 1],
            "PAD020": [1, 1],
            "PAD200": [2, 2],
            "PAD320": [1, 2],
        }
    )
    covariates.to_parquet(covariate_path, index=False)
    metadata_path.write_text(
        yaml.safe_dump(
            {
                "selected_feature_levels": [1, 2],
                "selected_numeric_columns": ["BMXBMI", "BMXWAIST", "BPXDI", "BPXSY"],
                "selected_categorical_columns": [
                    "INDHHINC",
                    "RIAGENDR",
                    "DIQ010",
                    "MCQ010",
                    "PAD020",
                    "PAD200",
                    "PAD320",
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    rows: list[dict[str, float | int]] = []
    for participant_id, age in [(1, 41.0), (2, 52.0), (3, 63.0)]:
        for paxn in range(4):
            rows.append(
                {
                    "SEQN": participant_id,
                    "intensity_mean": float(participant_id * 10 + paxn),
                    "PAXHOUR": paxn,
                    "PAXDAY": 1,
                    "PAXMINUT": 0,
                    "PAXN": paxn,
                    "attention_flag": 1.0,
                    "RIDAGEYR": age,
                }
            )
    df = pd.DataFrame(rows)

    config = {
        "data": {
            "id_column": "SEQN",
            "feature_columns": ["intensity_mean", "PAXHOUR", "PAXDAY", "attention_flag"],
            "target_column": "RIDAGEYR",
            "normalize_intensity": False,
            "covariates": {
                "enabled": True,
                "parquet_path": str(covariate_path),
            },
        },
        "windowing": {
            "seq_len": 2,
            "stride_ratio": 0.5,
            "target_mode": "participant",
            "min_attention_ratio": 0.0,
        },
        "training": {
            "batch_size": 2,
            "num_workers": 0,
        },
    }
    id_splits = {
        "train": np.asarray([1]),
        "val": np.asarray([2]),
        "test": np.asarray([3]),
    }

    built = build_all_dataloaders(df, id_splits, config, device_is_cuda=False)
    train_arrays = built["arrays"]["train"]

    assert train_arrays["static_num"].shape == (3, 4)
    assert train_arrays["static_cat"].shape == (3, 7)
    assert built["artifacts"]["covariates"]["selected_feature_levels"] == [1, 2]
    assert built["artifacts"]["covariates"]["source_metadata_path"] == str(metadata_path)


def test_build_all_dataloaders_supports_numeric_only_covariates_and_eval_batch_size(tmp_path: Path) -> None:
    covariate_path = tmp_path / "nhanes_covariates_numeric_only.parquet"
    pd.DataFrame(
        {
            "SEQN": [1, 2, 3],
            "BMXBMI": [22.0, 31.0, 27.0],
        }
    ).to_parquet(covariate_path, index=False)

    rows: list[dict[str, float | int]] = []
    for participant_id, age in [(1, 41.0), (2, 52.0), (3, 63.0)]:
        for paxn in range(4):
            rows.append(
                {
                    "SEQN": participant_id,
                    "intensity_mean": float(participant_id * 10 + paxn),
                    "PAXHOUR": paxn,
                    "PAXDAY": 1,
                    "PAXMINUT": 0,
                    "PAXN": paxn,
                    "attention_flag": 1.0,
                    "RIDAGEYR": age,
                }
            )
    df = pd.DataFrame(rows)

    config = {
        "data": {
            "id_column": "SEQN",
            "feature_columns": ["intensity_mean", "PAXHOUR", "PAXDAY", "attention_flag"],
            "target_column": "RIDAGEYR",
            "normalize_intensity": False,
            "covariates": {
                "enabled": True,
                "parquet_path": str(covariate_path),
                "numeric_columns": ["BMXBMI"],
                "categorical_columns": [],
            },
        },
        "windowing": {
            "seq_len": 2,
            "stride_ratio": 0.5,
            "target_mode": "participant",
            "min_attention_ratio": 0.0,
        },
        "training": {
            "batch_size": 2,
            "eval_batch_size": 3,
            "num_workers": 0,
        },
    }
    id_splits = {
        "train": np.asarray([1]),
        "val": np.asarray([2]),
        "test": np.asarray([3]),
    }

    built = build_all_dataloaders(df, id_splits, config, device_is_cuda=False)

    train_arrays = built["arrays"]["train"]
    assert train_arrays["static_num"].shape == (3, 1)
    assert train_arrays["static_num_missing"].shape == (3, 1)
    assert train_arrays["static_cat"].shape == (3, 0)
    assert built["loaders"]["train"].batch_size == 2
    assert built["loaders"]["val"].batch_size == 3
    assert built["loaders"]["test"].batch_size == 3


def test_build_all_dataloaders_uses_metadata_subset_for_filtered_level3_artifact(tmp_path: Path) -> None:
    covariate_path = tmp_path / "nhanes_covariates_l3_filtered.parquet"
    metadata_path = tmp_path / "metadata_l3_filtered.yaml"
    pd.DataFrame(
        {
            "SEQN": [1, 3],
            "LBXGH": [5.2, 6.1],
            "LBXTC": [180.0, 205.0],
        }
    ).to_parquet(covariate_path, index=False)
    metadata_path.write_text(
        yaml.safe_dump(
            {
                "selected_feature_levels": [3],
                "selected_numeric_columns": ["LBXGH", "LBXTC"],
                "selected_categorical_columns": [],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    rows: list[dict[str, float | int]] = []
    for participant_id, age in [(1, 41.0), (2, 52.0), (3, 63.0)]:
        for paxn in range(4):
            rows.append(
                {
                    "SEQN": participant_id,
                    "intensity_mean": float(participant_id * 10 + paxn),
                    "PAXHOUR": paxn,
                    "PAXDAY": 1,
                    "PAXMINUT": 0,
                    "PAXN": paxn,
                    "attention_flag": 1.0,
                    "RIDAGEYR": age,
                }
            )
    df = pd.DataFrame(rows)

    config = {
        "data": {
            "id_column": "SEQN",
            "feature_columns": ["intensity_mean", "PAXHOUR", "PAXDAY", "attention_flag"],
            "target_column": "RIDAGEYR",
            "normalize_intensity": False,
            "covariates": {
                "enabled": True,
                "parquet_path": str(covariate_path),
                "metadata_path": str(metadata_path),
                "levels": [3],
            },
        },
        "windowing": {
            "seq_len": 2,
            "stride_ratio": 0.5,
            "target_mode": "participant",
            "min_attention_ratio": 0.0,
        },
        "training": {
            "batch_size": 2,
            "num_workers": 0,
        },
    }
    id_splits = {
        "train": np.asarray([1]),
        "val": np.asarray([2]),
        "test": np.asarray([3]),
    }

    built = build_all_dataloaders(df, id_splits, config, device_is_cuda=False)

    assert built["arrays"]["train"]["static_num"].shape == (3, 2)
    assert built["arrays"]["train"]["static_cat"].shape == (3, 0)
    assert built["artifacts"]["covariates"]["selected_feature_levels"] == [3]
    assert built["artifacts"]["covariates"]["numeric_columns"] == ["LBXGH", "LBXTC"]


@pytest.mark.parametrize("model_type", ["gru_covariates", "gru_covariates_binary", "transformer_covariates_binary"])
def test_apply_data_artifacts_to_config_injects_covariate_model_dims(tmp_path: Path, model_type: str) -> None:
    covariate_path = tmp_path / "nhanes_covariates_l1.parquet"
    metadata_path = tmp_path / "metadata_l1.yaml"
    pd.DataFrame(
        {
            "SEQN": [1, 2],
            "BMXBMI": [22.0, 31.0],
            "BMXWAIST": [80.0, 95.0],
            "BPXDI": [70.0, 78.0],
            "BPXSY": [118.0, 135.0],
            "INDHHINC": [3, 5],
            "RIAGENDR": [1, 2],
        }
    ).to_parquet(covariate_path, index=False)
    metadata_path.write_text(
        yaml.safe_dump(
            {
                "selected_feature_levels": [1],
                "selected_numeric_columns": ["BMXBMI", "BMXWAIST", "BPXDI", "BPXSY"],
                "selected_categorical_columns": ["INDHHINC", "RIAGENDR"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    rows: list[dict[str, float | int]] = []
    for participant_id, age in [(1, 41.0), (2, 52.0)]:
        for paxn in range(4):
            rows.append(
                {
                    "SEQN": participant_id,
                    "intensity_mean": float(participant_id * 10 + paxn),
                    "PAXHOUR": paxn,
                    "PAXDAY": 1,
                    "PAXMINUT": 0,
                    "PAXN": paxn,
                    "attention_flag": 1.0,
                    "RIDAGEYR": age,
                }
            )
    df = pd.DataFrame(rows)

    config = {
        "data": {
            "id_column": "SEQN",
            "feature_columns": ["intensity_mean", "PAXHOUR", "PAXDAY", "attention_flag"],
            "target_column": "RIDAGEYR",
            "normalize_intensity": False,
            "covariates": {
                "enabled": True,
                "parquet_path": str(covariate_path),
            },
        },
        "windowing": {
            "seq_len": 2,
            "stride_ratio": 0.5,
            "target_mode": "participant",
            "min_attention_ratio": 0.0,
        },
        "training": {
            "batch_size": 2,
            "num_workers": 0,
        },
        "model": (
            {
                "type": model_type,
                "d_model": 32,
                "nhead": 4,
                "num_layers": 2,
                "dim_feedforward": 64,
                "dropout": 0.0,
                "hour_emb_dim": 4,
                "day_emb_dim": 2,
                "intensity_proj_dim": 8,
                "max_seq_len": 2,
            }
            if model_type == "transformer_covariates_binary"
            else {
                "type": model_type,
                "hidden_size": 16,
                "num_layers": 1,
                "dropout": 0.0,
                "hour_emb_dim": 4,
                "day_emb_dim": 2,
            }
        ),
    }
    id_splits = {
        "train": np.asarray([1]),
        "val": np.asarray([2]),
        "test": np.asarray([], dtype=np.int64),
    }

    built = build_all_dataloaders(df, id_splits, config, device_is_cuda=False)
    hydrated = apply_data_artifacts_to_config(config, built["artifacts"])

    assert built["artifacts"]["covariates"]["source_metadata_path"] == str(metadata_path)
    assert hydrated["model"]["num_numeric_features"] == 4
    assert hydrated["model"]["categorical_cardinalities"] == [2, 2]
