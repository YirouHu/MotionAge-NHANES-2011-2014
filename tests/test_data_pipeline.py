"""Unit tests for split handling in the training data pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.training.data_pipeline import (
    apply_data_artifacts_to_config,
    build_all_dataloaders,
    save_data_artifacts,
    split_ids,
)


def _base_config(precomputed_dir: str | None = None, mode: str | None = None) -> dict:
    split_cfg = {
        "test_size": 0.2,
        "val_size": 0.25,
        "random_seed": 42,
    }
    if mode is not None:
        split_cfg["mode"] = mode
    if precomputed_dir is not None:
        split_cfg["precomputed_dir"] = precomputed_dir

    return {
        "data": {
            "id_column": "SEQN",
            "max_participants": None,
        },
        "split": split_cfg,
    }


def _build_df(ids: list[int]) -> pd.DataFrame:
    return pd.DataFrame({"SEQN": ids})


def _write_split_csv(split_dir: Path, split_name: str, ids: list[int]) -> None:
    pd.DataFrame({"SEQN": ids}).to_csv(split_dir / f"{split_name}_ids.csv", index=False)


def test_split_ids_uses_precomputed_csvs(tmp_path: Path) -> None:
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    _write_split_csv(split_dir, "train", [1, 2, 3])
    _write_split_csv(split_dir, "val", [4])
    _write_split_csv(split_dir, "test", [5, 6])
    (split_dir / "summary.json").write_text(json.dumps({"random_seed": 42}), encoding="utf-8")

    df = _build_df([1, 2, 3, 4, 5, 6])
    splits = split_ids(df, _base_config(precomputed_dir=str(split_dir), mode="precomputed"))

    assert splits["train"].tolist() == [1, 2, 3]
    assert splits["val"].tolist() == [4]
    assert splits["test"].tolist() == [5, 6]


def test_split_ids_rejects_max_participants_with_precomputed_splits(tmp_path: Path) -> None:
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    _write_split_csv(split_dir, "train", [1, 2, 3])
    _write_split_csv(split_dir, "val", [4])
    _write_split_csv(split_dir, "test", [5, 6])

    config = _base_config(precomputed_dir=str(split_dir), mode="precomputed")
    config["data"]["max_participants"] = 3

    with pytest.raises(ValueError, match="max_participants"):
        split_ids(_build_df([1, 2, 3, 4, 5, 6]), config)


def test_split_ids_rejects_precomputed_ids_missing_from_dataframe(tmp_path: Path) -> None:
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    _write_split_csv(split_dir, "train", [1, 2, 999])
    _write_split_csv(split_dir, "val", [4])
    _write_split_csv(split_dir, "test", [5, 6])

    with pytest.raises(ValueError, match="not present in the dataframe"):
        split_ids(
            _build_df([1, 2, 3, 4, 5, 6]),
            _base_config(precomputed_dir=str(split_dir), mode="precomputed"),
        )


def test_split_ids_runtime_mode_ignores_precomputed_dir(tmp_path: Path) -> None:
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    _write_split_csv(split_dir, "train", [999])
    _write_split_csv(split_dir, "val", [1000])
    _write_split_csv(split_dir, "test", [1001])

    df = _build_df([1, 2, 3, 4, 5, 6])
    splits = split_ids(df, _base_config(precomputed_dir=str(split_dir), mode="runtime"))

    assert sum(len(ids) for ids in splits.values()) == 6
    assert set(splits.keys()) == {"train", "val", "test"}


def test_split_ids_precomputed_mode_requires_directory() -> None:
    with pytest.raises(ValueError, match="split.mode=precomputed requires split.precomputed_dir"):
        split_ids(_build_df([1, 2, 3, 4]), _base_config(mode="precomputed"))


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


def test_apply_data_artifacts_to_config_sets_binary_pos_weight_from_train_targets() -> None:
    rows: list[dict[str, float | int]] = []
    for participant_id, target in [(1, 0), (2, 0), (3, 1)]:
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
                    "mortstat": target,
                }
            )
    df = pd.DataFrame(rows)

    config = {
        "task": {
            "type": "binary_classification",
        },
        "data": {
            "id_column": "SEQN",
            "feature_columns": ["intensity_mean", "PAXHOUR", "PAXDAY", "attention_flag"],
            "target_column": "mortstat",
            "target_source": "parquet",
            "normalize_intensity": False,
        },
        "windowing": {
            "seq_len": 2,
            "stride_ratio": 0.5,
            "target_mode": "participant",
            "min_attention_ratio": 0.0,
        },
        "training": {
            "batch_size": 2,
            "eval_batch_size": 2,
            "num_workers": 0,
        },
    }
    id_splits = {
        "train": np.asarray([1, 2, 3]),
        "val": np.asarray([1, 2]),
        "test": np.asarray([3]),
    }

    built = build_all_dataloaders(df, id_splits, config, device_is_cuda=False)
    hydrated = apply_data_artifacts_to_config(config, built["artifacts"])

    assert "target_stats" in built["artifacts"]
    train_stats = built["artifacts"]["target_stats"]["train"]
    assert train_stats["positive_count"] == 3
    assert train_stats["negative_count"] == 6
    assert hydrated["task"]["pos_weight"] == pytest.approx(2.0)
