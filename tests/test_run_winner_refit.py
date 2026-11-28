"""Unit tests for shared winner-refit helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.training.winner_refit import (
    _build_trainval_refit_splits,
    _resolve_final_refit_config,
    _resolve_winner_trial,
)


def test_resolve_winner_trial_prefers_binary_selection_summary(tmp_path: Path) -> None:
    tuning_dir = tmp_path / "tuning"
    tuning_dir.mkdir()
    (tuning_dir / "binary_model_selection_summary.json").write_text(
        json.dumps({"analysis_trial": 7}),
        encoding="utf-8",
    )
    (tuning_dir / "topk_eval_summary.json").write_text(
        json.dumps([{"rank": 1, "trial": 3}]),
        encoding="utf-8",
    )

    assert _resolve_winner_trial(tuning_dir, explicit_trial=None) == 7


def test_build_trainval_refit_splits_merges_train_and_val_without_duplicates() -> None:
    splits = {
        "train": np.asarray([5, 1, 3]),
        "val": np.asarray([3, 4]),
        "test": np.asarray([9, 8]),
    }

    merged = _build_trainval_refit_splits(splits)

    assert merged["train"].tolist() == [1, 3, 4, 5]
    assert merged["test"].tolist() == [8, 9]


def test_resolve_final_refit_config_requires_enabled_block() -> None:
    with pytest.raises(ValueError, match="top-level final_refit.enabled=true"):
        _resolve_final_refit_config({})


def test_resolve_final_refit_config_reads_yaml_style_block() -> None:
    resolved = _resolve_final_refit_config(
        {
            "final_refit": {
                "enabled": True,
                "run_after_tuning": True,
                "combine_train_val": True,
                "epochs": 18,
                "output_subdir": "winner_refit_trainval",
                "use_winner_threshold": True,
            }
        }
    )

    assert resolved == {
        "enabled": True,
        "run_after_tuning": True,
        "combine_train_val": True,
        "epochs": 18,
        "output_subdir": "winner_refit_trainval",
        "use_winner_threshold": True,
    }


def test_resolve_final_refit_config_defaults_run_after_tuning_true() -> None:
    resolved = _resolve_final_refit_config(
        {
            "final_refit": {
                "enabled": True,
                "combine_train_val": True,
                "epochs": 18,
                "output_subdir": "winner_refit_trainval",
                "use_winner_threshold": True,
            }
        }
    )

    assert resolved["run_after_tuning"] is True


def test_resolve_final_refit_config_returns_disabled_when_optional() -> None:
    assert _resolve_final_refit_config({}, require_enabled=False) == {
        "enabled": False,
        "run_after_tuning": False,
    }
