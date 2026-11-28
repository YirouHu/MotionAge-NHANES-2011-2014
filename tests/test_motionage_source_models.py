from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

import pytest

from src.analysis.motionage import source_models


def test_export_participant_predictions_accepts_winner_refit_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_export(analysis_config: dict[str, object], *, analysis_config_path: Path, adapter_name: str):
        calls.append(adapter_name)
        return object(), {"adapter": adapter_name}

    monkeypatch.setattr(source_models, "_export_winner_refit_binary", fake_export)

    for adapter in ("winner_refit_binary", "gru_winner_refit_binary", "transformer_winner_refit_binary"):
        participant_table, source_info = source_models.export_participant_predictions(
            {"source_model": {"adapter": adapter}, "participant_predictions": {}},
            analysis_config_path=Path("/tmp/motionage.yaml"),
        )
        assert source_info["adapter"] == adapter
        assert participant_table is not None

    assert calls == [
        "winner_refit_binary",
        "gru_winner_refit_binary",
        "transformer_winner_refit_binary",
    ]


def test_export_participant_predictions_routes_baseline_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    called = {"baseline": False}

    def fake_export(analysis_config: dict[str, object], *, analysis_config_path: Path):
        called["baseline"] = True
        return object(), {"adapter": "covariate_baseline_logreg_manifest"}

    monkeypatch.setattr(source_models, "_export_covariate_baseline_logreg_manifest", fake_export)

    _participant_table, source_info = source_models.export_participant_predictions(
        {"source_model": {"adapter": "covariate_baseline_logreg_manifest"}, "participant_predictions": {}},
        analysis_config_path=Path("/tmp/motionage.yaml"),
    )

    assert called["baseline"] is True
    assert source_info["adapter"] == "covariate_baseline_logreg_manifest"


def test_export_participant_predictions_rejects_unknown_adapter() -> None:
    with pytest.raises(ValueError, match="Unsupported source_model.adapter"):
        source_models.export_participant_predictions(
            {"source_model": {"adapter": "unknown_adapter"}, "participant_predictions": {}},
            analysis_config_path=Path("/tmp/motionage.yaml"),
        )


def test_build_winner_refit_export_layout_supports_train_test_only() -> None:
    adapter_splits, export_map, preprocessing_fit_partition = source_models._build_winner_refit_export_layout(
        {"train": np.asarray([5, 1, 3]), "test": np.asarray([9, 8])}
    )

    assert set(adapter_splits.keys()) == {"train", "test"}
    assert export_map == {"train": "train", "test": "test"}
    assert preprocessing_fit_partition == "train"


def test_build_winner_refit_export_layout_preserves_validation_when_present() -> None:
    adapter_splits, export_map, preprocessing_fit_partition = source_models._build_winner_refit_export_layout(
        {"train": np.asarray([1, 2]), "val": np.asarray([3]), "test": np.asarray([4])}
    )

    assert set(adapter_splits.keys()) == {"train", "train_source", "validation", "test"}
    assert export_map == {"train": "train_source", "validation": "validation", "test": "test"}
    assert preprocessing_fit_partition == "train+validation"


def test_load_stage1_source_splits_supports_precomputed_train_test_only(tmp_path: Path) -> None:
    fold_dir = tmp_path / "fold_0"
    fold_dir.mkdir()
    pd.DataFrame({"SEQN": [5, 1, 3]}).to_csv(fold_dir / "train_ids.csv", index=False)
    pd.DataFrame({"SEQN": [9, 8]}).to_csv(fold_dir / "test_ids.csv", index=False)

    loaded = source_models._load_stage1_source_splits(
        pd.DataFrame({"SEQN": [1, 3, 5, 8, 9]}),
        {
            "split": {
                "mode": "precomputed",
                "precomputed_dir": str(fold_dir),
            },
            "data": {
                "id_column": "SEQN",
            },
        },
    )

    assert set(loaded.keys()) == {"train", "test"}
    assert loaded["train"].tolist() == [5, 1, 3]
    assert loaded["test"].tolist() == [9, 8]
