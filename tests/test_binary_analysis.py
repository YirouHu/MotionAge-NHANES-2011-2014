from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.training.binary_analysis import write_binary_analysis_artifacts


def test_write_binary_analysis_artifacts_writes_val_roc_curve(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "src.training.binary_analysis.prepare_binary_split_probabilities",
        lambda *args, **kwargs: {
            "train": (np.asarray([0.1, 0.8, 0.4]), np.asarray([0, 1, 0])),
            "val": (np.asarray([0.2, 0.7, 0.9]), np.asarray([0, 1, 1])),
            "test": (np.asarray([0.3, 0.6, 0.5]), np.asarray([0, 1, 0])),
        },
    )

    paths = write_binary_analysis_artifacts(
        model=torch.nn.Identity(),
        loaders={},
        arrays={},
        device=torch.device("cpu"),
        metrics_dir=tmp_path,
        probability_meta={"analysis_scope": "unit_test"},
        threshold_context={"analysis_scope": "unit_test"},
    )

    roc_path = paths["val_roc_curve"]
    assert roc_path.exists()
    lines = roc_path.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0] == "fpr,tpr,threshold"

    threshold_payload = json.loads((tmp_path / "binary_threshold_analysis.json").read_text(encoding="utf-8"))
    assert threshold_payload["validation_roc_curve_file"] == str(roc_path)


def test_write_binary_analysis_artifacts_exports_participant_predictions(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "src.training.binary_analysis.prepare_binary_split_prediction_frames",
        lambda *args, **kwargs: {
            "train": pd.DataFrame(
                {
                    "id": [1, 2],
                    "target": [0, 1],
                    "probability": [0.2, 0.8],
                    "split": ["train", "train"],
                }
            ),
            "test": pd.DataFrame(
                {
                    "id": [4],
                    "target": [0],
                    "probability": [0.4],
                    "split": ["test"],
                }
            ),
        },
    )

    paths = write_binary_analysis_artifacts(
        model=torch.nn.Identity(),
        loaders={},
        arrays={},
        device=torch.device("cpu"),
        metrics_dir=tmp_path,
        export_participant_predictions=True,
        participant_id_column="SEQN",
    )

    exported = pd.read_csv(paths["participant_predictions"])
    assert list(exported.columns) == [
        "SEQN",
        "split",
        "target",
        "probability",
    ]
