"""Tests for exporting multi-level NHANES covariate artifacts."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

from scripts.data.prepare_nhanes_covariates import main


def test_prepare_nhanes_covariates_supports_multiple_levels(tmp_path: Path, monkeypatch) -> None:
    input_csv = tmp_path / "NHANES_filtered_final.csv"
    output_parquet = tmp_path / "nhanes_covariates_l12.parquet"
    metadata_path = tmp_path / "metadata_l12.yaml"

    raw = pd.DataFrame(
        {
            "SEQN": [1, 2],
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
    raw.to_csv(input_csv, index=False)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_nhanes_covariates.py",
            "--input-csv",
            str(input_csv),
            "--output-parquet",
            str(output_parquet),
            "--metadata-path",
            str(metadata_path),
            "--levels",
            "1",
            "2",
        ],
    )

    main()

    exported = pd.read_parquet(output_parquet)
    metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))

    assert exported.columns.tolist() == [
        "SEQN",
        "BMXBMI",
        "BMXWAIST",
        "BPXDI",
        "BPXSY",
        "INDHHINC",
        "RIAGENDR",
        "DIQ010",
        "MCQ010",
        "PAD020",
        "PAD200",
        "PAD320",
    ]
    assert metadata["selected_feature_levels"] == [1, 2]
    assert metadata["selected_numeric_columns"] == ["BMXBMI", "BMXWAIST", "BPXDI", "BPXSY"]
    assert metadata["selected_categorical_columns"] == [
        "INDHHINC",
        "RIAGENDR",
        "DIQ010",
        "MCQ010",
        "PAD020",
        "PAD200",
        "PAD320",
    ]
