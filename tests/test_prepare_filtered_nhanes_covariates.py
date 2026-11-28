"""Tests for exporting filtered NHANES covariate artifacts."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

from scripts.data.prepare_filtered_nhanes_covariates import main


def test_prepare_filtered_nhanes_covariates_writes_selected_subset(tmp_path: Path, monkeypatch) -> None:
    input_csv = tmp_path / "NHANES_filtered_final.csv"
    output_parquet = tmp_path / "nhanes_covariates_l3_filtered.parquet"
    metadata_path = tmp_path / "metadata_l3_filtered.yaml"
    selection_csv = tmp_path / "selection_l3_filtered.csv"

    raw = pd.DataFrame(
        {
            "SEQN": [1, 2, 3, 4, 5],
            "RIDAGEYR": [20, 30, 40, 50, 60],
            "DRXTMAGN": [1, 2, 3, 4, 5],
            "DRXTFIBE": [5, 4, 3, 2, 1],
            "LBXCRP": [0.1, 0.2, 0.4, 0.8, 1.6],
            "LBXWBCSI": [1.0, None, None, None, None],
        }
    )
    raw.to_csv(input_csv, index=False)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_filtered_nhanes_covariates.py",
            "--input-csv",
            str(input_csv),
            "--output-parquet",
            str(output_parquet),
            "--metadata-path",
            str(metadata_path),
            "--selection-csv",
            str(selection_csv),
            "--levels",
            "3",
            "--max-missing-rate",
            "0.2",
            "--min-abs-spearman",
            "0.25",
        ],
    )

    main()

    exported = pd.read_parquet(output_parquet)
    metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    selection = pd.read_csv(selection_csv)

    assert exported.columns.tolist()[0] == "SEQN"
    assert set(exported.columns.tolist()[1:]) == {"LBXCRP", "DRXTMAGN", "DRXTFIBE"}
    assert metadata["selected_feature_levels"] == [3]
    assert set(metadata["selected_numeric_columns"]) == {"LBXCRP", "DRXTMAGN", "DRXTFIBE"}
    assert metadata["selected_categorical_columns"] == []
    assert metadata["selection_rule"] == {
        "max_missing_rate": 0.2,
        "min_abs_spearman_age": 0.25,
        "top_k": None,
        "target_column": "RIDAGEYR",
    }
    assert metadata["review_scope"] == {
        "wearable_parquet": None,
        "wearable_cohort_size": None,
    }
    assert selection.loc[selection["feature"] == "LBXWBCSI", "selected"].iloc[0] == 0
