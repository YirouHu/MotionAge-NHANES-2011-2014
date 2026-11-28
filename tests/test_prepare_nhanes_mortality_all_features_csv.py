"""Tests for exporting a full mortality-ready NHANES feature CSV."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

import scripts.data.mortstat.prepare_nhanes_mortality_all_features_csv as script


def test_prepare_nhanes_mortality_all_features_csv_exports_full_filtered_table(
    tmp_path: Path,
    monkeypatch,
) -> None:
    feature_csv = tmp_path / "NHANES_filtered_final.csv"
    mortality_csv = tmp_path / "NHANES_total.csv"
    output_csv = tmp_path / "nhanes_mortality_covariates_all_features.csv"
    metadata_path = tmp_path / "metadata_all_features.yaml"

    features = pd.DataFrame(
        {
            "SEQN": [1, 2, 3, 4],
            "RIDAGEYR": [41, 52, 63, 74],
            "LBXGH": [5.1, 5.9, 6.4, 6.8],
            "INDHHINC": [3, 4, 5, 6],
        }
    )
    features.to_csv(feature_csv, index=False)

    mortality = pd.DataFrame(
        {
            "SEQN": [1, 2, 3, 5, 6],
            "mortstat": [0, 1, 1, None, 2],
            "permth_int": [120, 24, 72, 18, 6],
        }
    )
    mortality.to_csv(mortality_csv, index=False)

    monkeypatch.setattr(script, "get_feature_names", lambda levels, kind: ["LBXGH"] if kind == "numeric" else ["INDHHINC"])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_nhanes_mortality_all_features_csv.py",
            "--feature-csv",
            str(feature_csv),
            "--mortality-csv",
            str(mortality_csv),
            "--output-csv",
            str(output_csv),
            "--metadata-path",
            str(metadata_path),
            "--followup-months",
            "60",
        ],
    )

    script.main()

    exported = pd.read_csv(output_csv)
    metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))

    assert exported.columns.tolist() == ["SEQN", "mortstat", "permth_int", "RIDAGEYR", "LBXGH", "INDHHINC"]
    assert exported["SEQN"].tolist() == [1, 2, 3]
    assert exported["mortstat"].tolist() == [0, 1, 0]
    assert exported["permth_int"].tolist() == [120, 24, 72]
    assert metadata["source_feature_csv"] == str(feature_csv)
    assert metadata["source_mortality_csv"] == str(mortality_csv)
    assert metadata["followup_month_column"] == "permth_int"
    assert metadata["followup_months"] == 60
    assert metadata["target_definition"] == "I(mortstat = 1 and permth_int <= 60)"
    assert metadata["selected_numeric_columns"] == ["RIDAGEYR", "LBXGH"]
    assert metadata["selected_categorical_columns"] == ["INDHHINC"]
    assert metadata["row_count"] == 3
