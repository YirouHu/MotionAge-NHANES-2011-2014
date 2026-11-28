"""Tests for mortality-ready NHANES covariate export."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

from scripts.data.mortstat.prepare_nhanes_mortality_covariates import main


def test_prepare_nhanes_mortality_covariates_reuses_feature_selection_and_adds_age(
    tmp_path: Path,
    monkeypatch,
) -> None:
    feature_csv = tmp_path / "NHANES_filtered_final.csv"
    mortality_csv = tmp_path / "NHANES_total.csv"
    base_metadata_dir = tmp_path / "nhanes_covariates"
    output_dir = tmp_path / "nhanes_mortality_covariates"
    selection_csv = base_metadata_dir / "selection_l3_miss20_top16.csv"
    base_metadata_dir.mkdir()

    features = pd.DataFrame(
        {
            "SEQN": [1, 2, 3, 4],
            "RIDAGEYR": [41, 52, 63, 74],
            "LBXGH": [5.2, 6.1, 5.8, 6.5],
            "LBXCRP": [0.1, 0.2, 0.3, 0.4],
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

    selection = pd.DataFrame(
        {
            "feature": ["LBXGH", "LBXCRP"],
            "selected": [True, True],
        }
    )
    selection.to_csv(selection_csv, index=False)

    base_metadata = {
        "selected_feature_levels": [3],
        "selected_numeric_columns": ["LBXGH", "LBXCRP"],
        "selected_categorical_columns": [],
        "feature_spec_path": "src/preprocessing/nhanes_features.py",
        "selection_csv": str(selection_csv),
        "selection_rule": {"target_column": "RIDAGEYR"},
    }
    (base_metadata_dir / "metadata_l3_miss20_top16.yaml").write_text(
        yaml.safe_dump(base_metadata, sort_keys=False),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_nhanes_mortality_covariates.py",
            "--feature-csv",
            str(feature_csv),
            "--mortality-csv",
            str(mortality_csv),
            "--base-metadata-dir",
            str(base_metadata_dir),
            "--output-dir",
            str(output_dir),
            "--followup-months",
            "60",
        ],
    )

    main()

    exported = pd.read_parquet(output_dir / "nhanes_mortality_covariates_l3_miss20_top16.parquet")
    metadata = yaml.safe_load((output_dir / "metadata_l3_miss20_top16.yaml").read_text(encoding="utf-8"))
    copied_selection = pd.read_csv(output_dir / "selection_l3_miss20_top16.csv")

    assert exported.columns.tolist() == ["SEQN", "mortstat", "permth_int", "RIDAGEYR", "LBXGH", "LBXCRP"]
    assert exported["SEQN"].tolist() == [1, 2, 3]
    assert exported["mortstat"].tolist() == [0, 1, 0]
    assert exported["permth_int"].tolist() == [120, 24, 72]
    assert metadata["target_column"] == "mortstat"
    assert metadata["followup_month_column"] == "permth_int"
    assert metadata["followup_months"] == 60
    assert metadata["target_definition"] == "I(mortstat = 1 and permth_int <= 60)"
    assert metadata["source_feature_csv"] == str(feature_csv)
    assert metadata["source_mortality_csv"] == str(mortality_csv)
    assert metadata["selected_numeric_columns"] == ["RIDAGEYR", "LBXGH", "LBXCRP"]
    assert metadata["source_selection_rule"] == {"target_column": "RIDAGEYR"}
    assert copied_selection.to_dict(orient="records") == selection.to_dict(orient="records")
