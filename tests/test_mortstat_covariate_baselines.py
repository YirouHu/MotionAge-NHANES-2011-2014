from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.baselines.mortstat_covariates import (
    BaselineSpec,
    build_design_matrix,
    resolve_feature_selection,
    run_baseline,
)
from src.preprocessing.covariates import StaticCovariatePreprocessor


def test_resolve_feature_selection_age_only_uses_age_column_only(tmp_path: Path) -> None:
    metadata_path = tmp_path / "metadata_l1.yaml"
    metadata_path.write_text(
        yaml.safe_dump(
            {
                "id_column": "SEQN",
                "target_column": "mortstat",
                "selected_feature_levels": [1],
                "selected_numeric_columns": ["RIDAGEYR", "BMXBMI"],
                "selected_categorical_columns": ["RIAGENDR"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    spec = BaselineSpec(
        variant_id="age_only",
        label="Age only",
        description="",
        parquet_path=str(tmp_path / "dummy.parquet"),
        metadata_path=str(metadata_path),
        feature_mode="age_only",
        order=1,
    )

    selection = resolve_feature_selection(spec)

    assert selection.numeric_columns == ["RIDAGEYR"]
    assert selection.categorical_columns == []


def test_build_design_matrix_includes_missing_flags_and_explicit_categorical_zero_bucket() -> None:
    preprocessor = StaticCovariatePreprocessor(
        id_column="SEQN",
        numeric_columns=["RIDAGEYR"],
        categorical_columns=["RIAGENDR"],
        numeric_fill_values={"RIDAGEYR": 55.0},
        numeric_means={"RIDAGEYR": 60.0},
        numeric_stds={"RIDAGEYR": 5.0},
        categorical_maps={"RIAGENDR": {"1": 1, "2": 2}},
    )
    transformed = {
        "SEQN": np.asarray([1, 2]),
        "static_num": np.asarray([[0.0], [1.0]], dtype=np.float32),
        "static_num_missing": np.asarray([[1.0], [0.0]], dtype=np.float32),
        "static_cat": np.asarray([[0], [2]], dtype=np.int64),
    }

    matrix, feature_names = build_design_matrix(transformed, preprocessor=preprocessor)

    assert matrix.shape == (2, 5)
    assert feature_names == [
        "num::RIDAGEYR",
        "num_missing::RIDAGEYR",
        "cat::RIAGENDR=<missing_or_unseen>",
        "cat::RIAGENDR=1",
        "cat::RIAGENDR=2",
    ]
    assert matrix[0].tolist() == [0.0, 1.0, 1.0, 0.0, 0.0]
    assert matrix[1].tolist() == [1.0, 0.0, 0.0, 0.0, 1.0]


def test_run_baseline_writes_expected_artifacts(tmp_path: Path) -> None:
    parquet_path = tmp_path / "nhanes_mortality_covariates_l1.parquet"
    metadata_path = tmp_path / "metadata_l1.yaml"
    split_dir = tmp_path / "splits"
    output_dir = tmp_path / "experiments" / "mortstat_covariate_baselines_60m" / "core_v1" / "age_plus_l1" / "seed42_test"
    split_dir.mkdir()

    rows = []
    for seqn in range(1, 13):
        rows.append(
            {
                "SEQN": seqn,
                "mortstat": 1 if seqn in {3, 4, 8, 12} else 0,
                "RIDAGEYR": 40 + seqn * 2,
                "BMXBMI": 20.0 + seqn,
                "RIAGENDR": 1 if seqn % 2 else 2,
            }
        )
    pd.DataFrame(rows).to_parquet(parquet_path, index=False)
    metadata_path.write_text(
        yaml.safe_dump(
            {
                "id_column": "SEQN",
                "target_column": "mortstat",
                "selected_feature_levels": [1],
                "selected_numeric_columns": ["RIDAGEYR", "BMXBMI"],
                "selected_categorical_columns": ["RIAGENDR"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    pd.DataFrame({"SEQN": [1, 2, 3, 4, 5, 6]}).to_csv(split_dir / "train_ids.csv", index=False)
    pd.DataFrame({"SEQN": [7, 8, 9]}).to_csv(split_dir / "val_ids.csv", index=False)
    pd.DataFrame({"SEQN": [10, 11, 12]}).to_csv(split_dir / "test_ids.csv", index=False)

    spec = BaselineSpec(
        variant_id="age_plus_l1",
        label="Age + L1",
        description="Toy baseline",
        parquet_path=str(parquet_path),
        metadata_path=str(metadata_path),
        feature_mode="metadata",
        order=1,
    )

    summary = run_baseline(spec, split_dir=split_dir, output_dir=output_dir)

    assert summary["status"] == "completed"
    assert (output_dir / "run_manifest.json").exists()
    assert (output_dir / "metrics" / "final_metrics_eval_only.json").exists()
    assert (output_dir / "metrics" / "binary_probability_metrics.json").exists()
    assert (output_dir / "metrics" / "binary_threshold_analysis.json").exists()
    assert (output_dir / "metrics" / "participant_probabilities.csv").exists()
    assert (output_dir / "metrics" / "val_threshold_sweep.csv").exists()
    assert (output_dir / "metrics" / "val_pr_curve.csv").exists()
    assert (output_dir / "artifacts" / "coefficients.csv").exists()
    assert (output_dir / "artifacts" / "static_covariate_preprocessor.yaml").exists()

    final_metrics = json.loads((output_dir / "metrics" / "final_metrics_eval_only.json").read_text(encoding="utf-8"))
    assert final_metrics["meta"]["threshold_metric"] == "balanced_accuracy"
    assert 0.0 <= float(final_metrics["meta"]["selected_threshold"]) <= 1.0
    assert set(final_metrics.keys()) == {"train", "val", "test", "meta"}
    assert "accuracy" in final_metrics["test"]
    assert "balanced_accuracy" in final_metrics["test"]

    manifest = json.loads((output_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["variant_id"] == "age_plus_l1"
    assert manifest["feature_selection"]["numeric_columns"] == ["RIDAGEYR", "BMXBMI"]
    assert manifest["feature_selection"]["categorical_columns"] == ["RIAGENDR"]
    assert manifest["feature_dimensions"]["categorical"] == 1
    assert manifest["population_filter"]["mode"] == "full_precomputed_split"


def test_run_baseline_respects_matched_split_ids(tmp_path: Path) -> None:
    parquet_path = tmp_path / "nhanes_mortality_covariates_l1.parquet"
    metadata_path = tmp_path / "metadata_l1.yaml"
    split_dir = tmp_path / "splits"
    output_dir = tmp_path / "experiments" / "mortstat_covariate_baselines_60m" / "core_v1" / "age_only" / "seed42_test"
    split_dir.mkdir()

    rows = []
    for seqn in range(1, 13):
        rows.append(
            {
                "SEQN": seqn,
                "mortstat": 1 if seqn in {3, 4, 8, 12} else 0,
                "RIDAGEYR": 40 + seqn * 2,
            }
        )
    pd.DataFrame(rows).to_parquet(parquet_path, index=False)
    metadata_path.write_text(
        yaml.safe_dump(
            {
                "id_column": "SEQN",
                "target_column": "mortstat",
                "selected_feature_levels": [1],
                "selected_numeric_columns": ["RIDAGEYR"],
                "selected_categorical_columns": [],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    pd.DataFrame({"SEQN": [1, 2, 3, 4, 5, 6]}).to_csv(split_dir / "train_ids.csv", index=False)
    pd.DataFrame({"SEQN": [7, 8, 9]}).to_csv(split_dir / "val_ids.csv", index=False)
    pd.DataFrame({"SEQN": [10, 11, 12]}).to_csv(split_dir / "test_ids.csv", index=False)

    spec = BaselineSpec(
        variant_id="age_only",
        label="Age only",
        description="Toy baseline",
        parquet_path=str(parquet_path),
        metadata_path=str(metadata_path),
        feature_mode="age_only",
        order=1,
    )

    summary = run_baseline(
        spec,
        split_dir=split_dir,
        output_dir=output_dir,
        split_ids={
            "train": np.asarray([1, 2, 3, 4]),
            "val": np.asarray([7, 8]),
            "test": np.asarray([10, 12]),
        },
        population_filter={
            "mode": "match_gru_valid_participants",
            "source_trial_dir": "/tmp/fake_trial",
            "matched_split_counts": {"train": 4, "val": 2, "test": 2},
        },
    )

    assert summary["split_counts"]["train"]["n_ids"] == 4
    assert summary["split_counts"]["val"]["n_ids"] == 2
    assert summary["split_counts"]["test"]["n_ids"] == 2

    manifest = json.loads((output_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["population_filter"]["mode"] == "match_gru_valid_participants"
    participant_probs = pd.read_csv(output_dir / "metrics" / "participant_probabilities.csv")
    assert participant_probs["split"].value_counts().to_dict() == {"train": 4, "val": 2, "test": 2}
