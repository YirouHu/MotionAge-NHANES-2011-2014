from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from scipy import stats

from scripts.experiments.comparison.run_phenoage_benchmark_cv import main
from src.analysis.phenoage_benchmark import (
    PHENOAGE_INPUT_COLUMNS,
    build_phenoage_input_table,
    compute_phenoage,
    discover_cv_folds,
    run_fold_benchmark,
    run_phenoage_benchmark_cv,
    summarize_phenoage_missingness,
)


def _base_backbone() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "SEQN": [1, 2, 3, 4, 5, 6],
            "mortstat": [0, 0, 1, 1, 0, 1],
            "permth_int": [80, 75, 30, 20, 72, 18],
            "RIDAGEYR": [45, 50, 55, 60, 65, 70],
            "RIAGENDR": [1, 2, 1, 2, 1, 2],
            "LBDSALSI": [40.0, 42.0, 43.0, 41.0, 44.0, 45.0],
            "LBDSCRSI": [70.0, 72.0, 68.0, 74.0, 71.0, 73.0],
            "LBDSGLSI": [4.8, 5.0, 5.2, 5.4, 5.1, 5.3],
            "LBXCRP": [1.2, 0.7, 1.8, 2.0, 1.1, 2.2],
            "LBXLYPCT": [30.0, 31.0, 28.0, 27.0, 29.0, 26.0],
            "LBXRDW": [12.5, 12.6, 13.0, 13.1, 12.8, 13.2],
            "LBXWBCSI": [5.0, 5.1, 5.4, 5.5, 5.2, 5.6],
        }
    )


def test_build_phenoage_input_table_reuses_labeled_backbone_and_appends_missing_sources() -> None:
    backbone = _base_backbone()
    nhanes_total = pd.DataFrame({"SEQN": [1, 2, 3, 4, 5, 6], "LBXSAPSI": [60, 61, 62, 63, 64, 65]})
    mcv_c = pd.DataFrame({"SEQN": [1, 2, 3], "LBXMCVSI": [90.0, 91.0, 92.0]})
    mcv_d = pd.DataFrame({"SEQN": [4, 5, 6], "LBXMCVSI": [93.0, 94.0, 95.0]})

    assembled = build_phenoage_input_table(backbone, nhanes_total, [mcv_c, mcv_d])

    assert assembled["SEQN"].tolist() == backbone["SEQN"].tolist()
    assert assembled["mortstat"].tolist() == backbone["mortstat"].tolist()
    assert assembled["LBXSAPSI"].tolist() == [60, 61, 62, 63, 64, 65]
    assert assembled["MCV"].tolist() == [90.0, 91.0, 92.0, 93.0, 94.0, 95.0]
    assert "log_crp" in assembled.columns


def test_build_phenoage_input_table_applies_notebook_style_numeric_coercion_and_crp_transform() -> None:
    backbone = pd.DataFrame(
        {
            "SEQN": [1, 2],
            "mortstat": [0, 1],
            "permth_int": [80, 20],
            "RIDAGEYR": ["45", "bad"],
            "RIAGENDR": [1, 2],
            "LBDSALSI": ["41.5", "bad"],
            "LBDSCRSI": ["70.0", "71.0"],
            "LBDSGLSI": ["5.0", "5.1"],
            "LBXCRP": [0.0, -2.0],
            "LBXLYPCT": ["30.0", "31.0"],
            "LBXRDW": ["12.5", "bad"],
            "LBXWBCSI": ["5.0", "5.1"],
        }
    )
    nhanes_total = pd.DataFrame({"SEQN": [1, 2], "LBXSAPSI": ["60.0", "bad"]})
    mcv = pd.DataFrame({"SEQN": [1, 2], "LBXMCVSI": ["90.0", "bad"]})

    assembled = build_phenoage_input_table(backbone, nhanes_total, [mcv])

    assert pd.isna(assembled.loc[0, "log_crp"])
    assert pd.isna(assembled.loc[1, "log_crp"])
    assert pd.isna(assembled.loc[1, "RIDAGEYR"])
    assert pd.isna(assembled.loc[1, "LBDSALSI"])
    assert pd.isna(assembled.loc[1, "LBXSAPSI"])
    assert pd.isna(assembled.loc[1, "MCV"])
    assert pd.isna(assembled.loc[1, "LBXRDW"])


def test_run_fold_benchmark_uses_train_only_fill_and_simple_age_acceleration_definition() -> None:
    participants = _base_backbone()
    participants["LBXSAPSI"] = [60.0, 62.0, 63.0, 65.0, None, 120.0]
    participants["MCV"] = [90.0, 91.0, 92.0, 93.0, 94.0, 95.0]
    participants["log_crp"] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]

    train_ids = pd.Series([1, 2, 3, 4], name="SEQN")
    test_ids = pd.Series([5, 6], name="SEQN")

    predictions, metrics = run_fold_benchmark(
        participants,
        train_ids=train_ids,
        test_ids=test_ids,
        age_threshold=40,
    )

    assert set(predictions["feature_set"]) == {
        "chronological_age_baseline",
        "phenoage_raw",
        "phenoage_accel",
    }
    assert set(predictions["split"]) == {"train", "test"}
    assert set(metrics["population"]) == {"overall", "age_ge_40"}

    train_numeric = participants[participants["SEQN"].isin(train_ids.tolist())][list(PHENOAGE_INPUT_COLUMNS)].copy()
    train_fill = train_numeric.median(numeric_only=True)
    assert float(train_fill["LBXSAPSI"]) == 62.5

    test_row = participants[participants["SEQN"] == 5][list(PHENOAGE_INPUT_COLUMNS)].copy()
    test_row.loc[:, "LBXSAPSI"] = test_row["LBXSAPSI"].fillna(train_fill["LBXSAPSI"])
    expected_phenoage = float(compute_phenoage(test_row).iloc[0])

    returned_test = (
        predictions[(predictions["SEQN"] == 5) & (predictions["split"] == "test")]
        .drop_duplicates(subset=["SEQN"])[["SEQN", "PhenoAge", "PhenoAgeAccel"]]
        .reset_index(drop=True)
    )
    assert returned_test.shape[0] == 1
    assert returned_test.loc[0, "PhenoAge"] == expected_phenoage

    expected_accel = expected_phenoage - float(test_row["RIDAGEYR"].iloc[0])
    assert returned_test.loc[0, "PhenoAgeAccel"] == expected_accel


def test_summarize_phenoage_missingness_reports_overall_and_age40_rates() -> None:
    participants = _base_backbone()
    participants.loc[0, "RIDAGEYR"] = 35
    participants["LBXSAPSI"] = [60.0, None, 62.0, 63.0, 64.0, 65.0]
    participants["MCV"] = [90.0, 91.0, 92.0, 93.0, None, 95.0]
    participants["log_crp"] = [0.1, None, 0.3, 0.4, 0.5, 0.6]

    missingness = summarize_phenoage_missingness(participants, age_threshold=40)

    lbxsapsi = missingness[missingness["column"] == "LBXSAPSI"].iloc[0]
    assert int(lbxsapsi["n_total"]) == 6
    assert int(lbxsapsi["n_missing"]) == 1
    assert lbxsapsi["missing_rate"] == 1 / 6
    assert int(lbxsapsi["n_age_ge_40"]) == 5
    assert int(lbxsapsi["n_missing_age_ge_40"]) == 1
    assert lbxsapsi["missing_rate_age_ge_40"] == 1 / 5

    age_row = missingness[missingness["column"] == "RIDAGEYR"].iloc[0]
    assert age_row["input_role"] == "chronological_age"


def test_run_fold_benchmark_complete_case_drops_missing_inputs_before_fit() -> None:
    participants = _base_backbone()
    participants["LBXSAPSI"] = [60.0, 62.0, None, 65.0, 64.0, 120.0]
    participants["MCV"] = [90.0, 91.0, 92.0, 93.0, None, 95.0]
    participants["log_crp"] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]

    train_ids = pd.Series([1, 2, 3, 4], name="SEQN")
    test_ids = pd.Series([5, 6], name="SEQN")

    predictions, metrics = run_fold_benchmark(
        participants,
        train_ids=train_ids,
        test_ids=test_ids,
        age_threshold=40,
        imputation_strategy="complete_case",
    )

    assert set(predictions["SEQN"]) == {1, 2, 4, 6}
    assert set(predictions["imputation_strategy"]) == {"complete_case"}
    first_metric = metrics.iloc[0]
    assert int(first_metric["train_participants"]) == 3
    assert int(first_metric["test_participants"]) == 1
    assert int(first_metric["test_events"]) == 1


def test_run_fold_benchmark_age_sex_median_uses_train_only_strata() -> None:
    participants = _base_backbone()
    participants.loc[participants["SEQN"] == 5, "RIDAGEYR"] = 55
    participants["LBXSAPSI"] = [60.0, 62.0, 63.0, 65.0, None, 120.0]
    participants["MCV"] = [90.0, 91.0, 92.0, 93.0, 94.0, 95.0]
    participants["log_crp"] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]

    train_ids = pd.Series([1, 2, 3, 4], name="SEQN")
    test_ids = pd.Series([5, 6], name="SEQN")

    predictions, _metrics = run_fold_benchmark(
        participants,
        train_ids=train_ids,
        test_ids=test_ids,
        age_threshold=40,
        imputation_strategy="age_sex_median",
    )

    test_row = participants[participants["SEQN"] == 5][list(PHENOAGE_INPUT_COLUMNS)].copy()
    test_row.loc[:, "LBXSAPSI"] = 63.0
    expected_phenoage = float(compute_phenoage(test_row).iloc[0])
    returned_test = (
        predictions[(predictions["SEQN"] == 5) & (predictions["split"] == "test")]
        .drop_duplicates(subset=["SEQN"])[["SEQN", "PhenoAge", "imputation_strategy"]]
        .reset_index(drop=True)
    )

    assert returned_test.loc[0, "imputation_strategy"] == "age_sex_median"
    assert returned_test.loc[0, "PhenoAge"] == expected_phenoage


def test_run_phenoage_benchmark_cv_writes_fold_outputs_and_summary(tmp_path: Path) -> None:
    participants = _base_backbone().copy()
    participants["LBXSAPSI"] = [60, 61, 62, 63, 64, 65]
    participants["MCV"] = [90.0, 91.0, 92.0, 93.0, 94.0, 95.0]
    participants["log_crp"] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]

    fold_root = tmp_path / "folds"
    (fold_root / "fold_0").mkdir(parents=True)
    (fold_root / "fold_1").mkdir(parents=True)
    pd.DataFrame({"SEQN": [1, 2, 3, 4]}).to_csv(fold_root / "fold_0" / "train_ids.csv", index=False)
    pd.DataFrame({"SEQN": [5, 6]}).to_csv(fold_root / "fold_0" / "test_ids.csv", index=False)
    pd.DataFrame({"SEQN": [3, 4, 5, 6]}).to_csv(fold_root / "fold_1" / "train_ids.csv", index=False)
    pd.DataFrame({"SEQN": [1, 2]}).to_csv(fold_root / "fold_1" / "test_ids.csv", index=False)

    output_root = tmp_path / "benchmark"
    summary = run_phenoage_benchmark_cv(
        participants,
        fold_root=fold_root,
        output_root=output_root,
        age_threshold=40,
        fold_limit=1,
    )

    discovered = discover_cv_folds(fold_root, fold_limit=1)
    assert [path.name for path in discovered] == ["fold_0"]
    assert (output_root / "fold_0" / "participant_predictions.csv").exists()
    assert (output_root / "fold_0" / "metrics.csv").exists()
    assert (output_root / "summary.csv").exists()
    assert (output_root / "phenoage_missingness.csv").exists()
    assert (output_root / "phenoage_missingness_by_fold.csv").exists()
    assert (output_root / "phenoage_missingness_by_fold_summary.csv").exists()
    assert set(summary["feature_set"]) == {
        "chronological_age_baseline",
        "phenoage_raw",
        "phenoage_accel",
    }
    assert set(summary["population"]) == {"overall", "age_ge_40"}


def test_phenoage_benchmark_cli_reads_files_and_writes_outputs(tmp_path: Path, monkeypatch) -> None:
    backbone_csv = tmp_path / "backbone.csv"
    nhanes_total_csv = tmp_path / "NHANES_total.csv"
    fold_root = tmp_path / "folds"
    output_root = tmp_path / "benchmark"
    mcv_c_path = tmp_path / "L25_C.xpt"
    mcv_d_path = tmp_path / "CBC_D.xpt"

    participants = _base_backbone()
    participants.to_csv(backbone_csv, index=False)
    pd.DataFrame({"SEQN": [1, 2, 3, 4, 5, 6], "LBXSAPSI": [60, 61, 62, 63, 64, 65]}).to_csv(
        nhanes_total_csv,
        index=False,
    )

    (fold_root / "fold_0").mkdir(parents=True)
    pd.DataFrame({"SEQN": [1, 2, 3, 4]}).to_csv(fold_root / "fold_0" / "train_ids.csv", index=False)
    pd.DataFrame({"SEQN": [5, 6]}).to_csv(fold_root / "fold_0" / "test_ids.csv", index=False)

    def fake_read_sas(path: str | Path, format: str | None = None) -> pd.DataFrame:
        if Path(path).name == "L25_C.xpt":
            return pd.DataFrame({"SEQN": [1, 2, 3], "LBXMCVSI": [90.0, 91.0, 92.0]})
        if Path(path).name == "CBC_D.xpt":
            return pd.DataFrame({"SEQN": [4, 5, 6], "LBXMCVSI": [93.0, 94.0, 95.0]})
        raise AssertionError(f"Unexpected SAS path: {path}")

    monkeypatch.setattr(pd, "read_sas", fake_read_sas)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_phenoage_benchmark_cv.py",
            "--backbone-csv",
            str(backbone_csv),
            "--nhanes-total-csv",
            str(nhanes_total_csv),
            "--mcv-xpt",
            str(mcv_c_path),
            "--mcv-xpt",
            str(mcv_d_path),
            "--fold-root",
            str(fold_root),
            "--output-root",
            str(output_root),
            "--fold-limit",
            "1",
            "--include-age-sex-median",
        ],
    )

    main()

    assert (output_root / "fold_0" / "participant_predictions.csv").exists()
    assert (output_root / "fold_0" / "metrics.csv").exists()
    assert (output_root / "summary.csv").exists()
    assert (output_root / "age_sex_median" / "fold_0" / "participant_predictions.csv").exists()
    assert (output_root / "age_sex_median" / "summary.csv").exists()
