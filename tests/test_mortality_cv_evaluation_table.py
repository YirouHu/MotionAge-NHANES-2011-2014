from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.utils.metrics import c_index
from scripts.reports.experiments.mortality_cv_evaluation_table import (
    BASELINE_MODEL_ID,
    BASELINE_MODEL_LABEL,
    LLM_AGE_MODEL_ID,
    LLM_AGE_MODEL_LABEL,
    POPULATION_SPECS,
    PHENOAGE_MODEL_ID,
    PHENOAGE_MODEL_LABEL,
    REQUIRED_FEATURE_SETS,
    TABLE_CAPTION,
    format_model_label,
    render_longtable,
    summarize_cv_evaluation_table,
)


def _write_fold_predictions(
    fold_dir: Path,
    *,
    seqns: list[int],
    ages: list[int],
    sexes: list[int],
    targets: list[int],
    motionages: list[float],
    motionage_accels: list[float],
    stage1_probs: list[float],
    chrono_probs: list[float],
    raw_probs: list[float],
    accel_probs: list[float],
) -> None:
    secondary_dir = fold_dir / "motionage_no_clamp" / "secondary_models"
    secondary_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, float | int | str]] = []
    for seqn, (age, sex, target, motionage, motionage_accel, stage1_prob, chrono_prob, raw_prob, accel_prob) in zip(
        seqns,
        zip(
            ages,
            sexes,
            targets,
            motionages,
            motionage_accels,
            stage1_probs,
            chrono_probs,
            raw_probs,
            accel_probs,
            strict=True,
        ),
        strict=True,
    ):
        for feature_set, probability in (
            ("chronological_age_baseline", chrono_prob),
            ("motionage_raw", raw_prob),
            ("motionage_accel", accel_prob),
            ("stage1_probability", stage1_prob),
        ):
            rows.append(
                {
                    "SEQN": seqn,
                    "split": "test",
                    "target": target,
                    "feature_set": feature_set,
                    "probability": probability,
                    "RIDAGEYR": age,
                    "RIAGENDR": sex,
                    "MotionAge": motionage,
                    "MotionAgeAccel": motionage_accel,
                    "participant_probability": stage1_prob,
                }
            )

    pd.DataFrame(rows).to_csv(secondary_dir / "participant_predictions.csv", index=False)
    (fold_dir / "fold_summary.json").write_text("{}", encoding="utf-8")


def _write_phenoage_fold_predictions(
    fold_dir: Path,
    *,
    seqns: list[int],
    ages: list[int],
    sexes: list[int],
    targets: list[int],
    phenoages: list[float],
    phenoage_accels: list[float],
    chrono_probs: list[float],
    raw_probs: list[float],
    accel_probs: list[float],
) -> None:
    fold_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, float | int | str]] = []
    for seqn, (age, sex, target, phenoage, phenoage_accel, chrono_prob, raw_prob, accel_prob) in zip(
        seqns,
        zip(
            ages,
            sexes,
            targets,
            phenoages,
            phenoage_accels,
            chrono_probs,
            raw_probs,
            accel_probs,
            strict=True,
        ),
        strict=True,
    ):
        for feature_set, probability in (
            ("chronological_age_baseline", chrono_prob),
            ("phenoage_raw", raw_prob),
            ("phenoage_accel", accel_prob),
        ):
            rows.append(
                {
                    "SEQN": seqn,
                    "split": "test",
                    "target": target,
                    "feature_set": feature_set,
                    "probability": probability,
                    "RIDAGEYR": age,
                    "RIAGENDR": sex,
                    "PhenoAge": phenoage,
                    "PhenoAgeAccel": phenoage_accel,
                }
            )

    pd.DataFrame(rows).to_csv(fold_dir / "participant_predictions.csv", index=False)


def _write_llm_age_fold_predictions(
    fold_dir: Path,
    *,
    seqns: list[int],
    ages: list[int],
    sexes: list[int],
    targets: list[int],
    llm_ages: list[float],
    llm_age_accels: list[float],
    chrono_probs: list[float],
    raw_probs: list[float],
    accel_probs: list[float],
) -> None:
    fold_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, float | int | str]] = []
    for seqn, (age, sex, target, llm_age, llm_age_accel, chrono_prob, raw_prob, accel_prob) in zip(
        seqns,
        zip(
            ages,
            sexes,
            targets,
            llm_ages,
            llm_age_accels,
            chrono_probs,
            raw_probs,
            accel_probs,
            strict=True,
        ),
        strict=True,
    ):
        for feature_set, probability in (
            ("chronological_age_baseline", chrono_prob),
            ("llm_age_raw", raw_prob),
            ("llm_age_accel", accel_prob),
        ):
            rows.append(
                {
                    "SEQN": seqn,
                    "split": "test",
                    "target": target,
                    "feature_set": feature_set,
                    "probability": probability,
                    "RIDAGEYR": age,
                    "RIAGENDR": sex,
                    "LLMOverallAge": llm_age,
                    "LLMOverallAgeAccel": llm_age_accel,
                }
            )

    pd.DataFrame(rows).to_csv(fold_dir / "participant_predictions.csv", index=False)


def _write_fold_split(fold_root: Path, *, fold_index: int, train_ids: list[int], test_ids: list[int]) -> None:
    fold_dir = fold_root / f"fold_{fold_index}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"SEQN": train_ids}).to_csv(fold_dir / "train_ids.csv", index=False)
    pd.DataFrame({"SEQN": test_ids}).to_csv(fold_dir / "test_ids.csv", index=False)


def _expected_prediction_fold_means(
    frame: pd.DataFrame,
    *,
    minimum_age: int | None,
    age_hat_column: str,
    age_accel_column: str,
    feature_to_column: dict[str, str],
) -> dict[str, float]:
    subset = frame.copy()
    if minimum_age is not None:
        subset = subset[subset["RIDAGEYR"] >= minimum_age].copy()

    deduped = subset[
        ["SEQN", "target", "RIDAGEYR", age_hat_column, age_accel_column]
    ].drop_duplicates(subset=["SEQN"])

    metrics = {
        "cindex_age_hat_age_mean": c_index(deduped["RIDAGEYR"], deduped[age_hat_column]),
        "cindex_mort_age_mean": float("nan"),
        "cindex_mort_age_hat_mean": c_index(deduped["target"], deduped[age_hat_column]),
        "cindex_mort_age_accel_mean": c_index(deduped["target"], deduped[age_accel_column]),
        "auroc_mort_age_gender_mean": float("nan"),
    }

    for feature_set, column_name in feature_to_column.items():
        feature_rows = subset[subset["feature_set"] == feature_set].copy()
        metrics[column_name] = roc_auc_score(feature_rows["target"], feature_rows["probability"])
    return metrics


def _expected_baseline_fold_means(
    covariates: pd.DataFrame,
    *,
    train_ids: list[int],
    test_ids: list[int],
    minimum_age: int | None,
) -> dict[str, float]:
    train_df = covariates[covariates["SEQN"].isin(train_ids)].copy()
    test_df = covariates[covariates["SEQN"].isin(test_ids)].copy()
    if minimum_age is not None:
        test_df = test_df[test_df["RIDAGEYR"] >= minimum_age].copy()

    estimator = LogisticRegression(max_iter=1000)
    estimator.fit(train_df[["RIDAGEYR", "RIAGENDR"]], train_df["mortstat"])
    probability = estimator.predict_proba(test_df[["RIDAGEYR", "RIAGENDR"]])[:, 1]
    return {
        "cindex_mort_age_mean": roc_auc_score(test_df["mortstat"], test_df["RIDAGEYR"]),
        "auroc_mort_age_gender_mean": roc_auc_score(test_df["mortstat"], probability),
    }


def test_summarize_cv_evaluation_table_adds_independent_baseline_rows_and_filters_to_complete_five_fold_models(
    tmp_path: Path,
) -> None:
    cv_root = tmp_path / "cv_root"
    fold_root = tmp_path / "folds"
    phenoage_root = tmp_path / "phenoage_benchmark"
    llm_age_root = tmp_path / "llm_age_benchmark"
    covariates_path = tmp_path / "covariates.parquet"
    complete_model = cv_root / "gru_level1_latefusion"
    incomplete_model = cv_root / "transformer_level1_latefusion"

    covariate_rows: list[dict[str, int]] = []
    motionage_fold_frames: list[pd.DataFrame] = []
    phenoage_fold_frames: list[pd.DataFrame] = []
    llm_age_fold_frames: list[pd.DataFrame] = []
    baseline_fold_specs: list[tuple[list[int], list[int]]] = []
    for fold_index in range(5):
        train_ids = [fold_index * 100 + value for value in range(1, 7)]
        test_ids = [fold_index * 100 + value for value in range(7, 11)]
        baseline_fold_specs.append((train_ids, test_ids))
        _write_fold_split(fold_root, fold_index=fold_index, train_ids=train_ids, test_ids=test_ids)
        covariate_rows.extend(
            [
                {"SEQN": train_ids[0], "mortstat": 0, "RIDAGEYR": 28, "RIAGENDR": 1},
                {"SEQN": train_ids[1], "mortstat": 0, "RIDAGEYR": 36, "RIAGENDR": 2},
                {"SEQN": train_ids[2], "mortstat": 0, "RIDAGEYR": 44, "RIAGENDR": 1},
                {"SEQN": train_ids[3], "mortstat": 1, "RIDAGEYR": 62, "RIAGENDR": 2},
                {"SEQN": train_ids[4], "mortstat": 1, "RIDAGEYR": 71, "RIAGENDR": 1},
                {"SEQN": train_ids[5], "mortstat": 1, "RIDAGEYR": 83, "RIAGENDR": 2},
                {"SEQN": test_ids[0], "mortstat": 0, "RIDAGEYR": 35, "RIAGENDR": 1},
                {"SEQN": test_ids[1], "mortstat": 0, "RIDAGEYR": 45, "RIAGENDR": 2},
                {"SEQN": test_ids[2], "mortstat": 1, "RIDAGEYR": 70, "RIAGENDR": 1},
                {"SEQN": test_ids[3], "mortstat": 1, "RIDAGEYR": 82, "RIAGENDR": 2},
            ]
        )
        fold_dir = complete_model / f"fold_{fold_index}"
        _write_fold_predictions(
            fold_dir,
            seqns=test_ids,
            ages=[35, 45, 70, 82],
            sexes=[1, 2, 1, 2],
            targets=[0, 0, 1, 1],
            motionages=[36 + fold_index, 50 + fold_index, 76 + fold_index, 87 + fold_index],
            motionage_accels=[1 + fold_index, 5 + fold_index, 6 + fold_index, 5 + fold_index],
            stage1_probs=[0.10, 0.20, 0.75, 0.88],
            chrono_probs=[0.08, 0.25, 0.70, 0.83],
            raw_probs=[0.12, 0.22, 0.78, 0.90],
            accel_probs=[0.11, 0.24, 0.80, 0.91],
        )
        motionage_fold_frames.append(
            pd.read_csv(fold_dir / "motionage_no_clamp" / "secondary_models" / "participant_predictions.csv")
        )
        phenoage_fold_dir = phenoage_root / f"fold_{fold_index}"
        _write_phenoage_fold_predictions(
            phenoage_fold_dir,
            seqns=test_ids,
            ages=[35, 45, 70, 82],
            sexes=[1, 2, 1, 2],
            targets=[0, 0, 1, 1],
            phenoages=[34 + fold_index, 48 + fold_index, 74 + fold_index, 86 + fold_index],
            phenoage_accels=[-1 + fold_index, 3 + fold_index, 4 + fold_index, 4 + fold_index],
            chrono_probs=[0.08, 0.25, 0.70, 0.83],
            raw_probs=[0.10, 0.21, 0.76, 0.89],
            accel_probs=[0.11, 0.23, 0.79, 0.90],
        )
        phenoage_fold_frames.append(pd.read_csv(phenoage_fold_dir / "participant_predictions.csv"))
        llm_age_fold_dir = llm_age_root / f"fold_{fold_index}"
        _write_llm_age_fold_predictions(
            llm_age_fold_dir,
            seqns=test_ids,
            ages=[35, 45, 70, 82],
            sexes=[1, 2, 1, 2],
            targets=[0, 0, 1, 1],
            llm_ages=[33 + fold_index, 47 + fold_index, 76 + fold_index, 88 + fold_index],
            llm_age_accels=[-2 + fold_index, 2 + fold_index, 6 + fold_index, 6 + fold_index],
            chrono_probs=[0.08, 0.25, 0.70, 0.83],
            raw_probs=[0.09, 0.22, 0.80, 0.92],
            accel_probs=[0.10, 0.24, 0.81, 0.93],
        )
        llm_age_fold_frames.append(pd.read_csv(llm_age_fold_dir / "participant_predictions.csv"))

    for fold_index in range(4):
        _write_fold_predictions(
            incomplete_model / f"fold_{fold_index}",
            seqns=[fold_index * 1000 + value for value in range(1, 5)],
            ages=[35, 50, 71, 84],
            sexes=[1, 2, 1, 2],
            targets=[0, 0, 1, 1],
            motionages=[37, 51, 77, 88],
            motionage_accels=[2, 1, 6, 4],
            stage1_probs=[0.11, 0.21, 0.73, 0.86],
            chrono_probs=[0.09, 0.23, 0.69, 0.82],
            raw_probs=[0.13, 0.24, 0.77, 0.89],
            accel_probs=[0.12, 0.26, 0.79, 0.90],
        )

    covariates = pd.DataFrame(covariate_rows).sort_values("SEQN").reset_index(drop=True)
    covariates.to_parquet(covariates_path, index=False)

    summary = summarize_cv_evaluation_table(
        cv_root,
        fold_root=fold_root,
        phenoage_root=phenoage_root,
        llm_age_root=llm_age_root,
        covariates_parquet=covariates_path,
    )

    assert summary["model_id"].tolist() == [
        BASELINE_MODEL_ID,
        PHENOAGE_MODEL_ID,
        LLM_AGE_MODEL_ID,
        "gru_level1_latefusion",
        BASELINE_MODEL_ID,
        PHENOAGE_MODEL_ID,
        LLM_AGE_MODEL_ID,
        "gru_level1_latefusion",
    ]
    assert summary["population"].tolist() == [
        "overall",
        "overall",
        "overall",
        "overall",
        "age_ge_40",
        "age_ge_40",
        "age_ge_40",
        "age_ge_40",
    ]
    assert summary["fold_count"].tolist() == [5, 5, 5, 5, 5, 5, 5, 5]
    assert summary["model_label"].tolist() == [
        BASELINE_MODEL_LABEL,
        PHENOAGE_MODEL_LABEL,
        LLM_AGE_MODEL_LABEL,
        format_model_label("gru_level1_latefusion"),
        BASELINE_MODEL_LABEL,
        PHENOAGE_MODEL_LABEL,
        LLM_AGE_MODEL_LABEL,
        format_model_label("gru_level1_latefusion"),
    ]

    overall_expected_rows = [
        _expected_prediction_fold_means(
            frame,
            minimum_age=None,
            age_hat_column="MotionAge",
            age_accel_column="MotionAgeAccel",
            feature_to_column={
                "motionage_raw": "auroc_mort_age_hat_gender_mean",
                "motionage_accel": "auroc_mort_age_accel_age_gender_mean",
                "stage1_probability": "auroc_mort_stage1_age_gender_mean",
            },
        )
        for frame in motionage_fold_frames
    ]
    overall_expected = {
        key: sum(row[key] for row in overall_expected_rows) / len(overall_expected_rows)
        for key in overall_expected_rows[0]
    }
    overall_row = summary[
        (summary["population"] == "overall") & (summary["model_id"] == "gru_level1_latefusion")
    ].iloc[0].to_dict()
    for key, value in overall_expected.items():
        if pd.isna(value):
            assert pd.isna(overall_row[key])
        else:
            assert overall_row[key] == value
    assert pd.isna(overall_row["cindex_mort_age_mean"])
    assert pd.isna(overall_row["auroc_mort_age_gender_mean"])

    age_ge_40_expected_rows = [
        _expected_prediction_fold_means(
            frame,
            minimum_age=40,
            age_hat_column="MotionAge",
            age_accel_column="MotionAgeAccel",
            feature_to_column={
                "motionage_raw": "auroc_mort_age_hat_gender_mean",
                "motionage_accel": "auroc_mort_age_accel_age_gender_mean",
                "stage1_probability": "auroc_mort_stage1_age_gender_mean",
            },
        )
        for frame in motionage_fold_frames
    ]
    age_ge_40_expected = {
        key: sum(row[key] for row in age_ge_40_expected_rows) / len(age_ge_40_expected_rows)
        for key in age_ge_40_expected_rows[0]
    }
    age_ge_40_row = summary[
        (summary["population"] == "age_ge_40") & (summary["model_id"] == "gru_level1_latefusion")
    ].iloc[0].to_dict()
    for key, value in age_ge_40_expected.items():
        if pd.isna(value):
            assert pd.isna(age_ge_40_row[key])
        else:
            assert age_ge_40_row[key] == value
    assert pd.isna(age_ge_40_row["cindex_mort_age_mean"])
    assert pd.isna(age_ge_40_row["auroc_mort_age_gender_mean"])

    phenoage_overall_expected_rows = [
        _expected_prediction_fold_means(
            frame,
            minimum_age=None,
            age_hat_column="PhenoAge",
            age_accel_column="PhenoAgeAccel",
            feature_to_column={
                "phenoage_raw": "auroc_mort_age_hat_gender_mean",
                "phenoage_accel": "auroc_mort_age_accel_age_gender_mean",
            },
        )
        for frame in phenoage_fold_frames
    ]
    phenoage_overall_expected = {
        key: sum(row[key] for row in phenoage_overall_expected_rows) / len(phenoage_overall_expected_rows)
        for key in phenoage_overall_expected_rows[0]
    }
    phenoage_overall_row = summary[
        (summary["population"] == "overall") & (summary["model_id"] == PHENOAGE_MODEL_ID)
    ].iloc[0].to_dict()
    for key, value in phenoage_overall_expected.items():
        if pd.isna(value):
            assert pd.isna(phenoage_overall_row[key])
        else:
            assert phenoage_overall_row[key] == value
    assert pd.isna(phenoage_overall_row["cindex_mort_age_mean"])
    assert pd.isna(phenoage_overall_row["auroc_mort_age_gender_mean"])
    assert pd.isna(phenoage_overall_row["auroc_mort_stage1_age_gender_mean"])

    llm_age_overall_expected_rows = [
        _expected_prediction_fold_means(
            frame,
            minimum_age=None,
            age_hat_column="LLMOverallAge",
            age_accel_column="LLMOverallAgeAccel",
            feature_to_column={
                "llm_age_raw": "auroc_mort_age_hat_gender_mean",
                "llm_age_accel": "auroc_mort_age_accel_age_gender_mean",
            },
        )
        for frame in llm_age_fold_frames
    ]
    llm_age_overall_expected = {
        key: sum(row[key] for row in llm_age_overall_expected_rows) / len(llm_age_overall_expected_rows)
        for key in llm_age_overall_expected_rows[0]
    }
    llm_age_overall_row = summary[
        (summary["population"] == "overall") & (summary["model_id"] == LLM_AGE_MODEL_ID)
    ].iloc[0].to_dict()
    for key, value in llm_age_overall_expected.items():
        if pd.isna(value):
            assert pd.isna(llm_age_overall_row[key])
        else:
            assert llm_age_overall_row[key] == value
    assert pd.isna(llm_age_overall_row["cindex_mort_age_mean"])
    assert pd.isna(llm_age_overall_row["auroc_mort_age_gender_mean"])
    assert pd.isna(llm_age_overall_row["auroc_mort_stage1_age_gender_mean"])

    phenoage_age_ge_40_expected_rows = [
        _expected_prediction_fold_means(
            frame,
            minimum_age=40,
            age_hat_column="PhenoAge",
            age_accel_column="PhenoAgeAccel",
            feature_to_column={
                "phenoage_raw": "auroc_mort_age_hat_gender_mean",
                "phenoage_accel": "auroc_mort_age_accel_age_gender_mean",
            },
        )
        for frame in phenoage_fold_frames
    ]
    phenoage_age_ge_40_expected = {
        key: sum(row[key] for row in phenoage_age_ge_40_expected_rows) / len(phenoage_age_ge_40_expected_rows)
        for key in phenoage_age_ge_40_expected_rows[0]
    }
    phenoage_age_ge_40_row = summary[
        (summary["population"] == "age_ge_40") & (summary["model_id"] == PHENOAGE_MODEL_ID)
    ].iloc[0].to_dict()
    for key, value in phenoage_age_ge_40_expected.items():
        if pd.isna(value):
            assert pd.isna(phenoage_age_ge_40_row[key])
        else:
            assert phenoage_age_ge_40_row[key] == value
    assert pd.isna(phenoage_age_ge_40_row["cindex_mort_age_mean"])
    assert pd.isna(phenoage_age_ge_40_row["auroc_mort_age_gender_mean"])
    assert pd.isna(phenoage_age_ge_40_row["auroc_mort_stage1_age_gender_mean"])

    llm_age_age_ge_40_expected_rows = [
        _expected_prediction_fold_means(
            frame,
            minimum_age=40,
            age_hat_column="LLMOverallAge",
            age_accel_column="LLMOverallAgeAccel",
            feature_to_column={
                "llm_age_raw": "auroc_mort_age_hat_gender_mean",
                "llm_age_accel": "auroc_mort_age_accel_age_gender_mean",
            },
        )
        for frame in llm_age_fold_frames
    ]
    llm_age_age_ge_40_expected = {
        key: sum(row[key] for row in llm_age_age_ge_40_expected_rows) / len(llm_age_age_ge_40_expected_rows)
        for key in llm_age_age_ge_40_expected_rows[0]
    }
    llm_age_age_ge_40_row = summary[
        (summary["population"] == "age_ge_40") & (summary["model_id"] == LLM_AGE_MODEL_ID)
    ].iloc[0].to_dict()
    for key, value in llm_age_age_ge_40_expected.items():
        if pd.isna(value):
            assert pd.isna(llm_age_age_ge_40_row[key])
        else:
            assert llm_age_age_ge_40_row[key] == value
    assert pd.isna(llm_age_age_ge_40_row["cindex_mort_age_mean"])
    assert pd.isna(llm_age_age_ge_40_row["auroc_mort_age_gender_mean"])
    assert pd.isna(llm_age_age_ge_40_row["auroc_mort_stage1_age_gender_mean"])

    baseline_overall_expected_rows = [
        _expected_baseline_fold_means(covariates, train_ids=train_ids, test_ids=test_ids, minimum_age=None)
        for train_ids, test_ids in baseline_fold_specs
    ]
    baseline_overall_expected = {
        key: sum(row[key] for row in baseline_overall_expected_rows) / len(baseline_overall_expected_rows)
        for key in baseline_overall_expected_rows[0]
    }
    baseline_overall_row = summary[
        (summary["population"] == "overall") & (summary["model_id"] == BASELINE_MODEL_ID)
    ].iloc[0].to_dict()
    for key, value in baseline_overall_expected.items():
        assert baseline_overall_row[key] == value
    assert pd.isna(baseline_overall_row["cindex_age_hat_age_mean"])
    assert pd.isna(baseline_overall_row["auroc_mort_age_hat_gender_mean"])

    baseline_age_ge_40_expected_rows = [
        _expected_baseline_fold_means(covariates, train_ids=train_ids, test_ids=test_ids, minimum_age=40)
        for train_ids, test_ids in baseline_fold_specs
    ]
    baseline_age_ge_40_expected = {
        key: sum(row[key] for row in baseline_age_ge_40_expected_rows) / len(baseline_age_ge_40_expected_rows)
        for key in baseline_age_ge_40_expected_rows[0]
    }
    baseline_age_ge_40_row = summary[
        (summary["population"] == "age_ge_40") & (summary["model_id"] == BASELINE_MODEL_ID)
    ].iloc[0].to_dict()
    for key, value in baseline_age_ge_40_expected.items():
        assert baseline_age_ge_40_row[key] == value
    assert pd.isna(baseline_age_ge_40_row["cindex_age_hat_age_mean"])
    assert pd.isna(baseline_age_ge_40_row["auroc_mort_stage1_age_gender_mean"])


def test_render_longtable_includes_grouped_headers_and_population_sections() -> None:
    summary = pd.DataFrame(
        [
            {
                "model_id": BASELINE_MODEL_ID,
                "model_label": BASELINE_MODEL_LABEL,
                "population": "overall",
                "population_label": "Overall population",
                "fold_count": 5,
                "cindex_age_hat_age_mean": float("nan"),
                "cindex_mort_age_mean": 0.63,
                "cindex_mort_age_hat_mean": float("nan"),
                "cindex_mort_age_accel_mean": float("nan"),
                "auroc_mort_age_gender_mean": 0.81,
                "auroc_mort_age_hat_gender_mean": float("nan"),
                "auroc_mort_age_accel_age_gender_mean": float("nan"),
                "auroc_mort_stage1_age_gender_mean": float("nan"),
            },
            {
                "model_id": PHENOAGE_MODEL_ID,
                "model_label": PHENOAGE_MODEL_LABEL,
                "population": "overall",
                "population_label": "Overall population",
                "fold_count": 5,
                "cindex_age_hat_age_mean": 0.88,
                "cindex_mort_age_mean": float("nan"),
                "cindex_mort_age_hat_mean": 0.72,
                "cindex_mort_age_accel_mean": 0.68,
                "auroc_mort_age_gender_mean": float("nan"),
                "auroc_mort_age_hat_gender_mean": 0.82,
                "auroc_mort_age_accel_age_gender_mean": 0.83,
                "auroc_mort_stage1_age_gender_mean": float("nan"),
            },
            {
                "model_id": LLM_AGE_MODEL_ID,
                "model_label": LLM_AGE_MODEL_LABEL,
                "population": "overall",
                "population_label": "Overall population",
                "fold_count": 5,
                "cindex_age_hat_age_mean": 0.89,
                "cindex_mort_age_mean": float("nan"),
                "cindex_mort_age_hat_mean": 0.73,
                "cindex_mort_age_accel_mean": 0.67,
                "auroc_mort_age_gender_mean": float("nan"),
                "auroc_mort_age_hat_gender_mean": 0.83,
                "auroc_mort_age_accel_age_gender_mean": 0.84,
                "auroc_mort_stage1_age_gender_mean": float("nan"),
            },
            {
                "model_id": "gru_level1_latefusion",
                "model_label": "GRU-RC-LF",
                "population": "overall",
                "population_label": "Overall population",
                "fold_count": 5,
                "cindex_age_hat_age_mean": 0.91,
                "cindex_mort_age_mean": float("nan"),
                "cindex_mort_age_hat_mean": 0.74,
                "cindex_mort_age_accel_mean": 0.69,
                "auroc_mort_age_gender_mean": float("nan"),
                "auroc_mort_age_hat_gender_mean": 0.84,
                "auroc_mort_age_accel_age_gender_mean": 0.85,
                "auroc_mort_stage1_age_gender_mean": 0.83,
            },
            {
                "model_id": BASELINE_MODEL_ID,
                "model_label": BASELINE_MODEL_LABEL,
                "population": "age_ge_40",
                "population_label": "Age >= 40",
                "fold_count": 5,
                "cindex_age_hat_age_mean": float("nan"),
                "cindex_mort_age_mean": 0.64,
                "cindex_mort_age_hat_mean": float("nan"),
                "cindex_mort_age_accel_mean": float("nan"),
                "auroc_mort_age_gender_mean": 0.82,
                "auroc_mort_age_hat_gender_mean": float("nan"),
                "auroc_mort_age_accel_age_gender_mean": float("nan"),
                "auroc_mort_stage1_age_gender_mean": float("nan"),
            },
            {
                "model_id": PHENOAGE_MODEL_ID,
                "model_label": PHENOAGE_MODEL_LABEL,
                "population": "age_ge_40",
                "population_label": "Age >= 40",
                "fold_count": 5,
                "cindex_age_hat_age_mean": 0.87,
                "cindex_mort_age_mean": float("nan"),
                "cindex_mort_age_hat_mean": 0.73,
                "cindex_mort_age_accel_mean": 0.69,
                "auroc_mort_age_gender_mean": float("nan"),
                "auroc_mort_age_hat_gender_mean": 0.83,
                "auroc_mort_age_accel_age_gender_mean": 0.84,
                "auroc_mort_stage1_age_gender_mean": float("nan"),
            },
            {
                "model_id": LLM_AGE_MODEL_ID,
                "model_label": LLM_AGE_MODEL_LABEL,
                "population": "age_ge_40",
                "population_label": "Age >= 40",
                "fold_count": 5,
                "cindex_age_hat_age_mean": 0.86,
                "cindex_mort_age_mean": float("nan"),
                "cindex_mort_age_hat_mean": 0.74,
                "cindex_mort_age_accel_mean": 0.68,
                "auroc_mort_age_gender_mean": float("nan"),
                "auroc_mort_age_hat_gender_mean": 0.84,
                "auroc_mort_age_accel_age_gender_mean": 0.85,
                "auroc_mort_stage1_age_gender_mean": float("nan"),
            },
            {
                "model_id": "gru_level1_latefusion",
                "model_label": "GRU-RC-LF",
                "population": "age_ge_40",
                "population_label": "Age >= 40",
                "fold_count": 5,
                "cindex_age_hat_age_mean": 0.90,
                "cindex_mort_age_mean": float("nan"),
                "cindex_mort_age_hat_mean": 0.75,
                "cindex_mort_age_accel_mean": 0.70,
                "auroc_mort_age_gender_mean": float("nan"),
                "auroc_mort_age_hat_gender_mean": 0.85,
                "auroc_mort_age_accel_age_gender_mean": 0.86,
                "auroc_mort_stage1_age_gender_mean": 0.84,
            },
        ]
    )

    latex = render_longtable(summary)

    assert "\\begin{table*}[t]" in latex
    assert "\\centering" in latex
    assert "\\caption[Five-fold cross-validation evaluation summary for 5-year mortality prediction.]" in latex
    assert "\\label{tab:evaluation}" in latex
    assert "\\begin{tabular}" in latex
    assert "\\begingroup" in latex
    assert "\\fontsize{8}{10}\\selectfont" in latex
    assert "\\renewcommand{\\arraystretch}{0.92}" in latex
    assert "\\setlength{\\tabcolsep}{3pt}" in latex
    assert "Age C-index" in latex
    assert "Mort C-index" in latex
    assert "Mort AUROC" in latex
    assert "Overall population" in latex
    assert "Age >= 40" in latex
    assert BASELINE_MODEL_LABEL in latex
    assert PHENOAGE_MODEL_LABEL in latex
    assert LLM_AGE_MODEL_LABEL in latex
    assert "GRU-RC-LF" in latex
    assert r"C($\hat{A}$, A)" in latex
    assert "P$_1$+A+S" in latex
    assert r"$\hat{A}$+S" in latex
    assert "AA+A+S" in latex
    assert "Base & - & \\textbf{0.630} & - & - & \\textbf{0.810} & - & - & -\\\\" in latex
    assert "PhenoAge & 0.880 & - & 0.720 & 0.680 & - & 0.820 & 0.830 & -\\\\" in latex
    assert "LLM-Age & 0.890 & - & 0.730 & 0.670 & - & 0.830 & 0.840 & -\\\\" in latex
    assert "GRU-RC-LF & \\textbf{0.910} & - & \\textbf{0.740} & \\textbf{0.690} & - & \\textbf{0.840} & \\textbf{0.850} & \\textbf{0.830}\\\\" in latex
    assert "Base & - & \\textbf{0.640} & - & - & \\textbf{0.820} & - & - & -\\\\" in latex
    assert "PhenoAge & 0.870 & - & 0.730 & 0.690 & - & 0.830 & 0.840 & -\\\\" in latex
    assert "LLM-Age & 0.860 & - & 0.740 & 0.680 & - & 0.840 & 0.850 & -\\\\" in latex
    assert "GRU-RC-LF & \\textbf{0.900} & - & \\textbf{0.750} & \\textbf{0.700} & - & \\textbf{0.850} & \\textbf{0.860} & \\textbf{0.840}\\\\" in latex
    assert "AUC($M \\sim P_1 + A + S$)" not in latex
    assert TABLE_CAPTION in latex
    assert "\\end{tabular}" in latex
    assert "\\end{table*}" in latex
    assert "\\endgroup" in latex
    assert "nan" not in latex.lower()
    assert "C(AA, A)" not in latex
    assert set(REQUIRED_FEATURE_SETS) == {
        "motionage_raw",
        "motionage_accel",
        "stage1_probability",
    }
