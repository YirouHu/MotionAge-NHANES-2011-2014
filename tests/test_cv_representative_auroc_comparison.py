from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd
from sklearn.metrics import roc_auc_score

from scripts.experiments.comparison.run_cv_representative_fold_auroc_comparison import (
    BASELINE_MODEL_ID,
    BASELINE_PLOT_LABEL,
    build_pooled_plot_summary,
    build_representative_plot_summary,
    collect_baseline_fold_aurocs,
    collect_model_fold_aurocs,
    select_representative_folds,
)
from src.visualization.motionage import plot_experiment_family_auroc_bars


matplotlib.use("Agg")


def _write_fold_predictions(
    fold_dir: Path,
    *,
    seqns: list[int],
    ages: list[int],
    sexes: list[int],
    targets: list[int],
    motionages: list[float],
    motionage_accels: list[float],
    chrono_probs: list[float],
    raw_probs: list[float],
    accel_probs: list[float],
    stage1_probs: list[float],
) -> None:
    secondary_dir = fold_dir / "motionage_no_clamp" / "secondary_models"
    secondary_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, float | int | str]] = []
    for seqn, payload in zip(
        seqns,
        zip(
            ages,
            sexes,
            targets,
            motionages,
            motionage_accels,
            chrono_probs,
            raw_probs,
            accel_probs,
            stage1_probs,
            strict=True,
        ),
        strict=True,
    ):
        age, sex, target, motionage, motionage_accel, chrono_prob, raw_prob, accel_prob, stage1_prob = payload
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
                    "participant_logit": 0.0,
                }
            )

    pd.DataFrame(rows).to_csv(secondary_dir / "participant_predictions.csv", index=False)
    (fold_dir / "fold_summary.json").write_text("{}", encoding="utf-8")


def _write_fold_split(fold_root: Path, *, fold_index: int, train_ids: list[int], test_ids: list[int]) -> None:
    fold_dir = fold_root / f"fold_{fold_index}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"SEQN": train_ids}).to_csv(fold_dir / "train_ids.csv", index=False)
    pd.DataFrame({"SEQN": test_ids}).to_csv(fold_dir / "test_ids.csv", index=False)


def _build_cv_fixture(tmp_path: Path) -> tuple[Path, list[float]]:
    cv_root = tmp_path / "cv_root"
    complete_model = cv_root / "gru_fitbit_only"
    incomplete_model = cv_root / "transformer_fitbit_only"

    ages = [38, 44, 51, 62, 69, 77]
    sexes = [1, 2, 1, 2, 1, 2]
    targets = [0, 0, 0, 1, 1, 1]
    motionages = [35.0, 42.0, 50.0, 65.0, 71.0, 80.0]
    motionage_accels = [-3.0, -2.0, -1.0, 3.0, 4.0, 5.0]

    accel_templates = [
        [0.30, 0.20, 0.80, 0.40, 0.70, 0.60],
        [0.20, 0.30, 0.40, 0.50, 0.70, 0.60],
        [0.10, 0.20, 0.40, 0.30, 0.80, 0.90],
        [0.10, 0.20, 0.30, 0.70, 0.80, 0.60],
        [0.10, 0.20, 0.30, 0.80, 0.60, 0.90],
    ]
    raw_templates = [
        [0.10, 0.30, 0.40, 0.50, 0.80, 0.90],
        [0.20, 0.10, 0.30, 0.60, 0.80, 0.70],
        [0.10, 0.20, 0.35, 0.55, 0.75, 0.85],
        [0.20, 0.10, 0.25, 0.65, 0.85, 0.75],
        [0.10, 0.20, 0.50, 0.40, 0.80, 0.90],
    ]
    stage1_templates = [
        [0.15, 0.25, 0.70, 0.35, 0.75, 0.65],
        [0.15, 0.25, 0.35, 0.55, 0.75, 0.65],
        [0.10, 0.25, 0.45, 0.35, 0.75, 0.95],
        [0.10, 0.20, 0.35, 0.75, 0.85, 0.65],
        [0.15, 0.20, 0.45, 0.35, 0.85, 0.95],
    ]
    chrono_probs = [0.10, 0.25, 0.35, 0.60, 0.75, 0.85]

    expected_accel_aurocs: list[float] = []
    for fold_index, (raw_probs, accel_probs, stage1_probs) in enumerate(
        zip(raw_templates, accel_templates, stage1_templates, strict=True)
    ):
        seqns = [fold_index * 1000 + value for value in range(1, 7)]
        expected_accel_aurocs.append(float(roc_auc_score(targets, accel_probs)))
        _write_fold_predictions(
            complete_model / f"fold_{fold_index}",
            seqns=seqns,
            ages=ages,
            sexes=sexes,
            targets=targets,
            motionages=motionages,
            motionage_accels=motionage_accels,
            chrono_probs=chrono_probs,
            raw_probs=raw_probs,
            accel_probs=accel_probs,
            stage1_probs=stage1_probs,
        )

    for fold_index in range(4):
        seqns = [10000 + fold_index * 1000 + value for value in range(1, 7)]
        _write_fold_predictions(
            incomplete_model / f"fold_{fold_index}",
            seqns=seqns,
            ages=ages,
            sexes=sexes,
            targets=targets,
            motionages=motionages,
            motionage_accels=motionage_accels,
            chrono_probs=chrono_probs,
            raw_probs=raw_templates[fold_index],
            accel_probs=accel_templates[fold_index],
            stage1_probs=stage1_templates[fold_index],
        )

    return cv_root, expected_accel_aurocs


def _build_baseline_fixture(tmp_path: Path) -> tuple[Path, Path]:
    fold_root = tmp_path / "folds"
    covariates_path = tmp_path / "covariates.parquet"

    rows: list[dict[str, int]] = []
    for fold_index in range(5):
        train_ids = [fold_index * 100 + value for value in range(1, 9)]
        test_ids = [fold_index * 100 + value for value in range(9, 15)]
        _write_fold_split(fold_root, fold_index=fold_index, train_ids=train_ids, test_ids=test_ids)
        rows.extend(
            [
                {"SEQN": train_ids[0], "mortstat": 0, "RIDAGEYR": 28, "RIAGENDR": 1},
                {"SEQN": train_ids[1], "mortstat": 0, "RIDAGEYR": 34, "RIAGENDR": 2},
                {"SEQN": train_ids[2], "mortstat": 0, "RIDAGEYR": 41, "RIAGENDR": 1},
                {"SEQN": train_ids[3], "mortstat": 0, "RIDAGEYR": 48, "RIAGENDR": 2},
                {"SEQN": train_ids[4], "mortstat": 1, "RIDAGEYR": 61, "RIAGENDR": 1},
                {"SEQN": train_ids[5], "mortstat": 1, "RIDAGEYR": 68, "RIAGENDR": 2},
                {"SEQN": train_ids[6], "mortstat": 1, "RIDAGEYR": 74, "RIAGENDR": 1},
                {"SEQN": train_ids[7], "mortstat": 1, "RIDAGEYR": 82, "RIAGENDR": 2},
                {"SEQN": test_ids[0], "mortstat": 0, "RIDAGEYR": 36 + fold_index, "RIAGENDR": 1},
                {"SEQN": test_ids[1], "mortstat": 0, "RIDAGEYR": 43 + fold_index, "RIAGENDR": 2},
                {"SEQN": test_ids[2], "mortstat": 0, "RIDAGEYR": 50 + fold_index, "RIAGENDR": 1},
                {"SEQN": test_ids[3], "mortstat": 1, "RIDAGEYR": 63 + fold_index, "RIAGENDR": 2},
                {"SEQN": test_ids[4], "mortstat": 1, "RIDAGEYR": 71 + fold_index, "RIAGENDR": 1},
                {"SEQN": test_ids[5], "mortstat": 1, "RIDAGEYR": 80 + fold_index, "RIAGENDR": 2},
            ]
        )

    pd.DataFrame(rows).to_parquet(covariates_path, index=False)
    return fold_root, covariates_path


def test_collect_model_fold_aurocs_and_select_representative_fold_by_mean_proximity(tmp_path: Path) -> None:
    cv_root, expected_accel_aurocs = _build_cv_fixture(tmp_path)

    fold_metrics = collect_model_fold_aurocs(cv_root, expected_folds=5)

    assert fold_metrics["model_id"].tolist() == ["gru_fitbit_only"] * 5
    assert fold_metrics["fold_index"].tolist() == [0, 1, 2, 3, 4]

    expected_reference = sum(expected_accel_aurocs) / len(expected_accel_aurocs)
    expected_fold = min(
        range(5),
        key=lambda fold_index: (abs(expected_accel_aurocs[fold_index] - expected_reference), fold_index),
    )

    selection = select_representative_folds(
        fold_metrics,
        score_column="motionage_accel_auroc",
        selection_rule="closest_to_mean",
    )

    assert selection["model_id"].tolist() == ["gru_fitbit_only"]
    assert selection["fold_index"].tolist() == [expected_fold]
    assert selection["selection_rule"].tolist() == ["closest_to_mean"]
    assert selection["selection_column"].tolist() == ["motionage_accel_auroc"]
    assert selection["selection_reference_value"].tolist() == [expected_reference]
    assert selection["selection_abs_delta"].tolist() == [
        abs(expected_accel_aurocs[expected_fold] - expected_reference)
    ]


def test_build_representative_plot_summary_supports_baseline_single_bar_rows(tmp_path: Path) -> None:
    cv_root, _ = _build_cv_fixture(tmp_path)
    fold_root, covariates_path = _build_baseline_fixture(tmp_path)

    model_selection = select_representative_folds(
        collect_model_fold_aurocs(cv_root, expected_folds=5),
        score_column="motionage_accel_auroc",
        selection_rule="closest_to_mean",
    )
    baseline_selection = select_representative_folds(
        collect_baseline_fold_aurocs(
            fold_root=fold_root,
            covariates_parquet=covariates_path,
            expected_folds=5,
        ),
        score_column="baseline_age_gender_auroc",
        selection_rule="closest_to_mean",
    )

    summary = build_representative_plot_summary(
        model_selection,
        baseline_selection=baseline_selection,
        n_resamples=60,
        seed=7,
    )

    assert set(summary["metric"]) == {"raw_stage1", "raw_age", "age_accel", "single_bar"}
    assert BASELINE_MODEL_ID in summary["model_id"].tolist()
    assert BASELINE_PLOT_LABEL in summary["label"].tolist()
    assert (summary["ci_lower"] <= summary["auc"]).all()
    assert (summary["auc"] <= summary["ci_upper"]).all()

    output_path = tmp_path / "representative_plot.png"
    plot_experiment_family_auroc_bars(
        summary,
        output_path=output_path,
        row_order=[BASELINE_PLOT_LABEL] + model_selection["label"].tolist(),
        title="",
        subtitle=None,
        xmin=0.4,
        xmax=1.0,
    )
    assert output_path.exists()


def test_build_pooled_plot_summary_combines_all_test_folds(tmp_path: Path) -> None:
    cv_root, _ = _build_cv_fixture(tmp_path)
    fold_root, covariates_path = _build_baseline_fixture(tmp_path)

    model_fold_metrics = collect_model_fold_aurocs(cv_root, expected_folds=5)
    baseline_fold_metrics = collect_baseline_fold_aurocs(
        fold_root=fold_root,
        covariates_parquet=covariates_path,
        expected_folds=5,
    )

    summary = build_pooled_plot_summary(
        model_fold_metrics,
        baseline_fold_metrics=baseline_fold_metrics,
        n_resamples=60,
        seed=11,
    )

    model_paths = model_fold_metrics[model_fold_metrics["model_id"] == "gru_fitbit_only"][
        "participant_predictions_path"
    ].tolist()
    pooled_model_rows = pd.concat(
        [pd.read_csv(path).query("split == 'test'") for path in model_paths],
        ignore_index=True,
    )
    expected_pooled_accel = roc_auc_score(
        pooled_model_rows.loc[pooled_model_rows["feature_set"] == "motionage_accel", "target"],
        pooled_model_rows.loc[pooled_model_rows["feature_set"] == "motionage_accel", "probability"],
    )
    pooled_accel_row = summary[
        (summary["model_id"] == "gru_fitbit_only") & (summary["metric"] == "age_accel")
    ].iloc[0]
    assert pooled_accel_row["auc"] == expected_pooled_accel
    assert pooled_accel_row["fold_count"] == 5
    assert pooled_accel_row["n_test_participants"] == 30
    assert pooled_accel_row["aggregation_mode"] == "pooled_test_folds"

    baseline_row = summary[summary["model_id"] == BASELINE_MODEL_ID].iloc[0]
    assert baseline_row["metric"] == "single_bar"
    assert baseline_row["fold_count"] == 5
    assert baseline_row["aggregation_mode"] == "pooled_test_folds"
