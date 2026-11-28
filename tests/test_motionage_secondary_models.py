from __future__ import annotations

import pandas as pd

from src.analysis.motionage.secondary_models import run_secondary_evaluation


def test_run_secondary_evaluation_returns_canonical_prediction_tables() -> None:
    participants = pd.DataFrame(
        {
            "SEQN": [1, 2, 3, 4, 5, 6],
            "split": ["train", "train", "train", "test", "test", "test"],
            "target": [0, 1, 0, 1, 0, 1],
            "RIDAGEYR": [60, 61, 62, 63, 64, 65],
            "RIAGENDR": [1, 2, 1, 2, 1, 2],
            "participant_probability": [0.1, 0.8, 0.3, 0.7, 0.2, 0.9],
            "MotionAge": [58.0, 66.0, 61.0, 67.0, 62.0, 70.0],
            "MotionAgeAccel": [-2.0, 5.0, -1.0, 4.0, -2.0, 5.0],
        }
    )

    metrics_df, prediction_tables = run_secondary_evaluation(
        participants,
        fit_partitions=["train"],
        estimator_config={"type": "logistic_regression", "params": {"max_iter": 1000}},
        feature_sets=[
            {"name": "chronological_age_baseline", "columns": ["RIDAGEYR", "RIAGENDR"], "enabled": True},
            {"name": "motionage_accel", "columns": ["MotionAgeAccel", "RIDAGEYR", "RIAGENDR"], "enabled": True},
        ],
        target_column="target",
        id_column="SEQN",
        carry_columns=["RIDAGEYR", "RIAGENDR"],
    )

    assert set(metrics_df["feature_set"].tolist()) == {"chronological_age_baseline", "motionage_accel"}
    assert set(prediction_tables.keys()) == {"chronological_age_baseline", "motionage_accel"}

    accel_predictions = prediction_tables["motionage_accel"]
    assert list(accel_predictions.columns) == [
        "SEQN",
        "split",
        "target",
        "feature_set",
        "probability",
        "RIDAGEYR",
        "RIAGENDR",
    ]
    assert set(accel_predictions["split"]) == {"train", "test"}
