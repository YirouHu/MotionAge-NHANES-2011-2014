"""Tests for the one-time activity/mortstat join preprocessing script."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from scripts.data.mortstat.prepare_activity_mortstat_joined import main


def test_prepare_activity_mortstat_joined_derives_fixed_horizon_overlap(
    tmp_path: Path,
    monkeypatch,
) -> None:
    activity_parquet = tmp_path / "fitbit_downsampled.parquet"
    nhanes_csv = tmp_path / "NHANES_total.csv"
    output_parquet = tmp_path / "activity_mortstat_joined.parquet"
    participants_csv = tmp_path / "activity_mortstat_participant_summary.csv"

    activity = pd.DataFrame(
        {
            "SEQN": [1.0, 1.0, 2.0, 3.0, 4.0],
            "interval_group": [0, 1, 0, 0, 0],
            "PAXDAY": [1, 1, 2, 3, 4],
            "intensity_mean": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    )
    activity.to_parquet(activity_parquet, index=False)

    nhanes = pd.DataFrame(
        {
            "SEQN": [1, 2, 3, 4, 5],
            "RIDAGEYR": [41, 52, 63, 74, 85],
            "mortstat": [0, 1, 1, 2, 1],
            "permth_int": [120, 24, 72, 18, None],
        }
    )
    nhanes.to_csv(nhanes_csv, index=False)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_activity_mortstat_joined.py",
            "--activity-parquet",
            str(activity_parquet),
            "--nhanes-csv",
            str(nhanes_csv),
            "--output-parquet",
            str(output_parquet),
            "--participants-csv",
            str(participants_csv),
            "--followup-months",
            "60",
        ],
    )

    main()

    exported = pd.read_parquet(output_parquet)
    participants = pd.read_csv(participants_csv)

    assert exported["SEQN"].tolist() == [1, 1, 2, 3]
    assert exported["mortstat"].tolist() == [0, 0, 1, 0]
    assert exported["RIDAGEYR"].tolist() == [41, 41, 52, 63]
    assert exported["permth_int"].tolist() == [120, 120, 24, 72]
    assert participants.to_dict(orient="records") == [
        {"SEQN": 1, "RIDAGEYR": 41, "permth_int": 120, "mortstat": 0, "n_activity_rows": 2},
        {"SEQN": 2, "RIDAGEYR": 52, "permth_int": 24, "mortstat": 1, "n_activity_rows": 1},
        {"SEQN": 3, "RIDAGEYR": 63, "permth_int": 72, "mortstat": 0, "n_activity_rows": 1},
    ]
