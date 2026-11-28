from __future__ import annotations

from pathlib import Path

import pandas as pd

from scripts.exploration.generate_motionage_survival_storyboard import (
    assemble_survival_cohort,
    compute_kaplan_meier_curve,
)


def test_compute_kaplan_meier_curve_accounts_for_censoring() -> None:
    curve = compute_kaplan_meier_curve(
        durations=pd.Series([1.0, 2.0, 2.0, 3.0]),
        events=pd.Series([1, 0, 1, 1]),
    )
    assert curve["time_months"].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert curve["survival_probability"].tolist() == [1.0, 0.75, 0.5, 0.0]
    assert curve["n_risk"].tolist() == [4, 4, 3, 1]
    assert curve["n_events"].tolist() == [0, 1, 1, 1]


def test_assemble_survival_cohort_merges_followup_and_assigns_strata(tmp_path: Path) -> None:
    fold_root = tmp_path / "fold_0" / "mapping"
    fold_root.mkdir(parents=True)

    participant_rows: list[dict[str, float | int | str]] = []
    mortality_rows: list[dict[str, float | int]] = []
    seqn = 1000
    age_band_starts = [18, 30, 45, 65]
    for band_index, band_start in enumerate(age_band_starts):
        for offset, accel in enumerate([1.0, 2.0, 3.0, 4.0, 5.0]):
            participant_rows.append(
                {
                    "SEQN": seqn,
                    "split": "train",
                    "mortstat": int((offset + band_index) % 2 == 0),
                    "participant_probability": 0.1 * (offset + 1),
                    "participant_logit": float(offset),
                    "n_windows": 2,
                    "RIDAGEYR": band_start + offset,
                    "RIAGENDR": 1 if offset % 2 == 0 else 2,
                    "MotionAge": band_start + offset + accel,
                    "MotionAgeAccel": accel,
                }
            )
            mortality_rows.append(
                {
                    "SEQN": seqn,
                    "mortstat": int(offset % 2 == 0),
                    "permth_int": 50 + offset + band_index,
                }
            )
            seqn += 1

    participant_path = fold_root / "participant_motionage.csv"
    mortality_path = tmp_path / "mortality.csv"
    pd.DataFrame(participant_rows).to_csv(participant_path, index=False)
    pd.DataFrame(mortality_rows).to_csv(mortality_path, index=False)

    frame = assemble_survival_cohort(fold_root.parent, mortality_path)

    assert len(frame) == 20
    assert frame["SEQN"].nunique() == 20
    assert frame["time_months"].notna().all()
    assert frame["event"].isin([0, 1]).all()

    counts = frame["accel_stratum"].astype("object").value_counts(dropna=False).to_dict()
    assert counts["low accel"] == 4
    assert counts["mid accel"] == 4
    assert counts["high accel"] == 4
    assert frame["accel_stratum"].isna().sum() == 8


def test_assemble_survival_cohort_administratively_censors_at_60_months(tmp_path: Path) -> None:
    mapping_dir = tmp_path / "fold_0" / "mapping"
    mapping_dir.mkdir(parents=True)

    pd.DataFrame(
        [
            {
                "SEQN": 1,
                "split": "train",
                "mortstat": 1,
                "participant_probability": 0.3,
                "participant_logit": 0.0,
                "n_windows": 2,
                "RIDAGEYR": 40,
                "RIAGENDR": 1,
                "MotionAge": 39.0,
                "MotionAgeAccel": -1.0,
            },
            {
                "SEQN": 2,
                "split": "train",
                "mortstat": 1,
                "participant_probability": 0.7,
                "participant_logit": 1.0,
                "n_windows": 2,
                "RIDAGEYR": 40,
                "RIAGENDR": 2,
                "MotionAge": 45.0,
                "MotionAgeAccel": 5.0,
            },
        ]
    ).to_csv(mapping_dir / "participant_motionage.csv", index=False)
    pd.DataFrame(
        [
            {"SEQN": 1, "mortstat": 1, "permth_int": 48},
            {"SEQN": 2, "mortstat": 1, "permth_int": 84},
        ]
    ).to_csv(tmp_path / "mortality.csv", index=False)

    frame = assemble_survival_cohort(mapping_dir.parent, tmp_path / "mortality.csv")
    frame = frame.sort_values("SEQN").reset_index(drop=True)

    assert frame.loc[0, "time_months"] == 48
    assert frame.loc[0, "event"] == 1
    assert frame.loc[1, "time_months"] == 60
    assert frame.loc[1, "event"] == 0
