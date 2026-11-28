from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import pandas as pd

from scripts.exploration.generate_motionage_accel_storyboard import (
    main,
    plot_matched_exemplars_figure,
    plot_weekly_mean_band_figure,
    plot_weekly_mean_grid_figure,
    prepare_storyboard_cohort,
    select_matched_exemplars,
)


matplotlib.use("Agg")


def _make_participant_motionage_frame() -> pd.DataFrame:
    rows = []
    participant_id = 1
    band_specs = [
        ("18-29", [22, 24, 26, 28, 29], [-8.0, -3.0, 0.0, 5.0, 9.0], [1, 2, 1, 2, 1]),
        ("30-44", [32, 35, 37, 41, 43], [-7.0, -2.0, 1.0, 6.0, 10.0], [2, 1, 2, 1, 2]),
        ("45-64", [47, 50, 55, 58, 62], [-6.0, -1.0, 0.5, 7.0, 11.0], [1, 2, 1, 2, 1]),
        ("65+", [66, 69, 72, 76, 81], [-5.0, -1.5, 0.0, 6.5, 12.0], [2, 1, 2, 1, 2]),
    ]
    for _band, ages, accels, sexes in band_specs:
        for age, accel, sex in zip(ages, accels, sexes):
            rows.append(
                {
                    "SEQN": participant_id,
                    "split": "train" if participant_id % 3 else "test",
                    "mortstat": 0.0 if participant_id % 4 else 1.0,
                    "participant_probability": 0.05 * participant_id,
                    "participant_logit": -2.0 + 0.1 * participant_id,
                    "n_windows": 2,
                    "RIDAGEYR": age,
                    "RIAGENDR": sex,
                    "MotionAge": age + accel,
                    "MotionAgeAccel": accel,
                }
            )
            participant_id += 1
    return pd.DataFrame(rows)


def _build_mock_fold_root(tmp_path: Path) -> Path:
    fold_root = tmp_path / "fold_0" / "motionage_no_clamp"
    mapping_dir = fold_root / "mapping"
    mapping_dir.mkdir(parents=True)
    _make_participant_motionage_frame().to_csv(mapping_dir / "participant_motionage.csv", index=False)
    return fold_root


def _build_mock_fitbit_parquet(tmp_path: Path) -> Path:
    fitbit_path = tmp_path / "fitbit_downsampled.parquet"
    rows = []
    for participant_id in range(1, 21):
        for day in (1, 2):
            for hour in (6, 12, 18):
                rows.append(
                    {
                        "SEQN": participant_id,
                        "PAXDAY": day,
                        "PAXHOUR": hour,
                        "attention_flag": 1 if hour >= 12 else 0,
                        "intensity_mean": participant_id * 10 + day * 2 + hour,
                    }
                )
    pd.DataFrame(rows).to_parquet(fitbit_path, index=False)
    return fitbit_path


def test_prepare_storyboard_cohort_assigns_age_bands_and_accel_strata(tmp_path: Path) -> None:
    fold_root = _build_mock_fold_root(tmp_path)

    cohort = prepare_storyboard_cohort(fold_root)

    assert set(cohort["age_band"].astype(str)) == {"18-29", "30-44", "45-64", "65+"}
    strata = cohort["accel_stratum"].dropna().astype(str)
    assert {"low accel", "mid accel", "high accel"}.issubset(set(strata))


def test_select_matched_exemplars_prefers_same_sex_and_small_age_gap() -> None:
    cohort = pd.DataFrame(
        {
            "SEQN": [10, 11, 12, 13],
            "RIDAGEYR": [52, 53, 58, 60],
            "RIAGENDR": [1, 1, 2, 2],
            "age_band": ["45-64"] * 4,
            "MotionAge": [45.0, 70.0, 49.0, 76.0],
            "MotionAgeAccel": [-7.0, 17.0, -9.0, 16.0],
            "accel_stratum": ["low accel", "high accel", "low accel", "high accel"],
        }
    )

    selected = select_matched_exemplars(cohort)

    assert list(selected["SEQN"]) == [10, 11]
    assert selected["match_rank"].tolist() == [0, 0]


def test_select_matched_exemplars_prefers_representative_nonflat_profiles_when_available() -> None:
    cohort = pd.DataFrame(
        {
            "SEQN": [10, 11, 14, 12, 13, 15],
            "RIDAGEYR": [52, 52, 53, 52, 52, 53],
            "RIAGENDR": [1, 1, 1, 1, 1, 1],
            "age_band": ["45-64"] * 6,
            "MotionAge": [32.0, 40.0, 41.0, 64.0, 72.0, 63.0],
            "MotionAgeAccel": [-20.0, -12.0, -11.0, 12.0, 20.0, 11.0],
            "accel_stratum": [
                "low accel",
                "low accel",
                "low accel",
                "high accel",
                "high accel",
                "high accel",
            ],
        }
    )
    fitbit = pd.DataFrame(
        {
            "SEQN": [10, 10, 10, 11, 11, 11, 14, 14, 14, 12, 12, 12, 13, 13, 13, 15, 15, 15],
            "age_band": ["45-64"] * 18,
            "accel_stratum": [
                "low accel",
                "low accel",
                "low accel",
                "low accel",
                "low accel",
                "low accel",
                "low accel",
                "low accel",
                "low accel",
                "high accel",
                "high accel",
                "high accel",
                "high accel",
                "high accel",
                "high accel",
                "high accel",
                "high accel",
                "high accel",
            ],
            "hour_index": [0, 1, 2] * 6,
            "intensity_mean": [
                0.0, 0.0, 0.0,
                100.0, 200.0, 300.0,
                110.0, 210.0, 310.0,
                50.0, 100.0, 50.0,
                0.0, 0.0, 0.0,
                55.0, 105.0, 60.0,
            ],
        }
    )

    selected = select_matched_exemplars(cohort, fitbit)

    assert list(selected["SEQN"]) == [11, 12]
    assert selected["example_role"].tolist() == ["low accel", "high accel"]


def test_plot_weekly_mean_band_figure_uses_clear_labels_and_no_title() -> None:
    import matplotlib.pyplot as plt

    band = pd.DataFrame(
        {
            "age_band": ["18-29"] * 9,
            "accel_stratum": [
                "low accel",
                "low accel",
                "low accel",
                "mid accel",
                "mid accel",
                "mid accel",
                "high accel",
                "high accel",
                "high accel",
            ],
            "hour_index": [0, 24, 48] * 3,
            "intensity_mean": [250.0, 280.0, 260.0, 220.0, 245.0, 230.0, 180.0, 205.0, 190.0],
        }
    )

    fig, ax = plot_weekly_mean_band_figure(band, age_band="18-29")
    legend = ax.get_legend()

    assert ax.get_title() == ""
    assert legend is not None
    assert legend.get_title().get_text() == "MotionAge relative to chronological age"
    assert [text.get_text() for text in legend.texts] == ["Younger", "Age-matched", "Older"]

    plt.close(fig)


def test_plot_weekly_mean_grid_figure_shows_one_shared_legend() -> None:
    import matplotlib.pyplot as plt

    rows = []
    for age_band, offset in zip(["18-29", "30-44", "45-64", "65+"], [0.0, 20.0, 40.0, 60.0]):
        for stratum, level in [("low accel", 260.0), ("mid accel", 230.0), ("high accel", 190.0)]:
            for hour_index in (0, 24, 48):
                rows.append(
                    {
                        "age_band": age_band,
                        "accel_stratum": stratum,
                        "hour_index": hour_index,
                        "intensity_mean": level + offset + hour_index * 0.1,
                    }
                )
    fitbit = pd.DataFrame(rows)

    fig, axes = plot_weekly_mean_grid_figure(fitbit)

    assert len(axes) == 4
    assert sum(1 for ax in axes if ax.get_legend() is not None) == 0
    assert len(fig.legends) == 1
    assert fig.legends[0].get_title().get_text() == "MotionAge relative to chronological age"
    assert [text.get_text() for text in fig.legends[0].texts] == ["Younger", "Age-matched", "Older"]

    plt.close(fig)


def test_plot_matched_exemplars_figure_uses_shared_y_limits() -> None:
    import matplotlib.pyplot as plt

    exemplars = pd.DataFrame(
        {
            "SEQN": [1, 2, 3, 4, 5, 6, 7, 8],
            "RIDAGEYR": [24, 24, 35, 35, 55, 55, 70, 70],
            "MotionAge": [20.0, 30.0, 31.0, 44.0, 48.0, 68.0, 62.0, 85.0],
            "MotionAgeAccel": [-4.0, 6.0, -4.0, 9.0, -7.0, 13.0, -8.0, 15.0],
            "age_band": ["18-29", "18-29", "30-44", "30-44", "45-64", "45-64", "65+", "65+"],
            "example_role": [
                "low accel",
                "high accel",
                "low accel",
                "high accel",
                "low accel",
                "high accel",
                "low accel",
                "high accel",
            ],
        }
    )
    fitbit_rows = []
    profile_specs = {
        1: [40.0, 90.0, 50.0],
        2: [30.0, 80.0, 35.0],
        3: [60.0, 140.0, 70.0],
        4: [50.0, 120.0, 55.0],
        5: [80.0, 220.0, 95.0],
        6: [40.0, 150.0, 50.0],
        7: [100.0, 320.0, 115.0],
        8: [20.0, 90.0, 25.0],
    }
    for seqn, values in profile_specs.items():
        for hour_index, intensity in zip([0, 24, 48], values):
            fitbit_rows.append(
                {
                    "SEQN": seqn,
                    "hour_index": hour_index,
                    "intensity_mean": intensity,
                }
            )
    fitbit = pd.DataFrame(fitbit_rows)

    fig, axes = plot_matched_exemplars_figure(fitbit, exemplars)

    y_limits = [ax.get_ylim() for ax in axes]
    assert len(y_limits) == 4
    assert all(y_limit == y_limits[0] for y_limit in y_limits[1:])

    plt.close(fig)


def test_generate_motionage_accel_storyboard_writes_expected_outputs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    fold_root = _build_mock_fold_root(tmp_path)
    fitbit_path = _build_mock_fitbit_parquet(tmp_path)
    output_dir = tmp_path / "artifacts"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_motionage_accel_storyboard.py",
            "--fold-root",
            str(fold_root),
            "--fitbit-parquet",
            str(fitbit_path),
            "--output-dir",
            str(output_dir),
        ],
    )

    main()

    expected = [
        output_dir / "accel_distribution_by_age_band.png",
        output_dir / "accel_distribution_by_age_band.pdf",
        output_dir / "weekly_mean_by_accel_strata_18_29.png",
        output_dir / "weekly_mean_by_accel_strata_30_44.png",
        output_dir / "weekly_mean_by_accel_strata_45_64.png",
        output_dir / "weekly_mean_by_accel_strata_65_plus.png",
        output_dir / "weekly_mean_by_accel_strata_grid.png",
        output_dir / "weekly_mean_by_accel_strata_grid.pdf",
        output_dir / "matched_exemplars.png",
        output_dir / "matched_exemplars.pdf",
        output_dir / "storyboard_counts.csv",
        output_dir / "matched_exemplars.csv",
    ]
    assert all(path.exists() for path in expected)
