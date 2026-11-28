from __future__ import annotations

from pathlib import Path

import pandas as pd

from scripts.exploration import generate_hourly_agegroup_figures as hourly_figures
from src.preprocessing.constant import FitBitColumns


def _synthetic_hourly_frame() -> pd.DataFrame:
    rows: list[dict[str, float | int]] = []
    participant_specs = [
        (1001, 8),
        (1002, 14),
        (1003, 24),
        (1004, 36),
        (1005, 54),
        (1006, 70),
    ]
    for seqn, age in participant_specs:
        for day in (2, 3):
            for hour in (0, 12):
                rows.append(
                    {
                        FitBitColumns.ID: seqn,
                        FitBitColumns.DAY: day,
                        FitBitColumns.HOUR: hour,
                        FitBitColumns.ATTENTION_FLAG: 1 if hour == 12 else 0,
                        FitBitColumns.INTENSITY_MEAN: float(age + day + hour / 24.0),
                        "RIDAGEYR": age,
                    }
                )
    return pd.DataFrame(rows)


def test_generate_hourly_agegroup_figures_saves_three_individual_panels(
    monkeypatch, tmp_path: Path
) -> None:
    merged = _synthetic_hourly_frame()
    merged_attention = merged[merged[FitBitColumns.ATTENTION_FLAG] == 1].copy()

    monkeypatch.setattr(
        hourly_figures,
        "load_plot_frames",
        lambda fitbit_parquet, age_csv: (merged, merged_attention),
    )

    saved = hourly_figures.generate_hourly_agegroup_figures(output_dir=tmp_path, dpi=72)
    saved_names = sorted(path.name for path in saved)

    assert "hourly_mean_before_attention.pdf" in saved_names
    assert "hourly_mean_after_attention.pdf" in saved_names
    assert "hourly_attention_flag.pdf" in saved_names
    assert "hourly_mean_before_attention.png" in saved_names
    assert "hourly_mean_after_attention.png" in saved_names
    assert "hourly_attention_flag.png" in saved_names
    assert all("triptych" not in name for name in saved_names)
