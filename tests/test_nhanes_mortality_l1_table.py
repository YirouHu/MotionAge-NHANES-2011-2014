from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from scripts.reports.data import nhanes_mortality_l1_table


def test_build_summary_frame_and_render_latex_from_code_defined_l1_features(tmp_path: Path) -> None:
    input_csv = tmp_path / "nhanes_mortality_all_features.csv"
    output_dir = tmp_path / "report"

    pd.DataFrame(
        {
            "SEQN": [1, 2, 3, 4],
            "mortstat": [1, 0, 0, 1],
            "permth_int": [12, 100, 90, 24],
            "RIDAGEYR": [60, 40, 50, 30],
            "RIAGENDR": [1, 2, 2, 1],
            "INDHHINC": [1, 11, 99, None],
            "BMXBMI": [30.0, 25.0, 28.0, 27.0],
            "BMXWAIST": [100.0, 80.0, 90.0, 85.0],
            "BPXDI": [80.0, 70.0, 75.0, 65.0],
            "BPXSY": [130.0, 120.0, 125.0, 115.0],
            "LBXGH": [5.0, 6.0, 7.0, 8.0],
        }
    ).to_csv(input_csv, index=False)

    summary = nhanes_mortality_l1_table.build_summary_frame(pd.read_csv(input_csv))

    assert summary["characteristic"].tolist() == [
        "Mortality, n (\\%)",
        "Age, years (mean $\\pm$ SD)",
        "Sex",
        "\\quad Male, n (\\%)",
        "\\quad Female, n (\\%)",
        "Annual Household Income",
        "\\quad \\$0 to \\$4,999, n (\\%)",
        "\\quad \\$75,000 and over, n (\\%)",
        "\\quad Don't know, n (\\%)",
        "\\quad Missing, n (\\%)",
        "BMI (mean $\\pm$ SD)",
        "Waist Circumference (cm) (mean $\\pm$ SD)",
        "Diastolic Blood Pressure (mmHg) (mean $\\pm$ SD)",
        "Systolic Blood Pressure (mmHg) (mean $\\pm$ SD)",
    ]
    assert summary["overall"].tolist() == [
        "2 (50.0\\%)",
        "45.0 $\\pm$ 12.9",
        "",
        "2 (50.0\\%)",
        "2 (50.0\\%)",
        "",
        "1 (25.0\\%)",
        "1 (25.0\\%)",
        "1 (25.0\\%)",
        "1 (25.0\\%)",
        "27.5 $\\pm$ 2.1",
        "88.8 $\\pm$ 8.5",
        "72.5 $\\pm$ 6.5",
        "122.5 $\\pm$ 6.5",
    ]

    latex = nhanes_mortality_l1_table.render_latex_table(summary, total_n=4)

    assert "\\textbf{Characteristic} & \\textbf{Overall (N=4)}" in latex
    assert "Mortality, n (\\%) & 2 (50.0\\%)\\\\" in latex
    assert "Annual Household Income & \\\\" in latex
    assert "Race/Ethnicity" not in latex
    assert "LBXGH" not in latex

    old_argv = sys.argv
    try:
        sys.argv = [
            "nhanes_mortality_l1_table.py",
            "--input-path",
            str(input_csv),
            "--output-dir",
            str(output_dir),
        ]
        nhanes_mortality_l1_table.main()
    finally:
        sys.argv = old_argv

    summary_path = output_dir / "summary.csv"
    latex_path = output_dir / "table.tex"
    assert summary_path.exists()
    assert latex_path.exists()

    written_summary = pd.read_csv(summary_path)
    assert written_summary["characteristic"].tolist() == summary["characteristic"].tolist()
    assert latex_path.read_text(encoding="utf-8") == latex


def test_main_filters_to_requested_participant_ids(tmp_path: Path) -> None:
    input_csv = tmp_path / "nhanes_mortality_all_features.csv"
    participant_ids_csv = tmp_path / "participant_ids.csv"
    output_dir = tmp_path / "report"

    pd.DataFrame(
        {
            "SEQN": [1, 2, 3, 4],
            "mortstat": [1, 0, 0, 1],
            "permth_int": [12, 100, 90, 24],
            "RIDAGEYR": [60, 40, 50, 30],
            "RIAGENDR": [1, 2, 2, 1],
            "INDHHINC": [1, 11, 99, None],
            "BMXBMI": [30.0, 25.0, 28.0, 27.0],
            "BMXWAIST": [100.0, 80.0, 90.0, 85.0],
            "BPXDI": [80.0, 70.0, 75.0, 65.0],
            "BPXSY": [130.0, 120.0, 125.0, 115.0],
            "LBXGH": [5.0, 6.0, 7.0, 8.0],
        }
    ).to_csv(input_csv, index=False)

    pd.DataFrame({"SEQN": [1, 3, 4]}).to_csv(participant_ids_csv, index=False)

    old_argv = sys.argv
    try:
        sys.argv = [
            "nhanes_mortality_l1_table.py",
            "--input-path",
            str(input_csv),
            "--output-dir",
            str(output_dir),
            "--participant-ids-path",
            str(participant_ids_csv),
        ]
        nhanes_mortality_l1_table.main()
    finally:
        sys.argv = old_argv

    latex = (output_dir / "table.tex").read_text(encoding="utf-8")
    assert "\\textbf{Characteristic} & \\textbf{Overall (N=3)}" in latex
    assert "Mortality, n (\\%) & 2 (66.7\\%)\\\\" in latex
    assert "Age, years (mean $\\pm$ SD) & 46.7 $\\pm$ 15.3\\\\" in latex
