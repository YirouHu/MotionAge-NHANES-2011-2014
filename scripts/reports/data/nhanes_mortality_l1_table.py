#!/usr/bin/env python3
"""Generate a LaTeX descriptive table for mortality-ready NHANES L1 covariates."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.preprocessing.nhanes_features import (
    FEATURE_SPECS_BY_NAME,
    LEVEL_1_CATEGORICAL_FEATURES,
    LEVEL_1_NUMERIC_FEATURES,
)


DEFAULT_INPUT_PATH = Path(
    "data/processed/nhanes_mortality_covariates/nhanes_mortality_covariates_all_features.csv"
)
DEFAULT_OUTPUT_DIR = Path("docs/nhanes_mortality_l1_table")
DEFAULT_TABLE_PATH = "table.tex"
DEFAULT_SUMMARY_PATH = "summary.csv"
DEFAULT_CAPTION = "Sample demographics and level-1 routine covariates (NHANES 2003--2006)."
DEFAULT_LABEL = "tab:demographics_l1"
DEFAULT_ID_COLUMN = "SEQN"

# Category labels follow the official NHANES 2005-2006 demographics codebook for INDHHINC.
INCOME_LABELS: list[tuple[int, str]] = [
    (1, r"\$0 to \$4,999"),
    (2, r"\$5,000 to \$9,999"),
    (3, r"\$10,000 to \$14,999"),
    (4, r"\$15,000 to \$19,999"),
    (5, r"\$20,000 to \$24,999"),
    (6, r"\$25,000 to \$34,999"),
    (7, r"\$35,000 to \$44,999"),
    (8, r"\$45,000 to \$54,999"),
    (9, r"\$55,000 to \$64,999"),
    (10, r"\$65,000 to \$74,999"),
    (11, r"\$75,000 and over"),
    (12, r"Over \$20,000"),
    (13, r"Under \$20,000"),
    (77, "Refused"),
    (99, "Don't know"),
]
SEX_LABELS: list[tuple[int, str]] = [
    (1, "Male"),
    (2, "Female"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate an L1 descriptive LaTeX table for NHANES mortality data.")
    parser.add_argument(
        "--input-path",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Mortality-ready NHANES cohort table (.csv or .parquet).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the rendered LaTeX table and summary CSV.",
    )
    parser.add_argument(
        "--caption",
        type=str,
        default=DEFAULT_CAPTION,
        help="LaTeX table caption.",
    )
    parser.add_argument(
        "--label",
        type=str,
        default=DEFAULT_LABEL,
        help="LaTeX table label.",
    )
    parser.add_argument(
        "--participant-ids-path",
        type=Path,
        default=None,
        help="Optional CSV or parquet file containing the participant IDs to keep.",
    )
    parser.add_argument(
        "--id-column",
        type=str,
        default=DEFAULT_ID_COLUMN,
        help="Participant ID column shared by the cohort table and optional participant ID file.",
    )
    return parser.parse_args()


def load_cohort_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, low_memory=False)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported input format for {path}; expected .csv or .parquet.")


def load_participant_ids(path: Path, *, id_column: str) -> pd.Index:
    ids_frame = load_cohort_table(path)
    if id_column not in ids_frame.columns:
        if len(ids_frame.columns) == 1:
            ids_frame = ids_frame.rename(columns={ids_frame.columns[0]: id_column})
        else:
            raise KeyError(f"Participant ID file is missing required column '{id_column}'.")

    ids = pd.to_numeric(ids_frame[id_column], errors="coerce").dropna().astype("int64")
    return pd.Index(ids.drop_duplicates().tolist(), name=id_column)


def filter_to_participants(df: pd.DataFrame, participant_ids: pd.Index, *, id_column: str) -> pd.DataFrame:
    if id_column not in df.columns:
        raise KeyError(f"Input table is missing required ID column '{id_column}'.")

    frame = df.copy()
    frame[id_column] = pd.to_numeric(frame[id_column], errors="coerce")
    filtered = frame[frame[id_column].isin(participant_ids)].copy()
    if filtered.empty:
        raise ValueError("Filtering by participant IDs removed every row.")
    return filtered


def build_summary_frame(df: pd.DataFrame) -> pd.DataFrame:
    required_columns = [
        "mortstat",
        "RIDAGEYR",
        "RIAGENDR",
        *LEVEL_1_NUMERIC_FEATURES,
        *LEVEL_1_CATEGORICAL_FEATURES,
    ]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise KeyError(f"Input table is missing required columns: {missing}")

    frame = df.copy()
    for column in required_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    total_n = len(frame)
    if total_n == 0:
        raise ValueError("Input table is empty.")

    rows: list[dict[str, object]] = []

    rows.append(
        {
            "section": "core",
            "characteristic": r"Mortality, n (\%)",
            "overall": format_count_pct(int(frame["mortstat"].eq(1).sum()), total_n),
        }
    )
    rows.append(
        {
            "section": "core",
            "characteristic": r"Age, years (mean $\pm$ SD)",
            "overall": format_mean_sd(frame["RIDAGEYR"]),
        }
    )

    rows.append({"section": "sex", "characteristic": "Sex", "overall": ""})
    rows.extend(
        _categorical_rows(
            frame["RIAGENDR"],
            labels=SEX_LABELS,
            total_n=total_n,
            include_missing=False,
        )
    )

    rows.append({"section": "income", "characteristic": "Annual Household Income", "overall": ""})
    rows.extend(
        _categorical_rows(
            frame["INDHHINC"],
            labels=INCOME_LABELS,
            total_n=total_n,
            include_missing=True,
        )
    )

    for column in LEVEL_1_NUMERIC_FEATURES:
        spec = FEATURE_SPECS_BY_NAME[column]
        rows.append(
            {
                "section": "level1_numeric",
                "characteristic": rf"{spec.definition} (mean $\pm$ SD)",
                "overall": format_mean_sd(frame[column]),
            }
        )

    return pd.DataFrame(rows)


def _categorical_rows(
    series: pd.Series,
    *,
    labels: list[tuple[int, str]],
    total_n: int,
    include_missing: bool,
) -> list[dict[str, object]]:
    coerced = pd.to_numeric(series, errors="coerce")
    rows: list[dict[str, object]] = []
    observed_codes = set(coerced.dropna().astype(int).tolist())

    for code, label in labels:
        if code not in observed_codes:
            continue
        count = int(coerced.eq(code).sum())
        rows.append(
            {
                "section": "categorical",
                "characteristic": rf"\quad {label}, n (\%)",
                "overall": format_count_pct(count, total_n),
            }
        )

    if include_missing and coerced.isna().any():
        rows.append(
            {
                "section": "categorical",
                "characteristic": r"\quad Missing, n (\%)",
                "overall": format_count_pct(int(coerced.isna().sum()), total_n),
            }
        )

    unknown_codes = sorted(observed_codes.difference({code for code, _ in labels}))
    for code in unknown_codes:
        rows.append(
            {
                "section": "categorical",
                "characteristic": rf"\quad Code {code}, n (\%)",
                "overall": format_count_pct(int(coerced.eq(code).sum()), total_n),
            }
        )
    return rows


def format_count_pct(count: int, total_n: int) -> str:
    pct = 100.0 * count / float(total_n)
    return rf"{count:,} ({pct:.1f}\%)"


def format_mean_sd(series: pd.Series) -> str:
    observed = pd.to_numeric(series, errors="coerce").dropna()
    if observed.empty:
        return "NA"
    mean = float(observed.mean())
    sd = 0.0 if len(observed) < 2 else float(observed.std(ddof=1))
    return rf"{mean:.1f} $\pm$ {sd:.1f}"


def render_latex_table(
    summary: pd.DataFrame,
    *,
    total_n: int,
    caption: str = DEFAULT_CAPTION,
    label: str = DEFAULT_LABEL,
) -> str:
    header_n = f"{total_n:,}".replace(",", "{,}")
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{l c}",
        r"\hline",
        rf"\textbf{{Characteristic}} & \textbf{{Overall (N={header_n})}} \\",
        r"\hline",
    ]
    for row in summary.itertuples(index=False):
        lines.append(f"{row.characteristic} & {row.overall}\\\\")
    lines.extend(
        [
            r"\hline",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def write_outputs(summary: pd.DataFrame, latex: str, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / DEFAULT_SUMMARY_PATH
    table_path = output_dir / DEFAULT_TABLE_PATH
    summary.to_csv(summary_path, index=False)
    table_path.write_text(latex, encoding="utf-8")
    return summary_path, table_path


def main() -> None:
    args = parse_args()
    frame = load_cohort_table(args.input_path)
    if args.participant_ids_path is not None:
        participant_ids = load_participant_ids(args.participant_ids_path, id_column=args.id_column)
        frame = filter_to_participants(frame, participant_ids, id_column=args.id_column)
    summary = build_summary_frame(frame)
    latex = render_latex_table(summary, total_n=len(frame), caption=args.caption, label=args.label)
    summary_path, table_path = write_outputs(summary, latex, args.output_dir)
    print(f"Wrote summary to {summary_path}")
    print(f"Wrote LaTeX table to {table_path}")


if __name__ == "__main__":
    main()
