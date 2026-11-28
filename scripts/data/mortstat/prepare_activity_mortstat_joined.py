#!/usr/bin/env python3
"""One-time preprocessing script for the activity-versus-mortstat cohort."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.preprocessing.mortality import (
    DEFAULT_FOLLOWUP_MONTH_COLUMN,
    DEFAULT_FOLLOWUP_MONTHS,
    build_fixed_horizon_mortality_table,
    normalize_id_column,
)


DEFAULT_ACTIVITY_PARQUET = Path(
    "data/processed/cleaned_cal_no/"
    "wear_time_len90_tol2_stim100_surr30/"
    "downsampled_5min_thresh0.2/"
    "fitbit_downsampled.parquet"
)
DEFAULT_NHANES_CSV = Path("data/raw/NHANES_total.csv")
DEFAULT_OUTPUT_PARQUET = Path("data/processed/activity_mortstat/activity_mortstat_joined.parquet")
DEFAULT_PARTICIPANTS_CSV = Path("data/processed/activity_mortstat/activity_mortstat_participant_summary.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare the wearable activity sample joined with fixed-horizon binary mortality labels."
    )
    parser.add_argument(
        "--activity-parquet",
        type=Path,
        default=DEFAULT_ACTIVITY_PARQUET,
        help="Processed wearable activity parquet",
    )
    parser.add_argument(
        "--nhanes-csv",
        type=Path,
        default=DEFAULT_NHANES_CSV,
        help="Participant-level NHANES CSV containing mortstat",
    )
    parser.add_argument(
        "--output-parquet",
        type=Path,
        default=DEFAULT_OUTPUT_PARQUET,
        help="Output parquet for the row-level activity sample with mortstat",
    )
    parser.add_argument(
        "--participants-csv",
        type=Path,
        default=DEFAULT_PARTICIPANTS_CSV,
        help="Output CSV for the participant-level overlap summary",
    )
    parser.add_argument(
        "--id-column",
        type=str,
        default="SEQN",
        help="Participant ID column used for joining",
    )
    parser.add_argument(
        "--age-column",
        type=str,
        default="RIDAGEYR",
        help="Age column to carry through as a plain participant attribute",
    )
    parser.add_argument(
        "--mortality-column",
        type=str,
        default="mortstat",
        help="Raw mortality status column (expected values: 0 or 1)",
    )
    parser.add_argument(
        "--followup-month-column",
        type=str,
        default=DEFAULT_FOLLOWUP_MONTH_COLUMN,
        help="Follow-up months column used to define fixed-horizon mortality",
    )
    parser.add_argument(
        "--followup-months",
        type=int,
        default=DEFAULT_FOLLOWUP_MONTHS,
        help="Derived target horizon in months, for example 60 for 5-year mortality",
    )
    return parser.parse_args()


def _build_mortality_table(
    nhanes: pd.DataFrame,
    *,
    id_column: str,
    age_column: str,
    mortality_column: str,
    followup_month_column: str,
    followup_months: int,
) -> pd.DataFrame:
    """Return a participant-level table with fixed-horizon mortality labels."""
    mortality = build_fixed_horizon_mortality_table(
        nhanes,
        id_column=id_column,
        mortality_column=mortality_column,
        followup_month_column=followup_month_column,
        followup_months=followup_months,
        passthrough_columns=[age_column],
    )
    mortality[age_column] = pd.to_numeric(mortality[age_column], errors="coerce")
    return mortality.sort_values(id_column).reset_index(drop=True)


def build_activity_mortstat_sample(
    activity: pd.DataFrame,
    nhanes: pd.DataFrame,
    *,
    id_column: str = "SEQN",
    age_column: str = "RIDAGEYR",
    mortality_column: str = "mortstat",
    followup_month_column: str = DEFAULT_FOLLOWUP_MONTH_COLUMN,
    followup_months: int = DEFAULT_FOLLOWUP_MONTHS,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Join row-level activity data with participant-level fixed-horizon mortality labels."""
    if id_column not in activity.columns:
        raise KeyError(f"Activity parquet is missing required ID column '{id_column}'.")

    activity = normalize_id_column(activity, id_column=id_column)
    mortality = _build_mortality_table(
        nhanes,
        id_column=id_column,
        age_column=age_column,
        mortality_column=mortality_column,
        followup_month_column=followup_month_column,
        followup_months=followup_months,
    )

    activity_sample = activity.merge(
        mortality[[id_column, age_column, followup_month_column, mortality_column]],
        on=id_column,
        how="inner",
        sort=False,
    )
    if activity_sample.empty:
        raise ValueError("No overlapping participants were found between activity data and mortality data.")

    participant_activity_counts = (
        activity_sample.groupby(id_column, sort=True)
        .size()
        .rename("n_activity_rows")
        .reset_index()
    )
    participant_summary = mortality.merge(participant_activity_counts, on=id_column, how="inner")
    participant_summary = participant_summary.sort_values(id_column).reset_index(drop=True)

    mortality_counts = participant_summary[mortality_column].value_counts(sort=False).sort_index()
    summary = {
        "row_count": int(len(activity_sample)),
        "participant_count": int(len(participant_summary)),
        "mortality_counts": {int(label): int(count) for label, count in mortality_counts.items()},
    }
    return activity_sample, participant_summary, summary


def main() -> None:
    args = parse_args()

    activity = pd.read_parquet(args.activity_parquet)
    nhanes = pd.read_csv(args.nhanes_csv, low_memory=False)

    activity_sample, participant_summary, summary = build_activity_mortstat_sample(
        activity,
        nhanes,
        id_column=args.id_column,
        age_column=args.age_column,
        mortality_column=args.mortality_column,
        followup_month_column=args.followup_month_column,
        followup_months=args.followup_months,
    )

    args.output_parquet.parent.mkdir(parents=True, exist_ok=True)
    args.participants_csv.parent.mkdir(parents=True, exist_ok=True)

    activity_sample.to_parquet(args.output_parquet, index=False)
    participant_summary.to_csv(args.participants_csv, index=False)

    counts_text = ", ".join(
        f"{args.mortality_column}={label}: {count}"
        for label, count in sorted(summary["mortality_counts"].items())
    )
    print(
        "Wrote "
        f"{summary['row_count']} activity rows across {summary['participant_count']} participants "
        f"to {args.output_parquet} | horizon_months={args.followup_months} | {counts_text}"
    )
    print(f"Wrote participant summary to {args.participants_csv}")


if __name__ == "__main__":
    main()
