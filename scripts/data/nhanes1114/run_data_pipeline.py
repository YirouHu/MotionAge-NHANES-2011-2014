"""Run the data-preparation steps for the NHANES 2011-2014 GRU mortality models.

Each step calls the same script used for 2003-2006, with 2011-2014 inputs and separate output
paths (suffix _1114), so 2003-2006 artifacts are not read or overwritten.

    2003-2006 input                                   2011-2014 input
    data/raw/NHANES_total.csv          (mortality)    data/raw/NHANES_total_1114.csv
    data/raw/NHANES_filtered_final.csv (features)     data/raw/NHANES_1114.csv
    PAXRAW_C/D PAXINTEN, Choi wear                    PAXMIN_G/H PAXMTSM, PAXPREDM wear

Usage (from the repository root):
    python scripts/data/nhanes1114/run_data_pipeline.py
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

ACTIVITY = "data/processed/nhanes1114_mims/fitbit_downsampled.parquet"
BASE_COV_DIR = "data/processed/nhanes_covariates_1114"
MORT_COV_DIR = "data/processed/nhanes_mortality_covariates_1114"
JOINED = "data/processed/activity_mortstat_1114/activity_mortstat_joined.parquet"
PARTICIPANTS = "data/processed/activity_mortstat_1114/activity_mortstat_participant_summary.csv"
SPLIT_DIR = "data/splits/gru_mortstat_1114_seed42"
SPLIT_MANIFEST = "data/processed/splits/gru_mortstat_1114_split_manifest.json"
CV_DIR = "data/splits/mortstat_1114_60m_cv_seed42"
RESTRICTED_TOTAL = "data/processed/nhanes1114_cohort/NHANES_total_1114_with_features.csv"


def restrict_to_feature_participants(total_csv: str, feature_csv: str) -> str:
    """Keep mortality rows whose SEQN is in the feature CSV.

    In 2003-2006 every wearable participant had covariates. NHANES_1114.csv is complete-case, so
    without this step about 17% of the 2011-2014 wearable cohort would have median-imputed
    covariates, including age.
    """
    total = pd.read_csv(ROOT / total_csv, low_memory=False)
    features = pd.read_csv(ROOT / feature_csv, usecols=["SEQN"])
    kept = total[total["SEQN"].isin(features["SEQN"])]
    out = ROOT / RESTRICTED_TOTAL
    out.parent.mkdir(parents=True, exist_ok=True)
    kept.to_csv(out, index=False)
    print(f"Restricted {total_csv}: {len(total):,} -> {len(kept):,} rows with SEQN in {feature_csv}", flush=True)
    return RESTRICTED_TOTAL


def run(*args: str) -> None:
    print("\n>>", " ".join(args), flush=True)
    # The data scripts import src.* and need the repository root on PYTHONPATH.
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))}
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True, env=env)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--npz", default="data/processed/nhanes1114_mims/cdc_page13_inputs.npz")
    parser.add_argument("--total-csv", default="data/raw/NHANES_total_1114.csv")
    parser.add_argument("--feature-csv", default="data/raw/NHANES_1114.csv")
    parser.add_argument(
        "--followup-month-column",
        default="permth_int",
        choices=["permth_int", "permth_exm"],
        help="permth_int: months from interview (default, as in 2003-2006); permth_exm: months from MEC exam",
    )
    parser.add_argument(
        "--keep-participants-without-features",
        action="store_true",
        help="Do not restrict the cohort to SEQN in --feature-csv; covariates are then imputed for the rest.",
    )
    args = parser.parse_args()
    mortality_csv = (
        args.total_csv
        if args.keep_participants_without_features
        else restrict_to_feature_participants(args.total_csv, args.feature_csv)
    )
    follow = ["--followup-month-column", args.followup_month_column]

    run("scripts/data/nhanes1114/prepare_mims_activity_parquet.py", "--npz", args.npz, "--output-parquet", ACTIVITY)
    run(
        "scripts/data/prepare_nhanes_covariates.py",
        "--input-csv", args.feature_csv, "--levels", "1",
        "--output-parquet", f"{BASE_COV_DIR}/nhanes_covariates_l1.parquet",
        "--metadata-path", f"{BASE_COV_DIR}/metadata_l1.yaml",
    )
    run(
        "scripts/data/mortstat/prepare_activity_mortstat_joined.py",
        "--activity-parquet", ACTIVITY, "--nhanes-csv", mortality_csv,
        "--output-parquet", JOINED, "--participants-csv", PARTICIPANTS, *follow,
    )
    run(
        "scripts/data/mortstat/prepare_nhanes_mortality_covariates.py",
        "--feature-csv", args.feature_csv, "--mortality-csv", mortality_csv,
        "--base-metadata-dir", BASE_COV_DIR, "--output-dir", MORT_COV_DIR, *follow,
    )
    run(
        "scripts/data/prepare_gru_mortstat_split.py",
        "--participants-csv", PARTICIPANTS, "--output-dir", SPLIT_DIR, "--manifest-path", SPLIT_MANIFEST,
    )
    run("scripts/data/prepare_mortstat_cv_splits.py", "--participants-csv", PARTICIPANTS, "--output-dir", CV_DIR)


if __name__ == "__main__":
    main()
