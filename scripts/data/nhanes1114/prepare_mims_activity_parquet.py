"""Convert NHANES 2011-2014 MIMS 5-minute epochs into the downsampled activity parquet.

The input is the npz written by prepare_mims_epochs.py. The output has the same columns as
src/preprocessing/clean_data.py::downsample_fitbit_data, so the GRU reads it through
data.feature_columns = [intensity_mean, PAXHOUR, PAXDAY, attention_flag] exactly as for 2003-2006.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.preprocessing.constant import FitBitColumns  # noqa: E402

DEFAULT_NPZ = Path("data/processed/nhanes1114_mims/cdc_page13_inputs.npz")
DEFAULT_OUTPUT = Path("data/processed/nhanes1114_mims/fitbit_downsampled.parquet")


def build_activity_frame(npz_path: Path) -> pd.DataFrame:
    z = np.load(npz_path)
    seqn, x, mask, wear_fraction, weekday = z["SEQN"], z["x"], z["m"], z["wear_fraction"], z["PAXDAYWM"]
    hour, minute_of_day, monitor_day = z["hour"], z["minute_of_day"], z["monitor_day"]
    n_participants, n_days, n_epochs = x.shape

    if not np.array_equal(mask, wear_fraction >= 0.2):
        raise ValueError("Mask in npz is not wear_fraction >= 0.2.")
    if not (np.isnan(x[~mask]).all() and np.isfinite(x[mask]).all()):
        raise ValueError("Expected x to be NaN exactly where there is no wear minute.")
    if len(np.unique(seqn)) != n_participants:
        raise ValueError("Duplicate SEQN in npz.")

    day_idx = np.tile(np.repeat(np.arange(n_days), n_epochs), n_participants)
    epoch_idx = np.tile(np.arange(n_epochs), n_participants * n_days)
    # Epochs without wear minutes get intensity_mean = 0, as in downsample_fitbit_data.
    intensity = np.where(np.isfinite(x), x, 0.0)

    return pd.DataFrame(
        {
            FitBitColumns.ID: np.repeat(seqn.astype("int64"), n_days * n_epochs),
            FitBitColumns.INTERVAL_GROUP: (day_idx * n_epochs + epoch_idx).astype("int32"),
            FitBitColumns.DAY: weekday.reshape(-1).repeat(n_epochs).astype("int8"),  # 1=Sunday ... 7=Saturday
            FitBitColumns.HOUR: hour[epoch_idx].astype("int8"),
            FitBitColumns.MINUTE: (minute_of_day[epoch_idx] % 60).astype("int8"),
            # Minute index from 00:00 of monitor day 2 (1-based); windows are ordered by it.
            FitBitColumns.MINS_INDEX: (day_idx * 1440 + minute_of_day[epoch_idx] + 1).astype("int32"),
            "PAXDAYM": monitor_day[day_idx].astype("int8"),
            FitBitColumns.INTENSITY_MEAN: intensity.reshape(-1).astype("float32"),
            FitBitColumns.WEAR_TIME: np.rint(wear_fraction.reshape(-1) * 5).astype("int8"),
            FitBitColumns.ATTENTION_FLAG: mask.reshape(-1).astype("int8"),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the activity parquet from NHANES 2011-2014 MIMS epochs.")
    parser.add_argument("--npz", type=Path, default=DEFAULT_NPZ)
    parser.add_argument("--output-parquet", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    frame = build_activity_frame(args.npz)
    args.output_parquet.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.output_parquet, index=False)
    print(
        f"Wrote {len(frame):,} 5-minute rows for {frame[FitBitColumns.ID].nunique():,} participants "
        f"to {args.output_parquet}"
    )


if __name__ == "__main__":
    main()
