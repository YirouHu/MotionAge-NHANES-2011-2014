"""Quick sanity-check utility for downsample parquet files."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.preprocessing.constant import FitBitColumns


DEFAULT_STAT_COLUMNS = [
    FitBitColumns.INTENSITY,
    FitBitColumns.WEAR_TIME,
    FitBitColumns.ATTENTION_FLAG,
    FitBitColumns.INTENSITY_MEAN,
]


def parse_dataset_arg(value: str) -> tuple[str, Path]:
    """
    Parse dataset argument:
    - `label=path/to/file.parquet`
    - `path/to/file.parquet` (label inferred from filename stem)
    """
    if "=" in value:
        label, raw_path = value.split("=", 1)
        if not label:
            raise ValueError(f"Invalid dataset argument '{value}': empty label.")
        return label, Path(raw_path)

    path = Path(value)
    return path.stem, path


def describe_dataset(
    label: str,
    path: Path,
    head_rows: int = 5,
    show_head: bool = False,
) -> None:
    if not path.exists():
        print(f"\n[{label}] File not found: {path}")
        return

    df = pd.read_parquet(path)

    print(f"\n=== {label} ===")
    print(f"path: {path}")
    print(f"shape: {df.shape}")

    if FitBitColumns.ID in df.columns:
        n_ids = df[FitBitColumns.ID].nunique()
        print(f"participants ({FitBitColumns.ID}): {n_ids}")

        counts = df.groupby(FitBitColumns.ID).size()
        print(
            "rows/participant: "
            f"min={counts.min()}, p50={counts.quantile(0.5)}, "
            f"p95={counts.quantile(0.95)}, max={counts.max()}, mean={counts.mean():.2f}"
        )

    print("\ncolumns:")
    for column in df.columns:
        print(f"- {column}: {df[column].dtype}")

    missing_pct = (df.isna().mean() * 100).round(3)
    nonzero_missing = missing_pct[missing_pct > 0]
    print("\nmissing values (%):")
    if len(nonzero_missing) == 0:
        print("- none")
    else:
        for column, pct in nonzero_missing.items():
            print(f"- {column}: {pct}%")

    print("\nquick stats:")
    found_stats_col = False
    for column in DEFAULT_STAT_COLUMNS:
        if column in df.columns:
            s = df[column]
            print(
                f"- {column}: min={s.min()}, p50={s.quantile(0.5)}, "
                f"p95={s.quantile(0.95)}, max={s.max()}, mean={s.mean()}"
            )
            found_stats_col = True
    if not found_stats_col:
        print("- no default stat columns found")

    if show_head:
        print(f"\nhead({head_rows}):")
        print(df.head(head_rows).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Peek downsample parquet files for training/testing sanity checks."
    )
    parser.add_argument(
        "datasets",
        nargs="+",
        help=(
            "One or more datasets, each as `label=path.parquet` or `path.parquet`. "
            "Examples: train=data/train.parquet test=data/test.parquet"
        ),
    )
    parser.add_argument(
        "--show-head",
        action="store_true",
        help="Print top rows for each dataset.",
    )
    parser.add_argument(
        "--head-rows",
        type=int,
        default=5,
        help="Number of rows printed with --show-head.",
    )

    args = parser.parse_args()

    for raw in args.datasets:
        label, path = parse_dataset_arg(raw)
        describe_dataset(
            label=label,
            path=path,
            head_rows=args.head_rows,
            show_head=args.show_head,
        )


if __name__ == "__main__":
    main()
