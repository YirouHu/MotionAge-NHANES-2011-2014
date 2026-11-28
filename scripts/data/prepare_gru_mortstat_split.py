#!/usr/bin/env python3
"""Create a mortality-specific participant split for GRU mortstat experiments."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


DEFAULT_PARTICIPANTS_CSV = Path("data/processed/activity_mortstat/activity_mortstat_participant_summary.csv")
DEFAULT_OUTPUT_DIR = Path("data/splits/gru_mortstat_seed42")
DEFAULT_MANIFEST_PATH = Path("data/processed/splits/gru_mortstat_split_manifest.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create precomputed participant splits for gru_mortstat.")
    parser.add_argument("--participants-csv", type=Path, default=DEFAULT_PARTICIPANTS_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--manifest-path", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--id-column", type=str, default="SEQN")
    parser.add_argument("--target-column", type=str, default="mortstat")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.25)
    parser.add_argument("--random-seed", type=int, default=42)
    return parser.parse_args()


def build_split(
    participants: pd.DataFrame,
    *,
    id_column: str,
    target_column: str,
    test_size: float,
    val_size: float,
    random_seed: int,
) -> dict[str, pd.DataFrame]:
    required = [id_column, target_column]
    missing = [column for column in required if column not in participants.columns]
    if missing:
        raise KeyError(f"Participants CSV missing required columns: {missing}")

    frame = participants[required].dropna().copy()
    frame[id_column] = pd.to_numeric(frame[id_column], errors="raise").astype("int64")
    frame[target_column] = pd.to_numeric(frame[target_column], errors="raise").astype("int64")
    frame = frame[frame[target_column].isin([0, 1])].drop_duplicates(subset=[id_column]).sort_values(id_column)

    trainval_ids, test_ids = train_test_split(
        frame[id_column],
        test_size=test_size,
        random_state=random_seed,
        shuffle=True,
        stratify=frame[target_column],
    )
    trainval = frame[frame[id_column].isin(trainval_ids)].copy()

    train_ids, val_ids = train_test_split(
        trainval[id_column],
        test_size=val_size,
        random_state=random_seed,
        shuffle=True,
        stratify=trainval[target_column],
    )

    return {
        "train": frame[frame[id_column].isin(train_ids)].sort_values(id_column).reset_index(drop=True),
        "val": frame[frame[id_column].isin(val_ids)].sort_values(id_column).reset_index(drop=True),
        "test": frame[frame[id_column].isin(test_ids)].sort_values(id_column).reset_index(drop=True),
    }


def summarize_split(frame: pd.DataFrame, *, target_column: str) -> dict[str, float | int]:
    positive_count = int(frame[target_column].sum())
    sample_count = int(len(frame))
    negative_count = int(sample_count - positive_count)
    return {
        "n_ids": sample_count,
        "positive_count": positive_count,
        "negative_count": negative_count,
        "positive_rate": float(positive_count / sample_count) if sample_count > 0 else 0.0,
    }


def main() -> None:
    args = parse_args()
    participants = pd.read_csv(args.participants_csv)
    splits = build_split(
        participants,
        id_column=args.id_column,
        target_column=args.target_column,
        test_size=args.test_size,
        val_size=args.val_size,
        random_seed=args.random_seed,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.manifest_path.parent.mkdir(parents=True, exist_ok=True)

    split_summaries: dict[str, dict[str, float | int]] = {}
    for split_name, split_frame in splits.items():
        split_frame[[args.id_column]].to_csv(args.output_dir / f"{split_name}_ids.csv", index=False)
        split_summaries[split_name] = summarize_split(split_frame, target_column=args.target_column)

    summary_payload = {
        "random_seed": args.random_seed,
        "test_size": args.test_size,
        "val_size": args.val_size,
        "target_column": args.target_column,
        "splits": split_summaries,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "id_column": args.id_column,
        "target_column": args.target_column,
        "random_seed": args.random_seed,
        "test_size": args.test_size,
        "val_size": args.val_size,
        "source_participant_summary": str(args.participants_csv),
        "output_dir": str(args.output_dir),
        "counts": {f"{split_name}_ids": int(len(split_frame)) for split_name, split_frame in splits.items()},
        "split_summaries": split_summaries,
        "splits": {
            f"{split_name}_ids": [int(value) for value in split_frame[args.id_column].tolist()]
            for split_name, split_frame in splits.items()
        },
    }
    args.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Wrote split CSVs to {args.output_dir}")
    print(f"Wrote split manifest to {args.manifest_path}")


if __name__ == "__main__":
    main()
