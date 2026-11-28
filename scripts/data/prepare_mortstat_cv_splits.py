#!/usr/bin/env python3
"""Create participant-level 5-fold CV splits for 60-month mortality studies."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold


DEFAULT_PARTICIPANTS_CSV = Path("data/processed/activity_mortstat/activity_mortstat_participant_summary.csv")
DEFAULT_OUTPUT_DIR = Path("data/splits/mortstat_60m_cv_seed42")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create fresh participant-level outer CV folds for mortality_60m."
    )
    parser.add_argument("--participants-csv", type=Path, default=DEFAULT_PARTICIPANTS_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--id-column", type=str, default="SEQN")
    parser.add_argument("--target-column", type=str, default="mortstat")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--random-seed", type=int, default=42)
    return parser.parse_args()


def build_cv_splits(
    participants: pd.DataFrame,
    *,
    id_column: str,
    target_column: str,
    n_folds: int,
    random_seed: int,
) -> dict[str, dict[str, pd.DataFrame]]:
    required = [id_column, target_column]
    missing = [column for column in required if column not in participants.columns]
    if missing:
        raise KeyError(f"Participants CSV missing required columns: {missing}")
    if n_folds < 2:
        raise ValueError(f"n_folds must be at least 2, got {n_folds}.")

    frame = participants[required].dropna().copy()
    frame[id_column] = pd.to_numeric(frame[id_column], errors="raise").astype("int64")
    frame[target_column] = pd.to_numeric(frame[target_column], errors="raise").astype("int64")
    frame = frame[frame[target_column].isin([0, 1])].drop_duplicates(subset=[id_column]).sort_values(id_column)

    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_seed)
    folds: dict[str, dict[str, pd.DataFrame]] = {}
    for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(frame[[id_column]], frame[target_column])):
        fold_name = f"fold_{fold_idx}"
        train = frame.iloc[train_idx].copy()
        test = frame.iloc[test_idx].copy()
        folds[fold_name] = {
            "train": train.sort_values(id_column).reset_index(drop=True),
            "test": test.sort_values(id_column).reset_index(drop=True),
        }
    return folds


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
    folds = build_cv_splits(
        participants,
        id_column=args.id_column,
        target_column=args.target_column,
        n_folds=args.n_folds,
        random_seed=args.random_seed,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "participants_csv": str(args.participants_csv),
        "output_dir": str(args.output_dir),
        "id_column": args.id_column,
        "target_column": args.target_column,
        "n_folds": args.n_folds,
        "random_seed": args.random_seed,
        "folds": {},
    }

    for fold_name, split_frames in folds.items():
        fold_dir = args.output_dir / fold_name
        fold_dir.mkdir(parents=True, exist_ok=True)
        split_frames["train"][[args.id_column]].to_csv(fold_dir / "train_ids.csv", index=False)
        split_frames["test"][[args.id_column]].to_csv(fold_dir / "test_ids.csv", index=False)
        manifest["folds"][fold_name] = {
            "train": summarize_split(split_frames["train"], target_column=args.target_column),
            "test": summarize_split(split_frames["test"], target_column=args.target_column),
        }

    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote fold split CSVs to {args.output_dir}")
    print(f"Wrote manifest to {args.output_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
