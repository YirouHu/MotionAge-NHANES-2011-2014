from __future__ import annotations

import pandas as pd

from scripts.data.prepare_mortstat_cv_splits import build_cv_splits


def test_build_cv_splits_assigns_each_participant_to_exactly_one_test_fold() -> None:
    participants = pd.DataFrame(
        {
            "SEQN": list(range(100, 120)),
            "mortstat": [0, 1] * 10,
        }
    )

    folds = build_cv_splits(
        participants,
        id_column="SEQN",
        target_column="mortstat",
        n_folds=5,
        random_seed=42,
    )

    assert len(folds) == 5
    seen_test_ids: set[int] = set()
    for _, split_frames in folds.items():
        assert set(split_frames.keys()) == {"train", "test"}
        test_ids = set(split_frames["test"]["SEQN"].tolist())
        assert seen_test_ids.isdisjoint(test_ids)
        seen_test_ids |= test_ids
        assert len(split_frames["train"]) > 0
        assert len(split_frames["test"]) > 0

    assert seen_test_ids == set(participants["SEQN"].tolist())
