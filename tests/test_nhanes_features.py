"""Unit tests for canonical NHANES feature definitions."""

from __future__ import annotations

from src.preprocessing.nhanes_features import (
    CATEGORICAL_FEATURES,
    LEVEL_1_CATEGORICAL_FEATURES,
    LEVEL_1_NUMERIC_FEATURES,
    LEVEL_2_CATEGORICAL_FEATURES,
    LEVEL_3_NUMERIC_FEATURES,
    TARGET_COLUMN,
    get_feature_names,
)


def test_level_1_feature_defaults_match_expected_v1_set() -> None:
    assert LEVEL_1_NUMERIC_FEATURES == ["BMXBMI", "BMXWAIST", "BPXDI", "BPXSY"]
    assert LEVEL_1_CATEGORICAL_FEATURES == ["INDHHINC", "RIAGENDR"]


def test_bpxpls_is_not_part_of_canonical_feature_spec() -> None:
    assert "BPXPLS" not in LEVEL_1_NUMERIC_FEATURES


def test_feature_levels_cover_level_2_and_level_3_entries() -> None:
    assert LEVEL_2_CATEGORICAL_FEATURES == ["DIQ010", "MCQ010", "PAD020", "PAD200", "PAD320"]
    assert "LBXGH" in LEVEL_3_NUMERIC_FEATURES
    assert TARGET_COLUMN not in CATEGORICAL_FEATURES


def test_get_feature_names_supports_multiple_levels() -> None:
    assert get_feature_names(levels=[1, 2], kind="categorical") == [
        "INDHHINC",
        "RIAGENDR",
        "DIQ010",
        "MCQ010",
        "PAD020",
        "PAD200",
        "PAD320",
    ]
