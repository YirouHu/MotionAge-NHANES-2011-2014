"""Unit tests for static covariate preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing.covariates import (
    build_static_covariate_table,
    fit_static_covariate_preprocessor,
    transform_static_covariates,
)


def test_build_static_covariate_table_requires_unique_participants() -> None:
    df = pd.DataFrame(
        {
            "SEQN": [1, 1],
            "BMXBMI": [20.0, 21.0],
            "RIAGENDR": [1, 1],
        }
    )

    try:
        build_static_covariate_table(
            df,
            id_column="SEQN",
            numeric_columns=["BMXBMI"],
            categorical_columns=["RIAGENDR"],
        )
    except ValueError as exc:
        assert "one row per participant" in str(exc)
    else:
        raise AssertionError("Expected duplicate participant rows to raise")


def test_fit_and_transform_static_covariates() -> None:
    train = pd.DataFrame(
        {
            "SEQN": [1, 2, 3],
            "BMXBMI": [20.0, np.nan, 30.0],
            "RIAGENDR": [1, 2, np.nan],
        }
    )
    test = pd.DataFrame(
        {
            "SEQN": [4, 5],
            "BMXBMI": [25.0, np.nan],
            "RIAGENDR": [2, 99],
        }
    )

    preprocessor = fit_static_covariate_preprocessor(
        train,
        id_column="SEQN",
        numeric_columns=["BMXBMI"],
        categorical_columns=["RIAGENDR"],
    )
    transformed = transform_static_covariates(test, preprocessor)

    assert transformed["SEQN"].tolist() == [4, 5]
    assert transformed["static_num"].shape == (2, 1)
    assert transformed["static_num_missing"].shape == (2, 1)
    assert transformed["static_cat"].shape == (2, 1)
    assert transformed["static_num_missing"][:, 0].tolist() == [0.0, 1.0]
    assert transformed["static_cat"][:, 0].tolist() == [2, 0]


def test_transform_static_covariates_numeric_only_preserves_sample_count() -> None:
    df = pd.DataFrame(
        {
            "SEQN": [1, 2],
            "BMXBMI": [20.0, np.nan],
        }
    )

    preprocessor = fit_static_covariate_preprocessor(
        df,
        id_column="SEQN",
        numeric_columns=["BMXBMI"],
        categorical_columns=[],
    )
    transformed = transform_static_covariates(df, preprocessor)

    assert transformed["SEQN"].tolist() == [1, 2]
    assert transformed["static_num"].shape == (2, 1)
    assert transformed["static_num_missing"].shape == (2, 1)
    assert transformed["static_cat"].shape == (2, 0)


def test_transform_static_covariates_categorical_only_preserves_sample_count() -> None:
    df = pd.DataFrame(
        {
            "SEQN": [1, 2],
            "RIAGENDR": [1, np.nan],
        }
    )

    preprocessor = fit_static_covariate_preprocessor(
        df,
        id_column="SEQN",
        numeric_columns=[],
        categorical_columns=["RIAGENDR"],
    )
    transformed = transform_static_covariates(df, preprocessor)

    assert transformed["SEQN"].tolist() == [1, 2]
    assert transformed["static_num"].shape == (2, 0)
    assert transformed["static_num_missing"].shape == (2, 0)
    assert transformed["static_cat"].shape == (2, 1)
