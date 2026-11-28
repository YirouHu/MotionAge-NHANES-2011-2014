from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.mortstat_activity_signal import (
    aggregate_probabilities_with_ids,
    assign_age_bands,
    build_top_risk_capture_summary,
)


def test_aggregate_probabilities_with_ids_averages_windows() -> None:
    meta = pd.DataFrame(
        {
            "id": [101, 101, 202],
            "start_idx": [0, 10, 0],
            "end_idx": [9, 19, 9],
        }
    )
    frame = aggregate_probabilities_with_ids(
        probs=np.asarray([0.2, 0.4, 0.9]),
        targets=np.asarray([0, 0, 1]),
        meta=meta,
        probability_column="prob_model",
    )

    assert frame["SEQN"].tolist() == [101, 202]
    assert frame["mortstat"].tolist() == [0, 1]
    assert np.isclose(frame.loc[0, "prob_model"], 0.3)
    assert np.isclose(frame.loc[1, "prob_model"], 0.9)


def test_assign_age_bands_returns_expected_labels() -> None:
    ages = pd.Series([18, 30, 52, 85], name="RIDAGEYR")
    bands = assign_age_bands(ages, [18.0, 44.0, 63.0, 85.0])

    assert bands.astype(str).tolist() == ["18-44", "18-44", "45-63", "64-85"]


def test_top_risk_capture_summary_counts_delta_vs_reference() -> None:
    frame = pd.DataFrame(
        {
            "SEQN": [1, 2, 3, 4, 5],
            "split": ["test"] * 5,
            "mortstat": [1, 0, 1, 0, 1],
            "RIDAGEYR": [40, 41, 42, 43, 44],
            "age_band": ["18-44"] * 5,
            "prob_age_l1": [0.90, 0.80, 0.20, 0.10, 0.05],
            "prob_activity_l1_latefusion": [0.95, 0.30, 0.85, 0.10, 0.05],
        }
    )

    summary = build_top_risk_capture_summary(
        frame,
        reference_column="prob_age_l1",
        comparison_columns=["prob_activity_l1_latefusion"],
        label_map={
            "prob_age_l1": "Logistic age_plus_l1",
            "prob_activity_l1_latefusion": "GRU activity_plus_l1_latefusion",
        },
        fractions=(0.4,),
    )

    row = summary.iloc[0]
    assert row["top_k"] == 2
    assert row["reference_deaths_captured"] == 1
    assert row["comparison_deaths_captured"] == 2
    assert row["delta_deaths_captured"] == 1
    assert row["entrants"] == 1
    assert row["entrant_deaths"] == 1
