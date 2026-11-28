"""Fold-wise PhenoAge benchmark helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.utils.metrics import binary_probability_metrics

PHENOAGE_INPUT_COLUMNS: tuple[str, ...] = (
    "RIDAGEYR",
    "LBDSALSI",
    "LBDSCRSI",
    "LBDSGLSI",
    "log_crp",
    "LBXLYPCT",
    "MCV",
    "LBXRDW",
    "LBXSAPSI",
    "LBXWBCSI",
)
PHENOAGE_BIOMARKER_COLUMNS: tuple[str, ...] = PHENOAGE_INPUT_COLUMNS[1:]
IMPUTATION_STRATEGIES: tuple[str, ...] = ("median", "age_sex_median", "complete_case")

PHENOAGE_FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "chronological_age_baseline": ("RIDAGEYR", "sex_code"),
    "phenoage_raw": ("PhenoAge", "sex_code"),
    "phenoage_accel": ("PhenoAgeAccel", "RIDAGEYR", "sex_code"),
}

INTERCEPT = -19.9067
GAMMA = 0.0076927
W_ALBUMIN = -0.0336
W_CREATININE = 0.0095
W_GLUCOSE = 0.1953
W_LOG_CRP = 0.0954
W_LYMPH_PCT = -0.0120
W_MCV = 0.0268
W_RDW = 0.3306
W_ALP = 0.0019
W_WBC = 0.0554
W_AGE = 0.0804


def build_phenoage_input_table(
    backbone: pd.DataFrame,
    nhanes_total: pd.DataFrame,
    mcv_frames: Iterable[pd.DataFrame],
) -> pd.DataFrame:
    """Append missing PhenoAge inputs onto an existing labeled backbone."""
    required_backbone = {
        "SEQN",
        "mortstat",
        "permth_int",
        "RIDAGEYR",
        "RIAGENDR",
        "LBDSALSI",
        "LBDSCRSI",
        "LBDSGLSI",
        "LBXCRP",
        "LBXLYPCT",
        "LBXRDW",
        "LBXWBCSI",
    }
    missing = sorted(required_backbone.difference(backbone.columns))
    if missing:
        raise KeyError(f"Backbone missing required columns: {missing}")

    assembled = backbone.copy()
    assembled["SEQN"] = _normalize_seqn(assembled["SEQN"])

    lbxsapsi = nhanes_total.loc[:, [column for column in ["SEQN", "LBXSAPSI"] if column in nhanes_total.columns]].copy()
    if list(lbxsapsi.columns) != ["SEQN", "LBXSAPSI"]:
        raise KeyError("NHANES total data must include SEQN and LBXSAPSI.")
    lbxsapsi["SEQN"] = _normalize_seqn(lbxsapsi["SEQN"])
    lbxsapsi["LBXSAPSI"] = pd.to_numeric(lbxsapsi["LBXSAPSI"], errors="coerce")
    lbxsapsi = _dedupe_first_non_null(lbxsapsi, value_column="LBXSAPSI")

    mcv = pd.concat([frame.loc[:, [column for column in ["SEQN", "LBXMCVSI"] if column in frame.columns]].copy() for frame in mcv_frames], ignore_index=True)
    if list(mcv.columns) != ["SEQN", "LBXMCVSI"]:
        raise KeyError("MCV frames must include SEQN and LBXMCVSI.")
    mcv["SEQN"] = _normalize_seqn(mcv["SEQN"])
    mcv["LBXMCVSI"] = pd.to_numeric(mcv["LBXMCVSI"], errors="coerce")
    mcv = _dedupe_first_non_null(mcv, value_column="LBXMCVSI").rename(columns={"LBXMCVSI": "MCV"})

    assembled = assembled.merge(lbxsapsi, on="SEQN", how="left", sort=False)
    assembled = assembled.merge(mcv, on="SEQN", how="left", sort=False)

    numeric_columns = [
        "RIDAGEYR",
        "RIAGENDR",
        "LBDSALSI",
        "LBDSCRSI",
        "LBDSGLSI",
        "LBXCRP",
        "LBXLYPCT",
        "LBXRDW",
        "LBXWBCSI",
        "mortstat",
        "permth_int",
        "LBXSAPSI",
        "MCV",
    ]
    assembled = _coerce_numeric_columns(assembled, numeric_columns)
    assembled["log_crp"] = np.log(assembled["LBXCRP"].where(assembled["LBXCRP"] > 0, np.nan))
    return assembled


def compute_phenoage(frame: pd.DataFrame) -> pd.Series:
    """Compute PhenoAge from the required biomarker inputs."""
    missing = [column for column in PHENOAGE_INPUT_COLUMNS if column not in frame.columns]
    if missing:
        raise KeyError(f"Frame missing required PhenoAge inputs: {missing}")

    xb = (
        INTERCEPT
        + W_ALBUMIN * frame["LBDSALSI"]
        + W_CREATININE * frame["LBDSCRSI"]
        + W_GLUCOSE * frame["LBDSGLSI"]
        + W_LOG_CRP * frame["log_crp"]
        + W_LYMPH_PCT * frame["LBXLYPCT"]
        + W_MCV * frame["MCV"]
        + W_RDW * frame["LBXRDW"]
        + W_ALP * frame["LBXSAPSI"]
        + W_WBC * frame["LBXWBCSI"]
        + W_AGE * frame["RIDAGEYR"]
    )
    xb_clipped = xb.clip(upper=700)
    ms = 1 - np.exp(-np.exp(xb_clipped) * (np.exp(GAMMA * 120) - 1) / GAMMA)
    ms = ms.clip(1e-10, 1 - 1e-10)
    inner = (-0.00553 * np.log(1 - ms)).clip(lower=1e-300)
    return pd.Series(141.50225 + np.log(inner) / 0.090165, index=frame.index, name="PhenoAge")


def summarize_phenoage_missingness(
    participants: pd.DataFrame,
    *,
    age_threshold: int = 40,
) -> pd.DataFrame:
    """Summarize pre-imputation missingness for PhenoAge formula inputs."""
    required = {"RIDAGEYR", *PHENOAGE_INPUT_COLUMNS}
    missing = sorted(required.difference(participants.columns))
    if missing:
        raise KeyError(f"Participants missing required columns: {missing}")

    frame = _coerce_numeric_columns(participants.copy(), PHENOAGE_INPUT_COLUMNS)
    age_mask = frame["RIDAGEYR"] >= int(age_threshold)
    rows = []
    for column in PHENOAGE_INPUT_COLUMNS:
        overall = frame[column]
        age_subset = frame.loc[age_mask, column]
        rows.append(
            {
                "column": column,
                "input_role": "chronological_age" if column == "RIDAGEYR" else "biomarker",
                "n_total": int(overall.shape[0]),
                "n_missing": int(overall.isna().sum()),
                "missing_rate": _missing_rate(overall),
                "n_age_ge_40": int(age_subset.shape[0]),
                "n_missing_age_ge_40": int(age_subset.isna().sum()),
                "missing_rate_age_ge_40": _missing_rate(age_subset),
            }
        )
    return pd.DataFrame(rows)


def summarize_phenoage_missingness_by_fold(
    participants: pd.DataFrame,
    *,
    fold_root: Path | str,
    age_threshold: int = 40,
    fold_limit: int | None = None,
) -> pd.DataFrame:
    """Summarize pre-imputation PhenoAge missingness by fold and split."""
    required = {"SEQN", "RIDAGEYR", *PHENOAGE_INPUT_COLUMNS}
    missing = sorted(required.difference(participants.columns))
    if missing:
        raise KeyError(f"Participants missing required columns: {missing}")

    frame = participants.copy()
    frame["SEQN"] = _normalize_seqn(frame["SEQN"])
    frame = _coerce_numeric_columns(frame, PHENOAGE_INPUT_COLUMNS)
    rows: list[dict[str, float | int | str]] = []

    for fold_dir in discover_cv_folds(fold_root, fold_limit=fold_limit):
        for split in ("train", "test"):
            ids = _normalize_id_series(pd.read_csv(fold_dir / f"{split}_ids.csv")["SEQN"])
            split_frame = frame[frame["SEQN"].isin(ids.tolist())].copy()
            for population, subset in (
                ("overall", split_frame),
                ("age_ge_40", split_frame[split_frame["RIDAGEYR"] >= int(age_threshold)].copy()),
            ):
                for column in PHENOAGE_INPUT_COLUMNS:
                    values = subset[column]
                    rows.append(
                        {
                            "fold": fold_dir.name,
                            "split": split,
                            "population": population,
                            "column": column,
                            "input_role": "chronological_age" if column == "RIDAGEYR" else "biomarker",
                            "n": int(values.shape[0]),
                            "n_missing": int(values.isna().sum()),
                            "missing_rate": _missing_rate(values),
                        }
                    )
    return pd.DataFrame(rows)


def summarize_phenoage_missingness_by_fold_totals(fold_missingness: pd.DataFrame) -> pd.DataFrame:
    """Aggregate fold-level missingness rows into evaluated split/population rates."""
    required = {"split", "population", "column", "input_role", "n", "n_missing"}
    missing = sorted(required.difference(fold_missingness.columns))
    if missing:
        raise KeyError(f"Fold missingness table missing required columns: {missing}")

    summary = (
        fold_missingness.groupby(["split", "population", "column", "input_role"], as_index=False)
        .agg(n=("n", "sum"), n_missing=("n_missing", "sum"))
        .sort_values(["split", "population", "input_role", "column"])
        .reset_index(drop=True)
    )
    summary["missing_rate"] = summary.apply(
        lambda row: float(row["n_missing"] / row["n"]) if int(row["n"]) > 0 else float("nan"),
        axis=1,
    )
    return summary


def run_fold_benchmark(
    participants: pd.DataFrame,
    *,
    train_ids: pd.Series | pd.DataFrame | Iterable[int],
    test_ids: pd.Series | pd.DataFrame | Iterable[int],
    age_threshold: int = 40,
    imputation_strategy: str = "median",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit the benchmark on one fold and return predictions plus population metrics."""
    if imputation_strategy not in IMPUTATION_STRATEGIES:
        raise ValueError(f"Unknown imputation_strategy '{imputation_strategy}'. Expected one of {IMPUTATION_STRATEGIES}.")

    required = {"SEQN", "mortstat", "RIDAGEYR", "RIAGENDR", *PHENOAGE_INPUT_COLUMNS[1:]}
    missing = sorted(required.difference(participants.columns))
    if missing:
        raise KeyError(f"Participants missing required columns: {missing}")

    participant_table = participants.copy()
    participant_table["SEQN"] = _normalize_seqn(participant_table["SEQN"])
    participant_table = _coerce_numeric_columns(
        participant_table,
        ["mortstat", "RIAGENDR", *PHENOAGE_INPUT_COLUMNS],
    )

    train_series = _normalize_id_series(train_ids)
    test_series = _normalize_id_series(test_ids)
    train_df = participant_table[participant_table["SEQN"].isin(train_series.tolist())].copy()
    test_df = participant_table[participant_table["SEQN"].isin(test_series.tolist())].copy()
    if train_df.empty or test_df.empty:
        raise ValueError("Fold benchmark requires non-empty train and test subsets.")

    if imputation_strategy == "median":
        numeric_fill_values = train_df[list(PHENOAGE_INPUT_COLUMNS)].median(numeric_only=True)
        train_df = train_df.copy()
        test_df = test_df.copy()
        train_df.loc[:, PHENOAGE_INPUT_COLUMNS] = train_df.loc[:, PHENOAGE_INPUT_COLUMNS].fillna(numeric_fill_values)
        test_df.loc[:, PHENOAGE_INPUT_COLUMNS] = test_df.loc[:, PHENOAGE_INPUT_COLUMNS].fillna(numeric_fill_values)
    elif imputation_strategy == "age_sex_median":
        train_df, test_df = _fill_age_sex_medians(train_df, test_df)
    else:
        train_df = train_df.dropna(subset=list(PHENOAGE_INPUT_COLUMNS)).copy()
        test_df = test_df.dropna(subset=list(PHENOAGE_INPUT_COLUMNS)).copy()
        if train_df.empty or test_df.empty:
            raise ValueError("Complete-case PhenoAge benchmark requires non-empty train and test subsets after filtering.")

    if train_df["mortstat"].nunique() < 2:
        raise ValueError("Fold benchmark requires both mortality classes in the train subset.")

    train_df["sex_code"] = _encode_sex(train_df["RIAGENDR"])
    test_df["sex_code"] = _encode_sex(test_df["RIAGENDR"])
    train_df["PhenoAge"] = compute_phenoage(train_df)
    test_df["PhenoAge"] = compute_phenoage(test_df)

    train_df["PhenoAgeAccel"] = train_df["PhenoAge"] - train_df["RIDAGEYR"]
    test_df["PhenoAgeAccel"] = test_df["PhenoAge"] - test_df["RIDAGEYR"]

    prediction_rows: list[pd.DataFrame] = []
    metrics_rows: list[dict[str, float | int | str]] = []
    for feature_set, columns in PHENOAGE_FEATURE_SETS.items():
        estimator = LogisticRegression(max_iter=1000, solver="lbfgs")
        estimator.fit(train_df[list(columns)], train_df["mortstat"])
        train_prob = estimator.predict_proba(train_df[list(columns)])[:, 1]
        test_prob = estimator.predict_proba(test_df[list(columns)])[:, 1]

        feature_predictions = pd.concat(
            [
                _prediction_frame(
                    train_df,
                    split="train",
                    feature_set=feature_set,
                    probability=train_prob,
                    imputation_strategy=imputation_strategy,
                ),
                _prediction_frame(
                    test_df,
                    split="test",
                    feature_set=feature_set,
                    probability=test_prob,
                    imputation_strategy=imputation_strategy,
                ),
            ],
            ignore_index=True,
        )
        prediction_rows.append(feature_predictions)

        for population, minimum_age in (("overall", None), ("age_ge_40", age_threshold)):
            subset = feature_predictions[feature_predictions["split"] == "test"].copy()
            if minimum_age is not None:
                subset = subset[subset["RIDAGEYR"] >= minimum_age].copy()
            metrics = binary_probability_metrics(subset["target"].to_numpy(), subset["probability"].to_numpy())
            metrics_rows.append(
                {
                    "imputation_strategy": imputation_strategy,
                    "feature_set": feature_set,
                    "population": population,
                    "train_participants": int(train_df.shape[0]),
                    "test_participants": int(subset.shape[0]),
                    "test_events": int(subset["target"].sum()),
                    "test_auroc": float(metrics["auroc"]),
                    "test_auprc": float(metrics["auprc"]),
                    "test_logloss": float(metrics["logloss"]),
                    "test_brier": float(metrics["brier"]),
                    "test_positive_rate": float(metrics["positive_rate"]),
                }
            )

    predictions = pd.concat(prediction_rows, ignore_index=True)
    metrics_df = pd.DataFrame(metrics_rows)
    return predictions, metrics_df


def discover_cv_folds(fold_root: Path | str, *, fold_limit: int | None = None) -> list[Path]:
    """Return discovered fold directories sorted by fold index."""
    root = Path(fold_root)
    fold_dirs = [
        path
        for path in sorted(root.iterdir())
        if path.is_dir() and path.name.startswith("fold_") and (path / "train_ids.csv").exists() and (path / "test_ids.csv").exists()
    ]
    fold_dirs = sorted(fold_dirs, key=lambda path: int(path.name.split("_")[1]))
    if fold_limit is not None:
        return fold_dirs[: int(fold_limit)]
    return fold_dirs


def run_phenoage_benchmark_cv(
    participants: pd.DataFrame,
    *,
    fold_root: Path | str,
    output_root: Path | str,
    age_threshold: int = 40,
    fold_limit: int | None = None,
    imputation_strategy: str = "median",
    write_missingness: bool = True,
) -> pd.DataFrame:
    """Run the benchmark over discovered folds and write artifacts."""
    if imputation_strategy not in IMPUTATION_STRATEGIES:
        raise ValueError(f"Unknown imputation_strategy '{imputation_strategy}'. Expected one of {IMPUTATION_STRATEGIES}.")

    output_dir = Path(output_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[pd.DataFrame] = []

    if write_missingness:
        summarize_phenoage_missingness(participants, age_threshold=age_threshold).to_csv(
            output_dir / "phenoage_missingness.csv",
            index=False,
        )
        fold_missingness = summarize_phenoage_missingness_by_fold(
            participants,
            fold_root=fold_root,
            age_threshold=age_threshold,
            fold_limit=fold_limit,
        )
        fold_missingness.to_csv(output_dir / "phenoage_missingness_by_fold.csv", index=False)
        summarize_phenoage_missingness_by_fold_totals(fold_missingness).to_csv(
            output_dir / "phenoage_missingness_by_fold_summary.csv",
            index=False,
        )

    for fold_dir in discover_cv_folds(fold_root, fold_limit=fold_limit):
        train_ids = pd.read_csv(fold_dir / "train_ids.csv")["SEQN"]
        test_ids = pd.read_csv(fold_dir / "test_ids.csv")["SEQN"]
        predictions, metrics_df = run_fold_benchmark(
            participants,
            train_ids=train_ids,
            test_ids=test_ids,
            age_threshold=age_threshold,
            imputation_strategy=imputation_strategy,
        )
        fold_output_dir = output_dir / fold_dir.name
        fold_output_dir.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(fold_output_dir / "participant_predictions.csv", index=False)
        metrics_df.to_csv(fold_output_dir / "metrics.csv", index=False)
        rows.append(metrics_df.assign(fold=fold_dir.name))

    if not rows:
        raise ValueError(f"No fold directories discovered under {fold_root}.")

    all_metrics = pd.concat(rows, ignore_index=True)
    summary = (
        all_metrics.groupby(["imputation_strategy", "feature_set", "population"], as_index=False)
        .agg(
            fold_count=("fold", "nunique"),
            test_auroc_mean=("test_auroc", "mean"),
            test_auprc_mean=("test_auprc", "mean"),
            test_logloss_mean=("test_logloss", "mean"),
            test_brier_mean=("test_brier", "mean"),
            test_positive_rate_mean=("test_positive_rate", "mean"),
            test_participants_mean=("test_participants", "mean"),
            test_events_sum=("test_events", "sum"),
            test_events_mean=("test_events", "mean"),
        )
        .sort_values(["population", "feature_set", "imputation_strategy"])
        .reset_index(drop=True)
    )
    summary.to_csv(output_dir / "summary.csv", index=False)
    return summary


def _normalize_seqn(series: pd.Series) -> pd.Series:
    normalized = pd.to_numeric(series, errors="coerce")
    if normalized.isna().any():
        raise ValueError("SEQN contains non-numeric values.")
    return normalized.astype("int64")


def _normalize_id_series(ids: pd.Series | pd.DataFrame | Iterable[int]) -> pd.Series:
    if isinstance(ids, pd.DataFrame):
        if "SEQN" not in ids.columns:
            raise KeyError("ID DataFrame must include SEQN.")
        return _normalize_seqn(ids["SEQN"])
    if isinstance(ids, pd.Series):
        series = ids
    else:
        series = pd.Series(list(ids), name="SEQN")
    return _normalize_seqn(series)


def _dedupe_first_non_null(frame: pd.DataFrame, *, value_column: str) -> pd.DataFrame:
    ordered = frame.copy()
    ordered["_is_missing"] = ordered[value_column].isna().astype(int)
    ordered = ordered.sort_values(["SEQN", "_is_missing"]).drop(columns="_is_missing")
    return ordered.drop_duplicates(subset=["SEQN"], keep="first").reset_index(drop=True)


def _coerce_numeric_columns(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    coerced = frame.copy()
    for column in columns:
        coerced[column] = pd.to_numeric(coerced[column], errors="coerce")
    return coerced


def _missing_rate(series: pd.Series) -> float:
    if series.shape[0] == 0:
        return float("nan")
    return float(series.isna().mean())


def _fill_age_sex_medians(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_filled = _add_age_sex_imputation_keys(train_df.copy())
    test_filled = _add_age_sex_imputation_keys(test_df.copy())

    global_medians = train_filled[list(PHENOAGE_INPUT_COLUMNS)].median(numeric_only=True)
    sex_medians = train_filled.groupby("_impute_sex", dropna=False)[list(PHENOAGE_BIOMARKER_COLUMNS)].median()
    strata_medians = train_filled.groupby(
        ["_impute_sex", "_impute_age_band"],
        dropna=False,
    )[list(PHENOAGE_BIOMARKER_COLUMNS)].median()

    train_filled = _apply_age_sex_medians(
        train_filled,
        global_medians=global_medians,
        sex_medians=sex_medians,
        strata_medians=strata_medians,
    )
    test_filled = _apply_age_sex_medians(
        test_filled,
        global_medians=global_medians,
        sex_medians=sex_medians,
        strata_medians=strata_medians,
    )
    drop_columns = ["_impute_sex", "_impute_age_band"]
    return train_filled.drop(columns=drop_columns), test_filled.drop(columns=drop_columns)


def _add_age_sex_imputation_keys(frame: pd.DataFrame) -> pd.DataFrame:
    keyed = frame.copy()
    keyed["_impute_sex"] = pd.to_numeric(keyed["RIAGENDR"], errors="coerce").round()
    keyed["_impute_age_band"] = (pd.to_numeric(keyed["RIDAGEYR"], errors="coerce") // 10 * 10).astype("Int64")
    return keyed


def _apply_age_sex_medians(
    frame: pd.DataFrame,
    *,
    global_medians: pd.Series,
    sex_medians: pd.DataFrame,
    strata_medians: pd.DataFrame,
) -> pd.DataFrame:
    filled = frame.copy()
    filled.loc[:, "RIDAGEYR"] = filled["RIDAGEYR"].fillna(global_medians.get("RIDAGEYR", np.nan))
    for idx, row in filled.iterrows():
        sex = row["_impute_sex"]
        age_band = row["_impute_age_band"]
        for column in PHENOAGE_BIOMARKER_COLUMNS:
            if pd.notna(row[column]):
                continue
            fill_value = _lookup_imputation_value(
                column,
                sex=sex,
                age_band=age_band,
                global_medians=global_medians,
                sex_medians=sex_medians,
                strata_medians=strata_medians,
            )
            filled.at[idx, column] = fill_value
    return filled


def _lookup_imputation_value(
    column: str,
    *,
    sex: float,
    age_band: int,
    global_medians: pd.Series,
    sex_medians: pd.DataFrame,
    strata_medians: pd.DataFrame,
) -> float:
    if pd.notna(sex) and pd.notna(age_band):
        key = (sex, age_band)
        if key in strata_medians.index:
            value = strata_medians.at[key, column]
            if pd.notna(value):
                return float(value)
    if pd.notna(sex) and sex in sex_medians.index:
        value = sex_medians.at[sex, column]
        if pd.notna(value):
            return float(value)
    value = global_medians.get(column, np.nan)
    return float(value) if pd.notna(value) else float("nan")


def _encode_sex(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce").round()
    labels = numeric.map({1.0: "male", 2.0: "female"}).fillna("missing")
    encoded = pd.Categorical(labels, categories=["male", "female", "missing"]).codes
    return pd.Series(encoded.astype("int64"), index=series.index, name="sex_code")


def _prediction_frame(
    frame: pd.DataFrame,
    *,
    split: str,
    feature_set: str,
    probability: np.ndarray,
    imputation_strategy: str,
) -> pd.DataFrame:
    return frame.loc[:, ["SEQN", "RIDAGEYR", "RIAGENDR", "PhenoAge", "PhenoAgeAccel", "mortstat"]].assign(
        split=split,
        target=frame["mortstat"].astype(int).to_numpy(),
        feature_set=feature_set,
        probability=probability,
        imputation_strategy=imputation_strategy,
    )[
        [
            "SEQN",
            "split",
            "target",
            "feature_set",
            "probability",
            "RIDAGEYR",
            "RIAGENDR",
            "PhenoAge",
            "PhenoAgeAccel",
            "imputation_strategy",
        ]
    ]
