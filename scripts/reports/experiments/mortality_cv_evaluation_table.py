#!/usr/bin/env python3
"""Build a mean-only CV evaluation table and LaTeX table."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

from src.utils.config import load_yaml_config


REQUIRED_FEATURE_SETS = (
    "motionage_raw",
    "motionage_accel",
    "stage1_probability",
)
DEFAULT_STUDY_CONFIG = Path("configs/experiments/mortstat_cv/deep_models_primary_60m.yaml")
DEFAULT_FOLD_ROOT = Path("data/splits/mortstat_60m_cv_seed42")
DEFAULT_PHENOAGE_ROOT = Path("experiments/mortality_cv_60m/phenoage_benchmark_60m")
DEFAULT_LLM_AGE_ROOT = Path("experiments/mortality_cv_60m/llm_age_benchmark_60m")
DEFAULT_COVARIATES_PARQUET = Path(
    "data/processed/nhanes_mortality_covariates/nhanes_mortality_covariates_l1.parquet"
)
FOLD_DIR_PATTERN = re.compile(r"^fold_(\d+)$")
BASELINE_MODEL_ID = "baseline_age_gender"
BASELINE_MODEL_LABEL = "Base"
PHENOAGE_MODEL_ID = "phenoage_benchmark"
PHENOAGE_MODEL_LABEL = "PhenoAge"
LLM_AGE_MODEL_ID = "llm_age_benchmark"
LLM_AGE_MODEL_LABEL = "LLM-Age"
METRIC_COLUMNS = (
    "cindex_age_hat_age_mean",
    "cindex_mort_age_mean",
    "cindex_mort_age_hat_mean",
    "cindex_mort_age_accel_mean",
    "auroc_mort_age_gender_mean",
    "auroc_mort_age_hat_gender_mean",
    "auroc_mort_age_accel_age_gender_mean",
    "auroc_mort_stage1_age_gender_mean",
)


@dataclass(frozen=True)
class PopulationSpec:
    population_id: str
    label: str
    minimum_age: int | None = None


@dataclass(frozen=True)
class PredictionMetricSpec:
    age_hat_column: str
    age_accel_column: str
    feature_to_metric_column: dict[str, str]


POPULATION_SPECS = (
    PopulationSpec(population_id="overall", label="Overall population"),
    PopulationSpec(population_id="age_ge_40", label="Age >= 40", minimum_age=40),
)

MOTIONAGE_PREDICTION_SPEC = PredictionMetricSpec(
    age_hat_column="MotionAge",
    age_accel_column="MotionAgeAccel",
    feature_to_metric_column={
        "motionage_raw": "auroc_mort_age_hat_gender_mean",
        "motionage_accel": "auroc_mort_age_accel_age_gender_mean",
        "stage1_probability": "auroc_mort_stage1_age_gender_mean",
    },
)

PHENOAGE_PREDICTION_SPEC = PredictionMetricSpec(
    age_hat_column="PhenoAge",
    age_accel_column="PhenoAgeAccel",
    feature_to_metric_column={
        "phenoage_raw": "auroc_mort_age_hat_gender_mean",
        "phenoage_accel": "auroc_mort_age_accel_age_gender_mean",
    },
)

LLM_AGE_PREDICTION_SPEC = PredictionMetricSpec(
    age_hat_column="LLMOverallAge",
    age_accel_column="LLMOverallAgeAccel",
    feature_to_metric_column={
        "llm_age_raw": "auroc_mort_age_hat_gender_mean",
        "llm_age_accel": "auroc_mort_age_accel_age_gender_mean",
    },
)

_MODEL_LABELS = {
    BASELINE_MODEL_ID: BASELINE_MODEL_LABEL,
    PHENOAGE_MODEL_ID: PHENOAGE_MODEL_LABEL,
    LLM_AGE_MODEL_ID: LLM_AGE_MODEL_LABEL,
    "gru_fitbit_only": "GRU-F",
    "gru_age_only_latefusion": "GRU-A-LF",
    "gru_age_only_residual": "GRU-A-RF",
    "gru_level1_latefusion": "GRU-RC-LF",
    "gru_level1_residual": "GRU-RC-RF",
    "transformer_fitbit_only": "Tr-F",
    "transformer_age_only_latefusion": "Tr-A-LF",
    "transformer_age_only_residual": "Tr-A-RF",
    "transformer_level1_latefusion": "Tr-RC-LF",
    "transformer_level1_residual": "Tr-RC-RF",
}

TABLE_CAPTION = (
    r"Five-fold cross-validation evaluation summary for 5-year mortality prediction in the overall "
    r"population and in participants aged 40 years or older. Values are means across complete outer folds. "
    r"\textit{Abbrev.: A = chronological age; S = sex; $\hat{A}$ = estimated biological age "
    r"(MotionAge for learned sequence models, PhenoAge for the PhenoAge benchmark, "
    r"and LLM-Overall-Age for the LLM-Age benchmark); "
    r"AA = age acceleration ($\hat{A}-$A); "
    r"M = mortality outcome defined as death within 5 years of baseline assessment; "
    r"P$_1$ = stage-1 mortality probability; F = Fitbit-only backbone; "
    r"RC = routine baseline covariates, including age, sex, household income, body mass index, "
    r"waist circumference, systolic blood pressure, and diastolic blood pressure; "
    r"LF = late fusion; RF = residual fusion; Tr = Transformer; "
    r"C-index = concordance index; AUROC = area under the receiver operating characteristic curve. "
    r"Mortality AUROC subcolumns indicate predictor sets used in the second-stage logistic model.}"
)


def format_model_label(model_id: str) -> str:
    return _MODEL_LABELS.get(model_id, model_id.replace("_", " "))


def summarize_cv_evaluation_table(
    cv_root: Path,
    *,
    expected_folds: int = 5,
    study_config_path: Path | None = None,
    fold_root: Path | None = None,
    phenoage_root: Path | None = None,
    llm_age_root: Path | None = None,
    covariates_parquet: Path | None = None,
) -> pd.DataFrame:
    cv_root = Path(cv_root).resolve()
    model_order = _load_model_order(study_config_path)
    model_to_folds = _resolve_complete_models(cv_root, expected_folds=expected_folds)
    resolved_fold_root = _resolve_fold_root(study_config_path=study_config_path, fold_root=fold_root)
    resolved_covariates = Path(covariates_parquet or DEFAULT_COVARIATES_PARQUET).resolve()

    rows: list[dict[str, object]] = []
    rows.extend(
        _summarize_baseline_rows(
            fold_root=resolved_fold_root,
            covariates_parquet=resolved_covariates,
            expected_folds=expected_folds,
        )
    )
    if phenoage_root is not None:
        resolved_phenoage_root = Path(phenoage_root).resolve()
        if resolved_phenoage_root.exists():
            rows.extend(
                _summarize_prediction_source_rows(
                    model_id=PHENOAGE_MODEL_ID,
                    model_label=PHENOAGE_MODEL_LABEL,
                    fold_dirs=_resolve_external_fold_predictions(
                        resolved_phenoage_root,
                        expected_folds=expected_folds,
                    ),
                    prediction_path_fn=lambda fold_dir: fold_dir / "participant_predictions.csv",
                    metric_spec=PHENOAGE_PREDICTION_SPEC,
                )
            )
    if llm_age_root is not None:
        resolved_llm_age_root = Path(llm_age_root).resolve()
        if resolved_llm_age_root.exists():
            rows.extend(
                _summarize_prediction_source_rows(
                    model_id=LLM_AGE_MODEL_ID,
                    model_label=LLM_AGE_MODEL_LABEL,
                    fold_dirs=_resolve_external_fold_predictions(
                        resolved_llm_age_root,
                        expected_folds=expected_folds,
                    ),
                    prediction_path_fn=lambda fold_dir: fold_dir / "participant_predictions.csv",
                    metric_spec=LLM_AGE_PREDICTION_SPEC,
                )
            )
    for model_id in _ordered_model_ids(model_to_folds.keys(), model_order):
        fold_dirs = model_to_folds[model_id]
        rows.extend(
            _summarize_prediction_source_rows(
                model_id=model_id,
                model_label=format_model_label(model_id),
                fold_dirs=fold_dirs,
                prediction_path_fn=_participant_predictions_path,
                metric_spec=MOTIONAGE_PREDICTION_SPEC,
            )
        )

    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary

    population_order = {spec.population_id: idx for idx, spec in enumerate(POPULATION_SPECS)}
    model_rank = {BASELINE_MODEL_ID: -3, PHENOAGE_MODEL_ID: -2, LLM_AGE_MODEL_ID: -1}
    for idx, model_id in enumerate(_ordered_model_ids(model_to_folds.keys(), model_order)):
        model_rank[model_id] = idx
    summary["_model_rank"] = summary["model_id"].map(model_rank)
    summary["_population_rank"] = summary["population"].map(population_order)
    summary = summary.sort_values(["_population_rank", "_model_rank"]).drop(
        columns=["_model_rank", "_population_rank"]
    )
    return summary.reset_index(drop=True)


def render_longtable(summary: pd.DataFrame) -> str:
    if summary.empty:
        return "% No complete 5-fold models were found.\n"

    lines = [
        "% Requires: \\usepackage{booktabs}",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption[Five-fold cross-validation evaluation summary for 5-year mortality prediction.]"
        + "{"
        + TABLE_CAPTION
        + "}",
        "\\label{tab:evaluation}",
        "\\begingroup",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\renewcommand{\\arraystretch}{0.92}",
        "\\fontsize{8}{10}\\selectfont",
        "\\vspace{2pt}",
        "\\begin{tabular}{lcccccccc}",
        "\\toprule",
        "Model & Age C-index & \\multicolumn{3}{c}{Mort C-index} & \\multicolumn{4}{c}{Mort AUROC}\\\\",
        "\\cmidrule(lr){2-2}\\cmidrule(lr){3-5}\\cmidrule(lr){6-9}",
        r" & C($\hat{A}$, A) & C(M, A) & C(M, $\hat{A}$) & C(M, AA) & A+S & $\hat{A}$+S & AA+A+S & P$_1$+A+S\\",
        "\\midrule",
    ]

    for spec in POPULATION_SPECS:
        section = summary[summary["population"] == spec.population_id]
        if section.empty:
            continue
        section_maxima = _section_metric_maxima(section)
        lines.append(rf"\multicolumn{{9}}{{l}}{{\textbf{{{spec.label}}}}}\\")
        lines.append("\\midrule")
        for row in section.itertuples(index=False):
            lines.append(
                " & ".join(
                    [
                        _latex_escape(str(row.model_label)),
                        _fmt(row.cindex_age_hat_age_mean, highlight=_is_section_best(row.cindex_age_hat_age_mean, section_maxima["cindex_age_hat_age_mean"])),
                        _fmt(row.cindex_mort_age_mean, highlight=_is_section_best(row.cindex_mort_age_mean, section_maxima["cindex_mort_age_mean"])),
                        _fmt(row.cindex_mort_age_hat_mean, highlight=_is_section_best(row.cindex_mort_age_hat_mean, section_maxima["cindex_mort_age_hat_mean"])),
                        _fmt(row.cindex_mort_age_accel_mean, highlight=_is_section_best(row.cindex_mort_age_accel_mean, section_maxima["cindex_mort_age_accel_mean"])),
                        _fmt(row.auroc_mort_age_gender_mean, highlight=_is_section_best(row.auroc_mort_age_gender_mean, section_maxima["auroc_mort_age_gender_mean"])),
                        _fmt(row.auroc_mort_age_hat_gender_mean, highlight=_is_section_best(row.auroc_mort_age_hat_gender_mean, section_maxima["auroc_mort_age_hat_gender_mean"])),
                        _fmt(row.auroc_mort_age_accel_age_gender_mean, highlight=_is_section_best(row.auroc_mort_age_accel_age_gender_mean, section_maxima["auroc_mort_age_accel_age_gender_mean"])),
                        _fmt(row.auroc_mort_stage1_age_gender_mean, highlight=_is_section_best(row.auroc_mort_stage1_age_gender_mean, section_maxima["auroc_mort_stage1_age_gender_mean"])),
                    ]
                )
                + r"\\"
            )
        lines.append("\\midrule")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\par")
    lines.append("\\endgroup")
    lines.append("\\end{table*}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a mean-only mortality CV evaluation table.")
    parser.add_argument("--cv-root", type=Path, required=True)
    parser.add_argument("--study-config", type=Path, default=DEFAULT_STUDY_CONFIG)
    parser.add_argument("--expected-folds", type=int, default=5)
    parser.add_argument("--fold-root", type=Path, default=None)
    parser.add_argument("--phenoage-root", type=Path, default=DEFAULT_PHENOAGE_ROOT)
    parser.add_argument("--llm-age-root", type=Path, default=DEFAULT_LLM_AGE_ROOT)
    parser.add_argument("--covariates-parquet", type=Path, default=DEFAULT_COVARIATES_PARQUET)
    parser.add_argument("--csv-output", type=Path, default=None)
    parser.add_argument("--latex-output", type=Path, default=None)
    args = parser.parse_args()

    summary = summarize_cv_evaluation_table(
        args.cv_root,
        expected_folds=int(args.expected_folds),
        study_config_path=args.study_config,
        fold_root=args.fold_root,
        phenoage_root=args.phenoage_root,
        llm_age_root=args.llm_age_root,
        covariates_parquet=args.covariates_parquet,
    )

    csv_output = args.csv_output or (args.cv_root / "evaluation_table.csv")
    latex_output = args.latex_output or (args.cv_root / "evaluation_table.tex")

    summary.to_csv(csv_output, index=False)
    latex_output.write_text(render_longtable(summary), encoding="utf-8")

    print(f"Wrote CSV to {csv_output}")
    print(f"Wrote LaTeX to {latex_output}")


def _participant_predictions_path(fold_dir: Path) -> Path:
    return fold_dir / "motionage_no_clamp" / "secondary_models" / "participant_predictions.csv"


def _resolve_complete_models(cv_root: Path, *, expected_folds: int) -> dict[str, list[Path]]:
    model_to_folds: dict[str, list[Path]] = {}
    for model_dir in sorted(path for path in cv_root.iterdir() if path.is_dir()):
        fold_dirs = []
        for child in sorted(path for path in model_dir.iterdir() if path.is_dir()):
            if FOLD_DIR_PATTERN.fullmatch(child.name) is None:
                continue
            if not (child / "fold_summary.json").exists():
                continue
            if not _participant_predictions_path(child).exists():
                continue
            fold_dirs.append(child)
        if len(fold_dirs) == expected_folds:
            model_to_folds[model_dir.name] = sorted(
                fold_dirs,
                key=lambda path: int(FOLD_DIR_PATTERN.fullmatch(path.name).group(1)),  # type: ignore[union-attr]
            )
    return model_to_folds


def _resolve_external_fold_predictions(root: Path, *, expected_folds: int) -> list[Path]:
    root = Path(root).resolve()
    fold_dirs = []
    for child in sorted(path for path in root.iterdir() if path.is_dir()):
        if FOLD_DIR_PATTERN.fullmatch(child.name) is None:
            continue
        if not (child / "participant_predictions.csv").exists():
            continue
        fold_dirs.append(child)
    if len(fold_dirs) != expected_folds:
        raise ValueError(
            f"Expected {expected_folds} complete fold prediction directories in {root}, found {len(fold_dirs)}."
        )
    return sorted(
        fold_dirs,
        key=lambda path: int(FOLD_DIR_PATTERN.fullmatch(path.name).group(1)),  # type: ignore[union-attr]
    )


def _summarize_baseline_rows(
    *,
    fold_root: Path,
    covariates_parquet: Path,
    expected_folds: int,
) -> list[dict[str, object]]:
    covariates = _load_covariates(covariates_parquet)
    fold_dirs = _resolve_complete_fold_splits(fold_root, expected_folds=expected_folds)
    population_metrics: dict[str, list[dict[str, float]]] = {
        spec.population_id: [] for spec in POPULATION_SPECS
    }

    for fold_dir in fold_dirs:
        scored_test = _score_baseline_fold(covariates, fold_dir)
        for spec in POPULATION_SPECS:
            population_metrics[spec.population_id].append(
                _compute_baseline_fold_metrics(scored_test, minimum_age=spec.minimum_age)
            )

    rows: list[dict[str, object]] = []
    for spec in POPULATION_SPECS:
        rows.append(
            {
                "model_id": BASELINE_MODEL_ID,
                "model_label": BASELINE_MODEL_LABEL,
                "population": spec.population_id,
                "population_label": spec.label,
                "fold_count": len(fold_dirs),
                **_mean_dicts(population_metrics[spec.population_id]),
            }
        )
    return rows


def _resolve_complete_fold_splits(fold_root: Path, *, expected_folds: int) -> list[Path]:
    fold_root = Path(fold_root).resolve()
    fold_dirs = []
    for child in sorted(path for path in fold_root.iterdir() if path.is_dir()):
        if FOLD_DIR_PATTERN.fullmatch(child.name) is None:
            continue
        if not (child / "train_ids.csv").exists() or not (child / "test_ids.csv").exists():
            continue
        fold_dirs.append(child)
    if len(fold_dirs) != expected_folds:
        raise ValueError(
            f"Expected {expected_folds} complete fold split directories in {fold_root}, found {len(fold_dirs)}."
        )
    return sorted(
        fold_dirs,
        key=lambda path: int(FOLD_DIR_PATTERN.fullmatch(path.name).group(1)),  # type: ignore[union-attr]
    )


def _load_covariates(covariates_parquet: Path) -> pd.DataFrame:
    covariates = pd.read_parquet(covariates_parquet)
    required_columns = ["SEQN", "mortstat", "RIDAGEYR", "RIAGENDR"]
    missing = [column for column in required_columns if column not in covariates.columns]
    if missing:
        raise KeyError(f"Covariates parquet missing required columns: {missing}")
    return (
        covariates[required_columns]
        .dropna()
        .drop_duplicates(subset=["SEQN"])
        .assign(
            SEQN=lambda frame: pd.to_numeric(frame["SEQN"], errors="raise").astype("int64"),
            mortstat=lambda frame: pd.to_numeric(frame["mortstat"], errors="raise").astype("int64"),
            RIDAGEYR=lambda frame: pd.to_numeric(frame["RIDAGEYR"], errors="raise"),
            RIAGENDR=lambda frame: pd.to_numeric(frame["RIAGENDR"], errors="raise"),
        )
        .reset_index(drop=True)
    )


def _score_baseline_fold(covariates: pd.DataFrame, fold_dir: Path) -> pd.DataFrame:
    train_ids = pd.read_csv(fold_dir / "train_ids.csv")
    test_ids = pd.read_csv(fold_dir / "test_ids.csv")
    if "SEQN" not in train_ids.columns or "SEQN" not in test_ids.columns:
        raise KeyError(f"Fold split files in {fold_dir} must include an SEQN column.")

    train_df = train_ids[["SEQN"]].merge(covariates, on="SEQN", how="left", validate="one_to_one").dropna().copy()
    test_df = test_ids[["SEQN"]].merge(covariates, on="SEQN", how="left", validate="one_to_one").dropna().copy()
    if train_df.empty or test_df.empty:
        raise ValueError(f"Baseline fold {fold_dir.name} produced empty train or test data.")
    if train_df["mortstat"].nunique() < 2:
        raise ValueError(f"Baseline fold {fold_dir.name} needs both mortality classes in training data.")

    estimator = LogisticRegression(max_iter=1000)
    estimator.fit(train_df[["RIDAGEYR", "RIAGENDR"]], train_df["mortstat"])
    test_df["target"] = test_df["mortstat"].astype(int)
    test_df["probability"] = estimator.predict_proba(test_df[["RIDAGEYR", "RIAGENDR"]])[:, 1]
    return test_df[["SEQN", "target", "RIDAGEYR", "RIAGENDR", "probability"]].reset_index(drop=True)


def _compute_baseline_fold_metrics(scored_test: pd.DataFrame, *, minimum_age: int | None) -> dict[str, float]:
    test_rows = scored_test.copy()
    if minimum_age is not None:
        test_rows = test_rows[test_rows["RIDAGEYR"] >= minimum_age].copy()
    if test_rows.empty:
        raise ValueError("Filtered baseline test rows are empty.")

    metrics = _nan_metrics()
    metrics["cindex_mort_age_mean"] = _table_c_index(test_rows["target"], test_rows["RIDAGEYR"])
    metrics["auroc_mort_age_gender_mean"] = _binary_auroc(test_rows["target"], test_rows["probability"])
    return metrics


def _compute_model_fold_metrics(predictions: pd.DataFrame, *, minimum_age: int | None) -> dict[str, float]:
    return _compute_prediction_fold_metrics(
        predictions,
        minimum_age=minimum_age,
        metric_spec=MOTIONAGE_PREDICTION_SPEC,
    )


def _compute_prediction_fold_metrics(
    predictions: pd.DataFrame,
    *,
    minimum_age: int | None,
    metric_spec: PredictionMetricSpec,
) -> dict[str, float]:
    test_rows = predictions[predictions["split"] == "test"].copy()
    if minimum_age is not None:
        test_rows = test_rows[test_rows["RIDAGEYR"] >= minimum_age].copy()
    if test_rows.empty:
        raise ValueError("Filtered test rows are empty.")

    _validate_feature_sets(test_rows, required_feature_sets=tuple(metric_spec.feature_to_metric_column.keys()))

    participant_rows = (
        test_rows[["SEQN", "target", "RIDAGEYR", metric_spec.age_hat_column, metric_spec.age_accel_column]]
        .drop_duplicates(subset=["SEQN"])
        .reset_index(drop=True)
    )

    metrics = _nan_metrics()
    metrics["cindex_age_hat_age_mean"] = _table_c_index(
        participant_rows["RIDAGEYR"], participant_rows[metric_spec.age_hat_column]
    )
    metrics["cindex_mort_age_hat_mean"] = _table_c_index(
        participant_rows["target"], participant_rows[metric_spec.age_hat_column]
    )
    metrics["cindex_mort_age_accel_mean"] = _table_c_index(
        participant_rows["target"], participant_rows[metric_spec.age_accel_column]
    )
    for feature_set, column_name in metric_spec.feature_to_metric_column.items():
        metrics[column_name] = _feature_auroc(test_rows, feature_set)
    return metrics


def _summarize_prediction_source_rows(
    *,
    model_id: str,
    model_label: str,
    fold_dirs: list[Path],
    prediction_path_fn,
    metric_spec: PredictionMetricSpec,
) -> list[dict[str, object]]:
    population_metrics: dict[str, list[dict[str, float]]] = {
        spec.population_id: [] for spec in POPULATION_SPECS
    }
    for fold_dir in fold_dirs:
        predictions = pd.read_csv(prediction_path_fn(fold_dir))
        for spec in POPULATION_SPECS:
            population_metrics[spec.population_id].append(
                _compute_prediction_fold_metrics(
                    predictions,
                    minimum_age=spec.minimum_age,
                    metric_spec=metric_spec,
                )
            )

    rows: list[dict[str, object]] = []
    for spec in POPULATION_SPECS:
        rows.append(
            {
                "model_id": model_id,
                "model_label": model_label,
                "population": spec.population_id,
                "population_label": spec.label,
                "fold_count": len(fold_dirs),
                **_mean_dicts(population_metrics[spec.population_id]),
            }
        )
    return rows


def _feature_auroc(test_rows: pd.DataFrame, feature_set: str) -> float:
    feature_rows = test_rows[test_rows["feature_set"] == feature_set].copy()
    if feature_rows.empty:
        raise KeyError(f"Missing feature set {feature_set} in participant predictions.")
    return _binary_auroc(feature_rows["target"], feature_rows["probability"])


def _binary_auroc(y_true: pd.Series, y_score: pd.Series) -> float:
    y_true_arr = pd.Series(y_true).to_numpy(dtype=float)
    y_score_arr = pd.Series(y_score).to_numpy(dtype=float)
    valid_mask = np.isfinite(y_true_arr) & np.isfinite(y_score_arr)
    y_true_arr = y_true_arr[valid_mask]
    y_score_arr = y_score_arr[valid_mask]
    unique_targets = set(pd.Series(y_true_arr).dropna().unique().tolist())
    if len(unique_targets) < 2:
        return float("nan")
    return float(roc_auc_score(y_true_arr, y_score_arr))


def _table_c_index(y_true: pd.Series, y_pred: pd.Series) -> float:
    y_true_arr = pd.Series(y_true).to_numpy(dtype=float)
    y_pred_arr = pd.Series(y_pred).to_numpy(dtype=float)
    valid_mask = np.isfinite(y_true_arr) & np.isfinite(y_pred_arr)
    y_true_arr = y_true_arr[valid_mask]
    y_pred_arr = y_pred_arr[valid_mask]
    unique_targets = set(pd.Series(y_true_arr).dropna().unique().tolist())
    if unique_targets.issubset({0, 1, 0.0, 1.0}):
        if len(unique_targets) < 2:
            return 0.5
        return float(roc_auc_score(y_true_arr, y_pred_arr))
    return _continuous_c_index(y_true_arr, y_pred_arr)


def _continuous_c_index(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size < 2 or np.all(y_true == y_true[0]):
        return 0.5

    order = np.argsort(y_true, kind="mergesort")
    sorted_true = y_true[order]
    sorted_pred = y_pred[order]

    unique_pred = np.unique(sorted_pred)
    rank_lookup = {value: idx + 1 for idx, value in enumerate(unique_pred.tolist())}
    bit = _FenwickTree(len(unique_pred))

    concordant = 0.0
    tied_pred = 0.0
    comparable = 0.0
    total_prior = 0

    idx = 0
    while idx < sorted_true.size:
        group_end = idx + 1
        while group_end < sorted_true.size and sorted_true[group_end] == sorted_true[idx]:
            group_end += 1

        for row_idx in range(idx, group_end):
            rank = rank_lookup[sorted_pred[row_idx]]
            less = bit.query(rank - 1)
            at_or_below = bit.query(rank)
            equal = at_or_below - less
            concordant += less
            tied_pred += equal
            comparable += total_prior

        for row_idx in range(idx, group_end):
            bit.update(rank_lookup[sorted_pred[row_idx]], 1)
            total_prior += 1

        idx = group_end

    if comparable == 0:
        return 0.5
    return float((concordant + 0.5 * tied_pred) / comparable)


class _FenwickTree:
    def __init__(self, size: int) -> None:
        self._tree = [0] * (size + 1)

    def update(self, index: int, delta: int) -> None:
        while index < len(self._tree):
            self._tree[index] += delta
            index += index & -index

    def query(self, index: int) -> int:
        total = 0
        while index > 0:
            total += self._tree[index]
            index -= index & -index
        return total


def _validate_feature_sets(test_rows: pd.DataFrame, *, required_feature_sets: tuple[str, ...]) -> None:
    present = set(test_rows["feature_set"].unique().tolist())
    missing = [feature_set for feature_set in required_feature_sets if feature_set not in present]
    if missing:
        raise KeyError(f"Missing required feature sets: {missing}")


def _nan_metrics() -> dict[str, float]:
    return {column: float("nan") for column in METRIC_COLUMNS}


def _mean_dicts(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    means: dict[str, float] = {}
    for key in rows[0].keys():
        values = np.array([float(row[key]) for row in rows], dtype=float)
        finite_values = values[np.isfinite(values)]
        means[key] = float(finite_values.mean()) if finite_values.size > 0 else float("nan")
    return means


def _resolve_fold_root(*, study_config_path: Path | None, fold_root: Path | None) -> Path:
    if fold_root is not None:
        return Path(fold_root).resolve()
    if study_config_path is not None:
        config_path = Path(study_config_path)
        if config_path.exists():
            config = load_yaml_config(config_path)
            study = config.get("study", {})
            configured_fold_root = study.get("fold_root")
            if configured_fold_root:
                return Path(configured_fold_root).resolve()
    return DEFAULT_FOLD_ROOT.resolve()


def _load_model_order(study_config_path: Path | None) -> list[str]:
    if study_config_path is None:
        return []
    path = Path(study_config_path)
    if not path.exists():
        return []
    config = load_yaml_config(path)
    return [str(row["model_id"]) for row in config.get("models", [])]


def _ordered_model_ids(model_ids: list[str] | pd.Index, model_order: list[str]) -> list[str]:
    requested = list(model_ids)
    if not model_order:
        return sorted(requested)
    order_rank = {model_id: idx for idx, model_id in enumerate(model_order)}
    return sorted(requested, key=lambda model_id: (order_rank.get(model_id, len(order_rank)), model_id))

def _section_metric_maxima(section: pd.DataFrame) -> dict[str, float]:
    maxima: dict[str, float] = {}
    for column in METRIC_COLUMNS:
        numeric = pd.to_numeric(section[column], errors="coerce")
        finite = numeric[np.isfinite(numeric)]
        maxima[column] = float(finite.max()) if not finite.empty else float("nan")
    return maxima


def _is_section_best(value: float, section_max: float) -> bool:
    if value is None:
        return False
    numeric_value = float(value)
    if not np.isfinite(numeric_value) or not np.isfinite(section_max):
        return False
    return bool(np.isclose(numeric_value, section_max, rtol=0.0, atol=1e-12))


def _fmt(value: float, *, highlight: bool = False) -> str:
    if value is None or not np.isfinite(float(value)):
        return "-"
    formatted = f"{float(value):.3f}"
    if highlight:
        return rf"\textbf{{{formatted}}}"
    return formatted


def _latex_escape(text: str) -> str:
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("#", r"\#")
    )


if __name__ == "__main__":
    main()
