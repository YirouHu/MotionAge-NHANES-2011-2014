"""Build a combined AUROC figure across experiment families.

This script auto-discovers the latest eligible analysis run for each family
instead of depending on hard-coded timestamped paths.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.analysis.motionage.artifacts import write_csv, write_json  # noqa: E402
from src.visualization.motionage import plot_experiment_family_auroc_bars  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT_DIR = REPO_ROOT / "experiments" / "age_representation_comparison_60m" / "all_experiments"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ComparisonSpec:
    label: str
    family: str
    color: str
    run_root: Path
    analysis_candidates: tuple[str, ...]
    raw_age_feature_set: str
    accel_feature_set: str


RUN_SPECS = [
    ComparisonSpec(
        label="GRU (Fitbit only)",
        family="gru_fitbit_only",
        color="#63B7C6",
        run_root=REPO_ROOT / "experiments" / "gru_mortstat_60m" / "scratch_tuning",
        analysis_candidates=("winner_refit_trainval/motionage_no_clamp",),
        raw_age_feature_set="motionage_raw",
        accel_feature_set="motionage_accel",
    ),
    ComparisonSpec(
        label="Transformer (Fitbit only)",
        family="transformer_fitbit_only",
        color="#2A9D8F",
        run_root=REPO_ROOT / "experiments" / "transformer_mortstat_60m" / "scratch_tuning",
        analysis_candidates=("winner_refit_trainval/motionage_no_clamp",),
        raw_age_feature_set="motionage_raw",
        accel_feature_set="motionage_accel",
    ),
    ComparisonSpec(
        label="GRU (Fitbit + age, late)",
        family="gru_fitbit_age",
        color="#6F9FD8",
        run_root=REPO_ROOT / "experiments" / "gru_mortstat_covariates_60m" / "core_v1" / "age_only_latefusion_scratch",
        analysis_candidates=("winner_refit_trainval/motionage_no_clamp",),
        raw_age_feature_set="motionage_raw",
        accel_feature_set="motionage_accel",
    ),
    ComparisonSpec(
        label="Transformer (Fitbit + age, late)",
        family="transformer_fitbit_age",
        color="#3FA7A3",
        run_root=REPO_ROOT / "experiments" / "transformer_mortstat_covariates_60m" / "core_v1" / "age_only_latefusion_scratch",
        analysis_candidates=("winner_refit_trainval/motionage_no_clamp",),
        raw_age_feature_set="motionage_raw",
        accel_feature_set="motionage_accel",
    ),
    ComparisonSpec(
        label="GRU (Fitbit + age, residual)",
        family="gru_fitbit_age",
        color="#6F9FD8",
        run_root=REPO_ROOT / "experiments" / "gru_mortstat_covariates_60m" / "core_v1" / "age_only_residual_fusion_scratch",
        analysis_candidates=("winner_refit_trainval/motionage_no_clamp",),
        raw_age_feature_set="motionage_raw",
        accel_feature_set="motionage_accel",
    ),
    ComparisonSpec(
        label="Transformer (Fitbit + age, residual)",
        family="transformer_fitbit_age",
        color="#3FA7A3",
        run_root=REPO_ROOT / "experiments" / "transformer_mortstat_covariates_60m" / "core_v1" / "age_only_residual_fusion_scratch",
        analysis_candidates=("winner_refit_trainval/motionage_no_clamp",),
        raw_age_feature_set="motionage_raw",
        accel_feature_set="motionage_accel",
    ),
    ComparisonSpec(
        label="GRU (Fitbit + age + L1, late)",
        family="gru_fitbit_l1",
        color="#A38AD6",
        run_root=REPO_ROOT / "experiments" / "gru_mortstat_covariates_60m" / "core_v1" / "level1_latefusion_scratch",
        analysis_candidates=("winner_refit_trainval/motionage_no_clamp",),
        raw_age_feature_set="motionage_raw",
        accel_feature_set="motionage_accel",
    ),
    ComparisonSpec(
        label="Transformer (Fitbit + age + L1, late)",
        family="transformer_fitbit_l1",
        color="#7B6FD6",
        run_root=REPO_ROOT / "experiments" / "transformer_mortstat_covariates_60m" / "core_v1" / "level1_latefusion_scratch",
        analysis_candidates=("winner_refit_trainval/motionage_no_clamp",),
        raw_age_feature_set="motionage_raw",
        accel_feature_set="motionage_accel",
    ),
    ComparisonSpec(
        label="GRU (Fitbit + age + L1, residual)",
        family="gru_fitbit_l1",
        color="#A38AD6",
        run_root=REPO_ROOT / "experiments" / "gru_mortstat_covariates_60m" / "core_v1" / "level1_residual_fusion_scratch",
        analysis_candidates=("winner_refit_trainval/motionage_no_clamp",),
        raw_age_feature_set="motionage_raw",
        accel_feature_set="motionage_accel",
    ),
    ComparisonSpec(
        label="Transformer (Fitbit + age + L1, residual)",
        family="transformer_fitbit_l1",
        color="#7B6FD6",
        run_root=REPO_ROOT / "experiments" / "transformer_mortstat_covariates_60m" / "core_v1" / "level1_residual_fusion_scratch",
        analysis_candidates=("winner_refit_trainval/motionage_no_clamp",),
        raw_age_feature_set="motionage_raw",
        accel_feature_set="motionage_accel",
    ),
    ComparisonSpec(
        label="Baseline (Age + L1)",
        family="baseline_l1",
        color="#E3A36E",
        run_root=REPO_ROOT / "experiments" / "mortstat_covariate_baselines" / "core_v1" / "age_plus_l1",
        analysis_candidates=("covariateage_no_clamp_gru_cohort", "covariateage_no_clamp"),
        raw_age_feature_set="covariateage_raw",
        accel_feature_set="covariateage_accel",
    ),
]

ROW_ORDER = [
    "Chronological age",
    "Baseline (Age + L1)",
    "GRU (Fitbit only)",
    "Transformer (Fitbit only)",
    "GRU (Fitbit + age, late)",
    "Transformer (Fitbit + age, late)",
    "GRU (Fitbit + age, residual)",
    "Transformer (Fitbit + age, residual)",
    "GRU (Fitbit + age + L1, late)",
    "Transformer (Fitbit + age + L1, late)",
    "GRU (Fitbit + age + L1, residual)",
    "Transformer (Fitbit + age + L1, residual)",
]

CHRONOLOGY_PREFERENCE = [
    "GRU (Fitbit only)",
    "Transformer (Fitbit only)",
    "GRU (Fitbit + age, late)",
    "Transformer (Fitbit + age, late)",
]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    resolved_metrics: dict[str, Path] = {}

    for spec in RUN_SPECS:
        analysis_dir = _resolve_latest_analysis_dir(spec.run_root, spec.analysis_candidates)
        if analysis_dir is None:
            logger.info("Skipping %s: no analysis dir under %s", spec.label, spec.run_root)
            continue

        metrics_path = analysis_dir / "secondary_models" / "secondary_metrics.csv"
        if not metrics_path.exists():
            logger.info("Skipping %s: missing secondary metrics at %s", spec.label, metrics_path)
            continue
        resolved_metrics[spec.label] = metrics_path

        raw_path = analysis_dir / "inputs" / "participant_predictions.csv"
        if raw_path.exists():
            raw_summary = _bootstrap_raw_stage1_auroc(raw_path)
            rows.append(
                {
                    "label": spec.label,
                    "family": spec.family,
                    "metric": "raw_stage1",
                    "auc": raw_summary["auc"],
                    "ci_lower": raw_summary["ci_lower"],
                    "ci_upper": raw_summary["ci_upper"],
                    "color": spec.color,
                    "source_path": str(raw_path),
                }
            )
        else:
            logger.info("No participant predictions for %s at %s", spec.label, raw_path)

        accel_metrics = pd.read_csv(metrics_path)
        _append_metric_row(
            rows,
            accel_metrics=accel_metrics,
            label=spec.label,
            family=spec.family,
            metric="raw_age",
            feature_set=spec.raw_age_feature_set,
            color=spec.color,
            source_path=metrics_path,
        )
        _append_metric_row(
            rows,
            accel_metrics=accel_metrics,
            label=spec.label,
            family=spec.family,
            metric="age_accel",
            feature_set=spec.accel_feature_set,
            color=spec.color,
            source_path=metrics_path,
        )

    chrono_metrics_path = _resolve_chronology_metrics_path(resolved_metrics)
    if chrono_metrics_path is not None:
        chrono_metrics = pd.read_csv(chrono_metrics_path)
        _append_metric_row(
            rows,
            accel_metrics=chrono_metrics,
            label="Chronological age",
            family="chronological",
            metric="chronological_age",
            feature_set="chronological_age_baseline",
            color="#BDB8B2",
            source_path=chrono_metrics_path,
        )
    else:
        logger.info("Skipping chronological age row: no MotionAge metrics source available.")

    if not rows:
        raise ValueError("No eligible experiment summaries were found.")

    summary = pd.DataFrame(rows)
    write_csv(OUTPUT_DIR / "all_experiment_auroc_summary.csv", summary)
    write_json(OUTPUT_DIR / "all_experiment_auroc_summary.json", summary.to_dict(orient="records"))

    plot_experiment_family_auroc_bars(
        summary,
        output_path=OUTPUT_DIR / "all_experiment_auroc_comparison.png",
        row_order=ROW_ORDER,
        title="",
        subtitle=None,
    )


def _append_metric_row(
    rows: list[dict[str, object]],
    *,
    accel_metrics: pd.DataFrame,
    label: str,
    family: str,
    metric: str,
    feature_set: str,
    color: str,
    source_path: Path,
) -> None:
    match = accel_metrics.loc[accel_metrics["feature_set"] == feature_set]
    if match.empty:
        logger.info("Skipping %s / %s: feature_set=%s missing in %s", label, metric, feature_set, source_path)
        return
    row = match.iloc[0]
    rows.append(
        {
            "label": label,
            "family": family,
            "metric": metric,
            "auc": float(row["test_auroc"]),
            "ci_lower": float(row["ci_lower"]),
            "ci_upper": float(row["ci_upper"]),
            "color": color,
            "source_path": str(source_path),
        }
    )


def _resolve_latest_analysis_dir(run_root: Path, candidates: tuple[str, ...]) -> Path | None:
    if not run_root.exists():
        return None
    best_path: Path | None = None
    best_mtime = float("-inf")
    for child in run_root.iterdir():
        if not child.is_dir():
            continue
        for relative in candidates:
            analysis_dir = child / relative
            metrics_path = analysis_dir / "secondary_models" / "secondary_metrics.csv"
            if not metrics_path.exists():
                continue
            mtime = metrics_path.stat().st_mtime
            if mtime > best_mtime:
                best_mtime = mtime
                best_path = analysis_dir
    return best_path


def _resolve_chronology_metrics_path(resolved_metrics: dict[str, Path]) -> Path | None:
    for label in CHRONOLOGY_PREFERENCE:
        if label in resolved_metrics:
            return resolved_metrics[label]
    if resolved_metrics:
        return next(iter(resolved_metrics.values()))
    return None


def _bootstrap_raw_stage1_auroc(path: Path, *, n_resamples: int = 1000, seed: int = 42) -> dict[str, float]:
    df = pd.read_csv(path)
    test_df = df[df["split"] == "test"].copy()
    y = test_df["mortstat"].to_numpy(dtype=np.int64)
    p = test_df["participant_probability"].to_numpy(dtype=np.float64)
    auc = float(roc_auc_score(y, p))

    rng = np.random.default_rng(seed)
    idx = np.arange(len(test_df))
    aucs: list[float] = []
    for _ in range(n_resamples):
        sample = rng.choice(idx, size=len(idx), replace=True)
        ys = y[sample]
        if np.unique(ys).size < 2:
            continue
        aucs.append(float(roc_auc_score(ys, p[sample])))
    if not aucs:
        raise ValueError(f"Bootstrap failed to produce valid resamples for {path}.")
    arr = np.asarray(aucs, dtype=np.float64)
    return {
        "auc": auc,
        "ci_lower": float(np.quantile(arr, 0.025)),
        "ci_upper": float(np.quantile(arr, 0.975)),
    }


if __name__ == "__main__":
    main()
