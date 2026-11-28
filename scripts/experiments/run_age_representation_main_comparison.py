"""Build the main cross-run age-representation AUROC comparison figure."""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.analysis.motionage.artifacts import write_csv, write_json  # noqa: E402
from src.visualization.motionage import plot_cross_run_representation_auroc  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT_DIR = REPO_ROOT / "experiments" / "age_representation_comparison_60m" / "main_latefusion"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MainComparisonSpec:
    label: str
    feature_set: str
    color: str
    group: str
    run_root: Path
    analysis_candidates: tuple[str, ...]


RUN_SPECS = [
    MainComparisonSpec(
        label="Chronological age",
        feature_set="chronological_age_baseline",
        color="#BDB8B2",
        group="baseline",
        run_root=REPO_ROOT / "experiments" / "gru_mortstat_60m" / "scratch_tuning",
        analysis_candidates=("winner_refit_trainval/motionage_no_clamp",),
    ),
    MainComparisonSpec(
        label="GRU (Fitbit only)",
        feature_set="motionage_accel",
        color="#63B7C6",
        group="gru_fitbit_only",
        run_root=REPO_ROOT / "experiments" / "gru_mortstat_60m" / "scratch_tuning",
        analysis_candidates=("winner_refit_trainval/motionage_no_clamp",),
    ),
    MainComparisonSpec(
        label="Transformer (Fitbit only)",
        feature_set="motionage_accel",
        color="#2A9D8F",
        group="transformer_fitbit_only",
        run_root=REPO_ROOT / "experiments" / "transformer_mortstat_60m" / "scratch_tuning",
        analysis_candidates=("winner_refit_trainval/motionage_no_clamp",),
    ),
    MainComparisonSpec(
        label="GRU (Fitbit + age)",
        feature_set="motionage_accel",
        color="#6F9FD8",
        group="gru_fitbit_age_late",
        run_root=REPO_ROOT / "experiments" / "gru_mortstat_covariates_60m" / "core_v1" / "age_only_latefusion_scratch",
        analysis_candidates=("winner_refit_trainval/motionage_no_clamp",),
    ),
    MainComparisonSpec(
        label="Transformer (Fitbit + age)",
        feature_set="motionage_accel",
        color="#3FA7A3",
        group="transformer_fitbit_age_late",
        run_root=REPO_ROOT / "experiments" / "transformer_mortstat_covariates_60m" / "core_v1" / "age_only_latefusion_scratch",
        analysis_candidates=("winner_refit_trainval/motionage_no_clamp",),
    ),
    MainComparisonSpec(
        label="GRU (Fitbit + age + L1)",
        feature_set="motionage_accel",
        color="#A38AD6",
        group="gru_fitbit_l1_late",
        run_root=REPO_ROOT / "experiments" / "gru_mortstat_covariates_60m" / "core_v1" / "level1_latefusion_scratch",
        analysis_candidates=("winner_refit_trainval/motionage_no_clamp",),
    ),
    MainComparisonSpec(
        label="Transformer (Fitbit + age + L1)",
        feature_set="motionage_accel",
        color="#7B6FD6",
        group="transformer_fitbit_l1_late",
        run_root=REPO_ROOT / "experiments" / "transformer_mortstat_covariates_60m" / "core_v1" / "level1_latefusion_scratch",
        analysis_candidates=("winner_refit_trainval/motionage_no_clamp",),
    ),
    MainComparisonSpec(
        label="Baseline (Age + L1)",
        feature_set="covariateage_accel",
        color="#E3A36E",
        group="baseline_age_l1",
        run_root=REPO_ROOT / "experiments" / "mortstat_covariate_baselines" / "core_v1" / "age_plus_l1",
        analysis_candidates=("covariateage_no_clamp_gru_cohort", "covariateage_no_clamp"),
    ),
]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for spec in RUN_SPECS:
        analysis_dir = _resolve_latest_analysis_dir(spec.run_root, spec.analysis_candidates)
        if analysis_dir is None:
            logger.info("Skipping %s: no analysis dir under %s", spec.label, spec.run_root)
            continue
        metrics_path = analysis_dir / "secondary_models" / "secondary_metrics.csv"
        if not metrics_path.exists():
            logger.info("Skipping %s: missing metrics at %s", spec.label, metrics_path)
            continue

        metrics = pd.read_csv(metrics_path)
        match = metrics.loc[metrics["feature_set"] == spec.feature_set]
        if match.empty:
            logger.info(
                "Skipping %s: feature_set=%s missing in %s",
                spec.label,
                spec.feature_set,
                metrics_path,
            )
            continue
        row = match.iloc[0]
        rows.append(
            {
                "group": spec.group,
                "label": spec.label,
                "feature_set": spec.feature_set,
                "metrics_path": str(metrics_path),
                "test_auroc": float(row["test_auroc"]),
                "ci_lower": float(row["ci_lower"]),
                "ci_upper": float(row["ci_upper"]),
                "color": spec.color,
            }
        )

    if not rows:
        raise ValueError("No eligible age-representation summaries were found.")

    summary = pd.DataFrame(rows)
    summary = summary.sort_values(
        by=["test_auroc", "label"],
        ascending=[True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    write_csv(OUTPUT_DIR / "age_representation_auroc_summary.csv", summary)
    write_json(OUTPUT_DIR / "age_representation_auroc_summary.json", summary.to_dict(orient="records"))

    plot_cross_run_representation_auroc(
        summary,
        output_path=OUTPUT_DIR / "age_representation_auroc_comparison.png",
        title="Age-representation AUROC comparison",
        subtitle="Late-fusion rows are auto-discovered; Transformer rows appear when MotionAge artifacts exist.",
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


if __name__ == "__main__":
    main()
