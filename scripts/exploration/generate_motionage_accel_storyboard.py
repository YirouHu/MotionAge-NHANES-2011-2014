"""Generate exploratory MotionAgeAccel storyboard figures from one fold."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.visualization.plots import _build_week_ticks


DEFAULT_FOLD_ROOT = (
    PROJECT_ROOT
    / "experiments/mortality_cv_60m/mortality_cv_primary_60m/gru_level1_latefusion"
    / "fold_0/motionage_no_clamp"
)
DEFAULT_FITBIT_PARQUET = (
    PROJECT_ROOT
    / "data/processed/cleaned_cal_no/wear_time_len90_tol2_stim100_surr30/"
    / "downsampled_5min_thresh0.2/fitbit_downsampled.parquet"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts/motionage_accel_storyboard"

AGE_BAND_BINS = [18, 30, 45, 65, float("inf")]
AGE_BAND_LABELS = ["18-29", "30-44", "45-64", "65+"]
ACCEL_STRATUM_ORDER = ["low accel", "mid accel", "high accel"]
ACCEL_STRATUM_COLORS = {
    "low accel": "#0072B2",
    "mid accel": "#7A7A7A",
    "high accel": "#D55E00",
}
ACCEL_STRATUM_DISPLAY = {
    "low accel": "Younger",
    "mid accel": "Age-matched",
    "high accel": "Older",
}
WEEKLY_MEAN_LEGEND_TITLE = "MotionAge relative to chronological age"
WEEK_START_DAY = 2
TICK_INTERVAL_HOURS = 24


def age_band_slug(age_band: str) -> str:
    """Return a stable filename slug for an age-band label."""
    return age_band.replace("+", "_plus").replace("-", "_")


def prepare_storyboard_cohort(fold_root: Path) -> pd.DataFrame:
    """Load one fold's fitted MotionAge table and assign display bands."""
    participant_path = Path(fold_root) / "mapping" / "participant_motionage.csv"
    cohort = pd.read_csv(participant_path)
    cohort = cohort.drop_duplicates("SEQN").copy()
    cohort["RIDAGEYR"] = pd.to_numeric(cohort["RIDAGEYR"], errors="coerce")
    cohort["MotionAge"] = pd.to_numeric(cohort["MotionAge"], errors="coerce")
    cohort["MotionAgeAccel"] = pd.to_numeric(cohort["MotionAgeAccel"], errors="coerce")
    cohort["age_band"] = pd.cut(
        cohort["RIDAGEYR"],
        bins=AGE_BAND_BINS,
        labels=AGE_BAND_LABELS,
        right=False,
    )
    cohort = cohort[cohort["age_band"].notna() & cohort["MotionAgeAccel"].notna()].copy()
    cohort["accel_stratum"] = _assign_within_band_accel_strata(cohort)
    return cohort.reset_index(drop=True)


def _assign_within_band_accel_strata(cohort: pd.DataFrame) -> pd.Categorical:
    labels = pd.Series(pd.NA, index=cohort.index, dtype="object")
    for _, band_df in cohort.groupby("age_band", observed=True):
        accel = band_df["MotionAgeAccel"].astype(float)
        q20, q40, q60, q80 = accel.quantile([0.2, 0.4, 0.6, 0.8]).tolist()
        labels.loc[band_df.index[accel <= q20]] = "low accel"
        labels.loc[band_df.index[(accel >= q40) & (accel <= q60)]] = "mid accel"
        labels.loc[band_df.index[accel >= q80]] = "high accel"
    return pd.Categorical(labels, categories=ACCEL_STRATUM_ORDER, ordered=True)


def select_matched_exemplars(
    cohort: pd.DataFrame,
    fitbit: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Choose one representative low-vs-high acceleration pair per age band."""
    if fitbit is None:
        return _select_matched_exemplars_from_cohort(cohort)

    candidate_scores = _score_representative_candidates(cohort, fitbit)
    rows: list[dict[str, object]] = []
    for age_band in AGE_BAND_LABELS:
        band_df = candidate_scores[candidate_scores["age_band"].astype(str) == age_band].copy()
        low_df = (
            band_df[band_df["accel_stratum"].astype(str) == "low accel"]
            .sort_values(["representative_score", "SEQN"])
            .copy()
        )
        high_df = (
            band_df[band_df["accel_stratum"].astype(str) == "high accel"]
            .sort_values(["representative_score", "SEQN"])
            .copy()
        )
        if low_df.empty or high_df.empty:
            continue

        best_low = None
        best_high = None
        best_key: tuple[float, float, float, float, int, int] | None = None
        low_pool = low_df.head(min(25, len(low_df)))
        high_pool = high_df.head(min(25, len(high_df)))
        for _, low_row in low_pool.iterrows():
            for _, high_row in high_pool.iterrows():
                key = (
                    0.0 if int(low_row["RIAGENDR"]) == int(high_row["RIAGENDR"]) else 1.0,
                    abs(float(low_row["RIDAGEYR"]) - float(high_row["RIDAGEYR"])),
                    float(low_row["representative_score"]) + float(high_row["representative_score"]),
                    -(float(high_row["MotionAgeAccel"]) - float(low_row["MotionAgeAccel"])),
                    int(low_row["SEQN"]),
                    int(high_row["SEQN"]),
                )
                if best_key is None or key < best_key:
                    best_key = key
                    best_low = low_row
                    best_high = high_row

        if best_low is None or best_high is None:
            continue
        rows.extend(
            [
                {**best_low.to_dict(), "example_role": "low accel", "match_rank": 0},
                {**best_high.to_dict(), "example_role": "high accel", "match_rank": 0},
            ]
        )
    return pd.DataFrame(rows)


def _select_matched_exemplars_from_cohort(cohort: pd.DataFrame) -> pd.DataFrame:
    """Fallback cohort-only exemplar pairing when Fitbit profiles are unavailable."""
    rows: list[dict[str, object]] = []
    for age_band in AGE_BAND_LABELS:
        band_df = cohort[cohort["age_band"].astype(str) == age_band].copy()
        low_df = band_df[band_df["accel_stratum"].astype(str) == "low accel"].copy()
        high_df = band_df[band_df["accel_stratum"].astype(str) == "high accel"].copy()
        if low_df.empty or high_df.empty:
            continue

        best_low = None
        best_high = None
        best_key: tuple[float, float, float, int, int] | None = None
        for _, low_row in low_df.iterrows():
            for _, high_row in high_df.iterrows():
                key = (
                    0.0 if int(low_row["RIAGENDR"]) == int(high_row["RIAGENDR"]) else 1.0,
                    abs(float(low_row["RIDAGEYR"]) - float(high_row["RIDAGEYR"])),
                    -(float(high_row["MotionAgeAccel"]) - float(low_row["MotionAgeAccel"])),
                    int(low_row["SEQN"]),
                    int(high_row["SEQN"]),
                )
                if best_key is None or key < best_key:
                    best_key = key
                    best_low = low_row
                    best_high = high_row

        if best_low is None or best_high is None:
            continue
        rows.extend(
            [
                {**best_low.to_dict(), "example_role": "low accel", "match_rank": 0},
                {**best_high.to_dict(), "example_role": "high accel", "match_rank": 0},
            ]
        )
    return pd.DataFrame(rows)


def _score_representative_candidates(cohort: pd.DataFrame, fitbit: pd.DataFrame) -> pd.DataFrame:
    """Score candidate exemplars by how representative their activity profile is."""
    base = fitbit.copy()
    merge_columns = ["SEQN"] + [
        column
        for column in ("RIDAGEYR", "RIAGENDR", "MotionAge", "MotionAgeAccel", "age_band", "accel_stratum")
        if column not in base.columns
    ]
    if len(merge_columns) > 1:
        base = base.merge(cohort[merge_columns], on="SEQN", how="left")

    group_mean = (
        base.groupby(["age_band", "accel_stratum", "hour_index"], observed=True)["intensity_mean"]
        .mean()
        .rename("group_mean")
        .reset_index()
    )
    scored = base.merge(group_mean, on=["age_band", "accel_stratum", "hour_index"], how="left")
    scored["sq_err"] = (scored["intensity_mean"] - scored["group_mean"]) ** 2

    candidate = (
        scored.groupby(
            ["SEQN", "age_band", "accel_stratum", "RIDAGEYR", "RIAGENDR", "MotionAge", "MotionAgeAccel"],
            observed=True,
        )
        .agg(
            mean_intensity=("intensity_mean", "mean"),
            amplitude=("intensity_mean", lambda s: float(s.max() - s.min())),
            active_hours=("hour_index", "nunique"),
            mean_sq_err=("sq_err", "mean"),
        )
        .reset_index()
    )
    candidate["curve_rmse"] = np.sqrt(candidate.pop("mean_sq_err"))

    frames: list[pd.DataFrame] = []
    for _, group in candidate.groupby(["age_band", "accel_stratum"], observed=True):
        group = group.copy()
        group["accel_gap"] = (group["MotionAgeAccel"] - group["MotionAgeAccel"].median()).abs()
        group["mean_gap"] = (group["mean_intensity"] - group["mean_intensity"].median()).abs()
        group["amplitude_gap"] = (group["amplitude"] - group["amplitude"].median()).abs()
        group["active_hours_gap"] = (group["active_hours"] - group["active_hours"].median()).abs()
        score_columns = [
            "curve_rmse",
            "accel_gap",
            "mean_gap",
            "amplitude_gap",
            "active_hours_gap",
        ]
        representative_score = pd.Series(0.0, index=group.index, dtype=float)
        for column in score_columns:
            representative_score = representative_score + group[column].rank(method="average", pct=True)
        group["representative_score"] = representative_score
        frames.append(group)

    return pd.concat(frames, ignore_index=True)


def load_masked_fitbit_timeseries(
    fitbit_parquet: Path,
    cohort: pd.DataFrame,
) -> pd.DataFrame:
    """Load wear-masked Fitbit rows for the cohort and derive hour_index."""
    fitbit = pd.read_parquet(
        fitbit_parquet,
        columns=["SEQN", "PAXDAY", "PAXHOUR", "attention_flag", "intensity_mean"],
    )
    keep_columns = [
        "SEQN",
        "RIDAGEYR",
        "RIAGENDR",
        "MotionAge",
        "MotionAgeAccel",
        "age_band",
        "accel_stratum",
    ]
    merged = fitbit.merge(cohort[keep_columns], on="SEQN", how="inner")
    merged = merged[merged["attention_flag"] == 1].copy()
    merged["hour_index"] = ((merged["PAXDAY"] - WEEK_START_DAY) % 7) * 24 + merged["PAXHOUR"]
    return merged


def summarize_storyboard_counts(cohort: pd.DataFrame) -> pd.DataFrame:
    """Summarize cohort counts per age band and acceleration stratum."""
    rows: list[dict[str, object]] = []
    for age_band in AGE_BAND_LABELS:
        band = cohort[cohort["age_band"].astype(str) == age_band]
        if band.empty:
            continue
        rows.append(
            {
                "age_band": age_band,
                "n_participants": int(len(band)),
                "low_accel_n": int((band["accel_stratum"].astype(str) == "low accel").sum()),
                "mid_accel_n": int((band["accel_stratum"].astype(str) == "mid accel").sum()),
                "high_accel_n": int((band["accel_stratum"].astype(str) == "high accel").sum()),
                "chronological_age_mean": float(band["RIDAGEYR"].mean()),
                "motionage_accel_mean": float(band["MotionAgeAccel"].mean()),
            }
        )
    return pd.DataFrame(rows)


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{stem}.png"
    pdf_path = output_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    return [png_path, pdf_path]


def plot_accel_distribution(cohort: pd.DataFrame, *, output_dir: Path) -> list[Path]:
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    distributions = [
        cohort.loc[cohort["age_band"].astype(str) == age_band, "MotionAgeAccel"].to_numpy(dtype=float)
        for age_band in AGE_BAND_LABELS
    ]
    box = ax.boxplot(distributions, patch_artist=True, widths=0.55, showfliers=False)
    box_colors = ["#A6CEE3", "#B2DF8A", "#FDBF6F", "#CAB2D6"]
    for patch, color in zip(box["boxes"], box_colors):
        patch.set(facecolor=color, edgecolor=color, alpha=0.65)
    for median in box["medians"]:
        median.set(color="#404040", linewidth=1.4)

    rng = np.random.default_rng(42)
    for idx, age_band in enumerate(AGE_BAND_LABELS, start=1):
        values = cohort.loc[cohort["age_band"].astype(str) == age_band, "MotionAgeAccel"].to_numpy(dtype=float)
        if values.size == 0:
            continue
        jitter = rng.normal(loc=0.0, scale=0.035, size=values.size)
        ax.scatter(
            np.full(values.size, idx) + jitter,
            values,
            s=16,
            color="#505050",
            alpha=0.45,
            linewidths=0.0,
        )
        ax.text(idx, values.max() + 1.2, f"n={values.size}", ha="center", va="bottom", fontsize=8)

    ax.axhline(0.0, color="#A0A0A0", linestyle=":", linewidth=1.0)
    ax.set_xticks(range(1, len(AGE_BAND_LABELS) + 1))
    ax.set_xticklabels(AGE_BAND_LABELS)
    ax.set_xlabel("Chronological Age Band")
    ax.set_ylabel("MotionAgeAccel (years)")
    ax.set_title("MotionAgeAccel distribution by age band")
    ax.grid(axis="y", color="#E3E3E3", linestyle="--", linewidth=0.8)
    return save_figure(fig, output_dir, "accel_distribution_by_age_band")


def plot_weekly_mean_by_band(
    fitbit: pd.DataFrame,
    *,
    output_dir: Path,
) -> list[Path]:
    saved: list[Path] = []
    for age_band in AGE_BAND_LABELS:
        band = fitbit[
            (fitbit["age_band"].astype(str) == age_band)
            & (fitbit["accel_stratum"].astype(str).isin(ACCEL_STRATUM_ORDER))
        ].copy()
        if band.empty:
            continue
        fig, _ = plot_weekly_mean_band_figure(band, age_band=age_band)
        stem = f"weekly_mean_by_accel_strata_{age_band_slug(age_band)}"
        saved.extend(save_figure(fig, output_dir, stem))
    fig, _ = plot_weekly_mean_grid_figure(fitbit)
    saved.extend(save_figure(fig, output_dir, "weekly_mean_by_accel_strata_grid"))
    return saved


def plot_weekly_mean_band_figure(
    band: pd.DataFrame,
    *,
    age_band: str,
) -> tuple[plt.Figure, plt.Axes]:
    """Create one paper-style weekly mean figure for a single age band."""
    tick_positions, tick_labels = _build_week_ticks(
        week_start_day=WEEK_START_DAY,
        tick_interval_hours=TICK_INTERVAL_HOURS,
    )
    summary = (
        band.groupby(["accel_stratum", "hour_index"], observed=True)["intensity_mean"]
        .mean()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(6.75, 3.0))
    _draw_weekly_mean_axis(ax, summary=summary, age_band=age_band, tick_positions=tick_positions, tick_labels=tick_labels)
    ax.set_xlabel("Time of Week")
    ax.set_ylabel("Mean Intensity")
    legend_handles = [
        Line2D([0], [0], color=ACCEL_STRATUM_COLORS[stratum], linewidth=1.9, label=ACCEL_STRATUM_DISPLAY[stratum])
        for stratum in ACCEL_STRATUM_ORDER
    ]
    ax.legend(
        handles=legend_handles,
        labels=[ACCEL_STRATUM_DISPLAY[stratum] for stratum in ACCEL_STRATUM_ORDER],
        title=WEEKLY_MEAN_LEGEND_TITLE,
        frameon=False,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        borderaxespad=0.0,
        columnspacing=1.3,
        handlelength=2.0,
    )
    return fig, ax


def plot_weekly_mean_grid_figure(fitbit: pd.DataFrame) -> tuple[plt.Figure, list[plt.Axes]]:
    """Create a 2x2 weekly mean grid with one shared legend."""
    tick_positions, tick_labels = _build_week_ticks(
        week_start_day=WEEK_START_DAY,
        tick_interval_hours=TICK_INTERVAL_HOURS,
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.0), sharex=True, sharey=True)
    axes_list = list(axes.flatten())
    for idx, age_band in enumerate(AGE_BAND_LABELS):
        ax = axes_list[idx]
        band = fitbit[
            (fitbit["age_band"].astype(str) == age_band)
            & (fitbit["accel_stratum"].astype(str).isin(ACCEL_STRATUM_ORDER))
        ].copy()
        summary = (
            band.groupby(["accel_stratum", "hour_index"], observed=True)["intensity_mean"]
            .mean()
            .reset_index()
        )
        _draw_weekly_mean_axis(ax, summary=summary, age_band=age_band, tick_positions=tick_positions, tick_labels=tick_labels)
        if idx >= 2:
            ax.set_xlabel("Time of Week")
        else:
            ax.set_xlabel("")
        if idx % 2 == 0:
            ax.set_ylabel("Mean Intensity")
        else:
            ax.set_ylabel("")

    legend_handles = [
        Line2D([0], [0], color=ACCEL_STRATUM_COLORS[stratum], linewidth=1.9, label=ACCEL_STRATUM_DISPLAY[stratum])
        for stratum in ACCEL_STRATUM_ORDER
    ]
    fig.legend(
        handles=legend_handles,
        labels=[ACCEL_STRATUM_DISPLAY[stratum] for stratum in ACCEL_STRATUM_ORDER],
        title=WEEKLY_MEAN_LEGEND_TITLE,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.995),
        columnspacing=1.4,
        handlelength=2.0,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    return fig, axes_list


def _draw_weekly_mean_axis(
    ax: plt.Axes,
    *,
    summary: pd.DataFrame,
    age_band: str,
    tick_positions: list[int],
    tick_labels: list[str],
) -> None:
    """Draw one weekly mean axis without adding a legend."""
    for stratum in ACCEL_STRATUM_ORDER:
        group = summary[summary["accel_stratum"].astype(str) == stratum].sort_values("hour_index")
        if group.empty:
            continue
        ax.plot(
            group["hour_index"],
            group["intensity_mean"],
            color=ACCEL_STRATUM_COLORS[stratum],
            linewidth=1.9,
        )
    ax.set_xlim(0, 168)
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, rotation=0, fontsize=7)
    ax.set_title("")
    ax.grid(axis="y", color="#E5E5E5", linestyle="--", linewidth=0.8)
    ax.text(
        0.02,
        0.97,
        age_band,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        fontweight="semibold",
    )


def _matched_exemplar_y_limits(summaries: list[pd.DataFrame]) -> tuple[float, float]:
    values = [
        summary["intensity_mean"].to_numpy(dtype=float)
        for summary in summaries
        if not summary.empty and "intensity_mean" in summary
    ]
    if not values:
        return (0.0, 1.0)
    combined = np.concatenate(values)
    lower = float(np.min(combined))
    upper = float(np.max(combined))
    span = upper - lower
    padding = max(5.0, span * 0.05) if span > 0 else max(5.0, upper * 0.05)
    return (max(0.0, lower - padding), upper + padding)


def plot_matched_exemplars_figure(
    fitbit: pd.DataFrame,
    exemplars: pd.DataFrame,
) -> tuple[plt.Figure, list[plt.Axes]]:
    age_bands = [band for band in AGE_BAND_LABELS if band in set(exemplars["age_band"].astype(str).tolist())]
    fig, axes = plt.subplots(len(age_bands), 1, figsize=(7.2, max(2.5, 2.1 * len(age_bands))), sharex=True)
    if len(age_bands) == 1:
        axes = [axes]
    else:
        axes = list(axes)

    tick_positions, tick_labels = _build_week_ticks(
        week_start_day=WEEK_START_DAY,
        tick_interval_hours=TICK_INTERVAL_HOURS,
    )
    plotted_rows: dict[str, list[tuple[pd.Series, pd.DataFrame]]] = {age_band: [] for age_band in age_bands}
    all_summaries: list[pd.DataFrame] = []
    for age_band in age_bands:
        band_examples = exemplars[exemplars["age_band"].astype(str) == age_band].copy()
        for _, row in band_examples.iterrows():
            participant = fitbit[fitbit["SEQN"] == row["SEQN"]].copy()
            if participant.empty:
                continue
            summary = participant.groupby("hour_index", observed=True)["intensity_mean"].mean().reset_index()
            if summary.empty:
                continue
            plotted_rows[age_band].append((row, summary))
            all_summaries.append(summary)

    common_y_limits = _matched_exemplar_y_limits(all_summaries)
    for ax, age_band in zip(axes, age_bands):
        for row, summary in plotted_rows[age_band]:
            role = str(row["example_role"])
            label = (
                f"{role}: age {int(row['RIDAGEYR'])}, "
                f"MotionAge {float(row['MotionAge']):.1f}, "
                f"Accel {float(row['MotionAgeAccel']):.1f}"
            )
            ax.plot(
                summary["hour_index"],
                summary["intensity_mean"],
                label=label,
                color=ACCEL_STRATUM_COLORS[role],
                linewidth=1.7,
            )
        ax.set_title(f"Matched exemplars, age {age_band}")
        ax.set_ylabel("Mean Intensity")
        ax.set_ylim(*common_y_limits)
        ax.grid(axis="y", color="#E5E5E5", linestyle="--", linewidth=0.8)
        ax.legend(frameon=False, fontsize=7, loc="upper left")

    axes[-1].set_xlim(0, 168)
    axes[-1].set_xticks(tick_positions)
    axes[-1].set_xticklabels(tick_labels, fontsize=7)
    axes[-1].set_xlabel("Time of Week")
    return fig, axes


def plot_matched_exemplars(
    fitbit: pd.DataFrame,
    exemplars: pd.DataFrame,
    *,
    output_dir: Path,
) -> list[Path]:
    fig, _ = plot_matched_exemplars_figure(fitbit, exemplars)
    return save_figure(fig, output_dir, "matched_exemplars")


def generate_motionage_accel_storyboard(
    *,
    fold_root: Path = DEFAULT_FOLD_ROOT,
    fitbit_parquet: Path = DEFAULT_FITBIT_PARQUET,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> list[Path]:
    cohort = prepare_storyboard_cohort(fold_root)
    fitbit = load_masked_fitbit_timeseries(fitbit_parquet, cohort)
    counts = summarize_storyboard_counts(cohort)
    exemplars = select_matched_exemplars(cohort, fitbit)

    saved: list[Path] = []
    saved.extend(plot_accel_distribution(cohort, output_dir=output_dir))
    saved.extend(plot_weekly_mean_by_band(fitbit, output_dir=output_dir))
    saved.extend(plot_matched_exemplars(fitbit, exemplars, output_dir=output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    counts.to_csv(output_dir / "storyboard_counts.csv", index=False)
    exemplars.to_csv(output_dir / "matched_exemplars.csv", index=False)
    return saved + [output_dir / "storyboard_counts.csv", output_dir / "matched_exemplars.csv"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate MotionAgeAccel storyboard figures from one chosen fold."
    )
    parser.add_argument(
        "--fold-root",
        type=Path,
        default=DEFAULT_FOLD_ROOT,
        help="Path to one motionage_no_clamp fold directory.",
    )
    parser.add_argument(
        "--fitbit-parquet",
        type=Path,
        default=DEFAULT_FITBIT_PARQUET,
        help="Path to the wear-mask Fitbit parquet.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where figures and trace CSVs will be written.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    saved = generate_motionage_accel_storyboard(
        fold_root=args.fold_root,
        fitbit_parquet=args.fitbit_parquet,
        output_dir=args.output_dir,
    )
    for path in saved:
        print(f"saved {path}")


if __name__ == "__main__":
    main()
