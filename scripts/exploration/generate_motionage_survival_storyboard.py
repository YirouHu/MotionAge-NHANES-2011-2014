"""Generate Kaplan-Meier survival figures for MotionAgeAccel strata."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.exploration.generate_motionage_accel_storyboard import (  # noqa: E402
    ACCEL_STRATUM_COLORS,
    ACCEL_STRATUM_DISPLAY,
    ACCEL_STRATUM_ORDER,
    AGE_BAND_LABELS,
    DEFAULT_FOLD_ROOT,
    WEEKLY_MEAN_LEGEND_TITLE,
    age_band_slug,
    prepare_storyboard_cohort,
)

DEFAULT_MORTALITY_CSV = (
    PROJECT_ROOT / "data/processed/nhanes_mortality_covariates/nhanes_mortality_covariates_all_features.csv"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts/motionage_survival_storyboard"
MAX_FOLLOWUP_MONTHS = 60.0
SURVIVAL_CHECKPOINTS = [12, 24, 36, 48, 60]
XTICKS = [0, 12, 24, 36, 48, 60]
TOP_PADDING_FRACTION = 0.03


def assemble_survival_cohort(
    fold_root: Path,
    mortality_csv: Path,
    *,
    max_followup_months: float = MAX_FOLLOWUP_MONTHS,
) -> pd.DataFrame:
    """Merge one fold's MotionAge table with raw mortality follow-up fields."""
    cohort = prepare_storyboard_cohort(fold_root)
    mortality = (
        pd.read_csv(mortality_csv, usecols=["SEQN", "mortstat", "permth_int"])
        .drop_duplicates(subset=["SEQN"])
        .copy()
    )
    frame = cohort.merge(mortality, on="SEQN", how="inner", suffixes=("_fold", "_raw"))
    raw_event = pd.to_numeric(frame["mortstat_raw"], errors="coerce")
    raw_time_months = pd.to_numeric(frame["permth_int"], errors="coerce")
    frame["event"] = raw_event.astype("Int64")
    frame["time_months"] = raw_time_months
    frame = frame.dropna(subset=["event", "time_months"]).copy()
    frame = frame[frame["time_months"] > 0].copy()
    frame["event"] = (
        (frame["event"].astype("int64") == 1) & (frame["time_months"] <= float(max_followup_months))
    ).astype("int64")
    frame["time_months"] = np.minimum(frame["time_months"], float(max_followup_months))
    frame["age_band"] = pd.Categorical(frame["age_band"], categories=AGE_BAND_LABELS, ordered=True)
    frame["accel_stratum"] = pd.Categorical(
        frame["accel_stratum"], categories=ACCEL_STRATUM_ORDER, ordered=True
    )
    return frame.reset_index(drop=True)


def compute_kaplan_meier_curve(
    durations: pd.Series | np.ndarray,
    events: pd.Series | np.ndarray,
) -> pd.DataFrame:
    """Compute a Kaplan-Meier step curve without external dependencies."""
    time_arr = np.asarray(durations, dtype=float)
    event_arr = np.asarray(events, dtype=bool)
    valid_mask = np.isfinite(time_arr)
    time_arr = time_arr[valid_mask]
    event_arr = event_arr[valid_mask]
    if time_arr.size == 0:
        return pd.DataFrame(
            {
                "time_months": [0.0],
                "survival_probability": [1.0],
                "n_risk": [0],
                "n_events": [0],
                "n_censored": [0],
            }
        )

    survival = 1.0
    rows: list[dict[str, float | int]] = [
        {
            "time_months": 0.0,
            "survival_probability": 1.0,
            "n_risk": int(time_arr.size),
            "n_events": 0,
            "n_censored": 0,
        }
    ]
    event_times = np.sort(np.unique(time_arr[event_arr]))
    for time_month in event_times:
        n_risk = int(np.sum(time_arr >= time_month))
        n_events = int(np.sum((time_arr == time_month) & event_arr))
        n_censored = int(np.sum((time_arr == time_month) & (~event_arr)))
        if n_risk > 0:
            survival *= 1.0 - (n_events / n_risk)
        rows.append(
            {
                "time_months": float(time_month),
                "survival_probability": float(survival),
                "n_risk": n_risk,
                "n_events": n_events,
                "n_censored": n_censored,
            }
        )
    max_duration = float(np.max(time_arr))
    if float(rows[-1]["time_months"]) < max_duration:
        rows.append(
            {
                "time_months": max_duration,
                "survival_probability": float(survival),
                "n_risk": int(np.sum(time_arr >= max_duration)),
                "n_events": 0,
                "n_censored": int(np.sum((time_arr == max_duration) & (~event_arr))),
            }
        )
    return pd.DataFrame(rows)


def survival_at_month(curve: pd.DataFrame, month: float) -> float:
    """Return Kaplan-Meier survival evaluated immediately after `month`."""
    eligible = curve[curve["time_months"] <= float(month)]
    if eligible.empty:
        return 1.0
    return float(eligible["survival_probability"].iloc[-1])


def summarize_survival_groups(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize participant counts and survival checkpoints for each group."""
    rows: list[dict[str, object]] = []
    stratified = frame[frame["accel_stratum"].notna()].copy()
    for age_band in ["Overall", *AGE_BAND_LABELS]:
        source = stratified if age_band == "Overall" else stratified[stratified["age_band"].astype(str) == age_band]
        for stratum in ACCEL_STRATUM_ORDER:
            sub = source[source["accel_stratum"].astype(str) == stratum].copy()
            if sub.empty:
                continue
            curve = compute_kaplan_meier_curve(sub["time_months"], sub["event"])
            row: dict[str, object] = {
                "age_band": age_band,
                "accel_stratum": stratum,
                "display_label": ACCEL_STRATUM_DISPLAY[stratum],
                "administrative_censoring_months": MAX_FOLLOWUP_MONTHS,
                "n_participants": int(len(sub)),
                "n_events": int(sub["event"].sum()),
                "mean_followup_months": float(sub["time_months"].mean()),
                "median_followup_months": float(sub["time_months"].median()),
                "final_survival_probability": float(curve["survival_probability"].iloc[-1]),
            }
            for month in SURVIVAL_CHECKPOINTS:
                row[f"survival_{month}m"] = survival_at_month(curve, month)
            rows.append(row)
    return pd.DataFrame(rows)


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{stem}.png"
    pdf_path = output_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    return [png_path, pdf_path]


def compute_group_curves(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build one Kaplan-Meier curve per display group."""
    curves: dict[str, pd.DataFrame] = {}
    for stratum in ACCEL_STRATUM_ORDER:
        sub = frame[frame["accel_stratum"].astype(str) == stratum]
        if sub.empty:
            continue
        curves[stratum] = compute_kaplan_meier_curve(sub["time_months"], sub["event"])
    return curves


def _round_down_to_step(value: float, step: float) -> float:
    return float(np.floor(value / step) * step)


def _survival_ylim(curves: dict[str, pd.DataFrame], *, lower_floor: float = 0.5) -> tuple[float, float]:
    if not curves:
        return (lower_floor, 1.0)
    min_survival = min(float(curve["survival_probability"].min()) for curve in curves.values())
    bottom = max(lower_floor, _round_down_to_step(min_survival, 0.05))
    if bottom >= 0.95:
        bottom = 0.9
    return (bottom, 1.0)


def _age_band_y_limits(age_band: str, curves: dict[str, pd.DataFrame]) -> tuple[float, float]:
    if age_band == "18-29":
        return (0.99, 1.0)
    if age_band == "30-44":
        return (0.96, 1.0)
    return _survival_ylim(curves, lower_floor=0.5)


def _max_followup_months(frame: pd.DataFrame) -> float:
    max_month = float(frame["time_months"].max())
    return max(max_month, float(XTICKS[-1]))


def _style_survival_axis(
    ax: plt.Axes,
    *,
    y_limits: tuple[float, float],
    max_followup_months: float,
) -> None:
    ax.set_xlim(0.0, max_followup_months)
    ax.set_xticks(XTICKS)
    span = y_limits[1] - y_limits[0]
    if y_limits[1] >= 1.0:
        top_padding = span * TOP_PADDING_FRACTION
    else:
        top_padding = 0.0
    ax.set_ylim(y_limits[0], y_limits[1] + top_padding)
    if span <= 0.03:
        step = 0.005
    elif span <= 0.06:
        step = 0.01
    elif span <= 0.12:
        step = 0.02
    else:
        step = 0.1
    tick_upper = min(y_limits[1], 1.0)
    yticks = np.arange(y_limits[0], tick_upper + (step * 0.5), step)
    ax.set_yticks(np.round(yticks, 2))
    ax.grid(axis="y", color="#E3E3E3", linestyle="--", linewidth=0.8)
    ax.grid(axis="x", color="#F0F0F0", linestyle=":", linewidth=0.6)
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)


def _draw_survival_curves(ax: plt.Axes, curves: dict[str, pd.DataFrame]) -> None:
    for stratum in ACCEL_STRATUM_ORDER:
        curve = curves.get(stratum)
        if curve is None or curve.empty:
            continue
        ax.step(
            curve["time_months"],
            curve["survival_probability"],
            where="post",
            color=ACCEL_STRATUM_COLORS[stratum],
            linewidth=2.0,
            label=ACCEL_STRATUM_DISPLAY[stratum],
        )


def plot_overall_survival(frame: pd.DataFrame, *, output_dir: Path) -> list[Path]:
    stratified = frame[frame["accel_stratum"].notna()].copy()
    curves = compute_group_curves(stratified)
    fig, ax = plt.subplots(figsize=(6.4, 4.1))
    _draw_survival_curves(ax, curves)
    _style_survival_axis(
        ax,
        y_limits=_survival_ylim(curves, lower_floor=0.5),
        max_followup_months=_max_followup_months(stratified),
    )
    ax.set_xlabel("Follow-up (months)")
    ax.set_ylabel("Survival Probability")
    ax.legend(
        title=WEEKLY_MEAN_LEGEND_TITLE,
        frameon=False,
        loc="lower left",
        handlelength=2.0,
    )
    return save_figure(fig, output_dir, "overall_survival_by_motionage_group")


def plot_age_band_survival_figure(
    frame: pd.DataFrame,
    *,
    age_band: str,
) -> tuple[plt.Figure, plt.Axes]:
    band = frame[
        frame["accel_stratum"].notna() & (frame["age_band"].astype(str) == age_band)
    ].copy()
    curves = compute_group_curves(band)
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    _draw_survival_curves(ax, curves)
    _style_survival_axis(
        ax,
        y_limits=_age_band_y_limits(age_band, curves),
        max_followup_months=_max_followup_months(frame),
    )
    ax.set_xlabel("Follow-up (months)")
    ax.set_ylabel("Survival Probability")
    ax.text(
        0.02,
        0.03,
        age_band,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(
        title=WEEKLY_MEAN_LEGEND_TITLE,
        frameon=False,
        loc="upper right",
        handlelength=2.0,
    )
    return fig, ax


def plot_age_band_survival(frame: pd.DataFrame, *, output_dir: Path) -> list[Path]:
    saved: list[Path] = []
    for age_band in AGE_BAND_LABELS:
        fig, _ = plot_age_band_survival_figure(frame, age_band=age_band)
        saved.extend(save_figure(fig, output_dir, f"survival_by_motionage_group_{age_band_slug(age_band)}"))
    return saved


def plot_age_band_survival_grid(frame: pd.DataFrame, *, output_dir: Path) -> list[Path]:
    stratified = frame[frame["accel_stratum"].notna()].copy()
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.2), sharex=True, sharey=False)
    axes_list = list(axes.flatten())
    max_followup_months = _max_followup_months(stratified)
    for idx, age_band in enumerate(AGE_BAND_LABELS):
        ax = axes_list[idx]
        band = stratified[stratified["age_band"].astype(str) == age_band].copy()
        curves = compute_group_curves(band)
        _draw_survival_curves(ax, curves)
        _style_survival_axis(
            ax,
            y_limits=_age_band_y_limits(age_band, curves),
            max_followup_months=max_followup_months,
        )
        ax.text(
            0.02,
            0.03,
            age_band,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
        if idx >= 2:
            ax.set_xlabel("Follow-up (months)")
        else:
            ax.set_xlabel("")
        if idx % 2 == 0:
            ax.set_ylabel("Survival Probability")
        else:
            ax.set_ylabel("")

    handles, labels = axes_list[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles=handles,
            labels=labels,
            title=WEEKLY_MEAN_LEGEND_TITLE,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.01),
            frameon=False,
            ncol=3,
            columnspacing=1.3,
            handlelength=2.0,
        )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    return save_figure(fig, output_dir, "survival_by_motionage_group_grid")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate MotionAge Kaplan-Meier survival figures from one chosen fold."
    )
    parser.add_argument(
        "--fold-root",
        type=Path,
        default=DEFAULT_FOLD_ROOT,
        help="Path to the fold root containing mapping/participant_motionage.csv.",
    )
    parser.add_argument(
        "--mortality-csv",
        type=Path,
        default=DEFAULT_MORTALITY_CSV,
        help="Participant-level mortality table with SEQN, mortstat, and permth_int.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where the survival figures and summaries will be written.",
    )
    parser.add_argument(
        "--max-followup-months",
        type=float,
        default=MAX_FOLLOWUP_MONTHS,
        help="Administrative censoring horizon in months for plotting and summaries.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(argv)

    frame = assemble_survival_cohort(
        args.fold_root,
        args.mortality_csv,
        max_followup_months=args.max_followup_months,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = summarize_survival_groups(frame)
    summary_path = output_dir / "survival_group_summary.csv"
    summary.to_csv(summary_path, index=False)

    saved: list[Path] = [summary_path]
    saved.extend(plot_overall_survival(frame, output_dir=output_dir))
    saved.extend(plot_age_band_survival(frame, output_dir=output_dir))
    saved.extend(plot_age_band_survival_grid(frame, output_dir=output_dir))

    for path in saved:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
