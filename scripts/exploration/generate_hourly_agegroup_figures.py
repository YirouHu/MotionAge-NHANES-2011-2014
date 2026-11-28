"""Generate hourly age-group figures used in the paper draft.

Usage:
    python scripts/exploration/generate_hourly_agegroup_figures.py
    python scripts/exploration/generate_hourly_agegroup_figures.py \
        --fitbit-parquet data/.../fitbit_downsampled.parquet \
        --age-csv data/raw/NHANES_total.csv \
        --output-dir artifacts/custom_age_group_plots
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.constant import FitBitColumns
from src.visualization.plots import plot_intensity_timeseries_by_hour


DEFAULT_FITBIT_PARQUET = (
    PROJECT_ROOT
    / "data/processed/cleaned_cal_no/wear_time_len90_tol2_stim100_surr30/"
    / "downsampled_5min_thresh0.2/fitbit_downsampled.parquet"
)
DEFAULT_AGE_CSV = PROJECT_ROOT / "data/raw/NHANES_total.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts/custom_age_group_plots"

AGE_BINS = [6, 12, 18, 30, 45, 65, float("inf")]
AGE_LABELS = ["6-11", "12-17", "18-29", "30-44", "45-64", "65+"]
PALETTE = ["#0072B2", "#56B4E9", "#009E73", "#E69F00", "#D55E00", "#CC79A7"]
ATTENTION_FLAG_PERCENT = "attention_flag_percent"


def load_plot_frames(
    fitbit_parquet: Path,
    age_csv: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load merged Fitbit + age data plus the attention-filtered subset."""
    fitbit = pd.read_parquet(
        fitbit_parquet,
        columns=[
            FitBitColumns.ID,
            FitBitColumns.DAY,
            FitBitColumns.HOUR,
            FitBitColumns.ATTENTION_FLAG,
            FitBitColumns.INTENSITY_MEAN,
        ],
    )
    age = pd.read_csv(age_csv, usecols=[FitBitColumns.ID, "RIDAGEYR"]).drop_duplicates(
        FitBitColumns.ID
    )
    fitbit_merged = fitbit.merge(age, on=FitBitColumns.ID, how="inner")
    fitbit_merged_attention = fitbit_merged[
        fitbit_merged[FitBitColumns.ATTENTION_FLAG] == 1
    ]
    return fitbit_merged, fitbit_merged_attention


def add_agegroup_label(ax: plt.Axes, *, x: float, y: float) -> None:
    """Render the inline AgeGroup label to the left of the legend entries."""
    ax.text(
        x,
        y,
        "AgeGroup",
        transform=ax.transAxes,
        fontsize=9,
        ha="left",
        va="top",
    )


def scale_attention_flag_to_percent(data: pd.DataFrame) -> pd.DataFrame:
    """Add a percent-scaled attention flag column for plotting."""
    scaled = data.copy()
    scaled[ATTENTION_FLAG_PERCENT] = scaled[FitBitColumns.ATTENTION_FLAG] * 100.0
    return scaled


def configure_attention_axis(ax: plt.Axes) -> None:
    """Apply paper-specific axis settings for the hourly attention flag plot."""
    ax.set_ylabel("Wearing Coverage (%)")
    ax.set_ylim(24, 110)
    ax.set_yticks([30, 50, 70, 90])


def save_figure(fig: plt.Figure, output_dir: Path, stem: str, dpi: int) -> list[Path]:
    """Save a figure as PNG and PDF."""
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{stem}.png"
    pdf_path = output_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    return [png_path, pdf_path]


def generate_hourly_agegroup_figures(
    *,
    fitbit_parquet: Path = DEFAULT_FITBIT_PARQUET,
    age_csv: Path = DEFAULT_AGE_CSV,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    dpi: int = 300,
) -> list[Path]:
    """Generate the three publication-style hourly figures and return saved paths."""
    fitbit_merged, fitbit_merged_attention = load_plot_frames(
        fitbit_parquet=fitbit_parquet,
        age_csv=age_csv,
    )
    fitbit_merged_percent = scale_attention_flag_to_percent(fitbit_merged)

    common_kwargs = dict(
        age_bins=AGE_BINS,
        age_labels=AGE_LABELS,
        show_std=False,
        show_stats=False,
        title=None,
        legend_title=None,
        legend_ncol=3,
        legend_loc="upper left",
        legend_bbox_to_anchor=(0.1, 0.995),
        legend_frameon=False,
        week_start_day=2,
        tick_interval_hours=12,
        figsize=(6.75, 3.0),
        axis_label_fontsize=10,
        tick_label_fontsize=8,
        legend_fontsize=8,
        legend_title_fontsize=9,
        line_width=1.6,
        palette=PALETTE,
    )

    saved_paths: list[Path] = []
    attention_kwargs = {
        **common_kwargs,
        "legend_bbox_to_anchor": (0.1, 0.99),
    }

    plt.close("all")
    ax = plot_intensity_timeseries_by_hour(
        data=fitbit_merged,
        y_headroom=0.15,
        **common_kwargs,
    )
    add_agegroup_label(ax, x=0.01, y=0.94)
    saved_paths.extend(save_figure(ax.figure, output_dir, "hourly_mean_before_attention", dpi))
    plt.close(ax.figure)

    plt.close("all")
    ax = plot_intensity_timeseries_by_hour(
        data=fitbit_merged_attention,
        y_headroom=0.15,
        **common_kwargs,
    )
    add_agegroup_label(ax, x=0.01, y=0.94)
    saved_paths.extend(save_figure(ax.figure, output_dir, "hourly_mean_after_attention", dpi))
    plt.close(ax.figure)

    plt.close("all")
    ax = plot_intensity_timeseries_by_hour(
        data=fitbit_merged_percent,
        intensity_col=ATTENTION_FLAG_PERCENT,
        ylabel="Attention Flag (%)",
        y_headroom=0.15,
        **attention_kwargs,
    )
    configure_attention_axis(ax)
    add_agegroup_label(ax, x=0.01, y=0.94)
    saved_paths.extend(save_figure(ax.figure, output_dir, "hourly_attention_flag", dpi))
    plt.close(ax.figure)

    return saved_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the three hourly age-group paper figures."
    )
    parser.add_argument(
        "--fitbit-parquet",
        type=Path,
        default=DEFAULT_FITBIT_PARQUET,
        help="Path to the downsampled Fitbit parquet file.",
    )
    parser.add_argument(
        "--age-csv",
        type=Path,
        default=DEFAULT_AGE_CSV,
        help="Path to the NHANES CSV containing SEQN and RIDAGEYR.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where PNG/PDF figures will be written.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="PNG export DPI.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    saved = generate_hourly_agegroup_figures(
        fitbit_parquet=args.fitbit_parquet,
        age_csv=args.age_csv,
        output_dir=args.output_dir,
        dpi=args.dpi,
    )
    for path in saved:
        print(f"saved {path}")


if __name__ == "__main__":
    main()
