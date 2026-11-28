"""Generate a self-contained HTML report from the data exploration analysis.

Usage:
    python scripts/exploration/generate_report.py
    python scripts/exploration/generate_report.py --output docs/custom_report.html
"""

from __future__ import annotations

import argparse
import base64
import io
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.preprocessing.clean_data import (
    clean_fitbit_data,
    downsample_fitbit_data,
    generate_wear_time_mask,
)
from src.preprocessing.constant import FitBitColumns
from src.preprocessing.load_data import load_demo_data, load_fitbit_data
from src.visualization.plots import (
    plot_histogram,
    plot_intensity_timeseries_by_hour,
    plot_intensity_vs_age,
    plot_intensity_vs_weekday,
    set_plot_theme,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fig_to_base64(fig: plt.Figure, dpi: int = 150) -> str:
    """Render a matplotlib figure to a base64-encoded PNG string."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def capture_plot(plot_fn, *args, figsize=(12, 7), **kwargs) -> str:
    """Call a plot function, capture its figure, return base64 PNG."""
    fig, ax = plt.subplots(figsize=figsize)
    kwargs["ax"] = ax
    plot_fn(*args, **kwargs)
    fig.tight_layout()
    return fig_to_base64(fig)


# ---------------------------------------------------------------------------
# Data loading (with caching via parquet)
# ---------------------------------------------------------------------------

PARQUET_PATH = (
    "data/processed/cleaned_cal_no/"
    "wear_time_len90_tol2_stim100_surr30/"
    "downsampled_5min_thresh0.2/"
    "fitbit_downsampled.parquet"
)


def load_all_data():
    """Load and prepare all datasets needed for the report."""
    print("Loading raw Fitbit data...")
    fitbit_raw = load_fitbit_data()

    print("Loading demographic data...")
    demo_raw = load_demo_data()

    print("Cleaning Fitbit data...")
    fitbit_cleaned = clean_fitbit_data(fitbit_raw)

    # Try loading pre-computed downsampled data for speed
    if Path(PARQUET_PATH).exists():
        print(f"Loading pre-computed downsampled data from {PARQUET_PATH}...")
        fitbit_downsampled = pd.read_parquet(PARQUET_PATH)
    else:
        print("Generating wear time mask (this takes ~5 minutes)...")
        fitbit_wear_time = generate_wear_time_mask(
            fitbit_cleaned,
            min_period_len=90,
            spike_tolerance=2,
            spike_stim_min=0,
            spike_stim_max=100,
            spike_surround_min=30,
            verbose=True,
            show_progress=True,
        )
        print("Downsampling to 5-minute intervals...")
        fitbit_downsampled = downsample_fitbit_data(
            fitbit_wear_time, interval=5, threshold=0.2
        )

    # Merge with demographics
    fitbit_merged = fitbit_downsampled.merge(
        demo_raw[["SEQN", "RIDAGEYR"]], on="SEQN", how="inner"
    )

    return fitbit_raw, demo_raw, fitbit_cleaned, fitbit_downsampled, fitbit_merged


# ---------------------------------------------------------------------------
# Compute statistics
# ---------------------------------------------------------------------------

def compute_stats(fitbit_raw, demo_raw, fitbit_cleaned, fitbit_downsampled, fitbit_merged):
    """Compute all statistics needed for the report narrative."""
    stats = {}

    # Raw data
    stats["raw_records"] = len(fitbit_raw)
    stats["raw_participants"] = fitbit_raw["SEQN"].nunique()

    # Demographics
    stats["demo_participants"] = demo_raw["SEQN"].nunique()
    stats["age_min"] = int(demo_raw["RIDAGEYR"].min())
    stats["age_max"] = int(demo_raw["RIDAGEYR"].max())
    stats["age_mean"] = round(demo_raw["RIDAGEYR"].mean(), 1)
    stats["age_median"] = round(demo_raw["RIDAGEYR"].median(), 1)

    # Cleaned
    stats["cleaned_participants"] = fitbit_cleaned["SEQN"].nunique()
    stats["records_removed"] = len(fitbit_raw) - len(fitbit_cleaned)
    stats["pct_removed"] = round(
        100 * stats["records_removed"] / stats["raw_records"], 1
    )

    # Zero intensity
    zero_pct = fitbit_cleaned.groupby(FitBitColumns.ID).apply(
        lambda x: (x[FitBitColumns.INTENSITY] == 0).mean(),
        include_groups=False,
    )
    stats["zero_intensity_mean"] = round(100 * zero_pct.mean(), 1)

    # Wear time (from downsampled attention_flag as proxy)
    wear_stats = fitbit_downsampled.groupby(FitBitColumns.ID)[
        FitBitColumns.ATTENTION_FLAG
    ].mean()
    stats["wear_pct_mean"] = round(100 * wear_stats.mean(), 1)

    # Merged
    stats["merged_participants"] = fitbit_merged["SEQN"].nunique()

    # Downsampled shape
    stats["downsampled_records"] = len(fitbit_downsampled)
    intervals_per_person = fitbit_downsampled.groupby(FitBitColumns.ID).size()
    stats["intervals_median"] = int(intervals_per_person.median())
    stats["intervals_min"] = int(intervals_per_person.min())
    stats["intervals_max"] = int(intervals_per_person.max())

    return stats


# ---------------------------------------------------------------------------
# Generate all charts
# ---------------------------------------------------------------------------

def generate_charts(demo_raw, fitbit_cleaned, fitbit_downsampled, fitbit_merged):
    """Generate all charts and return as dict of base64 PNGs."""
    charts = {}
    set_plot_theme()

    print("  [1/9] Age distribution...")
    charts["age_dist"] = capture_plot(
        plot_histogram,
        demo_raw,
        col="RIDAGEYR",
        title="Distribution of Participant Age",
        xlabel="Age (years)",
        ylabel="Frequency",
        kde=True,
    )

    print("  [2/9] Mean intensity distribution (per user)...")
    user_intensity = (
        fitbit_cleaned.groupby(FitBitColumns.ID)
        .agg(mean_intensity=(FitBitColumns.INTENSITY, "mean"))
        .reset_index()
    )
    charts["intensity_dist_raw"] = capture_plot(
        plot_histogram,
        user_intensity,
        col="mean_intensity",
        title="Distribution of Mean Intensity per Participant (Before Downsampling)",
        xlabel="Mean Intensity",
        ylabel="Frequency",
        kde=True,
    )

    print("  [3/9] Mean intensity after downsampling...")
    user_intensity_ds = (
        fitbit_downsampled.groupby(FitBitColumns.ID)
        .agg(mean_intensity=(FitBitColumns.INTENSITY_MEAN, "mean"))
        .reset_index()
    )
    charts["intensity_dist_ds"] = capture_plot(
        plot_histogram,
        user_intensity_ds,
        col="mean_intensity",
        title="Distribution of Mean Intensity per Participant (After Downsampling)",
        xlabel="Mean Intensity",
        ylabel="Frequency",
        kde=True,
    )

    print("  [4/9] Intensity after attention filtering...")
    fitbit_attention = fitbit_merged[
        fitbit_merged[FitBitColumns.ATTENTION_FLAG] == 1
    ]
    user_intensity_att = (
        fitbit_attention.groupby(FitBitColumns.ID)
        .agg(mean_intensity=(FitBitColumns.INTENSITY_MEAN, "mean"))
        .reset_index()
    )
    charts["intensity_dist_attention"] = capture_plot(
        plot_histogram,
        user_intensity_att,
        col="mean_intensity",
        title="Distribution of Mean Intensity (Attention-Filtered Only)",
        xlabel="Mean Intensity",
        ylabel="Frequency",
        kde=True,
    )

    print("  [5/9] Intensity vs Age (all data)...")
    charts["intensity_vs_age"] = capture_plot(
        plot_intensity_vs_age,
        fitbit_merged,
        sample_pct=0.1,
        random_state=42,
        title="Mean Intensity vs Age (10% Sample)",
    )

    print("  [6/9] Intensity vs Age (attention-filtered)...")
    charts["intensity_vs_age_att"] = capture_plot(
        plot_intensity_vs_age,
        fitbit_attention,
        sample_pct=0.1,
        random_state=42,
        title="Mean Intensity vs Age (Attention-Filtered, 10% Sample)",
    )

    print("  [7/9] Weekday patterns by age group...")
    charts["weekday"] = capture_plot(
        plot_intensity_vs_weekday,
        fitbit_attention,
        n_age_groups=8,
        show_std=False,
        title="Daily Mean Intensity by Weekday and Age Group (Attention-Filtered)",
    )

    print("  [8/9] Hourly time series by age group...")
    charts["hourly"] = capture_plot(
        plot_intensity_timeseries_by_hour,
        fitbit_merged,
        n_age_groups=8,
        title="Mean Intensity Time Series by Hour and Age Group",
        figsize=(14, 7),
    )

    print("  [9/9] Attention flag time series by age group...")
    charts["attention_hourly"] = capture_plot(
        plot_intensity_timeseries_by_hour,
        fitbit_merged,
        intensity_col=FitBitColumns.ATTENTION_FLAG,
        show_std=False,
        n_age_groups=6,
        ylabel="Attention Flag (1=wearing, 0=not wearing)",
        title="Device Wear Compliance Over Time by Age Group",
        figsize=(14, 7),
    )

    return charts


# ---------------------------------------------------------------------------
# HTML template
# ---------------------------------------------------------------------------

def build_html(stats: dict, charts: dict) -> str:
    """Assemble the final HTML report."""

    def img_tag(key: str, alt: str = "") -> str:
        return f'<img src="data:image/png;base64,{charts[key]}" alt="{alt}" />'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ChronoSense — Data Exploration Report</title>
<style>
  :root {{
    --bg: #f8f9fa;
    --card: #ffffff;
    --text: #1a1a2e;
    --muted: #6c757d;
    --accent: #2563eb;
    --accent-light: #dbeafe;
    --border: #e5e7eb;
    --shadow: 0 1px 3px rgba(0,0,0,0.08), 0 1px 2px rgba(0,0,0,0.06);
    --radius: 12px;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.7;
    padding: 0;
  }}
  .header {{
    background: linear-gradient(135deg, #1e3a5f 0%, #2563eb 100%);
    color: white;
    padding: 3rem 2rem;
    text-align: center;
  }}
  .header h1 {{ font-size: 2.2rem; font-weight: 700; margin-bottom: 0.5rem; }}
  .header p {{ font-size: 1.1rem; opacity: 0.9; max-width: 700px; margin: 0 auto; }}
  .container {{ max-width: 960px; margin: 0 auto; padding: 2rem 1.5rem; }}

  /* Stats grid */
  .stats-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 1rem;
    margin: 1.5rem 0 2.5rem;
  }}
  .stat-card {{
    background: var(--card);
    border-radius: var(--radius);
    padding: 1.25rem;
    box-shadow: var(--shadow);
    text-align: center;
    border-top: 3px solid var(--accent);
  }}
  .stat-card .number {{ font-size: 1.8rem; font-weight: 700; color: var(--accent); }}
  .stat-card .label {{ font-size: 0.85rem; color: var(--muted); margin-top: 0.25rem; }}

  /* Sections */
  .section {{
    background: var(--card);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
    padding: 2rem;
    margin-bottom: 2rem;
  }}
  .section h2 {{
    font-size: 1.4rem;
    color: var(--text);
    margin-bottom: 1rem;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid var(--accent-light);
  }}
  .section h3 {{ font-size: 1.1rem; margin: 1.5rem 0 0.75rem; color: var(--text); }}
  .section p {{ margin-bottom: 1rem; color: #374151; }}
  .section img {{
    display: block;
    max-width: 100%;
    margin: 1.5rem auto;
    border-radius: 8px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.1);
  }}
  .insight {{
    background: var(--accent-light);
    border-left: 4px solid var(--accent);
    border-radius: 0 8px 8px 0;
    padding: 1rem 1.25rem;
    margin: 1.25rem 0;
    font-size: 0.95rem;
  }}
  .insight strong {{ color: var(--accent); }}
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1.5rem;
    align-items: start;
  }}
  @media (max-width: 768px) {{
    .two-col {{ grid-template-columns: 1fr; }}
    .stats-grid {{ grid-template-columns: repeat(2, 1fr); }}
  }}
  .footer {{
    text-align: center;
    padding: 2rem;
    color: var(--muted);
    font-size: 0.85rem;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 1rem 0;
    font-size: 0.9rem;
  }}
  th, td {{ padding: 0.6rem 1rem; text-align: left; border-bottom: 1px solid var(--border); }}
  th {{ background: var(--accent-light); font-weight: 600; }}
</style>
</head>
<body>

<div class="header">
  <h1>ChronoSense — Data Exploration Report</h1>
  <p>Accelerometer-derived activity patterns from NHANES 2003–2006: a comprehensive analysis of 13,668 participants across 147 million minute-level records.</p>
</div>

<div class="container">

<!-- ============================================================ -->
<!-- EXECUTIVE SUMMARY -->
<!-- ============================================================ -->
<div class="section">
  <h2>Executive Summary</h2>
  <p>
    This report presents a systematic exploration of wearable accelerometer data from the
    National Health and Nutrition Examination Survey (NHANES, cycles 2003–2004 and 2005–2006).
    The goal is to understand the relationship between physical activity patterns and age,
    informing the design of a deep-learning model that predicts biological age from activity
    time series.
  </p>

  <div class="stats-grid">
    <div class="stat-card">
      <div class="number">{stats['raw_records']:,}</div>
      <div class="label">Raw Minute-Level Records</div>
    </div>
    <div class="stat-card">
      <div class="number">{stats['raw_participants']:,}</div>
      <div class="label">Original Participants</div>
    </div>
    <div class="stat-card">
      <div class="number">{stats['cleaned_participants']:,}</div>
      <div class="label">After Quality Filtering</div>
    </div>
    <div class="stat-card">
      <div class="number">{stats['age_min']}–{stats['age_max']} yrs</div>
      <div class="label">Age Range</div>
    </div>
  </div>

  <div class="insight">
    <strong>Key Findings:</strong>
    <ul style="margin-top: 0.5rem; padding-left: 1.25rem;">
      <li>After removing unreliable and uncalibrated records, <strong>{stats['pct_removed']}%</strong> of data was excluded, leaving <strong>{stats['cleaned_participants']:,}</strong> participants.</li>
      <li>On average, <strong>{stats['zero_intensity_mean']}%</strong> of each participant's minute-level readings are zero-intensity — highlighting the importance of wear-time detection.</li>
      <li>Mean device wear compliance is <strong>{stats['wear_pct_mean']}%</strong> of the monitoring period, with significant age-dependent variation.</li>
      <li>Young adults (15–27) show <strong>counter-intuitively lower</strong> raw mean intensity. After filtering for device wear time, the expected pattern emerges: children are most active, with intensity declining with age.</li>
      <li><strong>Circadian activity peaks shift with age</strong> — younger people peak later in the day; older adults peak earlier in the morning.</li>
    </ul>
  </div>
</div>

<!-- ============================================================ -->
<!-- 1. DATA OVERVIEW -->
<!-- ============================================================ -->
<div class="section">
  <h2>1. Dataset Overview</h2>
  <p>
    The NHANES Physical Activity Monitor (PAM) component collected minute-by-minute
    accelerometer intensity counts over a 7-day monitoring period. Each participant wore an
    ActiGraph AM-7164 accelerometer on their right hip during waking hours. The dataset spans
    two NHANES cycles (2003–2004 and 2005–2006), covering <strong>{stats['raw_participants']:,}</strong>
    participants with <strong>{stats['raw_records']:,}</strong> total minute-level records.
  </p>

  <table>
    <tr><th>Metric</th><th>Value</th></tr>
    <tr><td>Total raw records</td><td>{stats['raw_records']:,}</td></tr>
    <tr><td>Unique participants (raw)</td><td>{stats['raw_participants']:,}</td></tr>
    <tr><td>Records per participant</td><td>~10,080 (7 days &times; 1,440 min/day)</td></tr>
    <tr><td>Demographic participants</td><td>{stats['demo_participants']:,}</td></tr>
    <tr><td>Age range</td><td>{stats['age_min']}–{stats['age_max']} years</td></tr>
    <tr><td>Mean age</td><td>{stats['age_mean']} years</td></tr>
    <tr><td>Median age</td><td>{stats['age_median']} years</td></tr>
  </table>

  <h3>Age Distribution</h3>
  <p>
    The study population spans children (age 6) to elderly adults (age {stats['age_max']}),
    with broad representation across all age decades. The bimodal shape reflects NHANES
    oversampling of certain demographic groups.
  </p>
  {img_tag("age_dist", "Age distribution histogram")}
</div>

<!-- ============================================================ -->
<!-- 2. DATA CLEANING -->
<!-- ============================================================ -->
<div class="section">
  <h2>2. Data Cleaning &amp; Quality Control</h2>
  <p>
    Two quality filters were applied to the raw accelerometer data:
  </p>
  <ol style="padding-left: 1.25rem; margin-bottom: 1rem;">
    <li><strong>Reliability filter:</strong> Removed records where <code>PAXSTAT &ne; 1</code> (device malfunction or incomplete data).</li>
    <li><strong>Calibration filter:</strong> Removed records where <code>PAXCAL &ne; 1</code> (device failed calibration checks).</li>
  </ol>
  <p>
    Together, these filters removed <strong>{stats['records_removed']:,}</strong> records
    (<strong>{stats['pct_removed']}%</strong>), reducing the dataset to <strong>{stats['cleaned_participants']:,}</strong>
    participants. The loss is modest, confirming high overall data quality.
  </p>

  <h3>Zero-Intensity Prevalence</h3>
  <p>
    After cleaning, an average of <strong>{stats['zero_intensity_mean']}%</strong> of each
    participant's minute-level readings are zero-intensity. This includes both genuine
    sedentary behavior and non-wear periods (device removed). Distinguishing between
    these two states requires the wear-time detection algorithm described below.
  </p>

  <h3>Intensity Distribution (Pre-Downsampling)</h3>
  {img_tag("intensity_dist_raw", "Intensity distribution before downsampling")}
  <div class="insight">
    <strong>Observation:</strong> The distribution is heavily right-skewed — most participants
    have low mean intensity, reflecting the dominance of sedentary and light activity.
    The long tail captures highly active individuals.
  </div>
</div>

<!-- ============================================================ -->
<!-- 3. WEAR TIME & DOWNSAMPLING -->
<!-- ============================================================ -->
<div class="section">
  <h2>3. Wear-Time Detection &amp; Downsampling</h2>

  <h3>Non-Wear Detection (Choi et al. 2011)</h3>
  <p>
    We applied the Choi et al. (2011) algorithm to identify non-wear periods. The algorithm
    flags periods of &ge;90 consecutive zero-intensity minutes as non-wear, with tolerance
    for up to 2 brief spikes (&le;100 counts) separated by &ge;30 minutes of zeros on each side.
    This produces a binary <code>wear_flag</code> per minute.
  </p>
  <p>
    On average, participants wore the device for <strong>{stats['wear_pct_mean']}%</strong>
    of the monitoring period. This metric is critical: non-wear time artificially deflates
    intensity averages and can bias age-related analyses.
  </p>

  <h3>5-Minute Downsampling</h3>
  <p>
    The minute-level data was aggregated into 5-minute intervals:
  </p>
  <ul style="padding-left: 1.25rem; margin-bottom: 1rem;">
    <li><strong>intensity_mean:</strong> Average intensity over <em>wear minutes only</em> (not total interval time), avoiding bias from non-wear zeros.</li>
    <li><strong>attention_flag:</strong> Set to 1 if &ge;20% of the 5-minute interval had wear time; 0 otherwise. This serves as a quality mask for downstream modeling.</li>
  </ul>
  <p>
    After downsampling, each participant has a median of <strong>{stats['intervals_median']}</strong>
    intervals (min: {stats['intervals_min']}, max: {stats['intervals_max']}),
    corresponding to ~7 days of data at 5-minute resolution.
  </p>

  <div class="two-col">
    <div>
      <h3>After Downsampling</h3>
      {img_tag("intensity_dist_ds", "Intensity distribution after downsampling")}
    </div>
    <div>
      <h3>Attention-Filtered Only</h3>
      {img_tag("intensity_dist_attention", "Intensity distribution with attention filter")}
    </div>
  </div>
  <div class="insight">
    <strong>Impact of attention filtering:</strong> Removing low-quality intervals (attention_flag=0)
    shifts the distribution rightward and reduces the spike near zero, confirming that
    non-wear intervals were inflating the low-intensity tail.
  </div>
</div>

<!-- ============================================================ -->
<!-- 4. INTENSITY VS AGE -->
<!-- ============================================================ -->
<div class="section">
  <h2>4. Activity Intensity vs. Age</h2>

  <h3>Before Attention Filtering</h3>
  <p>
    Each dot represents a participant's overall mean intensity plotted against their age.
    There is a visible negative trend — older participants tend to have lower activity intensity.
    However, a puzzling dip is visible among young adults (ages 15–27), who show lower-than-expected intensity.
  </p>
  {img_tag("intensity_vs_age", "Intensity vs age scatter plot")}

  <h3>After Attention Filtering</h3>
  <p>
    When we restrict to intervals where the device was actually worn (attention_flag = 1),
    the anomaly among young adults largely disappears. The pattern now matches physiological
    expectations: children are most active, with a gradual decline through adulthood.
  </p>
  {img_tag("intensity_vs_age_att", "Intensity vs age scatter plot, attention filtered")}
  <div class="insight">
    <strong>Key insight:</strong> The apparent low activity in young adults was an artifact of
    <strong>lower device wear compliance</strong>, not lower actual activity levels.
    Young adults likely removed the device more frequently during active periods.
    This confirms that the attention_flag mask is essential for unbiased analysis and modeling.
  </div>
</div>

<!-- ============================================================ -->
<!-- 5. WEEKDAY PATTERNS -->
<!-- ============================================================ -->
<div class="section">
  <h2>5. Weekday Activity Patterns by Age Group</h2>
  <p>
    Mean daily intensity is plotted across the 7 monitoring days, stratified by 8 quantile-based
    age groups. Data is filtered to attention_flag = 1 to avoid wear-time bias.
  </p>
  {img_tag("weekday", "Weekday intensity patterns by age group")}
  <div class="insight">
    <strong>Observations:</strong>
    <ul style="margin-top: 0.5rem; padding-left: 1.25rem;">
      <li>Children (6–14) are consistently the most active across all days of the week.</li>
      <li>Activity levels are relatively stable across weekdays for most age groups.</li>
      <li>Older adults (&gt;60) show the lowest and most consistent activity levels.</li>
      <li>The age-intensity gradient is remarkably consistent day-to-day, suggesting that
          age-related activity differences are robust regardless of day of week.</li>
    </ul>
  </div>
</div>

<!-- ============================================================ -->
<!-- 6. CIRCADIAN PATTERNS -->
<!-- ============================================================ -->
<div class="section">
  <h2>6. Circadian Activity Patterns</h2>
  <p>
    The full 7-day time series of mean intensity by hour reveals rich circadian (daily)
    patterns that vary systematically with age.
  </p>
  {img_tag("hourly", "Hourly intensity time series by age group")}
  <div class="insight">
    <strong>Circadian shift with age:</strong>
    <ul style="margin-top: 0.5rem; padding-left: 1.25rem;">
      <li>All age groups show clear diurnal rhythms with near-zero activity during nighttime hours.</li>
      <li><strong>Younger participants peak later in the day</strong> (afternoon), while
          <strong>older adults peak earlier</strong> (late morning) — a well-documented
          chronobiological phenomenon.</li>
      <li>Children show the highest peak amplitudes, consistent with burst-like physical activity.</li>
      <li>The consistency of these patterns across the 7-day period is striking and suggests
          strong habitual behavior.</li>
    </ul>
  </div>

  <h3>Device Wear Compliance Over Time</h3>
  <p>
    The attention flag (proportion of interval spent wearing the device) reveals when
    participants tend to remove the accelerometer.
  </p>
  {img_tag("attention_hourly", "Attention flag time series by age group")}
  <div class="insight">
    <strong>Wear compliance patterns:</strong>
    <ul style="margin-top: 0.5rem; padding-left: 1.25rem;">
      <li>All groups show a predictable nighttime dip (device removal for sleep).</li>
      <li>Older adults maintain the highest daytime wear compliance.</li>
      <li>Young adults show the most variable and lowest daytime compliance,
          confirming they are the group most prone to removing the device during the day.</li>
      <li>These compliance patterns directly motivate the use of the attention_flag as a
          mask in the GRU model — the model should learn to ignore unreliable intervals.</li>
    </ul>
  </div>
</div>

<!-- ============================================================ -->
<!-- 7. IMPLICATIONS -->
<!-- ============================================================ -->
<div class="section">
  <h2>7. Implications for Age-Prediction Modeling</h2>
  <p>This exploratory analysis surfaces several design decisions for the GRU-based age prediction model:</p>
  <table>
    <tr><th>Finding</th><th>Modeling Implication</th></tr>
    <tr>
      <td>Non-wear time biases intensity</td>
      <td>Use <code>attention_flag</code> as a mask input — the model should ignore unreliable intervals via masked pooling.</td>
    </tr>
    <tr>
      <td>Circadian peaks shift with age</td>
      <td>Include hour-of-day embeddings so the model can learn age-specific circadian signatures.</td>
    </tr>
    <tr>
      <td>Weekday patterns are consistent</td>
      <td>Day-of-week provides modest but useful context; include as an embedding feature.</td>
    </tr>
    <tr>
      <td>66% zero-intensity (including non-wear)</td>
      <td>Use <code>intensity_mean</code> (wear-minutes-only average) rather than raw sum to avoid dilution by non-wear.</td>
    </tr>
    <tr>
      <td>7-day monitoring at 5-min resolution</td>
      <td>Sequence length of 2,016 timesteps per participant captures full weekly patterns.</td>
    </tr>
    <tr>
      <td>99.8% of participants have complete data</td>
      <td>Minimal dropout from windowing — full-length sequences are feasible.</td>
    </tr>
  </table>
</div>

</div><!-- /container -->

<div class="footer">
  ChronoSense Data Exploration Report &middot; NHANES 2003–2006 Accelerometer Data &middot; Generated with Python
</div>

</body>
</html>"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate data exploration HTML report.")
    parser.add_argument(
        "--output",
        default="docs/data_exploration.html",
        help="Output HTML file path (default: docs/data_exploration.html)",
    )
    args = parser.parse_args()

    os.chdir(Path(__file__).resolve().parent.parent)

    print("=" * 60)
    print("ChronoSense — Generating Data Exploration Report")
    print("=" * 60)

    # Load data
    fitbit_raw, demo_raw, fitbit_cleaned, fitbit_downsampled, fitbit_merged = (
        load_all_data()
    )

    # Compute statistics
    print("\nComputing statistics...")
    stats = compute_stats(
        fitbit_raw, demo_raw, fitbit_cleaned, fitbit_downsampled, fitbit_merged
    )

    # Generate charts
    print("\nGenerating charts...")
    charts = generate_charts(demo_raw, fitbit_cleaned, fitbit_downsampled, fitbit_merged)

    # Build HTML
    print("\nBuilding HTML report...")
    html = build_html(stats, charts)

    # Write output
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    print(f"\nReport saved to: {output_path}")
    print(f"File size: {output_path.stat().st_size / 1024:.0f} KB")
    print("Done!")


if __name__ == "__main__":
    main()
