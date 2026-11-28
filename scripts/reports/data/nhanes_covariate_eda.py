"""Generate a one-off EDA report for NHANES covariates.

Usage:
    python scripts/reports/data/nhanes_covariate_eda.py
"""

from __future__ import annotations

import argparse
import html
import math
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from src.preprocessing.nhanes_features import (
    NHANES_FEATURE_SPECS,
    TARGET_COLUMN,
)

REPORT_TITLE = "NHANES Covariate EDA"
DEFAULT_INPUT_CSV = "data/raw/NHANES_filtered_final.csv"
DEFAULT_OUTPUT_DIR = "docs/nhanes_covariate_eda"
LEVEL_COLORS = {
    1: "#1f7a8c",
    2: "#f4a261",
    3: "#264653",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate NHANES covariate EDA report")
    parser.add_argument("--input-csv", type=str, default=DEFAULT_INPUT_CSV, help="Participant-level NHANES CSV")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR, help="Output directory for report and assets")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    assets_dir = output_dir / "assets"
    output_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", context="talk")

    df = pd.read_csv(args.input_csv, low_memory=False)
    feature_names = [spec.name for spec in NHANES_FEATURE_SPECS]
    numeric_features = [spec.name for spec in NHANES_FEATURE_SPECS if spec.kind == "numeric"]
    categorical_features = [spec.name for spec in NHANES_FEATURE_SPECS if spec.kind == "categorical"]
    level1_numeric = [spec.name for spec in NHANES_FEATURE_SPECS if spec.level == 1 and spec.kind == "numeric"]

    missing_columns = [column for column in feature_names + [TARGET_COLUMN] if column not in df.columns]
    if missing_columns:
        raise KeyError(f"Missing required columns in {args.input_csv}: {missing_columns}")

    feature_df = build_feature_frame(df)
    age_corr_df = build_numeric_age_correlation_frame(df, numeric_features)
    top_pair_df = build_top_numeric_pair_frame(df, numeric_features)
    category_summary_df = build_categorical_summary_frame(df, categorical_features)

    feature_df.to_csv(assets_dir / "feature_overview.csv", index=False)
    age_corr_df.to_csv(assets_dir / "numeric_age_spearman.csv", index=False)
    top_pair_df.to_csv(assets_dir / "top_numeric_pairs.csv", index=False)
    category_summary_df.to_csv(assets_dir / "categorical_summary.csv", index=False)

    plot_missingness_by_feature(feature_df, assets_dir / "missingness_by_feature.png")
    plot_missingness_by_level(feature_df, assets_dir / "missingness_by_level.png")
    plot_participant_completeness(df, feature_names, assets_dir / "participant_completeness.png")
    plot_level1_numeric_vs_age(df, level1_numeric, assets_dir / "level1_numeric_vs_age.png")
    plot_numeric_age_correlations(age_corr_df, feature_df, assets_dir / "numeric_age_spearman.png")
    plot_numeric_correlation_clustermap(df, numeric_features, assets_dir / "numeric_correlation_clustermap.png")
    plot_categorical_association_heatmap(df, categorical_features, assets_dir / "categorical_association_heatmap.png")
    plot_categorical_distributions(df, categorical_features, assets_dir / "categorical_distributions.png")

    write_html_report(
        output_dir / "report.html",
        assets_dir=assets_dir,
        source_csv=args.input_csv,
        feature_df=feature_df,
        age_corr_df=age_corr_df,
        top_pair_df=top_pair_df,
        category_summary_df=category_summary_df,
        row_count=len(df),
    )

    print(f"Report written to {output_dir / 'report.html'}")


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for spec in NHANES_FEATURE_SPECS:
        series = df[spec.name]
        rows.append(
            {
                "feature": spec.name,
                "kind": spec.kind,
                "level": spec.level,
                "definition": spec.definition,
                "comment": spec.comment or "",
                "domain": spec.domain or "",
                "file_location": spec.file_location or "",
                "missing_rate": float(series.isna().mean()),
                "non_missing_count": int(series.notna().sum()),
                "unique_non_null": int(series.nunique(dropna=True)),
            }
        )
    frame = pd.DataFrame(rows)
    return frame.sort_values(["level", "kind", "feature"]).reset_index(drop=True)


def build_numeric_age_correlation_frame(df: pd.DataFrame, numeric_features: list[str]) -> pd.DataFrame:
    corr = (
        df[numeric_features + [TARGET_COLUMN]]
        .corr(method="spearman")[TARGET_COLUMN]
        .drop(TARGET_COLUMN)
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )
    return (
        corr.rename("spearman_r")
        .reset_index()
        .rename(columns={"index": "feature"})
    )


def build_top_numeric_pair_frame(df: pd.DataFrame, numeric_features: list[str], top_k: int = 20) -> pd.DataFrame:
    corr = df[numeric_features].corr(method="spearman")
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack().reset_index()
    upper.columns = ["feature_a", "feature_b", "spearman_r"]
    upper["abs_spearman_r"] = upper["spearman_r"].abs()
    return upper.sort_values("abs_spearman_r", ascending=False).head(top_k).reset_index(drop=True)


def build_categorical_summary_frame(df: pd.DataFrame, categorical_features: list[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for feature in categorical_features:
        series = df[feature]
        rows.append(
            {
                "feature": feature,
                "missing_rate": float(series.isna().mean()),
                "unique_non_null": int(series.nunique(dropna=True)),
                "mode": _format_mode(series),
            }
        )
    return pd.DataFrame(rows).sort_values("feature").reset_index(drop=True)


def plot_missingness_by_feature(feature_df: pd.DataFrame, path: Path) -> None:
    ordered = feature_df.sort_values("missing_rate", ascending=True)
    colors = ordered["level"].map(LEVEL_COLORS)

    fig, ax = plt.subplots(figsize=(12, 22))
    ax.barh(ordered["feature"], ordered["missing_rate"] * 100.0, color=colors)
    ax.set_title("Feature Missingness by Covariate")
    ax.set_xlabel("Missing Rate (%)")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.25)

    handles = [
        plt.Line2D([0], [0], color=color, lw=8, label=f"Level {level}")
        for level, color in LEVEL_COLORS.items()
    ]
    ax.legend(handles=handles, loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_missingness_by_level(feature_df: pd.DataFrame, path: Path) -> None:
    grouped = (
        feature_df.groupby(["level", "kind"], as_index=False)
        .agg(
            mean_missing_rate=("missing_rate", "mean"),
            feature_count=("feature", "count"),
        )
    )
    grouped["label"] = grouped.apply(
        lambda row: f"Level {int(row['level'])} {row['kind']}", axis=1
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(
        grouped["label"],
        grouped["mean_missing_rate"] * 100.0,
        color=[LEVEL_COLORS[int(level)] for level in grouped["level"]],
    )
    ax.set_title("Average Missingness by Level and Feature Kind")
    ax.set_ylabel("Average Missing Rate (%)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    for bar, feature_count in zip(bars, grouped["feature_count"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.6,
            f"n={int(feature_count)}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_participant_completeness(df: pd.DataFrame, feature_names: list[str], path: Path) -> None:
    non_missing_counts = df[feature_names].notna().sum(axis=1)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(non_missing_counts, bins=30, kde=True, color="#1f7a8c", ax=ax)
    ax.set_title("Participant Completeness Across All Covariates")
    ax.set_xlabel("Non-missing Covariates per Participant")
    ax.set_ylabel("Participant Count")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_level1_numeric_vs_age(df: pd.DataFrame, level1_numeric: list[str], path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, feature in zip(axes.flatten(), level1_numeric):
        subset = df[[feature, TARGET_COLUMN]].dropna()
        corr = subset[feature].corr(subset[TARGET_COLUMN], method="spearman")
        hb = ax.hexbin(
            subset[TARGET_COLUMN],
            subset[feature],
            gridsize=35,
            cmap="YlGnBu",
            mincnt=1,
        )
        ax.set_title(f"{feature} vs Age\nSpearman r={corr:.3f}")
        ax.set_xlabel("Age")
        ax.set_ylabel(feature)
        cb = fig.colorbar(hb, ax=ax)
        cb.ax.tick_params(labelsize=8)
    fig.suptitle("Level 1 Numeric Covariates vs Age", y=1.02, fontsize=16)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_numeric_age_correlations(age_corr_df: pd.DataFrame, feature_df: pd.DataFrame, path: Path) -> None:
    merged = age_corr_df.merge(feature_df[["feature", "level"]], on="feature", how="left")
    top = merged.head(20).copy()
    top["abs_spearman_r"] = top["spearman_r"].abs()
    top = top.sort_values("abs_spearman_r", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(
        top["feature"],
        top["spearman_r"],
        color=[LEVEL_COLORS[int(level)] for level in top["level"]],
    )
    ax.set_title("Top Numeric Covariates by Spearman Correlation with Age")
    ax.set_xlabel("Spearman r with Age")
    ax.set_ylabel("")
    ax.axvline(0.0, color="#444444", linestyle="--", linewidth=1)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_numeric_correlation_clustermap(df: pd.DataFrame, numeric_features: list[str], path: Path) -> None:
    corr = df[numeric_features].corr(method="spearman").fillna(0.0)
    labels = [f"{feature} (L{_feature_level(feature)})" for feature in corr.index]
    corr.index = labels
    corr.columns = labels
    cluster = sns.clustermap(
        corr,
        cmap="vlag",
        center=0.0,
        linewidths=0.0,
        xticklabels=True,
        yticklabels=True,
        figsize=(24, 24),
        cbar_kws={"label": "Spearman r"},
    )
    cluster.fig.suptitle("Clustered Numeric Covariate Correlation Heatmap", y=1.02, fontsize=18)
    cluster.ax_heatmap.tick_params(axis="x", labelsize=8, rotation=90)
    cluster.ax_heatmap.tick_params(axis="y", labelsize=8)
    cluster.fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(cluster.fig)


def plot_categorical_association_heatmap(df: pd.DataFrame, categorical_features: list[str], path: Path) -> None:
    matrix = pd.DataFrame(index=categorical_features, columns=categorical_features, dtype=float)
    for feature_a in categorical_features:
        for feature_b in categorical_features:
            if feature_a == feature_b:
                matrix.loc[feature_a, feature_b] = 1.0
            else:
                matrix.loc[feature_a, feature_b] = cramers_v(df[feature_a], df[feature_b])

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(matrix.astype(float), cmap="YlOrBr", annot=True, fmt=".2f", square=True, ax=ax)
    ax.set_title("Categorical Covariate Association (Cramer's V)")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_categorical_distributions(df: pd.DataFrame, categorical_features: list[str], path: Path) -> None:
    n_cols = 2
    n_rows = math.ceil(len(categorical_features) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4.3 * n_rows))
    axes = np.atleast_1d(axes).flatten()

    for ax, feature in zip(axes, categorical_features):
        counts = _categorical_counts(df[feature])
        sns.barplot(
            x=[str(label) for label in counts.index],
            y=counts.values,
            color="#1f7a8c",
            ax=ax,
        )
        ax.set_title(feature)
        ax.set_xlabel("Category")
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", alpha=0.25)

    for ax in axes[len(categorical_features):]:
        ax.axis("off")

    fig.suptitle("Categorical Covariate Distributions", y=1.01, fontsize=16)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_html_report(
    output_path: Path,
    *,
    assets_dir: Path,
    source_csv: str,
    feature_df: pd.DataFrame,
    age_corr_df: pd.DataFrame,
    top_pair_df: pd.DataFrame,
    category_summary_df: pd.DataFrame,
    row_count: int,
) -> None:
    level_counts = feature_df.groupby("level")["feature"].count().to_dict()
    kind_counts = feature_df.groupby("kind")["feature"].count().to_dict()
    median_missing = feature_df["missing_rate"].median() * 100.0
    max_missing = feature_df["missing_rate"].max() * 100.0

    top_missing_html = (
        feature_df.sort_values("missing_rate", ascending=False)
        .head(12)[["feature", "level", "kind", "missing_rate", "definition"]]
        .assign(missing_rate=lambda d: (d["missing_rate"] * 100.0).map(lambda v: f"{v:.1f}%"))
        .to_html(index=False, classes="table")
    )
    top_age_html = (
        age_corr_df.head(12)
        .assign(spearman_r=lambda d: d["spearman_r"].map(lambda v: f"{v:.3f}"))
        .to_html(index=False, classes="table")
    )
    top_pairs_html = (
        top_pair_df.assign(
            spearman_r=lambda d: d["spearman_r"].map(lambda v: f"{v:.3f}"),
            abs_spearman_r=lambda d: d["abs_spearman_r"].map(lambda v: f"{v:.3f}"),
        ).to_html(index=False, classes="table")
    )
    categorical_html = category_summary_df.assign(
        missing_rate=lambda d: (d["missing_rate"] * 100.0).map(lambda v: f"{v:.1f}%")
    ).to_html(index=False, classes="table")
    inventory_html = (
        feature_df[["feature", "level", "kind", "definition", "comment", "file_location", "missing_rate"]]
        .assign(missing_rate=lambda d: (d["missing_rate"] * 100.0).map(lambda v: f"{v:.1f}%"))
        .to_html(index=False, classes="table compact")
    )

    image_names = [
        "missingness_by_feature.png",
        "missingness_by_level.png",
        "participant_completeness.png",
        "level1_numeric_vs_age.png",
        "numeric_age_spearman.png",
        "numeric_correlation_clustermap.png",
        "categorical_association_heatmap.png",
        "categorical_distributions.png",
    ]
    image_tags = "\n".join(
        f'<section class="panel"><h2>{_title_from_filename(name)}</h2><img src="assets/{name}" alt="{html.escape(name)}" /></section>'
        for name in image_names
    )

    output_path.write_text(
        f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{REPORT_TITLE}</title>
  <style>
    body {{
      margin: 0;
      font-family: "Helvetica Neue", Arial, sans-serif;
      background: linear-gradient(180deg, #f7fbff 0%, #f3f5f7 100%);
      color: #102a43;
    }}
    .page {{
      max-width: 1400px;
      margin: 0 auto;
      padding: 32px 28px 48px;
    }}
    h1, h2, h3 {{
      margin-top: 0;
      color: #102a43;
    }}
    .meta {{
      color: #486581;
      margin-bottom: 24px;
    }}
    .cards {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 14px;
      margin-bottom: 24px;
    }}
    .card, .panel {{
      background: white;
      border: 1px solid #d9e2ec;
      border-radius: 16px;
      box-shadow: 0 10px 25px rgba(16, 42, 67, 0.06);
      padding: 18px 20px;
    }}
    .card .label {{
      color: #627d98;
      font-size: 13px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    .card .value {{
      font-size: 30px;
      font-weight: 700;
      margin-top: 6px;
    }}
    .grid-two {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 18px;
      margin: 24px 0;
    }}
    .panel img {{
      width: 100%;
      border-radius: 12px;
      border: 1px solid #e6edf3;
      background: white;
    }}
    .table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }}
    .table th, .table td {{
      border-bottom: 1px solid #e6edf3;
      text-align: left;
      padding: 8px 10px;
      vertical-align: top;
    }}
    .table th {{
      background: #f0f4f8;
    }}
    .compact {{
      font-size: 12px;
    }}
    @media (max-width: 1000px) {{
      .grid-two {{
        grid-template-columns: 1fr;
      }}
    }}
  </style>
</head>
<body>
  <div class="page">
    <h1>{REPORT_TITLE}</h1>
    <div class="meta">
      Source CSV: <code>{html.escape(source_csv)}</code><br/>
      Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    </div>

    <div class="cards">
      <div class="card"><div class="label">Participants</div><div class="value">{row_count:,}</div></div>
      <div class="card"><div class="label">Features</div><div class="value">{len(feature_df)}</div></div>
      <div class="card"><div class="label">Numeric</div><div class="value">{kind_counts.get("numeric", 0)}</div></div>
      <div class="card"><div class="label">Categorical</div><div class="value">{kind_counts.get("categorical", 0)}</div></div>
      <div class="card"><div class="label">Level Split</div><div class="value">L1 {level_counts.get(1, 0)} | L2 {level_counts.get(2, 0)} | L3 {level_counts.get(3, 0)}</div></div>
      <div class="card"><div class="label">Median Missingness</div><div class="value">{median_missing:.1f}%</div></div>
      <div class="card"><div class="label">Max Missingness</div><div class="value">{max_missing:.1f}%</div></div>
    </div>

    <div class="grid-two">
      <section class="panel">
        <h2>Top Missing Features</h2>
        {top_missing_html}
      </section>
      <section class="panel">
        <h2>Top Numeric Correlates of Age</h2>
        {top_age_html}
      </section>
    </div>

    <div class="grid-two">
      <section class="panel">
        <h2>Top Numeric Feature Pairs</h2>
        {top_pairs_html}
      </section>
      <section class="panel">
        <h2>Categorical Summary</h2>
        {categorical_html}
      </section>
    </div>

    {image_tags}

    <section class="panel">
      <h2>Feature Inventory</h2>
      {inventory_html}
    </section>
  </div>
</body>
</html>
""",
        encoding="utf-8",
    )


def cramers_v(series_a: pd.Series, series_b: pd.Series) -> float:
    """Compute bias-corrected Cramer's V between two categorical series."""
    data = pd.DataFrame({"a": series_a, "b": series_b}).dropna()
    if data.empty:
        return float("nan")

    table = pd.crosstab(data["a"], data["b"])
    if table.shape[0] < 2 or table.shape[1] < 2:
        return float("nan")

    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    if n <= 1:
        return float("nan")
    phi2 = chi2 / n
    r, k = table.shape
    phi2corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    rcorr = r - ((r - 1) ** 2) / (n - 1)
    kcorr = k - ((k - 1) ** 2) / (n - 1)
    denom = min(kcorr - 1, rcorr - 1)
    if denom <= 0:
        return float("nan")
    return float(np.sqrt(phi2corr / denom))


def _categorical_counts(series: pd.Series) -> pd.Series:
    filled = series.copy()
    missing_mask = filled.isna()
    filled = filled.astype(object)
    filled[missing_mask] = "Missing"

    values = filled.value_counts(dropna=False)
    non_missing = values.drop(index="Missing", errors="ignore")

    try:
        order = sorted(non_missing.index, key=lambda value: float(value))
    except Exception:
        order = sorted(non_missing.index, key=lambda value: str(value))

    if "Missing" in values.index:
        order.append("Missing")
    return values.reindex(order)


def _format_mode(series: pd.Series) -> str:
    mode = series.mode(dropna=True)
    if mode.empty:
        return "N/A"
    value = mode.iloc[0]
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _feature_level(feature: str) -> int:
    for spec in NHANES_FEATURE_SPECS:
        if spec.name == feature:
            return spec.level
    raise KeyError(feature)


def _title_from_filename(name: str) -> str:
    return name.replace(".png", "").replace("_", " ").title()


if __name__ == "__main__":
    main()
