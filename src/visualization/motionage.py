"""Paper-style plots for MotionAge analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


SEX_LABELS = {
    1: "Male",
    2: "Female",
    "1": "Male",
    "2": "Female",
}

SEX_COLORS = {
    "Female": "#EE8A82",
    "Male": "#5AA6B3",
}

FEATURE_LABELS = {
    "chronological_age_baseline": "Chronological age",
    "motionage_raw": "MotionAge",
    "motionage_accel": "MotionAgeAccel",
    "stage1_probability": "Stage-1 probability",
    "stage1_logit": "Stage-1 logit",
}

FEATURE_COLORS = {
    "chronological_age_baseline": "#BDB8B2",
    "motionage_raw": "#BFD6E6",
    "motionage_accel": "#CDBEE8",
    "stage1_probability": "#E8B38E",
    "stage1_logit": "#D7C8A9",
}


def plot_motionage_mapping(
    diagnostics: pd.DataFrame,
    *,
    output_path: str | Path,
    representation_name: str = "MotionAge",
) -> Path:
    """Render the fitted MotionAge score-to-age mapping."""
    if diagnostics.empty:
        raise ValueError("Mapping diagnostics dataframe is empty.")

    fig, ax = plt.subplots(1, 1, figsize=(5.0, 4.1))
    _set_clean_style(fig)

    fit_points = diagnostics.copy()

    x_values = pd.concat(
        [
            fit_points["logit_probability"],
            fit_points["fitted_logit_probability"],
        ],
        axis=0,
        ignore_index=True,
    ).dropna()
    x_min = float(np.floor((x_values.min() - 0.25) * 2.0) / 2.0)
    x_max = float(np.ceil((x_values.max() + 0.25) * 2.0) / 2.0)
    y_min = float(fit_points["age_bin"].min() - 3.0)
    y_max = float(fit_points["age_bin"].max() + 3.0)

    _plot_motionage_panel(
        ax=ax,
        line_df=diagnostics,
        points_df=fit_points,
        panel_title="fitted",
    )

    ax.set_ylabel(f"{representation_name} (years)")
    ax.set_xlabel("Predicted value (logit probability)")
    ax.axvline(0.0, color="#B8B8B8", linestyle=":", linewidth=0.9, zorder=0)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.grid(False)

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(
            handles,
            labels,
            loc="upper left",
            frameon=False,
            fontsize=8.5,
            handlelength=1.6,
        )

    fig.suptitle(f"{representation_name} mapping", fontsize=12.5, y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return target


def plot_secondary_figure3_style(
    metrics_df: pd.DataFrame,
    *,
    output_path: str | Path,
    feature_order: list[str] | None = None,
    feature_labels: dict[str, str] | None = None,
) -> Path:
    """Render a paper-like AUROC comparison figure."""
    if metrics_df.empty:
        raise ValueError("Secondary evaluation metrics dataframe is empty.")

    if feature_order:
        ordered_names = [
            name for name in feature_order if name in set(metrics_df["feature_set"].tolist())
        ]
    else:
        ordered_names = [
            name
            for name in (
                "chronological_age_baseline",
                "motionage_raw",
                "motionage_accel",
                "stage1_probability",
                "stage1_logit",
            )
            if name in set(metrics_df["feature_set"].tolist())
        ]
    if not ordered_names:
        ordered_names = metrics_df["feature_set"].tolist()
    ordered = (
        metrics_df.set_index("feature_set")
        .loc[ordered_names]
        .reset_index()
        .copy()
    )

    xmin = 0.80
    xmax = 1.00

    fig, ax = plt.subplots(figsize=(7.0, 3.55))
    _set_clean_style(fig)

    y_positions = np.arange(len(ordered))[::-1]
    for idx, row in ordered.iterrows():
        feature_key = str(row["feature_set"])
        color = FEATURE_COLORS.get(feature_key, "#C8C8C8")
        auroc = float(row["test_auroc"])
        ci_lower = float(row["ci_lower"])
        ci_upper = float(row["ci_upper"])
        ax.barh(
            y_positions[idx],
            auroc - xmin,
            left=xmin,
            height=0.54,
            color=color,
            edgecolor="none",
            alpha=0.94,
        )
        ax.errorbar(
            auroc,
            y_positions[idx],
            xerr=np.array([[auroc - ci_lower], [ci_upper - auroc]]),
            fmt="none",
            ecolor="#404040",
            elinewidth=1.0,
            capsize=3,
            capthick=1.0,
            zorder=3,
        )

    merged_feature_labels = dict(FEATURE_LABELS)
    if feature_labels:
        merged_feature_labels.update(feature_labels)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([merged_feature_labels.get(name, name) for name in ordered["feature_set"]], fontsize=9.5)
    ax.set_xlim(xmin, xmax)
    ax.set_xlabel("AUROC", fontsize=10)
    ax.set_xticks(np.arange(xmin, xmax + 1e-8, 0.04))
    ax.set_title("60-month mortality prediction (test set)", fontsize=11, pad=8)
    ax.grid(axis="x", color="#E9E2D8", linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.text(
        xmin,
        len(ordered) - 0.12,
        "AUROC comparison",
        fontsize=10.8,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    ax.text(
        xmax,
        len(ordered) - 0.12,
        "95% CI",
        fontsize=8.5,
        ha="right",
        va="bottom",
        color="#555555",
    )

    fig.tight_layout()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return target


def plot_mapping_diagnostics(
    diagnostics: pd.DataFrame,
    *,
    output_path: str | Path,
    representation_name: str = "MotionAge",
) -> Path:
    """Plot age-bin representative probabilities and fitted curves on one axis."""
    if diagnostics.empty:
        raise ValueError("Mapping diagnostics dataframe is empty.")

    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    _set_clean_style(fig)

    for sex_value in _ordered_sexes(diagnostics):
        label = _sex_label(sex_value)
        color = SEX_COLORS[label]
        diag = diagnostics[diagnostics["sex_value"] == sex_value].sort_values("age_bin")
        if diag.empty:
            continue
        ax.scatter(
            diag["age_bin"],
            diag["representative_probability"],
            color=color,
            alpha=0.82,
            s=34,
            linewidths=0.0,
            label=f"{label} age-bin probability",
            zorder=2,
        )
        ax.plot(
            diag["age_bin"],
            diag["fitted_probability"],
            color=color,
            linewidth=2.0,
            label=f"{label} fitted curve",
            zorder=3,
        )

    ax.set_xlabel("Chronological age")
    ax.set_ylabel("Representative mortality probability")
    ax.set_title(f"{representation_name} mapping diagnostics")
    ax.set_ylim(-0.02, min(1.0, float(diagnostics["representative_probability"].max()) + 0.08))
    ax.grid(color="#E7E1DA", linewidth=0.8, alpha=0.8)
    ax.legend(frameon=False, fontsize=8.3, ncol=2, loc="upper left")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return target


def plot_motionage_vs_age(
    participants: pd.DataFrame,
    *,
    output_path: str | Path,
    representation_column: str = "MotionAge",
    representation_name: str = "MotionAge",
    age_column: str = "RIDAGEYR",
) -> Path:
    """Plot MotionAge against chronological age for fitted vs test partitions."""
    if participants.empty:
        raise ValueError("Participant dataframe is empty.")

    fig, ax = plt.subplots(figsize=(7, 5))
    _set_clean_style(fig)
    grouped_splits = {
        "fitted": participants[participants["split"].isin(["train", "validation"])].copy(),
        "test": participants[participants["split"] == "test"].copy(),
    }
    split_palette = {"fitted": "#6FAFC3", "test": "#C8A7D9"}
    display_targets = {"fitted": 2400, "test": 1400}
    display_notes: list[str] = []

    for split_name, split_df in grouped_splits.items():
        if split_df.empty:
            continue
        sampled_df, shown_fraction = _subsample_for_visual_density(
            split_df,
            max_points=display_targets.get(split_name, len(split_df)),
            random_seed=42,
        )
        ax.scatter(
            sampled_df[age_column],
            sampled_df[representation_column],
            alpha=0.38,
            s=18,
            color=split_palette.get(str(split_name), "#999999"),
            label=str(split_name),
            linewidths=0.0,
        )
        display_notes.append(
            f"{split_name}: {len(sampled_df):,}/{len(split_df):,} ({shown_fraction:.0%}) shown"
        )

    min_age = float(participants[age_column].min())
    max_age = float(participants[age_column].max())
    ax.plot([min_age, max_age], [min_age, max_age], linestyle="--", linewidth=1.2, color="#4A4A4A")
    ax.set_xlabel("Chronological age")
    ax.set_ylabel(representation_name)
    ax.set_title(f"{representation_name} vs chronological age")
    ax.legend(frameon=False)
    ax.grid(color="#E7E1DA", linewidth=0.8, alpha=0.8)
    ax.text(
        0.02,
        0.98,
        "Displayed for visual density\n" + "\n".join(display_notes),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.3,
        color="#4A4A4A",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "boxstyle": "round,pad=0.3"},
    )

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return target


def plot_motionage_accel_distribution(
    participants: pd.DataFrame,
    *,
    output_path: str | Path,
    accel_column: str = "MotionAgeAccel",
    representation_name: str = "MotionAge",
) -> Path:
    """Plot MotionAgeAccel distributions for fitted vs test."""
    if participants.empty:
        raise ValueError("Participant dataframe is empty.")

    fig, ax = plt.subplots(figsize=(7, 5))
    _set_clean_style(fig)
    grouped_splits = {
        "fitted": participants[participants["split"].isin(["train", "validation"])].copy(),
        "test": participants[participants["split"] == "test"].copy(),
    }
    split_palette = {"fitted": "#6FAFC3", "test": "#C8A7D9"}
    for split_name, split_df in grouped_splits.items():
        if split_df.empty:
            continue
        ax.hist(
            split_df[accel_column].dropna(),
            bins=30,
            alpha=0.50,
            color=split_palette.get(str(split_name), "#999999"),
            label=str(split_name),
        )
    ax.axvline(0.0, linestyle="--", linewidth=1.2, color="#4A4A4A")
    ax.set_xlabel(f"{representation_name}Accel")
    ax.set_ylabel("Participant count")
    ax.set_title(f"{representation_name}Accel distribution")
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#E7E1DA", linewidth=0.8, alpha=0.8)

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return target


def plot_cross_run_representation_auroc(
    summary_df: pd.DataFrame,
    *,
    output_path: str | Path,
    title: str,
    subtitle: str | None = None,
    xmin: float = 0.80,
    xmax: float = 1.00,
) -> Path:
    """Plot one AUROC bar per experiment group across multiple runs."""
    required = {"label", "test_auroc", "ci_lower", "ci_upper", "color"}
    missing = required.difference(summary_df.columns)
    if missing:
        raise KeyError(f"Cross-run summary is missing required columns: {sorted(missing)}")
    if summary_df.empty:
        raise ValueError("Cross-run summary dataframe is empty.")

    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    _set_clean_style(fig)

    ordered = summary_df.reset_index(drop=True).copy()
    y_positions = np.arange(len(ordered))[::-1]
    for idx, row in ordered.iterrows():
        auroc = float(row["test_auroc"])
        ci_lower = float(row["ci_lower"])
        ci_upper = float(row["ci_upper"])
        color = str(row["color"])
        ax.barh(
            y_positions[idx],
            auroc - xmin,
            left=xmin,
            height=0.54,
            color=color,
            edgecolor="none",
            alpha=0.96,
        )
        ax.errorbar(
            auroc,
            y_positions[idx],
            xerr=np.array([[auroc - ci_lower], [ci_upper - auroc]]),
            fmt="none",
            ecolor="#404040",
            elinewidth=1.0,
            capsize=3,
            capthick=1.0,
            zorder=3,
        )
        ax.text(
            min(xmax - 0.002, auroc + 0.003),
            y_positions[idx],
            f"{auroc:.3f}",
            va="center",
            ha="left",
            fontsize=8.7,
            color="#3E3E3E",
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(ordered["label"].tolist(), fontsize=9.5)
    ax.set_xlim(xmin, xmax)
    ax.set_xlabel("AUROC", fontsize=10)
    ax.set_xticks(np.arange(xmin, xmax + 1e-8, 0.04))
    ax.grid(axis="x", color="#E9E2D8", linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_title("")
    if subtitle:
        ax.text(
            0.0,
            1.02,
            subtitle,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.6,
            color="#5A5A5A",
        )

    fig.suptitle(title, fontsize=12.5, y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return target


def plot_experiment_family_auroc_pairs(
    summary_df: pd.DataFrame,
    *,
    output_path: str | Path,
    title: str,
    subtitle: str | None = None,
    xmin: float = 0.80,
    xmax: float = 1.00,
) -> Path:
    """Plot paired raw-stage1 vs AgeAccel AUROC per experiment group."""
    required = {"label", "metric", "auc", "ci_lower", "ci_upper", "color"}
    missing = required.difference(summary_df.columns)
    if missing:
        raise KeyError(f"Experiment-family summary is missing required columns: {sorted(missing)}")
    if summary_df.empty:
        raise ValueError("Experiment-family summary dataframe is empty.")

    row_records: list[dict[str, Any]] = []
    chronological_rows = summary_df[summary_df["metric"] == "chronological_age"].copy()
    if not chronological_rows.empty:
        row_records.append(
            {
                "label": str(chronological_rows.iloc[0]["label"]),
                "color": str(chronological_rows.iloc[0]["color"]),
                "raw": None,
                "accel": None,
                "chron": chronological_rows.iloc[0].to_dict(),
                "sort_value": float(chronological_rows.iloc[0]["auc"]),
            }
        )

    paired_df = summary_df[summary_df["metric"] != "chronological_age"].copy()
    for label, group in paired_df.groupby("label", sort=False):
        raw_row = group[group["metric"] == "raw_stage1"]
        accel_row = group[group["metric"] == "age_accel"]
        if raw_row.empty and accel_row.empty:
            continue
        raw_record = raw_row.iloc[0].to_dict() if not raw_row.empty else None
        accel_record = accel_row.iloc[0].to_dict() if not accel_row.empty else None
        color = str((raw_record or accel_record)["color"])
        sort_value = float((accel_record or raw_record)["auc"])
        row_records.append(
            {
                "label": str(label),
                "color": color,
                "raw": raw_record,
                "accel": accel_record,
                "chron": None,
                "sort_value": sort_value,
            }
        )

    ordered_rows = sorted(row_records, key=lambda row: (row["sort_value"], row["label"]))

    fig, ax = plt.subplots(figsize=(8.3, 5.5))
    _set_clean_style(fig)
    y_positions = np.arange(len(ordered_rows))[::-1]

    for y_pos, row in zip(y_positions, ordered_rows, strict=True):
        color = str(row["color"])
        raw = row["raw"]
        accel = row["accel"]
        chron = row["chron"]

        if raw is not None and accel is not None:
            ax.plot(
                [float(raw["auc"]), float(accel["auc"])],
                [y_pos, y_pos],
                color=color,
                linewidth=1.4,
                alpha=0.45,
                zorder=1,
            )

        if raw is not None:
            ax.errorbar(
                float(raw["auc"]),
                y_pos,
                xerr=np.array([[float(raw["auc"]) - float(raw["ci_lower"])], [float(raw["ci_upper"]) - float(raw["auc"])]]),
                fmt="o",
                markersize=6.2,
                color=color,
                markerfacecolor=color,
                markeredgecolor="white",
                markeredgewidth=0.8,
                ecolor=color,
                elinewidth=1.0,
                capsize=2.5,
                zorder=3,
            )

        if accel is not None:
            ax.errorbar(
                float(accel["auc"]),
                y_pos,
                xerr=np.array([[float(accel["auc"]) - float(accel["ci_lower"])], [float(accel["ci_upper"]) - float(accel["auc"])]]),
                fmt="s",
                markersize=6.6,
                color=color,
                markerfacecolor="white",
                markeredgecolor=color,
                markeredgewidth=1.6,
                ecolor=color,
                elinewidth=1.0,
                capsize=2.5,
                zorder=4,
            )

        if chron is not None:
            ax.errorbar(
                float(chron["auc"]),
                y_pos,
                xerr=np.array([[float(chron["auc"]) - float(chron["ci_lower"])], [float(chron["ci_upper"]) - float(chron["auc"])]]),
                fmt="D",
                markersize=6.8,
                color=color,
                markerfacecolor=color,
                markeredgecolor="white",
                markeredgewidth=0.8,
                ecolor=color,
                elinewidth=1.0,
                capsize=2.5,
                zorder=4,
            )

    ax.set_yticks(y_positions)
    ax.set_yticklabels([row["label"] for row in ordered_rows], fontsize=9.6)
    ax.set_xlim(xmin, xmax)
    ax.set_xlabel("AUROC", fontsize=10)
    ax.set_xticks(np.arange(xmin, xmax + 1e-8, 0.04))
    ax.grid(axis="x", color="#E9E2D8", linewidth=0.8)
    ax.grid(axis="y", visible=False)

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#666666", markeredgecolor="white", markersize=7, label="Raw stage-1"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="white", markeredgecolor="#666666", markeredgewidth=1.5, markersize=7, label="AgeAccel"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#666666", markeredgecolor="white", markersize=7, label="Chronological age"),
    ]
    ax.legend(
        handles=legend_handles,
        frameon=False,
        loc="lower right",
        fontsize=8.6,
        handletextpad=0.6,
    )

    if subtitle:
        ax.text(
            0.0,
            1.02,
            subtitle,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.6,
            color="#5A5A5A",
        )

    fig.suptitle(title, fontsize=12.5, y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return target


def plot_experiment_family_auroc_bars(
    summary_df: pd.DataFrame,
    *,
    output_path: str | Path,
    row_order: list[str],
    title: str,
    subtitle: str | None = None,
    xmin: float = 0.80,
    xmax: float = 1.00,
) -> Path:
    """Plot grouped horizontal bars for representative AUROC comparisons."""
    required = {"label", "metric", "auc", "ci_lower", "ci_upper", "color"}
    missing = required.difference(summary_df.columns)
    if missing:
        raise KeyError(f"Experiment-family summary is missing required columns: {sorted(missing)}")
    if summary_df.empty:
        raise ValueError("Experiment-family summary dataframe is empty.")

    labels_in_data = set(summary_df["label"].tolist())
    ordered_labels = [label for label in row_order if label in labels_in_data]
    remaining = [label for label in summary_df["label"].drop_duplicates().tolist() if label not in ordered_labels]
    ordered_labels.extend(remaining)

    rows: list[dict[str, Any]] = []
    for label in ordered_labels:
        group = summary_df[summary_df["label"] == label].copy()
        rows.append(
            {
                "label": label,
                "raw": group[group["metric"] == "raw_stage1"].iloc[0].to_dict()
                if not group[group["metric"] == "raw_stage1"].empty
                else None,
                "raw_age": group[group["metric"] == "raw_age"].iloc[0].to_dict()
                if not group[group["metric"] == "raw_age"].empty
                else None,
                "accel": group[group["metric"] == "age_accel"].iloc[0].to_dict()
                if not group[group["metric"] == "age_accel"].empty
                else None,
                "single": group[group["metric"].isin(["chronological_age", "single_bar"])].iloc[0].to_dict()
                if not group[group["metric"].isin(["chronological_age", "single_bar"])].empty
                else None,
                "color": str(group.iloc[0]["color"]),
            }
        )

    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    _set_clean_style(fig)

    y_positions = np.arange(len(rows))[::-1]
    bar_height = 0.22
    raw_offset = -0.24
    raw_age_offset = 0.0
    accel_offset = 0.24

    for y_pos, row in zip(y_positions, rows, strict=True):
        color = row["color"]
        raw = row["raw"]
        raw_age = row["raw_age"]
        accel = row["accel"]
        single = row["single"]

        if single is not None:
            auc = float(single["auc"])
            ax.barh(
                y_pos,
                auc - xmin,
                left=xmin,
                height=0.42,
                color=color,
                edgecolor="none",
                alpha=0.95,
                zorder=2,
            )
            ax.errorbar(
                auc,
                y_pos,
                xerr=np.array([[auc - float(single["ci_lower"])], [float(single["ci_upper"]) - auc]]),
                fmt="none",
                ecolor="#3F3F3F",
                elinewidth=1.0,
                capsize=3,
                capthick=1.0,
                zorder=4,
            )
            continue

        if raw is not None:
            auc = float(raw["auc"])
            ax.barh(
                y_pos + raw_offset,
                auc - xmin,
                left=xmin,
                height=bar_height,
                color=color,
                edgecolor="none",
                alpha=0.95,
                zorder=2,
            )
            ax.errorbar(
                auc,
                y_pos + raw_offset,
                xerr=np.array([[auc - float(raw["ci_lower"])], [float(raw["ci_upper"]) - auc]]),
                fmt="none",
                ecolor="#3F3F3F",
                elinewidth=1.0,
                capsize=3,
                capthick=1.0,
                zorder=4,
            )

        if raw_age is not None:
            auc = float(raw_age["auc"])
            ax.barh(
                y_pos + raw_age_offset,
                auc - xmin,
                left=xmin,
                height=bar_height,
                color=color,
                edgecolor=color,
                linewidth=1.0,
                alpha=0.22,
                zorder=2.5,
            )
            ax.errorbar(
                auc,
                y_pos + raw_age_offset,
                xerr=np.array([[auc - float(raw_age["ci_lower"])], [float(raw_age["ci_upper"]) - auc]]),
                fmt="none",
                ecolor="#3F3F3F",
                elinewidth=1.0,
                capsize=3,
                capthick=1.0,
                zorder=4,
            )

        if accel is not None:
            auc = float(accel["auc"])
            ax.barh(
                y_pos + accel_offset,
                auc - xmin,
                left=xmin,
                height=bar_height,
                color=color,
                edgecolor=color,
                linewidth=1.1,
                alpha=0.38,
                hatch="////",
                zorder=3,
            )
            ax.errorbar(
                auc,
                y_pos + accel_offset,
                xerr=np.array([[auc - float(accel["ci_lower"])], [float(accel["ci_upper"]) - auc]]),
                fmt="none",
                ecolor="#3F3F3F",
                elinewidth=1.0,
                capsize=3,
                capthick=1.0,
                zorder=4,
            )

    ax.set_yticks(y_positions)
    ax.set_yticklabels([row["label"] for row in rows], fontsize=9.5)
    ax.set_xlim(xmin, xmax)
    ax.set_xlabel("AUROC", fontsize=10)
    ax.set_xticks(np.arange(xmin, xmax + 1e-8, 0.04))
    ax.grid(axis="x", color="#E9E2D8", linewidth=0.8)
    ax.grid(axis="y", visible=False)

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor="#7A7A7A", edgecolor="none", alpha=0.95, label=r"P$_1$+A+S"),
        plt.Rectangle((0, 0), 1, 1, facecolor="#7A7A7A", edgecolor="#7A7A7A", alpha=0.22, label="MA+S"),
        plt.Rectangle((0, 0), 1, 1, facecolor="#7A7A7A", edgecolor="#7A7A7A", alpha=0.38, hatch="////", label="AA+A+S"),
    ]
    ax.legend(
        handles=legend_handles,
        frameon=False,
        loc="lower right",
        fontsize=8.5,
    )

    if subtitle:
        ax.text(
            0.0,
            1.02,
            subtitle,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.6,
            color="#5A5A5A",
        )

    fig.suptitle(title, fontsize=12.5, y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return target


def _plot_motionage_panel(
    *,
    ax: plt.Axes,
    line_df: pd.DataFrame,
    points_df: pd.DataFrame,
    panel_title: str,
) -> None:
    sex_order = _ordered_sexes(line_df)
    for idx, sex_value in enumerate(sex_order):
        label = _sex_label(sex_value)
        color = SEX_COLORS[label]
        line = line_df[line_df["sex_value"] == sex_value].sort_values("age_bin")
        pts = points_df[points_df["sex_value"] == sex_value].sort_values("age_bin")
        if pts.empty or line.empty:
            continue
        ax.scatter(
            pts["logit_probability"],
            pts["age_bin"],
            color=color,
            alpha=0.88,
            s=34,
            linewidths=0.0,
            label=label if idx < 2 else None,
            zorder=2,
        )

        ax.plot(
            line["fitted_logit_probability"],
            line["age_bin"],
            color=color,
            linewidth=2.0,
            zorder=3,
        )

    ax.set_title(panel_title, fontsize=10)


def _subsample_for_visual_density(
    df: pd.DataFrame,
    *,
    max_points: int,
    random_seed: int,
) -> tuple[pd.DataFrame, float]:
    if len(df) <= max_points:
        return df.copy(), 1.0
    sampled = df.sample(n=max_points, random_state=random_seed).copy()
    return sampled, max_points / float(len(df))


def _ordered_sexes(df: pd.DataFrame) -> list[Any]:
    values = df["sex_value"].drop_duplicates().tolist()
    return sorted(values, key=lambda value: (_sex_label(value) != "Female", _sex_label(value)))


def _sex_label(value: Any) -> str:
    label = SEX_LABELS.get(value)
    if label is not None:
        return label
    return str(value)


def _set_clean_style(fig: plt.Figure) -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
        }
    )
    fig.patch.set_facecolor("white")
