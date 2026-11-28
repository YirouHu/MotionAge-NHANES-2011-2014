"""Generate an HTML summary report for a gru_mortstat covariates late-fusion tuning run.

Usage:
    uv run python scripts/reports/experiments/gru_mortstat_covariates_latefusion_report.py
    uv run python scripts/reports/experiments/gru_mortstat_covariates_latefusion_report.py \
        --tuning-dir experiments/gru_mortstat_covariates_60m/core_v1/<variant_dir>/<run_dir>
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from scripts.reports.experiments.gru_mortstat_tuning_report import (
    build_loss_curve_chart,
    build_pr_curve_chart,
    build_research_progress_chart,
    build_single_metric_curve_chart,
    build_threshold_candidate_rows,
    build_threshold_operating_rows,
    build_threshold_sweep_chart,
    ensure_study_plots,
    fig_to_base64,
    fmt_num,
    img_file_to_base64,
    load_json,
    load_probability_metrics,
    load_state_counts,
    load_threshold_artifacts,
    load_topk_summary,
    load_trial_bundle,
    load_yaml,
    resolve_latest_tuning_dir,
    resolve_research_trial,
)

DEFAULT_BASELINE_TUNING_ROOT = "experiments/gru_mortstat_60m/scratch_tuning"


@dataclass(frozen=True)
class ReportFlavor:
    mode: str
    title: str
    default_tuning_root: str
    default_output_filename: str
    model_display_title: str
    model_display_lower: str
    plot_label: str
    lift_table_header: str
    run_summary_note: str
    next_steps: tuple[str, ...]


REPORT_FLAVORS: dict[str, ReportFlavor] = {
    "late_fusion": ReportFlavor(
        mode="late_fusion",
        title="GRU Mortstat Covariates 60M Late-Fusion Scratch Report",
        default_tuning_root="experiments/gru_mortstat_covariates_60m/core_v1/level1_latefusion_scratch",
        default_output_filename="gru_mortstat_covariates_60m_latefusion_summary.html",
        model_display_title="Late-Fusion",
        model_display_lower="late-fusion",
        plot_label="Late fusion",
        lift_table_header="Late-fusion Test",
        run_summary_note=(
            "This run is aligned to the completed wearable-only <code>gru_mortstat</code> winner: "
            "same split, same windowing, same wearable backbone shape. "
            "The tuning sweep only opens the late-fusion covariate branch and optimizer settings."
        ),
        next_steps=(
            "Run the matched residual-fusion study under the same split, backbone, and covariate set.",
            "Run the corrected residual warm-start branch from the wearable-only <code>gru_mortstat</code> winner.",
            "If interpretation beyond age is needed, add an explicit no-age covariate ablation or age-only comparator in the same report family.",
        ),
    ),
    "residual": ReportFlavor(
        mode="residual",
        title="GRU Mortstat Covariates 60M Residual-Fusion Scratch Report",
        default_tuning_root="experiments/gru_mortstat_covariates_60m/core_v1/level1_residual_fusion_scratch",
        default_output_filename="gru_mortstat_covariates_60m_residual_summary.html",
        model_display_title="Residual-Fusion",
        model_display_lower="residual-fusion",
        plot_label="Residual fusion",
        lift_table_header="Residual-fusion Test",
        run_summary_note=(
            "This run is aligned to the completed wearable-only <code>gru_mortstat</code> winner: "
            "same split, same windowing, same wearable backbone shape. "
            "The tuning sweep only opens the residual-fusion covariate branch and optimizer settings."
        ),
        next_steps=(
            "Compare the residual winner directly against the matched late-fusion winner under the same split, backbone, and covariate set.",
            "If the residual branch remains competitive, test a residual warm-start branch from the wearable-only <code>gru_mortstat</code> winner.",
            "If interpretation beyond age is needed, add an explicit no-age covariate ablation or age-only comparator in the same report family.",
        ),
    ),
}


def format_selected_levels(levels: Any) -> str:
    """Format selected NHANES levels as a compact label like L1 or L1+2."""
    if levels is None:
        return "unspecified"

    if isinstance(levels, (int, str)):
        raw_levels = [levels]
    else:
        raw_levels = list(levels)

    normalized: list[int] = []
    for raw_level in raw_levels:
        level = int(raw_level)
        if level not in normalized:
            normalized.append(level)

    if not normalized:
        return "unspecified"
    return "L" + "+".join(str(level) for level in normalized)


def load_completed_trials(tuning_dir: Path) -> pd.DataFrame:
    df = pd.DataFrame(load_json(tuning_dir / "tuning_summary.json"))
    if df.empty:
        raise ValueError(f"Completed-trial summary is empty in {tuning_dir}")
    return df.sort_values("objective_value", ascending=False).reset_index(drop=True)


def enrich_completed_trials(tuning_dir: Path, tuning_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in tuning_df.to_dict(orient="records"):
        trial = int(row["trial"])
        best_epoch = int(row["best_epoch"])
        train_log = pd.read_csv(tuning_dir / f"trial_{trial}" / "metrics" / "training_log.csv")
        epoch_row = train_log.loc[train_log["epoch"] == best_epoch]
        if epoch_row.empty:
            epoch_row = train_log.iloc[[-1]]
        epoch_record = epoch_row.iloc[0].to_dict()
        merged = dict(row)
        merged["val_auroc"] = float(epoch_record.get("val_auroc", float("nan")))
        merged["val_logloss"] = float(epoch_record.get("val_logloss", row.get("val_logloss", float("nan"))))
        rows.append(merged)
    return pd.DataFrame(rows).sort_values("objective_value", ascending=False).reset_index(drop=True)


def enrich_topk_with_metrics(topk_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in topk_df.to_dict(orient="records"):
        metrics = load_json(Path(str(row["metrics_file"])))
        row = dict(row)
        row["val_auroc"] = float(metrics["val"]["auroc"])
        row["val_logloss"] = float(metrics["val"]["logloss"])
        row["test_brier"] = float(metrics["test"]["brier"])
        row["test_balanced_accuracy"] = float(metrics["test"]["balanced_accuracy"])
        rows.append(row)
    return pd.DataFrame(rows).sort_values("rank").reset_index(drop=True)


def resolve_default_baseline_metrics_path(repo_root: Path) -> Path:
    tuning_dir = resolve_latest_tuning_dir((repo_root / DEFAULT_BASELINE_TUNING_ROOT).resolve())
    selection_summary = None
    for filename in ("binary_model_selection_summary.json", "posthoc_model_selection_summary.json"):
        candidate = tuning_dir / filename
        if candidate.exists():
            selection_summary = load_json(candidate)
            break

    if selection_summary is not None and "analysis_trial" in selection_summary:
        trial_number = int(selection_summary["analysis_trial"])
    else:
        topk_df = load_topk_summary(tuning_dir)
        trial_number = int(topk_df.iloc[0]["trial"])

    baseline_metrics = tuning_dir / f"trial_{trial_number}" / "metrics" / "final_metrics_eval_only.json"
    if not baseline_metrics.exists():
        raise FileNotFoundError(f"Baseline metrics file does not exist: {baseline_metrics}")
    return baseline_metrics


def build_baseline_lift_chart(baseline: dict[str, Any], multimodal: dict[str, Any], comparison_label: str) -> str:
    metrics = [
        ("AUROC", "auroc", False),
        ("AUPRC", "auprc", False),
        ("Logloss", "logloss", True),
        ("Brier", "brier", True),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.1))
    colors = ["#8fa8b2", "#0a6e8a"]

    for ax, (title, key, lower_better) in zip(axes, metrics):
        values = [float(baseline["test"][key]), float(multimodal["test"][key])]
        ax.bar(["Wearable-only", comparison_label], values, color=colors, width=0.6)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        if lower_better:
            best_idx = int(np.argmin(values))
        else:
            best_idx = int(np.argmax(values))
        ax.text(best_idx, values[best_idx], f"{values[best_idx]:.4f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Test-Set Lift vs Wearable-Only Baseline", y=1.02, fontsize=14)
    fig.tight_layout()
    return fig_to_base64(fig)


def build_topk_metrics_chart(topk_df: pd.DataFrame) -> str:
    labels = [f"Trial {int(row.trial)}" for row in topk_df.itertuples()]
    x = np.arange(len(labels))
    width = 0.36

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].bar(x - width / 2, topk_df["val_auroc"].values, width=width, color="#0a6e8a", label="Validation")
    axes[0].bar(x + width / 2, topk_df["test_auroc"].values, width=width, color="#2a9d8f", label="Test")
    axes[0].set_title("AUROC")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].bar(x - width / 2, topk_df["val_auprc"].values, width=width, color="#fb8500", label="Validation")
    axes[1].bar(x + width / 2, topk_df["test_auprc"].values, width=width, color="#ef476f", label="Test")
    axes[1].set_title("AUPRC")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=15)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8)

    axes[2].bar(x - width / 2, topk_df["val_logloss"].values, width=width, color="#adb5bd", label="Validation")
    axes[2].bar(x + width / 2, topk_df["test_logloss"].values, width=width, color="#6a4c93", label="Test")
    axes[2].set_title("Logloss")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=15)
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    return fig_to_base64(fig)


def build_topk_val_test_chart(topk_df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    axes[0].scatter(topk_df["val_auroc"], topk_df["test_auroc"], color="#0a6e8a", s=60)
    for row in topk_df.itertuples():
        axes[0].annotate(f"T{int(row.trial)}", (row.val_auroc, row.test_auroc), xytext=(5, 5), textcoords="offset points")
    lo0 = min(topk_df["val_auroc"].min(), topk_df["test_auroc"].min()) - 0.002
    hi0 = max(topk_df["val_auroc"].max(), topk_df["test_auroc"].max()) + 0.002
    axes[0].plot([lo0, hi0], [lo0, hi0], linestyle="--", color="#adb5bd", linewidth=1)
    axes[0].set_xlabel("Validation AUROC")
    axes[0].set_ylabel("Test AUROC")
    axes[0].set_title("Top-3 Validation vs Test AUROC")
    axes[0].grid(alpha=0.25)

    axes[1].scatter(topk_df["val_auprc"], topk_df["test_auprc"], color="#fb8500", s=60)
    for row in topk_df.itertuples():
        axes[1].annotate(f"T{int(row.trial)}", (row.val_auprc, row.test_auprc), xytext=(5, 5), textcoords="offset points")
    lo1 = min(topk_df["val_auprc"].min(), topk_df["test_auprc"].min()) - 0.005
    hi1 = max(topk_df["val_auprc"].max(), topk_df["test_auprc"].max()) + 0.005
    axes[1].plot([lo1, hi1], [lo1, hi1], linestyle="--", color="#adb5bd", linewidth=1)
    axes[1].set_xlabel("Validation AUPRC")
    axes[1].set_ylabel("Test AUPRC")
    axes[1].set_title("Top-3 Validation vs Test AUPRC")
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    return fig_to_base64(fig)


def _draw_box_with_points(ax: plt.Axes, df: pd.DataFrame, col: str, title: str) -> None:
    grouped: list[np.ndarray] = []
    labels: list[str] = []
    for value, sub in sorted(df.groupby(col), key=lambda item: str(item[0])):
        labels.append(str(value))
        grouped.append(sub["objective_value"].values)

    ax.boxplot(grouped, tick_labels=labels, patch_artist=True, boxprops={"facecolor": "#d9eef7"})
    rng = np.random.default_rng(42)
    for idx, values in enumerate(grouped, start=1):
        jitter = rng.normal(0.0, 0.04, size=len(values))
        ax.scatter(np.full(len(values), idx) + jitter, values, color="#0a6e8a", alpha=0.75, s=20)
    ax.set_title(title)
    ax.set_ylabel("Validation AUPRC")
    ax.grid(axis="y", alpha=0.2)


def build_categorical_effects_chart(tuning_df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    specs = [
        ("model.covariate_hidden_dim", "covariate_hidden_dim"),
        ("model.covariate_output_dim", "covariate_output_dim"),
        ("model.fusion_hidden_dim", "fusion_hidden_dim"),
    ]
    for ax, (column, title) in zip(axes, specs):
        _draw_box_with_points(ax, tuning_df, column, title)
        ax.set_xlabel(column)
    fig.suptitle("Categorical Hyperparameters vs Validation AUPRC", y=1.02, fontsize=14)
    fig.tight_layout()
    return fig_to_base64(fig)


def build_continuous_effects_chart(tuning_df: pd.DataFrame, best_trial: int) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    specs = [
        ("model.fusion_dropout", False, "fusion_dropout"),
        ("training.learning_rate", True, "learning_rate"),
        ("training.weight_decay", True, "weight_decay"),
    ]
    best_row = tuning_df.loc[tuning_df["trial"] == best_trial].iloc[0]

    for ax, (column, use_log, title) in zip(axes, specs):
        ax.scatter(tuning_df[column], tuning_df["objective_value"], alpha=0.8, s=30, color="#0a6e8a")
        ax.scatter(
            [best_row[column]],
            [best_row["objective_value"]],
            s=120,
            marker="*",
            color="#ef476f",
            label="Winner",
            zorder=5,
        )
        if use_log:
            ax.set_xscale("log")
        ax.set_xlabel(column)
        ax.set_ylabel("Validation AUPRC")
        ax.set_title(f"{title} vs AUPRC")
        ax.grid(alpha=0.2)
        ax.legend(loc="best")

    fig.tight_layout()
    return fig_to_base64(fig)


def infer_metric_ylim(
    values: pd.Series,
    *,
    floor: float | None = None,
    ceil: float | None = None,
    pad_fraction: float = 0.18,
    min_pad: float = 0.01,
    min_span: float = 0.06,
) -> tuple[float, float]:
    finite = pd.to_numeric(values, errors="coerce").dropna()
    if finite.empty:
        return (0.0, 1.0) if floor is not None and ceil is not None else (0.0, 0.1)

    low = float(finite.min())
    high = float(finite.max())
    span = max(high - low, min_span)
    pad = max(span * pad_fraction, min_pad)
    lo = low - pad
    hi = high + pad
    if floor is not None:
        lo = max(floor, lo)
    if ceil is not None:
        hi = min(ceil, hi)
    if hi <= lo:
        hi = lo + max(min_span, min_pad * 2)
        if ceil is not None:
            hi = min(ceil, hi)
        if floor is not None and hi <= lo:
            lo = max(floor, hi - max(min_span, min_pad * 2))
    return (lo, hi)


def build_topk_rows(topk_df: pd.DataFrame) -> str:
    rows: list[str] = []
    for row in topk_df.itertuples():
        rows.append(
            "<tr>"
            f"<td>{int(row.rank)}</td>"
            f"<td>{int(row.trial)}</td>"
            f"<td>{float(row.val_auroc):.4f}</td>"
            f"<td>{float(row.val_auprc):.4f}</td>"
            f"<td>{float(row.test_auroc):.4f}</td>"
            f"<td>{float(row.test_auprc):.4f}</td>"
            f"<td>{float(row.test_logloss):.4f}</td>"
            f"<td>{float(row.selected_threshold):.4f}</td>"
            "</tr>"
        )
    return "".join(rows)


def build_completed_rows(tuning_df: pd.DataFrame) -> str:
    rows: list[str] = []
    sorted_df = tuning_df.sort_values(["objective_value", "val_auroc"], ascending=[False, False])
    for _, row in sorted_df.iterrows():
        rows.append(
            "<tr>"
            f"<td>{int(row['trial'])}</td>"
            f"<td>{float(row['objective_value']):.4f}</td>"
            f"<td>{float(row['val_auroc']):.4f}</td>"
            f"<td>{float(row['val_logloss']):.4f}</td>"
            f"<td>{int(row['model.covariate_hidden_dim'])}</td>"
            f"<td>{int(row['model.covariate_output_dim'])}</td>"
            f"<td>{int(row['model.fusion_hidden_dim'])}</td>"
            f"<td>{float(row['model.fusion_dropout']):.4f}</td>"
            f"<td>{float(row['training.learning_rate']):.2e}</td>"
            f"<td>{float(row['training.weight_decay']):.2e}</td>"
            "</tr>"
        )
    return "".join(rows)


def summarize_insights(
    tuning_df: pd.DataFrame,
    topk_df: pd.DataFrame,
    best_metrics: dict[str, Any],
    baseline_metrics: dict[str, Any],
    flavor: ReportFlavor,
    level_label: str,
    threshold_comparison: dict[str, Any] | None = None,
) -> list[str]:
    insights: list[str] = []
    winner = tuning_df.iloc[0]
    test = best_metrics["test"]
    val = best_metrics["val"]
    baseline_test = baseline_metrics["test"]

    insights.append(
        f"{flavor.model_display_title} {level_label} covariates materially improve over the wearable-only baseline on the held-out test set: "
        f"AUROC {float(baseline_test['auroc']):.4f} -> {float(test['auroc']):.4f}, "
        f"AUPRC {float(baseline_test['auprc']):.4f} -> {float(test['auprc']):.4f}, "
        f"logloss {float(baseline_test['logloss']):.4f} -> {float(test['logloss']):.4f}."
    )

    gap = float(val["auprc"]) - float(test["auprc"])
    insights.append(
        f"The official winner is trial {int(winner['trial'])} with val AUPRC {float(val['auprc']):.4f}; "
        f"the validation-to-test AUPRC gap is {gap:+.4f}, which is small relative to the absolute gain over wearable-only."
    )

    top_test = topk_df.sort_values("test_auprc", ascending=False).iloc[0]
    if int(top_test["trial"]) != int(winner["trial"]):
        insights.append(
            f"Trial {int(top_test['trial'])} has the best test AUPRC among the post-evaluated top-3 "
            f"({float(top_test['test_auprc']):.4f}), but selection should remain with trial {int(winner['trial'])} because ranking is based on validation AUPRC."
        )

    mode_hidden = tuning_df.groupby("model.covariate_hidden_dim")["objective_value"].mean().sort_values(ascending=False)
    mode_out = tuning_df.groupby("model.covariate_output_dim")["objective_value"].mean().sort_values(ascending=False)
    mode_fusion = tuning_df.groupby("model.fusion_hidden_dim")["objective_value"].mean().sort_values(ascending=False)
    insights.append(
        f"The best-performing region is fairly concentrated: covariate_hidden_dim={int(mode_hidden.index[0])}, "
        f"covariate_output_dim={int(mode_out.index[0])}, and fusion_hidden_dim={int(mode_fusion.index[0])} all lead the mean completed-trial AUPRC."
    )

    if threshold_comparison is not None:
        bacc_block = threshold_comparison.get("threshold_selection_results", {}).get("balanced_accuracy")
        f1_block = threshold_comparison.get("threshold_selection_results", {}).get("f1")
        if bacc_block is not None and f1_block is not None:
            insights.append(
                f"Threshold sensitivity remains modest for the winner: "
                f"threshold@max_balanced_accuracy={float(bacc_block['threshold']):.4f} "
                f"versus threshold@max_f1={float(f1_block['threshold']):.4f}."
            )

    insights.append(
        f"This multimodal model includes RIDAGEYR in the static branch. The gain is therefore evidence that the {flavor.model_display_lower} mortality model is strong, not evidence that wearable data alone explains the improvement."
    )
    return insights


def build_html(
    *,
    tuning_dir: Path,
    output_path: Path,
    flavor: ReportFlavor,
    best_trial: int,
    best_config: dict[str, Any],
    best_metrics: dict[str, Any],
    baseline_metrics: dict[str, Any],
    static_artifact: dict[str, Any],
    best_train_df: pd.DataFrame,
    tuning_df: pd.DataFrame,
    topk_df: pd.DataFrame,
    state_counts: Counter[str],
    charts: dict[str, str],
    insights: list[str],
    threshold_comparison: dict[str, Any] | None,
    threshold_sweep_df: pd.DataFrame | None,
) -> str:
    def embed_img(key: str, alt: str) -> str:
        data = charts.get(key, "")
        if not data:
            return f'<div class="missing">Missing chart: {alt}</div>'
        return f'<img src="data:image/png;base64,{data}" alt="{alt}" />'

    selected_levels = static_artifact.get("selected_feature_levels", best_config["data"]["covariates"].get("levels", []))
    level_label = format_selected_levels(selected_levels)
    coverage = static_artifact.get("participants_with_any_covariate", {})
    coverage_text = f"{coverage.get('train', 'N/A')} / {coverage.get('val', 'N/A')} / {coverage.get('test', 'N/A')}"
    report_title = flavor.title if level_label == "unspecified" else f"{flavor.title} ({level_label})"
    train = best_metrics["train"]
    val = best_metrics["val"]
    test = best_metrics["test"]
    baseline_test = baseline_metrics["test"]
    total_trials = int(sum(state_counts.values()))
    complete_trials = int(state_counts.get("COMPLETE", len(tuning_df)))
    pruned_trials = int(state_counts.get("PRUNED", 0))
    best_epoch = int(best_train_df.loc[best_train_df["val_auprc"].idxmax(), "epoch"])
    auprc_gap = float(val["auprc"]) - float(test["auprc"])
    threshold_origin_metric = "N/A"
    if threshold_comparison is not None:
        threshold_origin_metric = str(
            threshold_comparison.get("selection_context", {}).get("original_threshold_metric_in_run", "N/A")
        )

    seq_len = int(best_config["windowing"]["seq_len"])
    stride = float(best_config["windowing"]["stride_ratio"])
    hidden = int(best_config["model"]["hidden_size"])
    layers = int(best_config["model"]["num_layers"])
    dropout = float(best_config["model"]["dropout"])
    cov_hidden = int(best_config["model"]["covariate_hidden_dim"])
    cov_out = int(best_config["model"]["covariate_output_dim"])
    fusion_hidden = int(best_config["model"]["fusion_hidden_dim"])
    fusion_dropout = float(best_config["model"]["fusion_dropout"])
    lr = float(best_config["training"]["learning_rate"])
    wd = float(best_config["training"]["weight_decay"])
    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    delta_test_auroc = float(test["auroc"]) - float(baseline_test["auroc"])
    delta_test_auprc = float(test["auprc"]) - float(baseline_test["auprc"])
    delta_test_logloss = float(test["logloss"]) - float(baseline_test["logloss"])
    delta_test_brier = float(test["brier"]) - float(baseline_test["brier"])

    insights_html = "".join(f"<li>{item}</li>" for item in insights)
    topk_rows = build_topk_rows(topk_df)
    completed_rows = build_completed_rows(tuning_df)
    threshold_operating_rows = build_threshold_operating_rows(threshold_comparison)
    threshold_candidate_rows = build_threshold_candidate_rows(threshold_sweep_df)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{report_title}</title>
  <style>
    :root {{
      --bg: #f4f7fb;
      --card: #ffffff;
      --text: #13243a;
      --muted: #5b6f87;
      --line: #dbe6ef;
      --accent: #0a6e8a;
      --accent2: #fb8500;
      --accent3: #2a9d8f;
      --warn: #ef476f;
      --shadow: 0 6px 20px rgba(0, 0, 0, 0.08);
      --radius: 14px;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: radial-gradient(circle at 15% 0%, #e8f3ff 0%, #f4f7fb 44%, #f7f9fc 100%);
      color: var(--text);
      font-family: "Avenir Next", "Segoe UI", "Helvetica Neue", Arial, sans-serif;
      line-height: 1.6;
    }}
    .hero {{
      background: linear-gradient(130deg, #0a6e8a, #1f5d8b 60%, #2a9d8f);
      color: white;
      padding: 40px 24px 34px;
    }}
    .hero-wrap {{
      max-width: 1180px;
      margin: 0 auto;
    }}
    .hero h1 {{
      margin: 0 0 10px 0;
      font-size: 2rem;
    }}
    .hero p {{
      margin: 4px 0;
      opacity: 0.96;
    }}
    .container {{
      max-width: 1180px;
      margin: 0 auto;
      padding: 22px 16px 40px;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 12px;
      margin-top: -26px;
      margin-bottom: 18px;
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      padding: 16px;
    }}
    .kpi-number {{
      font-size: 1.5rem;
      font-weight: 700;
      color: var(--accent);
    }}
    .kpi-label {{
      color: var(--muted);
      font-size: 0.85rem;
      margin-top: 4px;
    }}
    .section {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      padding: 20px;
      margin-top: 14px;
    }}
    h2 {{
      margin: 0 0 12px 0;
      font-size: 1.26rem;
      border-bottom: 2px solid #d9eef7;
      padding-bottom: 8px;
    }}
    h3 {{
      margin: 14px 0 10px 0;
      font-size: 1.02rem;
    }}
    p {{ margin: 8px 0; }}
    .row {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 14px;
      align-items: start;
    }}
    .wide-chart {{
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 12px;
      background: #fbfdff;
      margin-bottom: 14px;
    }}
    .chart-card {{
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 12px;
      background: #fbfdff;
    }}
    .note {{
      background: #eef7fb;
      border-left: 4px solid var(--accent);
      padding: 10px 12px;
      border-radius: 8px;
      margin: 10px 0;
    }}
    .warn {{
      background: #fff3f5;
      border-left: 4px solid var(--warn);
    }}
    img {{
      width: 100%;
      border-radius: 10px;
      border: 1px solid var(--line);
      background: white;
    }}
    .missing {{
      background: #fff2f2;
      border: 1px dashed #ff9696;
      border-radius: 8px;
      padding: 16px;
      color: #933;
      font-size: 0.9rem;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin-top: 10px;
      font-size: 0.92rem;
    }}
    th, td {{
      border-bottom: 1px solid var(--line);
      padding: 8px 10px;
      text-align: left;
      vertical-align: top;
    }}
    th {{
      background: #edf6fb;
      font-weight: 700;
    }}
    code {{
      background: #eef3f8;
      border: 1px solid #dde6f0;
      border-radius: 6px;
      padding: 1px 5px;
    }}
    .footer {{
      margin-top: 18px;
      color: var(--muted);
      font-size: 0.84rem;
      text-align: center;
    }}
    @media (max-width: 960px) {{
      .row {{
        grid-template-columns: 1fr;
      }}
    }}
  </style>
</head>
<body>
  <div class="hero">
    <div class="hero-wrap">
      <h1>{report_title}</h1>
      <p>Run: <code>{tuning_dir}</code></p>
      <p>Generated: {generated}</p>
      <p>Output: <code>{output_path}</code></p>
    </div>
  </div>

  <div class="container">
    <div class="kpi-grid">
      <div class="card"><div class="kpi-number">#{best_trial}</div><div class="kpi-label">Winner Trial</div></div>
      <div class="card"><div class="kpi-number">{fmt_num(val['auprc'])}</div><div class="kpi-label">Winner Val AUPRC</div></div>
      <div class="card"><div class="kpi-number">{fmt_num(test['auroc'])}</div><div class="kpi-label">Winner Test AUROC</div></div>
      <div class="card"><div class="kpi-number">{fmt_num(test['auprc'])}</div><div class="kpi-label">Winner Test AUPRC</div></div>
      <div class="card"><div class="kpi-number">{fmt_num(delta_test_auprc, 4)}</div><div class="kpi-label">Test AUPRC Lift vs Wearable</div></div>
      <div class="card"><div class="kpi-number">{fmt_num(delta_test_auroc, 4)}</div><div class="kpi-label">Test AUROC Lift vs Wearable</div></div>
      <div class="card"><div class="kpi-number">{complete_trials}/{total_trials}</div><div class="kpi-label">Completed Trials</div></div>
      <div class="card"><div class="kpi-number">{pruned_trials}</div><div class="kpi-label">Pruned Trials</div></div>
    </div>

    <div class="section">
      <h2>1. Run Summary</h2>
      <table>
        <tr><th>Item</th><th>Value</th></tr>
        <tr><td>Model family</td><td><code>gru_covariates_binary</code> with <code>prediction_mode={flavor.mode}</code></td></tr>
        <tr><td>Selection metric</td><td><code>val_auprc</code></td></tr>
        <tr><td>Winner generalization gap</td><td>{auprc_gap:+.4f} (val AUPRC - test AUPRC)</td></tr>
        <tr><td>Best epoch</td><td>{best_epoch}</td></tr>
        <tr><td>Wearable backbone</td><td><code>seq_len={seq_len}</code>, <code>stride_ratio={stride}</code>, <code>hidden={hidden}</code>, <code>layers={layers}</code>, <code>dropout={dropout:.3f}</code></td></tr>
        <tr><td>Selected covariate levels</td><td><code>{level_label}</code></td></tr>
        <tr><td>Covariate branch</td><td><code>cov_hidden={cov_hidden}</code>, <code>cov_out={cov_out}</code>, <code>fusion_hidden={fusion_hidden}</code>, <code>fusion_dropout={fusion_dropout:.3f}</code></td></tr>
        <tr><td>Optimizer</td><td><code>lr={lr:.3e}</code>, <code>weight_decay={wd:.3e}</code></td></tr>
        <tr><td>Original threshold metric in run</td><td><code>{threshold_origin_metric}</code></td></tr>
      </table>
      <div class="note">
        {flavor.run_summary_note}
      </div>
    </div>

    <div class="section">
      <h2>2. Lift vs Wearable-Only</h2>
      <div class="wide-chart">
        <h3>Test-Set Comparison</h3>
        {embed_img("baseline_lift", "Multimodal lift vs wearable-only")}
      </div>
      <table>
        <tr><th>Metric</th><th>Wearable-only Test</th><th>{flavor.lift_table_header}</th><th>Delta</th></tr>
        <tr><td>AUROC</td><td>{fmt_num(baseline_test['auroc'])}</td><td>{fmt_num(test['auroc'])}</td><td>{delta_test_auroc:+.4f}</td></tr>
        <tr><td>AUPRC</td><td>{fmt_num(baseline_test['auprc'])}</td><td>{fmt_num(test['auprc'])}</td><td>{delta_test_auprc:+.4f}</td></tr>
        <tr><td>Logloss</td><td>{fmt_num(baseline_test['logloss'])}</td><td>{fmt_num(test['logloss'])}</td><td>{delta_test_logloss:+.4f}</td></tr>
        <tr><td>Brier</td><td>{fmt_num(baseline_test['brier'])}</td><td>{fmt_num(test['brier'])}</td><td>{delta_test_brier:+.4f}</td></tr>
      </table>
      <div class="note warn">
        The {flavor.model_display_lower} model includes <code>RIDAGEYR</code> in the static covariate branch. These gains therefore reflect the full multimodal mortality model, not wearable-only lift.
      </div>
    </div>

    <div class="section">
      <h2>3. Winner Training Dynamics</h2>
      <div class="row">
        <div class="chart-card">
          <h3>Loss Curves</h3>
          {embed_img("winner_loss_curve", "Winner loss curves")}
        </div>
        <div class="chart-card">
          <h3>Validation AUROC</h3>
          {embed_img("winner_val_auroc_curve", "Winner validation AUROC curve")}
        </div>
      </div>
      <div class="row">
        <div class="chart-card">
          <h3>Validation AUPRC</h3>
          {embed_img("winner_val_auprc_curve", "Winner validation AUPRC curve")}
        </div>
        <div class="chart-card">
          <h3>Validation Logloss</h3>
          {embed_img("winner_val_logloss_curve", "Winner validation logloss curve")}
        </div>
      </div>
      <table>
        <tr><th>Split</th><th>AUROC</th><th>AUPRC</th><th>Logloss</th><th>Brier</th><th>Positive Rate</th></tr>
        <tr><td>Train</td><td>{fmt_num(train['auroc'])}</td><td>{fmt_num(train['auprc'])}</td><td>{fmt_num(train['logloss'])}</td><td>{fmt_num(train['brier'])}</td><td>{fmt_num(train['positive_rate'])}</td></tr>
        <tr><td>Validation</td><td>{fmt_num(val['auroc'])}</td><td>{fmt_num(val['auprc'])}</td><td>{fmt_num(val['logloss'])}</td><td>{fmt_num(val['brier'])}</td><td>{fmt_num(val['positive_rate'])}</td></tr>
        <tr><td>Test</td><td>{fmt_num(test['auroc'])}</td><td>{fmt_num(test['auprc'])}</td><td>{fmt_num(test['logloss'])}</td><td>{fmt_num(test['brier'])}</td><td>{fmt_num(test['positive_rate'])}</td></tr>
      </table>
    </div>

    <div class="section">
      <h2>4. Threshold Sensitivity Analysis</h2>
      <div class="note">
        All plots and tables in this section are computed for <strong>trial {best_trial}</strong>, the selected {flavor.model_display_lower} winner. Balanced accuracy is <code>(sensitivity + specificity) / 2</code>.
      </div>
      <div class="row">
        <div class="chart-card">
          <h3>Validation Threshold Sweep</h3>
          {embed_img("threshold_sweep", "Validation threshold sweep")}
        </div>
        <div class="chart-card">
          <h3>Validation PR Curve</h3>
          {embed_img("pr_curve", "Validation precision-recall curve")}
        </div>
      </div>
      <table>
        <tr><th>Selection rule</th><th>Threshold</th><th>Split</th><th>Accuracy</th><th>Balanced Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th></tr>
        {threshold_operating_rows}
      </table>
      <table>
        <tr><th>Optimized metric</th><th>Rank</th><th>Threshold</th><th>Balanced Accuracy</th><th>F1</th><th>Precision</th><th>Recall</th></tr>
        {threshold_candidate_rows}
      </table>
    </div>

    <div class="section">
      <h2>5. Top-3 Post-Eval Comparison</h2>
      <div class="wide-chart">
        <h3>Validation/Test Metrics for Top-3 Trials</h3>
        {embed_img("topk_metrics", "Top-k metrics comparison")}
      </div>
      <div class="wide-chart">
        <h3>Validation vs Test Scatter</h3>
        {embed_img("topk_val_test", "Top-k validation vs test")}
      </div>
      <table>
        <tr><th>Rank</th><th>Trial</th><th>Val AUROC</th><th>Val AUPRC</th><th>Test AUROC</th><th>Test AUPRC</th><th>Test Logloss</th><th>Threshold</th></tr>
        {topk_rows}
      </table>
      <div class="note warn">
        Trial selection should stay with the validation winner even if a neighboring top-3 model edges it slightly on a test metric.
      </div>
    </div>

    <div class="section">
      <h2>6. Search Dynamics</h2>
      <div class="row">
        <div>{embed_img("study_history", "Study optimization history")}</div>
        <div>{embed_img("research_progress", "Completed-trial AUPRC progress")}</div>
      </div>
      <div class="row">
        <div>{embed_img("param_importance", "Parameter importance")}</div>
        <div>{embed_img("parallel_coordinate", "Parallel coordinate plot")}</div>
      </div>
      <div class="row">
        <div>{embed_img("categorical_effects", "Categorical parameter effects")}</div>
        <div>{embed_img("continuous_effects", "Continuous parameter effects")}</div>
      </div>
      <table>
        <tr><th>Trial</th><th>Val AUPRC</th><th>Val AUROC</th><th>Val Logloss</th><th>cov_hidden</th><th>cov_out</th><th>fusion_hidden</th><th>fusion_dropout</th><th>lr</th><th>weight_decay</th></tr>
        {completed_rows}
      </table>
    </div>

    <div class="section">
      <h2>7. Main Insights</h2>
      <ul>{insights_html}</ul>
    </div>

    <div class="section">
      <h2>8. Methodology Snapshot</h2>
      <table>
        <tr><th>Component</th><th>Value</th></tr>
        <tr><td>Wearable artifact</td><td><code>{best_config['data']['parquet_path']}</code></td></tr>
        <tr><td>Target</td><td><code>{best_config['data']['target_column']}</code> from parquet</td></tr>
        <tr><td>Covariate artifact</td><td><code>{best_config['data']['covariates']['parquet_path']}</code></td></tr>
        <tr><td>Selected covariate levels</td><td><code>{level_label}</code></td></tr>
        <tr><td>Split artifact</td><td><code>{best_config['split']['precomputed_dir']}</code></td></tr>
        <tr><td>Windowing</td><td><code>seq_len={seq_len}</code>, <code>stride_ratio={stride}</code>, <code>target_mode={best_config['windowing']['target_mode']}</code></td></tr>
        <tr><td>Numeric static features</td><td><code>{', '.join(static_artifact['numeric_columns'])}</code></td></tr>
        <tr><td>Categorical static features</td><td><code>{', '.join(static_artifact['categorical_columns'])}</code></td></tr>
        <tr><td>Covariate coverage (train / val / test)</td><td>{coverage_text}</td></tr>
        <tr><td>Class weighting</td><td><code>pos_weight={best_config['task']['pos_weight']:.4f}</code></td></tr>
        <tr><td>CPU tuning strategy</td><td><code>n_jobs={best_config['tuning']['n_jobs']}</code>, <code>torch_num_threads={best_config['training']['torch_num_threads']}</code>, <code>torch_num_interop_threads={best_config['training']['torch_num_interop_threads']}</code></td></tr>
      </table>
    </div>

    <div class="section">
      <h2>9. Next Steps</h2>
      <ul>
        {''.join(f'<li>{step}</li>' for step in flavor.next_steps)}
      </ul>
    </div>

    <div class="footer">
      Generated from tuning artifacts in <code>{tuning_dir}</code>
    </div>
  </div>
</body>
</html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an HTML summary report for gru_mortstat covariates fusion tuning.")
    parser.add_argument(
        "--prediction-mode",
        choices=tuple(REPORT_FLAVORS.keys()),
        default="late_fusion",
        help="Which fusion variant to render. Defaults to late_fusion.",
    )
    parser.add_argument(
        "--tuning-dir",
        type=str,
        default=None,
        help="Path to a specific tuning run directory. Defaults to the latest run under the selected report flavor root.",
    )
    parser.add_argument(
        "--baseline-metrics",
        type=str,
        default=None,
        help="Optional path to the wearable-only baseline final_metrics_eval_only.json file.",
    )
    parser.add_argument("--output", type=str, default=None, help="Optional output HTML path.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    flavor = REPORT_FLAVORS[args.prediction_mode]
    if args.tuning_dir:
        tuning_dir = (repo_root / args.tuning_dir).resolve()
    else:
        tuning_dir = resolve_latest_tuning_dir((repo_root / flavor.default_tuning_root).resolve())

    if not tuning_dir.exists():
        raise FileNotFoundError(f"Tuning dir does not exist: {tuning_dir}")

    baseline_path = (
        (repo_root / args.baseline_metrics).resolve()
        if args.baseline_metrics
        else resolve_default_baseline_metrics_path(repo_root)
    )

    best_config = load_yaml(tuning_dir / "best_config.yaml")
    ensure_study_plots(tuning_dir, str(best_config["tuning"]["study_name"]))

    tuning_df_raw = load_completed_trials(tuning_dir)
    tuning_df = enrich_completed_trials(tuning_dir, tuning_df_raw)
    topk_df = enrich_topk_with_metrics(load_topk_summary(tuning_dir))
    best_trial, _selection_summary = resolve_research_trial(tuning_dir, topk_df)
    best_trial, _original_metrics, best_trial_config, best_train_df = load_trial_bundle(tuning_dir, best_trial)
    best_metrics = load_probability_metrics(tuning_dir, best_trial)
    threshold_comparison, threshold_sweep_df, pr_curve_df = load_threshold_artifacts(tuning_dir, best_trial)
    state_counts = load_state_counts(tuning_dir, str(best_config["tuning"]["study_name"]))
    baseline_metrics = load_json(baseline_path)
    static_artifact = load_yaml(tuning_dir / f"trial_{best_trial}" / "artifacts" / "static_covariates.yaml")

    best_epoch = int(best_train_df.loc[best_train_df["val_auprc"].idxmax(), "epoch"])
    val_auroc_ylim = infer_metric_ylim(best_train_df["val_auroc"], floor=0.0, ceil=1.0)
    val_auprc_ylim = infer_metric_ylim(best_train_df["val_auprc"], floor=0.0, ceil=1.0)

    charts = {
        "winner_loss_curve": build_loss_curve_chart(best_train_df, best_epoch),
        "winner_val_auroc_curve": build_single_metric_curve_chart(
            best_train_df,
            column="val_auroc",
            title="Validation AUROC",
            ylabel="AUROC",
            color="#1f7a8c",
            best_epoch=best_epoch,
            ylim=val_auroc_ylim,
        ),
        "winner_val_auprc_curve": build_single_metric_curve_chart(
            best_train_df,
            column="val_auprc",
            title="Validation AUPRC",
            ylabel="AUPRC",
            color="#2a9d8f",
            best_epoch=best_epoch,
            ylim=val_auprc_ylim,
        ),
        "winner_val_logloss_curve": build_single_metric_curve_chart(
            best_train_df,
            column="val_logloss",
            title="Validation Logloss",
            ylabel="Logloss",
            color="#6a4c93",
            best_epoch=best_epoch,
        ),
        "baseline_lift": build_baseline_lift_chart(baseline_metrics, best_metrics, flavor.plot_label),
        "topk_metrics": build_topk_metrics_chart(topk_df),
        "topk_val_test": build_topk_val_test_chart(topk_df),
        "research_progress": build_research_progress_chart(tuning_df),
        "categorical_effects": build_categorical_effects_chart(tuning_df),
        "continuous_effects": build_continuous_effects_chart(tuning_df, best_trial),
        "threshold_sweep": build_threshold_sweep_chart(threshold_sweep_df, threshold_comparison),
        "pr_curve": build_pr_curve_chart(pr_curve_df, float(best_metrics["val"]["positive_rate"])),
        "study_history": img_file_to_base64(tuning_dir / "plots" / "optimization_history.png"),
        "param_importance": img_file_to_base64(tuning_dir / "plots" / "param_importance.png"),
        "parallel_coordinate": img_file_to_base64(tuning_dir / "plots" / "parallel_coordinate.png"),
    }

    insights = summarize_insights(
        tuning_df=tuning_df,
        topk_df=topk_df,
        best_metrics=best_metrics,
        baseline_metrics=baseline_metrics,
        flavor=flavor,
        level_label=format_selected_levels(static_artifact.get("selected_feature_levels")),
        threshold_comparison=threshold_comparison,
    )

    output_path = Path(args.output).resolve() if args.output else tuning_dir / "reports" / flavor.default_output_filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    html = build_html(
        tuning_dir=tuning_dir,
        output_path=output_path,
        flavor=flavor,
        best_trial=best_trial,
        best_config=best_trial_config,
        best_metrics=best_metrics,
        baseline_metrics=baseline_metrics,
        static_artifact=static_artifact,
        best_train_df=best_train_df,
        tuning_df=tuning_df,
        topk_df=topk_df,
        state_counts=state_counts,
        charts=charts,
        insights=insights,
        threshold_comparison=threshold_comparison,
        threshold_sweep_df=threshold_sweep_df,
    )
    output_path.write_text(html, encoding="utf-8")

    print(f"Report generated: {output_path}")
    print(f"Winner trial: {best_trial}")
    print(f"File size: {output_path.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
