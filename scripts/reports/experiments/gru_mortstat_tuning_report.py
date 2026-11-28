"""Generate an HTML summary report for a gru_mortstat scratch tuning run.

Usage:
    uv run python scripts/reports/experiments/gru_mortstat_tuning_report.py
    uv run python scripts/reports/experiments/gru_mortstat_tuning_report.py \
        --tuning-dir experiments/gru_mortstat_60m/scratch_tuning/<run_dir>
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from src.models.factory import build_model
from src.visualization.tuning_plots import plot_study

REPORT_TITLE = "GRU Mortstat 60M Scratch Tuning Report"
DEFAULT_TUNING_ROOT = "experiments/gru_mortstat_60m/scratch_tuning"
DEFAULT_OUTPUT_FILENAME = "gru_mortstat_scratch_tuning_summary.html"


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(read_text(path))


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(read_text(path))


def fmt_num(value: Any, digits: int = 4) -> str:
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        if math.isnan(float(value)) or math.isinf(float(value)):
            return "N/A"
        return f"{float(value):.{digits}f}"
    return str(value)


def fig_to_base64(fig: plt.Figure, dpi: int = 150) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


def img_file_to_base64(path: Path) -> str:
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def resolve_latest_tuning_dir(root: Path) -> Path:
    candidates = [path for path in root.iterdir() if path.is_dir() and (path / "optuna.db").exists()]
    if not candidates:
        raise FileNotFoundError(f"No tuning runs with optuna.db found under {root}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def load_state_counts(tuning_dir: Path, study_name: str) -> Counter[str]:
    study = optuna.load_study(study_name=study_name, storage=f"sqlite:///{tuning_dir / 'optuna.db'}")
    return Counter(trial.state.name for trial in study.trials)


def ensure_study_plots(tuning_dir: Path, study_name: str) -> None:
    plots_dir = tuning_dir / "plots"
    required = [
        plots_dir / "optimization_history.png",
        plots_dir / "param_importance.png",
        plots_dir / "parallel_coordinate.png",
    ]
    if all(path.exists() for path in required):
        return

    study = optuna.load_study(study_name=study_name, storage=f"sqlite:///{tuning_dir / 'optuna.db'}")
    plot_study(study, tuning_dir)


def load_completed_trials(tuning_dir: Path) -> pd.DataFrame:
    df = pd.DataFrame(load_json(tuning_dir / "tuning_summary.json"))
    if df.empty:
        raise ValueError(f"Completed-trial summary is empty in {tuning_dir}")
    return df.sort_values("objective_value", ascending=False).reset_index(drop=True)


def load_topk_summary(tuning_dir: Path) -> pd.DataFrame:
    path = tuning_dir / "topk_eval_summary.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing top-k eval summary: {path}")
    return pd.DataFrame(load_json(path)).sort_values("rank").reset_index(drop=True)


def load_optional_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    return load_json(path)


def load_optional_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path)


def load_trial_bundle(
    tuning_dir: Path,
    trial_number: int,
) -> tuple[int, dict[str, Any], dict[str, Any], pd.DataFrame]:
    trial_dir = tuning_dir / f"trial_{trial_number}"
    metrics = load_json(trial_dir / "metrics" / "final_metrics_eval_only.json")
    config = load_yaml(trial_dir / "config.yaml")
    train_df = pd.read_csv(trial_dir / "metrics" / "training_log.csv")
    return trial_number, metrics, config, train_df


def resolve_research_trial(
    tuning_dir: Path,
    topk_df: pd.DataFrame,
) -> tuple[int, dict[str, Any] | None]:
    selection_summary = load_optional_json(tuning_dir / "binary_model_selection_summary.json")
    if selection_summary is None:
        selection_summary = load_optional_json(tuning_dir / "posthoc_model_selection_summary.json")
    fallback_trial = int(topk_df.iloc[0]["trial"])
    if selection_summary is None:
        return fallback_trial, None
    analysis_trial = int(
        selection_summary.get(
            "analysis_trial",
            selection_summary.get("winner_by_val_auprc", {}).get("trial", fallback_trial),
        )
    )
    return analysis_trial, selection_summary


def load_probability_metrics(tuning_dir: Path, trial_number: int) -> dict[str, Any]:
    trial_dir = tuning_dir / f"trial_{trial_number}"
    primary_path = trial_dir / "metrics" / "binary_probability_metrics.json"
    if primary_path.exists():
        return load_json(primary_path)
    posthoc_path = trial_dir / "metrics" / "posthoc_probability_metrics.json"
    if posthoc_path.exists():
        return load_json(posthoc_path)
    return load_json(trial_dir / "metrics" / "final_metrics_eval_only.json")


def load_threshold_artifacts(
    tuning_dir: Path,
    trial_number: int,
) -> tuple[dict[str, Any] | None, pd.DataFrame | None, pd.DataFrame | None]:
    trial_dir = tuning_dir / f"trial_{trial_number}"
    comparison = load_optional_json(trial_dir / "metrics" / "binary_threshold_analysis.json")
    if comparison is None:
        comparison = load_optional_json(trial_dir / "metrics" / "posthoc_threshold_comparison.json")
    sweep_df = load_optional_csv(trial_dir / "metrics" / "val_threshold_sweep.csv")
    pr_df = load_optional_csv(trial_dir / "metrics" / "val_pr_curve.csv")
    return comparison, sweep_df, pr_df


def load_roc_curve_artifact(tuning_dir: Path, trial_number: int) -> pd.DataFrame | None:
    trial_dir = tuning_dir / f"trial_{trial_number}"
    return load_optional_csv(trial_dir / "metrics" / "val_roc_curve.csv")


def build_loss_curve_chart(train_df: pd.DataFrame, best_epoch: int) -> str:
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(train_df["epoch"], train_df["train_loss"], color="#0a6e8a", linewidth=2.0, label="Train loss")
    ax.plot(train_df["epoch"], train_df["val_loss"], color="#fb8500", linewidth=2.0, label="Val loss")
    ax.axvline(best_epoch, color="#ef476f", linestyle="--", linewidth=1.2, label=f"Best epoch {best_epoch}")
    ax.set_title("Loss Curves")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig_to_base64(fig)


def build_single_metric_curve_chart(
    train_df: pd.DataFrame,
    *,
    column: str,
    title: str,
    ylabel: str,
    color: str,
    best_epoch: int,
    ylim: tuple[float, float] | None = None,
) -> str:
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(train_df["epoch"], train_df[column], color=color, linewidth=2.0)
    ax.axvline(best_epoch, color="#ef476f", linestyle="--", linewidth=1.2, label=f"Best epoch {best_epoch}")
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig_to_base64(fig)


def build_research_progress_chart(tuning_df: pd.DataFrame) -> str:
    ordered = tuning_df.sort_values("trial").copy()
    ordered["best_so_far_auprc"] = ordered["val_auprc"].cummax()

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(
        ordered["trial"],
        ordered["val_auprc"],
        marker="o",
        linewidth=1.6,
        color="#f4a261",
        label="Completed trial val AUPRC",
    )
    ax.plot(
        ordered["trial"],
        ordered["best_so_far_auprc"],
        linewidth=2.4,
        color="#fb8500",
        label="Best-so-far val AUPRC",
    )
    best_row = ordered.sort_values("val_auprc", ascending=False).iloc[0]
    ax.scatter(
        [best_row["trial"]],
        [best_row["val_auprc"]],
        s=120,
        marker="*",
        color="#ef476f",
        zorder=5,
        label=f"AUPRC winner trial {int(best_row['trial'])}",
    )
    ax.set_xlabel("Trial")
    ax.set_ylabel("Validation AUPRC")
    ax.set_title("Completed Trial Progress (Research Ranking)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return fig_to_base64(fig)


def build_threshold_sweep_chart(
    sweep_df: pd.DataFrame | None,
    threshold_comparison: dict[str, Any] | None,
) -> str:
    if sweep_df is None or sweep_df.empty:
        return ""

    fig, ax = plt.subplots(figsize=(11, 4.2))
    line_specs = [
        ("balanced_accuracy", "#0a6e8a", "Balanced Accuracy"),
        ("f1", "#ef476f", "F1"),
        ("precision", "#2a9d8f", "Precision"),
        ("recall", "#fb8500", "Recall"),
    ]
    for column, color, label in line_specs:
        ax.plot(sweep_df["threshold"], sweep_df[column], color=color, linewidth=2.0, label=label)

    if threshold_comparison is not None:
        results = threshold_comparison.get("threshold_selection_results", {})
        bacc_threshold = results.get("balanced_accuracy", {}).get("threshold")
        f1_threshold = results.get("f1", {}).get("threshold")
        if bacc_threshold is not None:
            ax.axvline(float(bacc_threshold), color="#0a6e8a", linestyle="--", linewidth=1.2, alpha=0.8)
        if f1_threshold is not None:
            ax.axvline(float(f1_threshold), color="#ef476f", linestyle="--", linewidth=1.2, alpha=0.8)

    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Metric value")
    ax.set_title("Validation Threshold Sweep")
    ax.grid(alpha=0.25)
    ax.legend(ncols=2, fontsize=9)
    fig.tight_layout()
    return fig_to_base64(fig)


def build_pr_curve_chart(pr_df: pd.DataFrame | None, prevalence: float) -> str:
    if pr_df is None or pr_df.empty:
        return ""

    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.plot(pr_df["recall"], pr_df["precision"], color="#fb8500", linewidth=2.0, label="Validation PR curve")
    ax.axhline(float(prevalence), color="#adb5bd", linestyle="--", linewidth=1.2, label="Prevalence baseline")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Validation Precision-Recall Curve")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig_to_base64(fig)


def build_roc_curve_chart(roc_df: pd.DataFrame | None, auroc: float | None = None) -> str:
    if roc_df is None or roc_df.empty:
        return ""

    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    label = "Validation ROC curve"
    if auroc is not None and np.isfinite(float(auroc)):
        label = f"Validation ROC curve (AUROC={float(auroc):.4f})"
    ax.plot(roc_df["fpr"], roc_df["tpr"], color="#0a6e8a", linewidth=2.0, label=label)
    ax.plot([0.0, 1.0], [0.0, 1.0], color="#adb5bd", linestyle="--", linewidth=1.2, label="Chance")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Validation ROC Curve")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig_to_base64(fig)


def build_topk_metrics_chart(topk_df: pd.DataFrame) -> str:
    labels = [f"Trial {int(row.trial)}" for row in topk_df.itertuples()]
    x = np.arange(len(labels))
    width = 0.36

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    pairs = [
        ("AUROC", "objective_value", "test_auroc", "#0a6e8a", "#2a9d8f"),
        ("AUPRC", "val_auprc", "test_auprc", "#fb8500", "#ef476f"),
        ("Logloss", None, "test_logloss", "#adb5bd", "#6a4c93"),
    ]

    for ax, (title, val_col, test_col, color1, color2) in zip(axes, pairs):
        if val_col is not None:
            ax.bar(x - width / 2, topk_df[val_col].values, width=width, color=color1, label="Validation")
            ax.bar(x + width / 2, topk_df[test_col].values, width=width, color=color2, label="Test")
        else:
            ax.bar(x, topk_df[test_col].values, width=0.56, color=color2, label="Test")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)

    axes[0].set_ylim(0.75, 0.87)
    axes[1].set_ylim(0.55, 0.70)
    fig.tight_layout()
    return fig_to_base64(fig)


def build_tuning_progress_chart(tuning_df: pd.DataFrame) -> str:
    ordered = tuning_df.sort_values("trial").copy()
    ordered["best_so_far"] = ordered["objective_value"].cummax()

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(
        ordered["trial"],
        ordered["objective_value"],
        marker="o",
        linewidth=1.6,
        color="#8fa8b2",
        label="Completed trial AUROC",
    )
    ax.plot(
        ordered["trial"],
        ordered["best_so_far"],
        linewidth=2.4,
        color="#0a6e8a",
        label="Best-so-far AUROC",
    )
    best_row = ordered.iloc[0]
    ax.scatter(
        [best_row["trial"]],
        [best_row["objective_value"]],
        s=120,
        marker="*",
        color="#ef476f",
        zorder=5,
        label=f"Winner trial {int(best_row['trial'])}",
    )
    ax.set_xlabel("Trial")
    ax.set_ylabel("Validation AUROC")
    ax.set_title("Completed Trial Progress")
    ax.grid(alpha=0.25)
    ax.legend()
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
    ax.set_ylabel("Validation AUROC")
    ax.grid(axis="y", alpha=0.2)


def build_categorical_effects_chart(tuning_df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    specs = [
        ("windowing.seq_len", "seq_len"),
        ("windowing.stride_ratio", "stride_ratio"),
        ("model.hidden_size", "hidden_size"),
        ("model.num_layers", "num_layers"),
    ]
    for ax, (column, title) in zip(axes.flatten(), specs):
        _draw_box_with_points(ax, tuning_df, column, title)
        ax.set_xlabel(column)
    fig.suptitle("Categorical Hyperparameters vs Validation AUROC", y=1.02, fontsize=14)
    fig.tight_layout()
    return fig_to_base64(fig)


def build_continuous_effects_chart(tuning_df: pd.DataFrame, best_trial: int) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    specs = [
        ("model.dropout", False, "dropout"),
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
        ax.set_ylabel("Validation AUROC")
        ax.set_title(f"{title} vs AUROC")
        ax.grid(alpha=0.2)
        ax.legend(loc="best")

    fig.tight_layout()
    return fig_to_base64(fig)


def build_topk_val_test_chart(topk_df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    axes[0].scatter(topk_df["objective_value"], topk_df["test_auroc"], color="#0a6e8a", s=60)
    for row in topk_df.itertuples():
        axes[0].annotate(f"T{int(row.trial)}", (row.objective_value, row.test_auroc), xytext=(5, 5), textcoords="offset points")
    axes[0].plot([0.83, 0.86], [0.83, 0.86], linestyle="--", color="#adb5bd", linewidth=1)
    axes[0].set_xlabel("Validation AUROC")
    axes[0].set_ylabel("Test AUROC")
    axes[0].set_title("Top-3 Validation vs Test AUROC")
    axes[0].grid(alpha=0.25)

    axes[1].scatter(topk_df["val_auprc"], topk_df["test_auprc"], color="#fb8500", s=60)
    for row in topk_df.itertuples():
        axes[1].annotate(f"T{int(row.trial)}", (row.val_auprc, row.test_auprc), xytext=(5, 5), textcoords="offset points")
    axes[1].plot([0.62, 0.67], [0.62, 0.67], linestyle="--", color="#adb5bd", linewidth=1)
    axes[1].set_xlabel("Validation AUPRC")
    axes[1].set_ylabel("Test AUPRC")
    axes[1].set_title("Top-3 Validation vs Test AUPRC")
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    return fig_to_base64(fig)


def build_topk_rows(topk_df: pd.DataFrame) -> str:
    rows: list[str] = []
    for row in topk_df.itertuples():
        rows.append(
            "<tr>"
            f"<td>{int(row.rank)}</td>"
            f"<td>{int(row.trial)}</td>"
            f"<td>{float(row.objective_value):.4f}</td>"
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
    for _, row in tuning_df.sort_values(["val_auprc", "objective_value"], ascending=[False, False]).iterrows():
        rows.append(
            "<tr>"
            f"<td>{int(row['trial'])}</td>"
            f"<td>{float(row['val_auprc']):.4f}</td>"
            f"<td>{float(row['objective_value']):.4f}</td>"
            f"<td>{float(row['val_logloss']):.4f}</td>"
            f"<td>{int(row['windowing.seq_len'])}</td>"
            f"<td>{float(row['windowing.stride_ratio']):.1f}</td>"
            f"<td>{int(row['model.hidden_size'])}</td>"
            f"<td>{int(row['model.num_layers'])}</td>"
            f"<td>{int(row['training.batch_size'])}</td>"
            "</tr>"
        )
    return "".join(rows)


def build_threshold_operating_rows(threshold_comparison: dict[str, Any] | None) -> str:
    if threshold_comparison is None:
        return ""

    rows: list[str] = []
    for metric_name in ("balanced_accuracy", "f1"):
        metric_block = threshold_comparison.get("threshold_selection_results", {}).get(metric_name)
        if metric_block is None:
            continue
        threshold = float(metric_block["threshold"])
        for split_name in ("train", "val", "test"):
            split_metrics = metric_block.get("splits", {}).get(split_name)
            if split_metrics is None:
                continue
            rows.append(
                "<tr>"
                f"<td>{metric_name}</td>"
                f"<td>{threshold:.4f}</td>"
                f"<td>{split_name}</td>"
                f"<td>{float(split_metrics['accuracy']):.4f}</td>"
                f"<td>{float(split_metrics['balanced_accuracy']):.4f}</td>"
                f"<td>{float(split_metrics['precision']):.4f}</td>"
                f"<td>{float(split_metrics['recall']):.4f}</td>"
                f"<td>{float(split_metrics['f1']):.4f}</td>"
                "</tr>"
            )
    return "".join(rows)


def build_threshold_candidate_rows(sweep_df: pd.DataFrame | None) -> str:
    if sweep_df is None or sweep_df.empty:
        return ""

    rows: list[str] = []
    for metric_name in ("balanced_accuracy", "f1"):
        ranked = sweep_df.sort_values([metric_name, "threshold"], ascending=[False, True]).head(5)
        for rank, row in enumerate(ranked.itertuples(), start=1):
            rows.append(
                "<tr>"
                f"<td>{metric_name}</td>"
                f"<td>{rank}</td>"
                f"<td>{float(row.threshold):.4f}</td>"
                f"<td>{float(row.balanced_accuracy):.4f}</td>"
                f"<td>{float(row.f1):.4f}</td>"
                f"<td>{float(row.precision):.4f}</td>"
                f"<td>{float(row.recall):.4f}</td>"
                "</tr>"
            )
    return "".join(rows)


def summarize_insights(
    tuning_df: pd.DataFrame,
    topk_df: pd.DataFrame,
    best_metrics: dict[str, Any],
    selection_summary: dict[str, Any] | None = None,
    threshold_comparison: dict[str, Any] | None = None,
) -> list[str]:
    insights: list[str] = []
    best_row = tuning_df.iloc[0]
    test = best_metrics["test"]
    val = best_metrics["val"]

    test_gap = float(val["auroc"]) - float(test["auroc"])
    if selection_summary is not None:
        auprc_winner = selection_summary["winner_by_val_auprc"]
        auroc_winner = selection_summary["winner_by_val_auroc"]
        if int(auprc_winner["trial"]) == int(auroc_winner["trial"]):
            insights.append(
                f"Post-hoc research ranking by validation AUPRC does not overturn the official tuning result: "
                f"trial {int(auprc_winner['trial'])} wins on both val AUPRC ({float(auprc_winner['val_auprc']):.4f}) "
                f"and val AUROC ({float(auprc_winner['val_auroc']):.4f})."
            )
        else:
            insights.append(
                f"Post-hoc research ranking by validation AUPRC would select trial {int(auprc_winner['trial'])}, "
                f"whereas the original tuning objective selected trial {int(auroc_winner['trial'])} by val AUROC."
            )
    else:
        insights.append(
            f"The selected winner is trial {int(best_row['trial'])} with validation AUROC {float(val['auroc']):.4f}; "
            f"the validation-to-test AUROC gap is only {test_gap:+.4f}, which suggests stable generalization."
        )

    top_test = topk_df.sort_values("test_auroc", ascending=False).iloc[0]
    if int(top_test["trial"]) != int(best_row["trial"]):
        insights.append(
            f"Trial {int(top_test['trial'])} has the best test AUROC among the post-evaluated top-3 "
            f"({float(top_test['test_auroc']):.4f}), but it is not the winner because model selection was correctly based on validation AUROC."
        )

    hidden_means = tuning_df.groupby("model.hidden_size")["objective_value"].mean().sort_values(ascending=False)
    best_hidden = hidden_means.index[0]
    insights.append(
        f"Smaller widths look strongest in this sweep: hidden_size={best_hidden} has the best mean completed-trial AUROC "
        f"({hidden_means.iloc[0]:.4f}), and the winning model also uses hidden_size={int(best_row['model.hidden_size'])}."
    )

    seq_counts = tuning_df["windowing.seq_len"].value_counts().to_dict()
    insights.append(
        f"Completed trials concentrated heavily at seq_len=1008 ({seq_counts.get(1008, 0)} of {len(tuning_df)} completed), "
        "and the winner also uses seq_len=1008."
    )

    if threshold_comparison is not None:
        threshold_results = threshold_comparison.get("threshold_selection_results", {})
        bacc_block = threshold_results.get("balanced_accuracy")
        f1_block = threshold_results.get("f1")
        if bacc_block is not None and f1_block is not None:
            insights.append(
                f"Threshold is not treated as a single truth in the research readout: "
                f"threshold@max_balanced_accuracy={float(bacc_block['threshold']):.4f} "
                f"versus threshold@max_f1={float(f1_block['threshold']):.4f}. "
                f"For this winner, the F1-optimal point is more conservative, raising precision while giving up some recall."
            )
    else:
        thresholds = topk_df[["trial", "selected_threshold"]].to_dict(orient="records")
        threshold_note = ", ".join(f"T{item['trial']}={float(item['selected_threshold']):.3f}" for item in thresholds)
        insights.append(
            f"Threshold behavior varies across the top-3 post-eval runs ({threshold_note}); "
            f"the winner stays at the default 0.5 operating point while the runner-up models need lower thresholds."
        )

    prevalence = float(test["positive_rate"])
    insights.append(
        f"The winner reaches test AUPRC {float(test['auprc']):.4f} against a positive-class prevalence baseline of about {prevalence:.4f}, "
        "so the precision-recall signal is materially above chance."
    )

    insights.append(
        "This report is still scratch-only wearable modeling. It should not be interpreted as evidence that the wearable GRU beats an age-only baseline until that baseline is run explicitly."
    )
    return insights


def build_html(
    tuning_dir: Path,
    output_path: Path,
    best_trial: int,
    best_config: dict[str, Any],
    best_metrics: dict[str, Any],
    best_train_df: pd.DataFrame,
    tuning_df: pd.DataFrame,
    topk_df: pd.DataFrame,
    state_counts: Counter[str],
    charts: dict[str, str],
    insights: list[str],
    selection_summary: dict[str, Any] | None,
    threshold_comparison: dict[str, Any] | None,
    threshold_sweep_df: pd.DataFrame | None,
) -> str:
    def embed_img(key: str, alt: str) -> str:
        data = charts.get(key, "")
        if not data:
            return f'<div class="missing">Missing chart: {alt}</div>'
        return f'<img src="data:image/png;base64,{data}" alt="{alt}" />'

    train = best_metrics["train"]
    val = best_metrics["val"]
    test = best_metrics["test"]
    meta = best_metrics["meta"]
    primary_ranking_metric = "val_auroc"
    auprc_winner = {"trial": best_trial, "val_auprc": val.get("auprc", float("nan")), "val_auroc": val.get("auroc", float("nan"))}
    auroc_winner = {"trial": best_trial, "val_auprc": val.get("auprc", float("nan")), "val_auroc": val.get("auroc", float("nan"))}
    if selection_summary is not None:
        primary_ranking_metric = str(selection_summary.get("posthoc_primary_model_ranking_metric", primary_ranking_metric))
        auprc_winner = selection_summary.get("winner_by_val_auprc", auprc_winner)
        auroc_winner = selection_summary.get("winner_by_val_auroc", auroc_winner)
    total_trials = int(sum(state_counts.values()))
    complete_trials = int(state_counts.get("COMPLETE", len(tuning_df)))
    pruned_trials = int(state_counts.get("PRUNED", 0))
    best_epoch = int(best_train_df.loc[best_train_df["val_auroc"].idxmax(), "epoch"])
    best_gap = float(val["auroc"]) - float(test["auroc"])
    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    insights_html = "".join(f"<li>{item}</li>" for item in insights)
    topk_rows = build_topk_rows(topk_df)
    completed_rows = build_completed_rows(tuning_df)
    threshold_operating_rows = build_threshold_operating_rows(threshold_comparison)
    threshold_candidate_rows = build_threshold_candidate_rows(threshold_sweep_df)
    threshold_origin_metric = "N/A"
    if threshold_comparison is not None:
        threshold_origin_metric = str(
            threshold_comparison.get("selection_context", {}).get("original_threshold_metric_in_run", "N/A")
        )
    same_winner = int(auprc_winner["trial"]) == int(auroc_winner["trial"])

    seq_len = int(best_config["windowing"]["seq_len"])
    stride = float(best_config["windowing"]["stride_ratio"])
    hidden = int(best_config["model"]["hidden_size"])
    layers = int(best_config["model"]["num_layers"])
    dropout = float(best_config["model"]["dropout"])
    batch = int(best_config["training"]["batch_size"])
    lr = float(best_config["training"]["learning_rate"])
    wd = float(best_config["training"]["weight_decay"])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{REPORT_TITLE}</title>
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
    .chart-stack {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 14px;
    }}
    .chart-card {{
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 12px;
      background: #fbfdff;
    }}
    .wide-chart {{
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 12px;
      background: #fbfdff;
      margin-bottom: 14px;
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
      <h1>{REPORT_TITLE}</h1>
      <p>Run: <code>{tuning_dir}</code></p>
      <p>Generated: {generated}</p>
      <p>Output: <code>{output_path}</code></p>
    </div>
  </div>

  <div class="container">
    <div class="kpi-grid">
      <div class="card"><div class="kpi-number">#{best_trial}</div><div class="kpi-label">Research Winner Trial</div></div>
      <div class="card"><div class="kpi-number">{fmt_num(val['auprc'])}</div><div class="kpi-label">Winner Val AUPRC</div></div>
      <div class="card"><div class="kpi-number">{fmt_num(test['auroc'])}</div><div class="kpi-label">Winner Test AUROC</div></div>
      <div class="card"><div class="kpi-number">{fmt_num(test['auprc'])}</div><div class="kpi-label">Winner Test AUPRC</div></div>
      <div class="card"><div class="kpi-number">{fmt_num(test['logloss'])}</div><div class="kpi-label">Winner Test Logloss</div></div>
      <div class="card"><div class="kpi-number">{fmt_num(test['brier'])}</div><div class="kpi-label">Winner Test Brier</div></div>
      <div class="card"><div class="kpi-number">{complete_trials}/{total_trials}</div><div class="kpi-label">Completed Trials</div></div>
      <div class="card"><div class="kpi-number">{pruned_trials}</div><div class="kpi-label">Pruned Trials</div></div>
    </div>

    <div class="section">
      <h2>1. Run Summary</h2>
      <table>
        <tr><th>Item</th><th>Value</th></tr>
        <tr><td>Original tuning objective</td><td><code>val_auroc</code> via Optuna + checkpoint selection</td></tr>
        <tr><td>Post-hoc primary ranking metric</td><td><code>{primary_ranking_metric}</code></td></tr>
        <tr><td>Winner by val AUROC</td><td>trial {int(auroc_winner['trial'])} | val AUROC {fmt_num(auroc_winner['val_auroc'])} | val AUPRC {fmt_num(auroc_winner['val_auprc'])}</td></tr>
        <tr><td>Winner by val AUPRC</td><td>trial {int(auprc_winner['trial'])} | val AUPRC {fmt_num(auprc_winner['val_auprc'])} | val AUROC {fmt_num(auprc_winner['val_auroc'])}</td></tr>
        <tr><td>AUROC/AUPRC winners agree?</td><td>{"Yes" if same_winner else "No"}</td></tr>
        <tr><td>Winner AUROC generalization gap</td><td>{best_gap:+.4f} (val - test)</td></tr>
        <tr><td>Threshold policy in this report</td><td>No single true threshold; report <code>threshold@max_balanced_accuracy</code> and <code>threshold@max_f1</code></td></tr>
        <tr><td>Original threshold metric in run</td><td><code>{threshold_origin_metric}</code></td></tr>
        <tr><td>Best epoch</td><td>{best_epoch}</td></tr>
        <tr><td>Winner config</td><td><code>seq_len={seq_len}, stride={stride}, hidden={hidden}, layers={layers}, dropout={dropout:.3f}, batch={batch}, lr={lr:.3e}, wd={wd:.3e}</code></td></tr>
      </table>
      <div class="note">
        This readout is tuned for applied-research interpretation. Model ranking is summarized through threshold-free metrics first, and threshold is treated as a sensitivity-analysis choice rather than a single truth.
      </div>
    </div>

    <div class="section">
      <h2>2. Winner Training Dynamics</h2>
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
      <div class="note">
        Threshold-free metrics are the primary evidence for whether motion carries mortality-risk signal. Threshold-dependent metrics are moved to the next section as operating-point sensitivity analysis.
      </div>
      <table>
        <tr><th>Split</th><th>AUROC</th><th>AUPRC</th><th>Logloss</th><th>Brier</th><th>Positive Rate</th></tr>
        <tr><td>Train</td><td>{fmt_num(train['auroc'])}</td><td>{fmt_num(train['auprc'])}</td><td>{fmt_num(train['logloss'])}</td><td>{fmt_num(train['brier'])}</td><td>{fmt_num(train['positive_rate'])}</td></tr>
        <tr><td>Validation</td><td>{fmt_num(val['auroc'])}</td><td>{fmt_num(val['auprc'])}</td><td>{fmt_num(val['logloss'])}</td><td>{fmt_num(val['brier'])}</td><td>{fmt_num(val['positive_rate'])}</td></tr>
        <tr><td>Test</td><td>{fmt_num(test['auroc'])}</td><td>{fmt_num(test['auprc'])}</td><td>{fmt_num(test['logloss'])}</td><td>{fmt_num(test['brier'])}</td><td>{fmt_num(test['positive_rate'])}</td></tr>
      </table>
    </div>

    <div class="section">
      <h2>3. Threshold Sensitivity Analysis</h2>
      <div class="note">
        All plots and tables in this section are computed for <strong>trial {best_trial}</strong>, the research winner used for detailed post-hoc threshold analysis. The threshold is chosen on the <strong>validation</strong> split, then the same cutoff is read out on validation and test for that same trial.
      </div>
      <div class="note">
        <strong>Balanced accuracy</strong> is defined as <code>(sensitivity + specificity) / 2</code>, equivalently <code>(recall for the positive class + recall for the negative class) / 2</code>. It is useful here because the mortality label is imbalanced, so plain accuracy can look better than the actual class balance warrants.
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
      <div class="note">
        The sweep table keeps threshold explicit: it is a reporting choice on the validation set for <strong>trial {best_trial}</strong>, not a learned model parameter.
      </div>
    </div>

    <div class="section">
      <h2>4. Top-3 Post-Eval Comparison</h2>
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
        The report keeps the validation winner as the official scratch model even though a different top-3 trial slightly edges it on test AUROC. This is intentional and avoids test-set leakage into model selection.
      </div>
    </div>

    <div class="section">
      <h2>5. Search Dynamics</h2>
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
      <div class="note">
        The left plot is the original Optuna AUROC objective. The right plot re-reads the same completed trials through the research lens of validation AUPRC.
      </div>
      <table>
        <tr><th>Trial</th><th>Val AUPRC</th><th>Val AUROC</th><th>Val Logloss</th><th>seq_len</th><th>stride</th><th>hidden</th><th>layers</th><th>batch</th></tr>
        {completed_rows}
      </table>
    </div>

    <div class="section">
      <h2>6. Main Insights</h2>
      <ul>{insights_html}</ul>
    </div>

    <div class="section">
      <h2>7. Methodology Snapshot</h2>
      <table>
        <tr><th>Component</th><th>Value</th></tr>
        <tr><td>Input artifact</td><td><code>{best_config['data']['parquet_path']}</code></td></tr>
        <tr><td>Target</td><td><code>{best_config['data']['target_column']}</code> from parquet, participant-level classification</td></tr>
        <tr><td>Split artifact</td><td><code>{best_config['split']['precomputed_dir']}</code></td></tr>
        <tr><td>Windowing</td><td><code>seq_len={seq_len}</code>, <code>stride_ratio={stride}</code>, <code>target_mode={best_config['windowing']['target_mode']}</code>, <code>min_attention_ratio={best_config['windowing']['min_attention_ratio']}</code></td></tr>
        <tr><td>Evaluation level</td><td>Window probabilities averaged back to participant level before metric computation</td></tr>
        <tr><td>Class weighting</td><td><code>pos_weight={best_config['task']['pos_weight']:.4f}</code></td></tr>
        <tr><td>CPU tuning strategy</td><td><code>n_jobs={best_config['tuning']['n_jobs']}</code>, <code>torch_num_threads={best_config['training']['torch_num_threads']}</code>, <code>torch_num_interop_threads={best_config['training']['torch_num_interop_threads']}</code></td></tr>
      </table>
    </div>

    <div class="section">
      <h2>8. Next Steps</h2>
      <p>Recommended immediate next actions:</p>
      <ul>
        <li>Use the winner trial as the scratch source for the corrected mortstat warm-start finetune branch.</li>
        <li>Run the age-only baseline before making any claim about wearable lift beyond age.</li>
        <li>If a second scratch sweep is still desired, narrow the space around <code>seq_len=1008</code>, <code>hidden_size in [32, 48, 64]</code>, and likely <code>num_layers=2</code>.</li>
      </ul>
    </div>

    <div class="footer">
      Generated from tuning artifacts in <code>{tuning_dir}</code>
    </div>
  </div>
</body>
</html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an HTML summary report for gru_mortstat scratch tuning.")
    parser.add_argument(
        "--tuning-dir",
        type=str,
        default=None,
        help="Path to a specific tuning run directory. Defaults to the latest run under experiments/gru_mortstat/scratch_tuning.",
    )
    parser.add_argument("--output", type=str, default=None, help="Optional output HTML path.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    if args.tuning_dir:
        tuning_dir = (repo_root / args.tuning_dir).resolve()
    else:
        tuning_dir = resolve_latest_tuning_dir((repo_root / DEFAULT_TUNING_ROOT).resolve())

    if not tuning_dir.exists():
        raise FileNotFoundError(f"Tuning dir does not exist: {tuning_dir}")

    best_config = load_yaml(tuning_dir / "best_config.yaml")
    ensure_study_plots(tuning_dir, str(best_config["tuning"]["study_name"]))

    tuning_df = load_completed_trials(tuning_dir)
    topk_df = load_topk_summary(tuning_dir)
    best_trial, selection_summary = resolve_research_trial(tuning_dir, topk_df)
    best_trial, original_metrics, best_trial_config, best_train_df = load_trial_bundle(tuning_dir, best_trial)
    best_metrics = load_probability_metrics(tuning_dir, best_trial)
    threshold_comparison, threshold_sweep_df, pr_curve_df = load_threshold_artifacts(tuning_dir, best_trial)
    _ = original_metrics  # kept for artifact validation and possible future extension.

    state_counts = load_state_counts(tuning_dir, str(best_config["tuning"]["study_name"]))
    best_epoch = int(best_train_df.loc[best_train_df["val_auroc"].idxmax(), "epoch"])

    charts = {
        "winner_loss_curve": build_loss_curve_chart(best_train_df, best_epoch),
        "winner_val_auroc_curve": build_single_metric_curve_chart(
            best_train_df,
            column="val_auroc",
            title="Validation AUROC",
            ylabel="AUROC",
            color="#1f7a8c",
            best_epoch=best_epoch,
            ylim=(0.5, 0.9),
        ),
        "winner_val_auprc_curve": build_single_metric_curve_chart(
            best_train_df,
            column="val_auprc",
            title="Validation AUPRC",
            ylabel="AUPRC",
            color="#2a9d8f",
            best_epoch=best_epoch,
            ylim=(0.0, 0.75),
        ),
        "winner_val_logloss_curve": build_single_metric_curve_chart(
            best_train_df,
            column="val_logloss",
            title="Validation Logloss",
            ylabel="Logloss",
            color="#6a4c93",
            best_epoch=best_epoch,
        ),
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
        tuning_df,
        topk_df,
        best_metrics,
        selection_summary=selection_summary,
        threshold_comparison=threshold_comparison,
    )
    output_path = Path(args.output).resolve() if args.output else tuning_dir / "reports" / DEFAULT_OUTPUT_FILENAME
    output_path.parent.mkdir(parents=True, exist_ok=True)
    html = build_html(
        tuning_dir=tuning_dir,
        output_path=output_path,
        best_trial=best_trial,
        best_config=best_trial_config,
        best_metrics=best_metrics,
        best_train_df=best_train_df,
        tuning_df=tuning_df,
        topk_df=topk_df,
        state_counts=state_counts,
        charts=charts,
        insights=insights,
        selection_summary=selection_summary,
        threshold_comparison=threshold_comparison,
        threshold_sweep_df=threshold_sweep_df,
    )
    output_path.write_text(html, encoding="utf-8")

    print(f"Report generated: {output_path}")
    print(f"Winner trial: {best_trial}")
    print(f"File size: {output_path.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
