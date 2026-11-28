"""Generate a one-off HTML summary for transformer finetuning and the best576 final run.

Usage:
    python scripts/reports/experiments/transformer_best576_model_summary_report.py
    python scripts/reports/experiments/transformer_best576_model_summary_report.py \
        --tuning-dir experiments/transformer_age/transformer_finetune_mps_v1_202603090229 \
        --final-run-dir experiments/transformer_age/transformer_best576_final_202603101922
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
import pandas as pd
import yaml

# Ensure project root is importable.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from src.models.transformer_age import MaskedTransformerRegressor

REPORT_ID = "transformer_finetune_best576_model_summary_v1"
REPORT_TITLE = "ChronoSense Transformer Finetune + Best576 Model Summary"
REPORT_SCOPE = "Transformer tuning sweep summary, selected best config, and final best576 retrain"
DEFAULT_TUNING_DIR = "experiments/transformer_age/transformer_finetune_mps_v1_202603090229"
DEFAULT_FINAL_RUN_DIR = "experiments/transformer_age/transformer_best576_final_202603101922"
DEFAULT_BASELINE_RUN_DIR = "experiments/transformer_age/transformer_e2e_mps_202603090114"
DEFAULT_OUTPUT_FILENAME = "transformer_finetune_best576_model_summary.html"


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(read_text(path))


def load_json(path: Path) -> Any:
    return json.loads(read_text(path))


def parse_training_log(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing training log: {csv_path}")
    df = pd.read_csv(csv_path)
    required = {"epoch", "train_loss", "val_loss", "val_mae", "val_r2", "lr"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"training_log.csv missing columns: {sorted(missing)}")
    return df


def img_file_to_base64(path: Path) -> str:
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def fig_to_base64(fig: plt.Figure, dpi: int = 150) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


def fmt_num(v: Any, digits: int = 3) -> str:
    if isinstance(v, (int, float)):
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return "N/A"
        if abs(v) >= 1000:
            return f"{v:,.0f}"
        return f"{v:.{digits}f}"
    return str(v)


def fmt_pct(v: float) -> str:
    sign = "+" if v >= 0 else ""
    return f"{sign}{v:.2f}%"


def flatten_config_signature(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "windowing.seq_len": int(config["windowing"]["seq_len"]),
        "windowing.stride_ratio": float(config["windowing"]["stride_ratio"]),
        "model.d_model": int(config["model"]["d_model"]),
        "model.nhead": int(config["model"]["nhead"]),
        "model.num_layers": int(config["model"]["num_layers"]),
        "model.dim_feedforward": int(config["model"]["dim_feedforward"]),
        "model.dropout": float(config["model"]["dropout"]),
        "model.hour_emb_dim": int(config["model"]["hour_emb_dim"]),
        "model.day_emb_dim": int(config["model"]["day_emb_dim"]),
        "model.intensity_proj_dim": int(config["model"]["intensity_proj_dim"]),
        "training.batch_size": int(config["training"]["batch_size"]),
        "training.learning_rate": float(config["training"]["learning_rate"]),
        "training.weight_decay": float(config["training"]["weight_decay"]),
    }


def build_model_from_config(config: dict[str, Any]) -> MaskedTransformerRegressor:
    cfg = config["model"]
    return MaskedTransformerRegressor(
        d_model=int(cfg["d_model"]),
        nhead=int(cfg["nhead"]),
        num_layers=int(cfg["num_layers"]),
        dim_feedforward=int(cfg["dim_feedforward"]),
        dropout=float(cfg["dropout"]),
        hour_emb_dim=int(cfg["hour_emb_dim"]),
        day_emb_dim=int(cfg["day_emb_dim"]),
        intensity_proj_dim=int(cfg["intensity_proj_dim"]),
        max_seq_len=int(cfg["max_seq_len"]),
    )


def module_param_breakdown(model: MaskedTransformerRegressor) -> dict[str, int]:
    counts = defaultdict(int)
    for name, param in model.named_parameters():
        if name.startswith("hour_embedding"):
            counts["Hour embedding"] += param.numel()
        elif name.startswith("day_embedding"):
            counts["Day embedding"] += param.numel()
        elif name.startswith("intensity_projection"):
            counts["Intensity projection"] += param.numel()
        elif name.startswith("input_projection"):
            counts["Input projection"] += param.numel()
        elif name.startswith("position_embedding"):
            counts["Position embedding"] += param.numel()
        elif name.startswith("input_norm"):
            counts["Input norm"] += param.numel()
        elif name.startswith("encoder"):
            counts["Transformer encoder"] += param.numel()
        elif name.startswith("head"):
            counts["Regression head"] += param.numel()
        else:
            counts["Other"] += param.numel()
    return dict(counts)


def load_tuning_summary(path: Path) -> pd.DataFrame:
    rows = load_json(path)
    if not rows:
        raise ValueError(f"Tuning summary is empty: {path}")
    df = pd.DataFrame(rows)
    required = {
        "trial",
        "val_mae",
        "val_r2",
        "windowing.seq_len",
        "windowing.stride_ratio",
        "model.d_model",
        "model.nhead",
        "model.num_layers",
        "model.dim_feedforward",
        "model.dropout",
        "model.hour_emb_dim",
        "model.day_emb_dim",
        "model.intensity_proj_dim",
        "training.batch_size",
        "training.learning_rate",
        "training.weight_decay",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Tuning summary missing columns: {sorted(missing)}")
    return df


def best_trial_from_summary(df: pd.DataFrame) -> int:
    return int(df.sort_values("val_mae", ascending=True).iloc[0]["trial"])


def load_optuna_trial_states(tuning_dir: Path, study_name: str) -> dict[str, int]:
    db_path = tuning_dir / "optuna.db"
    if not db_path.exists():
        return {}
    try:
        import optuna

        study = optuna.load_study(study_name=study_name, storage=f"sqlite:///{db_path}")
    except Exception:
        return {}
    return dict(Counter(trial.state.name for trial in study.trials))


def build_final_training_dynamics_chart(df: pd.DataFrame, best_epoch: int) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
    ax1, ax2, ax3, ax4 = axes.flatten()

    ax1.plot(df["epoch"], df["train_loss"], label="Train loss", color="#0a6e8a")
    ax1.plot(df["epoch"], df["val_loss"], label="Window val loss", color="#fb8500")
    ax1.axvline(best_epoch, color="#2a9d8f", linestyle="--", linewidth=1.2, label=f"Best epoch={best_epoch}")
    ax1.set_title("Loss curves")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("MSE")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8)

    ax2.plot(df["epoch"], df["val_mae"], color="#fb8500")
    ax2.axvline(best_epoch, color="#2a9d8f", linestyle="--", linewidth=1.2)
    ax2.set_title("Window-level validation MAE")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("MAE (years)")
    ax2.grid(alpha=0.25)

    ax3.plot(df["epoch"], df["val_r2"], color="#2a9d8f")
    ax3.axhline(0.0, color="#999999", linestyle="--", linewidth=1)
    ax3.axvline(best_epoch, color="#2a9d8f", linestyle="--", linewidth=1.2)
    ax3.set_title("Window-level validation R2")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("R2")
    ax3.grid(alpha=0.25)

    ax4.plot(df["epoch"], df["lr"], color="#6a4c93")
    ax4.set_title("Learning rate")
    ax4.set_xlabel("Epoch")
    ax4.set_ylabel("LR")
    ax4.grid(alpha=0.25)
    ax4.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))

    fig.tight_layout()
    return fig_to_base64(fig)


def build_metric_bar_chart(metrics: dict[str, dict[str, float]]) -> str:
    splits = ["train", "val", "test"]
    mae_vals = [metrics[s]["mae"] for s in splits]
    rmse_vals = [metrics[s]["rmse"] for s in splits]
    r2_vals = [metrics[s]["r2"] for s in splits]
    c_vals = [metrics[s].get("c_index", float("nan")) for s in splits]

    fig, axes = plt.subplots(1, 4, figsize=(14, 4.8))
    colors = ["#0a6e8a", "#fb8500", "#2a9d8f"]

    axes[0].bar(splits, mae_vals, color=colors)
    axes[0].set_title("MAE")
    axes[0].set_ylabel("Years")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(splits, rmse_vals, color=colors)
    axes[1].set_title("RMSE")
    axes[1].set_ylabel("Years")
    axes[1].grid(axis="y", alpha=0.25)

    axes[2].bar(splits, r2_vals, color=colors)
    axes[2].set_title("R2")
    axes[2].set_ylabel("R2")
    axes[2].grid(axis="y", alpha=0.25)

    axes[3].bar(splits, c_vals, color=colors)
    axes[3].set_title("C-index")
    axes[3].set_ylabel("C-index")
    axes[3].set_ylim(0.0, 1.0)
    axes[3].grid(axis="y", alpha=0.25)

    for ax in axes:
        for label in ax.get_xticklabels():
            label.set_fontsize(9)

    fig.tight_layout()
    return fig_to_base64(fig)


def build_tuning_progress_chart(tuning_df: pd.DataFrame, best_trial: int) -> str:
    ordered = tuning_df.sort_values("trial").copy()
    ordered["best_so_far"] = ordered["val_mae"].cummin()
    best_row = ordered.loc[ordered["trial"] == best_trial].iloc[0]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(ordered["trial"], ordered["val_mae"], marker="o", linewidth=1.5, color="#9db4c0", label="Trial val_mae")
    ax.plot(ordered["trial"], ordered["best_so_far"], linewidth=2.5, color="#0a6e8a", label="Best-so-far val_mae")
    ax.scatter(
        [best_row["trial"]],
        [best_row["val_mae"]],
        s=100,
        marker="*",
        color="#ef476f",
        zorder=5,
        label=f"Best trial #{best_trial}",
    )
    ax.set_xlabel("Trial number")
    ax.set_ylabel("Validation MAE")
    ax.set_title("Finetune sweep progress")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return fig_to_base64(fig)


def _draw_box_with_jitter(ax: plt.Axes, df: pd.DataFrame, col: str, title: str) -> None:
    grouped = []
    labels = []
    for value, sub in sorted(df.groupby(col), key=lambda item: str(item[0])):
        grouped.append(sub["val_mae"].values)
        labels.append(str(value))

    ax.boxplot(grouped, tick_labels=labels, patch_artist=True, boxprops={"facecolor": "#d9eef7"})
    rng = np.random.default_rng(42)
    for idx, vals in enumerate(grouped, start=1):
        jitter = rng.normal(0.0, 0.045, size=len(vals))
        ax.scatter(np.full(len(vals), idx) + jitter, vals, alpha=0.65, s=18, color="#0a6e8a")

    ax.set_title(title)
    ax.set_ylabel("Validation MAE")
    ax.grid(axis="y", alpha=0.2)


def build_categorical_effects_chart(tuning_df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    params = [
        ("windowing.seq_len", "seq_len"),
        ("windowing.stride_ratio", "stride_ratio"),
        ("model.d_model", "d_model"),
        ("model.nhead", "nhead"),
        ("model.num_layers", "num_layers"),
        ("training.batch_size", "batch_size"),
    ]

    for ax, (col, title) in zip(axes.flatten(), params):
        _draw_box_with_jitter(ax, tuning_df, col, title)
        ax.set_xlabel(col)

    fig.suptitle("Categorical hyperparameters vs validation MAE", y=1.02, fontsize=14)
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
    for ax, (col, use_log, title) in zip(axes, specs):
        ax.scatter(tuning_df[col], tuning_df["val_mae"], alpha=0.75, s=28, color="#0a6e8a")
        ax.scatter(
            [best_row[col]],
            [best_row["val_mae"]],
            s=110,
            marker="*",
            color="#ef476f",
            label="Best trial",
            zorder=5,
        )
        if use_log:
            ax.set_xscale("log")
        ax.set_xlabel(col)
        ax.set_ylabel("Validation MAE")
        ax.set_title(f"{title} vs val_mae")
        ax.grid(alpha=0.2)
        ax.legend(loc="best")

    fig.tight_layout()
    return fig_to_base64(fig)


def build_param_breakdown_chart(counts: dict[str, int]) -> str:
    labels = list(counts.keys())
    values = list(counts.values())
    colors = ["#0a6e8a", "#2a9d8f", "#fb8500", "#6a4c93", "#8d99ae", "#adb5bd", "#ef476f", "#90be6d"][: len(values)]

    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    ax.pie(
        values,
        labels=labels,
        autopct=lambda pct: f"{pct:.1f}%",
        startangle=120,
        colors=colors,
        wedgeprops={"linewidth": 1, "edgecolor": "white"},
    )
    ax.set_title("Selected transformer parameter allocation")
    fig.tight_layout()
    return fig_to_base64(fig)


def build_run_comparison_chart(run_rows: list[dict[str, Any]]) -> str:
    labels = [row["label"] for row in run_rows]
    mae_vals = [row["metrics"]["test"]["mae"] for row in run_rows]
    r2_vals = [row["metrics"]["test"]["r2"] for row in run_rows]
    c_vals = [row["metrics"]["test"].get("c_index", float("nan")) for row in run_rows]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    colors = ["#8d99ae", "#0a6e8a", "#2a9d8f"]

    axes[0].bar(labels, mae_vals, color=colors[: len(labels)])
    axes[0].set_title("Test MAE")
    axes[0].set_ylabel("Years")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(labels, r2_vals, color=colors[: len(labels)])
    axes[1].set_title("Test R2")
    axes[1].set_ylabel("R2")
    axes[1].grid(axis="y", alpha=0.25)

    axes[2].bar(labels, c_vals, color=colors[: len(labels)])
    axes[2].set_title("Test C-index")
    axes[2].set_ylabel("C-index")
    axes[2].set_ylim(0.0, 1.0)
    axes[2].grid(axis="y", alpha=0.25)

    for ax in axes:
        ax.tick_params(axis="x", labelrotation=18)

    fig.tight_layout()
    return fig_to_base64(fig)


def build_top_trials_rows(tuning_df: pd.DataFrame, top_n: int = 8) -> str:
    ordered = tuning_df.sort_values("val_mae").head(top_n)
    rows = []
    for _, row in ordered.iterrows():
        rows.append(
            "<tr>"
            f"<td>{int(row['trial'])}</td>"
            f"<td>{float(row['val_mae']):.4f}</td>"
            f"<td>{float(row['val_r2']):.4f}</td>"
            f"<td>{int(row['windowing.seq_len'])}</td>"
            f"<td>{float(row['windowing.stride_ratio']):.1f}</td>"
            f"<td>{int(row['model.d_model'])}</td>"
            f"<td>{int(row['model.nhead'])}</td>"
            f"<td>{int(row['model.num_layers'])}</td>"
            f"<td>{int(row['model.dim_feedforward'])}</td>"
            f"<td>{float(row['model.dropout']):.3f}</td>"
            f"<td>{int(row['training.batch_size'])}</td>"
            f"<td>{float(row['training.learning_rate']):.3e}</td>"
            f"<td>{float(row['training.weight_decay']):.3e}</td>"
            "</tr>"
        )
    return "".join(rows)


def build_topk_eval_rows(topk_rows: list[dict[str, Any]]) -> str:
    rows = []
    for row in topk_rows:
        rows.append(
            "<tr>"
            f"<td>{int(row['rank'])}</td>"
            f"<td>{int(row['trial'])}</td>"
            f"<td>{float(row['val_mae']):.4f}</td>"
            f"<td>{float(row['test_mae']):.4f}</td>"
            f"<td>{float(row['test_r2']):.4f}</td>"
            f"<td>{fmt_num(row.get('test_c_index'), 4)}</td>"
            "</tr>"
        )
    return "".join(rows)


def summarize_parameter_findings(
    tuning_df: pd.DataFrame,
    topk_rows: list[dict[str, Any]],
    best_trial_metrics: dict[str, dict[str, float]],
    final_metrics: dict[str, dict[str, float]],
    baseline_metrics: dict[str, dict[str, float]],
) -> list[str]:
    findings: list[str] = []

    def best_group(col: str) -> tuple[Any, float]:
        grouped = tuning_df.groupby(col)["val_mae"].mean().sort_values()
        return grouped.index[0], float(grouped.iloc[0])

    seq_v, seq_mae = best_group("windowing.seq_len")
    stride_v, stride_mae = best_group("windowing.stride_ratio")
    d_model_v, d_model_mae = best_group("model.d_model")
    nhead_v, nhead_mae = best_group("model.nhead")
    layers_v, layers_mae = best_group("model.num_layers")

    findings.append(f"seq_len={seq_v} has the best mean val_mae ({seq_mae:.3f}) across completed trials.")
    findings.append(f"stride_ratio={stride_v:.1f} has the best mean val_mae ({stride_mae:.3f}) and aligns with the selected run.")
    findings.append(f"d_model={d_model_v} and nhead={nhead_v} are the strongest width/attention settings by mean val_mae ({d_model_mae:.3f}, {nhead_mae:.3f}).")
    findings.append(f"num_layers={layers_v} gives the best mean val_mae ({layers_mae:.3f}); the sweep did not reward deeper stacks here.")

    if topk_rows:
        best_eval = topk_rows[0]
        findings.append(
            f"Post-eval rank 1 is trial {int(best_eval['trial'])} with test_mae={float(best_eval['test_mae']):.3f} and test_r2={float(best_eval['test_r2']):.4f}."
        )

    baseline_test_mae = float(baseline_metrics["test"]["mae"])
    final_test_mae = float(final_metrics["test"]["mae"])
    best_trial_test_mae = float(best_trial_metrics["test"]["mae"])
    final_improvement = baseline_test_mae - final_test_mae
    trial_gap = final_test_mae - best_trial_test_mae

    findings.append(
        f"The final best576 retrain improves over the earlier e2e baseline by {final_improvement:.3f} test MAE years and {final_metrics['test']['r2'] - baseline_metrics['test']['r2']:+.4f} test R2."
    )
    findings.append(
        f"The final retrain stays close to the original tuning winner: test_mae delta vs best trial is {trial_gap:+.3f} years."
    )
    return findings


def build_run_comparison_rows(run_rows: list[dict[str, Any]], baseline_test_mae: float) -> str:
    rows = []
    for row in run_rows:
        metrics = row["metrics"]
        test = metrics["test"]
        delta = baseline_test_mae - float(test["mae"])
        delta_pct = 100.0 * delta / baseline_test_mae if baseline_test_mae != 0.0 else 0.0
        rows.append(
            "<tr>"
            f"<td>{row['label']}</td>"
            f"<td>{row['role']}</td>"
            f"<td>{float(metrics['val']['mae']):.3f}</td>"
            f"<td>{float(test['mae']):.3f}</td>"
            f"<td>{float(test['r2']):.4f}</td>"
            f"<td>{fmt_num(test.get('c_index'), 4)}</td>"
            f"<td>{delta:.3f} ({fmt_pct(delta_pct)})</td>"
            "</tr>"
        )
    return "".join(rows)


def build_html(
    *,
    repo_root: Path,
    tuning_dir: Path,
    final_run_dir: Path,
    baseline_run_dir: Path,
    tuning_df: pd.DataFrame,
    best_trial: int,
    best_config: dict[str, Any],
    final_config: dict[str, Any],
    topk_rows: list[dict[str, Any]],
    best_trial_metrics: dict[str, dict[str, float]],
    final_metrics: dict[str, dict[str, float]],
    baseline_metrics: dict[str, dict[str, float]],
    final_train_df: pd.DataFrame,
    state_counts: dict[str, int],
    module_counts: dict[str, int],
    charts: dict[str, str],
    findings: list[str],
) -> str:
    def embed_img(key: str, alt: str) -> str:
        data = charts.get(key, "")
        if not data:
            return f'<div class="missing">Missing chart: {alt}</div>'
        return f'<img src="data:image/png;base64,{data}" alt="{alt}" />'

    generated_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    run_name = final_run_dir.name
    best_row = tuning_df.sort_values("val_mae").iloc[0]
    second_row = tuning_df.sort_values("val_mae").iloc[1] if len(tuning_df) > 1 else None
    best_gap = ""
    if second_row is not None:
        best_gap = f"{float(second_row['val_mae']) - float(best_row['val_mae']):.4f}"

    complete = int(state_counts.get("COMPLETE", len(tuning_df)))
    pruned = int(state_counts.get("PRUNED", 0))
    total_trials = complete + pruned if (complete + pruned) > 0 else len(tuning_df)

    final_best_epoch = int(final_train_df.loc[final_train_df["val_mae"].idxmin(), "epoch"])
    final_best_window_val_mae = float(final_train_df["val_mae"].min())
    final_best_window_val_r2 = float(final_train_df.loc[final_train_df["val_mae"].idxmin(), "val_r2"])

    best_signature = flatten_config_signature(best_config)
    final_signature = flatten_config_signature(final_config)
    config_match = best_signature == final_signature

    run_rows = [
        {"label": "transformer_e2e", "role": "baseline", "metrics": baseline_metrics},
        {"label": f"trial_{best_trial}", "role": "tuning winner", "metrics": best_trial_metrics},
        {"label": "best576_final", "role": "selected retrain", "metrics": final_metrics},
    ]
    comparison_rows = build_run_comparison_rows(run_rows, float(baseline_metrics["test"]["mae"]))
    findings_html = "".join(f"<li>{item}</li>" for item in findings)
    top_trials_rows = build_top_trials_rows(tuning_df)
    topk_eval_rows = build_topk_eval_rows(topk_rows)
    param_rows = "".join(
        f"<tr><td>{name}</td><td>{count:,}</td><td>{100.0 * count / sum(module_counts.values()):.1f}%</td></tr>"
        for name, count in module_counts.items()
    )

    selected_cfg = (
        f"seq_len={best_signature['windowing.seq_len']}, "
        f"stride={best_signature['windowing.stride_ratio']:.1f}, "
        f"d_model={best_signature['model.d_model']}, "
        f"nhead={best_signature['model.nhead']}, "
        f"layers={best_signature['model.num_layers']}, "
        f"ff={best_signature['model.dim_feedforward']}, "
        f"dropout={best_signature['model.dropout']:.3f}, "
        f"hour_emb={best_signature['model.hour_emb_dim']}, "
        f"day_emb={best_signature['model.day_emb_dim']}, "
        f"intensity_proj={best_signature['model.intensity_proj_dim']}, "
        f"batch={best_signature['training.batch_size']}, "
        f"lr={best_signature['training.learning_rate']:.3e}, "
        f"wd={best_signature['training.weight_decay']:.3e}"
    )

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
      --accent: #0a6e8a;
      --accent2: #fb8500;
      --line: #dbe6ef;
      --good: #2a9d8f;
      --warn: #ef476f;
      --shadow: 0 6px 20px rgba(0, 0, 0, 0.08);
      --radius: 14px;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: radial-gradient(circle at 20% 0%, #e8f3ff 0%, #f4f7fb 45%, #f6f8fc 100%);
      color: var(--text);
      font-family: "Avenir Next", "Segoe UI", "Helvetica Neue", Arial, sans-serif;
      line-height: 1.6;
    }}
    .hero {{
      background: linear-gradient(125deg, #0a6e8a, #1f5d8b 60%, #2a9d8f);
      color: white;
      padding: 40px 24px 32px;
    }}
    .hero-wrap {{
      max-width: 1180px;
      margin: 0 auto;
    }}
    .hero h1 {{
      margin: 0 0 8px 0;
      font-size: 2rem;
      letter-spacing: 0.2px;
    }}
    .hero p {{
      margin: 0;
      opacity: 0.96;
    }}
    .container {{
      max-width: 1180px;
      margin: 0 auto;
      padding: 20px 16px 40px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 12px;
      margin-top: -24px;
      margin-bottom: 18px;
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      padding: 14px;
      box-shadow: var(--shadow);
    }}
    .kpi-number {{
      font-size: 1.5rem;
      font-weight: 700;
      color: var(--accent);
    }}
    .kpi-label {{
      color: var(--muted);
      font-size: 0.84rem;
      margin-top: 2px;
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
      font-size: 1.25rem;
      border-bottom: 2px solid #d9eef7;
      padding-bottom: 7px;
    }}
    h3 {{
      margin: 14px 0 10px 0;
      font-size: 1.02rem;
    }}
    p {{
      margin: 8px 0;
    }}
    .note {{
      background: #eef7fb;
      border-left: 4px solid var(--accent);
      padding: 10px 12px;
      border-radius: 8px;
      margin: 10px 0;
    }}
    .warn {{
      background: #fff2f5;
      border-left-color: var(--warn);
    }}
    .row {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 14px;
      align-items: start;
    }}
    .row-3 {{
      display: grid;
      grid-template-columns: 1fr 1fr 1fr;
      gap: 12px;
      align-items: start;
    }}
    .figure-stack {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 16px;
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
    ul {{
      padding-left: 18px;
    }}
    .footer {{
      margin-top: 18px;
      color: var(--muted);
      font-size: 0.84rem;
      text-align: center;
    }}
    @media (max-width: 960px) {{
      .row, .row-3 {{
        grid-template-columns: 1fr;
      }}
    }}
  </style>
</head>
<body>
  <div class="hero">
    <div class="hero-wrap">
      <h1>{REPORT_TITLE}</h1>
      <p>Scope: {REPORT_SCOPE}</p>
      <p>Generated: {generated_ts}</p>
    </div>
  </div>

  <div class="container">
    <div class="grid">
      <div class="card"><div class="kpi-number">#{best_trial}</div><div class="kpi-label">Best Tuning Trial</div></div>
      <div class="card"><div class="kpi-number">{float(best_row['val_mae']):.4f}</div><div class="kpi-label">Best Trial Val MAE</div></div>
      <div class="card"><div class="kpi-number">{float(final_metrics['test']['mae']):.3f}</div><div class="kpi-label">Final Run Test MAE</div></div>
      <div class="card"><div class="kpi-number">{float(final_metrics['test']['r2']):.4f}</div><div class="kpi-label">Final Run Test R2</div></div>
      <div class="card"><div class="kpi-number">{fmt_num(final_metrics['test'].get('c_index'), 4)}</div><div class="kpi-label">Final Run Test C-index</div></div>
      <div class="card"><div class="kpi-number">{complete}/{total_trials}</div><div class="kpi-label">Completed Trials</div></div>
      <div class="card"><div class="kpi-number">{pruned}</div><div class="kpi-label">Pruned Trials</div></div>
      <div class="card"><div class="kpi-number">{"Yes" if config_match else "No"}</div><div class="kpi-label">Final Run Matches Best Config</div></div>
    </div>

    <div class="section">
      <h2>1. Selection Snapshot</h2>
      <table>
        <tr><th>Item</th><th>Value</th></tr>
        <tr><td>Report ID</td><td><code>{REPORT_ID}</code></td></tr>
        <tr><td>Tuning directory</td><td><code>{tuning_dir}</code></td></tr>
        <tr><td>Final run directory</td><td><code>{final_run_dir}</code></td></tr>
        <tr><td>Baseline run directory</td><td><code>{baseline_run_dir}</code></td></tr>
        <tr><td>Best-vs-second trial gap</td><td>{best_gap or "N/A"} val_mae</td></tr>
        <tr><td>Selected config</td><td><code>{selected_cfg}</code></td></tr>
        <tr><td>Final run config parity</td><td>{"Exact match to tuning best_config.yaml" if config_match else "Final run differs from tuning best_config.yaml"}</td></tr>
      </table>
      <div class="note">
        The final best576 run reuses the winning transformer configuration from the finetune sweep. The sweep chooses checkpoints on
        window-level validation MAE from <code>training_log.csv</code>, while <code>final_metrics.json</code> is participant-level evaluation after window aggregation.
      </div>
      <div class="note warn">
        For the selected final run, the best window-level checkpoint is epoch {final_best_epoch} with val_mae={final_best_window_val_mae:.3f} and val_r2={final_best_window_val_r2:.4f}.
        The participant-level validation MAE for the saved final checkpoint is {float(final_metrics['val']['mae']):.3f}, so those two numbers should not be read as the same metric.
      </div>
    </div>

    <div class="section">
      <h2>2. Finetune Sweep Summary</h2>
      <div class="row">
        <div>{embed_img("tuning_progress", "Tuning progress")}</div>
        <div>{embed_img("optuna_importance", "Optuna parameter importance")}</div>
      </div>
      <div class="row">
        <div>{embed_img("categorical_effects", "Categorical parameter effects")}</div>
        <div>{embed_img("continuous_effects", "Continuous parameter effects")}</div>
      </div>
      <h3>Top Completed Trials</h3>
      <table>
        <tr>
          <th>Trial</th><th>val_mae</th><th>val_r2</th><th>seq_len</th><th>stride</th>
          <th>d_model</th><th>nhead</th><th>layers</th><th>ff</th><th>dropout</th>
          <th>batch</th><th>lr</th><th>weight_decay</th>
        </tr>
        {top_trials_rows}
      </table>
      <h3>Top-K Post-eval Trials</h3>
      <table>
        <tr><th>Rank</th><th>Trial</th><th>val_mae</th><th>test_mae</th><th>test_r2</th><th>test_c_index</th></tr>
        {topk_eval_rows}
      </table>
      <h3>Findings</h3>
      <ul>
        {findings_html}
      </ul>
    </div>

    <div class="section">
      <h2>3. Final Best576 Run</h2>
      <div class="figure-stack">
        <div>{embed_img("final_training_dynamics", "Final training dynamics")}</div>
        <div>{embed_img("final_metric_bars", "Final participant-level split metrics")}</div>
      </div>
      <table>
        <tr><th>Split</th><th>MAE</th><th>RMSE</th><th>R2</th><th>C-index</th><th>Median AE</th></tr>
        <tr><td>Train</td><td>{float(final_metrics['train']['mae']):.3f}</td><td>{float(final_metrics['train']['rmse']):.3f}</td><td>{float(final_metrics['train']['r2']):.4f}</td><td>{fmt_num(final_metrics['train'].get('c_index'), 4)}</td><td>{float(final_metrics['train']['median_ae']):.3f}</td></tr>
        <tr><td>Validation</td><td>{float(final_metrics['val']['mae']):.3f}</td><td>{float(final_metrics['val']['rmse']):.3f}</td><td>{float(final_metrics['val']['r2']):.4f}</td><td>{fmt_num(final_metrics['val'].get('c_index'), 4)}</td><td>{float(final_metrics['val']['median_ae']):.3f}</td></tr>
        <tr><td>Test</td><td>{float(final_metrics['test']['mae']):.3f}</td><td>{float(final_metrics['test']['rmse']):.3f}</td><td>{float(final_metrics['test']['r2']):.4f}</td><td>{fmt_num(final_metrics['test'].get('c_index'), 4)}</td><td>{float(final_metrics['test']['median_ae']):.3f}</td></tr>
      </table>
      <div class="note">
        This table is participant-level evaluation from <code>{final_run_dir / "metrics" / "final_metrics.json"}</code>.
        It is the right table to use for cross-run comparison. The chart above labeled "Window-level validation MAE" comes from the training loop and is only for checkpoint-selection dynamics.
      </div>
      <div class="row-3">
        <div>{embed_img("scatter_train", "Train scatter")}</div>
        <div>{embed_img("scatter_val", "Validation scatter")}</div>
        <div>{embed_img("scatter_test", "Test scatter")}</div>
      </div>
      <div class="row">
        <div>{embed_img("residuals_test", "Test residuals")}</div>
        <div>{embed_img("error_distribution_test", "Test error distribution")}</div>
      </div>
    </div>

    <div class="section">
      <h2>4. Cross-run Comparison</h2>
      <div>{embed_img("run_comparison", "Run comparison")}</div>
      <table>
        <tr><th>Run</th><th>Role</th><th>Val MAE</th><th>Test MAE</th><th>Test R2</th><th>Test C-index</th><th>Test MAE Gain vs e2e</th></tr>
        {comparison_rows}
      </table>
      <div class="note">
        Positive gain means lower test MAE than the earlier <code>{baseline_run_dir.name}</code> transformer run.
        The selected final retrain is not materially different from the original tuning winner, which is what you want from a stable hyperparameter selection.
      </div>
    </div>

    <div class="section">
      <h2>5. Architecture Snapshot</h2>
      <div class="row">
        <div>{embed_img("param_breakdown", "Parameter breakdown")}</div>
        <div>
          <table>
            <tr><th>Module</th><th>Params</th><th>Share</th></tr>
            {param_rows}
            <tr><th>Total</th><th>{sum(module_counts.values()):,}</th><th>100%</th></tr>
          </table>
          <p><strong>Selected run:</strong> <code>d_model={best_signature['model.d_model']}</code>, <code>nhead={best_signature['model.nhead']}</code>, <code>num_layers={best_signature['model.num_layers']}</code>, <code>dim_feedforward={best_signature['model.dim_feedforward']}</code></p>
          <p><strong>Temporal setup:</strong> <code>seq_len={best_signature['windowing.seq_len']}</code>, <code>stride_ratio={best_signature['windowing.stride_ratio']:.1f}</code>, <code>hour_emb_dim={best_signature['model.hour_emb_dim']}</code>, <code>day_emb_dim={best_signature['model.day_emb_dim']}</code></p>
        </div>
      </div>
    </div>

    <div class="section">
      <h2>6. Reproducibility</h2>
      <p>Best config file: <code>{tuning_dir / "best_config.yaml"}</code></p>
      <p>Best trial metrics file: <code>{tuning_dir / f"trial_{best_trial}" / "metrics" / "final_metrics_eval_only.json"}</code></p>
      <p>Final run metrics file: <code>{final_run_dir / "metrics" / "final_metrics.json"}</code></p>
      <p>Report generator: <code>{repo_root / "scripts" / "report_generation" / "transformer_best576_model_summary_report.py"}</code></p>
      <p>Rebuild command:</p>
      <p><code>python scripts/reports/experiments/transformer_best576_model_summary_report.py --tuning-dir {tuning_dir.relative_to(repo_root)} --final-run-dir {final_run_dir.relative_to(repo_root)} --baseline-run-dir {baseline_run_dir.relative_to(repo_root)}</code></p>
    </div>

    <div class="footer">
      {REPORT_ID} | {run_name} | Generated from transformer tuning and final-run artifacts
    </div>
  </div>
</body>
</html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate transformer tuning + best576 HTML summary.")
    parser.add_argument("--tuning-dir", type=str, default=DEFAULT_TUNING_DIR, help="Path to transformer tuning directory.")
    parser.add_argument("--final-run-dir", type=str, default=DEFAULT_FINAL_RUN_DIR, help="Path to selected final transformer run.")
    parser.add_argument("--baseline-run-dir", type=str, default=DEFAULT_BASELINE_RUN_DIR, help="Path to earlier transformer baseline run.")
    parser.add_argument("--output", type=str, default=None, help="Output HTML path.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    tuning_dir = (repo_root / args.tuning_dir).resolve()
    final_run_dir = (repo_root / args.final_run_dir).resolve()
    baseline_run_dir = (repo_root / args.baseline_run_dir).resolve()

    if not tuning_dir.exists():
        raise FileNotFoundError(f"Tuning dir does not exist: {tuning_dir}")
    if not final_run_dir.exists():
        raise FileNotFoundError(f"Final run dir does not exist: {final_run_dir}")
    if not baseline_run_dir.exists():
        raise FileNotFoundError(f"Baseline run dir does not exist: {baseline_run_dir}")

    tuning_df = load_tuning_summary(tuning_dir / "tuning_summary.json")
    best_trial = best_trial_from_summary(tuning_df)
    best_config = load_yaml(tuning_dir / "best_config.yaml")
    final_config = load_yaml(final_run_dir / "config.yaml")

    topk_rows = load_json(tuning_dir / "topk_eval_summary.json")
    best_trial_metrics = load_json(tuning_dir / f"trial_{best_trial}" / "metrics" / "final_metrics_eval_only.json")
    final_metrics = load_json(final_run_dir / "metrics" / "final_metrics.json")
    baseline_metrics = load_json(baseline_run_dir / "metrics" / "final_metrics.json")
    final_train_df = parse_training_log(final_run_dir / "metrics" / "training_log.csv")

    states = load_optuna_trial_states(tuning_dir, str(best_config["tuning"]["study_name"]))
    model = build_model_from_config(best_config)
    module_counts = module_param_breakdown(model)
    final_best_epoch = int(final_train_df.loc[final_train_df["val_mae"].idxmin(), "epoch"])

    run_rows = [
        {"label": "transformer_e2e", "metrics": baseline_metrics},
        {"label": f"trial_{best_trial}", "metrics": best_trial_metrics},
        {"label": "best576_final", "metrics": final_metrics},
    ]

    charts = {
        "tuning_progress": build_tuning_progress_chart(tuning_df, best_trial=best_trial),
        "categorical_effects": build_categorical_effects_chart(tuning_df),
        "continuous_effects": build_continuous_effects_chart(tuning_df, best_trial=best_trial),
        "final_training_dynamics": build_final_training_dynamics_chart(final_train_df, best_epoch=final_best_epoch),
        "final_metric_bars": build_metric_bar_chart(final_metrics),
        "run_comparison": build_run_comparison_chart(run_rows),
        "param_breakdown": build_param_breakdown_chart(module_counts),
        "optuna_importance": img_file_to_base64(tuning_dir / "plots" / "param_importance.png"),
        "scatter_train": img_file_to_base64(final_run_dir / "plots" / "scatter_train.png"),
        "scatter_val": img_file_to_base64(final_run_dir / "plots" / "scatter_val.png"),
        "scatter_test": img_file_to_base64(final_run_dir / "plots" / "scatter_test.png"),
        "residuals_test": img_file_to_base64(final_run_dir / "plots" / "residuals_test.png"),
        "error_distribution_test": img_file_to_base64(final_run_dir / "plots" / "error_distribution_test.png"),
    }

    findings = summarize_parameter_findings(
        tuning_df=tuning_df,
        topk_rows=topk_rows,
        best_trial_metrics=best_trial_metrics,
        final_metrics=final_metrics,
        baseline_metrics=baseline_metrics,
    )

    html = build_html(
        repo_root=repo_root,
        tuning_dir=tuning_dir,
        final_run_dir=final_run_dir,
        baseline_run_dir=baseline_run_dir,
        tuning_df=tuning_df,
        best_trial=best_trial,
        best_config=best_config,
        final_config=final_config,
        topk_rows=topk_rows,
        best_trial_metrics=best_trial_metrics,
        final_metrics=final_metrics,
        baseline_metrics=baseline_metrics,
        final_train_df=final_train_df,
        state_counts=states,
        module_counts=module_counts,
        charts=charts,
        findings=findings,
    )

    output_path = Path(args.output).resolve() if args.output else final_run_dir / "reports" / DEFAULT_OUTPUT_FILENAME
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")

    print(f"Best trial: {best_trial}")
    print(f"Output: {output_path}")
    print(f"Size: {output_path.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
