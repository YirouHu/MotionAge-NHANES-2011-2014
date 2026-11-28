"""Generate one-off experiment notes for LSTM tuning with best-trial analysis.

Usage:
    python scripts/reports/experiments/lstm_tuning_best_trial_report.py
    python scripts/reports/experiments/lstm_tuning_best_trial_report.py --tuning-dir experiments/lstm_age_tune_scratch/tuning_202602220227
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
import torch
import yaml

# Ensure project root is importable.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from src.models.lstm_age import MaskedLSTMRegressor
from src.training.data_pipeline import (
    build_all_dataloaders,
    build_eval_dataloaders,
    load_and_merge,
    split_ids,
)
from src.training.evaluate import evaluate_all_splits, predict
from src.training.trainer import build_model, get_device
from src.visualization.training_plots import plot_all

REPORT_ID = "lstm_tuning_best_trial_analysis_v1"
REPORT_TITLE = "ChronoSense LSTM Tuning Report (Best Trial Deep Dive)"
REPORT_SCOPE = "LSTM age regression tuning summary + best-trial metrics/plots"
DEFAULT_TUNING_DIR = "experiments/lstm_age_tune_scratch/tuning_202602220227"
DEFAULT_OUTPUT_FILENAME = "lstm_tuning_best_trial_experiment_notes.html"


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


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


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(read_text(path))


def load_tuning_summary(summary_path: Path) -> pd.DataFrame:
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing tuning summary: {summary_path}")
    rows = json.loads(read_text(summary_path))
    if not rows:
        raise ValueError(f"Tuning summary is empty: {summary_path}")
    df = pd.DataFrame(rows)
    required = {"trial", "val_mae", "val_r2"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Tuning summary missing columns: {sorted(missing)}")
    return df


def parse_training_log(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing training log: {csv_path}")
    df = pd.read_csv(csv_path)
    expected = {"epoch", "train_loss", "val_loss", "val_mae", "val_r2", "lr"}
    missing = expected.difference(df.columns)
    if missing:
        raise ValueError(f"training_log.csv missing columns: {sorted(missing)}")
    return df


def build_model_from_config(config: dict[str, Any]) -> MaskedLSTMRegressor:
    cfg = config["model"]
    return MaskedLSTMRegressor(
        hidden_size=int(cfg["hidden_size"]),
        num_layers=int(cfg["num_layers"]),
        dropout=float(cfg["dropout"]),
        hour_emb_dim=int(cfg["hour_emb_dim"]),
        day_emb_dim=int(cfg["day_emb_dim"]),
    )


def module_param_breakdown(model: MaskedLSTMRegressor) -> dict[str, int]:
    counts = defaultdict(int)
    for name, param in model.named_parameters():
        if name.startswith("hour_embedding"):
            counts["Hour embedding"] += param.numel()
        elif name.startswith("day_embedding"):
            counts["Day embedding"] += param.numel()
        elif name.startswith("recurrent"):
            counts["LSTM stack"] += param.numel()
        elif name.startswith("head"):
            counts["Regression head"] += param.numel()
        else:
            counts["Other"] += param.numel()
    return dict(counts)


def best_trial_from_summary(df: pd.DataFrame) -> int:
    row = df.sort_values("val_mae", ascending=True).iloc[0]
    return int(row["trial"])


def load_optuna_trial_states(tuning_dir: Path, study_name: str) -> dict[str, int]:
    db_path = tuning_dir / "optuna.db"
    if not db_path.exists():
        return {}
    try:
        study = optuna.load_study(study_name=study_name, storage=f"sqlite:///{db_path}")
    except Exception:
        return {}
    return dict(Counter(t.state.name for t in study.trials))


def load_metrics(path: Path) -> dict[str, dict[str, float]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing metrics file: {path}")
    return json.loads(read_text(path))


def ensure_best_trial_eval_and_plots(
    trial_dir: Path,
    trial_config: dict[str, Any],
    train_df: pd.DataFrame,
    regenerate_missing: bool = True,
    plot_limit_batches: int | None = None,
) -> tuple[dict[str, dict[str, float]], bool]:
    """Ensure best-trial has evaluation metrics and plots.

    Returns:
        (metrics, did_regenerate)
    """
    metrics_path = trial_dir / "metrics" / "final_metrics_eval_only.json"
    plots_dir = trial_dir / "plots"
    required_plots = [
        plots_dir / "loss_curves.png",
        plots_dir / "scatter_train.png",
        plots_dir / "scatter_val.png",
        plots_dir / "scatter_test.png",
        plots_dir / "residuals_test.png",
        plots_dir / "error_distribution_test.png",
    ]

    cached_metrics: dict[str, dict[str, float]] | None = None
    if metrics_path.exists():
        cached_metrics = load_metrics(metrics_path)
    if cached_metrics is not None and all(p.exists() for p in required_plots):
        return cached_metrics, False
    if not regenerate_missing:
        if cached_metrics is None:
            raise FileNotFoundError(
                f"Missing cached metrics for best trial: {metrics_path}. "
                "Run without --no-regenerate to rebuild metrics/plots."
            )
        return cached_metrics, False

    checkpoint_path = trial_dir / "checkpoints" / "best_model.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint for best trial: {checkpoint_path}")

    device = get_device(trial_config)
    torch.manual_seed(int(trial_config["split"]["random_seed"]))
    np.random.seed(int(trial_config["split"]["random_seed"]))

    df = load_and_merge(trial_config)
    id_splits = split_ids(df, trial_config)
    data = build_all_dataloaders(df, id_splits, trial_config, device_is_cuda=device.type == "cuda")
    arrays = data["arrays"]
    eval_loaders = build_eval_dataloaders(arrays, trial_config, device_is_cuda=device.type == "cuda")

    model = build_model(trial_config).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)

    if cached_metrics is None:
        metrics = evaluate_all_splits(model, eval_loaders, arrays, device)
        write_json(metrics_path, metrics)
    else:
        metrics = cached_metrics

    predictions = {}
    for split_name, loader in eval_loaders.items():
        preds, targets = predict(model, loader, device, limit_batches=plot_limit_batches)
        predictions[split_name] = (targets, preds)

    training_log_records = train_df.to_dict(orient="records")
    plot_all(training_log_records, predictions, metrics, trial_dir)
    return metrics, True


def build_training_dynamics_chart(df: pd.DataFrame, best_epoch: int) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    ax1, ax2, ax3, ax4 = axes.flatten()

    ax1.plot(df["epoch"], df["train_loss"], label="Train Loss", color="#0077B6")
    ax1.plot(df["epoch"], df["val_loss"], label="Val Loss", color="#FB8500")
    ax1.axvline(best_epoch, color="#2A9D8F", linestyle="--", linewidth=1.2, label=f"Best Epoch={best_epoch}")
    ax1.set_title("Loss Curves")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("MSE")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8)

    ax2.plot(df["epoch"], df["val_mae"], color="#FB8500")
    ax2.axvline(best_epoch, color="#2A9D8F", linestyle="--", linewidth=1.2)
    ax2.set_title("Validation MAE")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("MAE (years)")
    ax2.grid(alpha=0.25)

    ax3.plot(df["epoch"], df["val_r2"], color="#2A9D8F")
    ax3.axhline(0.0, color="#999999", linestyle="--", linewidth=1)
    ax3.axvline(best_epoch, color="#2A9D8F", linestyle="--", linewidth=1.2)
    ax3.set_title("Validation R²")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("R²")
    ax3.grid(alpha=0.25)

    ax4.plot(df["epoch"], df["lr"], color="#6A4C93")
    ax4.set_title("Learning Rate")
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

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    colors = ["#0077B6", "#FB8500", "#2A9D8F"]

    axes[0].bar(splits, mae_vals, color=colors)
    axes[0].set_title("MAE (lower is better)")
    axes[0].set_ylabel("Years")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(splits, rmse_vals, color=colors)
    axes[1].set_title("RMSE (lower is better)")
    axes[1].set_ylabel("Years")
    axes[1].grid(axis="y", alpha=0.25)

    axes[2].bar(splits, r2_vals, color=colors)
    axes[2].set_title("R² (higher is better)")
    axes[2].set_ylabel("R²")
    axes[2].grid(axis="y", alpha=0.25)

    axes[3].bar(splits, c_vals, color=colors)
    axes[3].set_title("C-index (higher is better)")
    axes[3].set_ylabel("C-index")
    axes[3].set_ylim(0.0, 1.0)
    axes[3].grid(axis="y", alpha=0.25)

    for ax in axes:
        for label in ax.get_xticklabels():
            label.set_fontsize(9)

    fig.tight_layout()
    return fig_to_base64(fig)


def build_param_breakdown_chart(counts: dict[str, int]) -> str:
    labels = list(counts.keys())
    values = list(counts.values())
    colors = ["#0077B6", "#2A9D8F", "#FB8500", "#6A4C93", "#ADB5BD"][: len(values)]

    fig, ax = plt.subplots(figsize=(5.3, 4.2))
    ax.pie(
        values,
        labels=labels,
        autopct=lambda p: f"{p:.1f}%",
        startangle=120,
        colors=colors,
        wedgeprops={"linewidth": 1, "edgecolor": "white"},
    )
    ax.set_title("Best Trial Parameter Allocation")
    fig.tight_layout()
    return fig_to_base64(fig)


def build_tuning_progress_chart(tuning_df: pd.DataFrame, best_trial: int) -> str:
    ordered = tuning_df.sort_values("trial").copy()
    ordered["best_so_far"] = ordered["val_mae"].cummin()

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(ordered["trial"], ordered["val_mae"], color="#9db4c0", marker="o", linewidth=1.5, label="Trial val_mae")
    ax.plot(ordered["trial"], ordered["best_so_far"], color="#0077B6", linewidth=2.5, label="Best-so-far val_mae")

    best_row = ordered.loc[ordered["trial"] == best_trial].iloc[0]
    ax.scatter(
        [best_row["trial"]],
        [best_row["val_mae"]],
        s=90,
        marker="*",
        color="#EF476F",
        zorder=6,
        label=f"Best trial #{best_trial}",
    )
    ax.set_xlabel("Trial Number")
    ax.set_ylabel("Validation MAE")
    ax.set_title("Tuning Progress")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return fig_to_base64(fig)


def _draw_box_with_jitter(ax: plt.Axes, df: pd.DataFrame, col: str, title: str) -> None:
    grouped = []
    labels = []
    for value, sub in sorted(df.groupby(col), key=lambda item: str(item[0])):
        labels.append(str(value))
        grouped.append(sub["val_mae"].values)

    ax.boxplot(grouped, tick_labels=labels, patch_artist=True, boxprops={"facecolor": "#d9eef7"})
    rng = np.random.default_rng(42)
    for i, vals in enumerate(grouped, start=1):
        jitter = rng.normal(0.0, 0.045, size=len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, alpha=0.65, s=18, color="#0a6e8a")

    ax.set_title(title)
    ax.set_ylabel("Validation MAE")
    ax.grid(axis="y", alpha=0.2)


def build_categorical_effects_chart(tuning_df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    params = [
        ("windowing.seq_len", "seq_len"),
        ("windowing.stride_ratio", "stride_ratio"),
        ("model.hidden_size", "hidden_size"),
        ("model.num_layers", "num_layers"),
        ("training.batch_size", "batch_size"),
        ("model.hour_emb_dim", "hour_emb_dim"),
    ]

    for ax, (col, title) in zip(axes.flatten(), params):
        _draw_box_with_jitter(ax, tuning_df, col, title)
        ax.set_xlabel(col)
    fig.suptitle("Categorical Hyperparameters vs Validation MAE", y=1.02, fontsize=14)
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
        ax.scatter(tuning_df[col], tuning_df["val_mae"], alpha=0.75, s=28, color="#0077B6")
        ax.scatter(
            [best_row[col]],
            [best_row["val_mae"]],
            s=110,
            marker="*",
            color="#EF476F",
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


def build_interaction_heatmap(tuning_df: pd.DataFrame) -> str:
    pivot = tuning_df.pivot_table(
        values="val_mae",
        index="windowing.seq_len",
        columns="model.hidden_size",
        aggfunc="mean",
    )
    fig, ax = plt.subplots(figsize=(6, 4.8))
    heat = ax.imshow(pivot.values, cmap="YlGnBu_r", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([str(c) for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([str(i) for i in pivot.index])
    ax.set_xlabel("model.hidden_size")
    ax.set_ylabel("windowing.seq_len")
    ax.set_title("Mean Validation MAE by seq_len × hidden_size")

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if np.isnan(v):
                text = "N/A"
            else:
                text = f"{v:.2f}"
            ax.text(j, i, text, ha="center", va="center", color="#1b2a34", fontsize=9)

    fig.colorbar(heat, ax=ax, label="Mean val_mae")
    fig.tight_layout()
    return fig_to_base64(fig)


def build_top_trials_rows(tuning_df: pd.DataFrame, top_n: int = 10) -> str:
    cols = [
        "trial",
        "val_mae",
        "val_r2",
        "windowing.seq_len",
        "windowing.stride_ratio",
        "model.hidden_size",
        "model.num_layers",
        "training.batch_size",
        "training.learning_rate",
        "training.weight_decay",
    ]
    ordered = tuning_df.sort_values("val_mae").head(top_n)
    rows = []
    for _, row in ordered.iterrows():
        rows.append(
            "<tr>"
            f"<td>{int(row['trial'])}</td>"
            f"<td>{row['val_mae']:.4f}</td>"
            f"<td>{row['val_r2']:.4f}</td>"
            f"<td>{int(row['windowing.seq_len'])}</td>"
            f"<td>{float(row['windowing.stride_ratio']):.1f}</td>"
            f"<td>{int(row['model.hidden_size'])}</td>"
            f"<td>{int(row['model.num_layers'])}</td>"
            f"<td>{int(row['training.batch_size'])}</td>"
            f"<td>{float(row['training.learning_rate']):.3e}</td>"
            f"<td>{float(row['training.weight_decay']):.3e}</td>"
            "</tr>"
        )
    return "".join(rows), cols


def summarize_parameter_findings(tuning_df: pd.DataFrame) -> list[str]:
    findings: list[str] = []

    def best_group(col: str) -> tuple[Any, float]:
        grouped = tuning_df.groupby(col)["val_mae"].mean().sort_values()
        return grouped.index[0], float(grouped.iloc[0])

    seq_v, seq_mae = best_group("windowing.seq_len")
    layer_v, layer_mae = best_group("model.num_layers")
    hs_v, hs_mae = best_group("model.hidden_size")
    bs_v, bs_mae = best_group("training.batch_size")

    findings.append(f"`windowing.seq_len={seq_v}` has the best mean val_mae ({seq_mae:.3f}) among tested sequence lengths.")
    findings.append(f"`model.num_layers={layer_v}` gives the best mean val_mae ({layer_mae:.3f}) among tested depths.")
    findings.append(f"`model.hidden_size={hs_v}` gives the best mean val_mae ({hs_mae:.3f}) among tested widths.")
    findings.append(f"`training.batch_size={bs_v}` gives the best mean val_mae ({bs_mae:.3f}) among tested batch sizes.")

    top_quartile = tuning_df.sort_values("val_mae").head(max(1, len(tuning_df) // 4))
    top_counts = top_quartile["windowing.seq_len"].value_counts().to_dict()
    findings.append(f"Top-quartile trials are concentrated at sequence lengths: {top_counts}.")
    return findings


def try_load_metrics(path: Path) -> dict[str, dict[str, float]] | None:
    if path.exists():
        return json.loads(read_text(path))
    return None


def build_baseline_comparison_rows(best_metrics: dict[str, dict[str, float]], repo_root: Path) -> str:
    baselines = [
        (
            "lstm_default",
            [
                repo_root / "experiments/lstm_age/default/metrics/final_metrics_eval_only.json",
                repo_root / "experiments/lstm_age/default/metrics/final_metrics.json",
            ],
        ),
        (
            "lstm_scratch_full",
            [
                repo_root / "experiments/lstm_age_finetune_from_gru/compare_lstm_scratch_full/metrics/final_metrics_with_cindex.json",
                repo_root / "experiments/lstm_age_finetune_from_gru/compare_lstm_scratch_full/metrics/final_metrics_fast.json",
            ],
        ),
        (
            "lstm_softstart_full",
            [
                repo_root / "experiments/lstm_age_finetune_from_gru/compare_lstm_softstart_full/metrics/final_metrics_with_cindex.json",
                repo_root / "experiments/lstm_age_finetune_from_gru/compare_lstm_softstart_full/metrics/final_metrics_fast.json",
            ],
        ),
    ]
    rows = []

    best_test = best_metrics["test"]
    for name, candidates in baselines:
        metrics = None
        for candidate in candidates:
            metrics = try_load_metrics(candidate)
            if metrics is not None:
                break
        if metrics is None or "test" not in metrics:
            continue

        test = metrics["test"]
        mae_delta = float(test["mae"] - best_test["mae"])
        mae_delta_pct = 100.0 * mae_delta / float(test["mae"]) if float(test["mae"]) != 0.0 else 0.0
        r2_delta = float(best_test["r2"] - test["r2"])
        c_index_ref = test.get("c_index")
        c_index_delta = None if c_index_ref is None else float(best_test.get("c_index", float("nan")) - c_index_ref)

        rows.append(
            "<tr>"
            f"<td>{name}</td>"
            f"<td>{float(test['mae']):.3f}</td>"
            f"<td>{float(test['r2']):.4f}</td>"
            f"<td>{fmt_num(c_index_ref, 4) if c_index_ref is not None else 'N/A'}</td>"
            f"<td>{mae_delta:.3f} ({fmt_pct(mae_delta_pct)})</td>"
            f"<td>{r2_delta:+.4f}</td>"
            f"<td>{fmt_num(c_index_delta, 4) if c_index_delta is not None else 'N/A'}</td>"
            "</tr>"
        )
    return "".join(rows)


def build_html(
    tuning_dir: Path,
    best_trial: int,
    best_config: dict[str, Any],
    best_metrics: dict[str, dict[str, float]],
    train_df: pd.DataFrame,
    tuning_df: pd.DataFrame,
    state_counts: dict[str, int],
    module_counts: dict[str, int],
    charts: dict[str, str],
    regeneration_note: str,
    baseline_rows: str,
    findings: list[str],
) -> str:
    def embed_img(key: str, alt: str) -> str:
        data = charts.get(key, "")
        if not data:
            return f'<div class="missing">Missing chart: {alt}</div>'
        return f'<img src="data:image/png;base64,{data}" alt="{alt}" />'

    ordered = tuning_df.sort_values("val_mae")
    best_row = ordered.iloc[0]
    second_row = ordered.iloc[1] if len(ordered) > 1 else None

    comp = int(state_counts.get("COMPLETE", len(tuning_df)))
    pruned = int(state_counts.get("PRUNED", 0))
    total_trials = comp + pruned if (comp + pruned) > 0 else len(tuning_df)

    train_m = best_metrics["train"]
    val_m = best_metrics["val"]
    test_m = best_metrics["test"]

    top_rows, _ = build_top_trials_rows(tuning_df, top_n=10)
    param_rows = "".join(
        f"<tr><td>{k}</td><td>{v:,}</td><td>{(100.0 * v / sum(module_counts.values())):.1f}%</td></tr>"
        for k, v in module_counts.items()
    )
    baseline_table = baseline_rows or '<tr><td colspan="7">No baseline run metrics found.</td></tr>'
    findings_html = "".join(f"<li>{item}</li>" for item in findings)

    generated_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    run_name = tuning_dir.name

    seq_len = int(best_config["windowing"]["seq_len"])
    stride_ratio = float(best_config["windowing"]["stride_ratio"])
    hidden_size = int(best_config["model"]["hidden_size"])
    num_layers = int(best_config["model"]["num_layers"])
    dropout = float(best_config["model"]["dropout"])
    batch_size = int(best_config["training"]["batch_size"])
    lr = float(best_config["training"]["learning_rate"])
    wd = float(best_config["training"]["weight_decay"])

    best_gap = ""
    if second_row is not None:
        gap = float(second_row["val_mae"] - best_row["val_mae"])
        best_gap = f"Best-vs-second val_mae gap: {gap:.4f}"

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
      max-width: 1120px;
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
      max-width: 1120px;
      margin: 0 auto;
      padding: 20px 16px 40px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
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
      border-left: 4px solid var(--warn);
    }}
    .row {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 14px;
      align-items: start;
    }}
    .row-single {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 14px;
      align-items: start;
    }}
    .row-3 {{
      display: grid;
      grid-template-columns: 1fr 1fr 1fr;
      gap: 12px;
      align-items: start;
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
      <p>Run folder: <code>{tuning_dir}</code> | Generated: {generated_ts}</p>
    </div>
  </div>

  <div class="container">
    <div class="grid">
      <div class="card"><div class="kpi-number">#{best_trial}</div><div class="kpi-label">Best Trial ID</div></div>
      <div class="card"><div class="kpi-number">{best_row['val_mae']:.4f}</div><div class="kpi-label">Best Trial Val MAE</div></div>
      <div class="card"><div class="kpi-number">{best_row['val_r2']:.4f}</div><div class="kpi-label">Best Trial Val R²</div></div>
      <div class="card"><div class="kpi-number">{test_m['mae']:.3f}</div><div class="kpi-label">Best Model Test MAE</div></div>
      <div class="card"><div class="kpi-number">{test_m['r2']:.4f}</div><div class="kpi-label">Best Model Test R²</div></div>
      <div class="card"><div class="kpi-number">{test_m.get('c_index', float('nan')):.4f}</div><div class="kpi-label">Best Model Test C-index</div></div>
      <div class="card"><div class="kpi-number">{comp}/{total_trials}</div><div class="kpi-label">Complete Trials</div></div>
      <div class="card"><div class="kpi-number">{pruned}</div><div class="kpi-label">Pruned Trials</div></div>
    </div>

    <div class="section">
      <h2>1. What Was Tuned</h2>
      <table>
        <tr><th>Item</th><th>Value</th></tr>
        <tr><td>Report ID</td><td><code>{REPORT_ID}</code></td></tr>
        <tr><td>Tuning directory</td><td><code>{tuning_dir}</code></td></tr>
        <tr><td>Best trial</td><td>trial #{best_trial}</td></tr>
        <tr><td>Total / complete / pruned</td><td>{total_trials} / {comp} / {pruned}</td></tr>
        <tr><td>Best-vs-second gap</td><td>{best_gap or "N/A"}</td></tr>
        <tr><td>Best trial config snapshot</td><td><code>seq_len={seq_len}, stride={stride_ratio}, hidden={hidden_size}, layers={num_layers}, dropout={dropout:.3f}, batch={batch_size}, lr={lr:.3e}, wd={wd:.3e}</code></td></tr>
      </table>
      <div class="note">{regeneration_note}</div>
    </div>

    <div class="section">
      <h2>2. Best Trial Training + Evaluation (metrics and plots)</h2>
      <div class="row-single">
        <div>{embed_img("best_training_dynamics", "Best-trial training dynamics")}</div>
      </div>
      <div class="row-single">
        <div>{embed_img("best_metric_bars", "Best-trial split metrics")}</div>
      </div>
      <table>
        <tr><th>Split</th><th>MAE</th><th>RMSE</th><th>R²</th><th>C-index</th><th>Median AE</th></tr>
        <tr><td>Train</td><td>{train_m['mae']:.3f}</td><td>{train_m['rmse']:.3f}</td><td>{train_m['r2']:.4f}</td><td>{train_m.get('c_index', float('nan')):.4f}</td><td>{train_m['median_ae']:.3f}</td></tr>
        <tr><td>Validation</td><td>{val_m['mae']:.3f}</td><td>{val_m['rmse']:.3f}</td><td>{val_m['r2']:.4f}</td><td>{val_m.get('c_index', float('nan')):.4f}</td><td>{val_m['median_ae']:.3f}</td></tr>
        <tr><td>Test</td><td>{test_m['mae']:.3f}</td><td>{test_m['rmse']:.3f}</td><td>{test_m['r2']:.4f}</td><td>{test_m.get('c_index', float('nan')):.4f}</td><td>{test_m['median_ae']:.3f}</td></tr>
      </table>
      <div class="note">
        <strong>How to read this table:</strong>
        <ul>
          <li><code>Split</code>: <strong>Train</strong> is optimization fit, <strong>Validation</strong> is model selection during training, <strong>Test</strong> is final hold-out estimate.</li>
          <li><code>MAE</code>: mean absolute error in years (lower is better).</li>
          <li><code>RMSE</code>: root mean squared error in years; penalizes large errors more than MAE (lower is better).</li>
          <li><code>R²</code>: explained variance ratio (higher is better, 1.0 is perfect, 0.0 is baseline-like).</li>
          <li><code>C-index</code>: ranking accuracy between sample pairs (higher is better, 0.5 is random, 1.0 is perfect ranking).</li>
          <li><code>Median AE</code>: median absolute error in years; robust to outliers (lower is better).</li>
        </ul>
      </div>
      <div class="row-3">
        <div>{embed_img("scatter_train", "Train scatter")}</div>
        <div>{embed_img("scatter_val", "Validation scatter")}</div>
        <div>{embed_img("scatter_test", "Test scatter")}</div>
      </div>
      <div class="row">
        <div>{embed_img("residuals_test", "Test residuals")}</div>
      </div>
      <div class="row-single">
        <div>{embed_img("error_distribution_test", "Test error distribution")}</div>
      </div>
    </div>

    <div class="section">
      <h2>3. Parameter Search vs Validation Metrics</h2>
      <div class="row">
        <div>{embed_img("tuning_progress", "Tuning progress")}</div>
        <div>{embed_img("optuna_importance", "Optuna parameter importance")}</div>
      </div>
      <div class="row">
        <div>{embed_img("categorical_effects", "Categorical parameter effects")}</div>
        <div>{embed_img("continuous_effects", "Continuous parameter effects")}</div>
      </div>
      <div>{embed_img("interaction_heatmap", "Interaction heatmap")}</div>
      <h3>Top 10 Trials (by val_mae)</h3>
      <table>
        <tr>
          <th>Trial</th><th>val_mae</th><th>val_r2</th><th>seq_len</th><th>stride</th>
          <th>hidden</th><th>layers</th><th>batch</th><th>lr</th><th>weight_decay</th>
        </tr>
        {top_rows}
      </table>
      <h3>Data-driven Findings</h3>
      <ul>
        {findings_html}
      </ul>
    </div>

    <div class="section">
      <h2>4. Best Model Architecture Snapshot</h2>
      <div class="row">
        <div>{embed_img("param_breakdown", "Best-trial parameter breakdown")}</div>
        <div>
          <table>
            <tr><th>Module</th><th>Params</th><th>Share</th></tr>
            {param_rows}
            <tr><th>Total</th><th>{sum(module_counts.values()):,}</th><th>100%</th></tr>
          </table>
          <p><strong>Model:</strong> <code>hidden_size={hidden_size}</code>, <code>num_layers={num_layers}</code>, <code>dropout={dropout:.3f}</code></p>
        </div>
      </div>
    </div>

    <div class="section">
      <h2>5. Comparison to Earlier Baselines</h2>
      <table>
        <tr><th>Baseline</th><th>Test MAE</th><th>Test R²</th><th>Test C-index</th><th>MAE Improvement</th><th>R² Delta</th><th>C-index Delta</th></tr>
        {baseline_table}
      </table>
      <div class="note">
        Positive MAE improvement means the tuned best model has lower error than the baseline.
      </div>
    </div>

    <div class="section">
      <h2>6. Reproducibility</h2>
      <p>Best config file: <code>{tuning_dir / "best_config.yaml"}</code></p>
      <p>Best trial config file: <code>{tuning_dir / f"trial_{best_trial}" / "config.yaml"}</code></p>
      <p>Best trial eval metrics file: <code>{tuning_dir / f"trial_{best_trial}" / "metrics" / "final_metrics_eval_only.json"}</code></p>
      <p>Command to rerun best config:</p>
      <p><code>python scripts/experiments/training/run_experiment.py --config {tuning_dir / "best_config.yaml"} --run-name best_from_tuning_retrain</code></p>
    </div>

    <div class="footer">
      {REPORT_ID} | {run_name} | Generated from tuning artifacts
    </div>
  </div>
</body>
</html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate one-off HTML notes for LSTM tuning best trial.")
    parser.add_argument("--tuning-dir", type=str, default=DEFAULT_TUNING_DIR, help="Path to tuning directory.")
    parser.add_argument("--output", type=str, default=None, help="Output HTML path.")
    parser.add_argument(
        "--no-regenerate",
        action="store_true",
        help="Use cached best-trial metrics/plots only; skip expensive regeneration.",
    )
    parser.add_argument(
        "--plot-limit-batches",
        type=int,
        default=None,
        help="Limit batches per split when regenerating plots (faster, sampled charts).",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    tuning_dir = (repo_root / args.tuning_dir).resolve()
    if not tuning_dir.exists():
        raise FileNotFoundError(f"Tuning dir does not exist: {tuning_dir}")

    summary_path = tuning_dir / "tuning_summary.json"
    tuning_df = load_tuning_summary(summary_path)
    best_trial = best_trial_from_summary(tuning_df)
    trial_dir = tuning_dir / f"trial_{best_trial}"

    trial_config = load_yaml(trial_dir / "config.yaml")
    best_config = load_yaml(tuning_dir / "best_config.yaml")
    train_df = parse_training_log(trial_dir / "metrics" / "training_log.csv")

    best_metrics, did_regenerate = ensure_best_trial_eval_and_plots(
        trial_dir,
        trial_config,
        train_df,
        regenerate_missing=not args.no_regenerate,
        plot_limit_batches=args.plot_limit_batches,
    )
    if did_regenerate:
        if args.plot_limit_batches is not None:
            regen_note = (
                "Best-trial plots were regenerated from checkpoint using a sampled prediction pass "
                f"(first {args.plot_limit_batches} batches per split)."
            )
        else:
            regen_note = "Best-trial eval metrics and plots were regenerated from checkpoint during report build."
    elif args.no_regenerate:
        regen_note = "Cached mode enabled (--no-regenerate): report used existing metrics and any missing plots are shown as placeholders."
    else:
        regen_note = "Best-trial eval metrics and plots already existed; report used cached artifacts."

    states = load_optuna_trial_states(tuning_dir, str(best_config["tuning"]["study_name"]))
    model = build_model_from_config(best_config)
    module_counts = module_param_breakdown(model)
    best_epoch = int(train_df.loc[train_df["val_mae"].idxmin(), "epoch"])

    charts = {
        "best_training_dynamics": build_training_dynamics_chart(train_df, best_epoch=best_epoch),
        "best_metric_bars": build_metric_bar_chart(best_metrics),
        "param_breakdown": build_param_breakdown_chart(module_counts),
        "tuning_progress": build_tuning_progress_chart(tuning_df, best_trial=best_trial),
        "categorical_effects": build_categorical_effects_chart(tuning_df),
        "continuous_effects": build_continuous_effects_chart(tuning_df, best_trial=best_trial),
        "interaction_heatmap": build_interaction_heatmap(tuning_df),
        "optuna_importance": img_file_to_base64(tuning_dir / "plots" / "param_importance.png"),
        "scatter_train": img_file_to_base64(trial_dir / "plots" / "scatter_train.png"),
        "scatter_val": img_file_to_base64(trial_dir / "plots" / "scatter_val.png"),
        "scatter_test": img_file_to_base64(trial_dir / "plots" / "scatter_test.png"),
        "residuals_test": img_file_to_base64(trial_dir / "plots" / "residuals_test.png"),
        "error_distribution_test": img_file_to_base64(trial_dir / "plots" / "error_distribution_test.png"),
    }

    baseline_rows = build_baseline_comparison_rows(best_metrics, repo_root)
    findings = summarize_parameter_findings(tuning_df)
    html = build_html(
        tuning_dir=tuning_dir,
        best_trial=best_trial,
        best_config=best_config,
        best_metrics=best_metrics,
        train_df=train_df,
        tuning_df=tuning_df,
        state_counts=states,
        module_counts=module_counts,
        charts=charts,
        regeneration_note=regen_note,
        baseline_rows=baseline_rows,
        findings=findings,
    )

    output_path = Path(args.output).resolve() if args.output else tuning_dir / "reports" / DEFAULT_OUTPUT_FILENAME
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")

    print(f"Best trial: {best_trial}")
    print(f"Report generated: {output_path}")
    print(f"File size: {output_path.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
