"""Generate a self-contained HTML report for a single GRU covariates run.

Usage:
    python scripts/reports/experiments/gru_covariates_run_report.py \
        --run-dir experiments/gru_covariates/core_v1/level1_residual_fusion_warmstart/seed42_202603220031
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import yaml
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from src.models.gru_covariate_age import MaskedGRUCovariateRegressor

REPORT_ID = "gru_covariates_single_run_v1"
REPORT_TITLE = "ChronoSense GRU Covariates Single-Run Experiment Notes"
DEFAULT_OUTPUT_FILENAME = "gru_covariates_run_experiment_notes.html"


@dataclass
class StageEvent:
    epoch: int
    label: str
    frozen: list[str]
    frozen_tensors: int | None = None
    trainable_tensors: int | None = None
    trainable_params: int | None = None


@dataclass
class WarmstartSummary:
    checkpoint_path: str | None = None
    loaded_tensor_count: int | None = None
    source_tensor_count: int | None = None
    target_tensor_count: int | None = None
    untouched_target_count: int | None = None
    loaded_param_count: int | None = None
    skipped_missing_count: int | None = None
    skipped_shape_count: int | None = None


@dataclass
class RunMeta:
    device: str | None = None
    merged_rows: int | None = None
    merged_participants: int | None = None
    split_mode: str | None = None
    split_train_ids: int | None = None
    split_val_ids: int | None = None
    split_test_ids: int | None = None
    train_windows: int | None = None
    val_windows: int | None = None
    test_windows: int | None = None
    train_batches: int | None = None
    val_batches: int | None = None
    test_batches: int | None = None
    norm_mean: float | None = None
    norm_std: float | None = None
    norm_valid_points: int | None = None
    started_at: datetime | None = None
    ended_at: datetime | None = None
    early_stop_epoch: int | None = None
    restored_best_epoch: int | None = None
    restored_best_val_mae: float | None = None
    restored_best_val_r2: float | None = None
    training_complete: dict[str, Any] = field(default_factory=dict)
    warmstart: WarmstartSummary = field(default_factory=WarmstartSummary)
    stage_events: list[StageEvent] = field(default_factory=list)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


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


def fmt_num(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)):
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return "N/A"
        if abs(v) >= 1000:
            return f"{v:,.0f}"
        return f"{v:.{digits}f}"
    return str(v)


def fmt_int(v: int | None) -> str:
    return f"{v:,}" if isinstance(v, int) else "N/A"


def fmt_duration(started_at: datetime | None, ended_at: datetime | None) -> str:
    if started_at is None or ended_at is None:
        return "N/A"
    delta = ended_at - started_at
    seconds = int(delta.total_seconds())
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h}h {m}m {s}s"


def fmt_share(value: int, total: int) -> str:
    if total <= 0:
        return "N/A"
    share = 100.0 * value / total
    if value > 0 and share < 0.1:
        return "&lt;0.1%"
    return f"{share:.1f}%"


def safe_get(d: dict[str, Any], *keys: str, default: Any = "N/A") -> Any:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def parse_run_log(log_path: Path) -> RunMeta:
    meta = RunMeta()
    if not log_path.exists():
        return meta

    time_re = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d{3}")
    device_re = re.compile(r"Device: ([a-zA-Z0-9_:-]+)")
    loaded_re = re.compile(r"Loaded ([\d,]+) rows, ([\d,]+) participants after merge")
    split_re = re.compile(
        r"Using ([a-zA-Z_]+).*train=(\d+), val=(\d+), test=(\d+)"
    )
    split_windows_re = re.compile(r"(train|val|test): (\d+) windows, (\d+) batches")
    norm_re = re.compile(r"mean=([0-9.\-eE]+) std=([0-9.\-eE]+) valid_points=(\d+)")
    warmstart_re = re.compile(
        r"Initialized model from (.+?) \| loaded tensors=(\d+)/(\d+) source, "
        r"target_tensors=(\d+), untouched_target=(\d+) \| loaded params=(\d+) \| "
        r"skipped missing=(\d+) \| skipped shape=(\d+)"
    )
    stage_re = re.compile(
        r"Applied freeze stage at epoch (\d+) \| label=([a-zA-Z0-9_]+) \| frozen=(.+?) "
        r"\| frozen_tensors=(\d+) \| trainable_tensors=(\d+) \| trainable_params=([\d,]+)"
    )
    early_stop_re = re.compile(r"Early stopping at epoch (\d+)")
    restore_re = re.compile(r"Restored best checkpoint \(epoch (\d+), val_mae=([0-9.\-eE]+), val_r2=([0-9.\-eE]+)\)")
    training_complete_re = re.compile(r"Training complete: (\{.+\})")

    last_timestamp: datetime | None = None
    for raw_line in read_text(log_path).splitlines():
        line = raw_line.strip()
        if not line:
            continue

        t_match = time_re.match(line)
        if t_match:
            ts = datetime.strptime(t_match.group(1), "%Y-%m-%d %H:%M:%S")
            if meta.started_at is None:
                meta.started_at = ts
            last_timestamp = ts

        if (m := device_re.search(line)) is not None:
            meta.device = m.group(1)

        if (m := loaded_re.search(line)) is not None:
            meta.merged_rows = int(m.group(1).replace(",", ""))
            meta.merged_participants = int(m.group(2).replace(",", ""))

        if (m := split_re.search(line)) is not None:
            meta.split_mode = m.group(1)
            meta.split_train_ids = int(m.group(2))
            meta.split_val_ids = int(m.group(3))
            meta.split_test_ids = int(m.group(4))

        if (m := split_windows_re.search(line)) is not None:
            split_name, windows, batches = m.groups()
            windows_i = int(windows)
            batches_i = int(batches)
            if split_name == "train":
                meta.train_windows = windows_i
                meta.train_batches = batches_i
            elif split_name == "val":
                meta.val_windows = windows_i
                meta.val_batches = batches_i
            elif split_name == "test":
                meta.test_windows = windows_i
                meta.test_batches = batches_i

        if (m := norm_re.search(line)) is not None:
            meta.norm_mean = float(m.group(1))
            meta.norm_std = float(m.group(2))
            meta.norm_valid_points = int(m.group(3))

        if (m := warmstart_re.search(line)) is not None:
            meta.warmstart = WarmstartSummary(
                checkpoint_path=m.group(1),
                loaded_tensor_count=int(m.group(2)),
                source_tensor_count=int(m.group(3)),
                target_tensor_count=int(m.group(4)),
                untouched_target_count=int(m.group(5)),
                loaded_param_count=int(m.group(6)),
                skipped_missing_count=int(m.group(7)),
                skipped_shape_count=int(m.group(8)),
            )

        if (m := stage_re.search(line)) is not None:
            frozen_raw = m.group(3).strip()
            frozen = [] if frozen_raw == "[]" else [item.strip().strip("'") for item in frozen_raw.strip("[]").split(",")]
            meta.stage_events.append(
                StageEvent(
                    epoch=int(m.group(1)),
                    label=m.group(2),
                    frozen=frozen,
                    frozen_tensors=int(m.group(4)),
                    trainable_tensors=int(m.group(5)),
                    trainable_params=int(m.group(6).replace(",", "")),
                )
            )

        if (m := early_stop_re.search(line)) is not None:
            meta.early_stop_epoch = int(m.group(1))

        if (m := restore_re.search(line)) is not None:
            meta.restored_best_epoch = int(m.group(1))
            meta.restored_best_val_mae = float(m.group(2))
            meta.restored_best_val_r2 = float(m.group(3))

        if (m := training_complete_re.search(line)) is not None:
            meta.training_complete = json.loads(m.group(1).replace("'", '"'))

    meta.ended_at = last_timestamp
    return meta


def parse_training_log(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing training log: {csv_path}")
    df = pd.read_csv(csv_path)
    expected = {
        "epoch",
        "train_loss",
        "train_mae",
        "val_loss",
        "val_mae",
        "val_r2",
        "lr_min",
        "lr_max",
        "freeze_stage",
        "trainable_param_count",
    }
    missing = expected.difference(df.columns)
    if missing:
        raise ValueError(f"training_log.csv missing columns: {sorted(missing)}")
    return df


def load_artifacts(run_dir: Path) -> tuple[dict[str, Any], dict[str, dict[str, float]], pd.DataFrame, RunMeta, dict[str, Any]]:
    config_path = run_dir / "config.yaml"
    metrics_path = run_dir / "metrics" / "final_metrics.json"
    train_csv_path = run_dir / "metrics" / "training_log.csv"
    run_log_path = run_dir / "train.log"
    covariate_artifact_path = run_dir / "artifacts" / "static_covariates.yaml"

    if not config_path.exists():
        raise FileNotFoundError(f"Missing config: {config_path}")
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing metrics: {metrics_path}")
    if not train_csv_path.exists():
        raise FileNotFoundError(f"Missing training log CSV: {train_csv_path}")

    config = yaml.safe_load(read_text(config_path))
    metrics: dict[str, dict[str, float]] = json.loads(read_text(metrics_path))
    train_df = parse_training_log(train_csv_path)
    meta = parse_run_log(run_log_path)
    covariates = yaml.safe_load(read_text(covariate_artifact_path)) if covariate_artifact_path.exists() else {}
    return config, metrics, train_df, meta, covariates


def build_model_from_config(config: dict[str, Any]) -> MaskedGRUCovariateRegressor:
    model_cfg = config["model"]
    return MaskedGRUCovariateRegressor(
        hidden_size=int(model_cfg["hidden_size"]),
        num_layers=int(model_cfg["num_layers"]),
        dropout=float(model_cfg["dropout"]),
        hour_emb_dim=int(model_cfg["hour_emb_dim"]),
        day_emb_dim=int(model_cfg["day_emb_dim"]),
        num_numeric_features=int(model_cfg["num_numeric_features"]),
        categorical_cardinalities=list(model_cfg.get("categorical_cardinalities", [])),
        categorical_embedding_dim=int(model_cfg["categorical_embedding_dim"]),
        covariate_hidden_dim=int(model_cfg["covariate_hidden_dim"]),
        covariate_output_dim=int(model_cfg["covariate_output_dim"]),
        fusion_hidden_dim=int(model_cfg["fusion_hidden_dim"]),
        fusion_dropout=float(model_cfg["fusion_dropout"]),
        prediction_mode=str(model_cfg["prediction_mode"]),
        zero_init_residual=bool(model_cfg["zero_init_residual"]),
    )


def module_param_breakdown(model: MaskedGRUCovariateRegressor) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for name, param in model.named_parameters():
        if name.startswith("hour_embedding"):
            counts["Wearable hour embedding"] += param.numel()
        elif name.startswith("day_embedding"):
            counts["Wearable day embedding"] += param.numel()
        elif name.startswith("recurrent"):
            counts["Wearable GRU stack"] += param.numel()
        elif name.startswith("head"):
            counts["Base age head"] += param.numel()
        elif name.startswith("categorical_embeddings"):
            counts["Categorical embeddings"] += param.numel()
        elif name.startswith("covariate_encoder"):
            counts["Covariate encoder"] += param.numel()
        elif name.startswith("fusion_mlp"):
            counts["Fusion head"] += param.numel()
        else:
            counts["Other"] += param.numel()
    return dict(counts)


def stage_ranges(df: pd.DataFrame) -> list[dict[str, Any]]:
    ranges: list[dict[str, Any]] = []
    for stage, group in df.groupby("freeze_stage", sort=False):
        best_row = group.loc[group["val_mae"].idxmin()]
        ranges.append(
            {
                "label": stage,
                "start_epoch": int(group["epoch"].min()),
                "end_epoch": int(group["epoch"].max()),
                "best_val_mae": float(best_row["val_mae"]),
                "best_val_r2": float(best_row["val_r2"]),
                "trainable_param_count": int(group["trainable_param_count"].iloc[0]),
            }
        )
    return ranges


def build_stage_aware_training_chart(df: pd.DataFrame, best_epoch: int) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.6))
    ax1, ax2, ax3, ax4 = axes.flatten()

    stage_order = list(df["freeze_stage"].drop_duplicates())
    stage_colors = {
        stage: color
        for stage, color in zip(stage_order, ["#d9eef7", "#fff1d6", "#dff3e4", "#efe7fb"], strict=False)
    }

    stage_bounds: list[tuple[int, int, str]] = []
    for stage, group in df.groupby("freeze_stage", sort=False):
        start = int(group["epoch"].min())
        end = int(group["epoch"].max())
        stage_bounds.append((start, end, stage))

    for ax in axes.flatten():
        for start, end, stage in stage_bounds:
            ax.axvspan(start - 0.5, end + 0.5, color=stage_colors.get(stage, "#edf2f4"), alpha=0.35)
        for start, _, _ in stage_bounds[1:]:
            ax.axvline(start, color="#adb5bd", linestyle=":", linewidth=1.0)
        ax.axvline(best_epoch, color="#ef476f", linestyle="--", linewidth=1.3)

    ax1.plot(df["epoch"], df["train_loss"], color="#0077B6", label="Train loss", linewidth=2)
    ax1.plot(df["epoch"], df["val_loss"], color="#FB8500", label="Val loss", linewidth=2)
    ax1.set_title("Loss Curves")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("MSE")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8)

    ax2.plot(df["epoch"], df["train_mae"], color="#2A9D8F", label="Train MAE", linewidth=2)
    ax2.plot(df["epoch"], df["val_mae"], color="#FB8500", label="Val MAE", linewidth=2)
    ax2.set_title("MAE by Epoch")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("MAE (years)")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8)

    ax3.plot(df["epoch"], df["val_r2"], color="#3A86FF", linewidth=2)
    ax3.set_title("Validation R²")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("R²")
    ax3.grid(alpha=0.25)
    r2_min = float(df["val_r2"].min())
    r2_max = float(df["val_r2"].max())
    r2_pad = max(0.01, (r2_max - r2_min) * 0.2)
    ax3.set_ylim(max(-1.0, r2_min - r2_pad), min(1.0, r2_max + r2_pad))

    ax4.plot(df["epoch"], df["lr_min"], color="#6A4C93", linewidth=2, label="LR min")
    ax4.plot(df["epoch"], df["lr_max"], color="#9d4edd", linewidth=2, label="LR max")
    ax4.set_title("Learning Rate Bands")
    ax4.set_xlabel("Epoch")
    ax4.set_ylabel("LR")
    ax4.grid(alpha=0.25)
    ax4.legend(fontsize=8)
    ax4.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))

    y0, y1 = ax1.get_ylim()
    y_label = y1 - 0.06 * (y1 - y0)
    for start, end, stage in stage_bounds:
        ax1.text(
            (start + end) / 2.0,
            y_label,
            f"{stage}\n({start}-{end})",
            ha="center",
            va="top",
            fontsize=8,
            color="#355070",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.72, "edgecolor": "none"},
        )

    phase_handles = [
        Patch(facecolor=stage_colors.get(stage, "#edf2f4"), edgecolor="none", alpha=0.55, label=f"{stage} ({start}-{end})")
        for start, end, stage in stage_bounds
    ]
    phase_handles.append(Line2D([0], [0], color="#ef476f", linestyle="--", linewidth=1.3, label=f"Best epoch {best_epoch}"))
    fig.legend(handles=phase_handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=8)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig_to_base64(fig)


def build_split_metric_chart(metrics: dict[str, dict[str, float]]) -> str:
    splits = ["train", "val", "test"]
    x = range(len(splits))
    colors = ["#0077B6", "#FB8500", "#2A9D8F"]

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.0))
    values = [
        ("mae", "MAE (lower is better)", "Years"),
        ("rmse", "RMSE (lower is better)", "Years"),
        ("r2", "R² (higher is better)", "R²"),
        ("c_index", "C-index (higher is better)", "C-index"),
    ]

    for ax, (metric_key, title, ylabel) in zip(axes.flatten(), values, strict=False):
        vals = [metrics[split][metric_key] for split in splits]
        ax.bar(splits, vals, color=colors)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        for idx, val in enumerate(vals):
            ax.text(idx, val, f"{val:.3f}" if metric_key != "r2" else f"{val:.4f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    return fig_to_base64(fig)


def build_param_breakdown_chart(counts: dict[str, int]) -> str:
    labels = list(counts.keys())
    values = list(counts.values())
    colors = ["#0077B6", "#2A9D8F", "#FB8500", "#6A4C93", "#8338EC", "#3A86FF", "#ADB5BD"][: len(values)]

    fig, ax = plt.subplots(figsize=(6.0, 4.8))
    ax.pie(
        values,
        labels=labels,
        autopct=lambda p: "<0.1%" if p > 0 and p < 0.1 else f"{p:.1f}%",
        startangle=120,
        colors=colors,
        wedgeprops={"linewidth": 1, "edgecolor": "white"},
    )
    ax.set_title("Parameter Allocation by Module")
    fig.tight_layout()
    return fig_to_base64(fig)


def build_html(
    *,
    run_dir: Path,
    config: dict[str, Any],
    metrics: dict[str, dict[str, float]],
    train_df: pd.DataFrame,
    meta: RunMeta,
    covariates: dict[str, Any],
    module_counts: dict[str, int],
    charts: dict[str, str],
) -> str:
    best_idx = int(train_df["val_mae"].idxmin())
    best_epoch = int(train_df.loc[best_idx, "epoch"])
    best_row = train_df.loc[best_idx]
    first_row = train_df.iloc[0]
    last_row = train_df.iloc[-1]
    total_epochs = int(train_df["epoch"].max())
    total_params = sum(module_counts.values())
    stage_rows = stage_ranges(train_df)

    val_train_gap = float(metrics["val"]["mae"] - metrics["train"]["mae"])
    test_val_gap = float(metrics["test"]["mae"] - metrics["val"]["mae"])
    val_train_r2_gap = float(metrics["train"]["r2"] - metrics["val"]["r2"])
    test_val_c_gap = float(metrics["test"]["c_index"] - metrics["val"]["c_index"])
    mae_gain_first_to_best = float(first_row["val_mae"] - best_row["val_mae"])
    mae_gain_pct = 100.0 * mae_gain_first_to_best / float(first_row["val_mae"])

    output_generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    run_name = run_dir.name
    selected_levels = covariates.get("selected_feature_levels", [])
    numeric_cols = covariates.get("numeric_columns", [])
    categorical_cols = covariates.get("categorical_columns", [])
    cardinalities = covariates.get("categorical_cardinalities", [])

    def embed_img(key: str, alt: str) -> str:
        data = charts.get(key, "")
        if not data:
            return f'<div class="missing">Missing chart: {alt}</div>'
        return f'<img src="data:image/png;base64,{data}" alt="{alt}" />'

    param_rows = "".join(
        f"<tr><td>{label}</td><td>{value:,}</td><td>{fmt_share(value, total_params)}</td></tr>"
        for label, value in module_counts.items()
    )

    stage_table_rows = "".join(
        "<tr>"
        f"<td><code>{row['label']}</code></td>"
        f"<td>{row['start_epoch']}–{row['end_epoch']}</td>"
        f"<td>{row['trainable_param_count']:,}</td>"
        f"<td>{row['best_val_mae']:.3f}</td>"
        f"<td>{row['best_val_r2']:.4f}</td>"
        "</tr>"
        for row in stage_rows
    )

    metrics_rows = "".join(
        "<tr>"
        f"<td>{split.title()}</td>"
        f"<td>{metrics[split]['mae']:.3f}</td>"
        f"<td>{metrics[split]['rmse']:.3f}</td>"
        f"<td>{metrics[split]['r2']:.4f}</td>"
        f"<td>{metrics[split]['c_index']:.4f}</td>"
        f"<td>{metrics[split]['median_ae']:.3f}</td>"
        "</tr>"
        for split in ("train", "val", "test")
    )

    freeze_schedule = safe_get(config, "training", "freeze_schedule", default=[])
    freeze_rows = ""
    if isinstance(freeze_schedule, list):
        freeze_rows = "".join(
            "<tr>"
            f"<td>{item.get('start_epoch', 'N/A')}</td>"
            f"<td><code>{item.get('label', 'N/A')}</code></td>"
            f"<td><code>{', '.join(item.get('freeze_module_prefixes', [])) or 'none'}</code></td>"
            "</tr>"
            for item in freeze_schedule
        )

    param_group_rows = ""
    parameter_groups = safe_get(config, "training", "parameter_groups", default=[])
    if isinstance(parameter_groups, list):
        param_group_rows = "".join(
            "<tr>"
            f"<td><code>{item.get('name', 'N/A')}</code></td>"
            f"<td>{item.get('lr_scale', 'N/A')}</td>"
            f"<td><code>{', '.join(item.get('module_prefixes', []))}</code></td>"
            "</tr>"
            for item in parameter_groups
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{REPORT_TITLE} — {run_name}</title>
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
      font-size: 1.55rem;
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
      overflow-wrap: anywhere;
      word-break: break-word;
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
      white-space: normal;
      overflow-wrap: anywhere;
      word-break: break-word;
      max-width: 100%;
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
      <p>Run: <strong>{run_name}</strong> | Generated: {output_generated_at}</p>
      <p>Scope: level-1 static covariates + residual fusion + warm-start from GRU trial_15</p>
    </div>
  </div>

  <div class="container">
    <div class="grid">
      <div class="card"><div class="kpi-number">{best_row['val_mae']:.3f}</div><div class="kpi-label">Best Val MAE</div></div>
      <div class="card"><div class="kpi-number">{metrics['test']['mae']:.3f}</div><div class="kpi-label">Test MAE</div></div>
      <div class="card"><div class="kpi-number">{metrics['test']['r2']:.4f}</div><div class="kpi-label">Test R²</div></div>
      <div class="card"><div class="kpi-number">{metrics['test']['c_index']:.4f}</div><div class="kpi-label">Test C-index</div></div>
      <div class="card"><div class="kpi-number">{total_epochs}</div><div class="kpi-label">Epochs Trained</div></div>
      <div class="card"><div class="kpi-number">{best_epoch}</div><div class="kpi-label">Best Epoch</div></div>
      <div class="card"><div class="kpi-number">{total_params:,}</div><div class="kpi-label">Trainable Parameters</div></div>
      <div class="card"><div class="kpi-number">{fmt_duration(meta.started_at, meta.ended_at)}</div><div class="kpi-label">Wall-Clock Runtime</div></div>
    </div>

    <div class="section">
      <h2>1. Run Context</h2>
      <table>
        <tr><th>Item</th><th>Value</th></tr>
        <tr><td>Report ID</td><td><code>{REPORT_ID}</code></td></tr>
        <tr><td>Run folder</td><td><code>{run_dir}</code></td></tr>
        <tr><td>Experiment name</td><td><code>{safe_get(config, 'experiment', 'name')}</code></td></tr>
        <tr><td>Device</td><td>{meta.device or safe_get(config, 'device')}</td></tr>
        <tr><td>Started / ended</td><td>{meta.started_at or 'N/A'} / {meta.ended_at or 'N/A'}</td></tr>
        <tr><td>Early stopping</td><td>{meta.early_stop_epoch if meta.early_stop_epoch is not None else 'N/A'}</td></tr>
        <tr><td>Restored checkpoint epoch</td><td>{meta.restored_best_epoch if meta.restored_best_epoch is not None else 'N/A'}</td></tr>
        <tr><td>Merged rows / participants</td><td>{fmt_int(meta.merged_rows)} rows / {fmt_int(meta.merged_participants)} participants</td></tr>
        <tr><td>Split mode</td><td>{meta.split_mode or 'N/A'}</td></tr>
        <tr><td>ID split (train / val / test)</td><td>{fmt_int(meta.split_train_ids)} / {fmt_int(meta.split_val_ids)} / {fmt_int(meta.split_test_ids)}</td></tr>
        <tr><td>Window count (train / val / test)</td><td>{fmt_int(meta.train_windows)} / {fmt_int(meta.val_windows)} / {fmt_int(meta.test_windows)}</td></tr>
        <tr><td>Batch count (train / val / test)</td><td>{fmt_int(meta.train_batches)} / {fmt_int(meta.val_batches)} / {fmt_int(meta.test_batches)}</td></tr>
        <tr><td>Intensity normalization</td><td>mean={fmt_num(meta.norm_mean, 4)}, std={fmt_num(meta.norm_std, 4)}, valid_points={fmt_int(meta.norm_valid_points)}</td></tr>
      </table>
      <div class="note">
        This is a formal single-run report, not a tuning sweep summary. Final metrics come from participant-level aggregation on train / validation / test after restoring the best checkpoint.
      </div>
    </div>

    <div class="section">
      <h2>2. Warm-Start and Covariate Setup</h2>
      <div class="row">
        <div>
          <table>
            <tr><th>Warm-start item</th><th>Value</th></tr>
            <tr><td>Checkpoint source</td><td><code>{meta.warmstart.checkpoint_path or safe_get(config, 'experiment', 'init_checkpoint')}</code></td></tr>
            <tr><td>Loaded tensors</td><td>{fmt_int(meta.warmstart.loaded_tensor_count)} / {fmt_int(meta.warmstart.source_tensor_count)} source tensors</td></tr>
            <tr><td>Target tensors / untouched target</td><td>{fmt_int(meta.warmstart.target_tensor_count)} / {fmt_int(meta.warmstart.untouched_target_count)}</td></tr>
            <tr><td>Loaded params</td><td>{fmt_int(meta.warmstart.loaded_param_count)}</td></tr>
            <tr><td>Skipped missing / shape mismatch</td><td>{fmt_int(meta.warmstart.skipped_missing_count)} / {fmt_int(meta.warmstart.skipped_shape_count)}</td></tr>
            <tr><td>Prediction mode</td><td><code>{safe_get(config, 'model', 'prediction_mode')}</code></td></tr>
            <tr><td>Zero-init residual head</td><td>{safe_get(config, 'model', 'zero_init_residual')}</td></tr>
          </table>
        </div>
        <div>
          <table>
            <tr><th>Covariate item</th><th>Value</th></tr>
            <tr><td>Selected levels</td><td>{selected_levels}</td></tr>
            <tr><td>Source parquet</td><td><code>{covariates.get('source_parquet', 'N/A')}</code></td></tr>
            <tr><td>Metadata path</td><td><code>{covariates.get('source_metadata_path', 'N/A')}</code></td></tr>
            <tr><td>Numeric columns</td><td><code>{', '.join(numeric_cols) or 'none'}</code></td></tr>
            <tr><td>Categorical columns</td><td><code>{', '.join(categorical_cols) or 'none'}</code></td></tr>
            <tr><td>Numeric / categorical dims</td><td>{covariates.get('feature_dims', {}).get('static_num', 'N/A')} / {covariates.get('feature_dims', {}).get('static_cat', 'N/A')}</td></tr>
            <tr><td>Categorical cardinalities</td><td>{cardinalities}</td></tr>
            <tr><td>Covariate coverage (train / val / test)</td><td>{covariates.get('participants_with_any_covariate', {}).get('train', 'N/A')} / {covariates.get('participants_with_any_covariate', {}).get('val', 'N/A')} / {covariates.get('participants_with_any_covariate', {}).get('test', 'N/A')}</td></tr>
          </table>
        </div>
      </div>
      <div class="note">
        Wearable branch structure is inherited from the anchor run: <code>seq_len={safe_get(config, 'windowing', 'seq_len')}</code>,
        <code>hidden_size={safe_get(config, 'model', 'hidden_size')}</code>,
        <code>num_layers={safe_get(config, 'model', 'num_layers')}</code>,
        <code>hour_emb_dim={safe_get(config, 'model', 'hour_emb_dim')}</code>,
        <code>day_emb_dim={safe_get(config, 'model', 'day_emb_dim')}</code>.
      </div>
    </div>

    <div class="section">
      <h2>3. Model and Optimization Structure</h2>
      <div class="row">
        <div>
          <h3>Architecture Summary</h3>
          <table>
            <tr><th>Component</th><th>Run value</th></tr>
            <tr><td>Wearable sequence input</td><td><code>intensity + hour/day embeddings + mask</code></td></tr>
            <tr><td>Temporal encoder</td><td><code>GRU(hidden={safe_get(config, 'model', 'hidden_size')}, layers={safe_get(config, 'model', 'num_layers')}, dropout={safe_get(config, 'model', 'dropout')})</code></td></tr>
            <tr><td>Static numeric branch</td><td><code>{safe_get(config, 'model', 'num_numeric_features')} numeric + missingness indicators</code></td></tr>
            <tr><td>Static categorical branch</td><td><code>{len(cardinalities)} fields × emb_dim={safe_get(config, 'model', 'categorical_embedding_dim')}</code></td></tr>
            <tr><td>Covariate encoder</td><td><code>MLP({safe_get(config, 'model', 'covariate_hidden_dim')} → {safe_get(config, 'model', 'covariate_output_dim')})</code></td></tr>
            <tr><td>Fusion head</td><td><code>MLP(hidden={safe_get(config, 'model', 'fusion_hidden_dim')}, dropout={safe_get(config, 'model', 'fusion_dropout')})</code></td></tr>
          </table>
          <h3>Parameter groups</h3>
          <table>
            <tr><th>Group</th><th>LR scale</th><th>Prefixes</th></tr>
            {param_group_rows}
          </table>
        </div>
        <div>
          <h3>Parameter Breakdown</h3>
          {embed_img("param_breakdown", "Parameter breakdown")}
          <table>
            <tr><th>Module</th><th>Params</th><th>Share</th></tr>
            {param_rows}
            <tr><th>Total</th><th>{total_params:,}</th><th>100%</th></tr>
          </table>
        </div>
      </div>
      <h3>Freeze schedule</h3>
      <table>
        <tr><th>Start epoch</th><th>Label</th><th>Frozen prefixes</th></tr>
        {freeze_rows}
      </table>
    </div>

    <div class="section">
      <h2>4. Training Dynamics</h2>
      <p>
        Validation MAE improved from <strong>{first_row['val_mae']:.3f}</strong> at epoch 1 to
        <strong>{best_row['val_mae']:.3f}</strong> at epoch {best_epoch}
        ({mae_gain_first_to_best:+.3f}, {mae_gain_pct:.1f}% relative improvement).
        Training continued to epoch {total_epochs}, then early stopping restored the best checkpoint.
      </p>
      {embed_img("training_dynamics", "Training dynamics")}
      <div class="note">
        Stage interpretation: the run made most of its early gains during <code>new_modules_only</code> and <code>unfreeze_head</code>, then achieved the final best score during <code>full_finetune</code>. Learning rate stepped down late, starting at epoch 31.
      </div>
      <table>
        <tr><th>Stage</th><th>Epochs</th><th>Trainable params</th><th>Best Val MAE</th><th>Best Val R²</th></tr>
        {stage_table_rows}
      </table>
      <table>
        <tr><th>Checkpoint event</th><th>Value</th></tr>
        <tr><td>Last epoch</td><td>epoch {int(last_row['epoch'])}, val_mae={last_row['val_mae']:.3f}, val_r2={last_row['val_r2']:.4f}</td></tr>
        <tr><td>Best checkpoint</td><td>epoch {best_epoch}, val_mae={best_row['val_mae']:.3f}, val_r2={best_row['val_r2']:.4f}</td></tr>
        <tr><td>Best-stage label</td><td><code>{best_row['freeze_stage']}</code></td></tr>
      </table>
    </div>

    <div class="section">
      <h2>5. Final Train / Validation / Test Results</h2>
      {embed_img("split_metrics", "Split metrics")}
      <table>
        <tr><th>Split</th><th>MAE</th><th>RMSE</th><th>R²</th><th>C-index</th><th>Median AE</th></tr>
        {metrics_rows}
      </table>
      <div class="row">
        <div class="note">
          Generalization gap: validation minus train MAE is <strong>{val_train_gap:.3f}</strong> years and train minus validation R² is <strong>{val_train_r2_gap:.4f}</strong>. This indicates a real but not catastrophic overfit gap after full fine-tuning.
        </div>
        <div class="note">
          Test transfer: test minus validation MAE is <strong>{test_val_gap:+.3f}</strong> years and test minus validation C-index is <strong>{test_val_c_gap:+.4f}</strong>. The ranking metric stayed essentially flat from validation to test.
        </div>
      </div>
      <div class="note">
        <code>C-index</code> is the concordance index for continuous outcomes: 0.5 is random pairwise ranking and 1.0 is perfect ordering. This run achieved <strong>{metrics['test']['c_index']:.4f}</strong> on the held-out test split.
      </div>
    </div>

    <div class="section">
      <h2>6. Prediction Diagnostics</h2>
      <div class="row-3">
        <div>{embed_img("scatter_train", "Train scatter")}</div>
        <div>{embed_img("scatter_val", "Validation scatter")}</div>
        <div>{embed_img("scatter_test", "Test scatter")}</div>
      </div>
      <div class="row">
        <div>{embed_img("residuals_test", "Test residuals")}</div>
        <div>{embed_img("error_distribution_test", "Test error distribution")}</div>
      </div>
      <div class="note warn">
        The main diagnostic to watch is regression-to-the-mean: if residuals trend positive for younger ages and negative for older ages, static covariates helped overall accuracy but did not fully remove age-tail bias.
      </div>
    </div>

    <div class="section">
      <h2>7. Interpretation and Next Actions</h2>
      <ol>
        <li><strong>Formal result status:</strong> this run is complete and reportable, with full participant-level train / validation / test metrics already saved.</li>
        <li><strong>Optimization story:</strong> staged warm-start worked as intended: new covariate modules learned first, the head opened next, and the best score landed after full fine-tuning.</li>
        <li><strong>Most important headline:</strong> held-out test performance is <strong>MAE {metrics['test']['mae']:.3f}</strong>, <strong>R² {metrics['test']['r2']:.4f}</strong>, <strong>C-index {metrics['test']['c_index']:.4f}</strong>.</li>
        <li><strong>Next experiment recommendation:</strong> use this report as the baseline reference before launching level-1 scratch, level-12 warm-start, or filtered level-3 variants.</li>
      </ol>
      <div class="note">
        Reproduction command:<br/>
        <code>python scripts/experiments/training/run_experiment.py --config {run_dir / 'config.yaml'} --run-name &lt;new_run_name&gt;</code>
      </div>
    </div>

    <div class="footer">
      {REPORT_ID} | Run: {run_name} | Generated from run artifacts in {run_dir}
    </div>
  </div>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate one-off HTML notes for a single GRU covariates run.")
    parser.add_argument("--run-dir", type=str, required=True, help="Path to run directory.")
    parser.add_argument("--output", type=str, default=None, help="Output HTML path.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    run_dir = (repo_root / args.run_dir).resolve()
    if not run_dir.exists():
        raise FileNotFoundError(f"Run dir does not exist: {run_dir}")

    output_path = Path(args.output).resolve() if args.output else run_dir / "reports" / DEFAULT_OUTPUT_FILENAME
    output_path.parent.mkdir(parents=True, exist_ok=True)

    config, metrics, train_df, meta, covariates = load_artifacts(run_dir)
    model = build_model_from_config(config)
    module_counts = module_param_breakdown(model)
    best_epoch = int(train_df.loc[train_df["val_mae"].idxmin(), "epoch"])

    charts = {
        "training_dynamics": build_stage_aware_training_chart(train_df, best_epoch=best_epoch),
        "split_metrics": build_split_metric_chart(metrics),
        "param_breakdown": build_param_breakdown_chart(module_counts),
        "scatter_train": img_file_to_base64(run_dir / "plots" / "scatter_train.png"),
        "scatter_val": img_file_to_base64(run_dir / "plots" / "scatter_val.png"),
        "scatter_test": img_file_to_base64(run_dir / "plots" / "scatter_test.png"),
        "residuals_test": img_file_to_base64(run_dir / "plots" / "residuals_test.png"),
        "error_distribution_test": img_file_to_base64(run_dir / "plots" / "error_distribution_test.png"),
    }

    html = build_html(
        run_dir=run_dir,
        config=config,
        metrics=metrics,
        train_df=train_df,
        meta=meta,
        covariates=covariates,
        module_counts=module_counts,
        charts=charts,
    )
    output_path.write_text(html, encoding="utf-8")

    print(f"Report generated: {output_path}")
    print(f"File size: {output_path.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
