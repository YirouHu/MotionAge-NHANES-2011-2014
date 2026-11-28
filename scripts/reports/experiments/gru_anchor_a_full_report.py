"""Generate one-off experiment notes for GRU anchor run A (full training).

Usage:
    python scripts/reports/experiments/gru_anchor_a_full_report.py
    python scripts/reports/experiments/gru_anchor_a_full_report.py --run-dir experiments/gru_age/anchor_a_full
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
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import yaml

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from src.models.gru_age import MaskedGRURegressor

REPORT_ID = "gru_anchor_a_full_fitbit_age_v1"
REPORT_TITLE = "ChronoSense GRU Anchor A (Full Run) Experiment Notes"
REPORT_SCOPE = "MaskedGRURegressor for age regression from Fitbit 5-min windows"
DEFAULT_RUN_DIR = "experiments/gru_age/anchor_a_full"
DEFAULT_OUTPUT_FILENAME = "gru_anchor_a_full_experiment_notes.html"


@dataclass
class RunMeta:
    device: str | None = None
    merged_rows: int | None = None
    merged_participants: int | None = None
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


def parse_run_log(log_path: Path) -> RunMeta:
    meta = RunMeta()
    if not log_path.exists():
        return meta

    time_re = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d{3}")
    loaded_re = re.compile(r"Loaded ([\d,]+) rows, ([\d,]+) participants after merge")
    split_re = re.compile(r"Split: train=(\d+), val=(\d+), test=(\d+)")
    split_windows_re = re.compile(r"^(train|val|test): (\d+) windows, (\d+) batches$")
    norm_re = re.compile(r"mean=([0-9.\-eE]+) std=([0-9.\-eE]+) valid_points=(\d+)")
    device_re = re.compile(r"Device: ([a-zA-Z0-9_:-]+)")

    last_timestamp: datetime | None = None
    for line in read_text(log_path).splitlines():
        line = line.strip()
        if not line:
            continue

        t_match = time_re.match(line)
        if t_match:
            ts = datetime.strptime(t_match.group(1), "%Y-%m-%d %H:%M:%S")
            if meta.started_at is None:
                meta.started_at = ts
            last_timestamp = ts

        m = device_re.search(line)
        if m:
            meta.device = m.group(1)

        m = loaded_re.search(line)
        if m:
            meta.merged_rows = int(m.group(1).replace(",", ""))
            meta.merged_participants = int(m.group(2).replace(",", ""))

        m = split_re.search(line)
        if m:
            meta.split_train_ids = int(m.group(1))
            meta.split_val_ids = int(m.group(2))
            meta.split_test_ids = int(m.group(3))

        m = split_windows_re.search(line)
        if m:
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

        m = norm_re.search(line)
        if m:
            meta.norm_mean = float(m.group(1))
            meta.norm_std = float(m.group(2))
            meta.norm_valid_points = int(m.group(3))

    meta.ended_at = last_timestamp
    return meta


def parse_training_log(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing training log: {csv_path}")
    df = pd.read_csv(csv_path)
    expected = {"epoch", "train_loss", "val_loss", "val_mae", "val_r2", "lr"}
    missing = expected.difference(df.columns)
    if missing:
        raise ValueError(f"training_log.csv missing columns: {sorted(missing)}")
    return df


def build_model_from_config(config: dict[str, Any]) -> MaskedGRURegressor:
    model_cfg = config["model"]
    return MaskedGRURegressor(
        hidden_size=int(model_cfg["hidden_size"]),
        num_layers=int(model_cfg["num_layers"]),
        dropout=float(model_cfg["dropout"]),
        hour_emb_dim=int(model_cfg["hour_emb_dim"]),
        day_emb_dim=int(model_cfg["day_emb_dim"]),
    )


def module_param_breakdown(model: MaskedGRURegressor) -> dict[str, int]:
    counts = defaultdict(int)
    for name, param in model.named_parameters():
        if name.startswith("hour_embedding"):
            counts["Hour embedding"] += param.numel()
        elif name.startswith("day_embedding"):
            counts["Day embedding"] += param.numel()
        elif name.startswith("recurrent") or name.startswith("gru"):
            counts["GRU stack"] += param.numel()
        elif name.startswith("head"):
            counts["Regression head"] += param.numel()
        else:
            counts["Other"] += param.numel()
    return dict(counts)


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


def build_initial_phase_chart(df: pd.DataFrame) -> str:
    first = df.head(min(20, len(df)))
    fig, ax1 = plt.subplots(figsize=(10, 4))
    ax2 = ax1.twinx()

    ax1.plot(first["epoch"], first["val_mae"], color="#FB8500", marker="o", linewidth=2, label="Val MAE")
    ax2.plot(first["epoch"], first["val_r2"], color="#2A9D8F", marker="s", linewidth=2, label="Val R²")
    ax1.set_title("Initial Training Dynamics (First 20 Epochs)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("MAE (years)", color="#FB8500")
    ax2.set_ylabel("R²", color="#2A9D8F")
    ax1.grid(alpha=0.25)

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper right")

    fig.tight_layout()
    return fig_to_base64(fig)


def build_metric_bar_chart(metrics: dict[str, dict[str, float]]) -> str:
    splits = ["train", "val", "test"]
    mae_vals = [metrics[s]["mae"] for s in splits]
    rmse_vals = [metrics[s]["rmse"] for s in splits]
    r2_vals = [metrics[s]["r2"] for s in splits]

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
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
    ax.set_title("Parameter Allocation by Module")
    fig.tight_layout()
    return fig_to_base64(fig)


def safe_get(d: dict[str, Any], *keys: str, default: Any = "N/A") -> Any:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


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


def build_html(
    run_dir: Path,
    config: dict[str, Any],
    metrics: dict[str, dict[str, float]],
    train_df: pd.DataFrame,
    meta: RunMeta,
    module_counts: dict[str, int],
    charts: dict[str, str],
) -> str:
    best_idx = int(train_df["val_mae"].idxmin())
    best_epoch = int(train_df.loc[best_idx, "epoch"])
    best_val_mae = float(train_df.loc[best_idx, "val_mae"])
    first_epoch = train_df.iloc[0]
    epoch10 = train_df.iloc[min(9, len(train_df) - 1)]
    mae_improve_10 = float(first_epoch["val_mae"] - epoch10["val_mae"])
    mae_improve_pct_10 = 100.0 * mae_improve_10 / float(first_epoch["val_mae"])
    total_epochs = int(train_df["epoch"].max())

    seq_len = int(safe_get(config, "windowing", "seq_len", default=0))
    stride_ratio = float(safe_get(config, "windowing", "stride_ratio", default=1.0))
    hidden_size = int(safe_get(config, "model", "hidden_size", default=0))
    hour_emb_dim = int(safe_get(config, "model", "hour_emb_dim", default=0))
    day_emb_dim = int(safe_get(config, "model", "day_emb_dim", default=0))
    num_layers = int(safe_get(config, "model", "num_layers", default=0))
    dropout = float(safe_get(config, "model", "dropout", default=0.0))

    input_size = 1 + hour_emb_dim + day_emb_dim
    gru_formula = (
        f"GRU params per layer = 3H(I + H + 2), where H={hidden_size}, I={input_size} "
        f"-> {3 * hidden_size * (input_size + hidden_size + 2):,}"
    )

    def embed_img(key: str, alt: str) -> str:
        data = charts.get(key, "")
        if not data:
            return f'<div class="missing">Missing chart: {alt}</div>'
        return f'<img src="data:image/png;base64,{data}" alt="{alt}" />'

    param_rows = "".join(
        f"<tr><td>{k}</td><td>{v:,}</td><td>{(100.0 * v / sum(module_counts.values())):.1f}%</td></tr>"
        for k, v in module_counts.items()
    )

    key_config_rows = [
        ("data.normalize_intensity", safe_get(config, "data", "normalize_intensity"), "Apply z-score on intensity using train split statistics only."),
        ("windowing.seq_len", safe_get(config, "windowing", "seq_len"), "Number of timesteps per training window."),
        ("windowing.stride_ratio", safe_get(config, "windowing", "stride_ratio"), "Stride as a fraction of seq_len; 1.0 means non-overlapping windows."),
        ("windowing.min_attention_ratio", safe_get(config, "windowing", "min_attention_ratio"), "Minimum valid-mask ratio to keep a window."),
        ("model.hidden_size", safe_get(config, "model", "hidden_size"), "GRU hidden state dimension."),
        ("model.num_layers", safe_get(config, "model", "num_layers"), "Number of stacked GRU layers."),
        ("model.dropout", safe_get(config, "model", "dropout"), "Dropout between GRU layers (effective only when num_layers > 1)."),
        ("model.hour_emb_dim", safe_get(config, "model", "hour_emb_dim"), "Embedding size for hour-of-day categorical input."),
        ("model.day_emb_dim", safe_get(config, "model", "day_emb_dim"), "Embedding size for day-of-week categorical input."),
        ("training.max_epochs", safe_get(config, "training", "max_epochs"), "Maximum epochs before early stopping."),
        ("training.batch_size", safe_get(config, "training", "batch_size"), "Number of windows per train batch."),
        ("training.learning_rate", safe_get(config, "training", "learning_rate"), "Optimizer step size (AdamW)."),
        ("training.weight_decay", safe_get(config, "training", "weight_decay"), "L2 regularization term in AdamW."),
        ("training.scheduler_patience", safe_get(config, "training", "scheduler_patience"), "Epochs to wait before reducing LR when metric stalls."),
        ("training.scheduler_factor", safe_get(config, "training", "scheduler_factor"), "LR multiplier after plateau trigger."),
        ("training.early_stopping_patience", safe_get(config, "training", "early_stopping_patience"), "Stop if no val MAE improvement after N epochs."),
        ("training.grad_clip_norm", safe_get(config, "training", "grad_clip_norm"), "Clip gradient norm for stability."),
    ]
    config_table_rows = "".join(
        f"<tr><td><code>{k}</code></td><td>{v}</td><td>{d}</td></tr>"
        for (k, v, d) in key_config_rows
    )

    initial_rows = []
    for _, row in train_df.head(10).iterrows():
        initial_rows.append(
            "<tr>"
            f"<td>{int(row['epoch'])}</td>"
            f"<td>{row['train_loss']:.2f}</td>"
            f"<td>{row['val_loss']:.2f}</td>"
            f"<td>{row['val_mae']:.2f}</td>"
            f"<td>{row['val_r2']:.4f}</td>"
            f"<td>{row['lr']:.2e}</td>"
            "</tr>"
        )
    initial_rows_html = "".join(initial_rows)

    total_params = sum(module_counts.values())
    train_mae = metrics["train"]["mae"]
    val_mae = metrics["val"]["mae"]
    test_mae = metrics["test"]["mae"]
    train_r2 = metrics["train"]["r2"]
    val_r2 = metrics["val"]["r2"]
    test_r2 = metrics["test"]["r2"]
    mae_gap = val_mae - train_mae
    test_val_gap = abs(test_mae - val_mae)

    run_name = run_dir.name
    generated_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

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
      max-width: 1080px;
      margin: 0 auto;
    }}
    .hero h1 {{
      margin: 0 0 8px 0;
      font-size: 2rem;
      letter-spacing: 0.2px;
    }}
    .hero p {{
      margin: 0;
      opacity: 0.95;
    }}
    .container {{
      max-width: 1080px;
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
      font-size: 1.6rem;
      font-weight: 700;
      color: var(--accent);
    }}
    .kpi-label {{
      color: var(--muted);
      font-size: 0.86rem;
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
      font-size: 1.3rem;
      border-bottom: 2px solid #d9eef7;
      padding-bottom: 7px;
    }}
    h3 {{
      margin: 16px 0 10px 0;
      font-size: 1.05rem;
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
    .arch {{
      border: 1px dashed #8ab8cc;
      border-radius: 10px;
      padding: 10px;
      background: #f4fbff;
      font-size: 0.92rem;
    }}
    .arch-grid {{
      display: grid;
      grid-template-columns: repeat(5, 1fr);
      gap: 8px;
      text-align: center;
      margin-top: 8px;
    }}
    .arch-box {{
      background: white;
      border: 1px solid #cde3ef;
      border-radius: 10px;
      padding: 10px 6px;
      min-height: 88px;
      display: flex;
      align-items: center;
      justify-content: center;
      flex-direction: column;
      font-size: 0.84rem;
    }}
    .arrow {{
      font-size: 1.2rem;
      color: #3b6f86;
      font-weight: 700;
      align-self: center;
    }}
    .footer {{
      margin-top: 18px;
      color: var(--muted);
      font-size: 0.84rem;
      text-align: center;
    }}
    @media (max-width: 920px) {{
      .row, .row-3, .arch-grid {{
        grid-template-columns: 1fr;
      }}
      .arrow {{
        transform: rotate(90deg);
      }}
    }}
  </style>
</head>
<body>
  <div class="hero">
    <div class="hero-wrap">
      <h1>{REPORT_TITLE}</h1>
      <p>Run: <strong>{run_name}</strong> | Generated: {generated_ts}</p>
      <p>Scope: {REPORT_SCOPE}</p>
    </div>
  </div>

  <div class="container">
    <div class="grid">
      <div class="card"><div class="kpi-number">{best_val_mae:.2f}</div><div class="kpi-label">Best Val MAE (training loop)</div></div>
      <div class="card"><div class="kpi-number">{test_mae:.2f}</div><div class="kpi-label">Test MAE (participant-level)</div></div>
      <div class="card"><div class="kpi-number">{test_r2:.3f}</div><div class="kpi-label">Test R² (participant-level)</div></div>
      <div class="card"><div class="kpi-number">{total_params:,}</div><div class="kpi-label">Trainable Parameters</div></div>
      <div class="card"><div class="kpi-number">{total_epochs}</div><div class="kpi-label">Epochs Trained</div></div>
      <div class="card"><div class="kpi-number">{fmt_duration(meta.started_at, meta.ended_at)}</div><div class="kpi-label">Total Runtime (wall clock)</div></div>
    </div>

    <div class="section">
      <h2>1. Run Context and Data Snapshot</h2>
      <table>
        <tr><th>Item</th><th>Value</th></tr>
        <tr><td>Report ID</td><td><code>{REPORT_ID}</code></td></tr>
        <tr><td>Report focus</td><td>{REPORT_SCOPE}</td></tr>
        <tr><td>Run folder</td><td><code>{run_dir}</code></td></tr>
        <tr><td>Device</td><td>{meta.device or safe_get(config, "device")}</td></tr>
        <tr><td>Merged rows / participants</td><td>{fmt_int(meta.merged_rows)} rows / {fmt_int(meta.merged_participants)} participants</td></tr>
        <tr><td>ID split (train / val / test)</td><td>{fmt_int(meta.split_train_ids)} / {fmt_int(meta.split_val_ids)} / {fmt_int(meta.split_test_ids)}</td></tr>
        <tr><td>Window count (train / val / test)</td><td>{fmt_int(meta.train_windows)} / {fmt_int(meta.val_windows)} / {fmt_int(meta.test_windows)}</td></tr>
        <tr><td>Batch count (train / val / test)</td><td>{fmt_int(meta.train_batches)} / {fmt_int(meta.val_batches)} / {fmt_int(meta.test_batches)}</td></tr>
        <tr><td>Intensity normalization</td><td>mean={fmt_num(meta.norm_mean, 4)}, std={fmt_num(meta.norm_std, 4)}, valid_points={fmt_int(meta.norm_valid_points)}</td></tr>
      </table>
      <div class="note">
        This run uses <code>seq_len={seq_len}</code> and <code>stride_ratio={stride_ratio}</code>, so each participant contributes multiple non-overlapping windows when sequence length is less than a full week.
      </div>
    </div>

    <div class="section">
      <h2>2. Initial Training Behavior (Epochs 1-10)</h2>
      <p>
        Early convergence was strong: validation MAE dropped from <strong>{first_epoch['val_mae']:.2f}</strong> to
        <strong>{epoch10['val_mae']:.2f}</strong> by epoch 10
        ({mae_improve_10:+.2f}, {mae_improve_pct_10:.1f}% relative improvement).
      </p>
      <div class="row">
        <div>{embed_img("initial_phase", "Initial phase chart")}</div>
        <div>
          <table>
            <tr><th>Epoch</th><th>Train Loss</th><th>Val Loss</th><th>Val MAE</th><th>Val R²</th><th>LR</th></tr>
            {initial_rows_html}
          </table>
        </div>
      </div>
      <div class="note">
        Interpretation: the model exits the underfitting zone quickly, then transitions into a slower optimization phase where improvements are incremental.
      </div>
    </div>

    <div class="section">
      <h2>3. Full Training Dynamics</h2>
      {embed_img("training_dynamics", "Training dynamics")}
      <p>
        Best epoch by loop metric was <strong>{best_epoch}</strong> (val MAE {best_val_mae:.2f}). The learning-rate scheduler had limited effect in this run because LR stayed effectively constant.
      </p>
      <div class="note">
        Final participant-level evaluation (after checkpoint restore) is better than per-window loop MAE because predictions are aggregated to participant level before metrics.
      </div>
      {embed_img("metric_bars", "Metric bars")}
      <table>
        <tr><th>Split</th><th>MAE</th><th>RMSE</th><th>R²</th><th>Median AE</th></tr>
        <tr><td>Train</td><td>{train_mae:.3f}</td><td>{metrics['train']['rmse']:.3f}</td><td>{train_r2:.4f}</td><td>{metrics['train']['median_ae']:.3f}</td></tr>
        <tr><td>Validation</td><td>{val_mae:.3f}</td><td>{metrics['val']['rmse']:.3f}</td><td>{val_r2:.4f}</td><td>{metrics['val']['median_ae']:.3f}</td></tr>
        <tr><td>Test</td><td>{test_mae:.3f}</td><td>{metrics['test']['rmse']:.3f}</td><td>{test_r2:.4f}</td><td>{metrics['test']['median_ae']:.3f}</td></tr>
      </table>
      <div class="note">
        Generalization check: Val-Train MAE gap = <strong>{mae_gap:.2f}</strong> years; |Test-Val| MAE gap = <strong>{test_val_gap:.2f}</strong> years.
      </div>
    </div>

    <div class="section">
      <h2>4. Architecture and Parameter Math</h2>
      <div class="arch">
        <strong>Model flow:</strong> intensity + hour/day embeddings + mask -> GRU encoder -> mask-aware temporal mean pooling -> linear regression head.
        <div class="arch-grid">
          <div class="arch-box"><strong>Inputs</strong><br/>intensity [B,T]<br/>hour_idx [B,T]<br/>day_idx [B,T]<br/>mask [B,T]</div>
          <div class="arrow">→</div>
          <div class="arch-box"><strong>Embeddings + Concat</strong><br/>1 + {hour_emb_dim} + {day_emb_dim} = {input_size} features / timestep</div>
          <div class="arrow">→</div>
          <div class="arch-box"><strong>GRU</strong><br/>H={hidden_size}, layers={num_layers}, dropout={dropout}</div>
        </div>
        <div class="arch-grid" style="grid-template-columns: 1fr 80px 1fr;">
          <div class="arch-box"><strong>Masked Mean Pooling</strong><br/>ignore timesteps where mask=0</div>
          <div class="arrow">→</div>
          <div class="arch-box"><strong>Linear Head</strong><br/>H -> 1 age prediction</div>
        </div>
      </div>
      <div class="row">
        <div>
          <h3>Parameter Breakdown</h3>
          {embed_img("param_breakdown", "Parameter breakdown")}
          <table>
            <tr><th>Module</th><th>Params</th><th>Share</th></tr>
            {param_rows}
            <tr><th>Total</th><th>{total_params:,}</th><th>100%</th></tr>
          </table>
        </div>
        <div>
          <h3>Parameter Formula</h3>
          <p><code>{gru_formula}</code></p>
          <p>
            For PyTorch GRU each layer has <code>weight_ih</code>, <code>weight_hh</code>, <code>bias_ih</code>, and <code>bias_hh</code>, each for 3 gates (update/reset/new).
          </p>
          <table>
            <tr><th>Component</th><th>Formula</th><th>Value</th></tr>
            <tr><td>Hour embedding</td><td>24 × hour_emb_dim</td><td>{24 * hour_emb_dim:,}</td></tr>
            <tr><td>Day embedding</td><td>7 × day_emb_dim</td><td>{7 * day_emb_dim:,}</td></tr>
            <tr><td>GRU layer(s)</td><td>layers × 3H(I+H+2)</td><td>{module_counts.get('GRU stack', 0):,}</td></tr>
            <tr><td>Head</td><td>H × 1 + 1</td><td>{module_counts.get('Regression head', 0):,}</td></tr>
          </table>
        </div>
      </div>
    </div>

    <div class="section">
      <h2>5. Key Configuration and What It Means</h2>
      <table>
        <tr><th>Config Key</th><th>Run Value</th><th>Meaning</th></tr>
        {config_table_rows}
      </table>
      <div class="note">
        Reproduction command template:<br/>
        <code>python scripts/experiments/training/run_experiment.py --config {run_dir / "config.yaml"} --run-name &lt;new_run_name&gt;</code>
      </div>
    </div>

    <div class="section">
      <h2>6. Prediction Plots (Saved Artifacts)</h2>
      <div class="row-3">
        <div>{embed_img("scatter_train", "Train scatter")}</div>
        <div>{embed_img("scatter_val", "Val scatter")}</div>
        <div>{embed_img("scatter_test", "Test scatter")}</div>
      </div>
      <div class="row">
        <div>{embed_img("residuals_test", "Test residuals")}</div>
        <div>{embed_img("error_distribution_test", "Test error distribution")}</div>
      </div>
      <div class="note warn">
        Bias pattern to monitor: residuals are positive for younger participants and negative for older participants, indicating regression-to-the-mean behavior.
      </div>
    </div>

    <div class="section">
      <h2>7. Recommended Next Steps</h2>
      <ol>
        <li><strong>Bias mitigation:</strong> try age-stratified sampling or weighted loss so older/younger tails are not underfit.</li>
        <li><strong>Capacity sweep:</strong> compare this run ({hidden_size}, {num_layers}) with (128, 2) and (256, 2), keeping data split fixed.</li>
        <li><strong>Sequence strategy:</strong> benchmark <code>seq_len=2016</code> vs <code>1008</code> under same compute budget to test long-context benefit.</li>
        <li><strong>Efficiency pass:</strong> run on <code>mps</code> with larger batch size and keep a quick smoke profile (10-20 epochs) before long runs.</li>
        <li><strong>Error analysis:</strong> add per-age-bin MAE reporting to quantify where residual bias is largest.</li>
      </ol>
      <div class="note">
        Decision gate suggestion: start tuning only after one anchor run clears a target threshold (example: test MAE ≤ 10.5 with no severe age-bin collapse).
      </div>
    </div>

    <div class="footer">
      {REPORT_ID} | Run: {run_name} | Generated from run artifacts in {run_dir}
    </div>
  </div>
</body>
</html>
"""


def load_artifacts(run_dir: Path) -> tuple[dict[str, Any], dict[str, dict[str, float]], pd.DataFrame, RunMeta]:
    config_path = run_dir / "config.yaml"
    metrics_path = run_dir / "metrics" / "final_metrics.json"
    train_csv_path = run_dir / "metrics" / "training_log.csv"
    run_log_path = run_dir / "train.log"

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
    return config, metrics, train_df, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate one-off HTML notes for GRU Anchor A full run.")
    parser.add_argument("--run-dir", type=str, default=DEFAULT_RUN_DIR, help="Path to run directory.")
    parser.add_argument("--output", type=str, default=None, help="Output HTML path.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    run_dir = (repo_root / args.run_dir).resolve()
    if not run_dir.exists():
        raise FileNotFoundError(f"Run dir does not exist: {run_dir}")

    output_path = Path(args.output).resolve() if args.output else run_dir / "reports" / DEFAULT_OUTPUT_FILENAME
    output_path.parent.mkdir(parents=True, exist_ok=True)

    config, metrics, train_df, meta = load_artifacts(run_dir)
    model = build_model_from_config(config)
    module_counts = module_param_breakdown(model)

    best_idx = int(train_df["val_mae"].idxmin())
    best_epoch = int(train_df.loc[best_idx, "epoch"])

    charts = {
        "training_dynamics": build_training_dynamics_chart(train_df, best_epoch=best_epoch),
        "initial_phase": build_initial_phase_chart(train_df),
        "metric_bars": build_metric_bar_chart(metrics),
        "param_breakdown": build_param_breakdown_chart(module_counts),
        "scatter_train": img_file_to_base64(run_dir / "plots" / "scatter_train.png"),
        "scatter_val": img_file_to_base64(run_dir / "plots" / "scatter_val.png"),
        "scatter_test": img_file_to_base64(run_dir / "plots" / "scatter_test.png"),
        "residuals_test": img_file_to_base64(run_dir / "plots" / "residuals.png"),
        "error_distribution_test": img_file_to_base64(run_dir / "plots" / "error_distribution.png"),
    }

    html = build_html(
        run_dir=run_dir,
        config=config,
        metrics=metrics,
        train_df=train_df,
        meta=meta,
        module_counts=module_counts,
        charts=charts,
    )
    output_path.write_text(html, encoding="utf-8")

    print(f"Report generated: {output_path}")
    print(f"File size: {output_path.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
