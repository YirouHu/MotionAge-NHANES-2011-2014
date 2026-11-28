"""Training and evaluation plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_loss_curves(log: list[dict[str, float]], output_dir: Path) -> None:
    """Train/val loss and primary validation metric vs. epoch."""
    epochs = [r["epoch"] for r in log]
    train_loss = [r["train_loss"] for r in log]
    val_loss = [r["val_loss"] for r in log]
    if log and "val_mae" in log[0]:
        metric_key = "val_mae"
        metric_label = "Val MAE"
        metric_ylabel = "MAE (years)"
        metric_title = "Validation MAE"
        loss_ylabel = "MSE Loss"
    elif log and "val_auroc" in log[0]:
        metric_key = "val_auroc"
        metric_label = "Val AUROC"
        metric_ylabel = "AUROC"
        metric_title = "Validation AUROC"
        loss_ylabel = "Binary Loss"
    else:
        metric_key = "selection_metric_value"
        metric_label = "Val Metric"
        metric_ylabel = "Metric"
        metric_title = "Validation Metric"
        loss_ylabel = "Loss"
    val_metric = [r[metric_key] for r in log]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, train_loss, label="Train Loss")
    ax1.plot(epochs, val_loss, label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel(loss_ylabel)
    ax1.set_title("Loss Curves")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, val_metric, label=metric_label, color="tab:orange")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel(metric_ylabel)
    ax2.set_title(metric_title)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "loss_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_scatter(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    split_name: str,
    metrics: dict[str, float],
    output_dir: Path,
) -> None:
    """Predicted vs actual scatter with identity line."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, alpha=0.3, s=10, edgecolors="none")

    lo = min(y_true.min(), y_pred.min())
    hi = max(y_true.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], "r--", linewidth=1, label="Identity")

    ax.set_xlabel("Actual Age (years)")
    ax.set_ylabel("Predicted Age (years)")
    ax.set_title(f"{split_name.capitalize()} — Predicted vs Actual")
    ax.legend()
    ax.grid(True, alpha=0.3)

    text = f"MAE={metrics['mae']:.2f}\nR²={metrics['r2']:.4f}"
    ax.text(0.05, 0.95, text, transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"scatter_{split_name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    split_name: str,
    output_dir: Path,
) -> None:
    """Residual plot: (pred - actual) vs actual age."""
    residuals = y_pred - y_true

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(y_true, residuals, alpha=0.3, s=10, edgecolors="none")
    ax.axhline(0, color="r", linestyle="--", linewidth=1)
    ax.set_xlabel("Actual Age (years)")
    ax.set_ylabel("Residual (Pred - Actual)")
    ax.set_title(f"Residual Plot ({split_name.capitalize()} Set)")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"residuals_{split_name}.png", dpi=150, bbox_inches="tight")
    if split_name == "test":
        fig.savefig(output_dir / "residuals.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_error_distribution(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    split_name: str,
    output_dir: Path,
) -> None:
    """Histogram of absolute errors."""
    errors = np.abs(y_true - y_pred)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(errors, bins=50, edgecolor="black", alpha=0.7)
    ax.axvline(np.mean(errors), color="r", linestyle="--", label=f"Mean={np.mean(errors):.2f}")
    ax.axvline(np.median(errors), color="g", linestyle="--", label=f"Median={np.median(errors):.2f}")
    ax.set_xlabel("Absolute Error (years)")
    ax.set_ylabel("Count")
    ax.set_title(f"Error Distribution ({split_name.capitalize()} Set)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"error_distribution_{split_name}.png", dpi=150, bbox_inches="tight")
    if split_name == "test":
        fig.savefig(output_dir / "error_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_all(
    training_log: list[dict[str, float]],
    predictions: dict[str, tuple[np.ndarray, np.ndarray]],
    metrics: dict[str, dict[str, float]],
    output_dir: Path,
) -> None:
    """Generate all training/evaluation plots."""
    plots_dir = output_dir / "plots"

    plot_loss_curves(training_log, plots_dir)

    for split_name, (y_true, y_pred) in predictions.items():
        plot_scatter(y_true, y_pred, split_name, metrics[split_name], plots_dir)

    for split_name, (y_true, y_pred) in predictions.items():
        plot_residuals(y_true, y_pred, split_name, plots_dir)
        plot_error_distribution(y_true, y_pred, split_name, plots_dir)
