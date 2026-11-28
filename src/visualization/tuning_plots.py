"""Optuna tuning visualization plots."""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def plot_study(study: object, output_dir: Path) -> None:
    """Generate Optuna study visualization plots."""
    try:
        from optuna.visualization.matplotlib import (
            plot_optimization_history,
            plot_param_importances,
            plot_parallel_coordinate,
        )
    except ImportError:
        logger.warning("optuna.visualization.matplotlib not available, skipping tuning plots")
        return

    import matplotlib.pyplot as plt

    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    try:
        ax = plot_optimization_history(study)
        ax.get_figure().savefig(plots_dir / "optimization_history.png", dpi=150, bbox_inches="tight")
        plt.close(ax.get_figure())
    except Exception:
        logger.warning("Could not generate optimization history plot", exc_info=True)

    try:
        ax = plot_param_importances(study)
        ax.get_figure().savefig(plots_dir / "param_importance.png", dpi=150, bbox_inches="tight")
        plt.close(ax.get_figure())
    except Exception:
        logger.warning("Could not generate param importance plot", exc_info=True)

    try:
        ax = plot_parallel_coordinate(study)
        ax.get_figure().savefig(plots_dir / "parallel_coordinate.png", dpi=150, bbox_inches="tight")
        plt.close(ax.get_figure())
    except Exception:
        logger.warning("Could not generate parallel coordinate plot", exc_info=True)
