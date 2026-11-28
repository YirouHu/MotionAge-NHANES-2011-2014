"""Bootstrap utilities for MotionAge evaluation."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def bootstrap_binary_auroc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_resamples: int,
    ci_level: float,
    random_seed: int,
) -> dict[str, float | int]:
    """Bootstrap AUROC on a fixed test set without refitting the model."""
    y_true_arr = np.asarray(y_true).reshape(-1)
    y_prob_arr = np.asarray(y_prob).reshape(-1)
    if y_true_arr.shape[0] != y_prob_arr.shape[0]:
        raise ValueError(
            "y_true and y_prob must have the same length for bootstrap AUROC "
            f"(got {y_true_arr.shape[0]} vs {y_prob_arr.shape[0]})."
        )

    observed = float(roc_auc_score(y_true_arr, y_prob_arr)) if np.unique(y_true_arr).size >= 2 else 0.5
    rng = np.random.default_rng(int(random_seed))
    sample_count = y_true_arr.shape[0]

    resampled_scores: list[float] = []
    for _ in range(int(n_resamples)):
        indices = rng.integers(0, sample_count, size=sample_count)
        sample_true = y_true_arr[indices]
        if np.unique(sample_true).size < 2:
            continue
        sample_prob = y_prob_arr[indices]
        resampled_scores.append(float(roc_auc_score(sample_true, sample_prob)))

    if not resampled_scores:
        lower = observed
        upper = observed
        mean_score = observed
    else:
        alpha = max(0.0, min(1.0, 1.0 - float(ci_level)))
        lower = float(np.quantile(resampled_scores, alpha / 2.0))
        upper = float(np.quantile(resampled_scores, 1.0 - alpha / 2.0))
        mean_score = float(np.mean(resampled_scores))

    return {
        "observed_auroc": observed,
        "bootstrap_mean_auroc": mean_score,
        "ci_lower": lower,
        "ci_upper": upper,
        "n_resamples_requested": int(n_resamples),
        "n_resamples_valid": int(len(resampled_scores)),
    }
