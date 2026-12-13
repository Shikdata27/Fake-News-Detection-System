"""Metrics that stay meaningful under class imbalance and distribution shift."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)


def expected_calibration_error(y_true, p, n_bins: int = 15) -> float:
    """ECE with equal-width bins on P(fake)."""
    y_true, p = np.asarray(y_true), np.asarray(p)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y_true[m].mean() - p[m].mean())
    return float(ece)


def evaluate(y_true, p_fake, threshold: float = 0.5) -> dict:
    """All headline metrics from true labels and P(fake). AUROC is NaN if one class is absent."""
    y_true, p_fake = np.asarray(y_true).astype(int), np.asarray(p_fake, dtype=float)
    pred = (p_fake >= threshold).astype(int)
    both = len(np.unique(y_true)) == 2
    return dict(
        n=int(len(y_true)), pct_fake=round(float(y_true.mean()), 4),
        acc=round(float(accuracy_score(y_true, pred)), 4),
        macro_f1=round(float(f1_score(y_true, pred, average="macro")), 4),
        auroc=round(float(roc_auc_score(y_true, p_fake)), 4) if both else float("nan"),
        auprc=round(float(average_precision_score(y_true, p_fake)), 4) if both else float("nan"),
        brier=round(float(brier_score_loss(y_true, p_fake)), 4),
        ece=round(expected_calibration_error(y_true, p_fake), 4),
    )


def bootstrap_ci(y_true, p_fake, metric=roc_auc_score, n: int = 300, seed: int = 0, alpha=0.05):
    """Percentile bootstrap CI for a metric(y, p)."""
    rng = np.random.default_rng(seed)
    y_true, p_fake = np.asarray(y_true), np.asarray(p_fake)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[i])) == 2:
            vals.append(metric(y_true[i], p_fake[i]))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)
