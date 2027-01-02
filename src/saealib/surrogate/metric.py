"""Accuracy metrics for surrogate prediction quality."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy.stats import spearmanr


class SurrogateAccuracyMetric(ABC):
    """Abstract base for a scalar accuracy metric."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Metric identifier used as key in :attr:`SurrogateAccuracy.metrics`."""
        ...

    @abstractmethod
    def compute(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute the metric.

        Parameters
        ----------
        y_true : np.ndarray
            True objective values. shape: (n_samples, n_obj)
        y_pred : np.ndarray
            Predicted objective values. Same shape as ``y_true``.

        Returns
        -------
        float
            Scalar metric value. Interpretation (higher/lower = better)
            depends on the concrete metric.
        """
        ...


def _has_ranks(values: np.ndarray) -> bool:
    """Return whether finite ``values`` differ from each other."""
    return bool(np.isfinite(values).all()) and bool(np.any(values != values[:1]))


class SpearmanCorrelation(SurrogateAccuracyMetric):
    """Spearman rank correlation averaged over objectives.

    Measures whether the surrogate preserves the ranking of candidates,
    which is the primary criterion in EA contexts (Yu et al., 2019).
    Range: [-1, 1]. Higher is better. An objective whose true or predicted
    values are all equal, or not finite, has no rank correlation and is left
    out of the average; the metric is ``nan`` when no objective is left.
    """

    @property
    def name(self) -> str:
        """Return ``"spearman"``."""
        return "spearman"

    def compute(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute Spearman rank correlation, averaged over objectives."""
        y_true = np.atleast_2d(y_true.T).T
        y_pred = np.atleast_2d(y_pred.T).T
        rhos = []
        for j in range(y_true.shape[1]):
            true, predicted = y_true[:, j], y_pred[:, j]
            if not (_has_ranks(true) and _has_ranks(predicted)):
                continue
            rhos.append(float(spearmanr(true, predicted).statistic))
        return float(np.mean(rhos)) if rhos else float("nan")


class RMSE(SurrogateAccuracyMetric):
    """Root mean squared error.

    Range: [0, ∞). Lower is better.
    """

    @property
    def name(self) -> str:
        """Return ``"rmse"``."""
        return "rmse"

    def compute(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute RMSE between true and predicted values."""
        return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


class R2Score(SurrogateAccuracyMetric):
    """Coefficient of determination (R²).

    Range: (-∞, 1]. Higher is better. 1.0 = perfect fit. An objective whose
    true values are all equal is left out; the metric is ``nan`` when no
    objective is left.
    """

    @property
    def name(self) -> str:
        """Return ``"r2"``."""
        return "r2"

    def compute(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute R² between true and predicted values."""
        y_true = np.atleast_2d(y_true.T).T
        y_pred = np.atleast_2d(y_pred.T).T
        varies = np.any(y_true != y_true[:1], axis=0)
        if not varies.all():
            y_true, y_pred = y_true[:, varies], y_pred[:, varies]
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true, axis=0)) ** 2)
        if ss_tot == 0.0:
            return float("nan")
        return float(1.0 - ss_res / ss_tot)


__all__ = [
    "RMSE",
    "R2Score",
    "SpearmanCorrelation",
    "SurrogateAccuracyMetric",
]
