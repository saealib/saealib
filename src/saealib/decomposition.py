"""
Decomposition strategies for MOEA/D-style optimization.

This module provides:

- :class:`Decomposition` — ABC for scalarization functions.
- :class:`WeightedSum` — linear weighted sum.
- :class:`Tchebycheff` — Tchebycheff (Chebyshev) scalarization.
- :class:`PBI` — Penalty-Based Boundary Intersection.

References
----------
.. [1] Zhang, Q., & Li, H. (2007). MOEA/D: A multiobjective evolutionary
   algorithm based on decomposition. *IEEE Transactions on Evolutionary
   Computation*, 11(6), 712-731.
.. [2] Das, I., & Dennis, J. E. (1998). Normal-boundary intersection.
   *SIAM Journal on Optimization*, 8(3), 631-657.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from saealib.registry import register

# ---------------------------------------------------------------------------
# Decomposition ABC
# ---------------------------------------------------------------------------


class Decomposition(ABC):
    """
    Abstract base for scalarization (decomposition) functions.

    A :class:`Decomposition` converts a batch of objective vectors into a
    single scalar score per vector.  Smaller scores are always better
    (minimization convention).  The caller is responsible for applying any
    direction transform before passing ``f`` (i.e., ``f`` should already be
    in a minimization frame where smaller = better for every objective).

    Parameters
    ----------
    f : np.ndarray
        Objective matrix, shape ``(N, n_obj)``. All objectives are assumed
        to be in minimization direction (direction transform applied by
        the caller).
    weights : np.ndarray
        Non-negative weight vector, shape ``(n_obj,)``.
    ideal_point : np.ndarray
        Reference minimum per objective, shape ``(n_obj,)``. For methods that
        do not use the ideal point (e.g. :class:`WeightedSum`),
        this argument is accepted but ignored.

    Returns
    -------
    np.ndarray
        Scalar scores, shape ``(N,)``. Lower is better.
    """

    @abstractmethod
    def aggregate(
        self,
        f: np.ndarray,
        weights: np.ndarray,
        ideal_point: np.ndarray,
    ) -> np.ndarray:
        """
        Scalarize a batch of objective vectors.

        Parameters
        ----------
        f : np.ndarray
            Objective matrix, shape ``(N, n_obj)``.  Must be in the
            minimization frame (all objectives: smaller = better).
        weights : np.ndarray
            Non-negative weight vector, shape ``(n_obj,)``.
        ideal_point : np.ndarray
            Reference minimum per objective, shape ``(n_obj,)``.

        Returns
        -------
        np.ndarray
            Scalar scores, shape ``(N,)``.  Lower is better.
        """


# ---------------------------------------------------------------------------
# Concrete decompositions
# ---------------------------------------------------------------------------


@register("decomposition.WeightedSum")
class WeightedSum(Decomposition):
    """
    Linear weighted-sum scalarization.

    ``score_i = w · f_i``

    The ideal point is not used.  This is the simplest decomposition but
    cannot reach non-convex parts of the Pareto front — use
    :class:`Tchebycheff` or :class:`PBI` for
    non-convex problems.

    References
    ----------
    :cite:`zhang2007moead`: Zhang, Q., & Li, H. (2007). MOEA/D: A
    multiobjective evolutionary algorithm based on decomposition. *IEEE
    Transactions on Evolutionary Computation*, 11(6), 712-731.
    """

    def aggregate(
        self,
        f: np.ndarray,
        weights: np.ndarray,
        ideal_point: np.ndarray,
    ) -> np.ndarray:
        """
        Compute the weighted dot product ``f @ weights``.

        Parameters
        ----------
        f : np.ndarray
            Objective matrix, shape ``(N, n_obj)``.
        weights : np.ndarray
            Non-negative weight vector, shape ``(n_obj,)``.
        ideal_point : np.ndarray
            Ignored.

        Returns
        -------
        np.ndarray
            Scores, shape ``(N,)``.
        """
        return np.asarray(f, dtype=float) @ np.asarray(weights, dtype=float)


@register("decomposition.Tchebycheff")
class Tchebycheff(Decomposition):
    """
    Tchebycheff (Chebyshev) scalarization.

    ``score_i = max_{j} { w_j * |f_{ij} - z_j*| }``

    where ``z*`` is the ideal point.  Unlike the weighted sum, this
    scalarization can reach any point on the Pareto front, including parts
    of non-convex fronts, by varying the weight vector.

    Zero weights are replaced by ``1e-6`` to avoid degenerate sub-problems
    (a convention from Zhang & Li 2007, Appendix A).

    References
    ----------
    :cite:`zhang2007moead`: Zhang, Q., & Li, H. (2007). MOEA/D: A
    multiobjective evolutionary algorithm based on decomposition. *IEEE
    Transactions on Evolutionary Computation*, 11(6), 712-731.
    """

    _EPS_WEIGHT: float = 1e-6

    def aggregate(
        self,
        f: np.ndarray,
        weights: np.ndarray,
        ideal_point: np.ndarray,
    ) -> np.ndarray:
        """
        Compute the Tchebycheff scalar score.

        Parameters
        ----------
        f : np.ndarray
            Objective matrix, shape ``(N, n_obj)``.
        weights : np.ndarray
            Non-negative weight vector, shape ``(n_obj,)``. Zero entries are
            internally replaced by ``1e-6``.
        ideal_point : np.ndarray
            Ideal (reference minimum) point, shape ``(n_obj,)``.

        Returns
        -------
        np.ndarray
            Scores, shape ``(N,)``.  Lower is better.
        """
        f = np.asarray(f, dtype=float)
        w = np.asarray(weights, dtype=float)
        z = np.asarray(ideal_point, dtype=float)
        w = np.where(w == 0.0, self._EPS_WEIGHT, w)
        # (N, n_obj) element-wise, then max over objectives
        return (w * np.abs(f - z)).max(axis=1)


@register("decomposition.PBI")
class PBI(Decomposition):
    """
    Penalty-Based Boundary Intersection (PBI) scalarization.

    ``score_i = d1_i + theta * d2_i``

    where:

    - ``d1_i = |(f_i - z*) · (w / ‖w‖)|`` — distance along the weight vector.
    - ``d2_i = ‖(f_i - z*) - d1_i * (w / ‖w‖)‖`` — perpendicular distance.

    ``theta`` (default ``5.0``) penalizes deviation from the weight vector
    direction, controlling the trade-off between convergence and diversity.

    Parameters
    ----------
    theta : float
        Penalty weight for the perpendicular component.  The original
        MOEA/D paper (Zhang & Li, 2007) uses ``theta = 5``.

    References
    ----------
    :cite:`zhang2007moead`: Zhang, Q., & Li, H. (2007). MOEA/D: A
    multiobjective evolutionary algorithm based on decomposition. *IEEE
    Transactions on Evolutionary Computation*, 11(6), 712-731.
    """

    def __init__(self, theta: float = 5.0) -> None:
        self._theta = float(theta)

    @property
    def theta(self) -> float:
        """Penalty coefficient for the perpendicular distance component."""
        return self._theta

    def aggregate(
        self,
        f: np.ndarray,
        weights: np.ndarray,
        ideal_point: np.ndarray,
    ) -> np.ndarray:
        """
        Compute the PBI scalar score.

        Parameters
        ----------
        f : np.ndarray
            Objective matrix, shape ``(N, n_obj)``.
        weights : np.ndarray
            Non-negative weight vector, shape ``(n_obj,)``.
        ideal_point : np.ndarray
            Ideal (reference minimum) point, shape ``(n_obj,)``.

        Returns
        -------
        np.ndarray
            Scores, shape ``(N,)``.  Lower is better.
        """
        f = np.asarray(f, dtype=float)
        w = np.asarray(weights, dtype=float)
        z = np.asarray(ideal_point, dtype=float)

        w_norm = np.linalg.norm(w)
        w_hat = np.ones_like(w) / np.sqrt(len(w)) if w_norm < 1e-12 else w / w_norm

        diff = f - z  # (N, n_obj)
        # Scalar projection onto w_hat: (N,)
        d1 = np.abs(diff @ w_hat)
        # Perpendicular component: (N, n_obj), then its norm: (N,)
        proj = d1[:, None] * w_hat  # (N, n_obj)
        d2 = np.linalg.norm(diff - proj, axis=1)  # (N,)

        return d1 + self._theta * d2


__all__ = [
    "PBI",
    "Decomposition",
    "Tchebycheff",
    "WeightedSum",
]


def __getattr__(name: str) -> object:
    if name == "__path__":
        return []
    from saealib._migration import _missing_attribute

    raise _missing_attribute(__name__, name)
