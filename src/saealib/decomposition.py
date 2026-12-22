"""
Decomposition strategies and DecompositionComparator for MOEA/D-style optimization.

This module provides:

- :class:`Decomposition` — ABC for scalarization functions.
- :class:`WeightedSumDecomposition` — linear weighted sum.
- :class:`TchebycheffDecomposition` — Tchebycheff (Chebyshev) scalarization.
- :class:`PBIDecomposition` — Penalty-Based Boundary Intersection.
- :class:`DecompositionComparator` — :class:`~saealib.comparators.Comparator`
  that ranks solutions by their decomposition score.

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
from typing import TYPE_CHECKING

import numpy as np

from saealib.comparators import Comparator
from saealib.comparators.comparators import _array_key, _key_part
from saealib.comparators.rules import ConstraintRule

if TYPE_CHECKING:
    from saealib.population import Population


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
        do not use the ideal point (e.g. :class:`WeightedSumDecomposition`),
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


class WeightedSumDecomposition(Decomposition):
    """
    Linear weighted-sum scalarization.

    ``score_i = w · f_i``

    The ideal point is not used.  This is the simplest decomposition but
    cannot reach non-convex parts of the Pareto front — use
    :class:`TchebycheffDecomposition` or :class:`PBIDecomposition` for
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


class TchebycheffDecomposition(Decomposition):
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


class PBIDecomposition(Decomposition):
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


# ---------------------------------------------------------------------------
# DecompositionComparator
# ---------------------------------------------------------------------------


class DecompositionComparator(Comparator):
    """
    Comparator that ranks solutions by a scalarization (decomposition) score.

    Feasibility is handled by the comparator's constraint rule.  Within a
    tier, the individual with the lower aggregate score returned by
    ``decomposition.aggregate`` is ranked first; scores within ``eps_obj``
    are considered equal for pairwise comparison.

    **Direction handling**: ``weights`` contains non-negative magnitudes only.
    Objectives are transformed as ``f_min = f * (-direction)`` before calling
    ``decomposition.aggregate``.

    **Ideal-point tracking**: when ``ideal_point=None``, the per-objective
    minimum of the group being ranked is used.

    Parameters
    ----------
    decomposition : Decomposition
        Scalarization function (e.g. :class:`TchebycheffDecomposition`).
    weights : np.ndarray
        Non-negative weight vector, shape ``(n_obj,)``.
    ideal_point : np.ndarray or None
        Reference minimum per objective, shape ``(n_obj,)``.  ``None`` (the
        default) computes it from the rows being ranked.
    direction : np.ndarray or None
        Per-objective optimization direction: ``+1`` = maximize,
        ``-1`` = minimize.  ``None`` means minimize all objectives.
    eps_cv : float
        Feasibility threshold for constraint violation, passed to the rule.
    eps_obj : float
        Score tolerance: differences smaller than this are treated as equal.
    constraint_rule : ConstraintRule or None
        Rule mapping rows to tiers and values.

    References
    ----------
    :cite:`zhang2007moead`: Zhang, Q., & Li, H. (2007). MOEA/D: A
    multiobjective evolutionary algorithm based on decomposition. *IEEE
    Transactions on Evolutionary Computation*, 11(6), 712-731.
    """

    _accepts_extra_columns = False

    def __init__(
        self,
        decomposition: Decomposition,
        weights: np.ndarray,
        ideal_point: np.ndarray | None = None,
        direction: np.ndarray | None = None,
        *,
        eps_cv: float = 0.0,
        eps_obj: float = 1e-6,
        constraint_rule: ConstraintRule | None = None,
    ) -> None:
        weights_arr = np.asarray(weights, dtype=float)
        direction_arr = (
            np.asarray(direction, dtype=float) if direction is not None else None
        )
        super().__init__(
            weights_arr,
            eps_cv,
            eps_obj,
            direction=direction_arr,
            constraint_rule=constraint_rule,
        )
        self._decomposition = decomposition
        self._ideal_point: np.ndarray | None = (
            None if ideal_point is None else np.asarray(ideal_point, dtype=float)
        )

    @property
    def decomposition(self) -> Decomposition:
        """The scalarization function used by this comparator."""
        return self._decomposition

    @property
    def ideal_point(self) -> np.ndarray | None:
        """Fixed ideal point, or None for dynamic computation."""
        return self._ideal_point

    def _criterion_key(self) -> tuple:
        """Return the ordering criterion, including weights and scalarization state."""
        return (
            *super()._criterion_key(),
            _key_part(self._decomposition),
            _array_key(self._ideal_point),
        )

    def _to_min_frame(self, f: np.ndarray) -> np.ndarray:
        if self.direction is None:
            return f
        return f * (-self.direction)

    def _scores(self, group: Population) -> np.ndarray:
        """Return per-row aggregate scores for one tier, with caching."""
        cache_key = ("decomp_scores", self._criterion_key())
        cached = group.get_cache(cache_key)
        if cached is not None:
            return cached
        f_arr = np.asarray(group.get_array("f"), dtype=float)
        if f_arr.ndim != 2 or f_arr.shape[1] != len(self.weights):
            raise ValueError(
                f"DecompositionComparator expects {len(self.weights)} value "
                f"column(s), got {f_arr.shape[1] if f_arr.ndim == 2 else 0}"
            )
        f_min = self._to_min_frame(f_arr)
        z = self._ideal_point if self._ideal_point is not None else f_min.min(axis=0)
        scores = self._decomposition.aggregate(f_min, self.weights, z)
        group.set_cache(cache_key, scores)
        return scores

    def order(self, group: Population) -> np.ndarray:
        """Order rows by ascending aggregate score."""
        scores = self._scores(group)
        return np.argsort(scores, kind="stable").astype(np.intp)

    def compare(self, group: Population, idx_a: int, idx_b: int) -> int:
        """Compare two rows by aggregate score within ``eps_obj``."""
        scores = self._scores(group)
        sa = float(scores[idx_a])
        sb = float(scores[idx_b])
        if sa < sb - self.eps_obj:
            return -1
        if sa > sb + self.eps_obj:
            return 1
        return 0
