"""Expected Improvement (EI) acquisition function module."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from saealib._public_module import _publish_public_module
from saealib.acquisition._kernels import expected_improvement_kernel
from saealib.acquisition.base import (
    PointwiseAcquisition,
    _require_comparable,
    _scores_without_reference,
    direction_to_minimize_sign,
)
from saealib.component._direction import _refuse_direction
from saealib.population._population import _incumbent_objectives
from saealib.surrogate._prediction import SurrogatePrediction

if TYPE_CHECKING:
    from saealib.population import Archive


class ExpectedImprovement(PointwiseAcquisition):
    """
    Expected Improvement (EI) acquisition function.

    EI balances exploration and exploitation by computing the expected
    amount of improvement over the current best observed value.

    For single-objective minimization::

        EI(x) = E[max(f_best - f(x), 0)]
               = (f_best - mu) * Phi(Z) + sigma * phi(Z)
        where Z = (f_best - mu) / sigma

    Requires a surrogate that provides uncertainty estimates (std).

    Parameters
    ----------
    xi : float
        Exploration-exploitation trade-off parameter. Higher values
        encourage more exploration. Default: 0.01.
    obj_idx : int
        Index of the objective to optimize. Used for multi-objective
        problems where EI is applied to a single objective. Default: 0.

    References
    ----------
    :cite:`jones1998ego`: Jones, D. R., Schonlau, M., & Welch, W. J. (1998).
    Efficient global optimization of expensive black-box functions. *Journal
    of Global Optimization*, 13(4), 455-492.
    """

    accepts = ("objective",)
    requires_uncertainty = True
    _compares_with_objectives: bool = True

    @_refuse_direction(3)
    def __init__(
        self,
        xi: float = 0.01,
        obj_idx: int = 0,
        reference: Any = None,
    ):
        self.xi = xi
        self.obj_idx = obj_idx
        self.reference = reference

    def compute_reference(
        self, archive: Archive, rng: np.random.Generator | None = None
    ) -> Any:
        """Return the fixed reference or the best feasible archive values."""
        if self.reference is not None:
            return np.asarray(self.reference, dtype=float) * direction_to_minimize_sign(
                self.direction
            )
        _require_comparable(self)
        s = direction_to_minimize_sign(self.direction)
        best = _incumbent_objectives(self, archive)
        return None if best is None else (best * s).min(axis=0)

    def score(
        self,
        prediction: SurrogatePrediction,
        reference: Any,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """
        Compute Expected Improvement scores.

        Parameters
        ----------
        prediction : SurrogatePrediction
            Surrogate predictions. Must have std (has_uncertainty == True).
        reference : Any
            Current best objective value. Scalar or ndarray of shape (n_obj,).
            The objective at index obj_idx is used.

        Returns
        -------
        np.ndarray
            EI scores. shape: (n_samples,). Higher is better.

        Raises
        ------
        TypeError
            If prediction does not contain uncertainty estimates.
        """
        _require_comparable(self, prediction)
        if not prediction.has_uncertainty:
            raise TypeError(
                "acquisition.ExpectedImprovement requires a surrogate with uncertainty "
                "estimates (prediction.std must not be None)."
            )
        assert prediction.std is not None
        if reference is None:
            return _scores_without_reference(prediction)
        s = direction_to_minimize_sign(self.direction)
        s_idx = s[self.obj_idx] if isinstance(s, np.ndarray) else s
        mu = prediction.value[:, self.obj_idx] * s_idx  # (n_samples,)
        sigma = prediction.std[:, self.obj_idx]  # (n_samples,)

        ref = np.asarray(reference, dtype=float)
        f_best = float(ref.flat[self.obj_idx]) if ref.ndim > 0 else float(ref)

        return expected_improvement_kernel(mu, sigma, f_best, self.xi)


_publish_public_module("saealib.acquisition", [ExpectedImprovement])
