"""MaxUncertainty acquisition function module."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from saealib._public_module import _publish_public_module
from saealib._weights import _validate_weights
from saealib.acquisition._weights import _weights_for
from saealib.acquisition.base import PointwiseAcquisition
from saealib.surrogate._prediction import SurrogatePrediction

if TYPE_CHECKING:
    from saealib.population import Archive


class MaxUncertainty(PointwiseAcquisition):
    """
    Acquisition function that maximizes predictive uncertainty (exploration).

    Selects candidates where the surrogate model is least confident.
    Requires a surrogate that provides uncertainty estimates (std).
    This is the "uncertainty sampling" strategy from the active-learning
    literature, applied here as a pure-exploration acquisition function.

    For multi-objective problems, aggregates uncertainty across objectives
    using a weighted sum.

    Using sigma(x) alone as the criterion corresponds to the alpha -> infinity
    limit of the merit function f_M(x) = t_hat(x) - alpha * sigma(x) in
    Büche, Schraudolph & Koumoutsakos (2005). That paper's GPOP
    procedure never actually takes this limit: it optimizes f_M in parallel
    for the four fixed values alpha = 0, 1, 2, 4 in that procedure,
    evaluating all four resulting points rather than using sigma alone.

    Parameters
    ----------
    weights : np.ndarray or None
        Importance of the uncertainty of each objective, shape: (n_obj,). Values
        are finite and not negative; an objective with weight 0 is ignored, and
        at least one weight is positive. Not applied to predicted labels or
        ranks. On a quantity of constraint values, one entry per constraint.
        If None, uses the mean across objectives.

    References
    ----------
    :cite:`lewis1994uncertaintysampling`: Lewis, D. D., & Gale, W. A.
    (1994). A sequential algorithm for training text classifiers. In
    *SIGIR '94*, 3-12.

    :cite:`settles2009activelearning`: Settles, B. (2009). Active
    learning literature survey. *Computer Sciences Technical Report
    1648*, University of Wisconsin-Madison.

    :cite:`buche2005gpes`: Büche, D., Schraudolph, N. N., & Koumoutsakos,
    P. (2005). Accelerating evolutionary algorithms with Gaussian process
    fitness function models. *IEEE Transactions on Systems, Man, and
    Cybernetics-Part C*, 35(2), 183-194.
    """

    accepts = ("objective", "score", "constraint")
    requires_uncertainty = True
    # Uncertainty magnitude has no notion of objective direction.
    direction_sensitive: bool = False
    _weighs_objectives: bool = True

    def __init__(self, weights: np.ndarray | None = None, reference: Any = None):
        _validate_weights(self, weights)
        self.weights = weights
        self.reference = reference

    def compute_reference(
        self, archive: Archive, rng: np.random.Generator | None = None
    ) -> Any:
        """Return fixed reference if set, otherwise None."""
        return self.reference

    def score(
        self,
        prediction: SurrogatePrediction,
        reference: Any = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """
        Compute scores based on predictive standard deviation.

        Parameters
        ----------
        prediction : SurrogatePrediction
            Surrogate predictions. Must have std (has_uncertainty == True).
        reference : Any
            Not used. Accepted for interface compatibility.

        Returns
        -------
        np.ndarray
            Scores. shape: (n_samples,)

        Raises
        ------
        TypeError
            If prediction does not contain uncertainty estimates.
        """
        if not prediction.has_uncertainty:
            raise TypeError(
                "acquisition.MaxUncertainty "
                "requires a surrogate with uncertainty estimates "
                "(prediction.std must not be None)."
            )
        std = prediction.std  # (n_samples, n_obj)
        assert std is not None
        weighted = _weights_for(self, prediction, std)
        if weighted is not None:
            weights, columns = weighted
            return std[:, columns] @ weights
        return std.mean(axis=1)  # mean uncertainty across objectives


_publish_public_module("saealib.acquisition", [MaxUncertainty])
