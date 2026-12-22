"""Probability of Feasibility (PoF) acquisition function module."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from saealib.acquisition._kernels import (
    probability_of_feasibility_kernel,
    product_of_feasibility_kernel,
)
from saealib.acquisition.base import PointwiseAcquisition
from saealib.component._bindings import _binding_of
from saealib.component.base import Component
from saealib.exceptions import ValidationError
from saealib.problem.constraint import EqualityConstraint
from saealib.surrogate.prediction import SurrogatePrediction

if TYPE_CHECKING:
    from saealib.population import Archive


def _bound_constraints(component: Component) -> tuple[object, ...]:
    """Return the bound problem's constraints, or an empty tuple when unbound."""
    binding = _binding_of(component)
    if binding is None:
        return ()
    constraints = getattr(binding.problem, "constraints", None)
    return tuple(constraints) if constraints else ()


def _constraint_probability(
    mean: np.ndarray, std: np.ndarray, constraint: object
) -> np.ndarray:
    """Return P(constraint is satisfied) for Gaussian predictions."""
    if isinstance(constraint, EqualityConstraint):
        tolerance = float(constraint.tolerance)
        upper = probability_of_feasibility_kernel(mean, std, tolerance)
        lower = probability_of_feasibility_kernel(mean, std, -tolerance)
        return np.maximum(0.0, upper - lower)
    threshold = float(getattr(constraint, "threshold", 0.0))
    return probability_of_feasibility_kernel(mean, std, threshold)


class ProbabilityOfFeasibility(PointwiseAcquisition):
    """
    Probability of Feasibility (PoF) acquisition function.

    Estimates the probability that a candidate satisfies a constraint
    ``g(x) <= threshold`` using a surrogate model that predicts the constraint
    value and the bound problem's constraint definition: an inequality uses its
    ``threshold`` and an equality uses its ``tolerance`` interval. Without a
    bound problem or without constraints on it, the threshold stays 0.

    PoF(x) = Phi((threshold - mu(x)) / sigma(x))

    Typically used in combination with another acquisition function
    (e.g., EI * PoF) to handle black-box constraints.

    Requires a surrogate that provides uncertainty estimates (std).

    Parameters
    ----------
    obj_idx : int
        Index of the predicted constraint to evaluate. Default: 0.

    References
    ----------
    :cite:`schonlau1997pof`: Schonlau, M. (1997). Computer Experiments
    and Global Optimization (PhD thesis, University of Waterloo).
    (Earliest formulation.)

    :cite:`gelbart2014pof`: Gelbart, M. A., Snoek, J., & Adams, R. P.
    (2014). Bayesian optimization with unknown constraints. *Proceedings of
    the 30th Conference on Uncertainty in Artificial Intelligence (UAI)*.
    (Constraint-handling with independent surrogates.)
    """

    requires_uncertainty: bool = True
    # Feasibility probability has no notion of objective direction.
    direction_sensitive: bool = False

    def __init__(self, obj_idx: int = 0, reference: Any = None):
        self.obj_idx = obj_idx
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
        Compute Probability of Feasibility scores.

        Parameters
        ----------
        prediction : SurrogatePrediction
            Surrogate predictions of constraint values.
            Must have std (has_uncertainty == True).
        reference : Any
            Not used. Accepted for interface compatibility.

        Returns
        -------
        np.ndarray
            PoF scores in [0, 1]. shape: (n_samples,)
            Higher scores indicate a higher probability of feasibility.

        Raises
        ------
        TypeError
            If prediction does not contain uncertainty estimates.
        """
        if not prediction.has_uncertainty:
            raise TypeError(
                "ProbabilityOfFeasibility requires a surrogate with uncertainty "
                "estimates (prediction.std must not be None)."
            )
        assert prediction.std is not None
        mu = prediction.value[:, self.obj_idx]  # (n_samples,)
        sigma = prediction.std[:, self.obj_idx]  # (n_samples,)
        constraints = _bound_constraints(self)
        if not constraints:
            return probability_of_feasibility_kernel(mu, sigma)
        if self.obj_idx < 0 or self.obj_idx >= len(constraints):
            raise ValidationError(
                f"ProbabilityOfFeasibility obj_idx={self.obj_idx} does not name a "
                f"constraint of the bound problem ({len(constraints)} constraints)."
            )
        return _constraint_probability(mu, sigma, constraints[self.obj_idx])


class ProductOfFeasibility(PointwiseAcquisition):
    r"""Joint probability of feasibility across all constraint columns.

    Computes the product of per-constraint feasibility probabilities:

    .. math::

        \text{PoF}_{\text{joint}}(x) = \prod_{i=1}^{m}
        \Phi\!\left(\frac{0 - \mu_i(x)}{\sigma_i(x)}\right)

    where :math:`\mu_i` and :math:`\sigma_i` are the surrogate's predicted
    mean and standard deviation for the *i*-th constraint column.

    This is the standard acquisition function for constrained Bayesian
    optimisation with independent constraint surrogates
    (:cite:`letham2019constraintbo`; Eriksson & Poloczek, 2021). Use it with
    a surrogate trained on
    ``ConstraintObjectiveSet`` (which returns ``archive.g`` as ``train_y``),
    typically via ``PerObjectiveSurrogate([GP(), ...] * n_constraints)``.

    Combine this acquisition with an objective acquisition through
    ``CompositeAcquisition`` and configure the result on the optimizer.

    Requires a surrogate that provides uncertainty estimates (std).

    Notes
    -----
    Assumes constraints are independent. When constraints are strongly
    correlated, a multi-output GP with joint predictions is more accurate
    but is not required by this acquisition function.

    References
    ----------
    :cite:`letham2019constraintbo`: Letham, B., Karrer, B., Ottoni, G., &
    Bakshy, E. (2019). Constrained Bayesian optimization with noisy
    experiments. *Bayesian Analysis*, 14(2), 495-519.

    Conceptual origin also draws on Eriksson & Poloczek (2021), SCBO.
    """

    requires_uncertainty: bool = True
    # Feasibility probability has no notion of objective direction.
    direction_sensitive: bool = False

    def compute_reference(
        self, archive: Archive, rng: np.random.Generator | None = None
    ) -> Any:
        """Return None (no reference needed)."""
        return None

    def score(
        self,
        prediction: SurrogatePrediction,
        reference: Any = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """
        Compute joint probability of feasibility scores.

        Parameters
        ----------
        prediction : SurrogatePrediction
            Surrogate predictions of constraint values.
            ``prediction.value`` shape: ``(n_samples, n_constraints)``.
            Must have std (``has_uncertainty == True``).
        reference : Any
            Not used. Accepted for interface compatibility.

        Returns
        -------
        np.ndarray
            Joint PoF scores in [0, 1]. shape: ``(n_samples,)``.
            Score is 1 when all constraints are clearly satisfied,
            0 when any constraint is clearly violated.

        Raises
        ------
        TypeError
            If prediction does not contain uncertainty estimates.
        """
        if not prediction.has_uncertainty:
            raise TypeError(
                "ProductOfFeasibility requires a surrogate with uncertainty "
                "estimates (prediction.std must not be None)."
            )
        assert prediction.std is not None
        mu = prediction.value  # (n_samples, n_constraints)
        constraints = _bound_constraints(self)
        if not constraints:
            return product_of_feasibility_kernel(mu, prediction.std)
        if mu.shape[1] != len(constraints):
            raise ValidationError(
                "ProductOfFeasibility requires one predicted column per bound "
                f"constraint ({len(constraints)}), got {mu.shape[1]}."
            )
        scores = np.ones(len(mu), dtype=np.float64)
        for index, constraint in enumerate(constraints):
            scores *= _constraint_probability(
                mu[:, index], prediction.std[:, index], constraint
            )
        return scores
