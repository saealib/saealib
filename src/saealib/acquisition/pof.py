"""Probability of Feasibility (PoF) acquisition function module."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from saealib.acquisition._kernels import (
    probability_of_feasibility_kernel,
    product_of_feasibility_kernel,
)
from saealib.acquisition.base import PointwiseAcquisition
from saealib.component._bindings import _binding_of
from saealib.exceptions import ValidationError
from saealib.problem.constraint import EqualityConstraint
from saealib.surrogate.prediction import SurrogatePrediction

if TYPE_CHECKING:
    from saealib.population import Archive


def _constraints(source):
    binding = _binding_of(source)
    problem = source if binding is None else binding.problem
    constraints = getattr(problem, "constraints", None)
    return tuple(constraints) if constraints else ()


def _resolve(constraints, selection, columns, owner):
    argument = (
        "constraint_idx" if owner.startswith("Probability") else "constraint_indices"
    )
    if selection is None:
        if not constraints or all(
            not isinstance(c, EqualityConstraint) and not getattr(c, "threshold", 0.0)
            for c in constraints
        ):
            return None
        if columns is not None and columns != len(constraints):
            raise ValidationError(
                f"{owner}: {columns} columns do not match {len(constraints)} "
                f"constraints; pass {argument}."
            )
        indices = range(len(constraints))
    elif isinstance(selection, (int, np.integer)):
        indices = [int(selection)]
    else:
        if not constraints:
            raise ValidationError(f"{owner}: {argument} needs bound constraints.")
        if columns is not None and len(selection) != columns:
            raise ValidationError(f"{owner}: {argument} length != {columns}.")
        indices = list(selection)
    selected = []
    for index in indices:
        if index < 0 or index >= len(constraints):
            raise ValidationError(f"{owner}: {argument} {index} is not bound.")
        selected.append(constraints[index])
    for constraint in selected:
        if isinstance(constraint, EqualityConstraint) and not constraint.tolerance > 0:
            raise ValidationError(f"{owner}: set a tolerance for equality constraints.")
    return selected


def _product(mean, std, constraints):
    kernel = probability_of_feasibility_kernel
    if constraints is None:
        return product_of_feasibility_kernel(mean, std)
    scores = np.ones(mean.shape[0], dtype=np.float64)
    for column, constraint in enumerate(constraints):
        mu, sigma = mean[:, column], std[:, column]
        if isinstance(constraint, EqualityConstraint):
            tol = float(constraint.tolerance)
            mu = np.abs(mu)
            p = np.maximum(0.0, kernel(mu, sigma, tol) - kernel(mu, sigma, -tol))
        else:
            p = kernel(mu, sigma, float(getattr(constraint, "threshold", 0.0)))
        scores *= p
    return scores


class ProbabilityOfFeasibility(PointwiseAcquisition):
    """
    Probability of Feasibility (PoF) acquisition function.

    Estimates the probability that a candidate satisfies a constraint
    g(x) <= threshold, using a surrogate model that predicts the constraint value.

    PoF(x) = Phi((threshold - mu(x)) / sigma(x))

    Typically used in combination with another acquisition function
    (e.g., EI * PoF) to handle black-box constraints.

    Requires a surrogate that provides uncertainty estimates (std).

    Parameters
    ----------
    obj_idx : int
        Index of the predicted column to evaluate. Default: 0.
    constraint_idx : int or None, optional
        Bound constraint for ``obj_idx`` (keyword-only); if omitted, map
        columns one-to-one only, else zero-threshold inequalities compare
        with 0 and others raise ``ValidationError``.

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

    def __init__(self, obj_idx=0, reference=None, *, constraint_idx=None):
        self.obj_idx = obj_idx
        self.reference = reference
        self.constraint_idx = constraint_idx

    def check_problem(self, problem, population_size):
        """Refuse a constraint selection the bound problem cannot resolve."""
        del population_size
        owner = type(self).__name__
        if self.obj_idx < 0:
            raise ValidationError(
                f"{owner} obj_idx={self.obj_idx} must be non-negative."
            )
        constraints = _constraints(problem)
        if self.constraint_idx is not None:
            _resolve(constraints, self.constraint_idx, None, owner)
            return ()
        resolved = _resolve(constraints, None, None, owner)
        if resolved is not None and self.obj_idx >= len(resolved):
            raise ValidationError(
                f"{owner}: obj_idx={self.obj_idx} needs constraint_idx."
            )
        return ()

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
        owner = type(self).__name__
        n = prediction.value.shape[1]
        if self.obj_idx < 0 or self.obj_idx >= n:
            raise ValidationError(
                f"{owner} obj_idx={self.obj_idx} is not a prediction column."
            )
        constraints = _resolve(_constraints(self), self.constraint_idx, n, owner)
        if constraints is not None and self.constraint_idx is None:
            constraints = [constraints[self.obj_idx]]
        mu, sigma = (
            prediction.value[:, [self.obj_idx]],
            prediction.std[:, [self.obj_idx]],
        )
        return _product(mu, sigma, constraints)


class ProductOfFeasibility(PointwiseAcquisition):
    r"""Joint probability of feasibility across all constraint columns.

    Computes the product of per-constraint feasibility probabilities:

    .. math::

        \text{PoF}_{\text{joint}}(x) = \prod_{i=1}^{m}
        \Phi\!\left(\frac{\mathrm{threshold}_i - \mu_i(x)}{\sigma_i(x)}\right)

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

    Parameters
    ----------
    constraint_indices : sequence of int or None, optional
        Bound constraints for prediction columns in order (keyword-only); if
        omitted, map columns one-to-one only, else zero-threshold inequalities
        compare with 0 and others raise ``ValidationError``.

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

    def __init__(self, *, constraint_indices: Sequence[int] | None = None):
        self.constraint_indices = (
            None if constraint_indices is None else tuple(constraint_indices)
        )

    def check_problem(self, problem, population_size):
        """Refuse a constraint selection the bound problem cannot resolve."""
        del population_size
        owner = type(self).__name__
        _resolve(_constraints(problem), self.constraint_indices, None, owner)
        return ()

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
        owner = type(self).__name__
        mu = prediction.value  # (n_samples, n_constraints)
        constraints = _resolve(
            _constraints(self), self.constraint_indices, mu.shape[1], owner
        )
        return _product(mu, prediction.std, constraints)
