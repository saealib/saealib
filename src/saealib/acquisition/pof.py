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
from saealib.component.base import Component
from saealib.exceptions import ValidationError
from saealib.problem.constraint import EqualityConstraint, InequalityConstraint
from saealib.surrogate.prediction import SurrogatePrediction

if TYPE_CHECKING:
    from saealib.diagnostics import Diagnostic
    from saealib.population import Archive
    from saealib.problem.view import ProblemView


def _bound_constraints(component: Component) -> tuple[Any, ...]:
    binding = _binding_of(component)
    return () if binding is None else tuple(binding.problem.constraints or ())


def _constraints_for_columns(
    constraints: tuple[Any, ...],
    selection: Sequence[int] | None,
    n_columns: int | None,
    argument: str,
) -> list[Any] | None:
    """Return one constraint per predicted column, or ``None`` without constraints.

    ``n_columns`` is ``None`` while the number of predicted columns is unknown.
    """
    if selection is not None:
        for index in selection:
            if not 0 <= index < len(constraints):
                raise ValidationError(
                    f"{argument} names constraint {index}, but the problem has "
                    f"{len(constraints)} constraints"
                )
        if n_columns is not None and len(selection) != n_columns:
            raise ValidationError(
                f"{argument} names {len(selection)} constraints for {n_columns} "
                "predicted columns"
            )
        return [constraints[index] for index in selection]
    if not constraints:
        return None
    if n_columns is not None and n_columns != len(constraints):
        raise ValidationError(
            f"the surrogate predicts {n_columns} columns for {len(constraints)} "
            f"constraints; pass {argument} to name the constraint of each column"
        )
    return list(constraints)


def _check_violation_override(constraint: Any) -> None:
    method = constraint.__class__.violation_from_value
    if method is InequalityConstraint.violation_from_value:
        return
    if method is EqualityConstraint.violation_from_value:
        return
    raise ValidationError(
        f"constraint {constraint.__class__.__name__} overrides violation_from_value; "
        "rewrite it as an inequality g <= threshold"
    )


def _check_tolerance(constraint: Any) -> None:
    if isinstance(constraint, EqualityConstraint) and not constraint.tolerance > 0:
        raise ValidationError(
            "the probability of satisfying an equality constraint with tolerance 0 "
            "is always 0; set a tolerance greater than 0"
        )


def _check_constraint(constraint: Any) -> None:
    _check_violation_override(constraint)
    _check_tolerance(constraint)


def _probability(mean: np.ndarray, std: np.ndarray, constraint: Any) -> np.ndarray:
    _check_constraint(constraint)
    if isinstance(constraint, EqualityConstraint):
        # The interval is symmetric; the positive side keeps the difference of
        # the two probabilities from cancelling to 0.
        mean, tolerance = np.abs(mean), constraint.tolerance
        return np.maximum(
            0.0,
            probability_of_feasibility_kernel(mean, std, tolerance)
            - probability_of_feasibility_kernel(mean, std, -tolerance),
        )
    return probability_of_feasibility_kernel(mean, std, constraint.threshold)


class ProbabilityOfFeasibility(PointwiseAcquisition):
    """
    Probability of Feasibility (PoF) acquisition function.

    Estimates the probability that a candidate satisfies a constraint
    g(x) <= threshold, using a regression surrogate that predicts the constraint
    value. Predictions of labels or ranks are not read; use
    :class:`~saealib.acquisition.MeanPrediction` for those.

    PoF(x) = Phi((threshold - mu(x)) / sigma(x))

    Typically used in combination with another acquisition function
    (e.g., EI * PoF) to handle black-box constraints.

    Requires a surrogate that provides uncertainty estimates (std). A constraint
    whose class overrides
    :meth:`~saealib.InequalityConstraint.violation_from_value` is refused; rewrite
    it as g <= threshold.

    Parameters
    ----------
    obj_idx : int
        Index of the predicted column to evaluate. Default: 0.
    constraint_idx : int or None, optional
        Index of the problem's constraint that the column predicts. When
        omitted, the surrogate must predict one column per constraint, in the
        order of the constraints.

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

    reads = ("objective", "constraint")
    requires_uncertainty = True
    # Feasibility probability has no notion of objective direction.
    direction_sensitive: bool = False

    def __init__(
        self,
        obj_idx: int = 0,
        reference: Any = None,
        *,
        constraint_idx: int | None = None,
    ):
        self.obj_idx = obj_idx
        self.reference = reference
        self.constraint_idx = constraint_idx

    def check_problem(
        self, problem: ProblemView, population_size: int | None
    ) -> tuple[Diagnostic, ...]:
        """Refuse a constraint selection that does not fit the problem."""
        if self.obj_idx < 0:
            raise ValidationError(f"obj_idx must be at least 0, got {self.obj_idx}")
        self._constraint(tuple(problem.constraints or ()), None)
        return ()

    def _constraint(
        self, constraints: tuple[Any, ...], n_columns: int | None
    ) -> Any | None:
        if self.constraint_idx is not None:
            selected = _constraints_for_columns(
                constraints, [self.constraint_idx], None, "constraint_idx"
            )
            constraint = None if selected is None else selected[0]
        else:
            selected = _constraints_for_columns(
                constraints, None, n_columns, "constraint_idx"
            )
            if selected is None:
                return None
            if self.obj_idx >= len(selected):
                raise ValidationError(
                    f"obj_idx {self.obj_idx} has no constraint at the same position; "
                    "pass constraint_idx to name the constraint it predicts"
                )
            constraint = selected[self.obj_idx]
        if constraint is not None:
            _check_constraint(constraint)
        return constraint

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
        ValidationError
            If the constraint a predicted column stands for cannot be determined.
        """
        if not prediction.has_uncertainty:
            raise TypeError(
                "ProbabilityOfFeasibility requires a surrogate with uncertainty "
                "estimates (prediction.std must not be None)."
            )
        assert prediction.std is not None
        n_columns = prediction.value.shape[1]
        if not 0 <= self.obj_idx < n_columns:
            raise ValidationError(
                f"obj_idx {self.obj_idx} is not one of the {n_columns} predicted "
                "columns"
            )
        mu = prediction.value[:, self.obj_idx]  # (n_samples,)
        sigma = prediction.std[:, self.obj_idx]  # (n_samples,)
        constraint = self._constraint(_bound_constraints(self), n_columns)
        if constraint is None:
            return probability_of_feasibility_kernel(mu, sigma)
        return _probability(mu, sigma, constraint)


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
    a regression surrogate trained on
    ``ConstraintObjectiveSet`` (which returns ``archive.g`` as ``train_y``),
    typically via ``PerObjectiveSurrogate([GP(), ...] * n_constraints)``.
    Predictions of labels or ranks are not read; use
    :class:`~saealib.acquisition.MeanPrediction` for those.

    Combine this acquisition with an objective acquisition through
    ``CompositeAcquisition`` and configure the result on the optimizer.

    Requires a surrogate that provides uncertainty estimates (std). A constraint
    whose class overrides
    :meth:`~saealib.InequalityConstraint.violation_from_value` is refused; rewrite
    it as g <= threshold.

    Parameters
    ----------
    constraint_indices : sequence of int or None, optional
        Index of the problem's constraint that each column predicts. When
        omitted, the surrogate must predict one column per constraint, in the
        order of the constraints.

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

    reads = ("objective", "constraint")
    requires_uncertainty = True
    # Feasibility probability has no notion of objective direction.
    direction_sensitive: bool = False

    def __init__(self, *, constraint_indices: Sequence[int] | None = None):
        self.constraint_indices = (
            None if constraint_indices is None else tuple(constraint_indices)
        )

    def check_problem(
        self, problem: ProblemView, population_size: int | None
    ) -> tuple[Diagnostic, ...]:
        """Refuse a constraint selection that does not fit the problem."""
        constraints = _constraints_for_columns(
            tuple(problem.constraints or ()),
            self.constraint_indices,
            None,
            "constraint_indices",
        )
        for constraint in constraints or ():
            _check_constraint(constraint)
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
        ValidationError
            If the constraint a predicted column stands for cannot be determined.
        """
        if not prediction.has_uncertainty:
            raise TypeError(
                "ProductOfFeasibility requires a surrogate with uncertainty "
                "estimates (prediction.std must not be None)."
            )
        assert prediction.std is not None
        mu = prediction.value  # (n_samples, n_constraints)
        sigma = prediction.std
        constraints = _constraints_for_columns(
            _bound_constraints(self),
            self.constraint_indices,
            mu.shape[1],
            "constraint_indices",
        )
        if constraints is None:
            return product_of_feasibility_kernel(mu, sigma)
        scores = np.ones(len(mu), dtype=np.float64)
        for column, constraint in enumerate(constraints):
            scores *= _probability(mu[:, column], sigma[:, column], constraint)
        return scores
