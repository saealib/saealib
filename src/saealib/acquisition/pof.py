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
from saealib.problem.constraint import _feasible_intervals
from saealib.surrogate.prediction import SurrogatePrediction

if TYPE_CHECKING:
    from saealib.diagnostics import Diagnostic
    from saealib.population import Archive
    from saealib.problem.view import ProblemView


def _bound_constraints(component: Component) -> tuple[Any, ...]:
    binding = _binding_of(component)
    if binding is None or binding.problem is None:
        return ()
    return tuple(binding.problem.constraints or ())


_DEFAULT_INTERVALS: tuple[tuple[float, float], ...] = ((-np.inf, 0.0),)


def _named_constraints(
    constraints: tuple[Any, ...],
    selection: Sequence[int],
    n_columns: int | None,
    argument: str,
) -> list[Any]:
    """Return the constraints ``selection`` names, one per predicted column."""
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


def _check_probability_intervals(
    intervals: tuple[tuple[float, float], ...],
) -> None:
    if all(lower == upper for lower, upper in intervals):
        raise ValidationError(
            "every feasible interval is a single point, as for an equality "
            "constraint with tolerance 0, so the probability of satisfying the "
            "constraint is always 0; set a tolerance greater than 0"
        )


def _probability(
    mean: np.ndarray, std: np.ndarray, intervals: tuple[tuple[float, float], ...]
) -> np.ndarray:
    _check_probability_intervals(intervals)
    result: np.ndarray | None = None
    for lower, upper in intervals:
        if np.isneginf(lower):
            part = probability_of_feasibility_kernel(mean, std, upper)
        elif np.isposinf(upper):
            part = probability_of_feasibility_kernel(-mean, std, -lower)
        else:
            # Measured from the centre, the positive side keeps the difference of
            # the two probabilities from cancelling to 0.
            centre, half = (lower + upper) / 2.0, (upper - lower) / 2.0
            shifted = np.abs(mean - centre)
            part = np.maximum(
                0.0,
                probability_of_feasibility_kernel(shifted, std, half)
                - probability_of_feasibility_kernel(shifted, std, -half),
            )
        result = part if result is None else result + part
    assert result is not None
    return result


class ProbabilityOfFeasibility(PointwiseAcquisition):
    """
    Probability of Feasibility (PoF) acquisition function.

    Estimates the probability that a candidate satisfies a constraint, using a
    surrogate model that predicts the constraint value and the constraint's
    feasible intervals of that value. For a single inequality
    g(x) <= threshold the score is

    PoF(x) = Phi((threshold - mu(x)) / sigma(x))

    and for several disjoint intervals the probabilities are summed. A
    constraint class that overrides ``violation_from_value()`` must also state
    ``feasible_intervals()``. A constraint whose every feasible interval is a
    single point is refused, as an equality with tolerance 0 is.

    Typically used in combination with another acquisition function
    (e.g., EI * PoF) to handle black-box constraints.

    Requires a surrogate that provides uncertainty estimates (std).

    Parameters
    ----------
    obj_idx : int
        Index of the predicted column to evaluate. Default: 0.
    constraint_idx : int or None, optional
        Index of the problem's constraint that the column predicts. When
        omitted, the surrogate must predict one column per constraint, in the
        order of the constraints. Constraints whose feasible intervals are all
        ``(-inf, 0)`` need no such match.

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

    reads = ("objective", "score", "constraint")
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
        _check_probability_intervals(
            self._intervals(tuple(problem.constraints or ()), None)
        )
        return ()

    def _intervals(
        self, constraints: tuple[Any, ...], n_columns: int | None
    ) -> tuple[tuple[float, float], ...]:
        if self.constraint_idx is not None:
            selected = _named_constraints(
                constraints, [self.constraint_idx], None, "constraint_idx"
            )
            return _feasible_intervals(selected[0])
        if not constraints:
            return _DEFAULT_INTERVALS
        intervals = tuple(_feasible_intervals(item) for item in constraints)
        if all(item == _DEFAULT_INTERVALS for item in intervals):
            return _DEFAULT_INTERVALS
        if n_columns is not None and n_columns != len(constraints):
            raise ValidationError(
                f"the surrogate predicts {n_columns} columns for {len(constraints)} "
                "constraints; pass constraint_idx to name the constraint of each "
                "column"
            )
        if self.obj_idx >= len(constraints):
            raise ValidationError(
                f"obj_idx {self.obj_idx} has no constraint at the same position; "
                "pass constraint_idx to name the constraint it predicts"
            )
        return intervals[self.obj_idx]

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
            If the constraint a predicted column stands for cannot be determined,
            its feasible intervals are unusable, or they disagree with its
            ``violation_from_value()``.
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
        return _probability(
            mu, sigma, self._intervals(_bound_constraints(self), n_columns)
        )


class ProductOfFeasibility(PointwiseAcquisition):
    r"""Joint probability of feasibility across all constraint columns.

    Computes the product of per-constraint feasibility probabilities:

    .. math::

        \text{PoF}_{\text{joint}}(x) = \prod_{i=1}^{m}
        \Phi\!\left(\frac{\mathrm{threshold}_i - \mu_i(x)}{\sigma_i(x)}\right)

    where :math:`\mu_i` and :math:`\sigma_i` are the surrogate's predicted
    mean and standard deviation for the *i*-th constraint column. For a general
    constraint, each column uses its constraint's feasible intervals and sums
    the probabilities over them. A constraint class that overrides
    ``violation_from_value()`` must also state ``feasible_intervals()``.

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
        Index of the problem's constraint that each column predicts. When
        omitted, the surrogate must predict one column per constraint, in the
        order of the constraints. Constraints whose feasible intervals are all
        ``(-inf, 0)`` need no such match.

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

    reads = ("objective", "score", "constraint")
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
        intervals = self._intervals(tuple(problem.constraints or ()), None)
        for item in intervals or ():
            _check_probability_intervals(item)
        return ()

    def _intervals(
        self, constraints: tuple[Any, ...], n_columns: int | None
    ) -> list[tuple[tuple[float, float], ...]] | None:
        if self.constraint_indices is not None:
            named = _named_constraints(
                constraints, self.constraint_indices, n_columns, "constraint_indices"
            )
            return [_feasible_intervals(item) for item in named]
        if not constraints:
            return None
        intervals = [_feasible_intervals(item) for item in constraints]
        if all(item == _DEFAULT_INTERVALS for item in intervals):
            return None
        if n_columns is not None and n_columns != len(constraints):
            raise ValidationError(
                f"the surrogate predicts {n_columns} columns for {len(constraints)} "
                "constraints; pass constraint_indices to name the constraint of each "
                "column"
            )
        return intervals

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
            If the constraint a predicted column stands for cannot be determined,
            its feasible intervals are unusable, or they disagree with its
            ``violation_from_value()``.
        """
        if not prediction.has_uncertainty:
            raise TypeError(
                "ProductOfFeasibility requires a surrogate with uncertainty "
                "estimates (prediction.std must not be None)."
            )
        assert prediction.std is not None
        mu = prediction.value  # (n_samples, n_constraints)
        sigma = prediction.std
        intervals = self._intervals(_bound_constraints(self), mu.shape[1])
        if intervals is None:
            return product_of_feasibility_kernel(mu, sigma)
        scores = np.ones(len(mu), dtype=np.float64)
        for column, item in enumerate(intervals):
            scores *= _probability(mu[:, column], sigma[:, column], item)
        return scores
