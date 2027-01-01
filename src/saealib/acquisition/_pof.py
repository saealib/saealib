"""Probability of Feasibility (PoF) acquisition function module."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from saealib._public_module import _publish_public_module
from saealib.acquisition._kernels import (
    probability_of_feasibility_kernel,
    product_of_feasibility_kernel,
)
from saealib.acquisition.base import PointwiseAcquisition
from saealib.component._bindings import _binding_of
from saealib.component.base import Component
from saealib.exceptions import ValidationError
from saealib.problem.constraint import _feasible_intervals
from saealib.surrogate._prediction import (
    _OBJECTIVE_TARGET,
    _SCORE_TARGET,
    SurrogatePrediction,
    _stored_kind,
)

if TYPE_CHECKING:
    from saealib.diagnostics import Diagnostic
    from saealib.population import Archive
    from saealib.problem._view import ProblemView


def _bound_constraints(component: Component) -> tuple[Any, ...]:
    binding = _binding_of(component)
    if binding is None or binding.problem is None:
        return ()
    return tuple(binding.problem.constraints or ())


_DEFAULT_INTERVALS: tuple[tuple[float, float], ...] = ((-np.inf, 0.0),)
_LABEL_ADVICE = (
    "Use a classification model for feasibility with acquisition.MeanPrediction "
    "or train a regression surrogate on "
    "surrogate.training_set.ConstraintObjective."
)


def _refuse_labels(kind: str | None) -> None:
    if kind == _SCORE_TARGET:
        raise ValidationError(
            "the surrogate predicts labels or ranks, not constraint values. "
            + _LABEL_ADVICE
        )


def _refuse_objectives(kind: str | None, argument: str) -> None:
    if kind == _OBJECTIVE_TARGET:
        raise ValidationError(
            "the surrogate predicts objective values, not the constraints. Train it "
            "on surrogate.training_set.ConstraintObjective, read the quantity that "
            f"holds the constraints, or pass {argument} if the predicted objective "
            "is itself constrained"
        )


def _kind_of(prediction: SurrogatePrediction) -> str | None:
    return _stored_kind(prediction.quantities[prediction._main])


def _intervals_for_columns(
    constraints: Sequence[Any],
) -> list[tuple[tuple[float, float], ...]]:
    """Return checked intervals per column, reading each distinct constraint once."""
    cached: dict[int, tuple[tuple[float, float], ...]] = {}
    columns: list[tuple[tuple[float, float], ...]] = []
    for item in constraints:
        key = id(item)
        if key not in cached:
            cached[key] = _feasible_intervals(item)
        columns.append(cached[key])
    return columns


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
        elif lower == -upper:
            absolute = np.abs(mean)
            part = np.maximum(
                0.0,
                probability_of_feasibility_kernel(absolute, std, upper)
                - probability_of_feasibility_kernel(absolute, std, -upper),
            )
        else:
            direct = probability_of_feasibility_kernel(
                mean, std, upper
            ) - probability_of_feasibility_kernel(mean, std, lower)
            mirrored = probability_of_feasibility_kernel(
                -mean, std, -lower
            ) - probability_of_feasibility_kernel(-mean, std, -upper)
            part = np.maximum(0.0, np.where(mean <= lower, mirrored, direct))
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
    single point is refused, as an equality with tolerance 0 is. Predictions of
    labels or ranks are refused; use a classification model with
    ``MeanPrediction`` instead. With constraints, objective predictions are
    refused unless ``constraint_idx`` names the constraint that is predicted.

    Typically used in combination with another acquisition function
    (e.g., EI * PoF) to handle black-box constraints.

    Requires a surrogate that provides uncertainty estimates (std).

    Parameters
    ----------
    obj_idx : int or None, optional
        Index of the predicted column to evaluate. Default: None, which reads
        column 0; an explicit 0 counts as given. When ``constraint_idx`` is
        given and the prediction has two or more columns, ``obj_idx`` must be
        given too.
    constraint_idx : int or None, optional
        Index of the problem's constraint that the column predicts. When
        omitted, the surrogate must predict one column per constraint, in the
        order of the constraints, or exactly one column when all constraints
        have the same feasible intervals; any other number of columns is
        refused, and pass ``constraint_idx`` and ``obj_idx`` to read a chosen
        column. A prediction of objective values needs this argument when the
        problem has constraints, because the predicted objective is otherwise
        not known to be constrained.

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

    accepts = ("objective", "constraint")
    requires_uncertainty = True
    # Feasibility probability has no notion of objective direction.
    direction_sensitive: bool = False

    def __init__(
        self,
        obj_idx: int | None = None,
        reference: Any = None,
        *,
        constraint_idx: int | None = None,
    ):
        self._obj_idx_given = obj_idx is not None
        self.obj_idx = 0 if obj_idx is None else obj_idx
        self.reference = reference
        self.constraint_idx = constraint_idx

    def check_problem(
        self, problem: ProblemView, population_size: int | None
    ) -> tuple[Diagnostic, ...]:
        """Refuse a constraint selection that does not fit the problem."""
        if self.obj_idx < 0:
            raise ValidationError(f"obj_idx must be at least 0, got {self.obj_idx}")
        _check_probability_intervals(
            self._check_columns(tuple(problem.constraints or ()), None, None)
        )
        return ()

    def _check_columns(
        self, constraints: tuple[Any, ...], kind: str | None, n_columns: int | None
    ) -> tuple[tuple[float, float], ...]:
        """Return the feasible intervals of the column read, or refuse it."""
        constraints = tuple(constraints)
        _refuse_labels(kind)
        if self.constraint_idx is not None:
            if n_columns is not None and n_columns >= 2 and not self._obj_idx_given:
                raise ValidationError(
                    f"constraint_idx selects a constraint and the prediction has "
                    f"{n_columns} columns; pass obj_idx to name the column "
                    "(obj_idx=0 reads the first column)"
                )
            selected = _named_constraints(
                constraints, [self.constraint_idx], None, "constraint_idx"
            )
            return _feasible_intervals(selected[0])
        if not constraints:
            return _DEFAULT_INTERVALS
        _refuse_objectives(kind, "constraint_idx")
        if n_columns is None or n_columns == len(constraints):
            if self.obj_idx < len(constraints):
                return _feasible_intervals(constraints[self.obj_idx])
            raise ValidationError(
                f"predicted column {self.obj_idx} does not say which of the "
                f"{len(constraints)} constraints it holds; pass constraint_idx and "
                "obj_idx to name the constraint and the column"
            )
        if n_columns == 1:
            columns = _intervals_for_columns(constraints)
            if len(set(columns)) == 1:
                return columns[0]
        raise ValidationError(
            f"the surrogate predicts {n_columns} columns for {len(constraints)} "
            "constraints; pass constraint_idx and obj_idx to name the constraint "
            "and the column, or use one column for constraints with the same "
            "feasible intervals"
        )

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
            If the prediction holds labels or unnamed objective values with
            constraints, the column or constraint selection does not fit, its
            feasible intervals are unusable, or they disagree with its
            ``violation_from_value()``.
        """
        if not prediction.has_uncertainty:
            raise TypeError(
                "acquisition.ProbabilityOfFeasibility "
                "requires a surrogate with uncertainty "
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
            mu,
            sigma,
            self._check_columns(
                _bound_constraints(self), _kind_of(prediction), n_columns
            ),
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
    Predictions of labels or ranks are refused; use a classification model with
    ``MeanPrediction`` instead. With constraints, objective predictions are
    refused unless ``constraint_indices`` names the constraint of each column.
    One column for several constraints is refused, even when their intervals
    agree; use ``ProbabilityOfFeasibility`` there.

    This is the standard acquisition function for constrained Bayesian
    optimisation with independent constraint surrogates
    (:cite:`letham2019constraintbo`; Eriksson & Poloczek, 2021). Use it with
    a surrogate trained on
    ``ConstraintObjective`` (which returns ``archive.g`` as ``train_y``),
    typically via ``PerObjective([GP(), ...] * n_constraints)``.

    Combine this acquisition with an objective acquisition through
    ``Composite`` and configure the result on the optimizer.

    Requires a surrogate that provides uncertainty estimates (std).

    Parameters
    ----------
    constraint_indices : sequence of int or None, optional
        Index of the problem's constraint that each column predicts. When
        omitted, the surrogate must predict one column per constraint, in the
        order of the constraints. A prediction of objective values needs this
        argument when the problem has constraints, because the predicted
        objective is otherwise not known to be constrained.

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

    accepts = ("objective", "constraint")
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
        intervals = self._check_columns(tuple(problem.constraints or ()), None, None)
        for item in intervals or ():
            _check_probability_intervals(item)
        return ()

    def _check_columns(
        self, constraints: tuple[Any, ...], kind: str | None, n_columns: int | None
    ) -> list[tuple[tuple[float, float], ...]] | None:
        """Return the feasible intervals per column, or refuse the prediction."""
        constraints = tuple(constraints)
        _refuse_labels(kind)
        if self.constraint_indices is not None:
            named = _named_constraints(
                constraints, self.constraint_indices, n_columns, "constraint_indices"
            )
            return _intervals_for_columns(named)
        if not constraints:
            return None
        _refuse_objectives(kind, "constraint_indices")
        if n_columns is not None and n_columns != len(constraints):
            raise ValidationError(
                f"the surrogate predicts {n_columns} columns for {len(constraints)} "
                "constraints; pass constraint_indices to name the constraint of each "
                "column, or use acquisition.ProbabilityOfFeasibility for one column "
                "that combines constraints with the same feasible intervals"
            )
        return _intervals_for_columns(constraints)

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
            If the prediction holds labels or unnamed objective values with
            constraints, the columns do not fit the constraints, its feasible
            intervals are unusable, or they disagree with its
            ``violation_from_value()``.
        """
        if not prediction.has_uncertainty:
            raise TypeError(
                "acquisition.ProductOfFeasibility "
                "requires a surrogate with uncertainty "
                "estimates (prediction.std must not be None)."
            )
        assert prediction.std is not None
        mu = prediction.value  # (n_samples, n_constraints)
        sigma = prediction.std
        intervals = self._check_columns(
            _bound_constraints(self), _kind_of(prediction), mu.shape[1]
        )
        if intervals is None:
            return product_of_feasibility_kernel(mu, sigma)
        scores = np.ones(len(mu), dtype=np.float64)
        for column, item in enumerate(intervals):
            scores *= _probability(mu[:, column], sigma[:, column], item)
        return scores


_publish_public_module(
    "saealib.acquisition",
    [
        ProbabilityOfFeasibility,
        ProductOfFeasibility,
    ],
)
