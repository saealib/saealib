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
from saealib.problem.constraint import EqualityConstraint
from saealib.surrogate.prediction import SurrogatePrediction

if TYPE_CHECKING:
    from saealib.diagnostics import Diagnostic
    from saealib.population import Archive
    from saealib.problem.view import ProblemView


def _problem_constraints(problem: object) -> tuple[object, ...]:
    """Return the problem's constraints, or an empty tuple when it has none."""
    constraints = getattr(problem, "constraints", None)
    return tuple(constraints) if constraints else ()


def _bound_constraints(component: Component) -> tuple[object, ...]:
    """Return the bound problem's constraints, or an empty tuple when unbound."""
    binding = _binding_of(component)
    if binding is None:
        return ()
    return _problem_constraints(binding.problem)


def _is_zero_inequality(constraint: object) -> bool:
    return not isinstance(constraint, EqualityConstraint) and (
        float(getattr(constraint, "threshold", 0.0)) == 0.0
    )


def _all_zero_inequalities(constraints: Sequence[object]) -> bool:
    return all(_is_zero_inequality(constraint) for constraint in constraints)


def _constraint_index_error(
    owner: str, argument: str, value: object, count: int
) -> ValidationError:
    return ValidationError(
        f"{owner} {argument}={value} does not name a constraint of the bound "
        f"problem ({count} constraints)."
    )


def _prediction_column_error(owner: str, value: object, count: int) -> ValidationError:
    return ValidationError(
        f"{owner} obj_idx={value} does not name a prediction column ({count} columns)."
    )


def _check_equality_tolerance(owner: str, constraint: object) -> None:
    if isinstance(constraint, EqualityConstraint):
        tolerance = float(constraint.tolerance)
        if not tolerance > 0.0:
            raise ValidationError(
                f"{owner} cannot score an equality constraint with tolerance "
                f"{tolerance}; set a tolerance greater than 0."
            )


def _constraint_probability(
    mean: np.ndarray, std: np.ndarray, constraint: object, owner: str
) -> np.ndarray:
    """Return P(constraint is satisfied) for Gaussian predictions."""
    _check_equality_tolerance(owner, constraint)
    if isinstance(constraint, EqualityConstraint):
        tolerance = float(constraint.tolerance)
        mean = np.abs(mean)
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

    When ``constraint_idx`` is omitted and the bound problem has constraints,
    the predicted columns follow the order of the constraints: column ``i`` is
    scored with constraint ``i`` only when the prediction has one column per
    constraint. With a different number of columns, the prediction is compared
    with 0 only if every constraint is an inequality with threshold 0;
    otherwise pass ``constraint_idx`` to name the constraint to score.

    PoF(x) = Phi((threshold - mu(x)) / sigma(x))

    Typically used in combination with another acquisition function
    (e.g., EI * PoF) to handle black-box constraints.

    Requires a surrogate that provides uncertainty estimates (std).

    Parameters
    ----------
    obj_idx : int
        Index of the predicted column to evaluate. Default: 0.
    reference : Any, optional
        Fixed reference value. Not used by this acquisition.
    constraint_idx : int or None, optional
        Bound constraint to score with the predicted column at ``obj_idx``.
        Keyword-only. When omitted, the column is matched to the constraint
        of the same index only when the prediction has one column per
        constraint.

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
        """Refuse a constraint selection the bound problem cannot resolve."""
        del population_size
        owner = type(self).__name__
        constraints = _problem_constraints(problem)
        if self.obj_idx < 0:
            raise ValidationError(
                f"{owner} obj_idx={self.obj_idx} must be non-negative."
            )
        if self.constraint_idx is not None:
            if self.constraint_idx < 0 or self.constraint_idx >= len(constraints):
                raise _constraint_index_error(
                    owner, "constraint_idx", self.constraint_idx, len(constraints)
                )
            _check_equality_tolerance(owner, constraints[self.constraint_idx])
            return ()
        if not constraints or _all_zero_inequalities(constraints):
            return ()
        if self.obj_idx >= len(constraints):
            raise ValidationError(
                f"{owner} obj_idx={self.obj_idx} does not name a constraint of "
                f"the bound problem ({len(constraints)} constraints); pass "
                "constraint_idx to name the constraint to score."
            )
        _check_equality_tolerance(owner, constraints[self.obj_idx])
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
        ValidationError
            If the bound constraint cannot be resolved from the prediction
            columns, the selection is out of range, or an equality constraint
            has a non-positive tolerance.
        """
        if not prediction.has_uncertainty:
            raise TypeError(
                "ProbabilityOfFeasibility requires a surrogate with uncertainty "
                "estimates (prediction.std must not be None)."
            )
        assert prediction.std is not None
        owner = type(self).__name__
        n_columns = prediction.value.shape[1]
        if self.obj_idx < 0 or self.obj_idx >= n_columns:
            raise _prediction_column_error(owner, self.obj_idx, n_columns)
        mu = prediction.value[:, self.obj_idx]  # (n_samples,)
        sigma = prediction.std[:, self.obj_idx]  # (n_samples,)
        constraints = _bound_constraints(self)
        if not constraints:
            if self.constraint_idx is not None:
                raise _constraint_index_error(
                    owner, "constraint_idx", self.constraint_idx, 0
                )
            return probability_of_feasibility_kernel(mu, sigma)
        if self.constraint_idx is not None:
            if self.constraint_idx < 0 or self.constraint_idx >= len(constraints):
                raise _constraint_index_error(
                    owner, "constraint_idx", self.constraint_idx, len(constraints)
                )
            return _constraint_probability(
                mu, sigma, constraints[self.constraint_idx], owner
            )
        if n_columns == len(constraints):
            return _constraint_probability(mu, sigma, constraints[self.obj_idx], owner)
        if _all_zero_inequalities(constraints):
            return probability_of_feasibility_kernel(mu, sigma)
        raise ValidationError(
            f"{owner}: the prediction has {n_columns} columns but the bound "
            f"problem has {len(constraints)} constraints; pass constraint_idx "
            "to name the constraint to score."
        )


class ProductOfFeasibility(PointwiseAcquisition):
    r"""Joint probability of feasibility across all constraint columns.

    Computes the product of per-constraint feasibility probabilities:

    .. math::

        \text{PoF}_{\text{joint}}(x) = \prod_{i=1}^{m}
        \Phi\!\left(\frac{0 - \mu_i(x)}{\sigma_i(x)}\right)

    where :math:`\mu_i` and :math:`\sigma_i` are the surrogate's predicted
    mean and standard deviation for the *i*-th constraint column.

    When ``constraint_indices`` is omitted and the bound problem has
    constraints, the predicted columns follow the order of the constraints:
    column ``i`` is scored with constraint ``i`` only when the prediction has
    one column per constraint. With a different number of columns, the
    prediction is compared with 0 only if every constraint is an inequality
    with threshold 0; otherwise pass ``constraint_indices`` to name the
    constraint for each predicted column.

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
        Bound constraint indices corresponding to the prediction columns, in
        order. Keyword-only. When omitted, the columns are matched to the
        constraints in order only when the prediction has one column per
        constraint.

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

    def check_problem(
        self, problem: ProblemView, population_size: int | None
    ) -> tuple[Diagnostic, ...]:
        """Refuse a constraint selection the bound problem cannot resolve."""
        del population_size
        owner = type(self).__name__
        constraints = _problem_constraints(problem)
        if self.constraint_indices is not None:
            if not constraints:
                raise ValidationError(
                    f"{owner} constraint_indices requires a bound problem with "
                    "constraints (0 constraints)."
                )
            for index in self.constraint_indices:
                if index < 0 or index >= len(constraints):
                    raise _constraint_index_error(
                        owner, "constraint_indices", index, len(constraints)
                    )
                _check_equality_tolerance(owner, constraints[index])
            return ()
        if not constraints or _all_zero_inequalities(constraints):
            return ()
        for constraint in constraints:
            _check_equality_tolerance(owner, constraint)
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
            If the bound constraints cannot be resolved from the prediction
            columns, a selection is out of range, or an equality constraint
            has a non-positive tolerance.
        """
        if not prediction.has_uncertainty:
            raise TypeError(
                "ProductOfFeasibility requires a surrogate with uncertainty "
                "estimates (prediction.std must not be None)."
            )
        assert prediction.std is not None
        owner = type(self).__name__
        mu = prediction.value  # (n_samples, n_constraints)
        sigma = prediction.std
        n_columns = mu.shape[1]
        constraints = _bound_constraints(self)
        if self.constraint_indices is not None:
            if not constraints:
                raise ValidationError(
                    f"{owner} constraint_indices requires a bound problem with "
                    "constraints (0 constraints)."
                )
            if len(self.constraint_indices) != n_columns:
                raise ValidationError(
                    f"{owner} constraint_indices has {len(self.constraint_indices)} "
                    f"entries but the prediction has {n_columns} columns."
                )
            selected = []
            for index in self.constraint_indices:
                if index < 0 or index >= len(constraints):
                    raise _constraint_index_error(
                        owner, "constraint_indices", index, len(constraints)
                    )
                selected.append(constraints[index])
            scores = np.ones(len(mu), dtype=np.float64)
            for column, constraint in enumerate(selected):
                scores *= _constraint_probability(
                    mu[:, column], sigma[:, column], constraint, owner
                )
            return scores
        if not constraints:
            return product_of_feasibility_kernel(mu, sigma)
        if n_columns == len(constraints):
            selected = constraints
        elif _all_zero_inequalities(constraints):
            return product_of_feasibility_kernel(mu, sigma)
        else:
            raise ValidationError(
                f"{owner}: the prediction has {n_columns} columns but the bound "
                f"problem has {len(constraints)} constraints; pass "
                "constraint_indices to name the constraint for each predicted "
                "column."
            )
        scores = np.ones(len(mu), dtype=np.float64)
        for column, constraint in enumerate(selected):
            scores *= _constraint_probability(
                mu[:, column], sigma[:, column], constraint, owner
            )
        return scores
