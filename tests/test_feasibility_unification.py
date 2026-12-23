"""Tests for constraint-defined feasibility and separable cv aggregation."""

from __future__ import annotations

import numpy as np
import pytest

from saealib import (
    EqualityConstraint,
    InequalityConstraint,
    Problem,
    linear_epsilon_schedule,
)
from saealib.comparators import (
    NSGA2Comparator,
    SingleObjectiveComparator,
)
from saealib.decomposition import (
    DecompositionComparator,
    TchebycheffDecomposition,
)
from saealib.evaluators import SerialEvaluator
from saealib.execution._derivation import aggregate_violations, violation_amounts
from saealib.population import ParetoArchive, PopulationAttribute
from saealib.problem import PymooProblem
from saealib.problem.constraint import _feasible_mask

_DIM = 2


def _constraints() -> list[InequalityConstraint]:
    return [
        InequalityConstraint(lambda x: float(np.asarray(x)[0])),
        EqualityConstraint(lambda x: float(np.asarray(x)[1])),
    ]


def _problem(
    constraints: list[InequalityConstraint] | None = None,
    *,
    n_obj: int = 1,
) -> Problem:
    return Problem(
        func=lambda x: np.sum(np.asarray(x, dtype=float) ** 2) * np.ones(n_obj),
        dim=_DIM,
        n_obj=n_obj,
        direction=np.full(n_obj, -1.0),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
        constraints=_constraints() if constraints is None else constraints,
    )


def _attrs(n_constraints: int = 2, n_obj: int = 1) -> list[PopulationAttribute]:
    return [
        PopulationAttribute("x", np.float64, (_DIM,), np.nan),
        PopulationAttribute("f", np.float64, (n_obj,), np.nan),
        PopulationAttribute("g", np.float64, (n_constraints,), 0.0),
        PopulationAttribute("cv", np.float64, (), 0.0),
        PopulationAttribute("id", np.int64, (), -1),
    ]


def test_default_tolerances_follow_research_convention() -> None:
    inequality = InequalityConstraint(lambda x: 0.0)
    equality = EqualityConstraint(lambda x: 0.0)

    assert inequality.threshold == pytest.approx(0.0)
    assert equality.tolerance == pytest.approx(1e-4)
    defaults = PymooProblem.__init__.__kwdefaults__
    assert defaults is not None
    assert defaults["eq_tolerance"] == pytest.approx(1e-4)


def test_default_aggregation_sums_per_constraint_violations() -> None:
    problem = _problem()
    points = np.array(
        [
            [0.0, 0.0],
            [0.1, 1e-4],
            [-0.2, 9e-5],
            [-0.3, 2e-4],
            [5.0, -7.0],
        ]
    )
    for point in points:
        g = problem.evaluate_constraints(point)
        violations = violation_amounts(problem.constraints, g[np.newaxis, :])
        assert aggregate_violations(
            None, problem.constraints, g[np.newaxis, :], point[np.newaxis, :]
        )[0] == pytest.approx(np.sum(violations))


def test_plain_function_aggregator_uses_violations_x_and_raw_g() -> None:
    def worst_violation(violations, x, g):
        return np.max(violations, axis=1)

    problem = _problem()
    point = np.array([0.3, 5e-4])
    g = problem.evaluate_constraints(point)
    cv = aggregate_violations(
        worst_violation, problem.constraints, g[np.newaxis, :], point[np.newaxis, :]
    )[0]

    assert cv == pytest.approx(0.3)
    assert cv != float(
        aggregate_violations(
            None, problem.constraints, g[np.newaxis, :], point[np.newaxis, :]
        )[0]
    )


class _BatchProblem(Problem):
    def evaluate_batch(self, x):
        values = np.asarray(x, dtype=float)
        f = np.sum(values**2, axis=1)[:, None]
        g = np.column_stack([values[:, 0], values[:, 1]])
        return f, g


def test_batch_evaluation_returns_raw_values_and_runtime_uses_aggregator() -> None:
    problem = _BatchProblem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=_DIM,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
        constraints=_constraints(),
    )
    batch_points = np.array([[0.0, 0.0], [0.5, 1e-4], [0.5, 5e-4]])
    result = SerialEvaluator().evaluate_batch(batch_points, problem)
    assert not hasattr(result, "cv")
    np.testing.assert_allclose(result.g, batch_points)
    np.testing.assert_allclose(
        aggregate_violations(
            lambda v, x, g: 2.0 * np.sum(v, axis=1),
            problem.constraints,
            result.g,
            batch_points,
        ),
        [0.0, 1.0, 1.0008],
    )


def test_epsilon_formula_is_a_function_of_violations_x_and_raw_g() -> None:
    constraints = _constraints()
    point = np.array([0.3, 5e-5])

    def epsilon_aggregate(violations, x, g):
        del violations, x
        total = np.zeros(len(g))
        for row in range(len(g)):
            value = 0.0
            for column, constraint in enumerate(constraints):
                raw = float(g[row, column])
                if isinstance(constraint, EqualityConstraint):
                    value += abs(raw)
                else:
                    value += max(0.0, raw - constraint.threshold) ** 2
            total[row] = value
        return total

    cv = aggregate_violations(
        epsilon_aggregate, constraints, point[np.newaxis, :], point[np.newaxis, :]
    )[0]
    assert cv == pytest.approx(0.3**2 + 5e-5)
    g_rows = point[np.newaxis, :]
    assert bool(_feasible_mask(constraints, g_rows)[0]) is False
    equality_feasible = np.array([-0.1, 5e-5])
    assert (
        bool(_feasible_mask(constraints, equality_feasible[np.newaxis, :])[0]) is True
    )


def test_comparator_archive_and_decomposition_share_one_default() -> None:
    decomposition = TchebycheffDecomposition()
    archive = ParetoArchive(_attrs(), 4, direction=np.array([-1.0]))

    assert SingleObjectiveComparator().constraint_rule.eps_cv == pytest.approx(0.0)
    assert NSGA2Comparator().constraint_rule.eps_cv == pytest.approx(0.0)
    comparator = DecompositionComparator(decomposition, np.array([0.5, 0.5]))
    assert comparator.constraint_rule.eps_cv == pytest.approx(0.0)
    assert archive.eps_cv == pytest.approx(0.0)


def test_builtin_constraint_mask_matches_row_semantics_including_nan() -> None:
    constraints = [
        InequalityConstraint(lambda x: float(x[0]), threshold=0.5),
        EqualityConstraint(lambda x: float(x[1]), tolerance=0.1),
    ]
    rows = np.array(
        [
            [0.5, 0.1],
            [0.6, 0.0],
            [0.0, 0.2],
            [np.nan, 0.0],
            [0.0, np.nan],
            [np.inf, 0.0],
            [-np.inf, -np.inf],
            [0.5, -0.1],
        ]
    )
    expected = [True, False, False, True, True, False, False, True]

    np.testing.assert_array_equal(_feasible_mask(constraints, rows), expected)


def test_mask_keeps_row_loop_for_constraint_with_custom_violation() -> None:
    class _Band(InequalityConstraint):
        def violation_from_value(self, g: float) -> float:
            return max(0.0, 1.0 - g, g - 2.0)

    constraints = [_Band(lambda x: float(x[0]))]
    rows = np.array([[1.5], [0.5], [2.5], [np.nan]])

    np.testing.assert_array_equal(
        _feasible_mask(constraints, rows), [True, False, False, True]
    )


def test_schedule_helper_stays_public() -> None:
    schedule = linear_epsilon_schedule(0.4, 4)
    assert schedule(0) == pytest.approx(0.4)
    assert schedule(4) == pytest.approx(0.0)


def test_mask_counts_nan_and_negative_user_violation_as_infeasible() -> None:
    class _Invalid(InequalityConstraint):
        def violation_from_value(self, g: float) -> float:
            if g > 1.0:
                return float("nan")
            if g > 0.0:
                return -1.0
            return 0.0

    constraints = [_Invalid(lambda x: float(x[0]))]
    rows = np.array([[2.0], [0.5], [-1.0], [0.0]])
    np.testing.assert_array_equal(
        _feasible_mask(constraints, rows), [False, False, True, True]
    )
