"""Tests for constraint-defined feasibility and separable cv aggregation."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from saealib import (
    EpsilonConstraintHandler,
    EqualityConstraint,
    InequalityConstraint,
    Problem,
    StaticToleranceHandler,
    linear_epsilon_schedule,
)
from saealib.comparators import (
    FeasibilityFirst,
    NSGA2Comparator,
    SingleObjectiveComparator,
)
from saealib.decomposition import (
    DecompositionComparator,
    TchebycheffDecomposition,
)
from saealib.evaluators import SerialEvaluator
from saealib.population import ParetoArchive, PopulationAttribute
from saealib.problem import PymooProblem, sum_violation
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
    cv_aggregator=None,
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
        cv_aggregator=cv_aggregator,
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
    assert inspect.signature(PymooProblem.__init__).parameters[
        "eq_tolerance"
    ].default == pytest.approx(1e-4)


def test_default_aggregation_is_bit_identical_to_the_static_handler() -> None:
    problem = _problem()
    handler = StaticToleranceHandler()
    points = [
        np.array([0.0, 0.0]),
        np.array([0.1, 1e-4]),
        np.array([-0.2, 9e-5]),
        np.array([-0.3, 2e-4]),
        np.array([5.0, -7.0]),
    ]

    for point in points:
        g, cv = problem.evaluate_constraints(point)
        assert cv == handler.compute_cv(problem.constraints, point, g)
        assert cv == sum_violation(problem.constraints, point, g)

    explicit = _problem(cv_aggregator=sum_violation)
    for point in points:
        _, cv = explicit.evaluate_constraints(point)
        assert cv == problem.evaluate_constraints(point)[1]


def test_plain_function_aggregator_replaces_the_handler_aggregation() -> None:
    def worst_violation(constraints, x, g) -> float:
        return max(
            (c.violation_from_value(float(gi)) for gi, c in zip(g, constraints)),
            default=0.0,
        )

    problem = _problem(cv_aggregator=worst_violation)
    point = np.array([0.3, 5e-4])

    _, cv = problem.evaluate_constraints(point)

    assert cv == pytest.approx(0.3)
    assert cv == worst_violation(problem.constraints, point, point)
    assert cv != StaticToleranceHandler().compute_cv(problem.constraints, point, point)


class _BatchProblem(Problem):
    def evaluate_batch(self, x):
        values = np.asarray(x, dtype=float)
        f = np.sum(values**2, axis=1)[:, None]
        g = np.column_stack([values[:, 0], values[:, 1]])
        return f, g


def test_batch_evaluation_uses_the_configured_aggregator() -> None:
    def doubled(constraints, x, g) -> float:
        return 2.0 * sum_violation(constraints, x, g)

    problems = [
        _problem(cv_aggregator=doubled),
        _problem(cv_aggregator=doubled),
    ]
    batch_points = np.array([[0.0, 0.0], [0.5, 1e-4], [0.5, 5e-4]])
    problems[0] = _BatchProblem(
        func=lambda x: np.sum(np.asarray(x, dtype=float) ** 2),
        dim=_DIM,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
        constraints=_constraints(),
        cv_aggregator=doubled,
    )

    result = SerialEvaluator().evaluate_batch(batch_points, problems[0])

    expected = [
        doubled(problems[0].constraints, point, np.array([point[0], point[1]]))
        for point in batch_points
    ]
    np.testing.assert_array_equal(result.cv, np.asarray(expected, dtype=float))


_BOUNDARY_ROWS = np.array(
    [
        [0.0, 0.0],
        [0.0, 1e-4],
        [0.0, 1.0001e-4],
        [-1e-12, 0.0],
        [1e-12, 0.0],
        [-0.5, -1e-4],
    ]
)
_BOUNDARY_FEASIBLE = np.array([True, True, False, True, False, True])
_BOUNDARY_F = np.array([[index] for index in range(len(_BOUNDARY_ROWS))], dtype=float)


def test_epsilon_aggregation_keeps_its_formula_and_is_a_search_side_exception() -> None:
    handler = EpsilonConstraintHandler(linear_epsilon_schedule(eps0=0.5, n_gen=4))
    constraints = _constraints()
    point = np.array([0.3, 5e-5])
    g = np.array([0.3, 5e-5])

    cv = handler.compute_cv(constraints, point, g)

    assert cv == pytest.approx(0.3**2 + 5e-5)
    assert cv > 0.0
    assert bool(_feasible_mask(constraints, g[np.newaxis, :])[0]) is False
    equality_feasible = np.array([-0.1, 5e-5])
    assert (
        bool(_feasible_mask(constraints, equality_feasible[np.newaxis, :])[0]) is True
    )
    assert handler.compute_cv(
        constraints, equality_feasible, equality_feasible
    ) == pytest.approx(abs(5e-5))


def test_problem_eps_cv_is_deprecated_and_relaxes_search_only() -> None:
    with pytest.warns(DeprecationWarning, match=r"Problem\(eps_cv=\.\.\.\)"):
        problem = _problem()
        deprecated = Problem(
            func=problem.func,
            dim=_DIM,
            n_obj=1,
            direction=problem.direction,
            lb=[-1.0, -1.0],
            ub=[1.0, 1.0],
            eps_cv=1e-3,
            constraints=_constraints(),
        )

    assert _problem().eps_cv == pytest.approx(0.0)
    assert deprecated.eps_cv == pytest.approx(1e-3)
    assert deprecated.handler.feasibility_threshold == pytest.approx(1e-3)
    deprecated_rule = deprecated.comparator.constraint_rule
    assert isinstance(deprecated_rule, FeasibilityFirst)
    assert deprecated_rule.eps_cv == pytest.approx(1e-3)

    g_rows = np.array([[0.0, 5e-5]])
    np.testing.assert_array_equal(
        _feasible_mask(deprecated.constraints, g_rows), [True]
    )


def test_comparator_archive_and_decomposition_share_one_default() -> None:
    decomposition = TchebycheffDecomposition()
    archive = ParetoArchive(_attrs(), 4, direction=np.array([-1.0]))

    assert SingleObjectiveComparator().constraint_rule.eps_cv == pytest.approx(0.0)
    assert NSGA2Comparator().constraint_rule.eps_cv == pytest.approx(0.0)
    comparator = DecompositionComparator(decomposition, np.array([0.5, 0.5]))
    assert comparator.constraint_rule.eps_cv == pytest.approx(0.0)
    assert archive.eps_cv == pytest.approx(0.0)
    assert _problem().eps_cv == pytest.approx(0.0)
    assert StaticToleranceHandler().feasibility_threshold == pytest.approx(0.0)


_RELAXED_CV = (0.0534, 0.01, 0.5, 0.3677, 0.3827, 0.1312, 0.4369)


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
