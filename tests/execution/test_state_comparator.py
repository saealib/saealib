"""The state reports the comparator the optimization ranks with."""

from __future__ import annotations

from contextlib import closing
from typing import Any

import numpy as np
import pytest
from test_driver import ScriptedEvaluator, Strategy

from saealib import RandomInitializer, SetParameter, max_fe, max_gen
from saealib.comparators import (
    NSGA2Comparator,
    ParetoComparator,
    SingleObjectiveComparator,
)
from saealib.execution._driver import _Runtime
from saealib.execution.driving import Optimizer
from saealib.problem import Problem


def _problem() -> Problem:
    return Problem(
        func=lambda x: np.array(
            [
                float(np.sum(np.asarray(x, dtype=float) ** 2)),
                float(np.sum((np.asarray(x, dtype=float) - 1.0) ** 2)),
            ]
        ),
        dim=2,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )


def _runtime(problem: Problem, comparator: Any = None) -> _Runtime:
    root = Optimizer(
        strategy=Strategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        comparator=comparator,
    )
    return _Runtime(root, problem, ScriptedEvaluator(), seed=7)


def test_an_explicit_comparator_is_reported_by_the_state() -> None:
    problem = _problem()
    explicit = ParetoComparator(direction=np.array([-1.0, -1.0]))
    runtime = _runtime(problem, explicit)
    with closing(runtime):
        runtime.step()
        state = runtime.optimization.observation
        root_comparator = runtime.optimization.root.comparator
        assert state.comparator is root_comparator
        assert state.comparator is not explicit
        assert state.comparator is not problem.comparator
        assert isinstance(state.comparator, ParetoComparator)
        assert state.comparator.direction.tolist() == [-1.0, -1.0]
        assert isinstance(problem.comparator, NSGA2Comparator)


def test_the_default_run_reports_the_root_comparator_it_ranks_with() -> None:
    problem = _problem()
    runtime = _runtime(problem)
    with closing(runtime):
        runtime.step()
        state = runtime.optimization.observation
        assert state.comparator is runtime.optimization.root.comparator
        assert isinstance(state.comparator, NSGA2Comparator)
        assert state.comparator.direction.tolist() == [-1.0, -1.0]
        assert state.comparator is not problem.comparator


def _single_objective_problem(*, comparator: Any = None) -> Problem:
    return Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        comparator=comparator,
    )


def test_problem_comparator_is_adopted_as_the_explicit_comparator(
    checked_runtime,
) -> None:
    marker = SingleObjectiveComparator(direction=1.0, eps_obj=0.123)
    with pytest.warns(DeprecationWarning, match=r"Optimizer\(comparator=\.\.\.\)"):
        problem = _single_objective_problem(comparator=marker)

    with checked_runtime(Optimizer(problem, termination=max_fe(30)), seed=0) as runtime:
        runtime.run()
        state = runtime.optimizer.observation
        result = runtime.result()

    assert state.comparator is runtime.optimizer.comparator
    assert state.comparator is not marker
    np.testing.assert_array_equal(state.comparator.direction, [1.0])
    assert state.comparator.eps_obj == pytest.approx(0.123)

    explicit = SingleObjectiveComparator(direction=1.0, eps_obj=0.123)
    with checked_runtime(
        Optimizer(
            _single_objective_problem(),
            comparator=explicit,
            termination=max_fe(30),
        ),
        seed=0,
    ) as explicit_runtime:
        explicit_runtime.run()
        explicit_result = explicit_runtime.result()

    np.testing.assert_array_equal(result.f, explicit_result.f)
    np.testing.assert_array_equal(result.x, explicit_result.x)


def test_an_explicit_optimizer_comparator_wins_over_a_problem_comparator(
    checked_runtime,
) -> None:
    problem_marker = SingleObjectiveComparator(direction=1.0, eps_obj=0.123)
    optimizer_marker = SingleObjectiveComparator(direction=-1.0, eps_obj=0.5)
    with pytest.warns(DeprecationWarning):
        problem = _single_objective_problem(comparator=problem_marker)

    with checked_runtime(
        Optimizer(problem, termination=max_fe(30)),
        seed=0,
    ) as adopted_runtime:
        adopted_runtime.run()
        adopted_state = adopted_runtime.optimizer.observation

    assert adopted_state.comparator is adopted_runtime.optimizer.comparator
    np.testing.assert_array_equal(adopted_state.comparator.direction, [1.0])
    assert adopted_state.comparator.eps_obj == pytest.approx(0.123)
    assert adopted_state.comparator is not problem_marker

    with checked_runtime(
        Optimizer(
            problem,
            comparator=optimizer_marker,
            termination=max_fe(30),
        ),
        seed=0,
    ) as runtime:
        runtime.run()
        state = runtime.optimizer.observation

    assert state.comparator is runtime.optimizer.comparator
    np.testing.assert_array_equal(state.comparator.direction, [-1.0])
    assert state.comparator.eps_obj == pytest.approx(0.5)
    assert state.comparator is not problem_marker
    assert state.comparator is not optimizer_marker


def test_runtime_changes_to_an_adopted_problem_comparator_are_kept(
    checked_runtime,
) -> None:
    marker = SingleObjectiveComparator(direction=1.0, eps_obj=0.123)
    with pytest.warns(DeprecationWarning):
        problem = _single_objective_problem(comparator=marker)

    with checked_runtime(Optimizer(problem, termination=max_fe(30)), seed=0) as runtime:
        runtime.step()
        runtime.request(SetParameter("comparator", "eps_obj", 0.7))
        runtime.run()
        state = runtime.optimizer.observation
        comparator = runtime.optimizer.comparator

    assert state.comparator is comparator
    np.testing.assert_array_equal(comparator.direction, [1.0])
    assert comparator.eps_obj == pytest.approx(0.7)
