"""The state reports the comparator the optimization ranks with."""

from __future__ import annotations

from contextlib import closing
from typing import Any

import numpy as np
from test_driver import ScriptedEvaluator, Strategy

from saealib import RandomInitializer, max_gen
from saealib.comparators import NSGA2Comparator, ParetoComparator
from saealib.execution.driver import _Runtime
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
        assert state.comparator is root_comparator.comparator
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
        assert state.comparator is runtime.optimization.root.comparator.comparator
        assert isinstance(state.comparator, NSGA2Comparator)
        assert state.comparator.direction.tolist() == [-1.0, -1.0]
        assert state.comparator is not problem.comparator
