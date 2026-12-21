"""Algorithm replacement through requests, pending writes and controllers."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

from saealib import (
    GA,
    CrossoverBLXAlpha,
    IndividualBasedStrategy,
    MutationUniform,
    Problem,
    SequentialSelection,
    TruncationSelection,
    max_gen,
)
from saealib.exceptions import ConfigurationError
from saealib.execution import driving
from saealib.execution.bindings import _fill_defaults
from saealib.execution.commit import ReplaceComponent, SetParameter
from saealib.execution.driver import _Runtime
from saealib.execution.driving import StepStatus
from saealib.execution.evaluator import SerialEvaluator
from saealib.execution.initializer import RandomInitializer


class _CountingSelection(SequentialSelection):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def select(self, population, n_pair, n_parents, rng=None, *, comparator):
        self.calls += 1
        return super().select(population, n_pair, n_parents, rng, comparator=comparator)


def _problem() -> Problem:
    return Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )


def _ga(selection: SequentialSelection | None = None) -> GA:
    return GA(
        CrossoverBLXAlpha(prob=0.7, alpha=0.4),
        MutationUniform(prob_var=0.3),
        SequentialSelection() if selection is None else selection,
        TruncationSelection(),
    )


def _runtime(problem: Problem) -> _Runtime:
    root = driving.Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.4),
        initializer=RandomInitializer(6, 4),
        termination=max_gen(4),
    )
    _fill_defaults(root, problem)
    return _Runtime(root, problem, SerialEvaluator(), seed=1)


def _apply_replacement(
    runtime: _Runtime, path: str, selection: SequentialSelection
) -> None:
    algorithm = _ga(selection)
    if path == "request":
        runtime.request(ReplaceComponent("strategy.algorithm", algorithm))
    elif path == "pending":
        strategy = cast(Any, runtime.optimization.root.strategy)
        strategy.pending.algorithm = algorithm
    else:

        class _Controller:
            def __init__(self) -> None:
                self.done = False

            def decide(self, observation):
                del observation
                if self.done:
                    return []
                self.done = True
                return [ReplaceComponent("strategy.algorithm", algorithm)]

        runtime.add_controller(_Controller())


@pytest.mark.parametrize("path", ("request", "pending", "controller"))
def test_replacing_the_algorithm_runs_its_selection(
    path: str,
) -> None:
    problem = _problem()
    runtime = _runtime(problem)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        selection = _CountingSelection()
        _apply_replacement(runtime, path, selection)
        assert runtime.step() is StepStatus.ADVANCED
        algorithm = cast(Any, runtime.optimization.root.strategy).algorithm
        assert isinstance(algorithm, GA)
        assert selection.calls > 0
    finally:
        runtime.close()


def test_replacing_with_a_driven_component_keeps_its_identity() -> None:
    problem = _problem()
    runtime = _runtime(problem)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        driven = _ga()
        runtime.request(ReplaceComponent("strategy.algorithm", driven))
        assert runtime.step() is StepStatus.ADVANCED
        assert cast(Any, runtime.optimization.root.strategy).algorithm is driven
    finally:
        runtime.close()


def test_rejected_request_leaves_a_driven_component_unchanged() -> None:
    problem = _problem()
    runtime = _runtime(problem)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        root_strategy = cast(Any, runtime.optimization.root.strategy)
        caller = IndividualBasedStrategy(
            0.1,
            algorithm=_ga(),
            surrogate_manager=root_strategy.surrogate_manager,
            acquisition=root_strategy.acquisition,
        )
        supplied_algorithm = _ga()
        caller.algorithm = supplied_algorithm
        with pytest.raises(ConfigurationError):
            runtime.request(ReplaceComponent("strategy.nope", caller))
        assert caller.algorithm is supplied_algorithm

        target = _ga()
        with pytest.raises(ConfigurationError):
            runtime.request(SetParameter("strategy.nope", "algorithm", target))
        assert caller.algorithm is supplied_algorithm
    finally:
        runtime.close()
