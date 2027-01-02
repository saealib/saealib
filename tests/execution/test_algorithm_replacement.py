"""Algorithm replacement through requests, pending writes and controllers."""

from __future__ import annotations

import numpy as np
import pytest
from _support.narrowing import root_strategy
from _support.run_copies import run_copy

from saealib import (
    Problem,
    max_gen,
)
from saealib.algorithm import GA
from saealib.crossover import BLXAlpha
from saealib.evaluator import Serial
from saealib.exceptions import ConfigurationError
from saealib.execution._composition_defaults import _fill_defaults
from saealib.execution._step_execution import _Runtime
from saealib.execution.commit import ReplaceComponent, SetParameter
from saealib.execution.optimizer import Optimizer
from saealib.execution.step_status import StepStatus
from saealib.initializer import Random
from saealib.mutation import Uniform
from saealib.parent_selection import Sequential
from saealib.strategy import IndividualBased
from saealib.survivor_selection import Truncation


class _CountingSelection(Sequential):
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


def _ga(selection: Sequential | None = None) -> GA:
    return GA(
        BLXAlpha(prob=0.7, alpha=0.4),
        Uniform(prob_var=0.3),
        Sequential() if selection is None else selection,
        Truncation(),
    )


def _runtime(problem: Problem) -> _Runtime:
    root = Optimizer(
        problem,
        strategy=IndividualBased(0.4),
        initializer=Random(6, 4),
        termination=max_gen(4),
    )
    _fill_defaults(root, problem)
    return _Runtime(root, problem, Serial(), seed=1)


def _apply_replacement(runtime: _Runtime, path: str, selection: Sequential) -> None:
    algorithm = _ga(selection)
    if path == "request":
        runtime.request(ReplaceComponent("strategy.algorithm", algorithm))
    elif path == "pending":
        strategy = root_strategy(runtime, IndividualBased)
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
        algorithm = root_strategy(runtime, IndividualBased).algorithm
        assert isinstance(algorithm, GA)
        placed = algorithm.parent_selection
        assert isinstance(placed, _CountingSelection)
        assert placed.calls > 0
        assert selection.calls == 0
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
        driven = run_copy(runtime, driven)
        assert root_strategy(runtime, IndividualBased).algorithm is driven
    finally:
        runtime.close()


def test_rejected_request_leaves_a_driven_component_unchanged() -> None:
    problem = _problem()
    runtime = _runtime(problem)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        strategy = root_strategy(runtime, IndividualBased)
        caller = IndividualBased(
            0.1,
            algorithm=_ga(),
            surrogate_manager=strategy.surrogate_manager,
            acquisition=strategy.acquisition,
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
