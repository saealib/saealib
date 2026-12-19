"""Conversion of old-style components at the commit point and in trees."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

from saealib import (
    GA,
    CrossoverBLXAlpha,
    DirectStrategy,
    IndividualBasedStrategy,
    LocalSurrogateManager,
    MeanPrediction,
    MutationUniform,
    Problem,
    RBFSurrogate,
    SequentialSelection,
    TruncationSelection,
    max_gen,
)
from saealib.algorithms.ga import _GAComponent
from saealib.exceptions import ConfigurationError
from saealib.execution import driving
from saealib.execution.bindings import _fill_defaults
from saealib.execution.commit import ReplaceComponent, SetParameter
from saealib.execution.conversion import _convert_components
from saealib.execution.driver import _Runtime
from saealib.execution.driving import StepStatus
from saealib.execution.evaluator import SerialEvaluator
from saealib.execution.initializer import RandomInitializer
from saealib.optimizer import Optimizer as PublicOptimizer
from saealib.registry import to_spec
from saealib.surrogate.rbf_kernels import GaussianKernel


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
    root = _convert_components(root)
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
def test_replacing_the_algorithm_with_an_old_style_operation_runs_it(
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
        assert isinstance(algorithm, _GAComponent)
        assert selection.calls > 0
    finally:
        runtime.close()


def test_replacing_with_a_driven_component_keeps_its_identity() -> None:
    problem = _problem()
    runtime = _runtime(problem)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        driven = _ga()._for_driver()
        runtime.request(ReplaceComponent("strategy.algorithm", driven))
        assert runtime.step() is StepStatus.ADVANCED
        assert cast(Any, runtime.optimization.root.strategy).algorithm is driven
    finally:
        runtime.close()


def test_strategy_child_arguments_convert_like_the_for_driver_route() -> None:
    problem = _problem()
    algorithm = _ga()
    manager = LocalSurrogateManager(RBFSurrogate(GaussianKernel()))
    acquisition = MeanPrediction()
    configured = IndividualBasedStrategy(
        0.1,
        algorithm=algorithm,
        surrogate_manager=manager,
        acquisition=acquisition,
    )
    optimizer = driving.Optimizer(problem, strategy=configured)
    _fill_defaults(optimizer, problem)
    converted = _convert_components(optimizer)
    expected = IndividualBasedStrategy(0.1)._for_driver(
        algorithm=algorithm._for_driver(),
        surrogate_manager=manager._for_driver(),
        acquisition=acquisition,
    )
    assert to_spec(converted.strategy) == to_spec(expected)


def test_containers_and_driven_component_attributes_are_converted() -> None:
    old_operation = _ga()
    driven = old_operation._for_driver()
    converted = _convert_components(
        {"operation": [old_operation], "driven": (driven,), "plain": 3}
    )
    assert isinstance(converted["operation"][0], _GAComponent)
    assert converted["driven"][0] is driven
    assert converted["plain"] == 3

    strategy = IndividualBasedStrategy(0.1)._for_driver(
        algorithm=driven,
        surrogate_manager=LocalSurrogateManager(
            RBFSurrogate(GaussianKernel())
        )._for_driver(),
        acquisition=MeanPrediction(),
    )
    old_algorithm = _ga()
    strategy.algorithm = old_algorithm
    converted_strategy = _convert_components(strategy)
    assert converted_strategy is not strategy
    assert strategy.algorithm is old_algorithm
    assert isinstance(converted_strategy.algorithm, _GAComponent)


def test_conversion_preserves_shared_objects_and_cycles() -> None:
    shared = _ga()
    pair = _convert_components([shared, shared])
    assert pair[0] is pair[1]
    assert isinstance(pair[0], _GAComponent)
    mapped = _convert_components({"first": shared, "second": shared})
    assert mapped["first"] is mapped["second"]

    manager = LocalSurrogateManager(RBFSurrogate(GaussianKernel()))
    acquisition = MeanPrediction()
    first = IndividualBasedStrategy(
        0.1, algorithm=_ga(), surrogate_manager=manager, acquisition=acquisition
    )
    second = IndividualBasedStrategy(
        0.1, algorithm=_ga(), surrogate_manager=manager, acquisition=acquisition
    )
    strategies = _convert_components([first, second])
    assert strategies[0].surrogate_manager is strategies[1].surrogate_manager
    assert strategies[0].acquisition is strategies[1].acquisition
    assert first.children["surrogate_manager"] is manager

    cycle: list[Any] = []
    cycle.append(_ga())
    cycle.append(cycle)
    converted_cycle = _convert_components(cycle)
    assert converted_cycle is not cycle
    assert isinstance(converted_cycle[0], _GAComponent)
    assert converted_cycle[1] is converted_cycle


def test_rejected_request_leaves_a_driven_component_unchanged() -> None:
    problem = _problem()
    runtime = _runtime(problem)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        root_strategy = cast(Any, runtime.optimization.root.strategy)
        caller = IndividualBasedStrategy(0.1)._for_driver(
            algorithm=_ga()._for_driver(),
            surrogate_manager=root_strategy.surrogate_manager,
            acquisition=root_strategy.acquisition,
        )
        old_algorithm = _ga()
        caller.algorithm = old_algorithm
        with pytest.raises(ConfigurationError):
            runtime.request(ReplaceComponent("strategy.nope", caller))
        assert caller.algorithm is old_algorithm

        target = _ga()._for_driver()
        with pytest.raises(ConfigurationError):
            runtime.request(SetParameter("strategy.nope", "algorithm", target))
        assert caller.algorithm is old_algorithm
    finally:
        runtime.close()


def test_conversion_failure_is_refused_at_its_position() -> None:
    class _Broken:
        calls = 0

        def _for_driver(self):
            type(self).calls += 1
            raise RuntimeError("broken conversion")

    problem = _problem()
    runtime = _runtime(problem)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ConfigurationError) as refused:
            runtime.request(ReplaceComponent("strategy.algorithm", _Broken()))
        assert "strategy.algorithm" in str(refused.value)
        assert _Broken.calls == 1

        strategy = cast(Any, runtime.optimization.root.strategy)
        with pytest.raises(ConfigurationError) as pending:
            strategy.pending.algorithm = _Broken()
        assert "strategy.algorithm" in str(pending.value)
        assert _Broken.calls == 2
    finally:
        runtime.close()


def test_invalid_position_is_refused_before_conversion() -> None:
    class _Broken:
        calls = 0

        def _for_driver(self):
            type(self).calls += 1
            raise RuntimeError("broken conversion")

    problem = _problem()
    runtime = _runtime(problem)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ConfigurationError) as replaced:
            runtime.request(ReplaceComponent("strategy.nope", _Broken()))
        assert "strategy.nope" in str(replaced.value)
        assert _Broken.calls == 0

        with pytest.raises(ConfigurationError) as set_parameter:
            runtime.request(SetParameter("strategy.nope", "x", _Broken()))
        assert "strategy.nope" in str(set_parameter.value)
        assert _Broken.calls == 0

        strategy = cast(Any, runtime.optimization.root.strategy)
        with pytest.raises(ConfigurationError) as pending:
            strategy.pending.nonexistent_thing = _Broken()
        assert "strategy.nonexistent_thing" in str(pending.value)
        assert _Broken.calls == 0
    finally:
        runtime.close()


def test_public_optimizer_refuses_a_strategy_given_child_arguments() -> None:
    problem = _problem()
    strategy = IndividualBasedStrategy(0.1, algorithm=_ga())
    optimizer = PublicOptimizer(problem).set_strategy(strategy)
    with pytest.raises(ConfigurationError, match="algorithm"):
        optimizer.resolve_defaults()
    with pytest.raises(ConfigurationError, match="algorithm"):
        optimizer.validate()
    with pytest.raises(ConfigurationError, match="algorithm"):
        PublicOptimizer(problem).set_strategy(
            DirectStrategy(algorithm=_ga())
        ).resolve_defaults()
    with pytest.raises(ConfigurationError, match="algorithm"):
        PublicOptimizer(problem).set_preset(
            {
                "strategy": {
                    "type": "IndividualBasedStrategy",
                    "params": {"algorithm": {"type": "PSO"}},
                }
            }
        ).resolve_defaults()
