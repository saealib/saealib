"""Event class sequences of the built-in strategies on both paths."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import closing
from typing import Any

import pytest
from _evaluator_limits import _runtime_configured
from test_driver import ScriptedEvaluator
from test_individual_based_runtime import _drive, _ga, _problem
from test_steady_state_runtime import _MeanCrossover, _ShiftMutation

from saealib import (
    GA,
    DirectStrategy,
    GenerationBasedStrategy,
    IndividualBasedStrategy,
    MeanPrediction,
    PreSelectionStrategy,
    RandomInitializer,
    SequentialSelection,
    SteadyStateStrategy,
    TruncationSelection,
    max_gen,
)
from saealib.callback import (
    AcquisitionEndEvent,
    AcquisitionStartEvent,
    CallbackManager,
    GenerationEndEvent,
    GenerationStartEvent,
    InitialEvaluationEndEvent,
    InitialEvaluationStartEvent,
    PostAskEvent,
    PostCrossoverEvent,
    PostEvaluationEvent,
    PostEvaluationRequestEvent,
    PostMutationEvent,
    PostSurrogateFitEvent,
    RunEndEvent,
    RunStartEvent,
    SurrogateEndEvent,
    SurrogateStartEvent,
)
from saealib.execution.driving import Optimizer as DrivenOptimizer
from saealib.execution.initializer import RandomInitializer as DrivenRandom
from saealib.optimizer import Optimizer as PublicOptimizer
from saealib.surrogate import LocalSurrogateManager, RBFSurrogate
from saealib.surrogate.rbf_kernels import GaussianKernel

_EVENT_TYPES = (
    RunStartEvent,
    RunEndEvent,
    GenerationStartEvent,
    GenerationEndEvent,
    InitialEvaluationStartEvent,
    InitialEvaluationEndEvent,
    SurrogateStartEvent,
    SurrogateEndEvent,
    AcquisitionStartEvent,
    AcquisitionEndEvent,
    PostCrossoverEvent,
    PostMutationEvent,
    PostAskEvent,
    PostSurrogateFitEvent,
    PostEvaluationEvent,
    PostEvaluationRequestEvent,
)


def _public_ga() -> GA:
    return GA(
        _MeanCrossover(),
        _ShiftMutation(),
        SequentialSelection(),
        TruncationSelection(),
    )


def _public_optimizer(strategy: Any, problem: Any) -> Any:
    return (
        PublicOptimizer(problem, seed=11)
        .set_initializer(RandomInitializer(8, 5))
        .set_algorithm(_public_ga())
        .set_strategy(strategy)
        .set_evaluator(ScriptedEvaluator())
        .set_termination(max_gen(2))
    )


def _public_surrogate_optimizer(strategy: Any, problem: Any) -> Any:
    return (
        _public_optimizer(strategy, problem)
        .set_surrogate_manager(LocalSurrogateManager(RBFSurrogate(GaussianKernel())))
        .set_acquisition(MeanPrediction())
    )


def _driven_plain(strategy: Any, problem: Any, algorithm: Any) -> Any:
    del problem
    return strategy._for_driver(algorithm=algorithm)


def _driven_generation(strategy: Any, problem: Any, algorithm: Any) -> Any:
    del problem
    return strategy._for_driver(algorithm=algorithm)


def _driven_surrogate(strategy: Any, problem: Any, algorithm: Any) -> Any:
    del problem
    return strategy._for_driver(
        algorithm=algorithm,
        surrogate_manager=LocalSurrogateManager(
            RBFSurrogate(GaussianKernel())
        )._for_driver(),
        acquisition=MeanPrediction(),
    )


def _record(manager: CallbackManager) -> list[str]:
    events: list[str] = []
    for event_type in _EVENT_TYPES:
        manager.register(event_type, lambda event: events.append(type(event).__name__))
    return events


def _public_events(
    build: Callable[[Any, Any], Any],
    strategy_factory: Callable[[], Any],
) -> list[str]:
    problem = _problem()
    optimizer = build(strategy_factory(), problem)
    events = _record(optimizer.cbmanager)
    optimizer.run()
    return events


def _driven_events(
    build: Callable[[Any, Any, Any], Any],
    strategy_factory: Callable[[], Any],
) -> list[str]:
    problem = _problem()
    component = build(strategy_factory(), problem, _ga(problem, deterministic=True))
    root = DrivenOptimizer(
        strategy=component, initializer=DrivenRandom(8, 5), termination=max_gen(2)
    )
    runtime = _runtime_configured(root, problem, ScriptedEvaluator(), seed=11)
    events = _record(runtime.callbacks)
    with closing(runtime):
        _drive(runtime)
    return events


@pytest.mark.parametrize(
    ("public_factory", "driven_factory", "strategy_factory"),
    [
        (_public_optimizer, _driven_plain, DirectStrategy),
        (_public_optimizer, _driven_plain, SteadyStateStrategy),
        (
            _public_optimizer,
            _driven_generation,
            lambda: GenerationBasedStrategy(0),
        ),
        (
            _public_surrogate_optimizer,
            _driven_surrogate,
            lambda: GenerationBasedStrategy(1),
        ),
        (
            _public_surrogate_optimizer,
            _driven_surrogate,
            lambda: IndividualBasedStrategy(0.4),
        ),
        (
            _public_surrogate_optimizer,
            _driven_surrogate,
            lambda: PreSelectionStrategy(10, 3),
        ),
    ],
    ids=[
        "Direct",
        "SteadyState",
        "GenerationBased(0)",
        "GenerationBased(1)",
        "IndividualBased",
        "PreSelection",
    ],
)
def test_builtin_strategy_event_sequences_match_the_public_path(
    public_factory: Callable[[Any, Any], Any],
    driven_factory: Callable[[Any, Any, Any], Any],
    strategy_factory: Callable[[], Any],
) -> None:
    public = _public_events(public_factory, strategy_factory)
    driven = _driven_events(driven_factory, strategy_factory)

    assert driven == public
