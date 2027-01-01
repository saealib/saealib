"""Event class sequences of the built-in strategies on both paths."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import closing
from typing import Any

import pytest
from _evaluator_limits import _runtime_configured
from _support.invariants import assert_published
from _support.problems import optional_constraint_sphere_problem
from _support.runtime_control import drive_limited
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_builders import baseline_ga

from saealib import (
    DirectStrategy,
    GenerationBasedStrategy,
    IndividualBasedStrategy,
    MeanPrediction,
    PreSelectionStrategy,
    SteadyStateStrategy,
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
from saealib.initializer import RandomInitializer as DrivenRandom
from saealib.surrogate import RBFSurrogate
from saealib.surrogate.manager import LocalSurrogateManager
from saealib.surrogate.rbf_kernel import GaussianKernel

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


def _driven_plain(strategy: Any, problem: Any, algorithm: Any) -> Any:
    del problem
    strategy.algorithm = algorithm
    return strategy


def _driven_generation(strategy: Any, problem: Any, algorithm: Any) -> Any:
    del problem
    strategy.algorithm = algorithm
    return strategy


def _driven_surrogate(strategy: Any, problem: Any, algorithm: Any) -> Any:
    del problem
    strategy.algorithm = algorithm
    strategy.surrogate_manager = LocalSurrogateManager(RBFSurrogate(GaussianKernel()))
    strategy.acquisition = MeanPrediction()
    return strategy


def _record(manager: CallbackManager) -> list[str]:
    events: list[str] = []
    for event_type in _EVENT_TYPES:
        manager.register(event_type, lambda event: events.append(type(event).__name__))
    return events


def _driven_events(
    build: Callable[[Any, Any, Any], Any],
    strategy_factory: Callable[[], Any],
) -> list[str]:
    problem = optional_constraint_sphere_problem()
    component = build(
        strategy_factory(), problem, baseline_ga(problem, deterministic=True)
    )
    root = DrivenOptimizer(
        strategy=component, initializer=DrivenRandom(8, 5), termination=max_gen(2)
    )
    runtime = _runtime_configured(root, problem, ScriptedEvaluator(), seed=11)
    events = _record(runtime.callbacks)
    with closing(runtime):
        drive_limited(runtime)
        assert_published(runtime.optimization.observation)
    return events


_RUN_START = [
    "InitialEvaluationStartEvent",
    "PostEvaluationRequestEvent",
    "InitialEvaluationEndEvent",
    "RunStartEvent",
]
_GENERATION = [
    "GenerationStartEvent",
    "PostCrossoverEvent",
    "PostMutationEvent",
    "PostAskEvent",
    "PostEvaluationEvent",
    "PostEvaluationRequestEvent",
    "GenerationEndEvent",
]
_GENERATION_WITH_FIT = [
    "GenerationStartEvent",
    "PostSurrogateFitEvent",
    "PostCrossoverEvent",
    "PostMutationEvent",
    "PostAskEvent",
    "SurrogateStartEvent",
    "SurrogateEndEvent",
    "AcquisitionStartEvent",
    "AcquisitionEndEvent",
    "PostCrossoverEvent",
    "PostMutationEvent",
    "PostAskEvent",
    "PostEvaluationEvent",
    "PostEvaluationRequestEvent",
    "GenerationEndEvent",
]
_ITERATIVE_GENERATION = [
    "GenerationStartEvent",
    "PostCrossoverEvent",
    "PostMutationEvent",
    "PostAskEvent",
    "SurrogateStartEvent",
    "PostSurrogateFitEvent",
    "SurrogateEndEvent",
    "AcquisitionStartEvent",
    "AcquisitionEndEvent",
    "PostEvaluationEvent",
    "PostEvaluationRequestEvent",
    "GenerationEndEvent",
]
_RUN_END = ["RunEndEvent"]
_PLAIN_EVENTS = _RUN_START + _GENERATION * 2 + _RUN_END
_SURROGATE_GENERATION_EVENTS = _RUN_START + _GENERATION_WITH_FIT + _RUN_END
_SURROGATE_ITERATIVE_EVENTS = _RUN_START + _ITERATIVE_GENERATION * 2 + _RUN_END


@pytest.mark.parametrize(
    ("driven_factory", "strategy_factory", "expected"),
    [
        (_driven_plain, DirectStrategy, _PLAIN_EVENTS),
        (_driven_plain, SteadyStateStrategy, _PLAIN_EVENTS),
        (_driven_generation, lambda: GenerationBasedStrategy(0), _PLAIN_EVENTS),
        (
            _driven_surrogate,
            lambda: GenerationBasedStrategy(1),
            _SURROGATE_GENERATION_EVENTS,
        ),
        (
            _driven_surrogate,
            lambda: IndividualBasedStrategy(0.4),
            _SURROGATE_ITERATIVE_EVENTS,
        ),
        (
            _driven_surrogate,
            lambda: PreSelectionStrategy(10, 3),
            _SURROGATE_ITERATIVE_EVENTS,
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
def test_builtin_strategy_event_sequences_match_expected_order(
    driven_factory: Callable[[Any, Any, Any], Any],
    strategy_factory: Callable[[], Any],
    expected: list[str],
) -> None:
    assert _driven_events(driven_factory, strategy_factory) == expected
