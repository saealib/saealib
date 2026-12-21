"""Role events are built only for callback types that have a handler."""

from __future__ import annotations

from contextlib import closing
from typing import Any

import pytest
from test_direct_runtime import _driven_runtime, _driven_strategy, _problem
from test_driver import ScriptedEvaluator
from test_individual_based_runtime import _ib
from test_individual_based_runtime import _problem as _ib_problem
from test_individual_based_runtime import _runtime as _ib_runtime

from saealib.callback import (
    AcquisitionStartEvent,
    PostAskEvent,
    SurrogateStartEvent,
)
from saealib.execution import _event_translation as event_translation
from saealib.execution.driving import StepStatus


def test_role_events_are_built_only_for_registered_handlers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contexts: list[Any] = []
    original = event_translation._EventTranslator._context

    def counted(self: Any, observation: Any) -> Any:
        contexts.append(observation)
        return original(self, observation)

    monkeypatch.setattr(event_translation._EventTranslator, "_context", counted)
    problem = _problem()
    runtime = _driven_runtime(problem, ScriptedEvaluator(), _driven_strategy(problem))
    events: list[PostAskEvent] = []
    with closing(runtime):
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert contexts == []
        runtime.callbacks.register(PostAskEvent, events.append)
        assert runtime.step() is StepStatus.ADVANCED
        assert len(contexts) == 1
        assert [type(event) for event in events] == [PostAskEvent]


def test_ib_role_events_are_not_built_without_handlers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contexts: list[Any] = []
    original = event_translation._EventTranslator._context

    def counted(self: Any, observation: Any) -> Any:
        contexts.append(observation)
        return original(self, observation)

    monkeypatch.setattr(event_translation._EventTranslator, "_context", counted)
    problem = _ib_problem()
    with _ib_runtime(problem, _ib(problem)) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert contexts == []


def test_ib_events_without_post_ask_handler_keep_generation_and_offspring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contexts: list[Any] = []
    original = event_translation._EventTranslator._context

    def counted(self: Any, observation: Any) -> Any:
        contexts.append(observation)
        return original(self, observation)

    monkeypatch.setattr(event_translation._EventTranslator, "_context", counted)
    problem = _ib_problem()
    events: list[Any] = []
    with _ib_runtime(problem, _ib(problem)) as runtime:
        for event_type in (SurrogateStartEvent, AcquisitionStartEvent):
            runtime.callbacks.register(event_type, events.append)
        assert runtime.step() is StepStatus.ADVANCED
        contexts.clear()
        assert runtime.step() is StepStatus.ADVANCED
        assert len(contexts) == 2
        assert [type(event) for event in events] == [
            SurrogateStartEvent,
            AcquisitionStartEvent,
        ]
        for event in events:
            assert event.ctx.gen == 1
            assert event.offspring is not None
            assert len(event.offspring) == len(event.ctx.population)
