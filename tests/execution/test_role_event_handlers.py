"""Role events are built only for callback types that have a handler."""

from __future__ import annotations

from contextlib import closing
from typing import Any

import pytest
from test_direct_runtime import _driven_runtime, _driven_strategy, _problem
from test_driver import ScriptedEvaluator

from saealib.callback import PostAskEvent
from saealib.execution import event_translation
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
