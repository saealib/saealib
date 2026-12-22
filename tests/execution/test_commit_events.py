"""The configuration event a place change publishes."""

from __future__ import annotations

import signal
from typing import Any

import pytest
from _support.narrowing import root_strategy
from test_commit import Node, Tuned, _make
from test_commit_structure import Box, Leaf

from saealib.callback import ConfigurationCommittedEvent
from saealib.component.position import Index
from saealib.execution.commit import ReplaceComponent, _CommitPoint
from saealib.execution.driving import StepStatus


def _events(runtime: Any) -> list[ConfigurationCommittedEvent]:
    seen: list[ConfigurationCommittedEvent] = []
    runtime.callbacks.register(ConfigurationCommittedEvent, seen.append)
    return seen


def test_each_place_record_reports_the_objects_it_replaced() -> None:
    runtime = _make(first=Box())
    box = root_strategy(runtime, Node).first
    first, second = Leaf("new-first"), Leaf("new-second")
    seen = _events(runtime)
    try:
        runtime.request(ReplaceComponent("strategy.first.parts[0]", first))
        runtime.request(ReplaceComponent("strategy.first.parts[1]", second))
        assert runtime.step() is StepStatus.ADVANCED
        assert len(seen) == 1
        changes = seen[0].changes
        parts = runtime.tree.position_of(box).child_attribute("parts")
        assert [change.position for change in changes] == [
            parts.child_index(0),
            parts.child_index(1),
        ]
        replaced_first = changes[0].previous
        assert isinstance(replaced_first, Leaf)
        assert replaced_first.name == "p0"
        assert changes[0].current is first
        replaced_second = changes[1].previous
        assert isinstance(replaced_second, Leaf)
        assert replaced_second.name == "p1"
        assert changes[1].current is second
        assert [change.slot for change in changes] == [
            str(change.position) for change in changes
        ]
    finally:
        runtime.close()


def test_a_no_op_record_publishes_no_event_and_no_version() -> None:
    runtime = _make(first=Box())
    box = root_strategy(runtime, Node).first
    seen = _events(runtime)
    version = runtime.configuration_version
    try:
        runtime.request(ReplaceComponent("strategy.first.parts[0]", box.parts[0]))
        assert runtime.step() is StepStatus.ADVANCED
        assert seen == []
        assert runtime.configuration_version == version
    finally:
        runtime.close()


def test_the_event_context_is_the_new_observation() -> None:
    runtime = _make(first=Box())
    seen: list[ConfigurationCommittedEvent] = []
    same: list[bool] = []

    def handler(event: ConfigurationCommittedEvent) -> None:
        seen.append(event)
        same.append(event.ctx is runtime.optimization.observation)

    runtime.callbacks.register(ConfigurationCommittedEvent, handler)
    before = runtime.optimization.observation
    try:
        runtime.request(ReplaceComponent("strategy.second", Tuned()))
        assert runtime.step() is StepStatus.ADVANCED
        assert len(seen) == 1
        assert same == [True]
        assert seen[0].ctx is not before
        assert seen[0].version == runtime.configuration_version
    finally:
        runtime.close()


def test_a_same_key_overwrite_moves_the_record_to_the_end() -> None:
    runtime = _make(first=Box())
    box = root_strategy(runtime, Node).first
    seen = _events(runtime)
    final = Leaf("final")
    try:
        runtime.request(ReplaceComponent("strategy.first.parts[0]", Leaf("first")))
        runtime.request(ReplaceComponent("strategy.first.parts[1]", Leaf("second")))
        runtime.request(ReplaceComponent("strategy.first.parts[0]", final))
        assert runtime.step() is StepStatus.ADVANCED
        changes = seen[0].changes
        assert [change.position.parts[-1] for change in changes] == [
            Index(value=1),
            Index(value=0),
        ]
        assert changes[-1].current is final
        assert box.parts[0] is final
    finally:
        runtime.close()


def test_a_record_overwritten_by_a_later_key_keeps_its_own_references() -> None:
    runtime = _make(first=Box())
    box = root_strategy(runtime, Node).first
    seen = _events(runtime)
    replacement = (Leaf("a"), Leaf("b"))
    final = Leaf("final")
    try:
        runtime.request(ReplaceComponent("strategy.first.parts", replacement))
        runtime.request(ReplaceComponent("strategy.first.parts[0]", final))
        assert runtime.step() is StepStatus.ADVANCED
        changes = seen[0].changes
        assert len(changes) == 2
        assert changes[0].current is replacement
        assert changes[1].previous is replacement[0]
        assert changes[1].current is final
        assert box.parts is not replacement
        assert box.parts[0] is final
    finally:
        runtime.close()


def test_a_value_only_or_rejected_commit_point_publishes_no_event() -> None:
    runtime = _make(first=Box())
    box = root_strategy(runtime, Node).first
    seen = _events(runtime)
    version = runtime.configuration_version
    try:
        box.pending.parts = list(box.parts)
        assert runtime.step() is StepStatus.ADVANCED
        assert seen == []
        assert runtime.configuration_version == version
        runtime.request(ReplaceComponent("strategy.first.parts[0]", box.parts[1]))
        with pytest.warns(RuntimeWarning):
            assert runtime.step() is StepStatus.ADVANCED
        assert seen == []
        assert runtime.configuration_version == version
    finally:
        runtime.close()


def test_a_structural_record_from_an_event_reaches_the_next_version() -> None:
    from test_commit_structure import Box, Leaf
    from test_driver_refill import Node as RefillNode
    from test_driver_refill import PollEvaluator, _to_step
    from test_driver_refill import _make as _refill_make

    strategy = RefillNode(n=2)
    strategy.first = Box()
    runtime = _refill_make(strategy, evaluator=PollEvaluator(delay=1), max_pending=8)
    seen: list[tuple[int, bool]] = []

    def enqueue(event: ConfigurationCommittedEvent) -> None:
        seen.append((event.version, runtime.optimization._outstanding(None)))
        if event.version == 1:
            strategy.first.pending.second = Leaf("scheduled by event")

    runtime.callbacks.register(ConfigurationCommittedEvent, enqueue)
    try:
        _to_step(runtime, 1)
        assert not runtime.optimization._outstanding(None)
        strategy.first.pending.first = Leaf("initial")
        _to_step(runtime, 2)
        assert seen[0] == (1, False)
        _to_step(runtime, 3)
        for _ in range(25):
            if runtime.configuration_version == 2:
                break
            runtime.step()
        assert runtime.configuration_version == 2
        assert seen[1] == (2, False)
        assert strategy.first.second.name == "scheduled by event"
    finally:
        runtime.close()


def test_a_sigint_during_configuration_publication_delivers_events_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _make(first=Box(), on_rejection="stop")
    saved = signal.getsignal(signal.SIGINT)
    seen: list[int] = []
    runtime.callbacks.register(
        ConfigurationCommittedEvent, lambda event: seen.append(event.version)
    )
    publish = _CommitPoint._publish

    def signal_after_publish(commit: Any) -> bool:
        result = publish(commit)
        signal.raise_signal(signal.SIGINT)
        return result

    monkeypatch.setattr(_CommitPoint, "_publish", signal_after_publish)
    try:
        runtime.request(ReplaceComponent("strategy.second", Tuned()))
        with pytest.raises(KeyboardInterrupt):
            runtime.step()
        assert seen == [1]
        assert runtime.configuration_version == 1
        assert signal.getsignal(signal.SIGINT) is saved
        assert not runtime.fatal
    finally:
        signal.signal(signal.SIGINT, saved)
        runtime.close()


def test_a_sigint_during_configuration_delivery_keeps_failure_order() -> None:
    runtime = _make(first=Box(), on_rejection="stop")
    saved = signal.getsignal(signal.SIGINT)
    failure = RuntimeError("configuration observer")
    seen: list[int] = []

    def observe(event: ConfigurationCommittedEvent) -> None:
        seen.append(event.version)
        signal.raise_signal(signal.SIGINT)
        raise failure

    runtime.callbacks.register(ConfigurationCommittedEvent, observe)
    try:
        runtime.request(ReplaceComponent("strategy.second", Tuned()))
        with pytest.raises(KeyboardInterrupt) as info:
            runtime.step()
        assert seen == [1]
        assert "configuration observer" in " ".join(
            getattr(info.value, "__notes__", ())
        )
        assert runtime.configuration_version == 1
        assert signal.getsignal(signal.SIGINT) is saved
        assert not runtime.fatal
        assert runtime.step() is StepStatus.ADVANCED
    finally:
        signal.signal(signal.SIGINT, saved)
        runtime.close()
