"""Controller consultation: acceptance, iteration, and cross-controller records."""

from __future__ import annotations

from typing import Any

import pytest
from _evaluator_limits import _runtime_configured
from _support.component_fixtures import (
    ChildContainerComponent,
    DerivedParameterComponent,
    NamedChildComponent,
    Scripted,
)
from _support.driven_runtimes import ScriptedOptimizer, commit_runtime
from _support.narrowing import root_strategy
from _support.strategy_nodes import ScaledStrategy

from saealib.component.position import Position
from saealib.exceptions import (
    ConfigurationError,
    ValidationError,
)
from saealib.execution.commit import ReplaceComponent, SetParameter
from saealib.execution.driving import StepStatus


def test_a_command_that_fails_acceptance_drops_that_controller_only() -> None:
    accepted = Scripted(SetParameter("strategy.first", "scale", 2.0))
    refused = Scripted(SetParameter("strategy.first", "derived", 3.0))
    later = Scripted(SetParameter("strategy.second", "scale", 4.0))
    runtime = commit_runtime()
    runtime.add_controller(accepted)
    runtime.add_controller(refused)
    runtime.add_controller(later)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.warns(RuntimeWarning):
            assert runtime.step() is StepStatus.ADVANCED
        assert root_strategy(runtime, ScaledStrategy).first.scale == 2.0
        assert root_strategy(runtime, ScaledStrategy).second.scale == 4.0
        assert len(later.observations) == 1
    finally:
        runtime.close()


def test_a_valid_command_then_an_iterator_failure_keeps_the_store_and_state() -> None:
    error = ConfigurationError("iterator failed")

    class Failing:
        def __init__(self) -> None:
            self.marks = 0

        def decide(self, observation: Any) -> Any:
            self.marks += 1
            return self._commands()

        def _commands(self) -> Any:
            yield SetParameter("strategy.first", "scale", 2.0)
            raise error

    failing = Failing()
    runtime = commit_runtime()
    runtime.add_controller(failing)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value is error
        assert not runtime._records
        assert failing.marks == 1
        assert runtime._controller_step == runtime.optimization.step_index
        assert runtime.step() is StepStatus.ADVANCED
        assert failing.marks == 1
    finally:
        runtime.close()


def test_another_controllers_earlier_record_survives_a_dropped_list() -> None:
    first = Scripted(SetParameter("strategy.first", "scale", 2.0))
    second = Scripted(SetParameter("strategy.first", "derived", 3.0))
    third = Scripted(SetParameter("strategy.first", "scale", 5.0))
    runtime = commit_runtime()
    runtime.add_controller(first)
    runtime.add_controller(second)
    runtime.add_controller(third)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.warns(RuntimeWarning):
            assert runtime.step() is StepStatus.ADVANCED
        assert root_strategy(runtime, ScaledStrategy).first.scale == 5.0
    finally:
        runtime.close()


def test_a_descriptor_that_serves_iter_is_iterated() -> None:
    class Descriptor:
        def __get__(self, instance: Any, owner: Any = None) -> Any:
            return lambda: iter([SetParameter("strategy.first", "scale", 3.0)])

    class Commands:
        __iter__ = Descriptor()

    class Controller:
        def decide(self, observation: Any) -> Any:
            return Commands()

    runtime = commit_runtime()
    runtime.add_controller(Controller())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert root_strategy(runtime, ScaledStrategy).first.scale == 3.0
    finally:
        runtime.close()


def test_a_later_controller_can_fill_a_position_an_earlier_one_opened() -> None:
    class Grow:
        def decide(self, observation: Any) -> list[Any]:
            box = root_strategy(runtime, ScaledStrategy).first
            return [
                ReplaceComponent(
                    "strategy.first.parts", (*box.parts, NamedChildComponent("x"))
                )
            ]

    class Fill:
        def decide(self, observation: Any) -> list[Any]:
            return [
                ReplaceComponent("strategy.first.parts[2]", NamedChildComponent("new"))
            ]

    runtime = commit_runtime(first=ChildContainerComponent())
    runtime.add_controller(Grow())
    runtime.add_controller(Fill())
    box = root_strategy(runtime, ScaledStrategy).first
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert box.parts[2].name == "new"
    finally:
        runtime.close()


def test_a_declared_child_cannot_be_removed_and_a_root_value_change_is_accepted() -> (
    None
):
    from saealib.component import Component
    from saealib.component.parameters import runtime_parameters

    @runtime_parameters("child")
    class DeclaredChild(Component):
        def __init__(self) -> None:
            self.child = NamedChildComponent("child")

    @runtime_parameters("tag")
    class Root(ScriptedOptimizer):
        def __init__(self, strategy: Any) -> None:
            super().__init__(strategy=strategy)
            self.tag = 1

    from _support.problems import sphere_problem_bounded_by_five
    from _support.strategy_nodes import ScaledStrategy

    from saealib.evaluators import SerialEvaluator

    runtime = _runtime_configured(
        Root(ScaledStrategy(first=DeclaredChild())),
        sphere_problem_bounded_by_five(),
        SerialEvaluator(),
        seed=11,
    )
    try:
        with pytest.raises(ConfigurationError) as raised:
            runtime.request(SetParameter("strategy.first", "child", None))
        assert raised.value.code == "parameter_change_structural"
        runtime.request(SetParameter(Position.root(), "tag", 2))
        assert runtime.step() is StepStatus.ADVANCED
        root = runtime.optimization.root
        assert hasattr(root, "tag")
        assert getattr(root, "tag") == 2
    finally:
        runtime.close()


def test_a_controllers_own_request_and_pending_write_are_its_commands() -> None:
    class Controller:
        def decide(self, observation: Any) -> list[Any]:
            runtime.request(SetParameter("strategy.first", "scale", 2.0))
            root_strategy(runtime, ScaledStrategy).second.pending.scale = 4.0
            return []

    runtime = commit_runtime()
    runtime.add_controller(Controller())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert root_strategy(runtime, ScaledStrategy).first.scale == 2.0
        assert root_strategy(runtime, ScaledStrategy).second.scale == 4.0
    finally:
        runtime.close()


def test_a_returned_value_that_is_not_a_command_is_a_validation_error() -> None:
    runtime = commit_runtime()
    runtime.add_controller(Scripted(42))
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError):
            runtime.step()
    finally:
        runtime.close()


def test_a_cancel_in_a_controller_that_raises_keeps_the_store() -> None:
    runtime = commit_runtime(first=DerivedParameterComponent())
    target = root_strategy(runtime, ScaledStrategy).first

    class Controller:
        def decide(self, observation: Any) -> None:
            del target.pending.scale
            raise LookupError("after cancel")

    assert runtime.step() is StepStatus.ADVANCED
    runtime.add_controller(Controller())
    try:
        target.pending.scale = 3.0
        with pytest.raises(LookupError, match="after cancel"):
            runtime.step()
        assert len(runtime._records.take()) == 1
        assert target.scale == 1.0
        assert target.pending.scale == 3.0
    finally:
        runtime.close()


def test_a_cancel_in_a_controller_after_a_write_removes_it() -> None:
    runtime = commit_runtime(first=DerivedParameterComponent())
    target = root_strategy(runtime, ScaledStrategy).first
    seen: list[Any] = []

    class Controller:
        def decide(self, observation: Any) -> None:
            target.pending.scale = 5.0
            del target.pending.scale
            seen.append(target.pending.scale)
            return None

    assert runtime.step() is StepStatus.ADVANCED
    runtime.add_controller(Controller())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert seen == [1.0]
        assert target.scale == 1.0
        assert not runtime._records
    finally:
        runtime.close()


def test_a_cancelled_place_removes_the_earlier_position() -> None:
    runtime = commit_runtime(first=ChildContainerComponent())
    box = root_strategy(runtime, ScaledStrategy).first

    class Cancel:
        def decide(self, observation: Any) -> list[Any]:
            del box.pending.parts
            return []

    class Dependent:
        def decide(self, observation: Any) -> list[Any]:
            return [
                ReplaceComponent("strategy.first.parts[2]", NamedChildComponent("new"))
            ]

    assert runtime.step() is StepStatus.ADVANCED
    box.pending.parts = (*box.parts, NamedChildComponent("third"))
    runtime.add_controller(Cancel())
    runtime.add_controller(Dependent())
    try:
        with pytest.warns(RuntimeWarning):
            assert runtime.step() is StepStatus.ADVANCED
        assert len(box.parts) == 2
    finally:
        runtime.close()


def test_a_value_only_consultation_does_not_scan_earlier_places(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from saealib.execution.commit import _CommitPoint

    runtime = commit_runtime(
        first=DerivedParameterComponent(), second=DerivedParameterComponent()
    )

    class Controller:
        def decide(self, observation: Any) -> list[Any]:
            return [
                SetParameter("strategy.first", "scale", float(index + 2))
                for index in range(100)
            ]

    assert runtime.step() is StepStatus.ADVANCED
    runtime.add_controller(Controller())
    calls: list[int] = []
    original = _CommitPoint.earlier

    def counted(commit: Any) -> list[Position]:
        calls.append(1)
        return original(commit)

    monkeypatch.setattr(_CommitPoint, "earlier", counted)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert calls == []
    finally:
        runtime.close()


def test_a_structural_command_asks_for_earlier_places_only_when_its_walk_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from saealib.execution.commit import _CommitPoint

    runtime = commit_runtime(first=ChildContainerComponent())
    box = root_strategy(runtime, ScaledStrategy).first

    class GrowThenFill:
        def decide(self, observation: Any) -> list[Any]:
            return [
                ReplaceComponent(
                    "strategy.first.parts", (*box.parts, NamedChildComponent("x"))
                ),
                ReplaceComponent("strategy.first.parts[2]", NamedChildComponent("new")),
            ]

    assert runtime.step() is StepStatus.ADVANCED
    runtime.add_controller(GrowThenFill())
    calls: list[int] = []
    original = _CommitPoint.earlier

    def counted(commit: Any) -> list[Position]:
        calls.append(1)
        return original(commit)

    monkeypatch.setattr(_CommitPoint, "earlier", counted)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert len(calls) == 1
    finally:
        runtime.close()


def test_a_pending_read_during_consultation_does_not_rebuild_the_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from saealib.execution.commit import _CommitPoint

    runtime = commit_runtime(first=DerivedParameterComponent())
    target = root_strategy(runtime, ScaledStrategy).first

    class Controller:
        def decide(self, observation: Any) -> None:
            for index in range(100):
                target.pending.scale = 2.0 + index
                assert target.pending.scale == 2.0 + index

    runtime.add_controller(Controller())
    calls: list[int] = []
    original = _CommitPoint._effective

    def counted(commit: Any) -> Any:
        calls.append(1)
        return original(commit)

    monkeypatch.setattr(_CommitPoint, "_effective", counted)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert calls == []
    finally:
        runtime.close()
