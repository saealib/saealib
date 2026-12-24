"""Write-time refusals of pending writes and requests."""

from __future__ import annotations

from typing import Any

import pytest
from _evaluator_limits import _runtime_configured
from _support.component_fixtures import (
    ChildContainerComponent,
    DerivedParameterComponent,
    NamedChildComponent,
)
from _support.driven_runtimes import ScriptedOptimizer, commit_runtime
from _support.narrowing import root_strategy
from _support.problems import sphere_problem_bounded_by_five
from _support.run_copies import run_copy
from _support.strategy_nodes import ScaledStrategy

from saealib.callback import ConfigurationCommittedEvent
from saealib.component import Component
from saealib.component.parameters import runtime_parameters, updates
from saealib.component.position import Position
from saealib.evaluators import SerialEvaluator
from saealib.exceptions import ConfigurationError, ReplacementRejectedError
from saealib.execution.commit import ReplaceComponent, SetParameter
from saealib.execution.driving import StepStatus


@runtime_parameters("tag")
class Root(ScriptedOptimizer):
    """A root that declares one value of its own."""

    def __init__(self, strategy: Any) -> None:
        super().__init__(strategy=strategy)
        self.tag = 1


class Slotted(Component):
    """Keep a child in a slot, which is not a place."""

    __slots__ = ("hidden",)

    def __init__(self) -> None:
        self.hidden = NamedChildComponent("hidden")


class Propertied(Component):
    """Serve a child through a property, which is not a place."""

    def __init__(self) -> None:
        self._hidden = NamedChildComponent("hidden")

    @property
    def hidden(self) -> Any:
        return self._hidden


class DeleteOnly:
    """A data descriptor that declares only ``__delete__``."""

    def __get__(self, instance: Any, owner: Any = None) -> Any:
        return instance.__dict__.get("x")

    def __delete__(self, instance: Any) -> None:
        del instance.__dict__["x"]


class Described(Component):
    """Hold an instance entry a delete-only descriptor shadows."""

    x = DeleteOnly()

    def __init__(self) -> None:
        self.__dict__["x"] = NamedChildComponent("stored")


class ClassOnly(Component):
    """Declare an attribute only on its class."""

    spare: Any = None

    def __init__(self) -> None:
        self.present = 1


class Empty(Component):
    """Hold an empty attribute and a container without a component."""

    def __init__(self) -> None:
        self.nothing = None
        self.plain = (1, 2)


class Meta(type):
    """Claim equality with ``list``."""

    def __eq__(cls, other: object) -> bool:
        return other is list or type.__eq__(cls, other)

    __hash__ = type.__hash__


class Fake(metaclass=Meta):
    """An object whose metaclass says it equals a list."""


class BadKey:
    """Count the comparisons a dictionary lookup would run."""

    calls = 0

    def __hash__(self) -> int:
        BadKey.calls += 1
        return 7

    def __eq__(self, other: object) -> bool:
        BadKey.calls += 1
        return False


class BadDict(Component):
    """Hold a component under a key the place rule cannot accept."""

    def __init__(self) -> None:
        self.parts = {"x": NamedChildComponent("x"), BadKey(): 1}


def test_a_root_replacement_is_refused_and_a_root_value_is_accepted() -> None:
    runtime = _runtime_configured(
        Root(ScaledStrategy()),
        sphere_problem_bounded_by_five(),
        SerialEvaluator(),
        seed=11,
    )
    try:
        with pytest.raises(ConfigurationError) as raised:
            runtime.request(ReplaceComponent(Position.root(), ScaledStrategy()))
        assert raised.value.code == "component_placement_changed"
        runtime.request(SetParameter(Position.root(), "tag", 2))
        assert runtime.step() is StepStatus.ADVANCED
        assert isinstance(runtime.optimization.root, Root)
        assert runtime.optimization.root.tag == 2
    finally:
        runtime.close()


def test_a_slot_is_not_a_place() -> None:
    runtime = commit_runtime(first=Slotted())
    target = root_strategy(runtime, ScaledStrategy).first
    try:
        with pytest.raises(ConfigurationError) as raised:
            target.pending.hidden = NamedChildComponent("new")
        assert raised.value.code == "component_placement_changed"
    finally:
        runtime.close()


def test_a_property_is_not_a_place() -> None:
    runtime = commit_runtime(first=Propertied())
    target = root_strategy(runtime, ScaledStrategy).first
    try:
        with pytest.raises(ConfigurationError):
            target.pending.hidden = NamedChildComponent("new")
    finally:
        runtime.close()


def test_a_delete_only_descriptor_hides_its_instance_entry() -> None:
    runtime = commit_runtime(first=Described())
    target = root_strategy(runtime, ScaledStrategy).first
    try:
        with pytest.raises(ConfigurationError):
            target.pending.x = NamedChildComponent("new")
    finally:
        runtime.close()


def test_a_class_only_attribute_is_not_a_place() -> None:
    runtime = commit_runtime(first=ClassOnly())
    target = root_strategy(runtime, ScaledStrategy).first
    try:
        with pytest.raises(ConfigurationError):
            target.pending.spare = NamedChildComponent("new")
    finally:
        runtime.close()


def test_an_empty_attribute_and_a_component_less_container_are_not_places() -> None:
    runtime = commit_runtime(first=Empty())
    target = root_strategy(runtime, ScaledStrategy).first
    try:
        with pytest.raises(ConfigurationError):
            target.pending.nothing = NamedChildComponent("new")
        with pytest.raises(ConfigurationError):
            target.pending.plain = (NamedChildComponent("new"),)
    finally:
        runtime.close()


def test_a_metaclass_equality_with_list_does_not_make_a_container() -> None:
    runtime = commit_runtime(first=ChildContainerComponent())
    target = root_strategy(runtime, ScaledStrategy).first
    try:
        with pytest.raises(ConfigurationError):
            target.pending.parts = Fake()
    finally:
        runtime.close()


def test_a_declared_name_cannot_be_replaced_but_can_be_changed_by_a_request() -> None:
    runtime = commit_runtime(first=DerivedParameterComponent())
    try:
        with pytest.raises(ConfigurationError):
            runtime.request(
                ReplaceComponent("strategy.first.scale", NamedChildComponent("x"))
            )
        with pytest.raises(ConfigurationError) as raised:
            runtime.request(
                SetParameter("strategy.first", "scale", NamedChildComponent("x"))
            )
        assert raised.value.code == "parameter_change_structural"
        runtime.request(SetParameter("strategy.first", "scale", 3.0))
        assert runtime.step() is StepStatus.ADVANCED
        assert root_strategy(runtime, ScaledStrategy).first.scale == 3.0
    finally:
        runtime.close()


def test_an_unbound_target_is_refused_at_the_request() -> None:
    runtime = commit_runtime()
    target = root_strategy(runtime, ScaledStrategy).first
    try:
        assert runtime.step() is StepStatus.ADVANCED
        runtime.store.unbind(target)
        with pytest.raises(ConfigurationError) as raised:
            runtime.request(SetParameter("strategy.first", "scale", 2.0))
        assert raised.value.code == "parameter_target_unbound"
    finally:
        runtime.close()


def test_a_dict_with_another_key_type_is_not_a_place_and_calls_no_comparison() -> None:
    runtime = commit_runtime(first=BadDict())
    BadKey.calls = 0
    try:
        with pytest.raises(ConfigurationError):
            runtime.request(ReplaceComponent('strategy.first.parts["x"]', None))
        assert BadKey.calls == 0
        assert not runtime._records
    finally:
        runtime.close()


def test_a_pending_write_from_a_handler_is_refused_by_the_commit_point() -> None:
    holder: list[Any] = []

    class Relay(Component):
        def __init__(self) -> None:
            self.level = 1

        @updates("level")
        def _level(self, level: int) -> None:
            self.level = level
            holder[0].request(SetParameter("strategy.second", "scale", 4.0))

    runtime = commit_runtime(first=Relay(), on_rejection="stop")
    holder.append(runtime)
    try:
        runtime.request(SetParameter("strategy.first", "level", 4))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is True
        cause = raised.value.__cause__
        assert isinstance(cause, ConfigurationError)
        assert cause.code == "commit_point_no_write"
    finally:
        runtime.close()


def test_a_request_from_a_declaration_is_refused_by_the_commit_point() -> None:
    from saealib.component import ParameterSpec, Role, RoleMethod, register_role

    class ColumnSource(Component):
        def get_required_attrs(self, problem: Any) -> list[Any]:
            raise NotImplementedError

    register_role(
        ColumnSource,
        Role(
            name="column_source",
            methods=(
                RoleMethod("get_required_attrs", (ParameterSpec("problem"),), "x"),
            ),
        ),
    )
    holder: list[Any] = []

    class Requester(ColumnSource):
        def get_required_attrs(self, problem: Any) -> list[Any]:
            if holder:
                holder[0].request(SetParameter("strategy.second", "scale", 4.0))
            return []

    runtime = commit_runtime(first=Requester(), on_rejection="stop")
    holder.append(runtime)
    try:
        runtime.request(
            ReplaceComponent("strategy.second", DerivedParameterComponent())
        )
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is True
        cause = raised.value.__cause__
        assert isinstance(cause, ConfigurationError)
        assert cause.code == "commit_point_no_write"
    finally:
        runtime.close()


def test_a_request_from_a_root_getter_is_refused_by_the_commit_point() -> None:
    holder: list[Any] = []

    class ReadingRoot(ScriptedOptimizer):
        @property
        def completion(self) -> str:
            if holder:
                holder[0].request(SetParameter("strategy.second", "scale", 4.0))
            return "complete_batch"

    runtime = _runtime_configured(
        ReadingRoot(strategy=ScaledStrategy()),
        sphere_problem_bounded_by_five(),
        SerialEvaluator(),
        seed=11,
        on_rejection="stop",
    )
    holder.append(runtime)
    try:
        runtime.request(
            ReplaceComponent("strategy.second", DerivedParameterComponent())
        )
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is True
        cause = raised.value.__cause__
        assert isinstance(cause, ConfigurationError)
        assert cause.code == "commit_point_no_write"
    finally:
        runtime.close()


def test_an_event_handler_may_hold_a_change_for_the_next_commit_point() -> None:
    runtime = commit_runtime()
    target = root_strategy(runtime, ScaledStrategy).first
    seen: list[Any] = []

    def handler(event: ConfigurationCommittedEvent) -> None:
        seen.append(event)
        target.pending.scale = 4.0
        runtime.request(SetParameter("strategy.second", "scale", 5.0))

    runtime.callbacks.register(ConfigurationCommittedEvent, handler)
    try:
        runtime.request(
            ReplaceComponent("strategy.second", DerivedParameterComponent())
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert seen
        assert target.scale == 1.0
        assert len(runtime._records.take()) == 2
        assert runtime.step() is StepStatus.ADVANCED
        assert target.scale == 4.0
        assert root_strategy(runtime, ScaledStrategy).second.scale == 5.0
    finally:
        runtime.close()


def test_a_non_conforming_dict_from_a_whole_record_is_undone() -> None:
    runtime = commit_runtime(first=ChildContainerComponent(), on_rejection="stop")
    box = root_strategy(runtime, ScaledStrategy).first
    original = box.parts
    candidate = {"kept": NamedChildComponent("kept"), BadKey(): 1}
    BadKey.calls = 0
    try:
        runtime.request(ReplaceComponent("strategy.first.parts", candidate))
        runtime.request(ReplaceComponent("strategy.first.second", candidate["kept"]))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is True
        assert box.parts is original
        assert BadKey.calls == 0
    finally:
        runtime.close()


def test_a_candidate_cycle_without_a_component_is_accepted() -> None:
    cycle: list[Any] = []
    cycle.append(cycle)
    candidate = [NamedChildComponent("incoming"), cycle]
    runtime = commit_runtime(first=ChildContainerComponent())
    box = root_strategy(runtime, ScaledStrategy).first
    try:
        runtime.request(ReplaceComponent("strategy.first.parts", candidate))
        assert runtime.step() is StepStatus.ADVANCED
        assert type(box.parts) is list
        assert box.parts[0] is run_copy(runtime, candidate[0])
        assert box.parts[1] is not cycle
        assert box.parts[1][0] is box.parts[1]
        assert cycle[0] is cycle
        assert box.parts[0].name == "incoming"
    finally:
        runtime.close()


def test_a_candidate_holding_a_component_in_an_unsupported_container_is_refused() -> (
    None
):
    class ListSubclass(list):
        pass

    for value in (
        [ListSubclass([NamedChildComponent("inner")])],
        {NamedChildComponent("key"): None},
    ):
        runtime = commit_runtime(first=ChildContainerComponent())
        try:
            with pytest.raises(ConfigurationError):
                runtime.request(ReplaceComponent("strategy.first.parts", value))
            assert not runtime._records
        finally:
            runtime.close()


def test_a_nested_builtin_container_candidate_is_applied() -> None:
    value = [[NamedChildComponent("inner")]]
    runtime = commit_runtime(first=ChildContainerComponent())
    box = root_strategy(runtime, ScaledStrategy).first
    try:
        runtime.request(ReplaceComponent("strategy.first.parts", value))
        assert runtime.step() is StepStatus.ADVANCED
        assert box.parts == [[run_copy(runtime, value[0][0])]]
        assert box.parts is not value and box.parts[0] is not value[0]
        assert box.parts[0][0].name == "inner"
    finally:
        runtime.close()


def test_a_candidate_holding_a_component_in_a_wrapper_is_accepted() -> None:
    class Wrapper:
        def __init__(self) -> None:
            self.child = NamedChildComponent("wrapped")

    wrapper, leaf = Wrapper(), NamedChildComponent("placed")
    runtime = commit_runtime(first=ChildContainerComponent())
    box = root_strategy(runtime, ScaledStrategy).first
    try:
        runtime.request(ReplaceComponent("strategy.first.parts", [wrapper, leaf]))
        assert runtime.step() is StepStatus.ADVANCED
        assert type(box.parts[0]) is Wrapper
        assert box.parts[0] is not wrapper
        assert box.parts[0].child.name == "wrapped"
        assert box.parts[1] is run_copy(runtime, leaf)
    finally:
        runtime.close()
