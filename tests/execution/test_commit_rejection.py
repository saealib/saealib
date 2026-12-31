"""Rejection classification, outcomes, and the payload of a refusal."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.component_fixtures import (
    ChildContainerComponent,
    DeclaringActionComponent,
    DerivedParameterComponent,
    Drawer,
    FailingHandlerComponent,
    NamedChildComponent,
    ScoreColumns,
    SlotComponent,
)
from _support.driven_runtimes import ScriptedOptimizer, commit_runtime
from _support.driven_runtimes import polling_runtime as _refill_make
from _support.narrowing import root_strategy
from _support.polling_evaluators import PollEvaluator
from _support.problems import sphere_problem_bounded_by_five
from _support.strategy_nodes import RefillingStrategy as RefillNode
from _support.strategy_nodes import ScaledStrategy

from saealib import InequalityConstraint, Problem, ViolationAggregator
from saealib.component import Component
from saealib.component.config import _construction_argument_value
from saealib.component.parameters import runtime_parameters, updates
from saealib.component.position import Position
from saealib.evaluators import SerialEvaluator
from saealib.exceptions import (
    ConfigurationError,
    ReplacementRejectedError,
    ValidationError,
)
from saealib.execution import commit as commit_module
from saealib.execution.commit import MISSING, ReplaceComponent, SetParameter
from saealib.execution.driving import StepStatus
from saealib.population import PopulationAttribute


@runtime_parameters("value")
class Broken(Component):
    """Fail in its setter after changing its own child."""

    def __init__(self, error: BaseException) -> None:
        self._value = 0
        self.error = error
        self.child = NamedChildComponent("child")

    @property
    def value(self) -> int:
        return self._value

    @value.setter
    def value(self, value: int) -> None:
        self._value = int(value)
        self.child = NamedChildComponent("other")
        raise self.error


@runtime_parameters("first")
class Rejecting(Component):
    """Write its own values and derived attributes, then refuse with validation."""

    def __init__(self, log: list[str], fail: bool = True) -> None:
        self._first = 0
        self.second = 0
        self.derived = 0
        self.removed = "kept"
        self.log = log
        self.fail = fail

    @property
    def first(self) -> int:
        return self._first

    @first.setter
    def first(self, value: int) -> None:
        self.log.append("first")
        self._first = int(value)

    @updates("second")
    def _second(self, second: int) -> None:
        self.log.append("second")
        self.second = second
        self.derived = self._first + second
        self.extra = second
        del self.removed
        if self.fail:
            raise ValidationError("second is invalid")


@runtime_parameters("a")
class Nested(Component):
    """Call ``set_params`` again from its own setter."""

    def __init__(self, swallow: bool) -> None:
        self._a = 0
        self.swallow = swallow

    @property
    def a(self) -> int:
        return self._a

    @a.setter
    def a(self, value: int) -> None:
        self._a = int(value)
        try:
            self.set_params(undeclared=1)
        except ConfigurationError:
            if not self.swallow:
                raise


class Iterating(ScoreColumns):
    """Close the run while its declaration is iterated."""

    def __init__(self, holder: list[Any], log: list[str]) -> None:
        self.holder = holder
        self.log = log
        self.armed = holder

    def get_required_attrs(self, problem: Any) -> Any:
        return self._items()

    def _items(self) -> Any:
        if not self.armed:
            return
        self.log.append("first")
        yield PopulationAttribute("score", float, (), 0.0)
        if self.holder:
            self.holder[0].close()
        self.log.append("second")
        yield PopulationAttribute("other", float, (), 0.0)
        self.log.append("third")
        yield PopulationAttribute("third", float, (), 0.0)


def test_a_structural_rejection_is_recoverable_and_undoes_its_writes() -> None:
    runtime = commit_runtime(first=ChildContainerComponent(), on_rejection="stop")
    box = root_strategy(runtime, ScaledStrategy).first
    original = box.parts
    try:
        runtime.request(ReplaceComponent("strategy.first.parts[1]", box.parts[0]))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is True
        assert box.parts is original
        assert not runtime._records
        assert len(raised.value.commands) == 1
        assert runtime.step() is StepStatus.ADVANCED
    finally:
        runtime.close()


def test_a_seed_failure_is_recoverable_and_undoes_the_placement() -> None:
    class BadSeed(Component):
        def __init__(self) -> None:
            self.seed = -1

    runtime = commit_runtime(first=ChildContainerComponent(), on_rejection="stop")
    box = root_strategy(runtime, ScaledStrategy).first
    original = box.first
    try:
        runtime.request(ReplaceComponent("strategy.first.first", BadSeed()))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is True
        assert box.first is original
        assert not runtime._records
        assert len(raised.value.commands) == 1
        assert runtime.step() is StepStatus.ADVANCED
    finally:
        runtime.close()


def test_a_declaration_that_replaces_a_child_then_raises_is_not_recoverable() -> None:
    box = ChildContainerComponent()
    other = NamedChildComponent("other")
    armed: list[int] = []

    def action() -> None:
        if armed:
            vars(box)["first"] = other
            raise RuntimeError("declaration failed")

    box.second = DeclaringActionComponent(action)
    runtime = commit_runtime(first=box)
    armed.append(1)
    try:
        runtime.request(ReplaceComponent("strategy.generator", Drawer()))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is False
        assert isinstance(raised.value.__cause__, RuntimeError)
        assert box.first is other
        assert runtime.fatal
        assert runtime._records
    finally:
        runtime.close()


def test_a_declaration_that_raises_without_replacing_is_recoverable() -> None:
    box = ChildContainerComponent()
    armed: list[int] = []

    def action() -> None:
        if armed:
            raise RuntimeError("declaration failed")

    box.second = DeclaringActionComponent(action)
    runtime = commit_runtime(first=box, on_rejection="stop")
    armed.append(1)
    try:
        runtime.request(ReplaceComponent("strategy.generator", Drawer()))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is True
        assert not runtime._records
        assert len(raised.value.commands) == 1
        assert runtime.step() is StepStatus.ADVANCED
    finally:
        runtime.close()


def test_a_declaration_returning_after_an_invalid_placement_is_not_recoverable() -> (
    None
):
    box = ChildContainerComponent()
    other = NamedChildComponent("other")
    armed: list[int] = []

    def action() -> None:
        if armed:
            vars(box)["first"] = other

    box.second = DeclaringActionComponent(action)
    runtime = commit_runtime(first=box)
    armed.append(1)
    try:
        runtime.request(ReplaceComponent("strategy.generator", Drawer()))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is False
        assert box.first is other
    finally:
        runtime.close()


def test_a_setter_failure_is_not_recoverable_and_keeps_the_values() -> None:
    error = RuntimeError("setter refused")
    runtime = commit_runtime(first=Broken(error))
    target = root_strategy(runtime, ScaledStrategy).first
    try:
        runtime.request(SetParameter("strategy.first", "value", 3))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is False
        assert raised.value.__cause__ is error
        assert target.value == 3
        assert target.child.name == "other"
        assert runtime.fatal
    finally:
        runtime.close()


@pytest.mark.parametrize("policy", ["continue", "stop"])
def test_validation_error_restores_values_and_follows_the_rejection_policy(
    policy: str,
) -> None:
    log: list[str] = []
    target = Rejecting(log)
    runtime = commit_runtime(first=target, on_rejection=policy)
    node = root_strategy(runtime, ScaledStrategy)
    version = runtime.configuration_version
    try:
        runtime.request(SetParameter("strategy.first", "first", 5))
        runtime.request(SetParameter("strategy.first", "second", 7))
        if policy == "continue":
            with pytest.warns(RuntimeWarning, match="ValidationError refused a change"):
                assert runtime.step() is StepStatus.ADVANCED
            assert node.calls == 1
        else:
            with pytest.raises(ReplacementRejectedError) as raised:
                runtime.step()
            error = raised.value
            assert error.recoverable is True
            assert isinstance(error.__cause__, ValidationError)
            assert [diagnostic.code for diagnostic in error.diagnostics] == [
                "parameter_change_refused"
            ]
            assert error.version == version
            assert runtime.ledger.charged == 0
            assert not runtime.fatal
        assert runtime.configuration_version == version
        assert (target.first, target.second, target.derived, target.removed) == (
            0,
            0,
            0,
            "kept",
        )
        assert not hasattr(target, "extra")
        assert log == ["first", "second"]
    finally:
        runtime.close()


def test_validation_error_restores_earlier_components_and_construction_records() -> (
    None
):
    log: list[str] = []
    tuned = DerivedParameterComponent()
    target = Rejecting(log)
    runtime = commit_runtime(first=tuned, second=target, on_rejection="stop")
    record = _construction_argument_value(tuned, "scale")
    try:
        runtime.request(SetParameter("strategy.first", "scale", 4.0))
        runtime.request(SetParameter("strategy.second", "second", 7))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is True
        assert tuned.scale == 1.0
        assert _construction_argument_value(tuned, "scale") == record == (True, 1.0)
        assert (target.first, target.second, target.derived, target.removed) == (
            0,
            0,
            0,
            "kept",
        )
        assert not hasattr(target, "extra")
        assert log == ["second"]
    finally:
        runtime.close()


def test_validation_error_restores_a_replacement_with_values_before_publication() -> (
    None
):
    @runtime_parameters("scale")
    class Declaring(ScoreColumns):
        def __init__(self, scale: float = 1.0) -> None:
            self.scale = scale

    log: list[str] = []
    tuned = DerivedParameterComponent()
    target = Rejecting(log)
    runtime = commit_runtime(first=tuned, second=target, on_rejection="stop")
    try:
        assert runtime.step() is StepStatus.ADVANCED
        version = runtime.configuration_version
        published = runtime.optimization.published
        schema = list(published.population.schema)
        charged = runtime.ledger.charged
        replacement = Declaring(scale=3.0)
        runtime.request(ReplaceComponent("strategy.first", replacement))
        runtime.request(SetParameter("strategy.first", "scale", 7.0))
        runtime.request(SetParameter("strategy.second", "second", 7))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is True
        assert raised.value.version == version
        assert runtime.configuration_version == version
        assert runtime.optimization.published is published
        assert list(runtime.optimization.published.population.schema) == schema
        assert "score" not in schema
        assert runtime.ledger.charged == charged
        assert root_strategy(runtime, ScaledStrategy).first is tuned
        assert replacement.scale == 3.0
        assert _construction_argument_value(replacement, "scale") == (True, 3.0)
        assert not hasattr(target, "extra")
        assert (target.derived, target.removed) == (0, "kept")
        assert log == ["second"]
    finally:
        runtime.close()


def test_validation_error_restores_written_and_cleared_slot_parameters() -> None:
    log: list[int] = []

    class Slotted(Component):
        __slots__ = ("derived", "extra", "value")

        def __init__(self, log: list[int]) -> None:
            self.value = 1
            self.derived = 2
            self.log = log

        @updates("value")
        def _value(self, value: int) -> None:
            self.log.append(value)
            self.value = value
            self.derived = value * 2
            self.extra = value
            raise ValidationError("slot refused")

    target = Slotted(log)
    runtime = commit_runtime(first=target, on_rejection="stop")
    try:
        runtime.request(SetParameter("strategy.first", "value", 5))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is True
        assert (target.value, target.derived) == (1, 2)
        assert not hasattr(target, "extra")
        assert log == [5]
    finally:
        runtime.close()


@pytest.mark.parametrize("policy", ["continue", "stop"])
def test_validation_error_restores_a_replaced_instance_dictionary(policy: str) -> None:
    class ReplacingDictionary(Component):
        def __init__(self) -> None:
            self.gain = 1
            self.derived = 0
            self.log: list[int] = []

        @updates("gain")
        def _gain(self, gain: int) -> None:
            self.log.append(gain)
            self.__dict__ = dict(vars(self))
            self.gain = gain
            self.derived = gain
            raise ValidationError("dictionary refused")

    target = ReplacingDictionary()
    original = target.__dict__
    runtime = commit_runtime(first=target, on_rejection=policy)
    try:
        runtime.request(SetParameter("strategy.first", "gain", 5))
        if policy == "continue":
            with pytest.warns(RuntimeWarning, match="ValidationError refused a change"):
                assert runtime.step() is StepStatus.ADVANCED
        else:
            with pytest.raises(ReplacementRejectedError) as raised:
                runtime.step()
            assert raised.value.recoverable is True
        assert target.__dict__ is original
        assert (target.gain, target.derived) == (1, 0)
        assert target.log == [5]
    finally:
        runtime.close()


def test_a_nested_set_params_that_is_caught_leaves_the_outer_change() -> None:
    runtime = commit_runtime(first=Nested(swallow=True))
    target = root_strategy(runtime, ScaledStrategy).first
    try:
        runtime.request(SetParameter("strategy.first", "a", 2))
        assert runtime.step() is StepStatus.ADVANCED
        assert target.a == 2
    finally:
        runtime.close()


def test_a_nested_set_params_that_propagates_is_a_rejection() -> None:
    runtime = commit_runtime(first=Nested(swallow=False), on_rejection="stop")
    target = root_strategy(runtime, ScaledStrategy).first
    try:
        runtime.request(SetParameter("strategy.first", "a", 2))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is True
        assert isinstance(raised.value.__cause__, ConfigurationError)
        assert target.a == 0
    finally:
        runtime.close()


def test_a_configuration_error_from_the_commit_point_propagates() -> None:
    runtime = commit_runtime(first=ChildContainerComponent(), on_rejection="stop")
    box = root_strategy(runtime, ScaledStrategy).first
    original = box.second
    error = ConfigurationError("the copy failed")
    try:
        runtime.request(ReplaceComponent("strategy.first.second", ScoreColumns()))
        from saealib.execution import _driver as driver_module

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(driver_module, "_copy_collection", _raiser(error))
            with pytest.raises(ConfigurationError) as raised:
                runtime.step()
        assert raised.value is error
        assert box.second is original
        assert runtime._records
        assert not runtime.fatal
    finally:
        runtime.close()


def _raiser(error: BaseException) -> Any:
    def raise_it(*args: Any, **kwargs: Any) -> Any:
        raise error

    return raise_it


def test_continue_warns_and_consumes_the_records_it_took() -> None:
    runtime = commit_runtime(first=ChildContainerComponent())
    box = root_strategy(runtime, ScaledStrategy).first
    version = runtime.configuration_version
    original = box.parts
    try:
        runtime.request(ReplaceComponent("strategy.first.parts[1]", box.parts[0]))
        with pytest.warns(RuntimeWarning):
            assert runtime.step() is StepStatus.ADVANCED
        assert not runtime._records
        assert box.parts is original
        assert runtime.configuration_version == version
    finally:
        runtime.close()


def test_a_non_recoverable_stop_keeps_the_error_and_close_clears_the_records() -> None:
    error = RuntimeError("setter refused")
    runtime = commit_runtime(first=FailingHandlerComponent(error))
    try:
        runtime.request(SetParameter("strategy.first", "level", 3))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        fatal = raised.value
        assert runtime._records
        with pytest.raises(ReplacementRejectedError) as again:
            runtime.step()
        assert again.value is fatal
        runtime.close()
        assert not runtime._records
    finally:
        runtime.close()


def test_a_keyboard_interrupt_before_the_change_is_undone() -> None:
    class InterruptingSeed(Component):
        def __init__(self) -> None:
            self.scale = 1

        @property
        def seed(self) -> int:
            raise KeyboardInterrupt

        @seed.setter
        def seed(self, value: int) -> None:
            raise AttributeError("seed is read-only")

    runtime = commit_runtime(first=ChildContainerComponent())
    box = root_strategy(runtime, ScaledStrategy).first
    original = box.first
    try:
        runtime.request(ReplaceComponent("strategy.first.first", InterruptingSeed()))
        with pytest.raises(KeyboardInterrupt):
            runtime.step()
        assert box.first is original
        assert runtime._records
        assert not runtime.fatal
    finally:
        runtime.close()


def test_a_keyboard_interrupt_after_the_change_is_fatal() -> None:
    runtime = commit_runtime(first=Broken(KeyboardInterrupt()))
    target = root_strategy(runtime, ScaledStrategy).first
    try:
        runtime.request(SetParameter("strategy.first", "value", 3))
        with pytest.raises(KeyboardInterrupt):
            runtime.step()
        assert target.value == 3
        assert runtime.fatal
    finally:
        runtime.close()


def test_a_keyboard_interrupt_inside_the_publication_is_fatal_without_event() -> None:
    runtime = commit_runtime(first=ChildContainerComponent())
    seen: list[Any] = []
    from saealib.callback import ConfigurationCommittedEvent

    runtime.callbacks.register(ConfigurationCommittedEvent, seen.append)

    def interrupt(*args: Any, **kwargs: Any) -> Any:
        raise KeyboardInterrupt

    try:
        runtime.request(
            ReplaceComponent("strategy.first.first", NamedChildComponent("new"))
        )
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(runtime.streams, "_commit_entering", interrupt)
            with pytest.raises(KeyboardInterrupt):
                runtime.step()
        assert runtime.fatal
        assert seen == []
    finally:
        runtime.close()


def test_a_keyboard_interrupt_between_two_raw_writes_is_undone() -> None:
    runtime = commit_runtime(first=ChildContainerComponent())
    box = root_strategy(runtime, ScaledStrategy).first
    original = box.parts
    calls: list[int] = []
    rebuild = commit_module._rebuild

    def interrupting(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return rebuild(*args, **kwargs)

    try:
        runtime.request(
            ReplaceComponent("strategy.first.parts[0]", NamedChildComponent("a"))
        )
        runtime.request(
            ReplaceComponent("strategy.first.parts[1]", NamedChildComponent("b"))
        )
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(commit_module, "_rebuild", interrupting)
            with pytest.raises(KeyboardInterrupt):
                runtime.step()
        assert box.parts is original
        assert runtime._records
        assert not runtime.fatal
    finally:
        runtime.close()


def test_an_exit_check_failure_is_not_recoverable() -> None:
    box = ChildContainerComponent()
    other = NamedChildComponent("other")
    armed: list[int] = []

    def action() -> None:
        if armed:
            vars(box)["first"] = other
            raise RuntimeError("declaration failed")

    box.second = DeclaringActionComponent(action)
    runtime = commit_runtime(first=box)
    generator = root_strategy(runtime, ScaledStrategy).generator
    armed.append(1)
    try:
        runtime.request(ReplaceComponent("strategy.generator", Drawer()))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is False
        assert isinstance(raised.value.__cause__, RuntimeError)
        assert box.first is other
        assert runtime.fatal
        assert runtime._records
        assert root_strategy(runtime, ScaledStrategy).generator is not generator
    finally:
        runtime.close()


def test_a_seed_getter_that_replaces_the_written_attribute_is_not_recoverable() -> None:
    box = ChildContainerComponent()
    other = NamedChildComponent("other")

    class Replacing(Component):
        @property
        def seed(self) -> int:
            vars(box)["first"] = other
            raise RuntimeError("seed failed")

        @seed.setter
        def seed(self, value: int) -> None:
            raise AttributeError("seed is read-only")

    runtime = commit_runtime(first=box)
    try:
        runtime.request(ReplaceComponent("strategy.first.first", Replacing()))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is False
        assert isinstance(raised.value.__cause__, RuntimeError)
        assert box.first is other
        assert runtime.fatal
    finally:
        runtime.close()


def test_a_root_getter_close_stops_before_the_next_getter() -> None:
    reads: list[str] = []

    class ClosingRoot(ScriptedOptimizer):
        @property
        def completion(self) -> str:
            if armed:
                reads.append("completion")
                holder[0].close()
            return "complete_batch"

        @property
        def refill(self) -> bool:
            if armed:
                reads.append("refill")
            return False

    holder: list[Any] = []
    armed: list[int] = []
    runtime = _runtime_configured(
        ClosingRoot(strategy=ScaledStrategy()),
        sphere_problem_bounded_by_five(),
        SerialEvaluator(),
        seed=11,
    )
    holder.append(runtime)
    armed.append(1)
    try:
        runtime.request(
            ReplaceComponent("strategy.second", DerivedParameterComponent())
        )
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert reads == ["completion"]
        assert runtime.closed
    finally:
        runtime.close()


def test_a_declaration_iterator_close_stops_before_the_next_element() -> None:
    holder: list[Any] = []
    log: list[str] = []
    box = ChildContainerComponent(second=Iterating(holder, log))
    runtime = commit_runtime(first=box)
    holder.append(runtime)
    try:
        runtime.request(ReplaceComponent("strategy.generator", Drawer()))
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert log == ["first", "second"]
    finally:
        runtime.close()


def test_the_payload_reports_a_missing_previous_value() -> None:
    runtime = commit_runtime(first=ChildContainerComponent(), on_rejection="stop")
    box = root_strategy(runtime, ScaledStrategy).first
    try:
        box.pending.parts = (*box.parts, NamedChildComponent("third"))
        runtime.request(
            ReplaceComponent("strategy.first.parts[2]", NamedChildComponent("new"))
        )
        del box.pending.parts
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        changes = raised.value.changes
        assert len(changes) == 1
        assert changes[0].previous is MISSING
        assert changes[0].current.name == "new"
        assert changes[0].position == runtime.tree.position_of(box).child_attribute(
            "parts"
        ).child_index(2)
    finally:
        runtime.close()


def test_the_payload_reports_an_existing_none_element() -> None:
    box = ChildContainerComponent()
    vars(box)["parts"] = (NamedChildComponent("p0"), None)
    runtime = commit_runtime(
        first=box, second=FailingHandlerComponent(RuntimeError("refused"))
    )
    try:
        runtime.request(
            ReplaceComponent("strategy.first.parts[1]", NamedChildComponent("new"))
        )
        runtime.request(SetParameter("strategy.second", "level", 3))
        runtime = runtime
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        changes = raised.value.changes
        place = next(change for change in changes if change.position is not None)
        assert place.previous is None
        assert place.current.name == "new"
    finally:
        runtime.close()


class _RecordedCopies(SlotComponent):
    """Keep every copy made of the component."""

    def __init__(self) -> None:
        self.copies: list[Any] = []

    def __deepcopy__(self, memo: Any) -> Any:
        self.copies.append(type(self)())
        return self.copies[-1]


def test_the_payload_reports_a_child_written_after_its_parent() -> None:
    box = ChildContainerComponent()
    parent = NamedChildComponent("parent")
    old_child = _RecordedCopies()
    parent.child = old_child
    runtime = commit_runtime(
        first=box, second=FailingHandlerComponent(RuntimeError("refused"))
    )
    try:
        runtime.request(ReplaceComponent("strategy.first.first", parent))
        runtime.request(
            ReplaceComponent("strategy.first.first.child", NamedChildComponent("final"))
        )
        runtime.request(SetParameter("strategy.second", "level", 3))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        changes = raised.value.changes
        assert changes[0].current is parent
        (copied,) = old_child.copies
        assert changes[1].previous is copied
        assert parent.child is old_child
    finally:
        runtime.close()


def test_an_invalid_on_rejection_does_not_preempt_an_existing_failure() -> None:
    from saealib.component._bindings import _binding_of

    root = ScriptedOptimizer(strategy=ScaledStrategy())
    with pytest.raises(ValidationError, match="failed_trial_results"):
        _runtime_configured(
            root,
            sphere_problem_bounded_by_five(),
            SerialEvaluator(),
            seed=11,
            failed_trial_results="bad",
            on_rejection="bad",
        )
    assert _binding_of(root) is None
    root = ScriptedOptimizer(strategy=ScaledStrategy())
    with pytest.raises(ValidationError, match="on_rejection"):
        _runtime_configured(
            root,
            sphere_problem_bounded_by_five(),
            SerialEvaluator(),
            seed=11,
            on_rejection="bad",
        )
    assert _binding_of(root) is None


@runtime_parameters("completion")
class Refilling(RefillNode):
    """Declare the completion fact so a pending change can alter it."""


@runtime_parameters("supports_async_refill")
class Planner(ScaledStrategy):
    """Declare the refill capability so a pending change can alter it."""

    def __init__(self) -> None:
        super().__init__()
        self.supports_async_refill = False


class PromotionOptimizer(ScriptedOptimizer):
    """Report a promotion planner so a refill conflict can be reached."""

    @property
    def promotion_planner(self) -> bool:
        return True


def test_a_fact_change_while_a_plan_is_outstanding_stops() -> None:
    node = Refilling(n=1)
    runtime = _refill_make(node, PollEvaluator(delay=2), max_pending=1)
    try:
        for _ in range(40):
            if runtime.optimization._outstanding(None):
                break
            runtime.step()
        old_completion = runtime.optimization.completion
        assert runtime.optimization._outstanding(None)
        node.pending.completion = "partial_allowed"
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is False
        assert runtime.optimization.completion is old_completion
        assert node.completion == "partial_allowed"
        assert runtime.fatal
        runtime.close()
        assert not runtime._records
    finally:
        runtime.close()


def test_a_value_change_that_newly_refills_with_a_planner_is_refused() -> None:
    node = Planner()
    runtime = _runtime_configured(
        PromotionOptimizer(strategy=node),
        sphere_problem_bounded_by_five(),
        SerialEvaluator(),
        seed=11,
        max_pending=1,
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        node.pending.supports_async_refill = True
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is False
        assert runtime.fatal
        assert not runtime.optimization.refill
    finally:
        runtime.close()


def test_a_held_place_record_suppresses_a_fresh_proposal() -> None:
    from _support.component_fixtures import WriteRecordingComponent

    node = Refilling(n=1)
    runtime = _refill_make(node, PollEvaluator(delay=2), max_pending=4)
    try:
        for _ in range(40):
            runtime.step()
            if runtime.optimization._outstanding(None):
                break
        assert runtime.optimization._outstanding(None)
        proposed = len(node.proposed)
        runtime.request(
            ReplaceComponent("strategy.recorder", WriteRecordingComponent())
        )
        assert runtime._records.holds_waiting()
        for _ in range(20):
            if not runtime.optimization._outstanding(None):
                break
            runtime.step()
            assert len(node.proposed) == proposed
        assert not runtime.optimization._outstanding(None)
    finally:
        runtime.close()


@runtime_parameters("scale")
class ScaledAggregator(ViolationAggregator):
    """Scale every aggregated violation by one parameter."""

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = float(scale)

    def aggregate(self, violations, x, g):
        del x, g
        return self.scale * np.sum(violations, axis=1)


def test_an_aggregator_parameter_waits_for_inflight_evaluations() -> None:
    problem = Problem(
        func=lambda x: float(x[0]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[InequalityConstraint(lambda x: float(x[0] - 0.5))],
    )
    node = Refilling(n=1)
    root = ScriptedOptimizer(strategy=node, violation_aggregator=ScaledAggregator(1.0))
    runtime = _runtime_configured(
        root, problem, PollEvaluator(delay=2), seed=11, max_pending=4
    )
    try:
        for _ in range(40):
            runtime.step()
            if runtime.optimization._outstanding(None):
                break
        assert runtime.optimization._outstanding(None)
        assert runtime.optimization.root.violation_aggregator.scale == 1.0
        runtime.request(SetParameter("violation_aggregator", "scale", 5.0))
        runtime.step()
        assert runtime.optimization._outstanding(None)
        assert runtime.optimization.root.violation_aggregator.scale == 1.0
        assert runtime._records
        for _ in range(40):
            runtime.step()
            if not runtime._records:
                break
        assert runtime.optimization.root.violation_aggregator.scale == 5.0
    finally:
        runtime.close()


@runtime_parameters("supports_async_refill")
class RefillingFact(RefillNode):
    """Declare the refill capability so a pending change can alter it."""


def test_a_refill_fact_change_while_a_plan_is_outstanding_stops() -> None:
    node = RefillingFact(n=1)
    runtime = _refill_make(node, PollEvaluator(delay=2), max_pending=4)
    try:
        for _ in range(40):
            runtime.step()
            if runtime.optimization._outstanding(None):
                break
        assert runtime.optimization._outstanding(None)
        old_refill = runtime.optimization.refill
        node.pending.supports_async_refill = False
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is False
        assert any(d.code == "root_facts_changed" for d in raised.value.diagnostics)
        assert runtime.optimization.refill is old_refill
        assert node.supports_async_refill is False
        assert runtime.optimization._outstanding(None)
        assert runtime._records
    finally:
        runtime.close()


def test_a_completion_change_with_only_a_retry_memory_stops() -> None:
    node = Refilling(n=1)
    expected = LookupError("first delivery fails")
    node.fail_on_apply[1] = expected
    runtime = _refill_make(node, SerialEvaluator())
    try:
        with pytest.raises(LookupError) as raised:
            runtime.step()
        assert raised.value is expected
        assert runtime.optimization.open_step is None
        assert runtime.optimization._memory[0].proposed
        assert not runtime.optimization._outstanding(None)
        node.pending.completion = "partial_allowed"
        old_completion = runtime.optimization.completion
        with pytest.raises(ReplacementRejectedError) as rejected:
            runtime.step()
        assert not rejected.value.recoverable
        assert rejected.value is runtime._fatal
        assert any(d.code == "root_facts_changed" for d in rejected.value.diagnostics)
        assert runtime.optimization.completion is old_completion
        assert node.completion == "partial_allowed"
    finally:
        runtime.close()


def test_a_user_exception_with_a_diagnostics_property_is_not_read() -> None:
    class DiagnosticError(Exception):
        @property
        def diagnostics(self) -> Any:
            raise AssertionError("diagnostics accessed")

    runtime = commit_runtime(first=Broken(DiagnosticError()))
    try:
        runtime.request(SetParameter("strategy.first", "value", 31))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert isinstance(raised.value.__cause__, DiagnosticError)
        assert raised.value.diagnostics[0].code == "parameter_change_refused"
        assert "DiagnosticError" in raised.value.diagnostics[0].message
        assert runtime._fatal is raised.value
    finally:
        runtime.close()


def test_a_tree_check_rejection_carries_the_source_of_its_single_cause() -> None:
    shared = NamedChildComponent("foreign")
    first_run = commit_runtime(first=shared)
    runtime = commit_runtime(first=ChildContainerComponent(), on_rejection="stop")

    class FromController:
        def decide(self, observation: Any) -> list[Any]:
            return [ReplaceComponent("strategy.first", shared)]

    runtime.add_controller(FromController())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.source == "controller 0 (FromController)"
        assert raised.value.changes[0].source == "controller 0 (FromController)"
        assert raised.value.diagnostics[0].path == Position.parse("strategy.first")
    finally:
        runtime.close()
        first_run.close()


def test_a_user_library_exception_subclass_is_not_read() -> None:
    class SubclassError(ConfigurationError):
        def __getattribute__(self, name: str) -> Any:
            if name == "diagnostics":
                raise AssertionError("user diagnostics accessed")
            return super().__getattribute__(name)

    error = SubclassError("nope")
    runtime = commit_runtime(first=Broken(error))
    try:
        runtime.request(SetParameter("strategy.first", "value", 31))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.__cause__ is error
        assert raised.value.diagnostics[0].path == Position.parse("strategy.first")
        assert raised.value.diagnostics[0].code == "parameter_change_refused"
        assert runtime._fatal is raised.value
        assert root_strategy(runtime, ScaledStrategy).first.value == 31
    finally:
        runtime.close()


def test_a_library_diagnostic_above_the_call_position_is_not_reused() -> None:
    from saealib.diagnostics import Diagnostic, Severity

    error = ConfigurationError(
        "elsewhere",
        diagnostics=(
            Diagnostic(
                severity=Severity.ERROR,
                code="elsewhere",
                message="elsewhere",
                path=Position.parse("strategy.other"),
            ),
        ),
    )
    runtime = commit_runtime(first=Broken(error))
    try:
        runtime.request(SetParameter("strategy.first", "value", 31))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.__cause__ is error
        assert raised.value.diagnostics[0].path == Position.parse("strategy.first")
        assert raised.value.diagnostics[0].code == "parameter_change_refused"
    finally:
        runtime.close()


def test_a_duplicate_placement_rejection_carries_the_source_of_its_cause() -> None:
    box = ChildContainerComponent()
    runtime = commit_runtime(first=box, on_rejection="stop")

    class GiveDuplicate:
        def decide(self, observation: Any) -> list[Any]:
            return [ReplaceComponent("strategy.first.first", box.second)]

    try:
        assert runtime.step() is StepStatus.ADVANCED
        runtime.add_controller(GiveDuplicate())
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.source == "controller 0 (GiveDuplicate)"
        assert raised.value.changes[0].source == "controller 0 (GiveDuplicate)"
        assert raised.value.diagnostics[0].path == Position.parse(
            "strategy.first.second"
        )
    finally:
        runtime.close()


def test_a_setter_that_closes_and_raises_reports_the_close() -> None:
    import warnings

    holder: list[Any] = []

    @runtime_parameters("value")
    class Closer(Component):
        def __init__(self) -> None:
            self._value = 0

        @property
        def value(self) -> int:
            return self._value

        @value.setter
        def value(self, value: int) -> None:
            self._value = int(value)
            holder[0].close()
            raise LookupError("after close")

    runtime = commit_runtime(first=Closer())
    holder.append(runtime)
    try:
        runtime.request(SetParameter("strategy.first", "value", 5))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ConfigurationError) as raised:
                runtime.step()
        assert raised.value.code == "runtime_closed"
        assert raised.value.__cause__ is None
        assert runtime._fatal is None
        assert runtime.closed
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    finally:
        runtime.close()


@pytest.mark.parametrize("policy", ("continue", "stop"))
def test_a_rejection_keeps_a_held_structural_record(policy: str) -> None:
    from _support.runtime_control import advance_to_step

    strategy = RefillNode(n=2)
    strategy.first = ChildContainerComponent()
    strategy.extra = DerivedParameterComponent()
    runtime = _refill_make(
        strategy, PollEvaluator(delay=3), max_pending=2, on_rejection=policy
    )
    try:
        advance_to_step(runtime, 1)
        runtime.step()
        assert runtime.optimization._outstanding(None)
        strategy.first.pending.second = NamedChildComponent("held")
        strategy.extra.pending.scale = 99.0
        vars(strategy)["extra"] = NamedChildComponent("detached")
        with (
            pytest.warns(RuntimeWarning)
            if policy == "continue"
            else pytest.raises(ReplacementRejectedError)
        ):
            runtime.step()
        records = runtime._records.take()
        assert [str(record.position) for record in records] == ["strategy.first.second"]
        assert not runtime.fatal
    finally:
        runtime.close()


def test_a_setter_override_exception_gets_the_call_position_and_type_name() -> None:
    from _support.component_fixtures import PairedRangeComponent

    error = LookupError("business error")

    class Override(PairedRangeComponent):
        def set_params(self, **changes):
            del changes
            raise error

    runtime = commit_runtime(first=Override())
    try:
        root_strategy(runtime, ScaledStrategy).first.pending.lo = 0
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.__cause__ is error
        assert raised.value.diagnostics[0].path == Position.parse("strategy.first")
        assert raised.value.diagnostics[0].code == "parameter_change_refused"
    finally:
        runtime.close()


def test_a_continue_rejection_builds_no_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from saealib.execution.commit import _CommitPoint

    runtime = commit_runtime(first=ChildContainerComponent())
    box = root_strategy(runtime, ScaledStrategy).first
    box.pending.first = box.second
    calls: list[int] = []
    original = _CommitPoint._changes

    def counted(commit: Any) -> Any:
        calls.append(1)
        return original(commit)

    monkeypatch.setattr(_CommitPoint, "_changes", counted)
    try:
        with pytest.warns(RuntimeWarning):
            assert runtime.step() is StepStatus.ADVANCED
        assert calls == []
    finally:
        runtime.close()
