"""The ``pending`` view of a bound component."""

from __future__ import annotations

import pytest
from test_commit import Breaks, Tuned, _make, _problem

from saealib.component import Component
from saealib.component.parameters import runtime_parameters
from saealib.exceptions import ReplacementRejectedError
from saealib.execution.commit import SetParameter
from saealib.execution.component_streams import _standalone
from saealib.execution.driving import StepStatus


@runtime_parameters("_component")
class SlotName(Component):
    """Declare a runtime value with the name the view keeps its reference in."""

    def __init__(self) -> None:
        self._component = 1


def test_an_unbound_pending_view_performs_ordinary_attribute_operations() -> None:
    component = Tuned()
    component.pending.other = 3
    assert component.other == 3
    component.pending.other = 4
    assert component.other == 4
    del component.pending.other
    assert not hasattr(component, "other")


def test_a_view_taken_before_binding_follows_the_binding() -> None:
    component = Tuned()
    view = component.pending
    runtime = _make(first=component)
    try:
        view.scale = 2.0
        assert component.scale == 1.0
        assert runtime.step() is StepStatus.ADVANCED
        assert component.scale == 2.0
        runtime.close()
        view.scale = 3.0
        assert component.scale == 3.0
    finally:
        runtime.close()


def test_a_declared_name_named_like_the_view_reference_is_forwarded() -> None:
    component = SlotName()
    runtime = _make(first=component)
    try:
        assert component.pending._component == 1
        component.pending._component = 5
        assert component.pending._component == 5
        del component.pending._component
        assert component._component == 1
        component.pending._component = 5
        assert runtime.step() is StepStatus.ADVANCED
        assert component._component == 5
    finally:
        runtime.close()


def test_a_pending_read_returns_the_held_value_before_the_current_one() -> None:
    runtime = _make(first=Tuned())
    component = runtime.optimization.root.strategy.first
    try:
        component.pending.scale = 2.0
        assert component.pending.scale == 2.0
        assert component.scale == 1.0
    finally:
        runtime.close()


def test_a_pending_cancel_removes_the_record_of_its_key() -> None:
    runtime = _make(first=Tuned())
    component = runtime.optimization.root.strategy.first
    try:
        component.pending.scale = 2.0
        component.pending.scale = 9.0
        assert len(runtime._records.take()) == 1
        del component.pending.scale
        assert not runtime._records
        del component.pending.scale
        assert not runtime._records
    finally:
        runtime.close()


def test_a_pending_write_on_a_fatal_run_raises_the_fatal_error() -> None:
    runtime = _make(first=Breaks(RuntimeError("refused")))
    component = runtime.optimization.root.strategy.first
    try:
        runtime.request(SetParameter("strategy.first", "level", 3))
        with pytest.raises(ReplacementRejectedError):
            runtime.step()
        fatal = runtime._fatal
        with pytest.raises(ReplacementRejectedError) as raised:
            component.pending.level = 5
        assert raised.value is fatal
        with pytest.raises(ReplacementRejectedError):
            del component.pending.level
    finally:
        runtime.close()


def test_a_standalone_binding_keeps_ordinary_assignment() -> None:
    component = Tuned()
    with _standalone(component, _problem()):
        component.pending.scale = 4.0
        assert component.scale == 4.0
        del component.pending.scale
        assert not hasattr(component, "scale")


def test_the_view_forwards_every_attribute_name() -> None:
    component = Tuned()
    assert component.pending.__class__ is type(component)
    assert component.pending.__dict__ is component.__dict__
    with pytest.raises(AttributeError):
        _ = component.pending.missing
