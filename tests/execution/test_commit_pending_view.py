"""The ``pending`` view of a run's component and its refusal outside a run.

A running tree holds changes through the view.  Without a running tree reads are
ordinary attribute reads, writes and deletes are refused with
``component_unbound``, and the advice points to direct assignment before a run
and to the run's pending view for the root or positioned requests for a
descendant.
"""

from __future__ import annotations

import pytest
from _support.component_fixtures import (
    DerivedParameterComponent,
    FailingHandlerComponent,
)
from _support.driven_runtimes import commit_runtime
from _support.narrowing import root_strategy
from _support.problems import sphere_problem_bounded_by_five
from _support.strategy_nodes import ScaledStrategy

from saealib.component import Component
from saealib.component.parameters import runtime_parameters
from saealib.exceptions import ConfigurationError, ReplacementRejectedError
from saealib.execution._component_streams import _standalone
from saealib.execution.commit import SetParameter
from saealib.execution.step_status import StepStatus


@runtime_parameters("_component")
class SlotName(Component):
    """Declare a runtime value with the name the view keeps its reference in."""

    def __init__(self) -> None:
        self._component = 1


def test_an_unbound_pending_write_is_refused_and_names_run_forms() -> None:
    component = DerivedParameterComponent()
    with pytest.raises(ConfigurationError) as written:
        component.pending.other = 3
    message = str(written.value)
    assert written.value.code == "component_unbound"
    assert "direct" in message
    assert "runtime.optimizer.pending" in message
    assert "runtime.request" in message
    assert not hasattr(component, "other")

    component.other = 3
    with pytest.raises(ConfigurationError) as deleted:
        del component.pending.other
    assert deleted.value.code == "component_unbound"
    assert component.other == 3


def test_a_view_before_binding_follows_it_and_refuses_writes_after_close() -> None:
    component = DerivedParameterComponent()
    view = component.pending
    runtime = commit_runtime(first=component)
    try:
        view.scale = 2.0
        assert component.scale == 1.0
        assert runtime.step() is StepStatus.ADVANCED
        assert component.scale == 2.0
        runtime.close()
        with pytest.raises(ConfigurationError) as refused:
            view.scale = 3.0
        assert refused.value.code == "component_unbound"
        assert component.scale == 2.0
        component.scale = 3.0
        assert component.scale == 3.0
    finally:
        runtime.close()


def test_a_declared_name_named_like_the_view_reference_is_forwarded() -> None:
    component = SlotName()
    runtime = commit_runtime(first=component)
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
    runtime = commit_runtime(first=DerivedParameterComponent())
    component = root_strategy(runtime, ScaledStrategy).first
    try:
        component.pending.scale = 2.0
        assert component.pending.scale == 2.0
        assert component.scale == 1.0
    finally:
        runtime.close()


def test_a_pending_cancel_removes_the_record_of_its_key() -> None:
    runtime = commit_runtime(first=DerivedParameterComponent())
    component = root_strategy(runtime, ScaledStrategy).first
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
    runtime = commit_runtime(first=FailingHandlerComponent(RuntimeError("refused")))
    component = root_strategy(runtime, ScaledStrategy).first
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


def test_a_standalone_binding_refuses_pending_writes_and_keeps_direct_assignment() -> (
    None
):
    component = DerivedParameterComponent()
    with _standalone(component, sphere_problem_bounded_by_five()):
        with pytest.raises(ConfigurationError) as written:
            component.pending.scale = 4.0
        assert written.value.code == "component_unbound"
        assert component.scale == 1.0

        component.scale = 4.0
        assert component.scale == 4.0
        with pytest.raises(ConfigurationError) as deleted:
            del component.pending.scale
        assert deleted.value.code == "component_unbound"
        assert component.scale == 4.0


def test_the_view_forwards_every_attribute_name() -> None:
    component = DerivedParameterComponent()
    assert component.pending.__class__ is type(component)
    assert component.pending.__dict__ is component.__dict__
    with pytest.raises(AttributeError):
        _ = component.pending.missing
