"""The boundary every role-method call of a bound component passes through."""

from __future__ import annotations

import abc
import copy
import inspect
import pickle
from collections import namedtuple
from contextvars import copy_context
from functools import wraps
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest
from _support.component_bindings import BINDING_STORES, close_bindings  # noqa: F401
from _support.component_doubles import SingleObjectiveProblemStub, role_with_methods
from _support.narrowing import require

import saealib.component.boundary as boundary
from saealib.component import (
    Component,
    ParameterKind,
    ParameterSpec,
    Position,
    Role,
    RoleMethod,
    register_role,
)
from saealib.component._bindings import _BindingStore
from saealib.component.base import _RoleFrame
from saealib.component.boundary import RoleCallEvent, _RoleHooks
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution._component_streams import _standalone
from saealib.identity import IDAllocator
from saealib.population import Population, PopulationAttribute


class RecordingWrites:
    """Notifier that executes each write at once and keeps its name."""

    def __init__(self) -> None:
        self.names: list[str] = []

    def __call__(self, operation: Any) -> None:
        operation.apply()
        self.names.append(operation.name)


class Serializable(Component):
    """Component whose instances a test copies and pickles."""

    def __init__(self, data: int = 1) -> None:
        self.data = data

    def accept(self, data):
        self.data = data
        return self.data


SERIALIZABLE_ROLE = Role(
    name="serializable",
    methods=(
        RoleMethod(
            name="accept", parameters=(ParameterSpec("data"),), returns="a value"
        ),
    ),
)


def _method(name: str, *parameters: ParameterSpec) -> RoleMethod:
    return RoleMethod(name=name, parameters=parameters, returns="a value")


def _bind(
    component: Component,
    *,
    hooks: _RoleHooks | None = None,
    position: Position | None = None,
    notifier: Any = None,
) -> _BindingStore:
    store = _BindingStore(hooks=hooks)
    store.bind(
        component,
        position=position,
        rng=object(),
        problem=SingleObjectiveProblemStub(),
        on_external_write=notifier,
    )
    BINDING_STORES.append(store)
    return store


def _population(
    ids: list[int],
    *,
    allow_duplicates: bool = False,
    dtype: Any = np.int64,
) -> Population:
    population = Population([PopulationAttribute("id", dtype, (), dtype(-1))], 2)
    population._extend_internal(
        {"id": np.asarray(ids, dtype=dtype)},
        preserve_ids=True,
        allow_duplicate_ids=allow_duplicates,
    )
    return population


def _ids(population: Population) -> list[int]:
    return [int(value) for value in population.get_array("id")]


def test_a_bound_role_method_writes_inside_its_role_context() -> None:
    class Worker(Component):
        def __init__(self) -> None:
            self.total = 0

        def step(self, value):
            self.total += value
            return self.total

    register_role(
        Worker, role_with_methods("worker", _method("step", ParameterSpec("value")))
    )
    writes = RecordingWrites()
    worker = Worker()
    _bind(worker, hooks=_RoleHooks(), notifier=writes)

    assert worker.step(2) == 2
    assert writes.names == []

    worker.total = 5
    assert writes.names == ["total"]


def test_a_store_without_hooks_runs_only_the_role_context() -> None:
    class Worker(Component):
        def __init__(self) -> None:
            self.total = 0

        def step(self, population):
            self.total += 1
            return population

    register_role(
        Worker,
        role_with_methods("worker", _method("step", ParameterSpec("population"))),
    )
    writes = RecordingWrites()
    worker = Worker()
    _bind(worker, notifier=writes)
    population = _population([-1])

    assert worker.step(population) is population
    assert _ids(population) == [-1]
    assert writes.names == []


def test_a_handler_runs_with_the_role_context_suspended() -> None:
    class Child(Component):
        def step(self, value):
            return value

    class Parent(Component):
        def __init__(self) -> None:
            self.child = Child()

        def step(self, value):
            return self.child.step(value)

    role = role_with_methods("worker", _method("step", ParameterSpec("value")))
    register_role(Child, role)
    register_role(Parent, role)
    writes = RecordingWrites()
    hooks = _RoleHooks()
    parent = Parent()
    child_position = Position.root().child_attribute("child")
    _bind(parent, hooks=hooks, position=Position.root(), notifier=writes)
    _bind(parent.child, hooks=hooks, position=child_position)

    def touch(event: RoleCallEvent) -> None:
        parent.touched = event.phase

    hooks.subscribe(touch, role="worker", position=child_position)
    parent.step(1)

    assert writes.names == ["touched", "touched"]


def test_a_role_entered_from_a_handler_gets_a_fresh_boundary_and_context() -> None:
    class Child(Component):
        def step(self, value):
            return value

    class Parent(Component):
        def __init__(self) -> None:
            self.child = Child()
            self.seen = []

        def step(self, value):
            self.last = value
            self.seen.append(value)
            if value == 0:
                return self.child.step(value)
            return value

    role = role_with_methods("worker", _method("step", ParameterSpec("value")))
    register_role(Child, role)
    register_role(Parent, role)
    writes = RecordingWrites()
    hooks = _RoleHooks(trace=[])
    root = Position.root()
    child_position = root.child_attribute("child")
    parent = Parent()
    _bind(parent, hooks=hooks, position=root, notifier=writes)
    _bind(parent.child, hooks=hooks, position=child_position)
    reentrant: list[list[int]] = []

    def enter_role(event: RoleCallEvent) -> None:
        if event.phase != "before":
            return
        population = _population([-1])
        parent.step(population)
        parent.touched = event.phase
        reentrant.append(_ids(population))

    hooks.subscribe(enter_role, role="worker", position=child_position)
    parent.step(0)

    assert reentrant == [[0]]
    assert writes.names == ["touched"]
    assert [record.position for record in require(hooks.trace)] == [
        root,
        child_position,
        root,
    ]
    assert [(record.sequence, record.parent) for record in require(hooks.trace)] == [
        (0, None),
        (1, 0),
        (2, None),
    ]


def test_a_call_through_another_component_is_a_new_boundary() -> None:
    class Node(Component):
        def __init__(self, side: str) -> None:
            self.side = side

        def step(self, target):
            if target is None:
                self.written = "internal"
                return self.written
            return target.step(self if self.side == "a" else None)

    register_role(
        Node, role_with_methods("node", _method("step", ParameterSpec("target")))
    )
    writes = RecordingWrites()
    hooks = _RoleHooks(trace=[])
    first = Node("a")
    second = Node("b")
    _bind(first, hooks=hooks, position=Position.root(), notifier=writes)
    _bind(second, hooks=hooks, position=Position.root().child_attribute("b"))

    assert first.step(second) == "internal"
    assert writes.names == []
    assert [record.method for record in require(hooks.trace)] == [
        "step",
        "step",
        "step",
    ]


def test_an_exception_in_a_role_method_leaves_the_next_call_working() -> None:
    class Breaker(Component):
        def __init__(self) -> None:
            self.fail = True

        def step(self, value):
            if self.fail:
                raise RuntimeError("failed")
            self.seen = value
            return value

    register_role(
        Breaker, role_with_methods("breaker", _method("step", ParameterSpec("value")))
    )
    writes = RecordingWrites()
    hooks = _RoleHooks(trace=[])
    events: list[RoleCallEvent] = []
    hooks.subscribe(events.append, role="breaker")
    breaker = Breaker()
    _bind(breaker, hooks=hooks, notifier=writes)

    with pytest.raises(RuntimeError, match="failed"):
        breaker.step(1)

    assert [event.phase for event in events] == ["before"]
    assert [record.status for record in require(hooks.trace)] == ["failed"]

    breaker.fail = False
    writes.names.clear()
    assert breaker.step(2) == 2
    assert [event.phase for event in events] == ["before", "before", "after"]
    assert [record.status for record in require(hooks.trace)] == ["failed", "ok"]
    assert writes.names == []


def test_an_exception_in_a_handler_propagates() -> None:
    class Worker(Component):
        def step(self, value):
            return value

    register_role(
        Worker, role_with_methods("worker", _method("step", ParameterSpec("value")))
    )
    hooks = _RoleHooks()

    def fail(event: RoleCallEvent) -> None:
        raise RuntimeError("handler failed")

    hooks.subscribe(fail, role="worker")
    worker = Worker()
    _bind(worker, hooks=hooks)

    with pytest.raises(RuntimeError, match="handler failed"):
        worker.step(1)


def test_a_handler_exception_with_an_outer_role_restores_the_context() -> None:
    class Node(Component):
        def step(self, child=None):
            if child is not None:
                try:
                    child.step()
                except RuntimeError:
                    self.internal = 1
            return None

    register_role(
        Node,
        role_with_methods(
            "node", _method("step", ParameterSpec("child", default=None))
        ),
    )
    writes = RecordingWrites()
    hooks = _RoleHooks()
    root = Position.root()
    child_position = root.child_attribute("child")
    parent = Node()
    child = Node()
    _bind(parent, hooks=hooks, position=root, notifier=writes)
    _bind(child, hooks=hooks, position=child_position)

    def fail(event: RoleCallEvent) -> None:
        if event.phase == "after":
            raise RuntimeError("failed after")

    hooks.subscribe(fail, role="node", position=child_position)

    parent.step(child)
    assert writes.names == []

    parent.outside = 2
    assert writes.names == ["outside"]


def test_a_saved_context_does_not_keep_the_invocation_active() -> None:
    class Saves(Component):
        def __init__(self) -> None:
            self.saved = None

        def step(self, value):
            self.setting = value
            if self.saved is None:
                self.saved = copy_context()

    register_role(
        Saves, role_with_methods("saves", _method("step", ParameterSpec("value")))
    )
    writes = RecordingWrites()
    hooks = _RoleHooks(trace=[])
    events: list[RoleCallEvent] = []
    hooks.subscribe(events.append, role="saves")
    saves = Saves()
    _bind(saves, hooks=hooks, notifier=writes)

    saves.step(0)
    saves.saved.run(saves.step, 1)

    assert [event.phase for event in events] == ["before", "after", "before", "after"]
    assert [(record.sequence, record.parent) for record in require(hooks.trace)] == [
        (0, None),
        (1, None),
    ]
    assert writes.names == []


def test_an_unbound_component_runs_the_author_function(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[Any] = []

    class CountingEvent:
        def __init__(self, *args: Any) -> None:
            built.append(args)

    monkeypatch.setattr(boundary, "RoleCallEvent", CountingEvent)

    class Fitter(Component):
        def fit(self, data, weight=None):
            if weight is not None and weight < 0:
                raise ValueError("negative weight")
            return (data, weight)

    register_role(
        Fitter,
        role_with_methods(
            "fitter",
            _method(
                "fit", ParameterSpec("data"), ParameterSpec("weight", default=None)
            ),
        ),
    )
    component = Fitter()
    plain = require(boundary._role_wrapper_contract(Fitter.__dict__["fit"])).function

    assert plain is not None
    assert component.fit([1], 2) == plain(component, [1], 2)
    with pytest.raises(ValueError, match="negative weight"):
        component.fit([1], -1)
    with pytest.raises(ValueError, match="negative weight"):
        plain(component, [1], -1)

    population = _population([-1, -1])
    component.fit(population)
    assert _ids(population) == [-1, -1]
    assert built == []


def test_unassigned_ids_of_arguments_and_returns_use_the_hook_allocator() -> None:
    class Proposer(Component):
        def __init__(self) -> None:
            self.entry_ids: list[int] = []

        def propose(self, population):
            self.entry_ids = _ids(population)
            return _population([-1, -1])

    register_role(
        Proposer,
        role_with_methods("proposer", _method("propose", ParameterSpec("population"))),
    )
    hooks = _RoleHooks(allocator=IDAllocator(start=10))
    component = Proposer()
    _bind(component, hooks=hooks)

    returned = component.propose(_population([-1, 4, -1]))

    assert component.entry_ids == [10, 4, 11]
    assert _ids(returned) == [12, 13]


def test_two_runs_assign_the_same_ids_to_the_same_call_sequence() -> None:
    class Proposer(Component):
        def __init__(self) -> None:
            self.entry_ids: list[int] = []

        def propose(self, population):
            self.entry_ids = _ids(population)
            return _population([-1, -1])

    register_role(
        Proposer,
        role_with_methods("proposer", _method("propose", ParameterSpec("population"))),
    )

    def run() -> tuple[list[int], list[int]]:
        component = Proposer()
        _bind(component, hooks=_RoleHooks())
        returned = component.propose(_population([-1, -1]))
        return component.entry_ids, _ids(returned)

    assert run() == run() == ([0, 1], [2, 3])


def test_the_standalone_block_assigns_from_a_fresh_allocator() -> None:
    class Proposer(Component):
        def __init__(self) -> None:
            self.entry_ids: list[int] = []

        def propose(self, population):
            self.entry_ids = _ids(population)
            return _population([-1, -1])

    register_role(
        Proposer,
        role_with_methods("proposer", _method("propose", ParameterSpec("population"))),
    )

    assigned: list[tuple[list[int], list[int]]] = []
    for _ in range(2):
        component = Proposer()
        with _standalone(component, SingleObjectiveProblemStub(), seed=1):
            returned = component.propose(_population([-1, -1]))
        assigned.append((component.entry_ids, _ids(returned)))

    assert assigned == [([0, 1], [2, 3]), ([0, 1], [2, 3])]


def test_assigned_ids_are_kept_and_fresh_ids_avoid_them() -> None:
    class Echo(Component):
        def step(self, population):
            return population

    register_role(
        Echo, role_with_methods("echo", _method("step", ParameterSpec("population")))
    )
    hooks = _RoleHooks()
    component = Echo()
    _bind(component, hooks=hooks)

    population = _population([0, -1])

    assert component.step(population) is population
    assert _ids(population) == [0, 1]


def test_a_retained_id_advances_the_allocator_without_a_cache() -> None:
    class Echo(Component):
        def step(self, population):
            return population

    register_role(
        Echo, role_with_methods("echo", _method("step", ParameterSpec("population")))
    )
    component = Echo()
    carried = _population([0])

    with _standalone(component, SingleObjectiveProblemStub(), seed=1):
        component.step(carried)
        fresh = _population([-1])
        component.step(fresh)

    assert (_ids(carried), _ids(fresh)) == ([0], [1])


def test_an_allocated_id_avoids_ids_of_the_other_populations_of_the_call() -> None:
    class Merger(Component):
        def merge(self, first, second):
            return second

    register_role(
        Merger,
        role_with_methods(
            "merger",
            _method("merge", ParameterSpec("first"), ParameterSpec("second")),
        ),
    )
    component = Merger()
    _bind(component, hooks=_RoleHooks())
    first = _population([-1])
    second = _population([0])

    component.merge(first, second)

    assert (_ids(first), _ids(second)) == ([1], [0])


def test_the_output_pass_scans_every_population_before_allocating() -> None:
    class Merger(Component):
        def make(self):
            return _population([-1]), _population([0])

    register_role(Merger, role_with_methods("merger", _method("make")))
    component = Merger()
    _bind(component, hooks=_RoleHooks())

    fresh, retained = component.make()

    assert (_ids(fresh), _ids(retained)) == ([1], [0])


def test_a_fully_assigned_population_is_not_checked_for_duplicates() -> None:
    class Echo(Component):
        def __init__(self) -> None:
            self.output = _population([5, 5], allow_duplicates=True)

        def step(self, population):
            return self.output

    register_role(
        Echo, role_with_methods("echo", _method("step", ParameterSpec("population")))
    )
    component = Echo()
    _bind(component, hooks=_RoleHooks())
    repeated = _population([5, 5], allow_duplicates=True)

    assert component.step(repeated) is component.output
    assert _ids(repeated) == [5, 5]
    assert _ids(component.output) == [5, 5]


def test_a_population_with_unassigned_rows_and_duplicate_ids_raises() -> None:
    class Echo(Component):
        def step(self, population):
            return population

    register_role(
        Echo, role_with_methods("echo", _method("step", ParameterSpec("population")))
    )
    position = Position.root()
    component = Echo()
    _bind(component, hooks=_RoleHooks(), position=position)
    population = _population([5, 5, -1], allow_duplicates=True)

    with pytest.raises(ValidationError) as info:
        component.step(population)

    assert "the root component" in str(info.value)
    assert "echo" in str(info.value)
    assert _ids(population) == [5, 5, -1]


def test_a_duplicate_diagnostic_names_a_non_root_position() -> None:
    class Echo(Component):
        def step(self, population):
            return population

    register_role(
        Echo, role_with_methods("echo", _method("step", ParameterSpec("population")))
    )
    position = Position.root().child_attribute("algorithm")
    component = Echo()
    _bind(component, hooks=_RoleHooks(), position=position)

    with pytest.raises(ValidationError) as info:
        component.step(_population([5, 5, -1], allow_duplicates=True))

    assert str(position) in str(info.value)


def test_an_id_column_that_is_not_a_signed_integer_raises() -> None:
    class Echo(Component):
        def step(self, population):
            return population

    register_role(
        Echo, role_with_methods("echo", _method("step", ParameterSpec("population")))
    )
    component = Echo()
    _bind(component, hooks=_RoleHooks())
    population = _population([-1], dtype=np.float64)

    with pytest.raises(ValidationError) as info:
        component.step(population)

    assert "float64" in str(info.value)


def test_an_id_column_too_narrow_for_the_next_id_raises() -> None:
    class Echo(Component):
        def step(self, population):
            return population

    register_role(
        Echo, role_with_methods("echo", _method("step", ParameterSpec("population")))
    )
    hooks = _RoleHooks(allocator=IDAllocator(start=128))
    component = Echo()
    _bind(component, hooks=hooks)
    population = _population([-1], dtype=np.int8)

    with pytest.raises(ValidationError) as info:
        component.step(population)

    assert "int8" in str(info.value)
    assert _ids(population) == [-1]


def test_the_largest_int64_id_is_kept_and_exhaustion_is_diagnosed() -> None:
    class Echo(Component):
        def step(self, population):
            return population

    register_role(
        Echo, role_with_methods("echo", _method("step", ParameterSpec("population")))
    )
    last = int(np.iinfo(np.int64).max)
    component = Echo()
    hooks = _RoleHooks(allocator=IDAllocator(start=last))
    _bind(component, hooks=hooks)

    fresh = _population([-1])
    component.step(fresh)
    assert _ids(fresh) == [last]

    with pytest.raises(ValidationError) as info:
        component.step(_population([-1]))

    assert "int64" in str(info.value)
    assert hooks.allocator.next_value == last + 1


def test_a_returned_named_tuple_of_populations_gets_ids() -> None:
    Pair = namedtuple("Pair", "left right")

    class Proposer(Component):
        def propose(self):
            return Pair(_population([-1]), _population([-1]))

    register_role(Proposer, role_with_methods("proposing", _method("propose")))
    component = Proposer()
    _bind(component, hooks=_RoleHooks())

    left, right = component.propose()

    assert (_ids(left), _ids(right)) == ([0], [1])


def test_the_same_population_passed_twice_is_assigned_once() -> None:
    class Merger(Component):
        def merge(self, first, second):
            return None

    register_role(
        Merger,
        role_with_methods(
            "merger",
            _method("merge", ParameterSpec("first"), ParameterSpec("second")),
        ),
    )
    component = Merger()
    _bind(component, hooks=_RoleHooks())
    population = _population([-1])

    component.merge(population, population)

    assert _ids(population) == [0]


def test_a_shallow_alias_does_not_keep_a_scanned_state() -> None:
    class Echo(Component):
        def step(self, population):
            return population

    register_role(
        Echo, role_with_methods("echo", _method("step", ParameterSpec("population")))
    )
    component = Echo()

    with _standalone(component, SingleObjectiveProblemStub(), seed=1):
        source = _population([-1])
        alias = copy.copy(source)
        source.truncate(0)
        component.step(source)
        assigned = component.step(alias)

    assert _ids(assigned) == [0]


def test_a_super_call_runs_one_boundary() -> None:
    class Base(Component):
        def __init__(self) -> None:
            self.calls = 0

        def ask(self, count):
            self.calls += 1
            return count

    register_role(
        Base, role_with_methods("proposer", _method("ask", ParameterSpec("count")))
    )

    class Child(Base):
        def ask(self, count):
            return super().ask(count) + 1

    hooks = _RoleHooks(trace=[])
    events: list[RoleCallEvent] = []
    hooks.subscribe(events.append, role="proposer")
    child = Child()
    _bind(child, hooks=hooks)

    assert child.ask(2) == 3
    assert child.calls == 1
    assert [event.phase for event in events] == ["before", "after"]
    assert len(require(hooks.trace)) == 1


def test_a_super_chain_without_hooks_enters_the_role_context_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entries: list[Any] = []

    class CountingFrame(_RoleFrame):
        def __enter__(self):
            entries.append(self.component)
            return super().__enter__()

    monkeypatch.setattr(boundary, "_RoleFrame", CountingFrame)

    class Base(Component):
        def step(self, value):
            return value

    register_role(
        Base, role_with_methods("base", _method("step", ParameterSpec("value")))
    )

    class Child(Base):
        def step(self, value):
            return super().step(value)

    child = Child()
    _bind(child)

    assert child.step(1) == 1
    assert entries == [child]


def test_a_recursive_role_call_runs_one_boundary() -> None:
    class Counter(Component):
        def countdown(self, count):
            return 0 if count == 0 else 1 + self.countdown(count - 1)

    register_role(
        Counter,
        role_with_methods("counting", _method("countdown", ParameterSpec("count"))),
    )
    hooks = _RoleHooks(trace=[])
    events: list[RoleCallEvent] = []
    hooks.subscribe(events.append, role="counting")
    counter = Counter()
    _bind(counter, hooks=hooks)

    assert counter.countdown(3) == 3
    assert [event.phase for event in events] == ["before", "after"]
    assert len(require(hooks.trace)) == 1


def test_a_nested_role_call_runs_no_second_id_pass() -> None:
    class Counter(Component):
        def __init__(self) -> None:
            self.seen: list[list[int]] = []

        def countdown(self, population, count):
            self.seen.append(_ids(population))
            if count:
                self.countdown(_population([-1]), count - 1)
            return population

    register_role(
        Counter,
        role_with_methods(
            "counting",
            _method("countdown", ParameterSpec("population"), ParameterSpec("count")),
        ),
    )
    hooks = _RoleHooks(trace=[])
    counter = Counter()
    _bind(counter, hooks=hooks)

    counter.countdown(_population([-1]), 1)

    assert counter.seen == [[0], [-1]]
    assert len(require(hooks.trace)) == 1


def test_a_call_through_another_role_method_is_not_recursive() -> None:
    class Alternating(Component):
        def a(self, count):
            return self.b() if count else 0

        def b(self):
            return self.a(0)

    register_role(
        Alternating,
        role_with_methods(
            "alternating", _method("a", ParameterSpec("count")), _method("b")
        ),
    )
    hooks = _RoleHooks(trace=[])
    component = Alternating()
    _bind(component, hooks=hooks)

    component.a(1)

    assert [record.method for record in require(hooks.trace)] == ["a", "b", "a"]


def test_a_parent_role_and_a_child_role_are_separate_boundaries() -> None:
    class Child(Component):
        def step(self, value):
            return value

    class Parent(Component):
        def __init__(self) -> None:
            self.child = Child()

        def step(self, value):
            return self.child.step(value)

    role = role_with_methods("worker", _method("step", ParameterSpec("value")))
    register_role(Child, role)
    register_role(Parent, role)
    hooks = _RoleHooks(trace=[])
    events: list[RoleCallEvent] = []
    hooks.subscribe(events.append, role="worker")
    root = Position.root()
    child_position = root.child_attribute("child")
    parent = Parent()
    _bind(parent, hooks=hooks, position=root)
    _bind(parent.child, hooks=hooks, position=child_position)

    parent.step(1)

    assert [event.position for event in events] == [
        root,
        child_position,
        child_position,
        root,
    ]
    assert [record.position for record in require(hooks.trace)] == [
        root,
        child_position,
    ]


def test_a_subclass_override_gets_its_own_wrapper() -> None:
    class Base(Component):
        def step(self, value):
            return value

    register_role(
        Base, role_with_methods("base", _method("step", ParameterSpec("value")))
    )

    class Override(Base):
        def step(self, value):
            return super().step(value)

    class Inherited(Base):
        pass

    assert boundary._role_wrapper_contract(vars(Base)["step"]) is not None
    assert boundary._role_wrapper_contract(vars(Override)["step"]) is not None
    assert "step" not in vars(Inherited)

    hooks = _RoleHooks(trace=[])
    override = Override()
    _bind(override, hooks=hooks)
    assert override.step(1) == 1
    assert len(require(hooks.trace)) == 1


def test_events_are_built_only_for_a_subscriber(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[tuple[Any, ...]] = []

    class CountingEvent:
        def __init__(self, *args: Any) -> None:
            built.append(args)

    monkeypatch.setattr(boundary, "RoleCallEvent", CountingEvent)

    class Worker(Component):
        def step(self, value):
            return value

    register_role(
        Worker, role_with_methods("worker", _method("step", ParameterSpec("value")))
    )
    hooks = _RoleHooks(trace=[])
    worker = Worker()
    _bind(worker, hooks=hooks)

    worker.step(1)
    assert built == []
    assert len(require(hooks.trace)) == 1

    hooks.subscribe(lambda event: None, role="worker")
    worker.step(2)
    assert len(built) == 2


def test_event_arrays_are_read_only_views_of_the_same_memory() -> None:
    class Worker(Component):
        def step(self, values, scale=None):
            return values if scale is None else values * scale

    register_role(
        Worker,
        role_with_methods(
            "worker",
            _method(
                "step",
                ParameterSpec("values"),
                ParameterSpec("scale", default=None),
            ),
        ),
    )
    hooks = _RoleHooks()
    events: list[RoleCallEvent] = []
    hooks.subscribe(events.append, role="worker")
    worker = Worker()
    _bind(worker, hooks=hooks)
    values = np.arange(3.0)

    returned = worker.step(values)

    before, after = events
    assert before.inputs["scale"] is None
    for array in (before.inputs["values"], after.inputs["values"], after.output):
        assert array is not values
        assert np.shares_memory(array, values)
        with pytest.raises(ValueError):
            array[0] = 1.0
    assert returned[0] == 0.0
    assert values[0] == 0.0


def test_event_variadic_arrays_are_read_only() -> None:
    class Worker(Component):
        def step(self, *values, **named):
            return None

    register_role(Worker, role_with_methods("worker", _method("step")))
    hooks = _RoleHooks()

    def handler(event: RoleCallEvent) -> None:
        if event.phase != "before":
            return
        with pytest.raises(ValueError):
            event.inputs["values"][0][0] = 99
        with pytest.raises(ValueError):
            event.inputs["named"]["other"][0] = 99

    hooks.subscribe(handler, role="worker")
    worker = Worker()
    _bind(worker, hooks=hooks)
    positional = np.array([1.0])
    named = np.array([2.0])

    worker.step(positional, other=named)

    assert positional[0] == 1.0
    assert named[0] == 2.0


def test_event_arrays_deeper_in_a_container_are_not_protected() -> None:
    class Worker(Component):
        def step(self, values):
            return values

    register_role(
        Worker, role_with_methods("worker", _method("step", ParameterSpec("values")))
    )
    hooks = _RoleHooks()
    events: list[RoleCallEvent] = []
    hooks.subscribe(events.append, role="worker")
    worker = Worker()
    _bind(worker, hooks=hooks)
    inner = np.array([1.0])

    worker.step([inner])

    assert events[0].inputs["values"][0] is inner


def test_events_fill_in_the_defaults_of_omitted_parameters() -> None:
    class Worker(Component):
        def step(self, value, scale=None):
            return value

    register_role(
        Worker,
        role_with_methods(
            "worker",
            _method(
                "step",
                ParameterSpec("value"),
                ParameterSpec("scale", default=None),
            ),
        ),
    )
    hooks = _RoleHooks()
    events: list[RoleCallEvent] = []
    hooks.subscribe(events.append, role="worker")
    worker = Worker()
    _bind(worker, hooks=hooks)

    worker.step(4)

    assert dict(events[0].inputs) == {"value": 4, "scale": None}


def test_an_absorbed_keyword_only_role_argument_is_reported_by_its_role_name() -> None:
    class Producer(Component):
        def step(self, value, *, scale=None):
            return value

    register_role(
        Producer,
        role_with_methods(
            "producer",
            _method(
                "step",
                ParameterSpec("value"),
                ParameterSpec("scale", kind=ParameterKind.KEYWORD_ONLY, default=None),
            ),
        ),
    )

    class Absorbing(Producer):
        def step(self, value, **options):
            return options

    naming = Producer()
    naming_hooks = _RoleHooks(trace=[])
    naming_events: list[RoleCallEvent] = []
    naming_hooks.subscribe(naming_events.append, role="producer")
    _bind(naming, hooks=naming_hooks)
    absorbing = Absorbing()
    absorbing_hooks = _RoleHooks(trace=[])
    absorbing_events: list[RoleCallEvent] = []
    absorbing_hooks.subscribe(absorbing_events.append, role="producer")
    _bind(absorbing, hooks=absorbing_hooks)
    scale = np.arange(3.0)

    naming.step(1, scale=scale)
    passed = absorbing.step(1, scale=scale)

    naming_inputs = naming_events[0].inputs
    absorbing_inputs = absorbing_events[0].inputs
    assert passed["scale"] is scale
    assert len(passed) == 1
    assert absorbing_inputs["scale"] is not scale
    np.testing.assert_array_equal(absorbing_inputs["scale"], naming_inputs["scale"])
    with pytest.raises(ValueError):
        absorbing_inputs["scale"][0] = 9.0
    for inputs in (absorbing_inputs, absorbing_events[1].inputs):
        assert "scale" not in inputs["options"]
    naming_facts = dict(require(naming_hooks.trace)[0].inputs)
    absorbing_facts = dict(require(absorbing_hooks.trace)[0].inputs)
    assert absorbing_facts["scale"] == naming_facts["scale"]
    assert "scale" not in absorbing_facts["options"]

    assert absorbing.step(1) == {}
    naming.step(1)

    assert "scale" not in absorbing_events[2].inputs
    assert "scale" not in dict(require(absorbing_hooks.trace)[1].inputs)


def test_a_variadic_receiver_with_another_name_reports_the_role_value() -> None:
    class Worker(Component):
        def step(self, *, value=None):
            return value

    register_role(
        Worker,
        role_with_methods(
            "producer",
            _method(
                "step",
                ParameterSpec("value", kind=ParameterKind.KEYWORD_ONLY, default=None),
            ),
        ),
    )

    class Other(Worker):
        def step(*owner, **options):
            return owner[1:], options

    hooks = _RoleHooks(trace=[])
    events: list[RoleCallEvent] = []
    hooks.subscribe(events.append, role="producer")
    component = Other()
    _bind(component, hooks=hooks)
    value = np.arange(3.0)

    returned = component.step("extra", value=value)

    inputs = events[0].inputs
    assert returned[0] == ("extra",)
    assert returned[1]["value"] is value
    assert inputs["owner"] == ("extra",)
    assert inputs["value"] is not value
    np.testing.assert_array_equal(inputs["value"], value)
    assert dict(require(hooks.trace)[0].inputs)["value"] == ("array", (3,), "float64")


def test_a_positional_only_receiver_absorbs_the_keyword_that_has_its_name() -> None:
    class Keyword(Component):
        def accept(self, *, value=None):
            return value

    register_role(
        Keyword,
        role_with_methods(
            "keyword",
            _method(
                "accept",
                ParameterSpec("value", kind=ParameterKind.KEYWORD_ONLY, default=None),
            ),
        ),
    )

    class Positional(Keyword):
        def accept(value, /, **options):  # noqa: N805
            return options

    hooks = _RoleHooks(trace=[])
    events: list[RoleCallEvent] = []
    hooks.subscribe(events.append, role="keyword")
    component = Positional()
    _bind(component, hooks=hooks)

    assert component.accept(value=2) == {"value": 2}
    assert dict(events[0].inputs)["value"] == 2


def test_a_variadic_receiver_keeps_its_positional_arguments() -> None:
    class Worker(Component):
        def step(*values, **named):
            return values

    register_role(Worker, role_with_methods("worker", _method("step")))
    hooks = _RoleHooks()
    events: list[RoleCallEvent] = []
    hooks.subscribe(events.append, role="worker")
    worker = Worker()
    _bind(worker, hooks=hooks)

    assert worker.step(1, 2, flag=True) == (worker, 1, 2)
    assert dict(events[0].inputs) == {"values": (1, 2), "named": {"flag": True}}


def test_overlapping_subscriptions_run_in_registration_order() -> None:
    class Worker(Component):
        def step(self, value):
            return value

    register_role(
        Worker, role_with_methods("worker", _method("step", ParameterSpec("value")))
    )
    order: list[tuple[str, str]] = []
    hooks = _RoleHooks()
    position = Position.root()
    hooks.subscribe(
        lambda event: order.append(("at", event.phase)),
        role="worker",
        position=position,
    )
    hooks.subscribe(lambda event: order.append(("global", event.phase)), role="worker")
    worker = Worker()
    _bind(worker, hooks=hooks, position=position)

    worker.step(1)

    assert order == [
        ("at", "before"),
        ("global", "before"),
        ("at", "after"),
        ("global", "after"),
    ]


@pytest.mark.parametrize("roles", [(None, "worker"), ("worker", None)])
def test_role_and_all_role_subscriptions_run_in_registration_order(
    roles: tuple[str | None, str | None],
) -> None:
    class Worker(Component):
        def step(self, value):
            return value

    register_role(
        Worker, role_with_methods("worker", _method("step", ParameterSpec("value")))
    )
    order: list[tuple[str, str]] = []
    hooks = _RoleHooks()
    labels = ("first", "second")
    for label, role in zip(labels, roles, strict=True):
        if role is None:
            hooks.subscribe(
                lambda event, label=label: order.append((label, event.phase)),
            )
        else:
            hooks.subscribe(
                lambda event, label=label: order.append((label, event.phase)),
                role=role,
            )
    worker = Worker()
    _bind(worker, hooks=hooks)

    worker.step(1)

    assert order == [
        ("first", "before"),
        ("second", "before"),
        ("first", "after"),
        ("second", "after"),
    ]


def test_a_role_specific_enabled_predicate_suppresses_events() -> None:
    class Worker(Component):
        def step(self, value):
            return value

    register_role(
        Worker, role_with_methods("worker", _method("step", ParameterSpec("value")))
    )
    hooks = _RoleHooks()
    events: list[RoleCallEvent] = []
    hooks.subscribe(events.append, role="worker", enabled=lambda: False)
    hooks.subscribe(events.append, role="worker")
    worker = Worker()
    _bind(worker, hooks=hooks)

    worker.step(1)

    assert [event.phase for event in events] == ["before", "after"]


def test_observing_a_cyclic_container_does_not_recurse() -> None:
    class Echo(Component):
        def step(self, value):
            return value

    register_role(
        Echo, role_with_methods("echo", _method("step", ParameterSpec("value")))
    )
    value: dict[str, Any] = {"data": np.arange(2)}
    value["cycle"] = [value]
    for mode in ("plain", "events", "trace"):
        hooks = _RoleHooks(trace=[] if mode == "trace" else None)
        if mode == "events":
            hooks.subscribe(lambda event: None, role="echo")
        echo = Echo()
        _bind(echo, hooks=hooks)
        assert echo.step(value) is value


def test_a_keyword_that_names_the_receiver_reaches_the_author() -> None:
    class Methods(Component):
        def collision(owner, self):  # noqa: N805
            return self

    register_role(
        Methods,
        role_with_methods("methods", _method("collision", ParameterSpec("self"))),
    )
    hooks = _RoleHooks(trace=[])
    component = Methods()
    _bind(component, hooks=hooks)

    assert component.collision(self=3) == 3
    assert len(require(hooks.trace)) == 1


def test_the_author_signature_stays_visible() -> None:
    class Fitter(Component):
        def fit(self, data, weight=None):
            return data

    register_role(
        Fitter,
        role_with_methods(
            "fitter",
            _method(
                "fit", ParameterSpec("data"), ParameterSpec("weight", default=None)
            ),
        ),
    )
    instance = Fitter()

    assert str(inspect.signature(Fitter.fit)) == "(self, data, weight=None)"
    assert str(inspect.signature(instance.fit)) == "(data, weight=None)"


def test_a_wrapper_is_recognized_by_code_identity() -> None:
    class Parent(Component):
        def step(self, value):
            return value

    register_role(
        Parent, role_with_methods("parent", _method("step", ParameterSpec("value")))
    )

    with pytest.raises(ConfigurationError) as info:

        class Renamed(Parent):
            @wraps(Parent.step)
            def step(self, renamed):  # ty: ignore[incompatible-attribute-override]
                return renamed

    assert info.value.code == "role_signature_mismatch"

    class Decorated(Parent):
        @wraps(Parent.step)
        def step(self, value):
            self.seen = value
            return value

    hooks = _RoleHooks(trace=[])
    writes = RecordingWrites()
    decorated = Decorated()
    _bind(decorated, hooks=hooks, notifier=writes)

    assert decorated.step(1) == 1
    assert len(require(hooks.trace)) == 1
    assert writes.names == []


def test_an_unhashable_metaclass_component_class_can_be_subclassed() -> None:
    class NoHash(type(Component)):
        __hash__ = None

    class Parent(Component, metaclass=NoHash):
        def step(self, value):
            return value

    register_role(
        Parent, role_with_methods("parent", _method("step", ParameterSpec("value")))
    )

    class Child(Parent):
        pass

    assert Child().step(2) == 2


def test_a_descriptor_with_a_sentinel_hash_is_rejected_without_hashing() -> None:
    class Descriptor:
        def __get__(self, obj, owner):
            raise AssertionError("__get__ ran")

        def __hash__(self):
            raise AssertionError("__hash__ ran")

    class Parent(Component):
        step = Descriptor()

    with pytest.raises(ConfigurationError) as info:
        register_role(
            Parent, role_with_methods("parent", _method("step", ParameterSpec("value")))
        )

    assert info.value.code == "role_method_kind"


def test_an_override_with_a_renamed_role_parameter_is_still_rejected() -> None:
    class Fitter(Component):
        def fit(self, data):
            return data

    register_role(
        Fitter, role_with_methods("fitter", _method("fit", ParameterSpec("data")))
    )

    with pytest.raises(ConfigurationError) as info:

        class Renamed(Fitter):
            def fit(self, values):  # ty: ignore[lost-keyword-for-regular-parameter]
                return values

    assert "does not accept parameter 'data'" in str(info.value)


def test_copying_and_pickling_a_component_instance_with_role_methods() -> None:
    register_role(Serializable, SERIALIZABLE_ROLE)
    component = Serializable(3)

    clones = (
        copy.copy(component),
        copy.deepcopy(component),
        pickle.loads(pickle.dumps(component)),
    )

    for clone in clones:
        assert clone.data == 3
        assert clone.accept(4) == 4
        assert clone.data == 4


def test_an_abstract_role_method_is_kept_abstract() -> None:
    class Fitter(Component):
        def fit(self, data):
            return data

    register_role(
        Fitter, role_with_methods("fitter", _method("fit", ParameterSpec("data")))
    )

    class Abstract(Fitter):
        @abc.abstractmethod
        def fit(self, data):
            return data

    class Concrete(Abstract):
        pass

    with pytest.raises(TypeError):
        Abstract()  # ty: ignore[abstract-class-instantiation]
    with pytest.raises(TypeError):
        Concrete()  # ty: ignore[abstract-class-instantiation]


def test_trace_records_follow_the_calls_in_order() -> None:
    class Worker(Component):
        def __init__(self) -> None:
            self.child = Child()

        def prepare(self, values, scale=1.0):
            return self.child.prepare(values, scale)

        def submit(self, population):
            return population

    class Child(Component):
        def prepare(self, values, scale=1.0):
            return values * scale

        def submit(self, population):
            return population

    role = role_with_methods(
        "worker",
        _method(
            "prepare",
            ParameterSpec("values"),
            ParameterSpec("scale", default=1.0),
        ),
        _method("submit", ParameterSpec("population")),
    )
    register_role(Child, role)
    register_role(Worker, role)
    hooks = _RoleHooks(trace=[])
    position = Position.root().child_attribute("algorithm")
    worker = Worker()
    _bind(worker, hooks=hooks, position=position)
    _bind(worker.child, hooks=hooks, position=position.child_attribute("child"))
    population = _population([7, -1])

    worker.prepare(np.ones(3), scale=2.0)
    worker.submit(population)

    assert [record.sequence for record in require(hooks.trace)] == [0, 1, 2]
    parent, child, submit = require(hooks.trace)
    assert (parent.method, parent.parent, child.method, child.parent) == (
        "prepare",
        None,
        "prepare",
        0,
    )
    assert parent.inputs == (("values", ("array", (3,), "float64")), ("scale", None))
    assert parent.output == ("array", (3,), "float64")
    assert submit.inputs == (("population", ("population", 2)),)
    assert submit.output == ("population", 2)
    assert [int(value) for value in submit.input_ids[0]] == [7, 8]
    assert [int(value) for value in submit.output_ids[0]] == [7, 8]


def test_trace_entry_facts_and_ids_survive_a_mutating_role() -> None:
    class Mutator(Component):
        def step(self, population):
            population.reorder(np.array([1, 0]))
            population.truncate(1)
            return population

    register_role(
        Mutator,
        role_with_methods("mutating", _method("step", ParameterSpec("population"))),
    )
    hooks = _RoleHooks(trace=[])
    component = Mutator()
    _bind(component, hooks=hooks)
    population = _population([7, 8])

    component.step(population)

    record = require(hooks.trace)[0]
    assert record.inputs == (("population", ("population", 2)),)
    assert [int(value) for value in record.input_ids[0]] == [7, 8]
    assert record.output == ("population", 1)
    assert [int(value) for value in record.output_ids[0]] == [8]

    population.append()
    component.step(population)

    assert [int(value) for value in record.input_ids[0]] == [7, 8]
    assert [int(value) for value in record.output_ids[0]] == [8]


def test_trace_records_facts_and_ids_before_the_handlers() -> None:
    class Echo(Component):
        def step(self, value):
            return value

    register_role(
        Echo, role_with_methods("echo", _method("step", ParameterSpec("value")))
    )
    hooks = _RoleHooks(trace=[])

    def change(event: RoleCallEvent) -> None:
        if event.phase == "before":
            event.inputs["value"].truncate(1)
        else:
            event.output.append()

    hooks.subscribe(change, role="echo")
    echo = Echo()
    _bind(echo, hooks=hooks)

    echo.step(_population([7, 8]))

    record = require(hooks.trace)[0]
    assert record.inputs == (("value", ("population", 2)),)
    assert [int(value) for value in record.input_ids[0]] == [7, 8]
    assert record.output == ("population", 1)
    assert [int(value) for value in record.output_ids[0]] == [7]


def test_a_failed_call_keeps_a_failed_record() -> None:
    class Breaker(Component):
        def step(self, value):
            raise RuntimeError("failed")

    register_role(
        Breaker, role_with_methods("breaker", _method("step", ParameterSpec("value")))
    )
    hooks = _RoleHooks(trace=[])
    breaker = Breaker()
    _bind(breaker, hooks=hooks)

    with pytest.raises(RuntimeError, match="failed"):
        breaker.step(_population([7]))

    record = require(hooks.trace)[0]
    assert record.status == "failed"
    assert record.inputs == (("value", ("population", 1)),)
    assert [int(value) for value in record.input_ids[0]] == [7]
    assert record.output is None


@pytest.mark.parametrize("mode", ("unassigned", "assigned", "none"))
def test_a_mismatched_call_records_one_failed_trace_without_side_effects(
    mode: str,
) -> None:
    class Worker(Component):
        def step(self, population, value):
            return population

    register_role(
        Worker,
        role_with_methods(
            "worker",
            _method(
                "step",
                ParameterSpec("population"),
                ParameterSpec("value"),
            ),
        ),
    )
    hooks = _RoleHooks(trace=[])
    events: list[RoleCallEvent] = []
    hooks.subscribe(events.append, role="worker")
    worker = Worker()
    _bind(worker, hooks=hooks)
    population = None
    if mode == "unassigned":
        population = _population([-1])
        call_args: tuple[Any, ...] = (population,)
        call_kwargs: dict[str, Any] = {}
    elif mode == "assigned":
        population = _population([7])
        call_args = (population,)
        call_kwargs = {}
    else:
        call_args = ()
        call_kwargs = {"value": 1}
    original = getattr(Worker.__dict__["step"], "__wrapped__")
    with pytest.raises(TypeError) as expected:
        original(worker, *call_args, **call_kwargs)
    with pytest.raises(TypeError) as raised:
        worker.step(*call_args, **call_kwargs)

    assert type(raised.value) is TypeError
    assert str(raised.value) == str(expected.value)
    assert events == []
    assert len(require(hooks.trace)) == 1
    record = require(hooks.trace)[0]
    assert record.sequence == 0
    assert record.status == "failed"
    assert record.inputs == ()
    assert record.input_ids == ()
    assert record.output is None
    assert hooks.allocator.next_value == 0
    if population is not None:
        assert [int(value) for value in population.get_array("id")] == list(
            population.get_array("id")
        )
        expected_id = -1 if mode == "unassigned" else 7
        assert [int(value) for value in population.get_array("id")] == [expected_id]


@pytest.mark.parametrize("mode", ("plain", "events", "trace"))
def test_variadic_populations_get_ids_with_and_without_observation(
    mode: str,
) -> None:
    class Spread(Component):
        def __init__(self) -> None:
            self.seen: list[list[int]] = []

        def step(self, *values, **named):
            self.seen = [_ids(values[0]), _ids(named["other"])]
            return None

    register_role(Spread, role_with_methods("spread", _method("step")))
    hooks = _RoleHooks(trace=[] if mode == "trace" else None)
    if mode == "events":
        hooks.subscribe(lambda event: None, role="spread")
    spread = Spread()
    _bind(spread, hooks=hooks)

    spread.step(_population([-1]), other=_population([-1]))

    assert spread.seen == [[0], [1]]


def test_a_failed_wrapper_installation_rejects_the_class_at_creation() -> None:
    from saealib.component.base import ComponentMeta

    class FrozenMeta(ComponentMeta):
        def __setattr__(cls, name, value):  # noqa: N805
            if name == "fit":
                raise AttributeError("class attributes are frozen")
            super().__setattr__(name, value)

    class Fitter(Component):
        def fit(self, data):
            return data

        def score(self, data):
            return data

    register_role(
        Fitter, role_with_methods("fitter", _method("fit", ParameterSpec("data")))
    )

    with pytest.raises(ConfigurationError) as info:

        class Frozen(Fitter, metaclass=FrozenMeta):
            def fit(self, data):
                return data

    assert info.value.code == "role_install_failed"

    scorer = role_with_methods("scorer", _method("score", ParameterSpec("data")))
    assert register_role(Fitter, scorer) is scorer
    assert Fitter().score(1) == 1


def test_reserving_the_largest_int64_id_does_not_raise() -> None:
    last = int(np.iinfo(np.int64).max)
    allocator = IDAllocator()

    allocator.reserve(last)

    assert allocator.next_value == last + 1


def test_a_call_that_assigns_nothing_accepts_a_population_holding_the_largest_id() -> (
    None
):
    class Echo(Component):
        def step(self, population):
            return population

    register_role(
        Echo, role_with_methods("echo", _method("step", ParameterSpec("population")))
    )
    hooks = _RoleHooks()
    component = Echo()
    _bind(component, hooks=hooks)
    last = int(np.iinfo(np.int64).max)
    population = _population([last])

    assert component.step(population) is population
    assert _ids(population) == [last]
    assert hooks.allocator.next_value == last + 1


def test_a_shared_id_column_is_counted_once() -> None:
    class Merger(Component):
        def merge(self, first, second):
            return None

    register_role(
        Merger,
        role_with_methods(
            "merger",
            _method("merge", ParameterSpec("first"), ParameterSpec("second")),
        ),
    )
    last_int8 = 127
    hooks = _RoleHooks(allocator=IDAllocator(start=last_int8))
    merger = Merger()
    _bind(merger, hooks=hooks)
    shared = _population([-1], dtype=np.int8)
    merger.merge(shared, shared)
    assert _ids(shared) == [last_int8]

    hooks = _RoleHooks(allocator=IDAllocator(start=last_int8))
    merger = Merger()
    _bind(merger, hooks=hooks)
    source = _population([-1], dtype=np.int8)
    alias = copy.copy(source)
    merger.merge(source, alias)
    assert _ids(source) == [last_int8]

    last = int(np.iinfo(np.int64).max)
    hooks = _RoleHooks(allocator=IDAllocator(start=last))
    merger = Merger()
    _bind(merger, hooks=hooks)
    widest = _population([-1])
    merger.merge(widest, widest)
    assert _ids(widest) == [last]


@pytest.mark.parametrize("ids", ([-2, -2], [-2, -1], [-5, 3]))
def test_a_negative_id_other_than_the_marker_is_rejected(ids: list[int]) -> None:
    class Echo(Component):
        def step(self, population):
            return population

    register_role(
        Echo, role_with_methods("echo", _method("step", ParameterSpec("population")))
    )
    component = Echo()
    _bind(component, hooks=_RoleHooks())
    population = _population(ids, allow_duplicates=True)

    with pytest.raises(ValidationError) as info:
        component.step(population)

    assert "negative candidate id" in str(info.value)
    assert _ids(population) == ids


def test_an_id_column_that_is_not_one_dimensional_is_rejected() -> None:
    class Echo(Component):
        def step(self, population):
            return population

    register_role(
        Echo, role_with_methods("echo", _method("step", ParameterSpec("population")))
    )
    hooks = _RoleHooks()
    component = Echo()
    _bind(component, hooks=hooks)
    population = Population([PopulationAttribute("id", np.int64, (2,), -1)], 2)
    population.append()

    with pytest.raises(ValidationError) as info:
        component.step(population)

    assert "one-dimensional" in str(info.value)
    assert hooks.allocator.next_value == 0


def test_a_later_population_that_overflows_leaves_the_earlier_one_unassigned() -> None:
    class Merger(Component):
        def merge(self, first, second):
            return None

    register_role(
        Merger,
        role_with_methods(
            "merger",
            _method("merge", ParameterSpec("first"), ParameterSpec("second")),
        ),
    )
    hooks = _RoleHooks(allocator=IDAllocator(start=128))
    merger = Merger()
    _bind(merger, hooks=hooks)
    first = _population([-1])
    second = _population([-1], dtype=np.int8)

    with pytest.raises(ValidationError) as info:
        merger.merge(first, second)

    assert "int8" in str(info.value)
    assert _ids(first) == [-1]
    assert _ids(second) == [-1]
    assert hooks.allocator.next_value == 128


def test_the_event_binding_uses_the_real_signature_not_wrapped_metadata() -> None:
    def other(x):
        return x

    class Decorated(Component):
        @wraps(other)
        def step(self, value):
            return value

    register_role(
        Decorated,
        role_with_methods("decorated", _method("step", ParameterSpec("value"))),
    )
    hooks = _RoleHooks()
    events: list[RoleCallEvent] = []
    hooks.subscribe(events.append, role="decorated")
    decorated = Decorated()
    _bind(decorated, hooks=hooks)

    assert decorated.step(3) == 3
    assert dict(events[0].inputs) == {"value": 3}

    class Cyclic(Component):
        def step(self, value):
            return value

    Cyclic.__dict__["step"].__wrapped__ = Cyclic.__dict__["step"]
    register_role(
        Cyclic, role_with_methods("cyclic", _method("step", ParameterSpec("value")))
    )
    cyclic_hooks = _RoleHooks(trace=[])
    cyclic = Cyclic()
    _bind(cyclic, hooks=cyclic_hooks)

    assert cyclic.step(4) == 4
    assert require(cyclic_hooks.trace)[0].inputs == (("value", None),)


def test_a_returned_named_tuple_output_is_rebuilt_from_make() -> None:
    Pair = namedtuple("Pair", "values label")

    class Worker(Component):
        def step(self, values):
            return Pair(values, "label")

    register_role(
        Worker, role_with_methods("worker", _method("step", ParameterSpec("values")))
    )
    hooks = _RoleHooks()
    events: list[RoleCallEvent] = []
    hooks.subscribe(events.append, role="worker")
    worker = Worker()
    _bind(worker, hooks=hooks)
    values = np.arange(2.0)

    worker.step(values)

    after = events[-1]
    assert type(after.output) is Pair
    assert after.output.label == "label"
    assert after.output.values.flags.writeable is False
    assert np.shares_memory(after.output.values, values)


def test_a_tuple_subclass_output_is_rebuilt_through_make() -> None:
    class Pair(tuple):
        _fields = ("values", "label")
        via: Any

        def __new__(cls, values, label, *, via):
            instance = super().__new__(cls, (values, label))
            instance.via = via
            return instance

        @classmethod
        def _make(cls, iterable):
            values, label = iterable
            return cls(values, label, via="_make")

        @property
        def values(self):
            return self[0]

        @property
        def label(self):
            return self[1]

    class Worker(Component):
        def step(self, values):
            return Pair(values, "label", via="constructor")

    register_role(
        Worker, role_with_methods("worker", _method("step", ParameterSpec("values")))
    )
    hooks = _RoleHooks()
    events: list[RoleCallEvent] = []
    hooks.subscribe(events.append, role="worker")
    worker = Worker()
    _bind(worker, hooks=hooks)
    values = np.arange(2.0)

    worker.step(values)

    after = events[-1]
    assert after.output.via == "_make"
    assert after.output.label == "label"
    assert after.output.values.flags.writeable is False


def test_a_returned_tuple_subclass_without_make_becomes_a_plain_tuple() -> None:
    class Fields(tuple):
        _fields = ("values", "label")

        @property
        def values(self):
            return self[0]

        @property
        def label(self):
            return self[1]

    class Worker(Component):
        def step(self, values):
            return Fields((values, "label"))

    register_role(
        Worker, role_with_methods("worker", _method("step", ParameterSpec("values")))
    )
    hooks = _RoleHooks()
    events: list[RoleCallEvent] = []
    hooks.subscribe(events.append, role="worker")
    worker = Worker()
    _bind(worker, hooks=hooks)
    values = np.arange(2.0)

    worker.step(values)

    after = events[-1]
    assert type(after.output) is tuple
    assert after.output[1] == "label"
    assert after.output[0].flags.writeable is False
    assert np.shares_memory(after.output[0], values)


def test_the_variadic_keyword_mapping_of_an_event_input_is_immutable() -> None:
    class Worker(Component):
        def step(self, **named):
            return named.get("flag")

    register_role(Worker, role_with_methods("worker", _method("step")))
    hooks = _RoleHooks()
    events: list[RoleCallEvent] = []

    def handler(event: RoleCallEvent) -> None:
        events.append(event)
        with pytest.raises(TypeError):
            event.inputs["named"]["flag"] = False
        with pytest.raises(AttributeError):
            event.inputs["named"].update({"flag": False})

    hooks.subscribe(handler, role="worker")
    worker = Worker()
    _bind(worker, hooks=hooks)

    assert worker.step(flag=True) is True

    before, after = events
    assert isinstance(before.inputs["named"], MappingProxyType)
    assert dict(before.inputs["named"]) == {"flag": True}
    assert dict(after.inputs["named"]) == {"flag": True}


def test_a_returned_tuple_protects_its_arrays_in_the_after_event() -> None:
    class Worker(Component):
        def step(self, values):
            return (values, "label")

    register_role(
        Worker, role_with_methods("worker", _method("step", ParameterSpec("values")))
    )
    hooks = _RoleHooks()
    events: list[RoleCallEvent] = []
    hooks.subscribe(events.append, role="worker")
    worker = Worker()
    _bind(worker, hooks=hooks)
    values = np.arange(2.0)

    worker.step(values)

    after = events[-1]
    assert isinstance(after.output, tuple)
    assert after.output[0].flags.writeable is False
    assert np.shares_memory(after.output[0], values)
    assert after.output[1] == "label"


@pytest.mark.parametrize("phase", ("before", "after"))
def test_a_handler_exception_under_an_outer_role_restores_the_context(
    phase: str,
) -> None:
    class Node(Component):
        def step(self, child=None):
            if child is not None:
                try:
                    child.step()
                except RuntimeError:
                    self.internal = phase
            return None

    role = role_with_methods(
        "node", _method("step", ParameterSpec("child", default=None))
    )
    register_role(Node, role)
    writes = RecordingWrites()
    hooks = _RoleHooks()
    root = Position.root()
    child_position = root.child_attribute("child")
    parent = Node()
    child = Node()
    _bind(parent, hooks=hooks, position=root, notifier=writes)
    _bind(child, hooks=hooks, position=child_position)

    def fail(event: RoleCallEvent) -> None:
        if event.phase == phase:
            raise RuntimeError("failed")

    hooks.subscribe(fail, role="node", position=child_position)

    parent.step(child)
    assert writes.names == []

    parent.step()
    assert writes.names == []

    parent.outside = 2
    assert writes.names == ["outside"]


def test_a_record_of_another_run_is_not_a_parent() -> None:
    class Inner(Component):
        def step(self, value):
            return value

    class Outer(Component):
        def __init__(self, inner):
            self.inner = inner

        def step(self, value):
            return self.inner.step(value)

    role = role_with_methods("worker", _method("step", ParameterSpec("value")))
    register_role(Inner, role)
    register_role(Outer, role)
    outer = Outer(Inner())
    outer_hooks = _RoleHooks(trace=[])
    inner_hooks = _RoleHooks(trace=[])
    _bind(outer, hooks=outer_hooks)
    _bind(outer.inner, hooks=inner_hooks)

    outer.step(1)
    outer.step(2)

    assert [
        (record.sequence, record.parent) for record in require(inner_hooks.trace)
    ] == [
        (0, None),
        (1, None),
    ]
    assert [
        (record.sequence, record.parent) for record in require(outer_hooks.trace)
    ] == [
        (0, None),
        (1, None),
    ]


def test_role_methods_with_a_deferred_body_are_rejected() -> None:
    class Base(Component):
        def step(self, value):
            return value

    register_role(
        Base, role_with_methods("deferred", _method("step", ParameterSpec("value")))
    )

    with pytest.raises(ConfigurationError) as creation:

        class Coroutine(Base):
            async def step(self, value):
                return value

    assert "runs synchronously" in str(creation.value)

    with pytest.raises(ConfigurationError) as registration:

        class Generator(Component):
            def step(self, value):
                yield value

        register_role(
            Generator,
            role_with_methods("deferred", _method("step", ParameterSpec("value"))),
        )

    assert "runs synchronously" in str(registration.value)
