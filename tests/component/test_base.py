"""The plain component base, its run bindings, and the role context."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import copy
import gc
import pickle
import weakref
from abc import abstractmethod
from dataclasses import dataclass
from typing import Any

import pytest
from _support.component_bindings import BINDING_STORES, close_bindings  # noqa: F401
from _support.component_doubles import SingleObjectiveProblemStub

from saealib.component import Component
from saealib.component import _bindings as bindings
from saealib.component._bindings import (
    MISSING,
    _BindingStore,
    _ExternalWrite,
    _Observation,
)
from saealib.component.base import (
    ComponentMeta,
    _role_context,
    _suspended_role_context,
)
from saealib.component.config import _CONSTRUCTION_KEY
from saealib.component.position import Position
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.problem import ProblemView


def _user_attributes(component: Component) -> dict[str, Any]:
    return {
        name: value
        for name, value in vars(component).items()
        if name != _CONSTRUCTION_KEY
    }


class Recording(Component):
    def __init__(self, seed: int | None = None) -> None:
        self.seed = seed
        self.total = 0
        self.label = "recording"


class Stream:
    pass


class Validating(Component):
    def __init__(self) -> None:
        self._limit = 0

    @property
    def limit(self) -> int:
        return self._limit

    @limit.setter
    def limit(self, value: int) -> None:
        if value < 0:
            raise ValidationError("the limit cannot be negative")
        self._limit = value


class Forwarding(Component):
    def __init__(self) -> None:
        self._limit = 0
        self.target: Recording | None = None

    @property
    def limit(self) -> int:
        return self._limit

    @limit.setter
    def limit(self, value: int) -> None:
        self._limit = value
        if self.target is not None:
            self.target.total = value


class Spawning(Component):
    def __init__(self) -> None:
        self._limit = 0
        self.total = 0
        self.tasks: list[asyncio.Task[None]] = []

    @property
    def limit(self) -> int:
        return self._limit

    @limit.setter
    def limit(self, value: int) -> None:
        self._limit = value
        self.tasks.append(asyncio.create_task(self._write_later(value)))

    async def _write_later(self, value: int) -> None:
        await asyncio.sleep(0)
        self.total = value


class Slotted(Component):
    __slots__ = ("value",)

    value: int

    def __init__(self) -> None:
        self.total = 0


class Counting(Component):
    def __init__(self) -> None:
        self._limit = 2
        self.read_count = 0

    @property
    def limit(self) -> int:
        self.read_count += 1
        return self._limit

    @limit.setter
    def limit(self, value: int) -> None:
        self._limit = value


class Lazy(Component):
    def __init__(self) -> None:
        self.asked: list[str] = []
        self.values: dict[str, Any] = {}

    def __getattr__(self, name: str) -> Any:
        self.asked.append(name)
        try:
            return self.values[name]
        except KeyError:
            raise AttributeError(name) from None


class Unhashable(Component):
    def __init__(self, key: int) -> None:
        self.key = key

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Unhashable) and other.key == self.key

    __hash__ = None  # type: ignore[assignment]


class SlotMixin:
    __slots__ = ("stored",)


class WithSlots(SlotMixin, Component):
    def __init__(self) -> None:
        self.stored = 1
        self.total = 2


class Rate(Component):
    def __init__(self) -> None:
        self.__dict__["rate"] = 125

    @property
    def rate(self) -> float:
        return self.__dict__["rate"] / 100

    @rate.setter
    def rate(self, value: float) -> None:
        self.__dict__["rate"] = round(value * 100)


class AppliedWrites:
    """Notifier that executes each write at once and records it."""

    def __init__(self) -> None:
        self.changes: list[tuple[str, Any, _Observation]] = []
        self.operations: list[_ExternalWrite] = []

    def __call__(self, operation: _ExternalWrite) -> None:
        previous = operation.previous()
        operation.apply()
        self.changes.append((operation.name, operation.value, previous))
        self.operations.append(operation)

    @property
    def values(self) -> list[tuple[str, Any, Any]]:
        """The name, the written value, and the previous value of each write."""
        return [(name, value, previous.value) for name, value, previous in self.changes]


class HeldWrites:
    """Notifier that keeps each write for a commit point."""

    def __init__(self) -> None:
        self.pending: list[_ExternalWrite] = []

    def __call__(self, operation: _ExternalWrite) -> None:
        self.pending.append(operation)


def _bind(component: Component, notifier: Any = None) -> None:
    """Bind one component in a store that lives until the test ends."""
    store = _BindingStore()
    store.bind(
        component,
        rng=object(),
        problem=SingleObjectiveProblemStub(),
        on_external_write=notifier,
    )
    BINDING_STORES.append(store)


def test_a_subclass_initializes_without_calling_super_init() -> None:
    class Plain(Component):
        def __init__(self, total: int) -> None:
            self.total = total
            self.label = "plain"

    component = Plain(3)

    assert (component.total, component.label) == (3, "plain")


@pytest.mark.parametrize("name", ["rng", "problem"])
def test_reading_a_reserved_name_on_an_unbound_component_raises_the_unbound_code(
    name: str,
) -> None:
    component = Recording()

    with pytest.raises(ConfigurationError, match="is not bound to a run") as info:
        getattr(component, name)

    assert info.value.code == "component_unbound"
    assert "standalone call" in str(info.value)


@pytest.mark.parametrize("name", ["rng", "problem", "pending"])
def test_assigning_a_reserved_name_on_an_instance_raises_the_reserved_code(
    name: str,
) -> None:
    component = Recording()

    with pytest.raises(ConfigurationError, match=f"cannot assign '{name}'") as info:
        setattr(component, name, object())

    assert info.value.code == "reserved_attribute"
    assert "Recording" in str(info.value)


@pytest.mark.parametrize("name", ["rng", "problem", "pending"])
def test_deleting_a_reserved_name_on_an_instance_raises_the_reserved_code(
    name: str,
) -> None:
    component = Recording()

    with pytest.raises(ConfigurationError, match=f"cannot delete '{name}'") as info:
        delattr(component, name)

    assert info.value.code == "reserved_attribute"
    assert "Recording" in str(info.value)


def test_the_reserved_properties_refuse_writes_that_bypass_the_hook() -> None:
    component = Recording()

    with pytest.raises(ConfigurationError) as assigned:
        object.__setattr__(component, "rng", 1)
    with pytest.raises(ConfigurationError) as deleted:
        object.__delattr__(component, "problem")

    assert assigned.value.code == "reserved_attribute"
    assert deleted.value.code == "reserved_attribute"


_DECLARATIONS: list[Any] = [
    pytest.param(lambda name: {name: 1}, id="attribute"),
    pytest.param(lambda name: {name: property(lambda self: 1)}, id="property"),
    pytest.param(lambda name: {name: lambda self: 1}, id="method"),
    pytest.param(lambda name: {"__annotations__": {name: int}}, id="annotation"),
    pytest.param(lambda name: {"__slots__": (name,)}, id="slot"),
]


@pytest.mark.parametrize("name", ["rng", "problem", "pending"])
@pytest.mark.parametrize("declaration", _DECLARATIONS)
def test_declaring_a_reserved_name_in_a_class_body_is_rejected(
    name: str, declaration: Any
) -> None:
    with pytest.raises(
        ConfigurationError,
        match=f"Reserved declares the reserved attribute '{name}'",
    ) as info:
        type("Reserved", (Component,), declaration(name))

    assert info.value.code == "reserved_attribute"


@pytest.mark.parametrize("name", ["rng", "problem", "pending"])
def test_redeclaring_the_base_reserved_descriptor_is_rejected(name: str) -> None:
    with pytest.raises(
        ConfigurationError,
        match=f"Alias declares the reserved attribute '{name}'",
    ) as info:
        type("Alias", (Component,), {name: getattr(Component, name)})

    assert info.value.code == "reserved_attribute"


def test_a_mixin_before_the_base_that_declares_a_reserved_name_is_rejected() -> None:
    class Mixin:
        rng = 1

    with pytest.raises(
        ConfigurationError,
        match="Combined takes the reserved attribute 'rng' from Mixin",
    ) as info:
        type("Combined", (Mixin, Component), {})

    assert info.value.code == "reserved_attribute"


def test_a_mixin_after_the_base_that_declares_a_reserved_name_is_rejected() -> None:
    class Mixin:
        problem = 1

    with pytest.raises(ConfigurationError, match="from Mixin") as info:
        type("Combined", (Component, Mixin), {})

    assert info.value.code == "reserved_attribute"


def test_an_init_subclass_that_skips_super_does_not_hide_a_declaration() -> None:
    class Mixin:
        def __init_subclass__(cls, **kwargs: Any) -> None:
            pass

    with pytest.raises(
        ConfigurationError,
        match="Combined declares the reserved attribute 'problem'",
    ) as info:
        type("Combined", (Mixin, Component), {"problem": 1})

    assert info.value.code == "reserved_attribute"


def test_a_reserved_name_injected_after_super_init_subclass_is_rejected() -> None:
    class Parent(Component):
        def __init_subclass__(cls, **kwargs: Any) -> None:
            super().__init_subclass__(**kwargs)
            setattr(cls, "rng", 1)

    with pytest.raises(ConfigurationError) as info:
        type("Child", (Parent,), {})

    assert info.value.code == "reserved_attribute"


def test_a_reserved_name_injected_by_a_metaclass_is_rejected() -> None:
    class Injecting(ComponentMeta):
        def __init__(
            cls,  # noqa: N805
            name: str,
            bases: tuple[type, ...],
            namespace: dict[str, Any],
        ) -> None:
            super().__init__(name, bases, namespace)
            setattr(cls, "problem", 1)

    with pytest.raises(ConfigurationError) as info:

        class Child(Component, metaclass=Injecting):
            pass

    assert info.value.code == "reserved_attribute"


def test_a_dataclass_field_for_a_reserved_name_is_rejected_at_class_creation() -> None:
    with pytest.raises(ConfigurationError) as info:

        @dataclass
        class Reserved(Component):
            rng: Any

    assert info.value.code == "reserved_attribute"


def test_assigning_a_reserved_name_on_the_class_is_rejected() -> None:
    with pytest.raises(ConfigurationError, match="cannot assign") as info:
        setattr(Recording, "rng", 1)

    assert info.value.code == "reserved_attribute"
    assert Recording.rng is Component.rng


def test_deleting_a_reserved_name_on_the_class_is_rejected() -> None:
    with pytest.raises(ConfigurationError, match="cannot delete") as info:
        delattr(Recording, "problem")

    assert info.value.code == "reserved_attribute"


def test_an_abstract_component_is_completed_by_a_concrete_subclass() -> None:
    class Role(Component):
        @abstractmethod
        def step(self) -> None: ...

    class Concrete(Role):
        def step(self) -> None:
            self.total = 1

    with pytest.raises(TypeError):
        Role()  # ty: ignore[abstract-class-instantiation]

    component = Concrete()
    component.step()

    assert component.total == 1


def test_seed_defaults_to_none_and_a_subclass_may_set_it() -> None:
    class Bare(Component):
        def __init__(self) -> None:
            self.total = 0

    class Seeded(Component):
        def __init__(self, seed: int) -> None:
            self.seed = seed

    assert Component().seed is None
    assert Bare().seed is None
    assert Seeded(7).seed == 7

    plain = Component()
    plain.seed = 3

    assert plain.seed == 3
    assert _user_attributes(plain) == {"seed": 3}


def test_binding_supplies_rng_and_problem() -> None:
    component = Recording()
    stream, problem = Stream(), SingleObjectiveProblemStub()

    other = Recording()
    store = _BindingStore()
    store.bind(component, rng=stream, problem=problem)
    store.bind(other, rng=stream, problem=problem)

    assert component.rng is stream
    assert isinstance(component.problem, ProblemView)
    assert component.problem is other.problem


def test_the_binding_is_not_an_attribute_of_the_component() -> None:
    component = Recording()
    _bind(component)

    assert component.rng is not None
    assert sorted(_user_attributes(component)) == ["label", "seed", "total"]


def test_binding_a_component_another_run_holds_is_refused() -> None:
    component = Recording()
    store = _BindingStore()
    store.bind(component, rng=object(), problem=SingleObjectiveProblemStub())

    other = _BindingStore()
    with pytest.raises(
        ConfigurationError, match=r"algorithm \(Recording\) is already bound"
    ) as info:
        other.bind(
            component,
            position=Position.parse("algorithm"),
            rng=object(),
            problem=SingleObjectiveProblemStub(),
        )

    assert info.value.code == "component_already_bound"
    other.close()
    assert component.rng is not None


def test_a_refused_binding_leaves_the_first_run_in_place() -> None:
    component = Recording()
    notifier = AppliedWrites()
    store = _BindingStore()
    store.bind(
        component,
        rng=object(),
        problem=SingleObjectiveProblemStub(),
        on_external_write=notifier,
    )

    other = _BindingStore()
    with pytest.raises(ConfigurationError):
        other.bind(component, rng=object(), problem=SingleObjectiveProblemStub())

    component.total = 2

    assert notifier.values == [("total", 2, 0)]
    other.close()
    assert component.rng is not None


def test_unbinding_restores_the_unbound_error() -> None:
    component = Recording()
    store = _BindingStore()
    store.bind(component, rng=object(), problem=SingleObjectiveProblemStub())

    store.unbind(component)
    store.unbind(component)

    with pytest.raises(ConfigurationError) as info:
        getattr(component, "problem")
    assert info.value.code == "component_unbound"


def test_closing_the_store_removes_every_binding() -> None:
    components = (Recording(), Recording())
    store = _BindingStore()
    for component in components:
        store.bind(component, rng=object(), problem=SingleObjectiveProblemStub())

    store.close()
    store.close()

    for component in components:
        with pytest.raises(ConfigurationError) as info:
            getattr(component, "rng")
        assert info.value.code == "component_unbound"


def test_a_collected_store_leaves_the_component_unbound() -> None:
    component = Recording()
    store = _BindingStore()
    store.bind(component, rng=Stream(), problem=SingleObjectiveProblemStub())
    assert component.rng is not None

    store_ref = weakref.ref(store)
    del store
    gc.collect()

    assert store_ref() is None
    with pytest.raises(ConfigurationError) as info:
        getattr(component, "rng")
    assert info.value.code == "component_unbound"


def test_a_collected_store_leaves_no_index_entry() -> None:
    component = Recording()
    store = _BindingStore()
    store.bind(component, rng=object(), problem=SingleObjectiveProblemStub())
    key = id(component)
    assert key in bindings._BOUND_BY

    del store
    gc.collect()

    assert key not in bindings._BOUND_BY


def test_a_discarded_store_releases_its_watch_on_the_component() -> None:
    component = Recording()

    for _ in range(200):
        store = _BindingStore()
        store.bind(component, rng=object(), problem=SingleObjectiveProblemStub())
        del store
    gc.collect()

    assert weakref.getweakrefcount(component) == 0
    assert id(component) not in bindings._BOUND_BY
    with pytest.raises(ConfigurationError) as info:
        getattr(component, "rng")
    assert info.value.code == "component_unbound"


def test_a_collected_component_releases_its_binding() -> None:
    store = _BindingStore()
    component = Recording()
    stream = Stream()
    stream_ref = weakref.ref(stream)
    store.bind(component, rng=stream, problem=SingleObjectiveProblemStub())
    del stream

    assert stream_ref() is not None

    del component
    gc.collect()

    assert stream_ref() is None


def test_a_component_with_getattr_does_not_use_it_for_the_binding() -> None:
    component = Lazy()
    notifier = AppliedWrites()
    _bind(component, notifier)

    component.total = 1
    component.values["extra"] = 2

    assert component.rng is not None
    assert component.extra == 2
    assert component.asked == ["extra"]


def test_an_unhashable_component_binds_and_records_writes() -> None:
    component = Unhashable(1)
    notifier = AppliedWrites()
    _bind(component, notifier)

    component.key = 2

    assert component.rng is not None
    assert notifier.values == [("key", 2, 1)]


def test_equal_components_keep_separate_bindings() -> None:
    first, second = Unhashable(1), Unhashable(1)
    first_stream, second_stream = Stream(), Stream()
    store = _BindingStore()
    store.bind(first, rng=first_stream, problem=SingleObjectiveProblemStub())
    store.bind(second, rng=second_stream, problem=SingleObjectiveProblemStub())

    assert first == second
    assert first.rng is first_stream
    assert second.rng is second_stream


def test_an_attribute_named_like_internal_state_keeps_the_binding() -> None:
    component = Recording()
    stream = Stream()
    store = _BindingStore()
    store.bind(component, rng=stream, problem=SingleObjectiveProblemStub())

    setattr(component, "_binding", "shadow")
    delattr(component, "_binding")

    assert component.rng is stream


def test_an_unbound_component_copies_and_pickles_like_a_plain_object() -> None:
    component = Recording(seed=5)
    component.total = 2
    rounds = [
        pickle.loads(pickle.dumps(component, protocol))
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1)
    ]

    duplicates = (copy.copy(component), copy.deepcopy(component), *rounds)

    for duplicate in duplicates:
        assert duplicate is not component
        assert (duplicate.seed, duplicate.total) == (5, 2)
        assert duplicate.label == "recording"
        with pytest.raises(ConfigurationError) as info:
            getattr(duplicate, "rng")
        assert info.value.code == "component_unbound"


def test_a_copy_of_a_bound_component_is_unbound() -> None:
    component = Recording()
    _bind(component, AppliedWrites())
    assert component.rng is not None

    duplicates = (
        copy.copy(component),
        copy.deepcopy(component),
        pickle.loads(pickle.dumps(component)),
    )

    for duplicate in duplicates:
        with pytest.raises(ConfigurationError) as info:
            getattr(duplicate, "rng")
        assert info.value.code == "component_unbound"

        duplicate.total = 1
        assert duplicate.total == 1


def test_a_slots_mixin_combines_with_the_base_and_its_binding() -> None:
    component = WithSlots()
    notifier = AppliedWrites()
    _bind(component, notifier)

    component.stored = 3
    component.total = 4

    assert notifier.values == [("stored", 3, 1), ("total", 4, 2)]

    for duplicate in (copy.copy(component), copy.deepcopy(component)):
        assert (duplicate.stored, duplicate.total) == (3, 4)
        with pytest.raises(ConfigurationError) as info:
            getattr(duplicate, "rng")
        assert info.value.code == "component_unbound"


def test_a_write_and_a_delete_outside_a_role_are_recorded() -> None:
    component = Recording()
    notifier = AppliedWrites()
    _bind(component, notifier)

    component.total = 4
    del component.label

    assert notifier.values == [("total", 4, 0), ("label", MISSING, "recording")]
    assert component.total == 4
    assert "label" not in vars(component)


def test_a_write_through_a_property_setter_is_recorded_once() -> None:
    component = Validating()
    notifier = AppliedWrites()
    _bind(component, notifier)

    component.limit = 4

    assert component.limit == 4
    assert notifier.values == [("limit", 4, 0)]


@pytest.mark.parametrize(
    "where",
    ["outside", "role", "suspended"],
    ids=["outside-a-role", "in-its-role", "in-its-role-suspended"],
)
def test_a_setter_that_writes_another_component_notifies_it(
    where: str,
) -> None:
    owner, other = Forwarding(), Recording()
    owner_writes, other_writes = AppliedWrites(), AppliedWrites()
    owner.target = other
    _bind(owner, owner_writes)
    _bind(other, other_writes)

    with contextlib.ExitStack() as stack:
        if where != "outside":
            stack.enter_context(_role_context(owner))
        if where == "suspended":
            stack.enter_context(_suspended_role_context())
        owner.limit = 4

    assert other.total == 4
    assert other_writes.values == [("total", 4, 0)]
    assert owner_writes.values == ([] if where == "role" else [("limit", 4, 0)])


def test_a_write_from_a_child_task_started_in_a_setter_is_notified() -> None:
    component = Spawning()
    notifier = AppliedWrites()
    _bind(component, notifier)

    async def scenario() -> None:
        component.limit = 4
        assert len(component.tasks) == 1
        await component.tasks[0]

    asyncio.run(scenario())

    assert notifier.values == [("limit", 4, 0), ("total", 4, 0)]


def test_previous_reports_a_value_the_instance_did_not_store() -> None:
    component = Component()
    notifier = HeldWrites()
    _bind(component, notifier)

    component.seed = 10
    observed = notifier.pending[0].previous()

    assert observed.value is MISSING
    assert observed.stored is False


def test_restore_removes_a_value_the_instance_did_not_store() -> None:
    component = Component()
    notifier = HeldWrites()
    _bind(component, notifier)

    component.seed = 10
    held = notifier.pending[0]
    held.reapply()
    assert _user_attributes(component) == {"seed": 10}

    held.restore()

    assert _user_attributes(component) == {}
    assert component.seed is None


def test_restore_removes_an_unset_slot_value() -> None:
    component = Slotted()
    notifier = HeldWrites()
    _bind(component, notifier)

    component.value = 3
    held = notifier.pending[0]
    held.reapply()
    assert component.value == 3

    held.restore()

    assert not hasattr(component, "value")


def test_previous_reads_a_property_value_once() -> None:
    component = Counting()
    notifier = HeldWrites()
    _bind(component, notifier)

    component.limit = 5
    held = notifier.pending[0]

    first = held.previous()
    second = held.previous()

    assert first == second
    assert (first.value, first.stored) == (2, False)
    assert component.read_count == 1


def test_previous_does_not_call_the_components_getattr() -> None:
    component = Lazy()
    notifier = HeldWrites()
    _bind(component, notifier)

    component.total = 5
    observed = notifier.pending[0].previous()

    assert observed.value is MISSING
    assert component.asked == []


def test_current_differs_from_the_observation_of_a_held_write() -> None:
    component = Recording()
    notifier = HeldWrites()
    _bind(component, notifier)

    component.total = 5
    held = notifier.pending[0]
    object.__setattr__(component, "total", 7)

    assert held.previous().value == 0
    assert held.current().value == 7


def test_restore_puts_a_stored_value_back() -> None:
    component = Recording()
    notifier = HeldWrites()
    _bind(component, notifier)

    component.total = 4
    held = notifier.pending[0]
    held.reapply()
    assert component.total == 4

    held.restore()

    assert component.total == 0


def test_restore_puts_a_property_value_back_through_its_setter() -> None:
    component = Validating()
    notifier = HeldWrites()
    _bind(component, notifier)

    component.limit = 4
    held = notifier.pending[0]
    held.reapply()
    assert component.limit == 4

    held.restore()

    assert component.limit == 0


@pytest.mark.parametrize("release", ["unbind", "close", "rebind"])
def test_a_held_write_is_refused_after_the_binding_ends(release: str) -> None:
    component = Recording()
    notifier = HeldWrites()
    store = _BindingStore()
    store.bind(
        component,
        rng=object(),
        problem=SingleObjectiveProblemStub(),
        on_external_write=notifier,
    )
    component.total = 3
    held = notifier.pending[0]

    if release == "rebind":
        store.bind(
            component,
            rng=object(),
            problem=SingleObjectiveProblemStub(),
            on_external_write=notifier,
        )
    elif release == "unbind":
        store.unbind(component)
    else:
        store.close()

    with pytest.raises(ConfigurationError) as applied:
        held.apply()
    with pytest.raises(ConfigurationError) as reapplied:
        held.reapply()

    assert applied.value.code == "stale_component_write"
    assert reapplied.value.code == "stale_component_write"
    assert component.total == 0


def test_restore_through_a_descriptor_that_stores_the_same_name() -> None:
    component = Rate()
    notifier = AppliedWrites()
    _bind(component, notifier)

    component.rate = 2.5
    operation = notifier.operations[0]
    observed = operation.previous()

    assert observed.value == 1.25
    assert observed.stored is True

    operation.restore()

    assert component.rate == 1.25
    assert component.__dict__["rate"] == 125


@pytest.mark.parametrize("release", ["unbind", "close", "rebind", "move"])
def test_a_restore_from_an_ended_binding_is_refused(release: str) -> None:
    component = Recording()
    notifier = AppliedWrites()
    store = _BindingStore()
    store.bind(
        component,
        rng=object(),
        problem=SingleObjectiveProblemStub(),
        on_external_write=notifier,
    )
    component.total = 2
    operation = notifier.operations[0]
    other = _BindingStore()

    if release == "rebind":
        store.bind(
            component,
            rng=object(),
            problem=SingleObjectiveProblemStub(),
            on_external_write=notifier,
        )
    elif release == "unbind":
        store.unbind(component)
    elif release == "move":
        store.unbind(component)
        other.bind(component, rng=object(), problem=SingleObjectiveProblemStub())
    else:
        store.close()
    component.total = 9

    with pytest.raises(ConfigurationError) as info:
        operation.restore()

    assert info.value.code == "stale_component_write"
    assert component.total == 9
    other.close()


def test_a_write_after_a_rebind_is_current() -> None:
    component = Recording()
    notifier = HeldWrites()
    store = _BindingStore()
    store.bind(
        component,
        rng=object(),
        problem=SingleObjectiveProblemStub(),
        on_external_write=notifier,
    )

    component.total = 1
    held = notifier.pending[0]
    store.bind(
        component,
        rng=object(),
        problem=SingleObjectiveProblemStub(),
        on_external_write=notifier,
    )
    component.total = 2

    with pytest.raises(ConfigurationError):
        held.reapply()
    notifier.pending[1].reapply()

    assert component.total == 2


def test_a_failed_write_is_not_recorded() -> None:
    component = Validating()
    notifier = AppliedWrites()
    _bind(component, notifier)

    with pytest.raises(ValidationError):
        component.limit = -1

    assert component.limit == 0
    assert notifier.changes == []


def test_a_deletion_of_a_missing_attribute_is_not_recorded() -> None:
    component = Recording()
    notifier = AppliedWrites()
    _bind(component, notifier)

    with pytest.raises(AttributeError):
        delattr(component, "missing")

    assert notifier.changes == []


def test_a_held_write_is_applied_from_the_commit_point_without_notifying_again() -> (
    None
):
    component = Recording()
    notifier = HeldWrites()
    _bind(component, notifier)

    component.total = 5

    assert component.total == 0
    assert len(notifier.pending) == 1

    operation = notifier.pending[0]
    assert operation.previous().value == 0
    operation.reapply()

    assert component.total == 5
    assert len(notifier.pending) == 1


def test_a_bound_component_without_a_notifier_executes_writes_at_once() -> None:
    component = Recording()
    _bind(component)

    component.total = 1
    delattr(component, "label")

    assert component.total == 1
    assert "label" not in vars(component)


def test_an_unbound_component_records_only_the_writes_after_it_is_bound() -> None:
    component = Recording()
    component.total = 1

    notifier = AppliedWrites()
    _bind(component, notifier)
    component.total = 2

    assert notifier.values == [("total", 2, 1)]


def test_binding_and_unbinding_are_not_recorded() -> None:
    component = Recording()
    notifier = AppliedWrites()
    store = _BindingStore()

    store.bind(
        component,
        rng=object(),
        problem=SingleObjectiveProblemStub(),
        on_external_write=notifier,
    )
    store.bind(
        component,
        rng=object(),
        problem=SingleObjectiveProblemStub(),
        on_external_write=notifier,
    )
    store.unbind(component)
    store.close()

    assert notifier.changes == []


def test_a_write_inside_the_components_own_role_context_is_not_recorded() -> None:
    component = Recording()
    notifier = AppliedWrites()
    _bind(component, notifier)

    with _role_context(component):
        component.total = 1
        del component.label

    assert component.total == 1
    assert notifier.changes == []


def test_a_write_to_another_component_during_a_role_context_is_recorded() -> None:
    owner, other = Recording(), Recording()
    notifier = AppliedWrites()
    _bind(owner)
    _bind(other, notifier)

    with _role_context(owner):
        other.total = 1

    assert notifier.values == [("total", 1, 0)]


def test_suspending_the_role_context_makes_writes_external() -> None:
    component = Recording()
    notifier = AppliedWrites()
    _bind(component, notifier)

    with _role_context(component):
        with _suspended_role_context():
            component.total = 1
        component.total = 2

    assert notifier.values == [("total", 1, 0)]


def test_a_child_task_that_writes_after_the_role_ends_is_recorded() -> None:
    component = Recording()
    notifier = AppliedWrites()
    _bind(component, notifier)

    async def scenario() -> None:
        released = asyncio.Event()

        async def child() -> None:
            await released.wait()
            component.total = 1

        with _role_context(component):
            task = asyncio.create_task(child())
            component.total = 2
        released.set()
        await task

    asyncio.run(scenario())

    assert notifier.values == [("total", 1, 2)]


def test_a_nested_role_of_the_same_component_uses_a_new_frame() -> None:
    component = Recording()
    notifier = AppliedWrites()
    _bind(component, notifier)

    async def scenario() -> None:
        released = asyncio.Event()

        async def child() -> None:
            await released.wait()
            component.total = 3

        with _role_context(component):
            with _role_context(component):
                task = asyncio.create_task(child())
            released.set()
            await task
            component.total = 4

    asyncio.run(scenario())

    assert notifier.values == [("total", 3, 0)]
    assert component.total == 4


def test_an_ended_role_frame_does_not_keep_the_component_alive() -> None:
    component = Recording()
    with _role_context(component):
        copied = contextvars.copy_context()
    component_ref = weakref.ref(component)

    del component
    gc.collect()

    assert copied is not None
    assert component_ref() is None


def test_the_pending_view_is_reserved_and_returns_a_view() -> None:
    component = Recording()
    view = component.pending
    assert type(view).__name__ == "_PendingView"
    with pytest.raises(ConfigurationError) as assigned:
        component.pending = object()
    with pytest.raises(ConfigurationError) as deleted:
        del component.pending
    assert assigned.value.code == "reserved_attribute"
    assert deleted.value.code == "reserved_attribute"
