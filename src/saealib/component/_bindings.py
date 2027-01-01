"""The objects a run binds to its components.

A `_BindingStore` belongs to one run and matches components by identity, so a
component need not be hashable and two equal instances keep separate bindings.
A component belongs to one run at a time: binding it while another run holds it
is refused.  The store holds its components weakly, and a component that is
collected drops its binding, so neither side keeps the other alive.

The store also holds the hooks of the run, which the boundary of every role
call reads through the binding.  A store created without hooks keeps the run's
default: a role call runs inside the role context and does nothing else.

A write that reaches a bound component from outside the component's own role
execution becomes an `_ExternalWrite`.  The run decides whether to execute it at
once or to hold it for a commit point.  Each write belongs to the binding
generation it was recorded for, so it is refused once that binding ends.

The store and the write are internal to the runtime.  `MISSING` marks a value an
attribute does not have.
"""

from __future__ import annotations

import contextlib
import itertools
import weakref
from collections.abc import Callable, Generator, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, NamedTuple

from saealib._component_names import _component_name
from saealib.component.position import Position
from saealib.exceptions import ConfigurationError

if TYPE_CHECKING:
    from saealib.component.base import Component
    from saealib.component.boundary import _RoleHooks

__all__ = ["MISSING"]


class _Missing:
    """Marker of a value an attribute does not have."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "MISSING"


MISSING: Final = _Missing()

_ALREADY_BOUND: Final = "component_already_bound"
_STALE_WRITE: Final = "stale_component_write"
_GENERATIONS = itertools.count(1)
_APPLYING: Final[ContextVar[_AppliedFrame | None]] = ContextVar(
    "saealib_component_write", default=None
)
_RESTORING: Final[ContextVar[bool]] = ContextVar(
    "saealib_component_restore", default=False
)
_BOUND_BY: dict[int, weakref.ref[_BindingStore]] = {}


class _Observation(NamedTuple):
    """The value one attribute showed at one moment.

    Attributes
    ----------
    value : object
        Value the attribute showed: the value of the class data descriptor when
        the class has one, else the instance's entry, or `MISSING` when neither
        supplied one.
    stored : bool
        Whether the instance's ``__dict__`` held the name.
    """

    value: Any
    stored: bool


@dataclass(frozen=True)
class _Binding:
    """The objects one run supplies to one component."""

    rng: Any
    problem: Any
    on_external_write: Callable[[_ExternalWrite], None] | None
    generation: int
    position: Position | None
    hooks: _RoleHooks | None
    notify_previous: bool = True
    on_set_params: Callable[[Component, Mapping[str, Any]], None] | None = None
    on_set_params_check: Callable[[], None] | None = None
    pending: Any = None
    settings: Mapping[Position, Any] = field(default_factory=dict)
    placed: Mapping[Position, Component] = field(default_factory=dict)

    def owners(self) -> Iterator[Component]:
        """Yield the components around the bound one, the nearest first."""
        parts = () if self.position is None else self.position.parts
        for length in range(len(parts) - 1, -1, -1):
            owner = self.placed.get(Position(*parts[:length]))
            if owner is not None:
                yield owner


class _AppliedFrame:
    """One operation being executed on one component."""

    __slots__ = ("_open", "component")

    def __init__(self, component: Component) -> None:
        self.component: Component | None = component
        self._open = True

    def suppresses(self, component: Component) -> bool:
        """Return whether a write to ``component`` belongs to this operation."""
        return self._open and self.component is component

    def end(self) -> None:
        """End the operation, so the writes that follow are reported again."""
        self._open = False
        self.component = None


def _data_descriptor(component: Component, name: str, *, deleting: bool = False) -> Any:
    """Return the class data descriptor the write to ``name`` calls, if any.

    ``deleting`` also treats a descriptor that only declares ``__delete__`` as
    a data descriptor, which is the question the place rule asks.
    """
    for klass in type(component).__mro__:
        descriptor = klass.__dict__.get(name, MISSING)
        if descriptor is MISSING:
            continue
        if hasattr(type(descriptor), "__set__"):
            return descriptor
        if deleting and hasattr(type(descriptor), "__delete__"):
            return descriptor
        return MISSING
    return MISSING


def _observe(component: Component, name: str) -> _Observation:
    """Read one attribute without calling the component's ``__getattr__``."""
    stored = name in component.__dict__
    descriptor = _data_descriptor(component, name)
    if descriptor is MISSING:
        if stored:
            return _Observation(value=component.__dict__[name], stored=True)
        return _Observation(value=MISSING, stored=False)
    frame = _AppliedFrame(component)
    token = _APPLYING.set(frame)
    try:
        try:
            value = descriptor.__get__(component, type(component))
        except AttributeError:
            value = MISSING
    finally:
        frame.end()
        _APPLYING.reset(token)
    return _Observation(value=value, stored=stored)


class _ExternalWrite:
    """One assignment or deletion that reaches a bound component from outside.

    Attributes
    ----------
    component : Component
        Component the write reaches.
    name : str
        Attribute the write names.
    value : object
        Assigned value, or `MISSING` when the write deletes the attribute.
    generation : int
        Binding generation the write was recorded for.
    """

    __slots__ = ("_observed", "component", "generation", "name", "value")

    def __init__(
        self, component: Component, name: str, value: Any, generation: int
    ) -> None:
        self.component = component
        self.name = name
        self.value = value
        self.generation = generation
        self._observed: _Observation | None = None

    def __repr__(self) -> str:
        subject = f"{_component_name(self.component)}.{self.name}"
        if self.is_deletion:
            return f"{_component_name(self)}(delete {subject})"
        return f"{_component_name(self)}({subject} = {self.value!r})"

    @property
    def is_deletion(self) -> bool:
        """Return whether the write deletes the attribute."""
        return self.value is MISSING

    def previous(self) -> _Observation:
        """Return the value the attribute showed when the write was recorded.

        The value is read once, when the run is told about the write, and the
        same observation is returned afterwards.  Read `current` for the value
        just before the write instead.
        """
        if self._observed is None:
            self._observed = _observe(self.component, self.name)
        return self._observed

    def current(self) -> _Observation:
        """Read the value the attribute shows now, just before the write."""
        return _observe(self.component, self.name)

    def apply(self) -> None:
        """Execute the write now, without notifying the notifier again.

        The write is refused when the binding it was recorded for has ended.
        Writes that the executed write itself makes on the same component, such
        as a property setter storing its value, are not reported; a write to
        another component is.  A write that fails raises what the component
        raised and keeps whatever the component changed before it raised, so
        the attribute is left as it was only when the setter validates before
        it changes anything.
        """
        _require_current(self)
        self._write()

    def _write(self) -> None:
        frame = _AppliedFrame(self.component)
        token = _APPLYING.set(frame)
        try:
            if self.value is MISSING:
                object.__delattr__(self.component, self.name)
            else:
                object.__setattr__(self.component, self.name, self.value)
        finally:
            frame.end()
            _APPLYING.reset(token)

    def reapply(self) -> None:
        """Execute a held write from a commit point, without recording it again."""
        self.apply()

    def restore(self) -> None:
        """Put the value observed by `previous` back after a rejected write.

        A name that the class describes with a data descriptor is assigned the
        observed value through that descriptor.  A name the instance's
        ``__dict__`` held is assigned the observed value.  Any other name is
        removed, so a rejected write leaves no attribute the component did not
        have; a name that cannot be removed, such as a property without a
        deleter, keeps the written value.  The write is refused when the
        binding it was recorded for has ended.  Call it only for a write that
        was applied.
        """
        _require_current(self)
        _restore(self.component, self.name, self.previous())


class _TrialJournal:
    """What one trial changed among the attributes a run manages.

    A run records the observation of one ``(component, name)`` pair once, on the
    first write the pair receives inside the trial, and records each restore a
    subsystem asks for, such as the construction record a ``set_params`` call
    replaces.  A rollback puts the data-descriptor attributes back first and the
    instance-dictionary attributes after them, both in reverse write order, so a
    plain attribute a setter changed ends with the value the journal recorded.
    The journal holds the component it recorded, so the observation is read
    while the component is alive and alive while the journal is.
    """

    __slots__ = ("_entries", "_extras", "_seen")

    def __init__(self) -> None:
        self._entries: list[tuple[Component, str, _Observation]] = []
        self._extras: list[Callable[[], None]] = []
        self._seen: set[tuple[int, str]] = set()

    def begin(self, component: Component, name: str) -> _Observation | None:
        """Return the observation to record once the write to ``name`` succeeds.

        A pair already recorded, and a write made while a rollback restores,
        need no observation.
        """
        if _RESTORING.get():
            return None
        if (id(component), name) in self._seen:
            return None
        return _observe(component, name)

    def commit(
        self, component: Component, name: str, observed: _Observation | None
    ) -> None:
        """Record the observation of a write that succeeded."""
        if observed is None:
            return
        key = (id(component), name)
        if key in self._seen:
            return
        self._seen.add(key)
        self._entries.append((component, name, observed))

    def record_restore(self, restore: Callable[[], None]) -> None:
        """Record one restore a subsystem performs at the end of a rollback.

        Parameters
        ----------
        restore : callable
            Called with no arguments after every recorded attribute is back,
            in reverse recording order.
        """
        if _RESTORING.get():
            return
        self._extras.append(restore)

    def mark_extras(self) -> int:
        """Return a position in the recorded restores for a nested failure."""
        return len(self._extras)

    def restore_extras_since(self, mark: int) -> None:
        """Run and forget the restores recorded after ``mark``, last first."""
        if mark >= len(self._extras):
            return
        pending = self._extras[mark:]
        del self._extras[mark:]
        failures: list[BaseException] = []
        token = _RESTORING.set(True)
        try:
            for restore in reversed(pending):
                try:
                    restore()
                except BaseException as error:
                    failures.append(error)
        finally:
            _RESTORING.reset(token)
        if failures:
            raise failures[0]

    def restore(self) -> None:
        """Put every recorded value back, restoring and journaling suspended.

        Every recorded value is restored even when one of them fails, so a
        refusing setter cannot leave the other managed attributes changed; the
        first failure is raised once everything else is back.
        """
        failures: list[BaseException] = []
        token = _RESTORING.set(True)
        try:
            descriptors = [entry for entry in self._entries if _describes(*entry[:2])]
            plain = [entry for entry in self._entries if not _describes(*entry[:2])]
            for component, name, observed in reversed(descriptors):
                try:
                    _restore(component, name, observed)
                except BaseException as error:
                    failures.append(error)
            for component, name, observed in reversed(plain):
                try:
                    _restore(component, name, observed)
                except BaseException as error:
                    failures.append(error)
            for restore in reversed(self._extras):
                try:
                    restore()
                except BaseException as error:
                    failures.append(error)
        finally:
            _RESTORING.reset(token)
            self._entries = []
            self._extras = []
            self._seen = set()
        if failures:
            raise failures[0]


def _describes(component: Component, name: str) -> bool:
    """Return whether the class of ``component`` describes ``name`` with a setter."""
    return _data_descriptor(component, name) is not MISSING


def _restore(component: Component, name: str, observed: _Observation) -> None:
    """Put one observed value back without reporting or journaling the write."""
    frame = _AppliedFrame(component)
    token = _APPLYING.set(frame)
    suspended = _RESTORING.set(True)
    try:
        if observed.stored or (
            observed.value is not MISSING
            and _data_descriptor(component, name) is not MISSING
        ):
            object.__setattr__(component, name, observed.value)
        else:
            with contextlib.suppress(AttributeError):
                object.__delattr__(component, name)
    finally:
        _RESTORING.reset(suspended)
        frame.end()
        _APPLYING.reset(token)


class _BindingStore:
    """The components one run binds, matched by identity.

    A store outlives the components it binds only through weak references, and
    it owns the watch it registers on each component, so a store that is
    collected without `close` releases its watches as well.  `close` drops every
    binding the store holds.

    Attributes
    ----------
    hooks : _RoleHooks or None
        Hooks the boundary of a role call reads through the binding.  A store
        created without hooks keeps the run's default, the role context alone.
    """

    def __init__(
        self,
        *,
        hooks: _RoleHooks | None = None,
        settings: Mapping[Position, Any] | None = None,
        placed: Mapping[Position, Component] | None = None,
    ) -> None:
        self.hooks = hooks
        self.settings: dict[Position, Any] = dict(settings or {})
        self.placed: weakref.WeakValueDictionary[Position, Component] = (
            weakref.WeakValueDictionary(placed or {})
        )
        self._bindings: dict[int, _Binding] = {}
        self._watches: dict[int, weakref.ref[Component]] = {}
        self._problem_views: weakref.WeakValueDictionary[int, Any] = (
            weakref.WeakValueDictionary()
        )
        self._ref: weakref.ref[_BindingStore] = weakref.ref(
            self, _store_collected(self._watches)
        )

    def _record_setting(self, component: Component, position: Position) -> None:
        from saealib.component._transforms import _own_setting

        setting = _own_setting(component)
        if setting is None:
            self.settings.pop(position, None)
        else:
            self.settings[position] = setting

    def problem_view(self, problem: Any) -> Any:
        """Return the read-only view of ``problem`` shared by this store."""
        from saealib.problem._view import ProblemView

        if isinstance(problem, ProblemView):
            return problem
        key = id(problem)
        existing = self._problem_views.get(key)
        if existing is not None:
            return existing
        view = ProblemView(problem)
        self._problem_views[key] = view
        return view

    def bind(
        self,
        component: Component,
        *,
        position: Position | None = None,
        rng: Any,
        problem: Any,
        on_external_write: Callable[[_ExternalWrite], None] | None = None,
        notify_previous: bool = True,
        on_set_params: Callable[[Component, Mapping[str, Any]], None] | None = None,
        on_set_params_check: Callable[[], None] | None = None,
        pending: Any = None,
    ) -> None:
        """Bind ``component`` to the objects of a run.

        Binding a component this store already holds replaces its binding and
        ends the writes recorded for the earlier one.  Binding a component that
        another store holds is refused instead of moved.

        Parameters
        ----------
        component : Component
            Component to bind.
        position : Position or None
            Position of the component in the run's tree, named in the refusal
            when another run already holds the component and carried by the
            role-call events and the run trace.
        rng : object
            Random stream the run drew for the component's position.
        problem : object
            Problem the run evaluates.
        on_external_write : callable, optional
            Called as ``on_external_write(operation)`` with an
            :class:`_ExternalWrite` before the write reaches the component.  The
            callable either calls ``operation.apply()`` at once, having read
            ``operation.previous()`` if it needs the old value, or keeps the
            operation and applies it later with ``operation.reapply()``; in both
            cases it records the change only after the write succeeded.  A held
            operation is refused once this binding ends.  Without a callable,
            every write is executed at once.
        pending : object, optional
            Holder the ``pending`` view asks for the run's held records; a
            binding without one gives the view ordinary attribute access.
        """
        key = id(component)
        if _bound_elsewhere(self, component):
            raise _already_bound(component, position)
        self._discard(key)
        self._bindings[key] = _Binding(
            rng=rng,
            problem=None if problem is None else self.problem_view(problem),
            on_external_write=on_external_write,
            generation=next(_GENERATIONS),
            position=position,
            hooks=self.hooks,
            notify_previous=notify_previous,
            on_set_params=on_set_params,
            on_set_params_check=on_set_params_check,
            pending=pending,
            settings=self.settings,
            placed=self.placed,
        )
        if position is not None:
            self.placed[position] = component
            self._record_setting(component, position)
        self._watches[key] = weakref.ref(
            component, _component_collected(key, self._ref)
        )
        _BOUND_BY[key] = self._ref
        if position is not None:
            from saealib.component._direction import _remember_direction

            if self._bindings[key].problem is not None:
                _remember_direction(component, self._bindings[key].problem)

    def unbind(self, component: Component) -> None:
        """Remove the binding of ``component``."""
        key = id(component)
        self._discard(key)
        if _BOUND_BY.get(key) is self._ref:
            del _BOUND_BY[key]

    def close(self) -> None:
        """Remove every binding this store holds."""
        for key in list(self._watches):
            self._discard(key)
            if _BOUND_BY.get(key) is self._ref:
                del _BOUND_BY[key]

    def _discard(self, key: int) -> None:
        self._bindings.pop(key, None)
        self._watches.pop(key, None)


def _component_collected(
    key: int, store_ref: weakref.ref[_BindingStore]
) -> Callable[[weakref.ref[Component]], None]:
    """Build the watch callback of one bound component.

    The dead watch stays in the store until the store is closed, the store binds
    the identity again, or the store is collected: freeing the watch object
    inside its own callback would remove it while the interpreter walks the
    weak references of the collected component.
    """

    def collected(component_ref: weakref.ref[Component]) -> None:
        if _BOUND_BY.get(key) is store_ref:
            del _BOUND_BY[key]
        store = store_ref()
        if store is not None:
            store._bindings.pop(key, None)

    return collected


def _store_collected(
    watches: dict[int, weakref.ref[Component]],
) -> Callable[[weakref.ref[_BindingStore]], None]:
    """Build the callback that releases the watches of a collected store."""

    def collected(store_ref: weakref.ref[_BindingStore]) -> None:
        watches.clear()
        for key in [key for key, ref in _BOUND_BY.items() if ref is store_ref]:
            del _BOUND_BY[key]

    return collected


def _bound_elsewhere(store: _BindingStore, component: Component) -> bool:
    """Return whether a store other than ``store`` holds ``component``.

    Parameters
    ----------
    store : _BindingStore
        Store the caller considers binding the component to.
    component : Component
        Component to look up, matched by identity.

    Returns
    -------
    bool
        ``True`` when a live store other than ``store`` holds the component.
    """
    owner = _BOUND_BY.get(id(component))
    return owner is not None and owner is not store._ref and owner() is not None


def _already_bound(
    component: Component,
    position: Position | None = None,
    *,
    another_run: bool = True,
) -> ConfigurationError:
    """Return the refusal of a component that another store holds.

    Parameters
    ----------
    component : Component
        Component the caller wants to bind.
    position : Position or None, optional
        Absolute position of the component, named in the message when it has
        one.
    another_run : bool, optional
        Whether the holder is a run; the message names a run when it is
        ``True``.

    Returns
    -------
    ConfigurationError
        The refusal, carrying the ``component_already_bound`` code.
    """
    inside = _component_name(component)
    where = (
        inside if position is None or not position.parts else f"{position} ({inside})"
    )
    if another_run:
        message = (
            f"{where} is already bound to another run; a component belongs to one "
            "run, so build a fresh component for this run"
        )
    else:
        message = (
            f"{where} is already bound; a component belongs to one binding at a "
            "time, so build a fresh component for this block"
        )
    return ConfigurationError(message, code=_ALREADY_BOUND)


def _stored_binding(store: _BindingStore, component: Component) -> _Binding | None:
    """Return the binding ``store`` holds for ``component``, if any.

    Parameters
    ----------
    store : _BindingStore
        Store to look the component up in.
    component : Component
        Component to look up, matched by identity.

    Returns
    -------
    _Binding or None
        The current binding of the component.  Holding it keeps the objects the
        store supplied to the component alive.
    """
    return store._bindings.get(id(component))


def _binding_of(component: Component) -> _Binding | None:
    """Return the binding of ``component``, without running its attribute lookup."""
    key = id(component)
    store_ref = _BOUND_BY.get(key)
    if store_ref is None:
        return None
    store = store_ref()
    if store is None:
        del _BOUND_BY[key]
        return None
    return store._bindings.get(key)


@contextlib.contextmanager
def _bound_problem(component: Component, problem: Any) -> Generator[None]:
    """Give a bound component ``problem`` for one call, restoring its binding."""
    from dataclasses import replace

    binding = _binding_of(component)
    if binding is None:
        yield
        return
    store_ref = _BOUND_BY.get(id(component))
    store = None if store_ref is None else store_ref()
    if store is None or store._bindings.get(id(component)) is not binding:
        yield
        return
    store._bindings[id(component)] = replace(binding, problem=problem)
    try:
        yield
    finally:
        store._bindings[id(component)] = binding


def _deliver(binding: _Binding, operation: _ExternalWrite) -> None:
    """Hand an external write to the notifier, or execute it when unobserved."""
    notifier = binding.on_external_write
    if notifier is None:
        # The binding was looked up for this write, so its generation is current.
        operation._write()
        return
    if binding.notify_previous:
        operation.previous()
    notifier(operation)


def _require_current(operation: _ExternalWrite) -> None:
    """Refuse a write recorded for a binding that has ended."""
    binding = _binding_of(operation.component)
    if binding is not None and binding.generation == operation.generation:
        return
    raise ConfigurationError(
        f"{_component_name(operation.component)} is no longer bound to the run "
        f"that recorded the write to {operation.name!r}",
        code=_STALE_WRITE,
    )
