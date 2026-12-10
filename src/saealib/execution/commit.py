"""The commit point of a driven run, where parameter changes land.

A change to a bound component is held for the next commit point while the run is
busy -- a step is running, an idle commit point is running, or a trial is open
-- and otherwise it is applied at once, as one commit point with that change
set alone.  An idle change never writes the attribute directly: the runtime
validates the change set and applies it with one ``set_params`` call, so a
handler runs once and the construction record follows at the assignment, and a
refused change raises from the assignment statement.

A trial's commit point collects the changes the run held, the ``SetParameter``
requests, and the commands of the controllers due for the step.  It validates
every captured change, keeps the last change of each component and name, and
applies the rest per component in canonical position order with one
``set_params`` call.  Nothing in either path calls a getter of a component: the
value a change replaces, the no-op comparison, and the structural check read raw
storage.

Both paths are one unit.  A failure rolls back the journal of the commit point,
the attribute copies of the controllers, and the stream state the commit point
took when it started with work; a change a handler held is dropped.  A rejected
change is dropped instead of being retried.  A close requested by any call-out
stops the commit point after that call-out: the commit point is rolled back, and
the guard of the caller closes the run.

A rollback does not protect a write that bypasses the binding hooks
(``object.__setattr__``, ``vars(component)``, a write to an object that is not
bound), an in-place change inside a container or array a component holds, state
outside the run (files, globals, generators that are not bound streams), a data
descriptor whose setter does not put back the value its getter reported, a
component hidden behind a property, work an overridden ``set_params`` does
before ``super()`` (it runs twice when the call is captured and replayed), an
override that never calls ``super()`` (it bypasses the hooks), and the
attributes of a controller that has no instance dictionary.

The module is internal to the runtime.
"""

from __future__ import annotations

import types
from dataclasses import dataclass, field
from typing import Any, NoReturn
from weakref import WeakKeyDictionary

import numpy as np

from saealib.component.bindings import (
    MISSING as _DELETED,
)
from saealib.component.bindings import (
    _binding_of,
    _ExternalWrite,
    _TrialJournal,
)
from saealib.component.parameters import (
    _RESERVED_PARAMETER_NAMES,
    _effective_declarations,
    _handler_calls,
    _runtime_set_params,
    diagnostic_for,
    settable_parameters,
)
from saealib.component.position import Attribute, Position
from saealib.component.tree import (
    _holds_component,
    _instance_dictionary,
    _slot_names,
    _slot_values,
)
from saealib.diagnostics import Diagnostic, Severity
from saealib.exceptions import (
    ConfigurationError,
    ReplacementRejectedError,
    TrialRollbackError,
    ValidationError,
)

_TRIAL = "trial"
_IDLE = "idle"

_DECIDING = "deciding"
_PREPARING = "preparing"
_APPLYING = "applying"
_ABORTING = "aborting"

_NOT_PLACED = "parameter_target_unplaced"
_UNBOUND = "parameter_target_unbound"
_STRUCTURAL = "parameter_change_structural"
_DELETION = "parameter_change_deletion"
_RESERVED = "reserved_attribute"
_GROUP_INCOMPLETE = "parameter_group_incomplete"

_ARCHIVE_TARGET = "archive"
_POPULATION_TARGET = "population"

_SIMPLE_TYPES = (bool, int, float, str)

_SLOT_NAMES: WeakKeyDictionary[type, tuple[str, ...]] = WeakKeyDictionary()


class _Missing:
    """Marker of a value the commit point did not capture."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "MISSING"


MISSING: Any = _Missing()


class _CloseRequestedError(BaseException):
    """A call-out asked the run to close while a guarded region ran."""


@dataclass(frozen=True)
class SetParameter:
    """One parameter change a caller or a controller asks for.

    Attributes
    ----------
    position : Position or str
        Position of the component the change targets, or a path string such as
        ``"strategy.algorithm.crossover"``.
    name : str
        Declared parameter the change names.
    value : object
        Value the parameter takes.
    parsed : Position
        Position the change names, parsed once when the change is built.
    """

    position: Position | str
    name: str
    value: Any = None
    parsed: Position = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        if isinstance(self.position, str):
            if not self.position:
                raise ValidationError("SetParameter needs a position or a path string")
            object.__setattr__(self, "parsed", Position.parse(self.position))
        elif type(self.position) is not Position:
            raise ValidationError(
                "SetParameter needs a Position or a path string, not "
                f"{type(self.position).__name__}"
            )
        else:
            object.__setattr__(self, "parsed", self.position)
        if not isinstance(self.name, str) or not self.name:
            raise ValidationError("SetParameter needs a non-empty parameter name")


@dataclass(frozen=True)
class _AppendEvaluatedRows:
    """One request that adds rows already carrying their values to the run.

    The run assigns the candidate IDs of the rows, records them in the node's
    collections, and neither evaluates nor charges them; the algorithm is not
    told about them.  The values are validated against the problem when the
    request is made.

    Attributes
    ----------
    genomes : GenomeBatch
        Genomes of the rows, one genome per row.
    f : array-like
        Objective values, shape ``(n_rows, n_obj)``.
    g : array-like or None
        Constraint values, shape ``(n_rows, n_constraints)``; required when the
        problem is constrained and omitted when it is not.
    cv : array-like or None
        Constraint violations, shape ``(n_rows,)``; required when the problem is
        constrained and omitted when it is not.
    target : str
        ``"archive"`` records the rows in the archives only, ``"population"``
        records them in the archives and appends them to the population.
    """

    genomes: Any
    f: Any
    g: Any = None
    cv: Any = None
    target: str = _ARCHIVE_TARGET

    def __post_init__(self) -> None:
        if self.target not in (_ARCHIVE_TARGET, _POPULATION_TARGET):
            raise ValidationError(
                f"a row request targets 'archive' or 'population', not {self.target!r}"
            )


@dataclass(frozen=True)
class RejectedParameterChange:
    """One parameter change a commit point dropped.

    Attributes
    ----------
    position : Position or str
        Position the change named.
    name : str
        Parameter the change named.
    previous : object
        Value the attribute held in raw storage when the commit point collected
        the change, or `MISSING` when the name has no stored value: a name a
        data descriptor serves reports `MISSING`, because the commit point never
        calls a getter.
    candidate : object
        Value the change asked for, or the missing marker of the binding layer
        when it deleted the attribute.
    source : str or None
        Controller that asked for the change, or ``None`` for a request, a
        setter, or a direct assignment.
    """

    position: Position | str
    name: str
    previous: Any
    candidate: Any
    source: str | None = None


@dataclass
class _Capture:
    """One pending change.

    Changes are appended in capture order and the last entry of a component and
    name is the one in effect.
    """

    name: str
    value: Any
    component: Any | None
    position: Position | None
    requested: Position | None
    source: str | None
    write: _ExternalWrite | None
    held: bool
    previous: Any = MISSING


class _CommitPoint:
    """One run of the commit point over one change set.

    Parameters
    ----------
    runtime : _Runtime
        Run the changes belong to.  The commit point reports through the run's
        guard, its fatal state, and the lists it captures into.
    mode : str
        ``"trial"`` for the commit point at the start of a trial, ``"idle"`` for
        the commit point of one idle change set.
    watermark : int, optional
        Length of the run's pending list when an idle commit point started; a
        failure drops what the call itself appended.
    """

    def __init__(self, runtime: Any, *, mode: str, watermark: int = 0) -> None:
        self.runtime = runtime
        self.mode = mode
        self.watermark = watermark
        self.journal = _TrialJournal()
        self.phase: str | None = None
        self.entries: list[_Capture] = []
        self.changes: dict[tuple[Any, ...], _Capture] = {}
        self.unchanged: set[tuple[Any, ...]] = set()
        self.copies: list[tuple[Any, dict[str, Any]]] = []
        self.controller_step: int | None = runtime._controller_step
        self.streams: Any = None
        self.applied: list[Any] = []
        self.settable: dict[type, Any] = {}
        self.controller_source: str | None = None
        self.failed_source: str | None = None
        self.group_diagnostic: Diagnostic | None = None

    # ---------------------------------------------------------------- driving

    def run(self, entries: list[_Capture] | None = None) -> None:
        """Validate and apply one change set.

        Parameters
        ----------
        entries : list of _Capture, optional
            Change set of an idle commit point.  The trial commit point takes
            the run's pending changes instead.

        Raises
        ------
        ReplacementRejectedError
            When a validation or a ``set_params`` call refused the changes with
            a `ConfigurationError`.
        TrialRollbackError
            When rolling the commit point back failed to restore a managed
            value.
        BaseException
            Whatever a controller, a setter, a handler, or the run raised.
        """
        runtime = self.runtime
        runtime._commit = self
        runtime.hooks.journal = self.journal
        try:
            if entries is None:
                self._take()
                if runtime._controllers_due():
                    self.phase = _DECIDING
                    self._decide()
            else:
                self.entries = list(entries)
            self.phase = _PREPARING
            self._collect()
            self._validate()
            self._elide_unchanged()
            self._replacement()
            self._apply()
            self._accept()
        except BaseException as error:
            self._abort(error)
        finally:
            runtime._commit = None

    def external_write(self, operation: _ExternalWrite) -> None:
        """Take one external write that arrives during the commit point.

        A write a controller makes while it decides is a change of this commit
        point; a write a setter or a handler makes while the changes are applied
        is held for the next commit point and dropped when this one is rejected.
        """
        if self.phase == _DECIDING:
            self.entries.append(
                _capture_write(
                    self.runtime,
                    operation,
                    source=self.controller_source,
                    held=False,
                )
            )
            return
        if self.phase == _APPLYING:
            self.runtime._pending.append(
                _capture_write(self.runtime, operation, held=True)
            )

    def set_params_change(self, component: Any, changes: Any) -> None:
        """Take one ``set_params`` call that reaches the commit point."""
        source = self.controller_source if self.phase == _DECIDING else None
        held = self.phase != _DECIDING
        target = self.entries if self.phase == _DECIDING else self.runtime._pending
        for name, value in changes.items():
            target.append(
                _capture_name(
                    self.runtime, component, name, value, source=source, held=held
                )
            )

    def _take(self) -> None:
        """Take the run's pending changes and the stream state."""
        runtime = self.runtime
        self.entries = list(runtime._pending)
        runtime._pending = []
        self.streams = runtime.streams.snapshot()

    def _check_close(self) -> None:
        """Stop the commit point when a call-out asked the run to close."""
        self.runtime._check_close()

    # ------------------------------------------------------------- controllers

    def _decide(self) -> None:
        """Call every controller once and collect the commands it returns."""
        runtime = self.runtime
        runtime._controller_step = runtime.step_index
        observation = runtime.observation
        for index, controller in enumerate(list(runtime._controllers)):
            self._check_close()
            attributes = _attributes(controller)
            if attributes is not None:
                self.copies.append((controller, dict(attributes)))
            source = f"controller {index} ({type(controller).__name__})"
            self.controller_source = source
            self.failed_source = source
            returned = controller.decide(observation)
            self._check_close()
            if returned is None:
                continue
            iterator = _iterator(returned, source)
            self._check_close()
            while True:
                try:
                    command = next(iterator)
                except StopIteration:
                    self._check_close()
                    break
                self._check_close()
                if not isinstance(command, SetParameter):
                    raise ValidationError(
                        f"{source} returned {type(command).__name__}, which is "
                        "not a SetParameter"
                    )
                self._capture_command(command, source)

    # -------------------------------------------------------------- collection

    def _collect(self) -> None:
        """Deduplicate the captured changes and read the values they replace."""
        for entry in self.entries:
            self.changes[_key(entry)] = entry
        for entry in self.changes.values():
            entry.previous = self._previous(entry)

    def _previous(self, entry: _Capture) -> Any:
        """Return the value one change replaces, read from raw storage."""
        if entry.component is None:
            return MISSING
        return _raw_value(entry.component, entry.name)

    def _capture_command(self, command: SetParameter, source: str) -> None:
        """Record one command a controller returned."""
        self.entries.append(_capture_request(self.runtime, command, source=source))

    # -------------------------------------------------------------- validation

    def _validate(self) -> None:
        """Refuse the whole commit point when one captured change is invalid."""
        diagnostics: list[Diagnostic] = []
        for entry in self.entries:
            diagnostic = self._diagnostic(entry)
            if diagnostic is None:
                continue
            if not diagnostics:
                self.failed_source = entry.source
            diagnostics.append(diagnostic)
        if diagnostics:
            raise ConfigurationError(
                "the commit point refused the pending parameter changes",
                diagnostics=tuple(diagnostics),
            )

    def _diagnostic(self, entry: _Capture) -> Diagnostic | None:
        """Return the diagnostic that refuses one change, or ``None``."""
        path = _path_of(entry)
        if entry.value is _DELETED:
            return Diagnostic(
                severity=Severity.ERROR,
                code=_DELETION,
                message=(
                    f"the change to {entry.name!r} deletes an attribute; a "
                    "settable parameter can only be assigned a value"
                ),
                path=path,
                resolutions=(
                    "Assign the parameter a value instead of deleting it.",
                    "Replace the component with one built without the attribute "
                    "(ReplaceComponent).",
                ),
            )
        if entry.component is None or entry.position is None:
            return Diagnostic(
                severity=Severity.ERROR,
                code=_NOT_PLACED,
                message=(
                    f"the change to {entry.name!r} names a position that the "
                    "run's component tree does not place"
                ),
                path=path,
                resolutions=(
                    "Name a position of the run's component tree.",
                    "Replace the component at that position (ReplaceComponent).",
                ),
            )
        component = entry.component
        if _binding_of(component) is None:
            return Diagnostic(
                severity=Severity.ERROR,
                code=_UNBOUND,
                message=(
                    f"the change to {entry.name!r} names a component that no run binds"
                ),
                path=path,
                resolutions=(
                    "Change a component the run holds, before the run releases it.",
                ),
            )
        component_type = type(component)
        if entry.name in _RESERVED_PARAMETER_NAMES:
            return Diagnostic(
                severity=Severity.ERROR,
                code=_RESERVED,
                message=(
                    f"{component_type.__name__} cannot change {entry.name!r} "
                    "during a run: the component base reserves it"
                ),
                path=path,
                resolutions=(
                    "Pass the value through the constructor of the component.",
                ),
            )
        if entry.name not in self._settable(component_type):
            return diagnostic_for(component_type, (entry.name,), path)
        if self._structural(entry):
            return Diagnostic(
                severity=Severity.ERROR,
                code=_STRUCTURAL,
                message=(
                    f"{component_type.__name__}.{entry.name} holds a component, "
                    "so the change alters the component tree"
                ),
                path=path,
                resolutions=(
                    "Replace the component with one built for the new value "
                    "(ReplaceComponent).",
                ),
            )
        return None

    def _settable(self, component_type: Any) -> Any:
        """Return the declarations of one class, read once per commit point."""
        declarations = self.settable.get(component_type)
        if declarations is None:
            declarations = settable_parameters(component_type)
            self.settable[component_type] = declarations
        return declarations

    def _structural(self, entry: _Capture) -> bool:
        """Return whether one change would place or remove a component."""
        if _holds_component(entry.value, set()):
            return True
        assert entry.component is not None and entry.position is not None
        position = entry.position
        placed = len(position.parts)
        for child in self.runtime.tree.children_of(position):
            segment = child.parts[placed]
            if type(segment) is Attribute and segment.name == entry.name:
                return True
        return False

    def _replacement(self) -> None:
        """Place the component replacements of this commit point.

        This commit point does not place a replacement yet: every change that
        would alter the component tree is refused by validation instead, so the
        step has nothing to do until component replacement, ``on_commit``,
        column migration, and replacement-time evaluation are built.
        """

    # ---------------------------------------------------------- unchanged values

    def _elide_unchanged(self) -> None:
        """Mark the changes that name the value already in effect."""
        for key, entry in self.changes.items():
            if entry.component is None or entry.position is None:
                continue
            if _unchanged(entry.value, entry.previous):
                self.unchanged.add(key)

    # ------------------------------------------------------------------ apply

    def _apply(self) -> None:
        """Apply the changes of every component in canonical position order."""
        components = self._components()
        if not components:
            return
        if self.streams is None:
            self.streams = self.runtime.streams.snapshot()
        for component, position in components:
            self.phase = _APPLYING
            self._check_close()
            values = self._effective(component)
            self.applied.append(component)
            self.failed_source = None
            self.group_diagnostic = None
            named = frozenset(
                entry.name
                for entry in self.changes.values()
                if entry.component is component
            )
            try:
                with _runtime_set_params(component):
                    component.set_params(**values)
            except BaseException:
                self.failed_source = self._failure_source(component, values)
                self.group_diagnostic = _group_diagnostic(
                    type(component), named, values, position
                )
                raise
            self._check_close()

    def _components(self) -> list[tuple[Any, Position]]:
        """Return the changed components in canonical position order."""
        seen: dict[int, tuple[Any, Position]] = {}
        for key, entry in self.changes.items():
            if entry.component is None or entry.position is None:
                continue
            if key in self.unchanged:
                continue
            seen.setdefault(id(entry.component), (entry.component, entry.position))
        return [seen[key] for key in sorted(seen, key=lambda key: seen[key][1])]

    def _effective(self, component: Any) -> dict[str, Any]:
        """Return the final value of every changed name of one component."""
        values: dict[str, Any] = {}
        for key, entry in self.changes.items():
            if entry.component is component and key not in self.unchanged:
                values[entry.name] = entry.value
        return values

    def _failure_source(self, component: Any, values: dict[str, Any]) -> str | None:
        """Return the controller that caused a failing ``set_params`` call.

        The source is the single source of that component's changes, or
        ``None`` when the failure has more than one candidate.
        """
        sources = {
            entry.source
            for entry in self.changes.values()
            if entry.component is component and entry.name in values
        }
        return sources.pop() if len(sources) == 1 else None

    def _accept(self) -> None:
        """Drop the terms of the commit point that succeeded."""
        self.runtime.hooks.journal = None
        self.entries = []
        self.changes = {}
        self.unchanged = set()
        self.copies = []
        self.streams = None
        self.applied = []

    # --------------------------------------------------------------- rejection

    def _abort(self, error: BaseException) -> NoReturn:
        """Roll the commit point back and report what refused it."""
        runtime = self.runtime
        self.phase = _ABORTING
        failures: list[BaseException] = []
        try:
            self.journal.restore()
        except BaseException as raised:
            failures.append(raised)
        for controller, attributes in reversed(self.copies):
            try:
                _restore_controller(controller, attributes)
            except BaseException as raised:
                failures.append(raised)
        if self.streams is not None:
            try:
                runtime.streams.restore(self.streams)
            except BaseException as raised:
                failures.append(raised)
        if self.mode == _TRIAL:
            runtime._pending = []
            runtime._controller_step = self.controller_step
        else:
            del runtime._pending[self.watermark :]
        runtime.hooks.journal = None
        close = runtime._close_requested or runtime._closed
        if failures:
            if close:
                closed = _rollback_failure()
                runtime._fatal = closed
                raise closed from failures[0]
            runtime._raise_rollback_fatal(error, failures[0])
        if not close and type(error) is ConfigurationError:
            diagnostics = tuple(error.diagnostics)
            if self.group_diagnostic is not None:
                diagnostics += (self.group_diagnostic,)
            raise ReplacementRejectedError(
                self._rejected_changes(),
                diagnostics,
                version=runtime.configuration_version,
                source=self.failed_source,
            ) from error
        raise error

    def _rejected_changes(self) -> tuple[RejectedParameterChange, ...]:
        """Return every change the commit point dropped.

        A failure before collection, such as a controller that raises, reports
        the entries captured up to that point, deduplicated in capture order.
        """
        if self.changes:
            changes = list(self.changes.values())
        else:
            changes = list(_deduplicated(self.entries).values())
        return tuple(
            RejectedParameterChange(
                position=_path_of(entry),
                name=entry.name,
                previous=(
                    entry.previous
                    if entry.previous is not MISSING
                    else self._previous(entry)
                ),
                candidate=entry.value,
                source=entry.source,
            )
            for entry in changes
        )

    def request_command(self, command: SetParameter, source: str | None) -> None:
        """Take a ``request()`` a controller makes while it decides."""
        if self.phase == _DECIDING:
            self.entries.append(_capture_request(self.runtime, command, source=source))
            return
        self.runtime._pending.append(_capture_request(self.runtime, command))


def _iterator(returned: Any, source: str) -> Any:
    """Return the iterator of one controller result, once."""
    if not _has_iter_protocol(returned):
        raise ValidationError(
            f"{source} returned {type(returned).__name__}, which is not an "
            "iterable of SetParameter commands"
        )
    return iter(returned)


def _has_iter_protocol(value: Any) -> bool:
    """Return whether the type of a value declares a usable iteration protocol.

    A type whose ``__iter__`` is ``None`` or is not callable is not iterable, and
    neither is a type whose only iteration protocol is a ``__getitem__`` that is
    not callable.
    """
    entry = _protocol_entry(type(value), "__iter__")
    if entry is not MISSING:
        return _is_callable_entry(entry)
    entry = _protocol_entry(type(value), "__getitem__")
    return entry is not MISSING and _is_callable_entry(entry)


def _protocol_entry(cls: type, name: str) -> Any:
    """Return the first entry for ``name`` in the class MRO, or `MISSING`."""
    for declared_in in cls.__mro__:
        namespace = type.__dict__["__dict__"].__get__(declared_in)
        if name in namespace:
            return namespace[name]
    return MISSING


def _is_callable_entry(entry: Any) -> bool:
    """Return whether an entry in a class namespace can run as a method."""
    if isinstance(entry, (classmethod, staticmethod)):
        entry = entry.__func__
    return callable(entry)


def _key(entry: _Capture) -> tuple[Any, ...]:
    """Return the component and name key one change deduplicates under."""
    if entry.component is None:
        return ("position", str(entry.requested), entry.name)
    return (id(entry.component), entry.name)


def _path_of(entry: _Capture) -> Position:
    """Return the position a change names, for a diagnostic and a record."""
    if entry.position is not None:
        return entry.position
    if entry.requested is not None:
        return entry.requested
    return Position.root()


def _capture_request(
    runtime: Any, command: SetParameter, *, source: str | None = None
) -> _Capture:
    """Return the captured change one request asks for."""
    requested = command.parsed
    component = runtime.tree.get(requested)
    return _Capture(
        name=command.name,
        value=command.value,
        component=component,
        position=requested if component is not None else None,
        requested=requested,
        source=source,
        write=None,
        held=True,
    )


def _capture_write(
    runtime: Any,
    operation: _ExternalWrite,
    *,
    source: str | None = None,
    held: bool = False,
) -> _Capture:
    """Return the captured change one external write asks for."""
    return _capture_name(
        runtime,
        operation.component,
        operation.name,
        operation.value,
        source=source,
        held=held,
        write=operation,
    )


def _capture_name(
    runtime: Any,
    component: Any,
    name: str,
    value: Any,
    *,
    source: str | None = None,
    held: bool = False,
    write: _ExternalWrite | None = None,
) -> _Capture:
    """Return the captured change one name and value ask for."""
    position, requested = _place(runtime, component)
    return _Capture(
        name=name,
        value=value,
        component=component,
        position=position,
        requested=requested,
        source=source,
        write=write,
        held=held,
    )


def _place(runtime: Any, component: Any) -> tuple[Position | None, Position | None]:
    """Return where the run places ``component``, if it places it."""
    try:
        position = runtime.tree.position_of(component)
    except KeyError:
        position = None
    path = position
    if path is None:
        binding = _binding_of(component)
        path = None if binding is None else binding.position
    return position, path


def _restore_controller(controller: Any, attributes: dict[str, Any]) -> None:
    """Put the attributes of one controller back to its shallow copy."""
    current = _attributes(controller)
    if current is None:
        return
    current.clear()
    current.update(attributes)


def _attributes(controller: Any) -> dict[str, Any] | None:
    """Return the instance dictionary of one controller, if it has one."""
    try:
        attributes = vars(controller)
    except TypeError:
        return None
    return attributes if isinstance(attributes, dict) else None


def _raw_value(component: Any, name: str) -> Any:
    """Return the value a name holds in raw storage, or `MISSING`.

    A name the type serves through a data descriptor reports `MISSING` instead
    of calling the descriptor, even when the instance dictionary holds an entry
    the descriptor shadows.  A slot is raw storage and is read below.
    """
    for declared_in in type(component).__mro__:
        entry = declared_in.__dict__.get(name, MISSING)
        if entry is MISSING:
            continue
        if isinstance(entry, types.MemberDescriptorType):
            break
        if hasattr(type(entry), "__set__") or hasattr(type(entry), "__delete__"):
            return MISSING
        break
    instance, _hidden = _instance_dictionary(component)
    if instance is not None and name in instance:
        return instance[name]
    if name in _slot_names_of(type(component)):
        return _slot_values(component).get(name, MISSING)
    return MISSING


def _slot_names_of(cls: type) -> tuple[str, ...]:
    """Return the slot names of one class, read once per class."""
    names = _SLOT_NAMES.get(cls)
    if names is None:
        names = _slot_names(cls)
        _SLOT_NAMES[cls] = names
    return names


def _unchanged(value: Any, previous: Any) -> bool:
    """Return whether a change names the value already in effect."""
    if previous is MISSING or value is _DELETED:
        return False
    if value is previous:
        return True
    value_type = type(value)
    if value_type is not type(previous):
        return False
    if value_type in _SIMPLE_TYPES:
        return value == previous
    if not isinstance(value, np.generic) or value.dtype.kind not in "biufc":
        return False
    return value.dtype == previous.dtype and bool(value == previous)


def _group_diagnostic(
    component_type: Any,
    named: frozenset[str],
    values: dict[str, Any],
    position: Position,
) -> Diagnostic | None:
    """Return the diagnostic for a handler the change set calls with too few names.

    The handlers are selected from the values the call passes; a handler whose
    names the caller all named is not reported, even when one of those names
    is unchanged and therefore not passed.
    """
    effective = _effective_declarations(component_type)
    names: tuple[str, ...] | None = None
    for _, declaration in _handler_calls(component_type, effective, values):
        if all(name in named for name in declaration.names):
            continue
        names = declaration.names
        break
    if names is None:
        return None
    listed = ", ".join(repr(name) for name in names)
    return Diagnostic(
        severity=Severity.ERROR,
        code=_GROUP_INCOMPLETE,
        message=(
            f"{component_type.__name__} has a handler that declares {listed}, "
            "but the change set did not name all of them"
        ),
        path=position,
        resolutions=(
            f"Pass {listed} together in one set_params(...) call, so the handler "
            "sees the combination the caller intends.",
        ),
    )


def _rollback_failure(trial_error: BaseException | None = None) -> TrialRollbackError:
    """Return the error of a rollback that could not restore a managed value."""
    return TrialRollbackError(
        "the rollback could not restore every managed value",
        trial_error=trial_error,
    )


def _deduplicated(entries: list[_Capture]) -> dict[tuple[Any, ...], _Capture]:
    """Return the last entry of every component and name, in capture order."""
    changes: dict[tuple[Any, ...], _Capture] = {}
    for entry in entries:
        changes[_key(entry)] = entry
    return changes


def _run_commit_point(runtime: Any) -> None:
    """Run the commit point at the start of one trial."""
    _CommitPoint(runtime, mode=_TRIAL).run()


def _run_idle_commit_point(
    runtime: Any, entries: list[_Capture], watermark: int
) -> None:
    """Run the commit point of one idle change set."""
    _CommitPoint(runtime, mode=_IDLE, watermark=watermark).run(entries)


def _drop_superseded(
    pending: list[_Capture], entries: list[_Capture], watermark: int
) -> None:
    """Drop the held changes one idle change set superseded."""
    names = {
        (id(entry.component), entry.name)
        for entry in entries
        if entry.component is not None
    }
    if not names or watermark <= 0:
        return
    pending[:] = [
        entry
        for index, entry in enumerate(pending)
        if index >= watermark or (id(entry.component), entry.name) not in names
    ]
