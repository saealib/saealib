"""The boundary a role-method call of a bound component passes through.

A role method is a plain instance method that a component class defines itself,
and the role boundary wraps it in that class's namespace.  Inheritance is
ordinary Python lookup: a class that does not define the method inherits the
wrapper of the nearest base that does.  A role method declared anywhere else,
on a mixin or on a class that does not hold the role, is refused by the role
table, so the wrapper of a class always calls the function of that class.

A bound call enters the role context of its component, assigns candidate IDs to
the populations the call passes and returns, delivers `RoleCallEvent` values to
the subscribers of the run, and appends one record to the run trace when the run
keeps one.  A call whose arguments do not bind and whose input populations have
unassigned rows assigns nothing: the boundary lets the plain function report the
``TypeError``, so the message does not depend on whether anyone subscribed, and
records the failed call when a trace is on.  A binding without hooks is the
run's default: the role context and nothing else.  A component no run has bound
runs its own method directly, without a role frame or a record, so a plain call
of a standalone component stays short.  A call is passed through
without a boundary only when the nearest active frame is the same component and
the same role method, which is what a ``super()`` call and a self-recursive call
see.  A call that returns to the same component through another component is a
new boundary.

The wrapper of one role method shares one code object, so the boundary
recognizes itself by ``__code__`` identity and keeps no registry.

Supported coverage is deliberately narrow.  A role method is a plain instance
method, a role is registered on a `Component` subclass that has no subclass
yet, and the class that declares the role method declares it itself (see
`saealib.component.roles`).  The event values protect a NumPy array passed as a
declared argument, an array inside the first level of ``*args`` and
``**kwargs``, and an array at the top level of the returned value; an array
deeper inside another container is not protected.  Candidate IDs are read from
the ``id`` column of each population the call passes and returns, so a
population carried across standalone blocks is reconciled with the allocator of
the block that sees it, and one run processes its components on its runtime
thread.
"""

from __future__ import annotations

import inspect
import types
from collections.abc import Callable, Mapping
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import numpy as np

from saealib._component_names import _component_name
from saealib._identity import IDAllocator
from saealib._public_module import _publish_public_module
from saealib.component._bindings import (
    _binding_of,
    _TrialJournal,
)
from saealib.component._direction import (
    _DIRECTED_METHODS,
    _checked_direction,
    _passing,
)
from saealib.component._state_snapshot import state_snapshot
from saealib.component._transformed_calls import (
    _ADAPTERS,
    _Arguments,
    _warn_unbound,
)
from saealib.component.base import (
    _ACTIVE_ROLE,
    _RoleFrame,
    _suspended_role_context,
)
from saealib.component.position import Position
from saealib.component.roles import (
    ParameterKind,
    ParameterSpec,
    Role,
    RoleMethod,
    _class_dict,
    _class_name,
    roles_of,
)
from saealib.exceptions import ConfigurationError, ValidationError

if TYPE_CHECKING:
    from saealib.component._bindings import _Binding
    from saealib.component.base import Component
    from saealib.population import Population
    from saealib.strategy import Progress

_BEFORE: Final = "before"
_AFTER: Final = "after"
_OK: Final = "ok"
_FAILED: Final = "failed"
_MISSING: Final = object()
_UNASSIGNED_ID: Final = -1
_INSTALL_FAILED: Final = "role_install_failed"


@dataclass(frozen=True)
class RoleCallEvent:
    """One role-method call of a bound component, before or after it runs.

    Attributes
    ----------
    position : Position or None
        Position of the component in the run's tree, or ``None`` when the run
        did not place it.
    role : str
        Name of the role the method belongs to.
    method : str
        Name of the role method.
    phase : str
        ``"before"`` while the call has not run, ``"after"`` once it returned.
    inputs : Mapping of str to object
        Arguments by parameter name, with the defaults of omitted parameters
        filled in.  A keyword-only role parameter the override takes through
        ``**kwargs`` is reported under its role name when the caller passed it,
        not inside the variadic mapping.  A NumPy array passed as a declared
        argument is a read-only view, and so is every NumPy array inside the
        ``*args`` tuple and the ``**kwargs`` mapping.  An array deeper inside
        another container is not protected.
    output : object
        Value the call returned, ``None`` for a ``"before"`` event.  An array
        value and the items of a returned tuple are read-only views.
    component : Component
        Component whose role method runs.
    nested : bool
        Whether another call of the same role and method is still running.
    progress : Progress or None
        Counters of the component's optimization when the event was built, or
        ``None`` when its optimization had not started.
    """

    position: Position | None
    role: str
    method: str
    phase: str
    inputs: Mapping[str, Any]
    output: Any
    component: Component
    nested: bool = False
    _role_nested: bool = False
    progress: Progress | None = None


@dataclass
class _RoleCallRecord:
    """One boundary call as the run trace records it.

    A record exists from the moment the call starts, so records keep entry
    order, and it keeps the entry facts and IDs even when the call fails.  The
    output facts and IDs are filled in when the call returns.
    """

    sequence: int
    parent: int | None
    position: Position | None
    role: str
    method: str
    inputs: tuple[tuple[str, Any], ...]
    input_ids: tuple[np.ndarray, ...]
    output: Any = None
    output_ids: tuple[np.ndarray, ...] = ()
    status: str = _OK


@dataclass
class _RoleHooks:
    """The hooks one run installs for the role calls of its components.

    Attributes
    ----------
    allocator : IDAllocator
        Allocator of the candidate IDs the boundary assigns.
    trace : list of _RoleCallRecord or None
        List the boundary appends one record to per call, or ``None`` when the
        run keeps no trace.
    journal : _TrialJournal or None
        Journal of the attributes written inside the trial the run keeps open,
        or ``None`` when no trial is open.
    progress_at : callable or None
        Returns the ``Progress`` of the optimization at one position.
    shared_at : callable or None
        Returns the shared-value view of the optimization at one position and
        component.
    archives_at : callable or None
        Returns the named-archive view of the optimization at one position and
        component.
    standalone : bool
        Whether the hooks belong to a ``standalone`` block rather than a run.
    finished_inner_generations_at : callable or None
        Records the count of finished inner generations for the optimization
        at one position while its trial is open.
    """

    allocator: IDAllocator = field(default_factory=IDAllocator)
    trace: list[_RoleCallRecord] | None = None
    journal: _TrialJournal | None = None
    progress_at: Callable[[Any], Any] | None = None
    shared_at: Callable[[Any, Any], Any] | None = None
    archives_at: Callable[[Any, Any], Any] | None = None
    finished_inner_generations_at: Callable[[Any, int], None] | None = None
    standalone: bool = False
    _sequence: int = 0
    _subscriptions: list[
        tuple[
            str | None,
            Position | None,
            Callable[[RoleCallEvent], None],
            Callable[[], bool] | None,
        ]
    ] = field(default_factory=list)

    def temporary_copy(self, position: Any, component: Any) -> _RoleHooks:
        """Return hooks for a temporary copy of a component tree.

        A copy reads ``self.progress`` as the original does.  When a component
        of the copy first uses ``self.shared``, the copy takes a shallow copy of
        the original's current shared values; arrays stay read-only rather than
        being copied, and its writes stay in the copy.  When it first uses
        ``self.archives``, the copy takes a private copy of the original's
        current named archives, and its writes stay in the copy.

        Parameters
        ----------
        position : Position
            Position the copied tree is bound at.
        component : Component
            Component at the root of the copied tree.
        """
        copied = _RoleHooks(
            progress_at=self.progress_at,
            standalone=self.standalone,
        )
        if self.shared_at is not None or self.archives_at is not None:
            copied.journal = _TrialJournal()
        if self.shared_at is not None:
            from saealib.component._archives import AccessVersions
            from saealib.component._shared import _SharedView

            original_shared_at = self.shared_at
            values: dict[str, Any] | None = None
            versions = AccessVersions()

            def shared_at(_position: Any, part: Any) -> Any:
                nonlocal values
                if values is None:
                    current = original_shared_at(position, component)
                    values = dict(current._values)
                return _SharedView(values, part, lambda: copied.journal, versions)

            copied.shared_at = shared_at
        if self.archives_at is not None:
            from saealib.component._archives import (
                ArchivesView,
                _TemporaryArchiveStore,
            )

            original_archives_at = self.archives_at
            archive_store: Any = None

            def archives_at(_position: Any, part: Any) -> Any:
                nonlocal archive_store
                if archive_store is None:
                    original = original_archives_at(position, component)
                    archive_store = _TemporaryArchiveStore(
                        original._access._optimization, lambda: copied.journal
                    )
                return ArchivesView(part, archive_store.access(part))

            copied.archives_at = archives_at
        return copied

    def subscribe(
        self,
        handler: Callable[[RoleCallEvent], None],
        *,
        role: str | None = None,
        position: Position | None = None,
        enabled: Callable[[], bool] | None = None,
    ) -> None:
        """Deliver role calls to ``handler``.

        Handlers run in registration order across role, position, and
        all-role subscriptions.  A handler runs with the role context
        suspended, so a write it makes is external.

        Parameters
        ----------
        handler : callable
            Called with a `RoleCallEvent` for each event of the role.
        role : str or None, optional
            Role name whose calls are delivered.  Calls of every role are
            delivered when omitted.
        position : Position, optional
            Position of the component whose calls are delivered.  Calls at
            every position are delivered when omitted.
        enabled : callable or None, optional
            Predicate checked while a role call runs; the handler receives the
            call and its event is built only when it returns true.  No event is
            built for the call when it returns false.
        """
        self._subscriptions.append((role, position, handler, enabled))


class _Contract(NamedTuple):
    """The wrapper of one role method, prepared once at installation."""

    role: str
    method: str
    function: Callable[..., Any]
    signature: inspect.Signature
    receiver: str
    variadic_receiver: bool
    keyword_variadic: str | None
    absorbed: frozenset[str]
    dropped: frozenset[str]
    dropped_positions: tuple[int, ...]
    role_parameters: tuple[Any, ...]
    directed: bool
    places: Mapping[str, int]


def _make_contract(
    role: str,
    method: str,
    function: Callable[..., Any],
    parameters: tuple[ParameterSpec, ...],
) -> _Contract:
    """Prepare the wrapper data of one role method.

    ``parameters`` are the role parameters the role checker accepted for this
    function, which takes the positional ones in the same places. A name absent
    from the signature keeps its role place only when the role takes it by
    position, ``*args`` receives it and no named positional parameter holds that
    place; otherwise the boundary reports the value under its role name from the
    keywords.
    """
    signature = inspect.signature(function, follow_wrapped=False)
    first = next(iter(signature.parameters.values()))
    keyword_variadic = next(
        (
            parameter.name
            for parameter in signature.parameters.values()
            if parameter.kind is inspect.Parameter.VAR_KEYWORD
        ),
        None,
    )
    absorbed = frozenset(
        name
        for name in (parameter.name for parameter in parameters)
        if (
            name not in signature.parameters
            and keyword_variadic is not None
            and next(
                (parameter.kind for parameter in parameters if parameter.name == name),
                None,
            )
            is ParameterKind.KEYWORD_ONLY
        )
        or (name == first.name and first.kind is inspect.Parameter.POSITIONAL_ONLY)
    )
    dropped = frozenset(
        parameter.name
        for parameter in parameters
        if parameter.has_default
        and parameter.name not in signature.parameters
        and parameter.name not in absorbed
    )
    has_positional_variadic = any(
        parameter.kind is inspect.Parameter.VAR_POSITIONAL
        for parameter in signature.parameters.values()
    )
    positional_role_kinds = (
        ParameterKind.POSITIONAL_ONLY,
        ParameterKind.POSITIONAL_OR_KEYWORD,
    )
    dropped_positions = tuple(
        index
        for index, parameter in enumerate(
            item for item in parameters if item.kind in positional_role_kinds
        )
        if parameter.name in dropped and not has_positional_variadic
    )
    places: dict[str, int] = {}
    for index, parameter in enumerate(signature.parameters.values()):
        if index == 0:
            continue
        if parameter.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            places[parameter.name] = index - 1
    named_places = set(places.values())
    for place, parameter in enumerate(parameters):
        if (
            parameter.name not in signature.parameters
            and parameter.kind in positional_role_kinds
            and has_positional_variadic
            and place not in named_places
        ):
            places[parameter.name] = place
    return _Contract(
        role=role,
        method=method,
        function=function,
        signature=signature,
        receiver=first.name,
        variadic_receiver=first.kind is inspect.Parameter.VAR_POSITIONAL,
        keyword_variadic=keyword_variadic,
        absorbed=absorbed,
        dropped=dropped,
        dropped_positions=dropped_positions,
        role_parameters=parameters,
        directed=method in _DIRECTED_METHODS.get(role, ()),
        places=places,
    )


def _placeholder(self: Any, /, *args: Any, **kwargs: Any) -> Any:
    """Stand-in whose wrapper supplies the code object of every wrapper."""


def _make_wrapper(contract: _Contract) -> Any:
    """Build the boundary wrapper of one role method."""

    @wraps(contract.function)
    def wrapper(self: Any, /, *args: Any, **kwargs: Any) -> Any:
        if contract.directed and "direction" in kwargs:
            return _call_directed(contract, self, args, kwargs)
        return _call(contract, self, args, kwargs)

    return wrapper


def _actual_call_arguments(
    contract: _Contract, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Return the arguments the override itself takes.

    Optional role parameters omitted by the override are removed from both
    positional and keyword arguments; they remain visible to the event and
    trace facts.
    """
    actual_args = args
    if contract.dropped_positions:
        kept = list(args)
        for position in sorted(contract.dropped_positions, reverse=True):
            if position < len(kept):
                del kept[position]
        actual_args = tuple(kept)
    actual_kwargs = (
        {name: value for name, value in kwargs.items() if name not in contract.dropped}
        if contract.dropped
        else kwargs
    )
    return actual_args, actual_kwargs


def _same_array(left: np.ndarray, right: np.ndarray) -> bool:
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    try:
        if left.dtype.hasobject or right.dtype.hasobject:
            return all(
                a is b or (type(a) is type(b) and a == b)
                for a, b in zip(left.flat, right.flat, strict=True)
            )
        return bool(np.array_equal(left, right, equal_nan=True))
    except Exception:
        return False


class _PopulationBackup:
    __slots__ = ("data", "population", "schema", "size")

    def __init__(self, population: Any) -> None:
        self.population = population
        self.schema = tuple(population.schema)
        self.size = len(population)
        self.data = {
            name: np.array(population.get_array(name)[: self.size], copy=True)
            for name in self.schema
        }

    def changed(self) -> bool:
        population = self.population
        if len(population) != self.size or tuple(population.schema) != self.schema:
            return True
        for name, old in self.data.items():
            current = np.asarray(population.get_array(name)[: self.size])
            if not _same_array(current, old):
                return True
        return False

    def restore(self) -> None:
        population = self.population
        data = {name: np.array(value, copy=True) for name, value in self.data.items()}
        population.clear()
        if not self.size:
            return
        try:
            population._extend_internal(data, preserve_ids=True)
        except Exception:
            with suppress(Exception):
                population._extend_internal(
                    data, preserve_ids=True, allow_duplicate_ids=True
                )

    def copy_current(self) -> Any:
        population = self.population
        copied = population.empty_like(capacity=max(len(population), 1))
        if len(population):
            try:
                copied._extend_internal(population, preserve_ids=True)
            except Exception:
                copied._extend_internal(
                    population, preserve_ids=True, allow_duplicate_ids=True
                )
        copied._aliases = dict(getattr(population, "_aliases", {}))
        return copied


class _ArrayBackup:
    __slots__ = ("array", "copy")

    def __init__(self, array: np.ndarray) -> None:
        self.array = array
        self.copy = np.array(array, copy=True)

    def changed(self) -> bool:
        return not _same_array(self.array, self.copy)

    def restore(self) -> None:
        if not self.array.flags.writeable:
            return
        if self.array.dtype != self.copy.dtype:
            dtype_descriptor: Any = np.ndarray.dtype
            dtype_descriptor.__set__(self.array, self.copy.dtype)
        if self.array.shape != self.copy.shape:
            try:
                self.array.resize(self.copy.shape, refcheck=False)
            except Exception:
                np.ndarray.shape.__set__(self.array, self.copy.shape)
        self.array[...] = self.copy


def _restore_input_backups(backups: list[Any]) -> BaseException | None:
    failure: BaseException | None = None
    for backup in backups:
        if not backup.changed():
            continue
        try:
            backup.restore()
        except BaseException as error:
            if failure is None:
                failure = error
    return failure


def _input_backups(args: tuple[Any, ...], kwargs: dict[str, Any]) -> list[Any]:
    from saealib.population import Population
    from saealib.population._archive import Archive

    backups: list[Any] = []
    seen: set[int] = set()

    def collect(value: Any, depth: int = 0) -> None:
        if depth > 2 or value is None:
            return
        marker = id(value)
        if marker in seen:
            return
        seen.add(marker)
        if isinstance(value, Population):
            if not isinstance(value, Archive):
                backups.append(_PopulationBackup(value))
            return
        if isinstance(value, np.ndarray):
            backups.append(_ArrayBackup(value))
            return
        if isinstance(value, (list, tuple)):
            for item in value:
                collect(item, depth + 1)
        elif isinstance(value, dict):
            for item in value.values():
                collect(item, depth + 1)

    collect(args)
    collect(kwargs)
    return backups


class _InputState:
    __slots__ = ("result",)

    def __init__(self) -> None:
        self.result: Any = None


@contextmanager
def _guard_inputs(
    contract: _Contract,
    component: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    state = _InputState()
    module = type(component).__module__
    if (
        contract.method not in ("tell", "apply_results")
        or contract.role not in ("algorithm", "strategy")
        or module == "saealib"
        or module.startswith("saealib.")
    ):
        yield state
        return
    backups = _input_backups(args, kwargs)
    try:
        yield state
    except BaseException as error:
        failure = _restore_input_backups(backups)
        if failure is not None:
            add_note = getattr(error, "add_note", None)
            if add_note is not None:
                add_note(
                    "restoring an input after the failure also failed: "
                    f"{type(failure).__name__}: {failure}"
                )
        raise
    else:
        changed = [backup for backup in backups if backup.changed()]
        if not changed:
            return
        from saealib.population import Population

        replacement = None
        result = state.result
        if isinstance(result, Population):
            for backup in changed:
                if (
                    isinstance(backup, _PopulationBackup)
                    and result is backup.population
                ):
                    replacement = backup.copy_current()
                    break
        failure = _restore_input_backups(changed)
        if failure is not None:
            raise failure
        if replacement is not None:
            state.result = replacement


def _outer_algorithm_ask_active() -> bool:
    """Return whether an enclosing algorithm ``ask`` of this optimization is running."""
    from saealib.execution._active_optimization import _current_optimization

    optimization = _current_optimization()
    frame = _ACTIVE_ROLE.get()
    while frame is not None and frame._open:
        if (
            frame.optimization is optimization
            and frame.role == "algorithm"
            and frame.method == "ask"
        ):
            return True
        frame = frame.parent
    return False


def _rows_without_objective(candidates: Any) -> np.ndarray:
    """Return the row indices of ``candidates`` that do not carry ``f``."""
    from saealib.population import Population

    if "f" not in candidates.schema:
        return np.arange(len(candidates), dtype=np.intp)
    values = np.asarray(candidates.get_array("f"), dtype=float)
    if values.ndim == 1:
        stored = ~np.isnan(values)
    else:
        stored = ~np.isnan(values).any(axis=tuple(range(1, values.ndim)))
    assert isinstance(candidates, Population)
    return np.flatnonzero(~stored).astype(np.intp)


def _project_candidate_rows(candidates: Any, rows: Any, problem: Any) -> Any:
    """Project selected candidate rows when no optimizer owns the call."""
    from saealib.population import Population
    from saealib.population.genome import DenseVectorBatch
    from saealib.repair import repair_candidates

    if not len(rows) or not isinstance(candidates, Population):
        return candidates
    genomes = candidates.genomes
    if not isinstance(genomes, DenseVectorBatch):
        return candidates
    x = np.array(genomes.array[rows], dtype=float)
    projected = repair_candidates(x, problem=problem, repair=None)
    if np.array_equal(x, projected, equal_nan=True):
        return candidates
    updated = candidates.extract(np.arange(len(candidates), dtype=np.intp))
    if "x" in updated.schema:
        updated.update_rows(rows, {"x": projected})
    else:
        updated.update_rows(rows, {}, genome=DenseVectorBatch(projected))
    return updated


def _finish_ask_call(
    contract: _Contract,
    component: Any,
    result: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    """Repair an algorithm's ask result once at the outermost ask exit."""
    del args, kwargs
    if contract.role != "algorithm" or contract.method != "ask":
        return result
    from saealib.population import Population

    if not isinstance(result, Population) or not len(result):
        return result
    if _outer_algorithm_ask_active():
        return result
    rows = _rows_without_objective(result)
    if not len(rows):
        return result
    from saealib.execution._active_optimization import _current_optimization

    optimization = _current_optimization()
    root = None if optimization is None else getattr(optimization, "root", None)
    if root is not None and hasattr(root, "_repaired_candidates"):
        return root._repaired_candidates(result, rows)
    binding = _binding_of(component)
    if binding is None or binding.problem is None:
        return result
    return _project_candidate_rows(result, rows, binding.problem)


def _checked_result(contract: _Contract, component: Any, result: Any) -> Any:
    if contract.method not in ("tell", "apply_results"):
        return result
    from saealib.population import Population

    if result is None:
        raise ConfigurationError(
            f"{_component_name(component)}.{contract.method}() returned None "
            "instead of the next population; return the population unchanged "
            "when nothing changes",
            code="population_not_returned",
        )
    if not isinstance(result, Population):
        raise ConfigurationError(
            f"{_component_name(component)}.{contract.method}() returned "
            f"{_component_name(result)} instead of the next Population",
            code="population_not_returned",
        )
    return result


def _checked_result_ids(contract: _Contract, component: Any, result: Any) -> None:
    if contract.method not in ("tell", "apply_results"):
        return
    if "id" not in result.schema or not len(result):
        return
    ids = np.asarray(result.get_array("id")[: len(result)], dtype=np.int64)
    if ids.ndim != 1 or np.any(ids < 0) or len(np.unique(ids)) != len(ids):
        raise ConfigurationError(
            f"{_component_name(component)}.{contract.method}() returned a "
            "population whose candidate IDs are missing or repeated; repeated "
            "seats belong in the method's state, not as duplicate population rows",
            code="duplicate_population_ids",
        )


def _call(
    contract: _Contract, component: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Any:
    binding = _binding_of(component)
    if binding is None:
        _warn_unbound(component, contract.role, contract.method)
        actual_args, actual_kwargs = _actual_call_arguments(contract, args, kwargs)
        with _guard_inputs(contract, component, args, kwargs) as guard:
            guard.result = contract.function(component, *actual_args, **actual_kwargs)
        result = _finish_ask_call(contract, component, guard.result, args, kwargs)
        result = _checked_result(contract, component, result)
        return result
    if binding.problem is None:
        _warn_unbound(component, contract.role, contract.method)
    return _invoke(contract, binding, component, args, kwargs)


def _call_directed(
    contract: _Contract, component: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Any:
    """Run a call that names ``direction``, also for a method that does not take it."""
    value = kwargs["direction"]
    if value is None:
        return _call(contract, component, args, kwargs)
    try:
        arguments = _bound_arguments(contract, component, args, kwargs)
    except TypeError:
        return _call(contract, component, args, kwargs)
    columns = component._direction_columns(
        contract.method, {**arguments, "direction": value}
    )
    direction = _checked_direction(value, columns)
    kwargs = {**kwargs, "direction": direction}
    with _passing(component, direction):
        return _call(contract, component, args, kwargs)


_WRAPPER_CODE: Final = getattr(
    _make_wrapper(_make_contract("", "", _placeholder, ())), "__code__"
)


_CONTRACT_CELL: Final = _WRAPPER_CODE.co_freevars.index("contract")


def _role_wrapper_contract(value: Any) -> _Contract | None:
    """Return the contract of a boundary wrapper, by code identity."""
    if type(value) is not types.FunctionType or value.__code__ is not _WRAPPER_CODE:
        return None
    closure = value.__closure__
    if closure is None or len(closure) <= _CONTRACT_CELL:
        return None
    return closure[_CONTRACT_CELL].cell_contents


def _prepare_wrapper(
    cls: type, role: Role, method: RoleMethod, function: Callable[..., Any]
) -> tuple[type, str, Any]:
    """Prepare the wrapper of one role method defined by ``cls``."""
    return (
        cls,
        method.name,
        _make_wrapper(
            _make_contract(role.name, method.name, function, method.parameters)
        ),
    )


def _prepare_role_wrappers(cls: type, role: Role) -> list[tuple[type, str, Any]]:
    """Prepare the wrappers of ``role`` for the methods ``cls`` defines."""
    namespace = _class_dict(cls)
    plan: list[tuple[type, str, Any]] = []
    for method in role.methods:
        function = namespace.get(method.name, _MISSING)
        if function is _MISSING or _role_wrapper_contract(function) is not None:
            continue
        plan.append(_prepare_wrapper(cls, role, method, function))
    return plan


def _prepare_class_wrappers(cls: type) -> list[tuple[type, str, Any]]:
    """Prepare the wrappers of every role method ``cls`` defines."""
    namespace = _class_dict(cls)
    plan: list[tuple[type, str, Any]] = []
    for role in roles_of(cls):
        for method in role.methods:
            function = namespace.get(method.name, _MISSING)
            if function is _MISSING or _role_wrapper_contract(function) is not None:
                continue
            plan.append(_prepare_wrapper(cls, role, method, function))
    return plan


def _install_wrappers(plan: list[tuple[type, str, Any]]) -> None:
    """Install prepared wrappers, restoring the class on failure."""
    installed: list[tuple[type, str, Any]] = []
    try:
        for cls, name, wrapper in plan:
            previous = _class_dict(cls).get(name, _MISSING)
            setattr(cls, name, wrapper)
            installed.append((cls, name, previous))
    except Exception as error:
        for cls, name, previous in reversed(installed):
            try:
                setattr(cls, name, previous)
            except Exception:
                continue
        if len(installed) < len(plan):
            cls, name = plan[len(installed)][:2]
            raise ConfigurationError(
                f"{_class_name(cls)}.{name} cannot be wrapped by the role "
                f"boundary: {error}",
                code=_INSTALL_FAILED,
            ) from error
        raise


class _Invocation:
    """The boundary call whose role body is running now.

    An invocation names its hooks while its role body runs and drops them when
    the body ends, so it is the parent only of a call of the same hooks, and a
    context copied during the call cannot make a later call name an ended
    invocation as its parent.
    """

    __slots__ = ("hooks", "sequence")

    def __init__(self, hooks: _RoleHooks, sequence: int) -> None:
        self.hooks: _RoleHooks | None = hooks
        self.sequence = sequence

    def owns(self, hooks: _RoleHooks) -> bool:
        """Return whether ``hooks`` owns this still running invocation."""
        return self.hooks is hooks

    def end(self) -> None:
        """End the invocation, so it is no longer the parent of a call."""
        self.hooks = None


_ACTIVE_INVOCATION: Final[ContextVar[_Invocation | None]] = ContextVar(
    "saealib_role_call_invocation", default=None
)


def _same_manager_call(
    frame: Any,
    contract: _Contract,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> bool:
    """Return whether ``args`` name the archive and encoder of ``frame``."""
    current = _Arguments(contract.places, args, kwargs)
    running = frame.arguments
    for name in ("archive", "feature_encoder"):
        held = running.get(name) if running is not None else None
        if held is not current.get(name):
            return False
    return True


def _invoke(
    contract: _Contract,
    binding: _Binding,
    component: Component,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    """Run one role-method call of a bound component through the boundary."""
    frame = _ACTIVE_ROLE.get()
    if frame is not None and frame.owns(component) and frame.method == contract.method:
        if contract.role == "surrogate_manager" and not _same_manager_call(
            frame, contract, args, kwargs
        ):
            return _run_body(contract, component, binding, args, kwargs)
        return contract.function(component, *args, **kwargs)
    hooks = binding.hooks
    if hooks is None:
        with state_snapshot(component, contract.method):
            with _guard_inputs(contract, component, args, kwargs) as guard:
                guard.result = _run_body(contract, component, binding, args, kwargs)
            result = _finish_ask_call(contract, component, guard.result, args, kwargs)
            result = _checked_result(contract, component, result)
            _finished = component._finished_call(contract.method, result)
            _checked_result_ids(contract, component, _finished)
            return _finished
    with state_snapshot(component, contract.method):
        return _invoke_with_hooks(hooks, contract, component, binding, args, kwargs)


def _run_body(
    contract: _Contract,
    component: Component,
    binding: _Binding,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    """Run the role method on the values its transform setting asks for."""
    outer = _ACTIVE_ROLE.get()
    actual_args, actual_kwargs = _actual_call_arguments(contract, args, kwargs)
    call = _Arguments(contract.places, actual_args, actual_kwargs)
    with _RoleFrame(component, contract.method, contract.role, call) as frame:
        from saealib.execution._active_optimization import _current_optimization

        frame.optimization = _current_optimization()
        adapter = _ADAPTERS.get((contract.role, contract.method))
        if adapter is None or (outer is not None and outer.owns(component)):
            return contract.function(component, *actual_args, **actual_kwargs)

        def run() -> Any:
            return contract.function(component, *call.args, **call.kwargs)

        return adapter(run, component, binding, call, outer)


def _role_nesting(
    outer: _RoleFrame | None, role: str, method: str
) -> tuple[bool, bool]:
    nested = False
    role_nested = False
    frame = outer
    while frame is not None and frame._open:
        if frame.role == role:
            role_nested = True
            if frame.method == method:
                nested = True
                break
        frame = frame.parent
    return nested, role_nested


def _invoke_with_hooks(
    hooks: _RoleHooks,
    contract: _Contract,
    component: Component,
    binding: _Binding,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    position = binding.position
    outer = _ACTIVE_ROLE.get()
    nested, role_nested = _role_nesting(outer, contract.role, contract.method)
    handlers = tuple(
        handler
        for subscribed_role, at, handler, enabled in hooks._subscriptions
        if (subscribed_role is None or subscribed_role == contract.role)
        and (at is None or at == position)
        and (enabled is None or enabled())
    )
    trace = hooks.trace
    where = (position, contract.role, contract.method)
    input_populations = _populations((*args, *kwargs.values()))
    arguments: dict[str, Any] | None = None
    input_ids: tuple[np.ndarray, ...] = ()
    if handlers or trace is not None or input_populations:
        try:
            arguments = _bound_arguments(contract, component, args, kwargs)
        except TypeError:
            if trace is not None:
                trace.append(
                    _RoleCallRecord(
                        sequence=hooks._sequence,
                        parent=_active_sequence(hooks),
                        position=position,
                        role=contract.role,
                        method=contract.method,
                        inputs=(),
                        input_ids=(),
                        status=_FAILED,
                    )
                )
                hooks._sequence += 1
            return contract.function(component, *args, **kwargs)
    if input_populations:
        input_ids = _assign_ids(hooks, where, input_populations, trace is not None)
    record: _RoleCallRecord | None = None
    invocation: _Invocation | None = None
    token: Any = None
    if trace is not None:
        assert arguments is not None
        record = _RoleCallRecord(
            sequence=hooks._sequence,
            parent=_active_sequence(hooks),
            position=position,
            role=contract.role,
            method=contract.method,
            inputs=_input_facts(contract, arguments),
            input_ids=input_ids,
        )
        hooks._sequence += 1
        trace.append(record)
        invocation = _Invocation(hooks, record.sequence)
    inputs: Mapping[str, Any] = MappingProxyType({})
    try:
        if handlers:
            assert arguments is not None
            inputs = _event_inputs(contract, arguments)
            _deliver_handlers(
                handlers,
                RoleCallEvent(
                    position,
                    contract.role,
                    contract.method,
                    _BEFORE,
                    inputs,
                    None,
                    component,
                    nested,
                    role_nested,
                    _event_progress(hooks, position),
                ),
            )
        if invocation is not None:
            token = _ACTIVE_INVOCATION.set(invocation)
        try:
            try:
                with _guard_inputs(contract, component, args, kwargs) as guard:
                    guard.result = _run_body(contract, component, binding, args, kwargs)
                result = guard.result
            finally:
                if invocation is not None:
                    _ACTIVE_INVOCATION.reset(token)
                    invocation.end()
            result = _finish_ask_call(contract, component, result, args, kwargs)
            result = _checked_result(contract, component, result)
            result = component._finished_call(contract.method, result)
            output_ids = _assign_output_ids(hooks, where, result, trace is not None)
            _checked_result_ids(contract, component, result)
        except BaseException:
            if record is not None:
                record.status = _FAILED
            raise
        if record is not None:
            record.output = _output_facts(result)
            record.output_ids = output_ids
        if handlers:
            _deliver_handlers(
                handlers,
                RoleCallEvent(
                    position,
                    contract.role,
                    contract.method,
                    _AFTER,
                    inputs,
                    _event_output(result),
                    component,
                    nested,
                    role_nested,
                    _event_progress(hooks, position),
                ),
            )
    except BaseException:
        if record is not None:
            record.status = _FAILED
        raise
    return result


def _event_progress(hooks: _RoleHooks, position: Position | None) -> Any:
    """Return the counters of ``position`` when its role call runs."""
    if hooks.progress_at is None or position is None:
        return None
    try:
        return hooks.progress_at(position)
    except ConfigurationError:
        return None


def _active_sequence(hooks: _RoleHooks) -> int | None:
    """Return the sequence of the call of ``hooks`` that is running now."""
    invocation = _ACTIVE_INVOCATION.get()
    return (
        invocation.sequence
        if invocation is not None and invocation.owns(hooks)
        else None
    )


def _deliver_handlers(
    handlers: tuple[Callable[..., None], ...], event: RoleCallEvent
) -> None:
    token = _ACTIVE_INVOCATION.set(None)
    try:
        with _suspended_role_context():
            for handler in handlers:
                handler(event)
    finally:
        _ACTIVE_INVOCATION.reset(token)


def _bound_arguments(
    contract: _Contract,
    component: Component,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Return the arguments of the call by parameter name, without the receiver."""
    actual_args, actual_kwargs = _actual_call_arguments(contract, args, kwargs)
    bound = contract.signature.bind(component, *actual_args, **actual_kwargs)
    bound.apply_defaults()
    arguments = dict(bound.arguments)
    if contract.variadic_receiver:
        arguments[contract.receiver] = arguments[contract.receiver][1:]
    else:
        arguments.pop(contract.receiver)
    if contract.absorbed:
        assert contract.keyword_variadic is not None
        keyword_variadic = arguments[contract.keyword_variadic]
        for name in contract.absorbed:
            if name in keyword_variadic:
                arguments[name] = keyword_variadic.pop(name)
    if contract.dropped:
        positional_role = [
            parameter
            for parameter in contract.role_parameters
            if parameter.kind
            in (
                ParameterKind.POSITIONAL_ONLY,
                ParameterKind.POSITIONAL_OR_KEYWORD,
            )
        ]
        for parameter in contract.role_parameters:
            if parameter.name not in contract.dropped:
                continue
            value = _MISSING
            if parameter.name in kwargs:
                value = kwargs[parameter.name]
            else:
                for index, role_parameter in enumerate(positional_role):
                    if role_parameter.name == parameter.name and index < len(args):
                        value = args[index]
                        break
            if value is _MISSING and parameter.has_default:
                value = parameter.default
            if value is not _MISSING:
                arguments[parameter.name] = value
    return arguments


def _event_inputs(
    contract: _Contract, arguments: Mapping[str, Any]
) -> Mapping[str, Any]:
    """Return the declared arguments with their first-level arrays protected."""
    parameters = contract.signature.parameters
    values: dict[str, Any] = {}
    for name, value in arguments.items():
        parameter = parameters.get(name)
        if parameter is None:
            values[name] = _protected(value)
        elif parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            values[name] = tuple(_protected(item) for item in value)
        elif parameter.kind is inspect.Parameter.VAR_KEYWORD:
            values[name] = MappingProxyType(
                {key: _protected(item) for key, item in value.items()}
            )
        else:
            values[name] = _protected(value)
    return MappingProxyType(values)


def _protected(value: Any) -> Any:
    """Return an array value as a read-only view and any other value as it is."""
    if isinstance(value, np.ndarray):
        view = value.view()
        view.setflags(write=False)
        return view
    return value


def _event_output(result: Any) -> Any:
    """Return the output value with its top-level arrays protected."""
    if isinstance(result, tuple):
        items = tuple(_protected(item) for item in result)
        kind = type(result)
        factory = getattr(kind, "_make", None)
        if hasattr(kind, "_fields") and callable(factory):
            return factory(items)
        return items
    return _protected(result)


def _input_facts(
    contract: _Contract, arguments: Mapping[str, Any]
) -> tuple[tuple[str, Any], ...]:
    """Return one fact per declared argument for the run trace."""
    parameters = contract.signature.parameters
    facts: list[tuple[str, Any]] = []
    for name, value in arguments.items():
        parameter = parameters.get(name)
        if parameter is not None and parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            facts.append((name, tuple(_facts(item) for item in value)))
        elif parameter is not None and parameter.kind is inspect.Parameter.VAR_KEYWORD:
            facts.append((name, {key: _facts(item) for key, item in value.items()}))
        else:
            facts.append((name, _facts(value)))
    return tuple(facts)


def _output_facts(result: Any) -> Any:
    """Return a compact description of a returned value for the run trace."""
    if isinstance(result, tuple):
        return tuple(_facts(item) for item in result)
    return _facts(result)


def _facts(value: Any) -> Any:
    """Return a compact description of one value for the run trace."""
    if isinstance(value, np.ndarray):
        return ("array", value.shape, str(value.dtype))
    from saealib.population import Population

    if isinstance(value, Population):
        return ("population", len(value))
    return None


def _assign_output_ids(
    hooks: _RoleHooks,
    where: tuple[Position | None, str, str],
    result: Any,
    collect: bool,
) -> tuple[np.ndarray, ...]:
    """Assign candidate IDs to the populations the call returns."""
    populations = _populations(result if isinstance(result, tuple) else (result,))
    if not populations:
        return ()
    return _assign_ids(hooks, where, populations, collect)


def _populations(values: Any) -> list[Population]:
    """Return the populations of one call that have an ID column."""
    from saealib.population import Population

    return [
        value
        for value in values
        if isinstance(value, Population) and "id" in value._data
    ]


def _assign_ids(
    hooks: _RoleHooks,
    where: tuple[Position | None, str, str],
    populations: list[Population],
    collect: bool,
) -> tuple[np.ndarray, ...]:
    """Scan, validate, reserve and assign candidate IDs in three phases.

    Phase one reads every ID column without side effects: it checks the column
    dtype and shape, counts the unassigned rows of a column once even when
    several populations share it, records the highest assigned ID, and
    validates the assigned IDs of a column that has unassigned rows.  Phase two
    checks the int64 range and the dtype capacity for exactly the rows that
    phase three would assign.  Phase three reserves the allocator above the
    highest assigned ID and assigns each population after reading its
    unassigned rows again, so a population sharing its column with an earlier
    one in the same call is not assigned twice.
    """
    groups: list[tuple[Any, Any, int]] = []
    problems: dict[int, ValidationError] = {}
    for population in populations:
        column = population._data["id"]
        dtype = column.dtype
        index = _shared_column(groups, column)
        if index is None:
            groups.append((column, dtype, len(population)))
            index = len(groups) - 1
        elif len(population) > groups[index][2]:
            groups[index] = (groups[index][0], dtype, len(population))
        if dtype.kind != "i":
            problems.setdefault(
                index,
                _id_error(
                    where,
                    f"has an id column of dtype {dtype} that cannot hold candidate ids",
                ),
            )
        elif column.ndim != 1:
            problems.setdefault(
                index,
                _id_error(
                    where,
                    f"has an id column with {column.ndim} dimensions; candidate ids "
                    "are one-dimensional",
                ),
            )
    highest = -1
    counts: list[int] = []
    for index, (column, dtype, size) in enumerate(groups):
        if index in problems:
            counts.append(0)
            continue
        ids = column[:size]
        if ids.size:
            highest = max(highest, int(ids.max()))
        count = int(np.count_nonzero(ids == _UNASSIGNED_ID))
        if count:
            if count != int(np.count_nonzero(ids < 0)):
                problems.setdefault(
                    index,
                    _id_error(
                        where,
                        "has a negative candidate id other than the unassigned marker",
                    ),
                )
            elif len(ids) != np.unique(ids[ids != _UNASSIGNED_ID]).size + count:
                problems.setdefault(
                    index,
                    _id_error(
                        where, "has duplicate assigned before candidate ids are added"
                    ),
                )
        elif ids.size and int(ids.min()) < 0:
            problems.setdefault(
                index,
                _id_error(
                    where,
                    "has a negative candidate id other than the unassigned marker",
                ),
            )
        counts.append(count)
    for index in sorted(problems):
        raise problems[index]
    total = sum(counts)
    cursor = max(hooks.allocator.next_value, highest + 1)
    last = cursor + total - 1
    if total and last > np.iinfo(np.int64).max:
        raise _id_error(
            where,
            f"needs candidate ids up to {last} that do not fit the int64 range",
        )
    for (column, dtype, size), count in zip(groups, counts):
        if count and cursor + count - 1 > np.iinfo(dtype).max:
            raise _id_error(
                where,
                f"needs candidate ids up to {cursor + count - 1} that do not fit "
                f"the id column dtype {dtype}",
            )
        cursor += count
    if highest >= hooks.allocator.next_value:
        hooks.allocator.reserve(highest)
    for population in populations:
        unassigned = np.flatnonzero(
            population._data["id"][: len(population)] == _UNASSIGNED_ID
        )
        if unassigned.size:
            population._assign_ids(
                unassigned, hooks.allocator.allocate(unassigned.size)
            )
    if not collect:
        return ()
    return tuple(_id_snapshot(population) for population in populations)


def _shared_column(groups: list[tuple[Any, Any, int]], column: Any) -> int | None:
    """Return the group whose ID column shares memory with ``column``."""
    for index, (other, _, _) in enumerate(groups):
        if other is column or np.shares_memory(other, column):
            return index
    return None


def _id_error(where: tuple[Position | None, str, str], reason: str) -> ValidationError:
    position, role, method = where
    place = (
        "the root component"
        if position is None or not position.parts
        else f"the component at {position}"
    )
    return ValidationError(f"{place} {reason} from role {role!r} method {method!r}")


def _id_snapshot(population: Population) -> np.ndarray:
    snapshot = np.array(population._data["id"][: len(population)], dtype=np.int64)
    snapshot.setflags(write=False)
    return snapshot


_publish_public_module("saealib.core", [RoleCallEvent])
