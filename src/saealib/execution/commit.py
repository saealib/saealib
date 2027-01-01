"""The commit point of a run, where pending records land.

A change to a bound component is made through its ``pending`` view:
``component.pending.name = value`` holds a value or a place change, and the
commit point at the start of the next trial resolves, checks, and applies the
held records as one unit.  A direct assignment, a deletion, or a ``set_params``
call from outside the component's own role is refused, and the message names
the pending form; those hooks are bypassed by an overridden ``set_params``
before ``super()`` and by writes that reach ``__dict__`` directly.
``SetParameter`` and ``ReplaceComponent`` requests and controller commands join
the same store.

A value record targets a name the component declares settable.  A place record
targets a raw instance attribute, or an element of a strictly built-in ``list``,
``tuple``, or ``dict`` reachable from it.  An element change rebuilds the
container and writes the parent attribute, so a shared container is not
changed; one undo entry is kept per parent attribute.

The commit point never runs user code to try something out: each setter,
handler, declaration, seed getter, fact getter, and controller call runs
once, for real.  Structure is applied with raw writes and undone by writing the
recorded values back.  Values come after the structure, so handlers,
declarations, and fact getters see the new tree.  The ``check_problem`` hooks
run once, after the values when the commit point writes any.  A
``ValidationError`` raised while values are applied is refused before
publication: every instance dictionary and slot written in this commit point,
including derived attributes and the construction record, is restored through
the same raw-write undo as structure, and the change follows ``on_rejection``.
Any other exception or interrupt raised while values are applied is not undone:
the published facts keep their values, the written values stay, and the run
stops.  Declarations and facts read the configuration, as their docstrings
state.

Not protected: an in-place change inside a container a component holds and state
outside the run.  A non-validation failure during value application is not
undone; a declaration or root fact getter that changes arbitrary state is not
restored either, because the commit point promises only that it puts back the
raw attribute writes it made and the state of the random generators.  The
commit point uses no trial journal and copies no controller attributes.

A row request that carries no values is evaluated at the commit point, after the
transitions and before the declarations, while no flow evaluation is
outstanding.  The commit point charges the request's rows to the budget and
records the rows that come back with true values as an evaluated-row request;
no row reaches a collection before its evaluation completed.
"""

from __future__ import annotations

import contextlib
import gc
import types
import warnings
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, NoReturn, cast
from weakref import WeakKeyDictionary

import numpy as np

from saealib._component_names import _component_name
from saealib._public_module import _publish_public_module
from saealib.callback import (
    ConfigurationChange,
    ConfigurationCommittedEvent,
    PostEvaluationRequestEvent,
)
from saealib.component._bindings import (
    MISSING,
    _binding_of,
    _bound_elsewhere,
    _data_descriptor,
    _stored_binding,
)
from saealib.component.config import (
    _canonical_value,
    _construction_argument_names,
    _live_public_argument,
    _rebuild_construction,
    _Value,
)
from saealib.component.parameters import (
    _RESERVED_PARAMETER_NAMES,
    _parameter_advice,
    _runtime_set_params,
    diagnostic_for,
    settable_parameters,
)
from saealib.component.position import Attribute, Index, Key, Position
from saealib.component.roles import roles_of
from saealib.component.tree import (
    _holds_component,
    _instance_dictionary,
    _is_component,
    _slot_names,
    _slot_values,
    build_tree,
)
from saealib.diagnostics import Diagnostic, Severity
from saealib.evaluator import request_origin_kind
from saealib.exceptions import (
    ConfigurationError,
    EvaluationFatalError,
    ReplacementRejectedError,
    TrialRollbackError,
    ValidationError,
)
from saealib.execution._history_recording import record_commit_point
from saealib.execution._optimization_parts import (
    _optimization_parts,
    _OptimizationPart,
    _owner_of,
    _prepare_child_comparators,
    _problem_decided,
    position_problems,
)
from saealib.execution._random_streams import _normalize_seed
from saealib.population._population import _same_column_spec
from saealib.problem._problem import _problem_identity
from saealib.problem._view import ProblemView, _unwrap_problem
from saealib.termination import _MaxFe
from saealib.transition import (
    _ADD,
    EvaluatedRows,
    EvaluateRows,
    StagedColumns,
    Transition,
    TransitionContext,
    _added_names,
    _evaluate_request,
    _rebuild_values,
    _stage_at,
)

_VALUE = "value"
_PLACE = "place"
_REFUSED_COMMAND = "refused command"

_NOT_PLACED = "parameter_target_unplaced"
_UNBOUND = "parameter_target_unbound"
_STRUCTURAL = "parameter_change_structural"
_PLACEMENT = "component_placement_changed"
_DECLARATION = "column_declaration_failed"
_FACTS = "root_facts_changed"
_REFUSED = "parameter_change_refused"
_UNSUITABLE = "component_protocol_mismatch"

_ARCHIVE_TARGET = "archive"
_POPULATION_TARGET = "population"

_SLOT_NAMES: WeakKeyDictionary[type, tuple[str, ...]] = WeakKeyDictionary()

_END: Any = object()

_ValueSnapshot = tuple[
    Any,
    dict[str, Any] | None,
    dict[str, Any] | None,
    dict[Any, Any],
    Any,
]


def _row_target(target: str) -> None:
    """Refuse a row request target other than the two collections name."""
    if target not in (_ARCHIVE_TARGET, _POPULATION_TARGET):
        raise ValidationError(
            f"a row request targets 'archive' or 'population', not {target!r}"
        )


def _value_key(component: Any, name: str) -> tuple[Any, ...]:
    """Return the key a value record of one component and name uses."""
    return (_VALUE, id(component), name)


def _place_key(position: Position) -> tuple[Any, ...]:
    """Return the key a place record of one position uses."""
    return (_PLACE, position)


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
        object.__setattr__(self, "parsed", _position_of(self.position, "SetParameter"))
        if isinstance(self.position, str):
            object.__setattr__(self, "position", _exact_text(self.position))
        if not isinstance(self.name, str) or not self.name:
            raise ValidationError("SetParameter needs a non-empty parameter name")
        object.__setattr__(self, "name", _exact_text(self.name))


@dataclass(frozen=True)
class ReplaceComponent:
    """One structural change a caller or a controller asks for.

    Attributes
    ----------
    position : Position or str
        Typed absolute position the change replaces, or the path string of it.
    component : object
        Component, ``None``, or a built-in container of them the position
        takes.  The run places a copy, so this object keeps no state of the
        run.
    transition : Transition or None
        Transition the commit point runs once the change is applied.  It runs
        after the new structure and values are in effect and receives the
        position, the published value it replaced, and the staged collections.
    parsed : Position
        Position the change names, parsed once when the change is built.
    """

    position: Position | str
    component: Any = None
    transition: Any = None
    parsed: Position = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        if isinstance(self.position, str):
            object.__setattr__(self, "position", _exact_text(self.position))
        object.__setattr__(
            self, "parsed", _position_of(self.position, "ReplaceComponent")
        )
        if self.transition is not None and not isinstance(self.transition, Transition):
            raise ValidationError(
                "a transition must be a Transition, not "
                f"{_component_name(self.transition)}"
            )


@dataclass(frozen=True)
class ReplaceInPopulation:
    """Replace rows in a child optimization's population immediately.

    Pass this command to a child optimization's ``request()`` method inside an
    enclosing optimization's role method.  Unlike :meth:`Runtime.request`,
    which applies changes at the next commit point, ``ReplaceInPopulation``
    applies at once inside the issuing optimization's step and is undone if
    that step fails.

    Attributes
    ----------
    ids : array-like of int
        Candidate IDs in the target optimization's population to overwrite.
        Each ID must be unique and present in the target population.
    rows : Population
        Evaluated rows from a source optimization, in the same order as
        ``ids``.  The replaced rows carry the source rows' candidate IDs; when
        the target already holds the same point, its row is kept and the source
        ID is recorded as an alias of it.  A column the given rows do not have
        returns to its declared default.
    """

    ids: Any
    rows: Any

    def __post_init__(self) -> None:
        from saealib.population import Population

        if not isinstance(self.rows, Population):
            raise ValidationError(
                "ReplaceInPopulation rows must be a Population, not "
                f"{_component_name(self.rows)}"
            )
        raw_ids = np.asarray(self.ids)
        if raw_ids.ndim != 1:
            raise ValidationError("ReplaceInPopulation ids must be one-dimensional")
        if len(raw_ids) == 0:
            ids = np.empty(0, dtype=np.int64)
        elif raw_ids.dtype.kind not in "iu":
            raise ValidationError("ReplaceInPopulation ids must contain integer IDs")
        else:
            ids = raw_ids.astype(np.int64, copy=True)
        if len(ids) != len(self.rows):
            raise ValidationError(
                f"ReplaceInPopulation received {len(ids)} id(s) for "
                f"{len(self.rows)} row(s)"
            )
        if len(np.unique(ids)) != len(ids):
            raise ValidationError("ReplaceInPopulation ids must not contain duplicates")
        object.__setattr__(self, "ids", ids)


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
    candidate_ids : array-like or None
        Candidate IDs the commit point allocated for these rows, or ``None`` for
        a request that takes its IDs when a trial records it.
    """

    genomes: Any
    f: Any
    g: Any = None
    cv: Any = None
    target: str = _ARCHIVE_TARGET
    candidate_ids: Any = None

    def __post_init__(self) -> None:
        _row_target(self.target)


@dataclass(frozen=True)
class _AppendUnevaluatedRows:
    """One request that adds rows without values and has them evaluated.

    The run evaluates the rows with the evaluator at the next commit point that
    runs while no flow evaluation is outstanding, charges them to the budget,
    and records the rows that come back with true values in the node's
    collections as an evaluated-row request would.  The rows that fail or never
    complete are dropped.  The genomes are validated against the problem's space
    when the request is made, and the algorithm is not told about the rows.

    Attributes
    ----------
    genomes : GenomeBatch
        Genomes of the rows, one genome per row.
    target : str
        ``"archive"`` records the evaluated rows in the archives only,
        ``"population"`` records them in the archives and appends them to the
        population.
    """

    genomes: Any
    target: str = _ARCHIVE_TARGET

    def __post_init__(self) -> None:
        _row_target(self.target)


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
        the change, or `MISSING` when the name has no stored value.
    candidate : object
        Value the change asked for.
    source : str or None
        Controller that asked for the change, or ``None`` for a request or a
        pending write.
    """

    position: Position | str
    name: str
    previous: Any
    candidate: Any
    source: str | None = None


@dataclass(frozen=True)
class _Record:
    """One held change.

    A value record names a component and one of its declared parameters; a place
    record names a typed absolute position.  The key of a value record is the
    component identity and the name, and the key of a place record is its
    position, so a later record of the same key replaces the earlier one.
    """

    kind: str
    position: Position
    value: Any
    component: Any = None
    name: str | None = None
    source: str | None = None
    transition: Any = None
    arguments: tuple[str, ...] = ()
    command: Any = None
    orphaned: bool = False

    def key(self) -> tuple[Any, ...]:
        """Return the key the record deduplicates under."""
        if self.kind is _REFUSED_COMMAND:
            return (_REFUSED_COMMAND, id(self.command))
        if self.kind is _VALUE:
            assert self.name is not None
            if self.orphaned:
                return (_VALUE, "orphan", self.position, self.name)
            return _value_key(self.component, self.name)
        return _place_key(self.position)


def _waits_for_evaluations(record: _Record) -> bool:
    """Return whether a change is held back until no evaluation is in flight.

    Arrived rows hold ``cv`` of the aggregator they were received under.
    """
    return record.kind is _PLACE or any(
        type(segment) is Attribute and segment.name == "violation_aggregator"
        for segment in record.position.parts
    )


def _apply_operation(records: dict[tuple[Any, ...], _Record], operation: Any) -> None:
    """Apply one write or key cancellation to ``records``."""
    if isinstance(operation, _Record):
        key = operation.key()
        records.pop(key, None)
        records[key] = operation
    else:
        records.pop(operation, None)


def _apply_operations(
    records: dict[tuple[Any, ...], _Record], operations: list[Any]
) -> None:
    """Apply one ordered list of writes and key cancellations to ``records``."""
    for operation in operations:
        _apply_operation(records, operation)


class _RecordStore:
    """The insertion-ordered records one run holds."""

    __slots__ = ("_records",)

    def __init__(self) -> None:
        self._records: dict[tuple[Any, ...], _Record] = {}

    def __bool__(self) -> bool:
        return bool(self._records)

    def put(self, record: _Record) -> None:
        """Keep one record, replacing an earlier record of the same key."""
        _apply_operation(self._records, record)

    def get(self, key: tuple[Any, ...]) -> _Record | None:
        """Return the record of one key, if the store holds it."""
        return self._records.get(key)

    def pop(self, key: tuple[Any, ...]) -> None:
        """Drop the record of one key, if the store holds it."""
        _apply_operation(self._records, key)

    def apply(self, operations: list[Any]) -> None:
        """Apply one ordered list of writes and key cancellations."""
        _apply_operations(self._records, operations)

    def take(self) -> list[_Record]:
        """Return every record in delivery order."""
        return list(self._records.values())

    def places(self) -> tuple[Position, ...]:
        """Return the positions of the place records, in delivery order."""
        return tuple(
            record.position
            for record in self._records.values()
            if record.kind is _PLACE
        )

    def holds_waiting(self) -> bool:
        """Return whether the store holds a record that waits for evaluations."""
        return any(_waits_for_evaluations(record) for record in self._records.values())

    def clear(self) -> None:
        """Drop every record."""
        self._records.clear()


class _CloseRequestedError(BaseException):
    """A call-out asked the run to close while a guarded region ran."""


class _RejectionError(Exception):
    """One change the commit point refused, with the position it names.

    ``diagnostics`` holds its reasons when they differ from those of ``cause``, and
    ``others`` holds the further refusals the same phase of the commit point
    found.
    """

    __slots__ = ("cause", "diagnostics", "others", "position", "source")

    def __init__(
        self,
        position: Position,
        cause: BaseException,
        *,
        diagnostics: Sequence[Diagnostic] = (),
        source: str | None = None,
    ) -> None:
        super().__init__()
        self.position = position
        self.cause = cause
        self.diagnostics = tuple(diagnostics)
        self.source = source
        self.others: tuple[_RejectionError, ...] = ()


def _raise_refusals(refusals: list[_RejectionError]) -> None:
    """Raise the refusals one phase collected as one, or return without any."""
    if not refusals:
        return
    first, *others = refusals
    first.others = tuple(others)
    raise first from first.cause


class _PreparedOptimization:
    """One optimization's prepared commit-point state and operations."""

    def __init__(
        self,
        commit: Any,
        owner: Any,
        *,
        max_pending: int | None,
        in_flight: bool,
    ) -> None:
        self.commit = commit
        self.runtime = commit.runtime
        self.tables = commit.tables
        self.owner = owner
        self.position = owner.position
        self.problem = owner.problem
        self.charged_before = self.tables.ledger.charged_for(self.problem)
        self.observation = owner.observation
        self.max_pending = max_pending
        self.in_flight = in_flight
        self.values: dict[str, Any] = {}
        self.tickets: list[Any] = []
        self.staged: dict[str, StagedColumns] = {}
        self.declared: dict[Position, frozenset[str]] = owner._declared_names
        self.collections: dict[str, Any] = {}
        self.other_collections: dict[str, Any] = {}
        self.archive_names: tuple[str, ...] = ()
        self.completion = owner.completion
        self.refilling = owner.refill
        self.facts_changed = False
        self.tree_changed = False
        self.generator: Any = None
        self.generator_position: Position | None = None

    def prepare_facts(self) -> None:
        """Read the declarations and facts of this optimization's new tree."""
        from saealib.component._access import declaration_problem
        from saealib.component._archives import method_archive_names
        from saealib.execution._step_execution import _columns

        part = self.commit._applied_parts[self.position]
        with declaration_problem(self.tables.store.problem_view(self.problem)):
            attributes, declared, first = _columns(
                self.problem, part, call=self.commit._user_call
            )
            self.archive_names = method_archive_names(part)
        self.declared = declared
        self._migrate(attributes, declared, first)
        self._read_facts()

    def _migrate(
        self,
        attributes: list[Any],
        declared: dict[Position, frozenset[str]],
        first: dict[str, Position],
    ) -> None:
        from saealib.execution._step_execution import _copy_collection
        from saealib.execution._violation_values import (
            _rows_to_hand_over,
            hand_over_personal_bests,
            handover_columns,
        )

        declared_now = (
            frozenset().union(*declared.values()) if declared else frozenset()
        )
        declared_before: set[str] = set()
        for component in self.commit.leaving:
            position = self.tables.tree.position_of(component)
            if self.tables.position_owners.get(position) != self.position:
                continue
            declared_before |= self.owner._declared_names.get(position, frozenset())
        leaving = declared_before - declared_now
        columns = handover_columns(self.owner.published.population.schema)
        if not leaving.issuperset(columns.values()):
            columns = {}
        copies = bool(self.values)
        replaced: dict[str, Any] = {}
        for slot in ("population", "archive", "pareto_archive"):
            if copies:
                base = self.values[slot]
            elif slot in self.collections:
                base = self.collections[slot]
            else:
                base = getattr(self.owner.published, slot)
            staged = self.staged.get(slot)
            operations = () if staged is None else staged._operations
            copy = None
            handed_over = False
            if operations or (
                slot == "population" and len(_rows_to_hand_over(base, columns))
            ):
                copy = _copy_collection(base)
                if slot == "population":
                    handed_over = hand_over_personal_bests(copy, columns)
                self._apply_staged_operations(operations, copy, declared_now)
            schema = dict(base.schema) if copy is None else copy.schema
            add, drop = self._merge_declarations(
                attributes,
                first,
                base,
                schema,
                leaving,
                frozenset() if staged is None else _added_names(staged),
            )
            if add or drop:
                if copy is None:
                    copy = _copy_collection(base)
                for attribute in add:
                    self.commit._user_call(
                        first[attribute.name],
                        lambda attribute=attribute, copy=copy: copy.add_columns(
                            [attribute]
                        ),
                    )
                if drop:
                    copy.drop_columns(drop)
            if copy is not None:
                base_schema = base.schema
                dropped = any(
                    kind is not _ADD and any(name in base_schema for name in payload)
                    for kind, payload, _position in operations
                )
                if (
                    not dropped
                    and not handed_over
                    and set(copy.schema) == set(base_schema)
                ):
                    copy = None
            if copy is not None:
                replaced[slot] = copy
            elif not copies and slot in self.collections:
                replaced[slot] = base
        if copies:
            for slot in ("population", "archive", "pareto_archive"):
                replaced.setdefault(slot, self.values[slot])
        self.collections = replaced
        self._migrate_named_archives(attributes, first, leaving)

    def _align_named_archive(
        self,
        base: Any,
        attributes: list[Any],
        first: dict[str, Position],
        leaving: set[str],
        protected_extra: frozenset[str] = frozenset(),
    ) -> Any:
        """Return ``base`` with the optimization's new declared columns."""
        from saealib.execution._step_execution import _copy_collection

        schema = dict(base.schema)
        protected = base._reserved_columns() | {"x"} | set(protected_extra)
        add: list[Any] = []
        for attribute in attributes:
            name = attribute.name
            existing = schema.get(name)
            declared_at = first.get(name)
            if existing is not None and declared_at is not None:
                same = self.commit._user_call(
                    declared_at,
                    lambda existing=existing, attribute=attribute: (
                        _same_column_spec(existing, attribute)
                    ),
                )
                if not same:
                    error = _config_error(
                        declared_at,
                        f"the declaration of {name!r} conflicts with the archive "
                        f"column: {existing} vs {attribute}",
                        _DECLARATION,
                    )
                    raise _RejectionError(declared_at, error)
            elif name not in protected and existing is None:
                add.append(attribute)
        drop = [name for name in sorted(leaving - protected) if name in schema]
        if not add and not drop:
            return base
        copy = _copy_collection(base)
        for attribute in add:
            self.commit._user_call(
                first[attribute.name],
                lambda attribute=attribute, copy=copy: copy.add_columns([attribute]),
            )
        if drop:
            copy.drop_columns(drop)
        return copy

    def _migrate_named_archives(
        self,
        attributes: list[Any],
        first: dict[str, Position],
        leaving: set[str],
    ) -> None:
        """Align evaluations and method archives with the new tree."""
        from saealib.execution._step_execution import (
            _EVALUATION_COLUMNS,
            _empty_archive_like,
        )

        published = self.owner.published
        evaluations = self.values.get("evaluations", published.evaluations)
        if evaluations is not None:
            self.other_collections["evaluations"] = self._align_named_archive(
                evaluations,
                attributes,
                first,
                leaving,
                frozenset(_EVALUATION_COLUMNS),
            )
        archives = {
            name: self._align_named_archive(archive, attributes, first, leaving)
            for name, archive in published.method_archives.items()
        }
        template = self.collections.get("archive")
        if template is None:
            template = self.values.get("archive", published.archive)
        for name in self.archive_names:
            if name in archives:
                continue
            empty = _empty_archive_like(template)
            empty._clear_aliases()
            archives[name] = empty
        self.other_collections["method_archives"] = archives
        self.other_collections["method_archive_names"] = self.archive_names

    def _apply_staged_operations(
        self, operations: Any, copy: Any, declared_now: frozenset[str]
    ) -> None:
        for kind, payload, position in operations:
            where = position or Position.root()
            try:
                if kind is _ADD:
                    copy.add_columns(payload)
                    continue
                declared = [name for name in payload if name in declared_now]
                if declared:
                    raise ConfigurationError(
                        "the transition dropped column(s) the new tree "
                        f"declares: {', '.join(repr(name) for name in declared)}"
                    )
                copy.drop_columns(payload)
            except (ValidationError, ConfigurationError) as cause:
                error = _config_error(where, str(cause), _DECLARATION)
                raise _RejectionError(where, error) from cause

    def _merge_declarations(
        self,
        attributes: list[Any],
        first: dict[str, Position],
        base: Any,
        schema: dict[str, Any],
        leaving: set[str],
        staged_added: frozenset[str],
    ) -> tuple[list[Any], list[str]]:
        protected = base._reserved_columns() | {"x"}
        add: list[Any] = []
        for attribute in attributes:
            name = attribute.name
            declared_at = first.get(name)
            existing = schema.get(name)
            if existing is not None and declared_at is not None:
                same = self.commit._user_call(
                    declared_at,
                    lambda existing=existing, attribute=attribute: (
                        _same_column_spec(existing, attribute)
                    ),
                )
                if not same:
                    message = (
                        f"the declaration of {name!r} conflicts with the "
                        f"published column: {existing} vs {attribute}"
                    )
                    error = _config_error(declared_at, message, _DECLARATION)
                    raise _RejectionError(declared_at, error)
            elif name not in protected:
                add.append(attribute)
        drop = [
            name
            for name in sorted(leaving - protected)
            if name in schema and name not in staged_added
        ]
        return add, drop

    def _read_facts(self) -> None:
        from saealib.execution._step_execution import (
            _mode_facts,
            _refill_planner_conflict,
        )

        runtime = self.runtime
        root = self.owner.root
        completion, refill, failure = _mode_facts(
            root,
            self.max_pending,
            runtime.failed_trial_results,
            self.commit._user_call,
            position=self.position,
        )
        if failure is not None:
            raise _RejectionError(
                self.position,
                failure,
                diagnostics=(_diagnostic(self.position, str(failure), _FACTS),),
            )
        self.completion = completion
        read_refill = refill if self.owner._owns_run else self.owner.refill
        max_pending = self.max_pending
        new_driving = bool(read_refill) and max_pending is not None
        old_driving = bool(self.owner.refill) and max_pending is not None
        if new_driving and not old_driving:
            conflict = self.commit._user_call(
                self.position, lambda: _refill_planner_conflict(root)
            )
            if conflict:
                message = (
                    "the run becomes refilling while its root holds a promotion_planner"
                )
                error = _config_error(self.position, message, _FACTS)
                raise _RejectionError(self.position, error)
        if completion is self.owner.completion:
            changed = False
        else:
            changed = self.commit._user_call(
                self.position,
                lambda: bool(completion != self.owner.completion),
            )
        if read_refill is self.owner.refill:
            refill_changed = False
        else:
            refill_changed = self.commit._user_call(
                self.position, lambda: bool(read_refill != self.owner.refill)
            )
        self.refilling = read_refill
        self.facts_changed = bool(changed or refill_changed)
        if self.facts_changed and self.in_flight:
            message = "completion or refill changes while work is in flight"
            error = _config_error(self.position, message, _FACTS)
            raise _RejectionError(self.position, error)

    def _begin_staged(self) -> None:
        if self.staged:
            return
        self.staged = {
            slot: StagedColumns(getattr(self.owner.published, slot))
            for slot in ("population", "archive", "pareto_archive")
        }

    def run_transition(self, record: Any) -> None:
        self._begin_staged()
        _stage_at(self.staged, record.position)
        component = self.commit.applied_tree.get(record.position)
        incoming = self.commit.incoming[record.key()]
        context = TransitionContext(
            observation=self.observation,
            problem=self.problem,
            position=record.position,
            outgoing=self.commit.outgoing.get(record.key(), MISSING),
            incoming=incoming,
            rng=(
                self.commit.generators.get(record.position)
                if component is incoming
                else None
            ),
            population=self.staged["population"],
            archive=self.staged["archive"],
            pareto_archive=self.staged["pareto_archive"],
        )
        transition = record.transition

        def start() -> Any:
            steps = transition.apply(context)
            return iter(()) if steps is None else iter(steps)

        iterator = self.commit._user_call(
            record.position,
            start,
            starts_value=(
                not self.commit.after
                and not self.commit.values_applied
                and not self.commit._changed_aggregators
            ),
        )
        self.generator = iterator
        self.generator_position = record.position
        sender = getattr(iterator, "send", None)
        outcome: EvaluatedRows | None = None
        while True:

            def advance() -> Any:
                try:
                    return sender(outcome) if sender is not None else next(iterator)
                except StopIteration:
                    return _END

            value = self.commit._user_call(record.position, advance)
            if value is _END:
                break
            if not isinstance(value, EvaluateRows):
                error = ConfigurationError(
                    f"Transition {_component_name(transition)} yielded {value!r}; a "
                    "transition may yield only an EvaluateRows"
                )
                raise _RejectionError(record.position, error) from error
            if self.commit._changed_aggregators:
                error = _config_error(
                    record.position,
                    "a violation aggregator change and a transition requesting "
                    "evaluations cannot be in the same commit point; make the two "
                    "changes in different steps",
                    "aggregator_change_with_evaluation",
                )
                raise _RejectionError(record.position, error) from error
            self.commit.after = True
            try:
                outcome = _evaluate_request(
                    self.owner,
                    record.position,
                    value,
                    self.values,
                    self.tickets,
                )
            except ValidationError as error:
                raise _RejectionError(record.position, error) from error
        self.generator = None

    def publish_normal(self) -> None:
        owner = self.owner
        published = owner.published
        published_before = published
        changed_others: dict[str, Any] = {}
        for key, value in self.other_collections.items():
            previous = getattr(published_before, key, None)
            if key == "method_archives":
                previous_archives = previous if isinstance(previous, dict) else {}
                if set(value) != set(previous_archives) or any(
                    value[name] is not previous_archives[name] for name in value
                ):
                    changed_others[key] = value
            elif key == "method_archive_names":
                if tuple(value) != tuple(previous or ()):
                    changed_others[key] = value
            elif value is not previous:
                changed_others[key] = value
        other_changed = bool(changed_others)
        if self.collections or other_changed:
            updates = {**self.collections, **changed_others}
            published = replace(published, **updates)
        owner._published = published
        owner._declared_names = self.declared
        owner.completion = self.completion
        owner.refill = self.refilling
        charged = self.tables.ledger.charged_for(self.problem) > self.charged_before
        if (
            self.tree_changed
            or self.collections
            or other_changed
            or self.facts_changed
            or charged
        ):
            fe = None
            if self.owner._owns_run:
                fe = (
                    self.tables.ledger.charged_for(self.problem)
                    if charged
                    else self.observation.fe
                )
            owner._observation = owner._observation_for(
                step=self.observation.step,
                gen=self.observation.gen,
                decision_count=self.observation.decision_count,
                population=published.population,
                archive=published.archive,
                pareto_archive=published.pareto_archive,
                attempted=not self.owner._owns_run,
                fe=fe,
            )
            self.observation = owner._observation

    def publish_values(self) -> None:
        owner = self.owner
        if self.values:
            updates = {
                slot: self.values[slot]
                for slot in (
                    "population",
                    "archive",
                    "pareto_archive",
                    "evaluations",
                )
                if slot in self.values
            }
            owner._published = replace(owner.published, **updates)
        published = owner.published
        owner._observation = owner._observation_for(
            step=self.observation.step,
            gen=self.observation.gen,
            decision_count=self.observation.decision_count,
            population=published.population,
            archive=published.archive,
            pareto_archive=published.pareto_archive,
            attempted=not self.owner._owns_run,
        )
        self.observation = owner._observation
        self.record_history()

    def record_history(self) -> None:
        history = self.owner.history
        if history is None:
            return
        arrivals = [arrival for ticket in self.tickets for arrival in ticket.arrivals]
        if arrivals:
            record_commit_point(history, self.owner.observation, arrivals)

    def release_tickets(self) -> None:
        ledger = self.tables.ledger
        failure: BaseException | None = None
        for ticket in self.tickets:
            if ticket.complete:
                continue
            try:
                ledger.cancel(ticket)
            except BaseException as error:
                if failure is None:
                    failure = error
        if failure is not None:
            raise failure


class _CommitPoint:
    """One run of the commit point over the records of one step."""

    def __init__(self, optimization: Any) -> None:
        self.optimization = optimization
        self.runtime = optimization._run
        self.tables = optimization.tables
        self.after = False
        self.values_applied = False
        self.user_called = False
        self.taken: list[_Record] = []
        self.places: list[_Record] = []
        self.value_groups: dict[int, list[Any]] = {}
        self.priors: dict[tuple[Any, ...], Any] = {}
        self.undo: list[tuple[Any, Any, Any]] = []
        self.events: list[tuple[_Record, Any, Any]] = []
        self.applied_tree: Any = None
        self.entering: list[Position] = []
        self.leaving: list[Any] = []
        self.seeds: dict[Position, Any] = {}
        self.in_flight = False
        self.keep: Any = None
        self.finished: list[list[Any]] = []
        self.current: list[Any] | None = None
        self.controller_source: str | None = None
        self.outgoing: dict[tuple[Any, ...], Any] = {}
        self.incoming: dict[tuple[Any, ...], Any] = {}
        self.refusals: list[_RejectionError] = []
        self._copies: list[tuple[Any, Any, Any]] = []
        self._copy_memo: dict[int, Any] | None = None
        self.numbers: dict[Any, int] = {}
        self.generators: dict[Any, Any] = {}
        self.hold: Any = None
        self.position_problems: dict[Position, Any] = {}
        self._applied_owners: dict[Position, Position] = {}
        self._temporary_bindings: list[Any] = []
        self._changed_aggregators: dict[Position, Position] = {}
        self._changed_parts: dict[Position, set[Position]] = {}
        self._applied_parts: dict[Position, _OptimizationPart] = {}
        self._random_states: list[tuple[np.random.Generator, Any]] = []
        self._orphaned_writes: list[str] = []
        self.new_orphaned: set[tuple[Position, str]] = set()
        self.restored_orphans: set[tuple[Position, str]] = set()
        root_prepared = _PreparedOptimization(
            self,
            optimization,
            max_pending=self.tables.ledger.max_pending,
            in_flight=False,
        )
        self.prepared: dict[Position, _PreparedOptimization] = {
            optimization.position: root_prepared
        }

    # ---------------------------------------------------------------- driving

    def run(self) -> None:
        """Run the commit point, or end it when it holds nothing to apply."""
        runtime = self.runtime
        try:
            runtime._commit = self
            try:
                self._consult()
                if not self._collect():
                    return
                self._keep_random_states(self._run_components())
                self._apply_structure()
                self._check_structure()
                self.position_problems = position_problems(
                    self.applied_tree, self.optimization.problem
                )
                self._check_entering()
                configured = self._prepare_entering()
                if configured:
                    self._create_prepared_optimizations()
                    self.numbers, self.generators = (
                        self.tables.streams._prepare_entering(self.entering, self.seeds)
                    )
                    self._apply_values()
                    self.after = False
                    self._check_final_values()
                    self._prepare_aggregator_changes()
                    self.after = self.values_applied
                    self._run_transitions()
                else:
                    if not self._row_work():
                        self._emit_orphaned_write_warnings()
                        return
                    self.applied_tree = self.tables.tree
                    root_prepared = self.prepared[self.optimization.position]
                    root_prepared.declared = self.optimization._declared_names
                    root_prepared.completion = self.optimization.completion
                    root_prepared.refilling = self.optimization.refill
                self._evaluate_rows()
                if configured:
                    self._declare_facts()
            except BaseException as error:
                self._abort(error)
                return
            version = False
            publishing = False
            collecting = gc.isenabled()
            try:
                try:
                    if collecting:
                        gc.disable()
                    self._final_placement()
                    with runtime._defer_sigint():
                        try:
                            publishing = True
                            version = self._publish()
                        except BaseException as error:
                            runtime._record_fatal(error)
                            raise
                        finally:
                            if collecting:
                                gc.enable()
                                collecting = False
                            runtime._commit = None
                        runtime._deliver_after_publication(
                            self._published_events(version)
                        )
                        self._emit_orphaned_write_warnings()
                except BaseException as error:
                    if publishing:
                        raise
                    self._abort(error)
                    return
            finally:
                if collecting:
                    gc.enable()
        finally:
            runtime._commit = None

    # ----------------------------------------------------------- consultation

    def _consult(self) -> None:
        """Call every controller once and collect the commands it returns."""
        runtime = self.runtime
        if not runtime._controllers_due():
            return
        runtime._controller_step = self.optimization.step_index
        notices: list[str] = []
        try:
            for index, controller in enumerate(list(runtime._controllers)):
                runtime._check_close()
                self.controller_source = (
                    f"controller {index} ({_component_name(controller)})"
                )
                self.current = []
                self.refusals = []
                from saealib.controller import _drawing

                stream = self.tables.streams.stream(Position.root().child_index(index))
                with _drawing(stream):
                    self._take_commands(
                        controller.decide(self.optimization.observation)
                    )
                if self.refusals:
                    notices.append(self._refuse_controller_commands())
                else:
                    self.finished.append(self.current)
        finally:
            self.current = None
            self.controller_source = None
        for operations in self.finished:
            runtime._records.apply(operations)
        for notice in notices:
            warnings.warn(notice, RuntimeWarning, stacklevel=2)

    def _take_commands(self, returned: Any) -> None:
        """Accept the commands one controller returned.

        After a refusal only a sequence is read on, for the other reasons, because
        taking the next item of an iterator runs the controller again.
        """
        self.runtime._check_close()
        if returned is None:
            return
        source = self.controller_source
        refusal = ValidationError(
            f"{source} returned {_component_name(returned)}, which is not an iterable "
            "of commands"
        )
        if _protocol_entry(type(returned), "__iter__") is MISSING:
            getitem = _protocol_entry(type(returned), "__getitem__")
            if getitem is not MISSING and not _is_callable_entry(getitem):
                raise refusal
        read_on = isinstance(returned, Sequence)
        if self.refusals and not read_on:
            _close_iterator(returned)
            return
        try:
            iterator = iter(returned)
        except TypeError as error:
            if not _has_iter_protocol(returned):
                raise refusal from error
            raise
        try:
            self.runtime._check_close()
            while read_on or not self.refusals:
                command = next(iterator, _END)
                self.runtime._check_close()
                if command is _END:
                    return
                if isinstance(command, (SetParameter, ReplaceComponent)):
                    self._accept_controller_command(command)
                elif not self.refusals:
                    raise ValidationError(
                        f"{source} returned {_component_name(command)}, which is "
                        "not a SetParameter or ReplaceComponent"
                    )
        except BaseException:
            with contextlib.suppress(Exception):
                _close_iterator(iterator)
            raise
        _close_iterator(iterator)

    def _accept_controller_command(
        self, command: SetParameter | ReplaceComponent
    ) -> None:
        """Accept one command from the consulted controller, or keep its refusal.

        The commands of one controller are taken together, so a refusal is held
        until the controller's other commands are known.
        """
        source = self.controller_source
        assert source is not None and self.current is not None
        position = command.parsed
        refused = _Record(
            _REFUSED_COMMAND,
            position,
            command.value if isinstance(command, SetParameter) else command.component,
            name=command.name if isinstance(command, SetParameter) else None,
            source=source,
            command=command,
        )
        if any(
            isinstance(operation, _Record)
            and operation.kind is _REFUSED_COMMAND
            and operation.name is None
            and _in_subtree(position, operation.position)
            for operation in self.current
        ):
            self.current.append(refused)
            return
        try:
            record = _accept_command(self.runtime, command, source, self.earlier)
        except ConfigurationError as error:
            if (
                isinstance(command, SetParameter)
                and (position, command.name) in self.runtime._orphaned_write_targets
            ):
                self.add_operation(
                    _Record(
                        _VALUE,
                        position,
                        command.value,
                        component=self.tables.tree.get(position),
                        name=command.name,
                        source=source,
                        command=command,
                        orphaned=True,
                    )
                )
                return
            path = getattr(next(iter(error.diagnostics), None), "path", None)
            self.refusals.append(
                _RejectionError(
                    path if type(path) is Position else position, error, source=source
                )
            )
            self.current.append(refused)
            return
        self.add_operation(record)

    def _refuse_controller_commands(self) -> str:
        """Drop the commands of the consulted controller, or refuse the step.

        The refusal of a step takes every change that is due with it.
        """
        runtime = self.runtime
        refusals, self.refusals = self.refusals, []
        operations, self.current = self.current, None
        if runtime.on_rejection != "stop":
            return (
                f"{self.controller_source}: {type(refusals[0].cause).__name__} "
                "refused a command; its commands are dropped"
                f"{self._reasons(refusals)}"
            )
        for accepted in self.finished:
            runtime._records.apply(accepted)
        self.finished = []
        self.taken = self._due_records()
        asked = {record.key(): record for record in self.taken}
        _apply_operations(asked, operations or [])
        self._consume()
        self.taken = list(asked.values())
        _raise_refusals(refusals)
        raise AssertionError("a refused controller has a reason")

    def add_operation(self, operation: _Record | tuple[Any, ...]) -> None:
        """Take one command or cancellation from the consulted controller."""
        assert self.current is not None
        self.current.append(operation)

    def _effective(self) -> dict[tuple[Any, ...], _Record]:
        """Return the records the store and the operation lists leave in effect."""
        records = {record.key(): record for record in self.runtime._records.take()}
        for group in self.finished:
            _apply_operations(records, group)
        if self.current is not None:
            _apply_operations(records, self.current)
        return records

    def lookup(self, key: tuple[Any, ...]) -> _Record | None:
        """Return the last operation of one key, or the stored record."""
        groups: list[list[Any]] = []
        if self.current is not None:
            groups.append(self.current)
        groups.extend(reversed(self.finished))
        for group in groups:
            for operation in reversed(group):
                if isinstance(operation, _Record):
                    if operation.key() == key:
                        return operation
                elif operation == key:
                    return None
        return self.runtime._records.get(key)

    def earlier(self) -> list[Position]:
        """Return the accepted place positions earlier than the next command."""
        return [
            record.position
            for record in self._effective().values()
            if record.kind is _PLACE
        ]

    # -------------------------------------------------------------- collection

    def _due_records(self) -> list[_Record]:
        """Return the held records that do not wait for an evaluation in flight."""
        memory = self.optimization._memory.get(self.optimization.step_index)
        self.in_flight = self.optimization._outstanding(None) or bool(
            memory is not None and memory.proposed
        )
        self.prepared[self.optimization.position].in_flight = self.in_flight
        return [
            record
            for record in self.runtime._records.take()
            if not (self.in_flight and _waits_for_evaluations(record))
        ]

    def _collect(self) -> bool:
        """Take the store, decide whether structure waits, and elide no-ops."""
        self.taken = self._due_records()
        for record in self.taken:
            if record.kind is _VALUE:
                name = _record_name(record)
                component = record.component
                prior = MISSING if component is None else _raw_value(component, name)
                self.priors[record.key()] = prior
                group_key: Any = (
                    ("orphan", record.position, name)
                    if record.orphaned
                    else id(component)
                )
                group: list[Any] | None = self.value_groups.get(group_key)
                if group is None:
                    group = [component, [], []]
                    self.value_groups[group_key] = group
                group[1].append(record)
                if not _unchanged(record.value, prior) or (
                    component is not None
                    and (
                        getattr(
                            component,
                            "_always_apply_parameter_writes",
                            False,
                        )
                        is True
                        or getattr(
                            component,
                            "_framework_default_comparator",
                            False,
                        )
                        is True
                    )
                ):
                    group[2].append(record)
        self.places = [r for r in self.taken if r.kind is _PLACE]
        if self.places:
            return True
        if any(group[2] for group in self.value_groups.values()):
            return True
        if self._row_work():
            return True
        self._consume()
        return False

    # --------------------------------------------------------------- structure

    def _apply_structure(self) -> None:
        """Write every place record in delivery order, recording its undo."""
        root = self.tables.tree.root
        for record in self.places:
            if record.transition is None:
                continue
            _failure, place = _walk(root, record.position)
            self.outgoing[record.key()] = MISSING if place is None else place[4]
        refusals: list[_RejectionError] = []
        refused: list[Position] = []
        for record in self.taken:
            try:
                _refuse_late_initializer(self.runtime, record.position)
            except ConfigurationError as error:
                refused.append(record.position)
                refusals.append(
                    _RejectionError(
                        record.position,
                        error,
                        source=record.source,
                    )
                )
        for record in self.places:
            if any(_in_subtree(record.position, position) for position in refused):
                continue
            try:
                self._apply_place(root, record)
            except _RejectionError as error:
                error.source = record.source
                refused.append(record.position)
                refusals.append(error)
        _raise_refusals(refusals)

    def _apply_place(self, root: Any, record: _Record) -> None:
        """Write one place record, recording its undo."""
        position = record.position
        _failure, place = _walk(root, position)
        if place is None:
            _reject(
                position, f"{position} is not a place of the current tree", _PLACEMENT
            )
        owner, instance, name, old, current, tail = place
        if _bound_elsewhere(self.tables.store, owner):
            _reject(
                position,
                f"{position} is held by a component of another run",
                _PLACEMENT,
            )
        incoming = (
            record.value if record.arguments else self._own(record.value, position)
        )
        self.incoming[record.key()] = incoming
        if current is incoming:
            return
        _check_place_roles(owner, name, current, incoming, position)
        self.undo.append((instance, name, old))
        self.events.append((record, current, incoming))
        instance[name] = _rebuild(old, tail, incoming)

    def _own(self, value: Any, position: Position) -> Any:
        """Return ``value`` with every component copied for this run.

        One memo serves the whole commit point, so an object asked for at two
        places stays one object.  A component this run places or placed before
        stands for itself, and one it copied before stands for that copy.
        """
        if value is None:
            return None
        from saealib.execution.runtime import _pin_problem

        memo = self._copy_memo
        if memo is None:
            memo = {id(component): component for component in self._run_components()}
            evaluator = self.runtime.evaluator
            memo[id(evaluator)] = evaluator
            for problem in position_problems(
                self.tables.tree, self.optimization.problem
            ).values():
                _pin_problem(memo, problem)
            self._copy_memo = memo
        return self._own_value(value, position, memo)

    def _own_value(self, value: Any, position: Position, memo: dict[int, Any]) -> Any:
        """Return one place value with its components and containers copied."""
        if id(value) in memo:
            return memo[id(value)]
        value_type = type(value)
        if _is_component(value):
            return self._own_component(value, position, memo)
        if value_type is list:
            items: list[Any] = []
            memo[id(value)] = items
            items.extend(self._own_value(item, position, memo) for item in value)
            return items
        if value_type is dict:
            # Copying a dictionary whole calls no method of its keys.
            entries = dict(value)
            memo[id(value)] = entries
            for name, item in value.items():
                if type(name) is str or type(name) is int:
                    entries[name] = self._own_value(item, position, memo)
            return entries
        if value_type is tuple:
            return tuple(self._own_value(item, position, memo) for item in value)
        return self._copied(value, position, memo)

    def _own_component(
        self, component: Any, position: Position, memo: dict[int, Any]
    ) -> Any:
        """Return the run's copy of one component, and enter it in ``memo``.

        A run copies each part a caller hands in once.  A part that was edited
        after its copy was made is refused, because the copy has its own state.
        """
        from saealib.execution.runtime import _pin_reachable_problems

        copies = self.runtime._replacement_copies
        tree = _tree_at(component, position)
        handed = [
            (inside, part)
            for inside, part in tree.items()
            if memo.get(id(part)) is not part
        ]
        held: dict[int, Any] = {}
        known: dict[int, Any] = {}
        edited: list[Diagnostic] = []
        for inside, part in handed:
            if id(part) in memo:
                continue
            placed = Position(*position.parts, *inside.parts)
            if _binding_of(part) is not None:
                _reject(
                    placed,
                    f"{placed} enters the tree with a component another run binds",
                    _PLACEMENT,
                )
            earlier = copies.get(id(part))
            if earlier is None or earlier.original() is not part:
                held[id(part)] = _held_arguments(part, inside, tree)
                continue
            held[id(part)] = _held_arguments(part, inside, tree, earlier.arguments[2])
            known[id(part)] = earlier.copied
            if earlier.arguments[0] != held[id(part)][0]:
                message = (
                    f"{_component_name(part)} was edited after the run copied it; "
                    "write the value with SetParameter, or hand in a new object"
                )
                edited.append(_diagnostic(placed, message, _UNSUITABLE))
        if edited:
            error = ConfigurationError(
                edited[0].message, code=_UNSUITABLE, diagnostics=tuple(edited)
            )
            raise _RejectionError(position, error)
        memo.update(known)
        if id(component) in memo:
            return memo[id(component)]
        fresh = [(inside, part) for inside, part in handed if id(part) not in memo]
        self._keep_random_states(tree.values())
        _pin_reachable_problems(memo, component)
        copied = self._copied(component, position, memo)
        for inside, part in fresh:
            made = copied if part is component else memo.get(id(part))
            if (part is component or made is not None) and not _is_component(made):
                _reject(
                    Position(*position.parts, *inside.parts),
                    f"{_component_name(part)} cannot be copied for the run: its copy "
                    f"is a {_component_name(made)}, not a component",
                    _UNSUITABLE,
                )
        placed_parts = _tree_at(copied, position)
        passed = {id(part) for _inside, part in handed}
        for inside, part in placed_parts.items():
            if id(part) in passed:
                _reject(
                    Position(*position.parts, *inside.parts),
                    f"{_component_name(component)} cannot be copied for the run: its "
                    f"copy holds a {_component_name(part)} that was passed in",
                    _UNSUITABLE,
                )
        memo[id(component)] = copied
        # A later request of this commit point can hold a part placed here.
        memo.setdefault(id(memo), []).extend(placed_parts.values())
        memo.update((id(part), part) for part in placed_parts.values())
        reached = {id(part) for part in placed_parts.values()}
        for inside, part in fresh:
            own = memo.get(id(part))
            if own is None or id(own) not in reached:
                own = placed_parts.get(inside, own)
            if own is not None:
                memo[id(part)] = own
                self._copies.append((part, own, held[id(part)]))
        return copied

    def _copied(self, value: Any, position: Position, memo: dict[int, Any]) -> Any:
        """Return a copy of ``value``, refusing one that cannot be copied."""
        from saealib.execution.runtime import _deepcopy_preserving_readonly

        try:
            return self._user_call(
                position, lambda: _deepcopy_preserving_readonly(value, memo)
            )
        except _RejectionError as error:
            if isinstance(error.cause, ConfigurationError):
                raise
            refusal = _config_error(
                position,
                f"{_component_name(value)} cannot be copied for the run: "
                f"{type(error.cause).__name__}: {error.cause}",
                _UNSUITABLE,
            )
            raise _RejectionError(position, refusal) from error.cause

    def _keep_copies(self) -> None:
        """Remember the copies this commit point made and the components it removed.

        An entry goes away with the component it stands for, because nobody can
        ask for that component again.
        """
        copies = self.runtime._replacement_copies
        for original, copied, arguments in self._copies:
            copies[id(original)] = _KnownCopy(
                _entry_reference(original, copies), copied, arguments
            )
        self.runtime._keep_original_optimizations()
        own = self.runtime._own_components
        for component in (
            *self.leaving,
            *(copied for _original, copied, _arguments in self._copies),
        ):
            if component is not None:
                own[id(component)] = _entry_reference(component, own)

    def _check_structure(self) -> None:
        """Build the new tree once and check moves, owners, and value targets."""
        try:
            new = build_tree(self.tables.tree.root)
        except ConfigurationError as error:
            self._raise_all(error, self.optimization.position)
            raise
        self.applied_tree = new
        refusals: list[_RejectionError] = []
        published = self.tables.tree
        before = {id(component): position for position, component in published.items()}
        after = {id(component): position for position, component in new.items()}
        for component_id, position in after.items():
            previous = before.get(component_id)
            if previous is not None and previous != position:
                refusals.append(
                    self._refusal_at(
                        position,
                        f"{position} moves a component of the published tree",
                    )
                )
        self._compare_with_published(new)
        for position in sorted(self.entering):
            component = new[position]
            if _binding_of(component) is not None:
                refusals.append(
                    self._refusal_at(
                        position,
                        f"{position} enters the tree with a component another run "
                        "binds",
                    )
                )
        from saealib.comparator._comparator import _FRAMEWORK_DEFAULT_MARK

        cleared: set[int] = set()
        for position in sorted(self.entering):
            component = new[position]
            if id(component) in cleared:
                continue
            data, _ = _instance_dictionary(component)
            if data is None or data.get(_FRAMEWORK_DEFAULT_MARK) is not True:
                continue
            cleared.add(id(component))
            self.undo.append((data, _FRAMEWORK_DEFAULT_MARK, True))
            data[_FRAMEWORK_DEFAULT_MARK] = False
        entering = {id(new[position]) for position in self.entering}

        def record(component: Any) -> None:
            data = component.__dict__
            for name in (
                "comparator",
                "_default_component_provenance",
                "_required_children",
            ):
                self.undo.append((data, name, data.get(name, MISSING)))

        if _prepare_child_comparators(
            new, self.optimization.problem, entering=entering, before=record
        ):
            new = build_tree(self.tables.tree.root)
            self.applied_tree = new
            self._compare_with_published(new)
        self._applied_parts = _optimization_parts(self.applied_tree)
        self._record_replacement_orphans()
        refusals.extend(self._pymoo_rule_refusals())
        refusals.extend(self._resolve_value_targets(self.applied_tree))
        _raise_refusals(refusals)

    def _record_replacement_orphans(self) -> None:
        """Remember parameters whose declaring component a replacement removed."""
        from saealib.component.parameters import settable_parameters

        if not self.places:
            return
        old_tree = self.tables.tree
        for record in self.places:
            prefix = record.position.parts

            def under(position: Position) -> bool:
                parts = position.parts
                return len(parts) >= len(prefix) and parts[: len(prefix)] == prefix

            positions = {pos for pos in old_tree if under(pos)} | {
                pos for pos in self.applied_tree if under(pos)
            }
            for position in positions:
                old_component = old_tree.get(position)
                new_component = self.applied_tree.get(position)
                if new_component is old_component:
                    continue
                old_names = (
                    set(settable_parameters(type(old_component)))
                    if old_component is not None
                    else set()
                )
                new_names = (
                    set(settable_parameters(type(new_component)))
                    if new_component is not None
                    else set()
                )
                for name in old_names - new_names:
                    self.new_orphaned.add((position, name))
                for name in new_names:
                    self.restored_orphans.add((position, name))

    def _replacement_covers(self, position: Position) -> bool:
        """Return whether a place change of this commit point covers ``position``."""
        return any(_in_subtree(position, record.position) for record in self.places)

    def _emit_orphaned_write_warnings(self) -> None:
        """Warn for every write that lost its declaring component."""
        notices, self._orphaned_writes = self._orphaned_writes, []
        for notice in notices:
            warnings.warn(notice, RuntimeWarning, stacklevel=2)

    def _skip_orphaned_write(
        self, position: Position, name: str, component: Any
    ) -> None:
        """Queue a warning that one write lost its declaring component."""
        target = (
            "no component"
            if component is None
            else f"{_component_name(component)}, which does not declare it"
        )
        self._orphaned_writes.append(
            f"{position}: skipped write of {name!r}: a replacement left {target}"
        )

    def _resolve_value_targets(self, tree: Any) -> list[_RejectionError]:
        """Resolve value records against the components the new tree places.

        A value record names a position; after this commit point applies its
        structure, that position holds the component the write targets.  A
        replaced component takes the write when it declares the parameter; a
        missing position or a component that does not declare it is returned as
        a refusal.
        """
        refusals: list[_RejectionError] = []
        resolved: dict[int, list[Any]] = {}
        priors: dict[tuple[Any, ...], Any] = {}
        for group in self.value_groups.values():
            old_component, records, _effective = group
            if not records:
                continue
            position = records[0].position
            component = tree.get(position)
            accepted: list[Any] = []
            if component is None:
                for record in records:
                    if record.orphaned or self._replacement_covers(position):
                        self._skip_orphaned_write(
                            position, _record_name(record), component
                        )
                    else:
                        refusals.append(
                            self._refusal_at(
                                record.position,
                                f"{record.position} no longer places "
                                f"{_component_name(old_component)}, which the change "
                                "targets",
                            )
                        )
                continue
            if (
                component is old_component
                and _stored_binding(self.tables.store, old_component) is None
            ):
                for record in records:
                    if record.orphaned or self._replacement_covers(position):
                        self._skip_orphaned_write(
                            position, _record_name(record), component
                        )
                    else:
                        refusals.append(
                            self._refusal_at(
                                record.position,
                                f"{record.position} no longer places "
                                f"{_component_name(old_component)}, which the change "
                                "targets",
                            )
                        )
                continue
            for record in records:
                name = _record_name(record)
                if component is not old_component:
                    try:
                        _check_declared_parameter(component, position, name)
                    except ConfigurationError as error:
                        if record.orphaned or self._replacement_covers(position):
                            self._skip_orphaned_write(position, name, component)
                        else:
                            refusals.append(
                                _RejectionError(position, error, source=record.source)
                            )
                        continue
                    if record.orphaned and _structural(
                        self.runtime, position, name, record.value
                    ):
                        refusals.append(
                            self._refusal_at(
                                record.position,
                                f"{_component_name(component)}.{name} holds a "
                                "component, so the change alters the component tree",
                            )
                        )
                        continue
                    accepted.append(record)
                elif record.orphaned:
                    self._skip_orphaned_write(position, name, component)
                else:
                    accepted.append(record)
            if not accepted:
                continue
            target = resolved.get(id(component))
            if target is None:
                target = [component, [], []]
                resolved[id(component)] = target
            for record in accepted:
                target[1].append(record)
                prior = _raw_value(component, _record_name(record))
                priors[record.key()] = prior
                if (
                    not _unchanged(record.value, prior)
                    or getattr(component, "_always_apply_parameter_writes", False)
                    is True
                    or getattr(component, "_framework_default_comparator", False)
                    is True
                ):
                    target[2].append(record)
        self.value_groups = resolved
        self.priors.update(priors)
        return refusals

    def _compare_with_published(self, tree: Any) -> None:
        """Record which components of *tree* enter and which published ones leave."""
        published = self.tables.tree
        before = {id(component) for component in published.values()}
        after = {id(component) for component in tree.values()}
        self.entering = [
            position
            for position, component in tree.items()
            if id(component) not in before
        ]
        self.leaving = [
            component for component in published.values() if id(component) not in after
        ]

    def _owner_tree_changed(self, owner_position: Position) -> bool:
        old_tree = self.tables.tree
        new_tree = self.applied_tree
        old_owners = self.tables.position_owners
        new_owners = self._applied_owners
        positions = {
            position
            for position in old_tree
            if old_owners.get(position) == owner_position
        } | {
            position
            for position in new_tree
            if new_owners.get(position) == owner_position
        }
        return any(
            old_tree.get(position) is not new_tree.get(position)
            for position in positions
        )

    def _create_prepared_optimizations(self) -> None:
        """Prepare every optimization that owns a changed place or component.

        An optimization that was never advanced or read has no state yet, and
        its state is read from the new tree on its first use.  A transition
        needs the state now, so it is created here and dropped on a rejection.
        """
        self._applied_owners = {
            position: root
            for root, part in self._applied_parts.items()
            for position in part.positions
        }
        with_transition = {
            self._place_owner(record.position)
            for record, _old, _new in self.events
            if record.transition is not None
        }
        changed = {self._place_owner(record.position) for record, _, _ in self.events}
        changed |= {
            self._applied_owners[self.applied_tree.position_of(component)]
            for component, _records, effective in self.value_groups.values()
            if effective
        }
        for position in sorted(changed - set(self.prepared)):
            state = self.tables.optimizations.get(position)
            if state is None and position in with_transition:
                self.undo.append((self.tables.optimizations, position, MISSING))
                state = self._user_call(
                    position,
                    lambda position=position: self.tables._optimization_for_component(
                        self.applied_tree[position]
                    ),
                )
            if state is not None:
                self.prepared[position] = _PreparedOptimization(
                    self, state, max_pending=None, in_flight=False
                )
        for prepared in self.prepared.values():
            prepared.tree_changed = self._owner_tree_changed(prepared.position)

    def _place_owner(self, position: Position) -> Position:
        """Return the innermost optimization that contains the place *position*."""
        parts = position.parts[:-1]
        while (holder := Position(*parts)) not in self._applied_owners:
            parts = parts[:-1]
        return self._applied_owners[holder]

    def _pymoo_rule_refusals(self) -> list[_RejectionError]:
        """Return the refusals of ranking changes an external engine owns."""
        from saealib.algorithm._deap_algorithm import DeapGenerateUpdate
        from saealib.algorithm._pymoo_algorithm import (
            Pymoo,
            _pymoo_rule_supported,
        )
        from saealib.comparator.constraint_rule import ConstraintRule
        from saealib.component.base import Component

        parts = self._applied_parts
        aggregator_resolution = "Leave the violation aggregator fixed for this run."
        rule_resolution = (
            "Leave the constraint rule and its parameters fixed for this run."
        )
        fixed_rule_resolution = "Leave the constraint rule fixed for this run."
        refusals: list[_RejectionError] = []

        def engine_of(owner: Position) -> str | None:
            part = parts.get(owner)
            if part is None:
                return None
            for name, algorithm in (
                ("pymoo", Pymoo),
                ("deap", DeapGenerateUpdate),
            ):
                if any(
                    isinstance(part.tree[position], algorithm)
                    for position in part.positions
                ):
                    return name
            return None

        def under_rule(position: Position, owner: Position) -> bool:
            return any(
                type(segment) is Attribute and segment.name == "constraint_rule"
                for segment in position.parts[len(owner.parts) :]
            )

        def same_change(old: Any, new: Any) -> bool:
            if old is new:
                return True
            if type(old) is type(new) and isinstance(old, Component):
                old_key = getattr(old, "_criterion_key", None)
                new_key = getattr(new, "_criterion_key", None)
                if callable(old_key) and callable(new_key):
                    try:
                        return old_key() == new_key()
                    except Exception:
                        return False
            return _unchanged(new, old)

        def refuse(
            position: Position,
            message: str,
            code: str,
            resolution: str,
            source: Any = None,
        ) -> None:
            error = _config_error(position, message, code, (resolution,))
            refusals.append(_RejectionError(position, error, source=source))

        def refuse_aggregator(position: Position, detail: str, source: Any) -> None:
            refuse(
                position,
                "a run using an external engine keeps its violation aggregation "
                f"and cannot change {detail} during a run",
                "external_engine_ranking_fixed",
                aggregator_resolution,
                source,
            )

        for component, _records, effective in self.value_groups.values():
            for record in effective:
                position = record.position
                owner = _owner_of(parts, position)
                engine = None if owner is None else engine_of(owner)
                if owner is None or engine is None:
                    continue
                if _unchanged(record.value, self.priors.get(record.key(), MISSING)):
                    continue
                if _aggregator_position(owner, position) is not None:
                    refuse_aggregator(
                        position,
                        f"{_component_name(component)}.{_record_name(record)}",
                        record.source,
                    )
                elif under_rule(position, owner) or isinstance(
                    component, ConstraintRule
                ):
                    refuse(
                        position,
                        f"cannot change {_component_name(component)}."
                        f"{_record_name(record)} while a {engine} run is active",
                        "pymoo_constraint_rule_locked",
                        rule_resolution,
                        record.source,
                    )
        for record, old_value, new_value in self.events:
            position = record.position
            owner = _owner_of(parts, position)
            engine = None if owner is None else engine_of(owner)
            if owner is None or engine is None:
                continue
            if _aggregator_position(owner, position) is not None:
                if not same_change(old_value, new_value):
                    refuse_aggregator(position, str(position), record.source)
                continue

            def rule_of(value: Any) -> Any:
                if isinstance(value, ConstraintRule):
                    return value
                return getattr(value, "constraint_rule", None)

            old_rule, new_rule = rule_of(old_value), rule_of(new_value)
            if old_rule is None and new_rule is None:
                if not under_rule(position, owner):
                    continue
            elif same_change(old_rule, new_rule):
                continue
            if (
                engine == "pymoo"
                and new_rule is not None
                and not _pymoo_rule_supported(new_rule)
            ):
                message = (
                    "algorithm.Pymoo "
                    "supports only comparator.constraint_rule.FeasibilityFirst and "
                    "comparator.constraint_rule.Penalty constraint rules, not "
                    f"{_component_name(new_rule)}"
                )
            else:
                message = (
                    "cannot change the constraint rule while an engine run is active"
                )
            refuse(
                position,
                message,
                "pymoo_constraint_rule_locked",
                fixed_rule_resolution,
                record.source,
            )
        return refusals

    def _check_entering(self) -> None:
        """Check the commit point's restrictions and restore every entry."""
        runtime = self.runtime
        refusals: list[_RejectionError] = []

        def refuse(position: Position, error: Any, diagnostic: Diagnostic) -> None:
            refusals.append(
                _RejectionError(
                    position,
                    error,
                    diagnostics=(diagnostic,),
                    source=self._source_for(diagnostic),
                )
            )

        if runtime.portable_checkpointing:
            refusal = _portable_checkpointing_refusal(self.applied_tree)
            if refusal is not None:
                position, error = refusal
                refuse(position, error, error.diagnostics[0])
        parts = self._applied_parts
        for opt_position, optimization in list(self.tables.optimizations.items()):
            part = parts.get(opt_position)
            if part is None:
                continue
            for target in dict.fromkeys(entry.target for entry in optimization._rows):
                refusal = _injected_rows_refusal(part, target)
                if refusal is None:
                    continue
                position, error = refusal
                refuse(position, error, error.diagnostics[0])
        owners = {
            position: root
            for root, part in parts.items()
            for position in part.positions
        }
        for position, optimization in list(self.tables.optimizations.items()):
            if position == Position.root():
                continue
            if (
                position not in parts
                or self.applied_tree[position] is not optimization.root
            ) and (
                optimization.step_index > 0
                or optimization._finished
                or optimization._trial is not None
            ):
                error = _config_error(
                    position,
                    f"{position} cannot be removed or replaced after it advanced",
                    _PLACEMENT,
                )
                refuse(position, error, error.diagnostics[0])
        # The check runs for every entering or changed component and every
        # component that contains it, each with the problem and size of its
        # own optimization.
        affected: set[Position] = set(self.entering)
        for record, _before, _written in self.events:
            holder = record.position
            while holder not in self.applied_tree:
                holder = Position(*holder.parts[:-1])
            affected.add(holder)
        for _component, _records, effective in self.value_groups.values():
            if effective and effective[0].position in self.applied_tree:
                affected.add(effective[0].position)
        by_part: dict[Position, set[Position]] = {}
        for position in sorted(affected):
            node: Position | None = position
            while node is not None:
                owner = owners.get(node)
                if owner is not None:
                    by_part.setdefault(owner, set()).add(node)
                node = self.applied_tree.parent_of(node)
        from saealib.component._access import declaration_problem
        from saealib.execution.preparation._components import _component_checks

        self._changed_parts = by_part
        misfit: set[Position] = set()
        for root_position in sorted(by_part):
            problem = self.position_problems[root_position]
            view = self.tables.store.problem_view(problem)
            with declaration_problem(view):
                found = self._error_refusals(
                    _component_checks(parts[root_position]), root_position
                )
            if found:
                misfit.add(root_position)
                refusals.extend(found)
        if not self._writes_values():
            refusals.extend(self._problem_refusals(misfit))
        _raise_refusals(refusals)
        for position in sorted(self.entering):
            component = self.applied_tree[position]
            restore = getattr(component, "_restore_construction_state", None)
            if callable(restore):
                self._user_call(position, restore)

    def _writes_values(self) -> bool:
        """Return whether this commit point applies a parameter value."""
        return any(group[2] for group in self.value_groups.values())

    def _problem_refusals(self, misfit: set[Position]) -> list[_RejectionError]:
        """Check the changed optimizations against their problems, once.

        A ``check_problem`` hook and the declarations it is compared with can read
        the parameters of a component, so a commit point that writes values calls
        this after they are in effect.  The parts in ``misfit`` are left out.
        """
        from saealib.component._access import declaration_problem
        from saealib.execution.preparation._components import (
            _max_fe_diagnostics,
            _problem_component_checks,
        )
        from saealib.execution.preparation._representation import (
            _check_representation,
        )

        refusals: list[_RejectionError] = []
        for root_position, positions in sorted(self._changed_parts.items()):
            if root_position in misfit:
                continue
            part = self._applied_parts[root_position]
            problem = self.position_problems[root_position]
            view = self.tables.store.problem_view(problem)
            with declaration_problem(view):
                found = self._error_refusals(
                    (
                        *_problem_component_checks(part, problem),
                        *_check_representation(part, problem),
                    ),
                    root_position,
                )
            if found:
                refusals.extend(found)
                continue
            existing = self.tables.optimizations.get(root_position)
            if (
                existing is not None
                and existing.root is not self.applied_tree[root_position]
            ):
                existing = None
            if not (_problem_decided(part) or existing is not None):
                continue
            with declaration_problem(view):
                found = self._error_refusals(
                    _max_fe_diagnostics(part, problem), root_position
                )
            if found:
                refusals.extend(found)
                continue
            enclosing = (
                ()
                if root_position == Position.root()
                else _enclosing_problems(
                    self.applied_tree, root_position, self.position_problems
                )
            )
            size: int | None = None
            if root_position == self.optimization.position:
                if self.optimization.step_index > 0:
                    size = len(self.optimization.published.population)
            elif existing is not None:
                size = len(existing.published.population)
            try:
                _check_optimization(
                    part,
                    self.tables.store.problem_view(problem),
                    enclosing,
                    positions=sorted(positions),
                    population_size=size,
                    call=self._user_call,
                    warn=True,
                )
            except ConfigurationError as error:
                refusals.extend(
                    self._error_refusals(
                        error.diagnostics
                        or (
                            _diagnostic(
                                root_position, str(error), error.code or _PLACEMENT
                            ),
                        ),
                        root_position,
                    )
                )
        return refusals

    def _check_final_values(self) -> None:
        """Check what depends on the parameters in effect after this commit point."""
        from saealib.execution.preparation._delivery import _delivery_checks
        from saealib.execution.preparation._report import _check_predictions
        from saealib.execution.preparation._requirements import _requirement_checks

        refusals = self._problem_refusals(set()) if self._writes_values() else []
        for root_position in sorted(self._changed_parts):
            part = self._applied_parts[root_position]
            for check in (
                _requirement_checks,
                _check_predictions,
                _delivery_checks,
            ):
                refusals.extend(self._error_refusals(check(part), root_position))
        _raise_refusals(refusals)

    def _error_refusals(
        self, diagnostics: Iterable[Diagnostic], fallback: Position
    ) -> list[_RejectionError]:
        """Return one refusal for every ERROR of ``diagnostics``."""
        return [
            _RejectionError(
                diagnostic.path if isinstance(diagnostic.path, Position) else fallback,
                ConfigurationError(
                    diagnostic.message,
                    code=diagnostic.code,
                    diagnostics=(diagnostic,),
                ),
                diagnostics=(diagnostic,),
                source=self._source_for(diagnostic),
            )
            for diagnostic in dict.fromkeys(diagnostics)
            if diagnostic.severity is Severity.ERROR
        ]

    def _raise_all(self, error: ConfigurationError, fallback: Position) -> None:
        """Refuse the change with every positioned error ``error`` carries."""
        positioned = [
            diagnostic
            for diagnostic in error.diagnostics
            if type(diagnostic.path) is Position
        ]
        _raise_refusals(
            self._error_refusals(
                positioned or (_first_diagnostic(error, fallback),), fallback
            )
        )

    def _refusal_at(self, position: Position, message: str) -> _RejectionError:
        """Return the refusal of one position with the source it names."""
        error = _config_error(position, message, _PLACEMENT)
        return _RejectionError(
            position,
            error,
            source=self._source_for(error.diagnostics[0]),
        )

    def _source_for(self, diagnostic: Diagnostic) -> Any:
        """Return the source of the record a diagnostic names.

        A diagnostic inside a replaced component names the innermost record
        that contains its path.
        """
        paths = [diagnostic.path, *diagnostic.related]
        matches = [
            record.source
            for record, _before, _written in self.events
            if record.position in paths
        ]
        if matches:
            return matches[0] if len(matches) == 1 else None
        path = diagnostic.path
        if type(path) is not Position:
            return None
        around = [record for record in self.taken if _in_subtree(path, record.position)]
        depth = max((len(record.position.parts) for record in around), default=0)
        sources = {
            record.source for record in around if len(record.position.parts) == depth
        }
        return sources.pop() if len(sources) == 1 else None

    # ------------------------------------------------------------------ seeds

    def _prepare_entering(self) -> bool:
        """Read the seed of every entering component, once, and normalize it."""
        for position in sorted(self.entering):
            component = self.applied_tree[position]
            self.seeds[position] = self._user_call(
                position, lambda component=component: _seed_of(component)
            )
        if not self.events and not self._writes_values():
            self._consume()
            return False
        return True

    # ----------------------------------------------------------------- values

    def _apply_values(self) -> None:
        """Apply the value records of every component with one call each.

        A ``ValidationError`` or ``ConfigurationError`` from a setter or handler
        refuses the change before publication: the attributes each target held
        before the commit point are put back through the undo of raw writes, and
        the change follows ``on_rejection``.  Other failures stay fatal.
        """
        groups = [group for group in self.value_groups.values() if group[2]]
        ordered = sorted(
            groups, key=lambda group: self.applied_tree.position_of(group[0])
        )
        snapshots: list[_ValueSnapshot] = []
        for group in ordered:
            component = group[0]
            instance, _hidden = _instance_dictionary(component)
            descriptor = _protocol_entry(type(component), "__dict__")
            if type(descriptor) is not types.GetSetDescriptorType:
                descriptor = None
            snapshots.append(
                (
                    component,
                    instance,
                    None if instance is None else dict(instance),
                    _slot_descriptor_values(component),
                    descriptor,
                )
            )
        for group in ordered:
            component, _records, effective = group
            position = self.applied_tree.position_of(component)
            values = {_record_name(record): record.value for record in effective}
            call = component.set_params
            arguments = values
            try:
                with _runtime_set_params(component):
                    self._user_call(
                        position,
                        lambda: call(**arguments),
                        starts_value=True,
                    )
            except _RejectionError as error:
                sources = {record.source for record in effective}
                if error.source is None and len(sources) == 1:
                    error.source = sources.pop()
                if not isinstance(error.cause, (ValidationError, ConfigurationError)):
                    raise
                self._record_value_undo(snapshots)
                self.after = False
                raise
        if ordered:
            from saealib.component._access import clear_access_cache

            for component in self.applied_tree.values():
                clear_access_cache(component)
            self._record_value_undo(snapshots)
            self.values_applied = True

    def _run_components(self) -> list[Any]:
        """Return the components this run places or placed before."""
        removed = [entry() for entry in self.runtime._own_components.values()]
        return [*self.tables.tree.values(), *filter(_is_component, removed)]

    def _keep_random_states(self, components: Iterable[Any]) -> None:
        """Keep the states of the streams and of the generators components hold.

        A state kept earlier wins, because a refusal writes them back in reverse.
        """
        generators = list(self.tables.streams._generators.values())
        for component in components:
            instance, _hidden = _instance_dictionary(component)
            held = [*(instance or {}).values(), *_slot_values(component).values()]
            generators.extend(
                value for value in held if isinstance(value, np.random.Generator)
            )
        self._random_states.extend(
            (generator, generator.bit_generator.state) for generator in generators
        )

    def _record_value_undo(self, snapshots: Sequence[_ValueSnapshot]) -> None:
        """Append the attribute changes of value application to the raw undo."""
        for component, instance, before, before_slots, descriptor in snapshots:
            if instance is not None and before is not None:
                for name, old in before.items():
                    if name not in instance or instance[name] is not old:
                        self.undo.append((instance, name, old))
                for name in instance:
                    if name not in before:
                        self.undo.append((instance, name, MISSING))
                current, _hidden = _instance_dictionary(component)
                if current is not instance:
                    if descriptor is None:
                        self.after = True
                        raise ValidationError(
                            "the component dictionary cannot be restored"
                        )
                    self.undo.append((component, descriptor, instance))
            after_slots = _slot_descriptor_values(component)
            for slot_descriptor, old in before_slots.items():
                if after_slots[slot_descriptor] is not old:
                    self.undo.append((component, slot_descriptor, old))

    # --------------------------------------------------------- transitions

    def _run_transitions(self) -> None:
        """Run the transition of every applied record, in delivery order."""
        records = [
            record
            for record, _before, _written in self.events
            if record.transition is not None
        ]
        if not records:
            return
        for record in records:
            self.prepared[self._place_owner(record.position)].run_transition(record)

    # ------------------------------------------------------------------ rows

    def _row_work(self) -> bool:
        """Return whether this commit point evaluates an unevaluated row request.

        A flow evaluation in flight holds the whole queue back, as it holds a
        place record back.
        """
        if self.in_flight:
            return False
        return any(
            isinstance(entry, _AppendUnevaluatedRows)
            for entry in self.optimization._rows
        )

    def _evaluate_rows(self) -> None:
        """Evaluate the queued rows without values, in request order.

        The range is the queue prefix fixed before the first callout, so an
        unevaluated request made while the commit point evaluates its rows waits
        for a later commit point.  A replaced entry keeps its place and a
        removed one does not skip the next entry.
        """
        prepared = self.prepared[self.optimization.position]
        if prepared.in_flight:
            return
        queue = self.optimization._evaluate_queued_rows(
            prepared.tickets, on_issue=lambda: setattr(self, "after", True)
        )
        self.optimization._rows = queue

    # ------------------------------------------------- declarations and facts

    def _declare_facts(self) -> None:
        """Prepare the declarations and facts of every changed optimization."""
        for prepared in self.prepared.values():
            prepared.prepare_facts()

    def _prepare_aggregator_changes(self) -> None:
        """Re-derive stored cv before any evaluation of an aggregator change."""
        from saealib.execution._violation_values import (
            derived_cv_columns,
            rebuild_pareto_archive,
            rederive_collection_cv,
        )

        parts = self._applied_parts
        changed: dict[Position, Position] = {}
        positions = [
            *(record.position for record, _old, _new in self.events),
            *(group[2][0].position for group in self.value_groups.values() if group[2]),
        ]
        for position in positions:
            owner = _owner_of(parts, position)
            if owner is not None and _aggregator_position(owner, position) is not None:
                changed.setdefault(owner, position)
        self._changed_aggregators = changed
        if not changed:
            return
        roots = cast(
            set[Position],
            {_aggregator_position(owner, pos) for owner, pos in changed.items()},
        )
        for position in sorted(self.entering):
            if not any(_in_subtree(position, root) for root in roots):
                continue
            component = self.applied_tree[position]
            self.tables._bind(
                component,
                position,
                self.generators[position],
                self.position_problems[position],
            )
            self._temporary_bindings.append(component)
        from saealib.execution._step_execution import _copy_collection

        pending: dict[Position, dict[str, Any]] = {}
        for owner_position, source_position in changed.items():
            prepared = self.prepared.get(owner_position)
            if prepared is None:
                continue
            owner = prepared.owner
            root = self.applied_tree.get(owner_position)
            if root is None:
                continue
            aggregator = getattr(root, "violation_aggregator", None)
            constraints = owner.problem.constraints
            derived = derived_cv_columns(
                [
                    *(
                        parts[owner_position].tree[position]
                        for position in parts[owner_position].positions
                    ),
                    *self.leaving,
                ]
            )

            def base(slot: str) -> Any:
                value = prepared.collections.get(slot)
                if value is None:
                    value = prepared.values.get(slot)
                return getattr(owner.published, slot) if value is None else value

            try:
                population_copy = _copy_collection(base("population"))
                archive_copy = _copy_collection(base("archive"))
                rederive_collection_cv(
                    population_copy,
                    constraints=constraints,
                    aggregator=aggregator,
                    derived_columns=derived,
                )
                rederive_collection_cv(
                    archive_copy,
                    constraints=constraints,
                    aggregator=aggregator,
                )
                pending[owner_position] = {
                    "population": population_copy,
                    "archive": archive_copy,
                    "pareto_archive": rebuild_pareto_archive(
                        archive_copy, base("pareto_archive")
                    ),
                }
            except Exception as error:
                wrapped = _config_error(
                    source_position,
                    str(error),
                    "violation_aggregation_failed",
                    (f"Fix the violation aggregator: {error}",),
                )
                raise _RejectionError(source_position, wrapped) from error
        for owner_position, replacements in pending.items():
            self.prepared[owner_position].collections.update(replacements)

    def _release_temporary_bindings(self) -> None:
        """Unbind components bound only for this commit point."""
        bindings, self._temporary_bindings = self._temporary_bindings, []
        for component in reversed(bindings):
            if _binding_of(component) is not None:
                self.tables.store.unbind(component)

    # ------------------------------------------------------- final placement

    def _final_placement(self) -> None:
        """Check the placement once more before the publication."""
        try:
            new = build_tree(self.tables.tree.root)
        except ConfigurationError as error:
            self.after = True
            diagnostic = _first_diagnostic(error, Position.root())
            raise _RejectionError(
                cast(Position, diagnostic.path),
                error,
                diagnostics=(diagnostic,),
                source=self._source_for(diagnostic),
            ) from error
        if _mapping_changed(self.applied_tree, new):
            self.after = True
            position = Position.root()
            message = "the component placement changed after the structure was applied"
            error = _config_error(position, message, _PLACEMENT)
            raise _RejectionError(position, error)
        for position in sorted(self.entering):
            if _bound_elsewhere(self.tables.store, new[position]):
                raise self._refusal_at(position, f"{position} is bound to another run")

    # ------------------------------------------------------------- publication

    def _publish(self) -> bool:
        """Advance the streams, bind the new components, and publish."""
        runtime = self.runtime
        published_tree = self.tables.tree
        old_owners = dict(self.tables.position_owners)
        changed_positions = [
            position
            for position in set(published_tree) | set(self.applied_tree)
            if published_tree.get(position) is not self.applied_tree.get(position)
        ]
        # Objects the publication displaces live until it is over, so that no
        # finalizer of theirs runs in the middle of it.
        self.keep = (
            published_tree,
            [_binding_of(component) for component in published_tree.values()],
            [
                (
                    prepared.owner.published,
                    prepared.owner.completion,
                    prepared.owner.refill,
                    prepared.owner.observation,
                )
                for prepared in self.prepared.values()
            ],
        )
        self.tables.streams._commit_entering(self.seeds, self.numbers, self.generators)
        for component in self.leaving:
            self.tables.store.unbind(component)
        for position in sorted(self.entering):
            self.tables._bind(
                self.applied_tree[position],
                position,
                self.generators[position],
                self.position_problems[position],
            )
        self.tables.tree = self.applied_tree
        self.tables._refresh_optimization_positions()
        version = _mapping_changed(published_tree, self.applied_tree)
        runtime.configuration_version += int(version)
        for prepared in self.prepared.values():
            prepared.publish_normal()
        if version:
            self._refresh_ancestor_observations()
        self._temporary_bindings = []
        self._keep_copies()
        runtime._orphaned_write_targets.difference_update(self.restored_orphans)
        runtime._orphaned_write_targets.update(self.new_orphaned)
        self._consume()
        for prepared in self.prepared.values():
            prepared.record_history()
        for position in changed_positions:
            root_position = self.tables.position_owners.get(position)
            if root_position is None:
                root_position = old_owners.get(position)
            if root_position is None:
                continue
            owner = self.tables.optimizations.get(root_position)
            if owner is not None:
                owner._versions.forget_position(position)
        return version

    def _refresh_ancestor_observations(self) -> None:
        """Rebuild existing ancestor observations whose subtree changed."""
        changed_positions = {
            self._place_owner(record.position) for record, _, _ in self.events
        }
        ancestors: set[Position] = set()
        for position in changed_positions:
            parent = self.applied_tree.parent_of(position)
            while parent is not None:
                prepared = self.prepared.get(parent)
                if parent in self.tables.optimizations and (
                    prepared is None or not prepared.tree_changed
                ):
                    ancestors.add(parent)
                parent = self.applied_tree.parent_of(parent)
        for position in ancestors:
            owner = self.tables.optimizations[position]
            published = owner.published
            owner._observation = owner._observation_for(
                step=owner.observation.step,
                gen=owner.observation.gen,
                decision_count=owner.observation.decision_count,
                population=published.population,
                archive=published.archive,
                pareto_archive=published.pareto_archive,
                attempted=not owner._owns_run,
                fe=owner.observation.fe,
            )

    def _configuration_event(self) -> ConfigurationCommittedEvent:
        """Return the event reporting the published configuration."""
        runtime = self.runtime
        changes = tuple(
            ConfigurationChange(
                slot=str(record.position),
                position=record.position,
                previous=previous,
                current=current,
                source=record.source,
            )
            for record, previous, current in self.events
        )
        return ConfigurationCommittedEvent(
            ctx=self.optimization.observation,
            version=runtime.configuration_version,
            changes=changes,
        )

    def _ordered_tickets(self) -> list[tuple[Any, _PreparedOptimization]]:
        tickets = [
            (ticket, prepared)
            for prepared in self.prepared.values()
            for ticket in prepared.tickets
        ]
        tickets.sort(key=lambda pair: pair[0].ticket_id)
        return tickets

    def _published_events(self, version: bool) -> Iterator[Any]:
        """Yield request events, then the configuration event when published."""
        for ticket, prepared in self._ordered_tickets():
            for payload, origin in _request_payloads(prepared.owner, [ticket]):
                yield _request_event(prepared.observation, payload, origin)
        if version:
            yield self._configuration_event()

    def _warn_requests(self) -> None:
        """Report the request events of a stopped commit point.

        A handler that asks the run to close stops the remaining notifications,
        because close stops all user code.
        """
        runtime = self.runtime
        for ticket, prepared in self._ordered_tickets():
            for payload, origin in _request_payloads(prepared.owner, [ticket]):
                if runtime._close_requested or runtime._closed:
                    return
                try:
                    runtime._deliver_event(
                        _request_event(prepared.observation, payload, origin)
                    )
                except Exception as error:
                    warnings.warn(
                        f"an evaluation request handler raised {type(error).__name__} "
                        "while the commit point stopped",
                        RuntimeWarning,
                        stacklevel=2,
                    )

    # ---------------------------------------------------------------- rejection

    def _abort(self, error: BaseException) -> None:
        """Classify the failure, undo the raw writes, and handle the records."""
        runtime = self.runtime
        self._exit_check()
        self._release_temporary_bindings()
        rejected = error if isinstance(error, _RejectionError) else None
        if self.after:
            secondary = self._cleanup(error)
            if rejected is None:
                if isinstance(error, _CloseRequestedError) or (
                    runtime._close_requested or runtime._closed
                ):
                    _raise(error, secondary)
                runtime._record_fatal(error)
                _raise(error, secondary)
            rejection = self._rejection(rejected)
            runtime._fatal = rejection
            _raise(rejection, secondary or rejected.cause)
        secondary = self._close_generators()
        self._undo(error)
        self._clear_access_caches()
        for generator, state in reversed(self._random_states):
            generator.bit_generator.state = state
        secondary = secondary or self._release_hold()
        if rejected is None:
            _raise(error, secondary)
        if runtime.on_rejection != "stop":
            self._consume()
            requested = "" if rejected.source is None else f" of {rejected.source}"
            warnings.warn(
                f"{rejected.position}: {type(rejected.cause).__name__} refused a "
                f"change{requested}; the commit point continues with the published "
                f"configuration{self._reasons([rejected, *rejected.others])}",
                RuntimeWarning,
                stacklevel=2,
            )
            return
        rejection = self._rejection(rejected)
        self._consume()
        _raise(rejection, secondary or rejected.cause)

    def _reasons(self, refusals: Sequence[_RejectionError]) -> str:
        """Return the reasons of ``refusals`` as the indented end of a message."""
        return ":\n" + "\n".join(
            f"  - {diagnostic}" for diagnostic in self._all_diagnostics(refusals)
        )

    def _all_diagnostics(
        self, refusals: Sequence[_RejectionError]
    ) -> tuple[Diagnostic, ...]:
        """Return every reason of the refusals once, in canonical order."""
        from saealib.execution.preparation import _ordered_unique

        return _ordered_unique(
            diagnostic
            for refusal in refusals
            for diagnostic in self._diagnostics(refusal)
        )

    def _close_generators(self) -> BaseException | None:
        secondary: BaseException | None = None
        for prepared in self.prepared.values():
            generator, prepared.generator = prepared.generator, None
            if generator is not None:
                position = prepared.generator_position or prepared.position
                try:
                    self._user_call(position, generator.close)
                except BaseException as error:
                    secondary = secondary or (
                        error.cause if isinstance(error, _RejectionError) else error
                    )
        return secondary

    def _release_hold(self) -> BaseException | None:
        """Release the hold of a commit point that failed before the change.

        Returns
        -------
        BaseException or None
            The failure of the release, when it had one; the caller raises the
            original failure as the one that wins.
        """
        hold = self.hold
        self.hold = None
        if hold is None or self.tables.ledger.fatal:
            return None
        try:
            self.tables.ledger.release(hold)
        except BaseException as error:
            return error
        return None

    def _cleanup(self, error: BaseException) -> BaseException | None:
        """Release the evaluations of a failed commit point.

        The own submissions are cancelled and what already arrived is applied to the
        values copies, which are then published alone; the active generator is
        closed whether or not anything was charged; the budget hold is released
        after the publication.  An evaluation record that already broke is not
        called: only
        what its submissions received is used.  The request events are still
        reported when the run was not asked to close.

        Returns
        -------
        BaseException or None
            The first failure the cleanup met besides ``error``.
        """
        runtime = self.runtime
        ledger = self.tables.ledger
        secondary: BaseException | None = None

        def attempt(action: Callable[[], None]) -> None:
            nonlocal secondary
            try:
                action()
            except BaseException as extra:
                if extra is error:
                    return
                if secondary is None:
                    secondary = (
                        extra.cause if isinstance(extra, _RejectionError) else extra
                    )

        prepared_states = list(self.prepared.values())
        try:
            if not ledger.fatal:
                attempt(self._release_tickets)
                for prepared in prepared_states:
                    if prepared.values:
                        attempt(
                            lambda prepared=prepared: prepared.values.update(
                                _rebuild_values(prepared.owner, prepared.tickets)
                            )
                        )
            closed = self._close_generators()
            if closed is not None and closed is not error and secondary is None:
                secondary = closed
            if any(
                prepared.values
                or ledger.charged_for(prepared.problem) > prepared.charged_before
                for prepared in prepared_states
            ):
                attempt(self._publish_values)
        finally:
            hold = self.hold
            self.hold = None
            if hold is not None and not ledger.fatal:
                attempt(lambda: ledger.release(hold))
        if not (runtime._close_requested or runtime._closed):
            attempt(self._warn_requests)
        return secondary

    def _release_tickets(self) -> None:
        """Cancel the unfinished submissions and take what already arrived."""
        failure: BaseException | None = None
        for prepared in self.prepared.values():
            try:
                prepared.release_tickets()
            except BaseException as error:
                if failure is None:
                    failure = error
        try:
            self.tables.ledger.deliver_pending()
        except BaseException as error:
            if failure is None:
                failure = error
        if failure is not None:
            raise failure

    def _publish_values(self) -> None:
        """Publish the values copies of a commit point that charged evaluations."""
        for prepared in self.prepared.values():
            if (
                prepared.values
                or self.tables.ledger.charged_for(prepared.problem)
                > prepared.charged_before
            ):
                prepared.publish_values()

    def _rejection(self, error: _RejectionError) -> ReplacementRejectedError:
        """Build the rejection of one refused commit point."""
        refusals = (error, *error.others)
        sources = {refusal.source for refusal in refusals}
        return ReplacementRejectedError(
            self._changes(),
            self._all_diagnostics(refusals),
            commands=tuple(record.command for record in self.taken),
            version=self.runtime.configuration_version,
            source=error.source if len(sources) == 1 else None,
            recoverable=not self.after,
        )

    def _exit_check(self) -> None:
        """Refuse to undo when a user call changed the placement."""
        if self.after or self.applied_tree is None or not self.user_called:
            return
        try:
            current = build_tree(self.tables.tree.root)
        except ConfigurationError:
            self.after = True
            return
        if _mapping_changed(self.applied_tree, current):
            self.after = True

    def _clear_access_caches(self) -> None:
        """Forget declaration reads that may reflect an undone change."""
        from saealib.component._access import clear_access_cache

        seen: set[int] = set()
        trees = [self.tables.tree]
        if self.applied_tree is not None:
            trees.append(self.applied_tree)
        for tree in trees:
            for component in tree.values():
                if id(component) in seen:
                    continue
                seen.add(id(component))
                clear_access_cache(component)
        for component in self.leaving:
            if id(component) not in seen:
                seen.add(id(component))
                clear_access_cache(component)

    def _undo(self, error: BaseException) -> None:
        """Write the recorded raw values back in reverse order."""
        if not self.undo:
            return
        undo, self.undo = self.undo, []
        try:
            for instance, name, old in reversed(undo):
                if _is_component(instance):
                    if old is MISSING:
                        with contextlib.suppress(AttributeError):
                            name.__delete__(instance)
                    else:
                        name.__set__(instance, old)
                elif old is MISSING:
                    instance.pop(name, None)
                else:
                    instance[name] = old
        except BaseException as raised:
            fatal = TrialRollbackError(
                "the commit point could not restore its raw writes", trial_error=error
            )
            self.runtime._fatal = fatal
            raise fatal from raised

    def _consume(self) -> None:
        """Drop the records this commit point took, keeping the held ones."""
        runtime = self.runtime
        for record in self.taken:
            if runtime._records.get(record.key()) is record:
                runtime._records.pop(record.key())
        self.taken = []

    def _changes(self) -> tuple[Any, ...]:
        """Return the records this commit point took, in delivery order."""
        previous = {record.key(): old for record, old, _ in self.events}
        changes: list[Any] = []
        for record in self.taken:
            if record.name is not None:
                changes.append(
                    RejectedParameterChange(
                        record.position,
                        _record_name(record),
                        self.priors.get(record.key(), MISSING),
                        record.value,
                        record.source,
                    )
                )
                continue
            changes.append(
                ConfigurationChange(
                    slot=str(record.position),
                    position=record.position,
                    previous=previous.get(record.key(), MISSING),
                    current=record.value,
                    source=record.source,
                )
            )
        return tuple(changes)

    def _diagnostics(self, error: _RejectionError) -> tuple[Diagnostic, ...]:
        """Return every positioned reason of one refusal."""
        position = error.position
        cause = error.cause
        listed: tuple[Diagnostic, ...] = error.diagnostics
        if not listed and (
            type(cause) is ConfigurationError or type(cause) is ReplacementRejectedError
        ):
            listed = cause.diagnostics
        if any(
            type(diagnostic.path) is Position and _in_subtree(diagnostic.path, position)
            for diagnostic in listed
        ):
            errors = [item for item in listed if item.severity is Severity.ERROR]
            return tuple(errors or listed)
        detail = str(cause)
        message = f"{type(cause).__name__} refused the change"
        if detail:
            message += f": {detail}"
        return (_diagnostic(position, message, _REFUSED),)

    # ------------------------------------------------------------- user calls

    def _user_call(
        self, position: Position, fn: Callable[[], Any], *, starts_value: bool = False
    ) -> Any:
        """Call one user operation, check close, and classify its failure.

        A ``KeyboardInterrupt`` that arrives after ``starts_value`` sets the
        marker but before the call starts is classified as after the change.
        """
        self.user_called = True
        try:
            if starts_value:
                self.after = True
            result = fn()
        except BaseException as error:
            self.runtime._check_close()
            if isinstance(error, Exception) and not isinstance(
                error, EvaluationFatalError
            ):
                raise _RejectionError(position, error) from error
            raise
        self.runtime._check_close()
        return result


# ------------------------------------------------------------------ acceptance


def _accept_command(
    runtime: Any,
    command: SetParameter | ReplaceComponent,
    source: str | None,
    earlier: Callable[[], list[Position]],
) -> _Record:
    """Return the record one command asks for, or refuse it."""
    _refuse_late_initializer(runtime, command.parsed)
    record = _command_record(runtime, command, source, earlier)
    return replace(record, command=command)


def _refuse_late_initializer(runtime: Any, position: Position) -> None:
    """Refuse a change of an initializer that already gave its candidates."""
    if not any(
        type(segment) is Attribute and segment.name == "initializer"
        for segment in position.parts
    ):
        return
    owner = _owner_of(_optimization_parts(runtime._tables.tree), position)
    if owner is None:
        return
    segment = position.parts[len(owner.parts)]
    if type(segment) is not Attribute or segment.name != "initializer":
        return
    optimization = runtime._tables.optimizations.get(owner)
    if optimization is None or optimization.step_index < 1:
        return
    raise _config_error(
        position,
        f"{position} cannot change after step 0: the initializer has given the "
        "initial candidates, and nothing reads it again",
        "initializer_already_used",
        ("Request the change before the first step.",),
    )


def _command_record(
    runtime: Any,
    command: SetParameter | ReplaceComponent,
    source: str | None,
    earlier: Callable[[], list[Position]],
) -> _Record:
    """Return the record one accepted command writes."""
    if isinstance(command, SetParameter):
        position = command.parsed
        component = runtime._tables.tree.get(position)
        if component is None:
            raise _config_error(
                position,
                f"{position} is not a position of the run's component tree",
                _NOT_PLACED,
            )
        record = _parameter_change_record(
            runtime,
            position,
            component,
            command.name,
            command.value,
            source,
            earlier,
            pending=False,
        )
        assert record is not None
        return record
    position = command.parsed
    value = command.component
    last = position.parts[-1] if position.parts else None
    if (
        type(last) is Attribute
        and last.name == "violation_aggregator"
        and value is not None
        and not _is_component(value)
        and callable(value)
    ):
        from saealib.problem.constraint import _FunctionViolationAggregator

        value = _FunctionViolationAggregator(value)
    return _place_record(
        runtime,
        position,
        value,
        source,
        earlier,
        command.transition,
    )


def _is_plain_value(value: Any) -> bool:
    """Return whether a value is neither a component nor a container of them."""
    return not _holds_component(value, set())


def _is_child_position(
    runtime: Any, position: Position, component: Any, name: str
) -> bool:
    """Return whether a component attribute name is a child position or slot."""
    prefix = position.child_attribute(name)
    for placed in runtime._tables.tree:
        if len(placed.parts) >= len(prefix.parts) and (
            placed.parts[: len(prefix.parts)] == prefix.parts
        ):
            return True
    if name in _declared_children(type(component)):
        return True
    live = _raw_value(component, name)
    return live is not MISSING and _holds_component(live, set())


def _rebuild_component_or_error(
    component: Any, name: str, value: Any, position: Position
) -> Any:
    """Rebuild one component, refusing a constructor failure at the position."""
    try:
        return _rebuild_construction(component, name, value)
    except ConfigurationError:
        raise
    except Exception as error:
        raise _config_error(
            position,
            f"{position}: rebuilding {_component_name(component)} for {name!r} "
            f"failed: {type(error).__name__}: {error}",
            _REFUSED,
        ) from error


def _aggregator_position(owner: Position, position: Position) -> Position | None:
    remainder = position.parts[len(owner.parts) :]
    if (
        remainder
        and type(remainder[0]) is Attribute
        and remainder[0].name == "violation_aggregator"
    ):
        return Position(*owner.parts, remainder[0])
    return None


def _in_subtree(position: Position, owner: Position) -> bool:
    """Return whether ``position`` is ``owner`` or one of its descendants."""
    return len(position.parts) >= len(owner.parts) and (
        position.parts[: len(owner.parts)] == owner.parts
    )


def _staged_records(runtime: Any) -> tuple[_Record, ...]:
    """Return the records the store and active commit operations hold now."""
    commit = runtime._commit
    if commit is not None:
        return tuple(commit._effective().values())
    return tuple(runtime._records.take())


def _value_at_relative(storage: Any, parts: tuple[Any, ...]) -> tuple[bool, Any]:
    """Return whether one relative path resolves inside a value and its value."""
    for segment in parts:
        if type(segment) is Attribute:
            if not _is_component(storage):
                return False, None
            instance, _hidden = _instance_dictionary(storage)
            if instance is None or segment.name not in instance:
                return False, None
            storage = instance[segment.name]
        elif type(segment) is Index:
            if type(storage) is list or type(storage) is tuple:
                try:
                    storage = _raw_child(storage, segment)
                except IndexError:
                    return False, None
            else:
                return False, None
        elif type(segment) is Key:
            if type(storage) is not dict or segment.value not in storage:
                return False, None
            storage = dict.__getitem__(storage, segment.value)
        else:
            return False, None
    return True, storage


def _staged_place_retains_target(
    record: _Record, component: Any, position: Position
) -> bool:
    """Return whether a staged ancestor replacement keeps ``component`` in place."""
    remaining = position.parts[len(record.position.parts) :]
    if not remaining:
        return record.value is component
    found, resolved = _value_at_relative(record.value, remaining)
    return found and resolved is component


def _refuse_staged_constructor_conflict(
    runtime: Any, position: Position, component: Any, name: str
) -> None:
    """Refuse a constructor write that conflicts with a staged place record."""
    for record in _staged_records(runtime):
        if record.kind is not _PLACE:
            continue
        if _in_subtree(record.position, position):
            raise _config_error(
                position,
                f"{position}: cannot rebuild {_component_name(component)} for "
                f"constructor argument {name!r}, because {record.position} "
                "already has a staged replacement, transition, or rebuild in "
                "this step",
                _REFUSED,
            )
        if _in_subtree(position, record.position) and not _staged_place_retains_target(
            record, component, position
        ):
            raise _config_error(
                position,
                f"{position}: cannot rebuild {_component_name(component)} for "
                f"constructor argument {name!r}, because {record.position} "
                "already has a staged replacement that changes the component "
                f"at {position}",
                _REFUSED,
            )


def _contains_same_component(value: Any, target: Any, seen: set[int]) -> bool:
    """Return whether a built-in container or value holds ``target`` by identity."""
    if value is target:
        return True
    if _is_component(value):
        return False
    marker = id(value)
    if marker in seen:
        return False
    seen.add(marker)
    if type(value) is dict:
        return any(
            _contains_same_component(key, target, seen)
            or _contains_same_component(item, target, seen)
            for key, item in dict.items(value)
        )
    if type(value) is list or type(value) is tuple:
        return any(_contains_same_component(item, target, seen) for item in value)
    if isinstance(value, np.ndarray) and value.dtype.hasobject:
        return any(_contains_same_component(item, target, seen) for item in value.flat)
    return False


def _refuse_dropped_declared_child(
    runtime: Any, position: Position, component: Any, name: str
) -> None:
    """Refuse a rebuild that would drop a live declared child not in its arguments."""
    argument_names = _construction_argument_names(component)
    if argument_names is None:
        return
    values: list[Any] = []
    for argument in argument_names:
        found, live = _live_public_argument(component, argument)
        if not found:
            return
        values.append(live)
    declared = set(_declared_children(type(component)))
    if not declared:
        return
    for child_position in sorted(runtime._tables.tree.children_of(position)):
        remainder = child_position.parts[len(position.parts) :]
        if not remainder or type(remainder[0]) is not Attribute:
            continue
        slot = remainder[0].name
        if slot not in declared or slot in argument_names:
            continue
        child = runtime._tables.tree[child_position]
        if any(_contains_same_component(value, child, set()) for value in values):
            continue
        raise _config_error(
            position,
            f"{position}: cannot rebuild {_component_name(component)} for "
            f"constructor argument {name!r}, because {child_position} is not a "
            "constructor argument and would be lost",
            _REFUSED,
        )


def _refuse_strategy_owned_constructor_argument(
    position: Position, component: Any, name: str
) -> None:
    """Refuse a constructor argument whose value a strategy sets every step."""
    hint = _parameter_advice(type(component), name)
    if hint is not None:
        raise _config_error(
            position,
            f"{position}: {_component_name(component)} cannot change constructor "
            f"argument {name!r}: {hint}",
            _REFUSED,
        )


def _warn_rebuilt_reset(
    runtime: Any, position: Position, old: Any, rebuilt: Any, name: str
) -> None:
    """Warn that rebuilding reset running attributes and retained shared state."""
    before = dict(vars(old))
    after = dict(vars(rebuilt))

    def same(left: Any, right: Any) -> bool:
        if left is right:
            return True
        try:
            result = left == right
            if isinstance(result, np.ndarray):
                return bool(result.all())
            return bool(result)
        except Exception:
            return False

    reset: list[str] = []
    for key in sorted(set(before) | set(after)):
        if key == "__saealib_construction__":
            continue
        if key not in before or key not in after or not same(before[key], after[key]):
            reset.append(key)
    from saealib.component._access import declaration_problem, resolved_names

    retained: list[str] = []

    def add(path: str) -> None:
        if path not in retained:
            retained.append(path)

    optimization = None
    try:
        tables = runtime._tables
        owner = getattr(tables, "position_owners", {}).get(position)
        optimizations = getattr(tables, "optimizations", {})
        optimization = None if owner is None else optimizations.get(owner)
    except Exception:
        optimization = None
    if optimization is not None:
        shared = getattr(optimization, "_shared", None)
        if isinstance(shared, dict):
            for shared_name in shared:
                add(f"shared.{shared_name}")
        published = getattr(optimization, "published", None)
        if published is not None:
            add("archives.main")
            if getattr(published, "pareto_archive", None) is not None:
                add("archives.pareto")
            if getattr(published, "evaluations", None) is not None:
                add("archives.evaluations")
            for archive_name in getattr(published, "method_archives", {}):
                add(f"archives.{archive_name}")
    view = None
    try:
        problems = getattr(runtime._tables, "position_problems", None)
        if isinstance(problems, dict):
            problem = problems.get(position)
            if problem is not None:
                view = runtime._tables.store.problem_view(problem)
    except Exception:
        view = None
    context = declaration_problem(view) if view is not None else None
    if context is not None:
        context.__enter__()
    try:
        for attribute in ("writes", "reads"):
            try:
                names = resolved_names(old, attribute)
            except Exception:
                names = ()
            for path in names:
                if path.startswith(("shared.", "archives.")):
                    add(path)
    finally:
        if context is not None:
            context.__exit__(None, None, None)
    reset_text = ", ".join(reset) if reset else "no attributes"
    retained_text = ", ".join(retained) if retained else "none"
    import inspect

    frame = inspect.currentframe()
    stacklevel = 1
    while frame is not None:
        module = frame.f_globals.get("__name__", "")
        if not module.startswith("saealib."):
            break
        stacklevel += 1
        frame = frame.f_back
    warnings.warn(
        f"{position}: changing undeclared configuration {name!r} of "
        f"{_component_name(old)} rebuilt it and reset attributes {reset_text} to "
        f"their initial values; retained shared data and archives: {retained_text}. "
        "Declare runtime parameters with @runtime_parameters or @updates to keep "
        "their state, and expect undeclared changes to reset state.",
        RuntimeWarning,
        stacklevel=stacklevel,
    )


def _rebuild_parameter_record(
    runtime: Any,
    position: Position,
    component: Any,
    name: str,
    value: Any,
    source: str | None,
    earlier: Callable[[], list[Position]],
) -> _Record:
    """Rebuild the owner with one constructor argument and place it by replacement."""
    if not position.parts:
        raise _config_error(position, "the root cannot be replaced", _PLACEMENT)
    _refuse_strategy_owned_constructor_argument(position, component, name)
    _refuse_staged_constructor_conflict(runtime, position, component, name)
    _refuse_dropped_declared_child(runtime, position, component, name)
    rebuilt = _rebuild_component_or_error(component, name, value, position)
    record = _accept_command(
        runtime, ReplaceComponent(position, rebuilt), source, earlier
    )
    _warn_rebuilt_reset(runtime, position, component, rebuilt, name)
    return replace(record, arguments=(name,))


def _parameter_change_record(
    runtime: Any,
    position: Position,
    component: Any,
    name: str,
    value: Any,
    source: str | None,
    earlier: Callable[[], list[Position]],
    *,
    pending: bool,
) -> _Record | None:
    """Resolve one pending or SetParameter change at a bound component.

    Declared settable names become value records.  A plain value for another
    constructor argument rebuilds the owner and places it as an ordinary
    replacement.  A pending write returns ``None`` for the child placement
    path the caller already uses; a ``SetParameter`` command refuses the name
    as it did for an undeclared parameter.
    """
    if _binding_of(component) is None:
        raise _config_error(
            position,
            f"{_component_name(component)} is not bound to a run",
            _UNBOUND,
        )
    if name in _RESERVED_PARAMETER_NAMES:
        raise _reserved_error(component, name)
    if name in settable_parameters(type(component)):
        return _value_record(runtime, position, component, name, value, source)
    argument_names = _construction_argument_names(component)
    if (
        argument_names is not None
        and name in argument_names
        and _is_plain_value(value)
        and not _is_child_position(runtime, position, component, name)
    ):
        return _rebuild_parameter_record(
            runtime, position, component, name, value, source, earlier
        )
    if pending:
        return None
    _check_declared_parameter(component, position, name)
    raise AssertionError("an undeclared parameter refusal must raise")


def _outside_tree_message(component: Any) -> str:
    return (
        f"{_component_name(component)} is outside the run's tree, as a nested "
        "optimization copy made by branch() or solve() is, so it takes no "
        "pending change; a component keeps what it adapts in its own attributes"
    )


def _record_pending(
    runtime: Any,
    component: Any,
    name: str,
    value: Any,
    source: str | None,
) -> _Record:
    """Return the record one pending write asks for, or refuse it."""
    name = _exact_text(name)
    try:
        position = runtime._tables.tree.position_of(component)
    except KeyError:
        raise _config_error(
            getattr(_binding_of(component), "position", None) or Position.root(),
            _outside_tree_message(component),
            _NOT_PLACED,
        ) from None
    if not name.isidentifier():
        raise _config_error(
            position,
            f"{name!r} is not a Python identifier, so no position can name it",
            _PLACEMENT,
        )
    _refuse_late_initializer(runtime, position)
    record = _parameter_change_record(
        runtime,
        position,
        component,
        name,
        value,
        source,
        runtime._earlier,
        pending=True,
    )
    if record is not None:
        return replace(record, command=SetParameter(position, name, value))
    command = ReplaceComponent(position.child_attribute(name), value)
    return _accept_command(runtime, command, source, runtime._earlier)


def _check_declared_parameter(component: Any, position: Position, name: str) -> None:
    """Refuse a parameter that the component at ``position`` does not declare."""
    if name in _RESERVED_PARAMETER_NAMES:
        raise _config_error(
            position,
            f"{_component_name(component)} cannot change {name!r} during a run: "
            "the component base reserves it",
            "reserved_attribute",
        )
    if name not in settable_parameters(type(component)):
        error = diagnostic_for(type(component), (name,), position)
        message = f"{_component_name(component)} does not declare {name!r} settable"
        hint = _parameter_advice(type(component), name)
        if hint is not None:
            message += f"; {name!r}: {hint}"
        raise ConfigurationError(
            message,
            code=error.code,
            diagnostics=(error,),
        )


def _check_value_target(component: Any, position: Position, name: str) -> None:
    """Refuse a value target that cannot take a change, without converting it."""
    if _binding_of(component) is None:
        raise _config_error(
            position,
            f"{_component_name(component)} is not bound to a run",
            _UNBOUND,
        )
    _check_declared_parameter(component, position, name)


def _value_record(
    runtime: Any,
    position: Position,
    component: Any,
    name: str,
    value: Any,
    source: str | None,
) -> _Record:
    """Return a value record, or refuse the change it asks for."""
    _check_value_target(component, position, name)
    if _structural(runtime, position, name, value):
        raise _config_error(
            position,
            f"{_component_name(component)}.{name} holds a component, so the "
            "change alters the component tree",
            _STRUCTURAL,
            (
                "Replace the component with one built for the new value "
                "(ReplaceComponent).",
            ),
        )
    return _Record(
        _VALUE, position, value, component=component, name=name, source=source
    )


def _place_value_advice(runtime: Any, position: Position) -> str | None:
    """Return the component slot's advice for a refused plain place value."""
    last = position.parts[-1]
    if type(last) is not Attribute:
        return None
    owner = runtime._tables.tree.get(Position(*position.parts[:-1]))
    return _parameter_advice(type(owner), last.name)


def _refuse_place_shape(runtime: Any, position: Position) -> NoReturn:
    message = "a place change needs a component, None, or a built-in container of them"
    hint = _place_value_advice(runtime, position)
    if hint is not None:
        message += f"; {hint}"
        raise _config_error(
            position, message, _PLACEMENT, (f"{hint[0].upper()}{hint[1:]}.",)
        )
    raise _config_error(position, message, _PLACEMENT)


def _check_place_position(
    runtime: Any,
    position: Position,
    earlier: Callable[[], list[Position]],
) -> None:
    failure, _place = _walk(runtime._tables.tree.root, position)
    if failure is not None and not any(
        len(other) <= failure + 1 and position.parts[: len(other)] == other.parts
        for other in earlier()
    ):
        raise _config_error(
            position,
            f"{position} is not a place of the current tree",
            _PLACEMENT,
        )


def _place_record(
    runtime: Any,
    position: Position,
    value: Any,
    source: str | None,
    earlier: Callable[[], list[Position]],
    transition: Any = None,
    *,
    target_checked: bool = False,
) -> _Record:
    """Return a place record, or refuse the change it asks for."""
    if not target_checked:
        if not position.parts:
            raise _config_error(position, "the root cannot be replaced", _PLACEMENT)
        if not _structural_value_ok(value):
            _refuse_place_shape(runtime, position)
        _check_place_position(runtime, position, earlier)
    elif not _structural_value_ok(value):
        _refuse_place_shape(runtime, position)
    return _Record(_PLACE, position, value, source=source, transition=transition)


def _structural(runtime: Any, position: Position, name: str, value: Any) -> bool:
    """Return whether one value change would place or remove a component."""
    if _holds_component(value, set()):
        return True
    placed = len(position.parts)
    for child in runtime._tables.tree.children_of(position):
        segment = child.parts[placed]
        if type(segment) is Attribute and segment.name == name:
            return True
    return False


def _reserved_error(component: Any, name: str) -> ConfigurationError:
    """Return the refusal of a reserved parameter name."""
    message = (
        f"{_component_name(component)} cannot change {name!r} during a run: the "
        "component base reserves it"
    )
    position = getattr(_binding_of(component), "position", None)
    return _config_error(
        Position.root() if position is None else position,
        message,
        "reserved_attribute",
    )


# --------------------------------------------------------------------- places


def _child_names(cls: type, declaration: str) -> tuple[str, ...]:
    """Return the attribute names one child declaration of a class lists."""
    declared = getattr(cls, declaration, ())
    if type(declared) is not tuple and type(declared) is not list:
        return ()
    return tuple(name for name in declared if type(name) is str and name.isidentifier())


def _declared_children(cls: type) -> tuple[str, ...]:
    """Return the child slot names one component class declares."""
    return (
        *_child_names(cls, "_required_children"),
        *_child_names(cls, "_optional_children"),
    )


def _direct_components(value: Any) -> list[Any]:
    """Return the components a place value holds, itself or in its containers."""
    if _is_component(value):
        return [value]
    found: list[Any] = []
    seen: set[int] = set()
    stack = [value]
    while stack:
        item = stack.pop()
        if _is_component(item):
            found.append(item)
        elif type(item) in (list, tuple, dict) and id(item) not in seen:
            seen.add(id(item))
            stack.extend(item.values() if type(item) is dict else item)
    return found


def _argument_place(component: Any, name: str) -> Any:
    """Return where a component holds one constructor argument, or ``None``.

    The attribute or slot of the same name counts first, then the one with a
    leading underscore.  A property is read only from a class of this library,
    because another getter is the user's code.
    """
    for held in (name, f"_{name}"):
        if _raw_value(component, held) is not MISSING:
            return held
    entry = _protocol_entry(type(component), name)
    if isinstance(entry, property) and name not in _RESERVED_PARAMETER_NAMES:
        owner = next(cls for cls in type(component).__mro__ if name in vars(cls))
        if owner.__module__.partition(".")[0] == "saealib":
            return entry
    return None


def _value_at(component: Any, place: Any) -> Any:
    """Return the value at a place of `_argument_place`, or `MISSING`."""
    if isinstance(place, property):
        return place.__get__(component)
    return _raw_value(component, place)


def _comparable(value: _Value, kept: list[Any], arrays: tuple[int, ...] = ()) -> Any:
    """Return one recorded value with the unknown objects inside it by identity.

    The objects compared by identity are added to ``kept``.  ``arrays`` names the
    arrays around the value, which can hold themselves.
    """
    if value.tag == "opaque":
        original = value.payload[1]
        kept.append(original)
        if type(original) is not np.ndarray or id(original) in arrays:
            return id(original)
        return _array_content(original, kept, (*arrays, id(original)))
    inside = [
        _comparable(item, kept, arrays)
        for entry in (value.payload if type(value.payload) is tuple else ())
        for item in (entry if type(entry) is tuple else (entry,))
        if type(item) is _Value
    ]
    return (value.encoded, inside)


def _array_content(array: Any, kept: list[Any], arrays: tuple[int, ...]) -> Any:
    """Return the shape, dtype, and elements of an array for `_comparable`."""
    content: Any
    if array.dtype.names is not None:
        content = [
            _array_content(array[name], kept, arrays) for name in array.dtype.names
        ]
    elif array.dtype.hasobject:
        content = [
            _comparable(_canonical_value(item, {}, set()), kept, arrays)
            for item in array.flat
        ]
    else:
        content = array.tobytes()
    return (array.shape, str(array.dtype), content)


def _held_arguments(
    component: Any, position: Position, tree: Any, places: dict[str, Any] | None = None
) -> tuple[list[Any], list[Any], dict[str, Any]]:
    """Return what tells a later edit of one component of ``tree``.

    These are its constructor arguments, when its construction was recorded, and
    its children.  An object among them counts by identity, so the second item
    holds the objects compared.  The third item names the place each argument was
    read from; pass it as ``places`` to read the same places later.
    """
    if places is None:
        places = {
            name: place
            for name in _construction_argument_names(component) or ()
            if (place := _argument_place(component, name)) is not None
        }
    kept: list[Any] = []
    compared: list[Any] = []
    for name, place in places.items():
        value = _value_at(component, place)
        if value is not MISSING:
            recorded = _canonical_value(value, {}, set())
            compared.append((name, _comparable(recorded, kept)))
    for inside, child in tree.items():
        if tree.parent_of(inside) == position:
            kept.append(child)
            compared.append((inside.parts[len(position.parts) :], id(child)))
    return compared, kept, places


@dataclass(frozen=True)
class _KnownCopy:
    """The copy a run made of one component a caller handed in."""

    original: Callable[[], Any]
    copied: Any
    arguments: tuple[list[Any], list[Any], dict[str, Any]]


def _entry_reference(component: Any, entries: dict[int, Any]) -> Callable[[], Any]:
    """Return a weak reference that drops the entry of ``component`` with it."""
    key = id(component)
    return weakref.ref(component, lambda _: entries.pop(key, None))


def _tree_at(component: Any, position: Position) -> Any:
    """Return the tree of an incoming component, refusing it at ``position``."""
    try:
        return build_tree(component)
    except ConfigurationError as error:
        found = tuple(
            replace(item, path=Position(*position.parts, *item.path.parts))
            for item in error.diagnostics
            if type(item.path) is Position
        )
        raise _RejectionError(
            position,
            error,
            diagnostics=found or (_diagnostic(position, str(error), _PLACEMENT),),
        ) from error


def _check_place_roles(
    owner: Any, name: str, current: Any, incoming: Any, position: Position
) -> None:
    """Refuse a value that cannot stand for the component at one place.

    A place whose role a class declares is checked with the whole tree.  Any
    other place keeps a role of the component it holds.
    """
    from saealib.execution.preparation._components import _declared_places, _is_slot

    held = _direct_components(current)
    cls = type(owner)
    if not held or _is_slot(owner, name) or name in _declared_places(owner):
        return
    entering = _direct_components(incoming)
    required = name in _child_names(cls, "_required_children")
    if not entering and (required or _is_component(current)):
        if name in _child_names(cls, "_optional_children"):
            return
        _reject(
            position,
            f"{_component_name(cls)}.{name} "
            f"holds a {_component_name(held[0])} and cannot be "
            "empty",
            "missing_required_component",
        )
    roles = {role.name for component in held for role in roles_of(type(component))}
    if not roles:
        return
    expected = " or ".join(repr(role) for role in sorted(roles))
    for component in entering:
        if roles.isdisjoint(role.name for role in roles_of(type(component))):
            _reject(
                position,
                f"{_component_name(component)} does not carry the {expected} role of "
                f"the component it replaces in {_component_name(cls)}.{name}",
                _UNSUITABLE,
            )


def _attribute_instance(storage: Any, segment: Attribute) -> dict[str, Any] | None:
    """Return the instance dictionary of one editable attribute, or ``None``."""
    if not _is_component(storage):
        return None
    instance, _hidden = _instance_dictionary(storage)
    if instance is None:
        return None
    for key in instance:
        if type(key) is not str:
            return None
    name = segment.name
    if name not in instance:
        return None
    if name in _RESERVED_PARAMETER_NAMES:
        return None
    if _data_descriptor(storage, name, deleting=True) is not MISSING:
        return None
    if name in settable_parameters(type(storage)):
        return None
    if _places_component(instance[name], set()):
        return instance
    if instance[name] is None and name in _declared_children(type(storage)):
        return instance
    return None


def _editable(storage: Any, segment: Any) -> bool:
    """Return whether one container segment names an editable place."""
    if type(segment) is Index:
        storage_type = type(storage)
        return (
            storage_type is list or storage_type is tuple
        ) and 0 <= segment.value < len(storage)
    storage_type = type(storage)
    return (
        storage_type is dict
        and all(type(key) is str or type(key) is int for key in dict.keys(storage))
        and dict.__contains__(storage, segment.value)
    )


def _places_component(value: Any, seen: set[int]) -> bool:
    """Return whether the walker places a component in ``value``."""
    if _is_component(value):
        return True
    value_type = type(value)
    if value_type is not list and value_type is not tuple and value_type is not dict:
        return False
    key = id(value)
    if key in seen:
        return False
    seen.add(key)
    try:
        if value_type is dict:
            for name, item in dict.items(value):
                if type(name) is not str and type(name) is not int:
                    if _holds_component(item, set()):
                        return False
                    continue
                if _places_component(item, seen):
                    return True
            return False
        items = list.__iter__(value) if value_type is list else tuple.__iter__(value)
        return any(_places_component(item, seen) for item in items)
    finally:
        seen.discard(key)


def _structural_value_ok(value: Any) -> bool:
    """Return whether a place change may put ``value`` at its position."""
    if value is None or _is_component(value):
        return True
    return _container_ok(value, set())


def _container_ok(value: Any, seen: set[int]) -> bool:
    """Return whether a built-in container follows the walker's rules."""
    value_type = type(value)
    if value_type is not list and value_type is not tuple and value_type is not dict:
        return False
    key = id(value)
    if key in seen:
        return not _holds_component(value, set())
    seen.add(key)
    try:
        if value_type is dict:
            for name, item in dict.items(value):
                if type(name) is not str and type(name) is not int:
                    if _holds_component(name, set()) or _holds_component(item, set()):
                        return False
                    continue
                if not _element_ok(item, seen):
                    return False
            return True
        items = list.__iter__(value) if value_type is list else tuple.__iter__(value)
        return all(_element_ok(item, seen) for item in items)
    finally:
        seen.discard(key)


def _element_ok(value: Any, seen: set[int]) -> bool:
    """Return whether one container element follows the walker's rules."""
    if _is_component(value):
        return True
    if type(value) in (list, tuple, dict):
        return _container_ok(value, seen)
    return not _holds_component(value, set())


def _walk(
    root: Any, position: Position
) -> tuple[
    int | None, tuple[Any, dict[str, Any], str, Any, Any, tuple[Any, ...]] | None
]:
    """Walk one position and return its failing segment or its place."""
    parts = position.parts
    cut = len(parts)
    while cut and (type(parts[cut - 1]) is Index or type(parts[cut - 1]) is Key):
        cut -= 1
    if not cut:
        return 0, None
    storage = root
    owner = last_instance = old = None
    placed = False
    for index, segment in enumerate(parts):
        if type(segment) is Attribute:
            instance = _attribute_instance(storage, segment)
            if instance is None:
                return index, None
            value = instance[segment.name]
            if index == cut - 1:
                owner = storage
                last_instance = instance
                old = value
                placed = True
            storage = value
        else:
            if not _editable(storage, segment):
                return index, None
            storage = _raw_child(storage, segment)
    assert last_instance is not None and placed
    last = cast(Attribute, parts[cut - 1])
    return None, (owner, last_instance, last.name, old, storage, parts[cut:])


def _record_name(record: _Record) -> str:
    """Return the declared name of one value record."""
    assert record.name is not None
    return record.name


def _raw_child(storage: Any, segment: Any) -> Any:
    """Read one container element through its built-in storage."""
    if type(segment) is Index:
        if type(storage) is list:
            return list.__getitem__(storage, segment.value)
        return tuple.__getitem__(storage, segment.value)
    return dict.__getitem__(storage, segment.value)


def _rebuild(current: Any, tail: tuple[Any, ...], value: Any) -> Any:
    """Return a copy of ``current`` with ``value`` placed at ``tail``."""
    if not tail:
        return value
    segment = tail[0]
    child = _raw_child(current, segment)
    replacement = _rebuild(child, tail[1:], value)
    if type(segment) is Index:
        items = list(current)
        items[segment.value] = replacement
        if type(current) is tuple:
            return tuple(items)
        return items
    result = dict(current)
    result[segment.value] = replacement
    return result


# -------------------------------------------------------------------- helpers


def _exact_text(value: Any) -> str:
    """Return one string as an exact ``str``, without a user-defined subclass."""
    if type(value) is str:
        return value
    return str.__getitem__(value, slice(None))


def _position_of(position: Any, error: str) -> Position:
    """Return the parsed position one command names."""
    if isinstance(position, str):
        if not position:
            raise ValidationError(f"{error} needs a position or a path string")
        return Position.parse(_exact_text(position))
    if type(position) is not Position:
        raise ValidationError(
            f"{error} "
            f"needs a Position or a path string, not {_component_name(position)}"
        )
    return position


def _reject(
    position: Position,
    message: str,
    code: str,
    *,
    source: str | None = None,
    resolutions: tuple[str, ...] = (),
) -> NoReturn:
    """Refuse one change at one position with a positioned diagnostic."""
    error = _config_error(position, message, code, resolutions)
    raise _RejectionError(position, error, source=source)


def _config_error(
    position: Position,
    message: str,
    code: str,
    resolutions: tuple[str, ...] = (),
) -> ConfigurationError:
    """Return a configuration error carrying one positioned diagnostic."""
    return ConfigurationError(
        message,
        code=code,
        diagnostics=(
            Diagnostic(
                severity=Severity.ERROR,
                code=code,
                message=message,
                path=position,
                resolutions=resolutions,
            ),
        ),
    )


def _diagnostic(position: Position, message: str, code: str) -> Diagnostic:
    """Return one positioned error diagnostic."""
    return Diagnostic(
        severity=Severity.ERROR, code=code, message=message, path=position
    )


def _component_problem_diagnostics(
    component: Any,
    position: Position,
    problem: ProblemView,
    population_size: int | None,
) -> tuple[Diagnostic, ...]:
    """Return the problem-check diagnostics of one component at its position.

    The hook is asked during preparation, before step 0, and when a component
    enters a running run.  It receives the read-only ``ProblemView`` of its
    optimization and returns diagnostics, or raises ``ConfigurationError`` or
    ``ValidationError`` to refuse the problem; the refusal becomes one ERROR
    diagnostic at ``position`` with the error's message, and its code when it
    names one.
    """
    try:
        diagnostics = component.check_problem(problem, population_size)
    except (ConfigurationError, ValidationError) as error:
        code = getattr(error, "code", None) or "component_protocol_mismatch"
        return (_diagnostic(position, str(error), code),)
    return tuple(
        replace(
            diagnostic,
            path=(
                Position(*position.parts, *diagnostic.path.parts)
                if isinstance(diagnostic.path, Position)
                else position
            ),
        )
        for diagnostic in diagnostics
    )


def _check_optimization(
    part: _OptimizationPart,
    problem: Any,
    enclosing: tuple[Any, ...] = (),
    *,
    positions: Sequence[Position] | None = None,
    population_size: int | None = None,
    call: Any = None,
    warn: bool = False,
    warnings_out: list[Diagnostic] | None = None,
) -> None:
    """Check one optimization and its selected components against its problem."""
    if enclosing:
        _check_child_problem(part, problem, enclosing)
    selected = part.positions if positions is None else positions
    errors: list[Diagnostic] = []
    for position in selected:
        component = part.tree[position]

        def findings(component: Any = component, position: Position = position) -> Any:
            return _component_problem_diagnostics(
                component, position, problem, population_size
            )

        found = findings() if call is None else call(position, findings)
        for diagnostic in found:
            if diagnostic.severity is Severity.ERROR:
                errors.append(diagnostic)
            elif diagnostic.severity is Severity.WARNING:
                if warn:
                    warnings.warn(
                        f"{position}: {diagnostic.code}: {diagnostic.message}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                elif warnings_out is not None:
                    warnings_out.append(diagnostic)
    if errors:
        raise ConfigurationError(
            errors[0].message, code=errors[0].code, diagnostics=tuple(errors)
        )


def _enclosing_problems(
    tree: Any, position: Position, problems: dict[Position, Any]
) -> tuple[Any, ...]:
    """Return every enclosing optimization's problem and its sources."""
    found: list[Any] = []
    parent = tree.parent_of(position)
    while parent is not None:
        node = problems[parent]
        while node is not None:
            found.append(node)
            node = getattr(node, "source", None)
        parent = tree.parent_of(parent)
    return tuple(found)


def _same_callable_identity(left: Any, right: Any) -> bool:
    """Return whether two callables are the same object or bound method target."""
    if left is right:
        return True
    if type(left) is types.MethodType and type(right) is types.MethodType:
        return left.__self__ is right.__self__ and left.__func__ is right.__func__
    return False


def _same_evaluation_function(left: Any, right: Any) -> bool:
    """Return whether two problems evaluate the same objective function object."""
    left = _unwrap_problem(left)
    right = _unwrap_problem(right)
    return _same_callable_identity(
        getattr(left, "func", None), getattr(right, "func", None)
    )


def _same_evaluation_problem(left: Any, right: Any) -> bool:
    """Return whether two problems share function, adapter, and constraints."""
    left = _unwrap_problem(left)
    right = _unwrap_problem(right)
    left_constraints = tuple(getattr(left, "constraints", ()))
    right_constraints = tuple(getattr(right, "constraints", ()))
    return (
        _same_evaluation_function(left, right)
        and _same_callable_identity(
            getattr(left, "evaluation_adapter", None),
            getattr(right, "evaluation_adapter", None),
        )
        and len(left_constraints) == len(right_constraints)
        and all(
            _same_callable_identity(left_item, right_item)
            for left_item, right_item in zip(
                left_constraints, right_constraints, strict=True
            )
        )
    )


def _fully_verified(config: Any) -> bool:
    """Return whether a configuration has no opaque or unrecorded value."""
    return not config.unverified and all(
        entry.captured and not entry.unrecorded for entry in config.entries
    )


def same_evaluated_problem(left: Any, right: Any) -> bool:
    """Return whether two problems produce the same raw evaluated row values.

    Checks the objective function, evaluation adapter, constraints, direction,
    kind of space, number of variables, and number of objectives.
    """
    left_space = getattr(left, "space", None)
    right_space = getattr(right, "space", None)
    return (
        _same_evaluation_problem(left, right)
        and getattr(left, "dim", None) == getattr(right, "dim", None)
        and getattr(left, "n_obj", None) == getattr(right, "n_obj", None)
        and np.array_equal(
            getattr(left, "direction", ()), getattr(right, "direction", ())
        )
        and getattr(left_space, "representation", None)
        == getattr(right_space, "representation", None)
    )


def _check_child_problem(
    part: _OptimizationPart, child_problem: Any, enclosing: tuple[Any, ...]
) -> None:
    """Raise when a child's explicit problem keeps another problem's count or budget."""
    sources: set[Any] = set()
    node = getattr(child_problem, "source", None)
    while node is not None:
        identity = _problem_identity(node)
        if identity in sources:
            break
        sources.add(identity)
        node = getattr(node, "source", None)
    for problem in enclosing:
        if _problem_identity(child_problem) == _problem_identity(problem):
            if any(
                isinstance(part.tree[position], _MaxFe) for position in part.positions
            ):
                raise _config_error(
                    part.root,
                    f"{part.root} solves the same problem as its enclosing "
                    "optimization and carries max_fe; give it its own count and "
                    "budget with Problem.derive() and evaluate it with the run's "
                    "evaluator",
                    "shared_problem_with_max_fe",
                    (
                        "Pass problem=<the enclosing problem>.derive(...) to the "
                        "optimization.",
                    ),
                )
            continue
        if (
            _same_evaluation_function(child_problem, problem)
            and _problem_identity(problem) not in sources
        ):
            raise _config_error(
                part.root,
                f"{part.root} evaluates the same function in a problem that does "
                "not have the enclosing problem as its source; give it a problem "
                "derived from the enclosing problem with Problem.derive() and "
                "evaluate it with the run's evaluator",
                "unrelated_problem_shares_function",
                (
                    "Pass problem=<the enclosing problem>.derive(...) so the "
                    "evaluation counts toward the enclosing problem.",
                ),
            )


def _first_diagnostic(error: Any, fallback: Position) -> Diagnostic:
    """Return the first diagnostic of a tree error, positioned."""
    diagnostics = getattr(error, "diagnostics", ())
    for diagnostic in diagnostics:
        if type(getattr(diagnostic, "path", None)) is Position:
            return diagnostic
    return _diagnostic(fallback, str(error), _PLACEMENT)


def _declares_assumption_false(component: Any, name: str) -> bool:
    """Return whether one component explicitly declares an assumption false."""
    assumptions = getattr(component, "_assumptions", None)
    if isinstance(assumptions, Mapping):
        value = assumptions.get(name, True)
        if type(value) is not bool:
            raise ConfigurationError(
                f"{_component_name(component)}._assumptions[{name!r}] must be a "
                f"boolean, not {_component_name(value)}",
                code="invalid_assumption_value",
            )
        if value is False:
            return True
    if name == "population.accepts_injected_rows":
        value = getattr(component, "accepts_population_change", True)
        if type(value) is not bool:
            raise ConfigurationError(
                f"{_component_name(component)}.accepts_population_change must be a "
                f"boolean, not {_component_name(value)}",
                code="invalid_population_change_declaration",
            )
        return value is False
    return False


def _portable_checkpointing_refusal(
    tree: Any,
) -> tuple[Position, ConfigurationError] | None:
    """Return the refusal of the first component a portable checkpoint cannot carry."""
    for position in tree:
        component = tree[position]
        if _declares_assumption_false(component, "state.checkpointable"):
            message = (
                "Portable checkpointing requires state.checkpointable=True; "
                f"{_component_name(component)} declares state.checkpointable=False."
            )
            diagnostic = Diagnostic(
                severity=Severity.ERROR,
                code="state_not_checkpointable",
                message=message,
                path=position,
                resolutions=(
                    "Write pickle checkpoints or omit the checkpoint path for "
                    "this run.",
                    "Make the component's state exportable and declare "
                    "state.checkpointable=True.",
                ),
            )
            return position, ConfigurationError(
                message,
                code=diagnostic.code,
                diagnostics=(diagnostic,),
            )
    return None


def _injected_rows_refusal(
    part: _OptimizationPart, target: str
) -> tuple[Position, ConfigurationError] | None:
    """Return the refusal of injected rows for ``target`` by one optimization."""
    assumption = f"{target}.accepts_injected_rows"
    position = _refuses_injected_rows(part, assumption)
    if position is None:
        return None
    root_label = str(part.root) or "<root>"
    position_label = str(position) or "<root>"
    component_name = _component_name(part.tree[position])
    if position == part.root:
        message = (
            f"{component_name} at {position_label} keeps no rows of its own in "
            f"its {target}; pass rows to one of its child optimizations through "
            "the holder's own method (for example receive())"
        )
    else:
        opt_out = (
            "population.accepts_injected_rows=False or accepts_population_change=False"
            if assumption == "population.accepts_injected_rows"
            else f"{assumption}=False"
        )
        message = (
            f"{component_name} at {position_label} declares "
            f"{opt_out}, so the optimization at {root_label} cannot "
            "take rows from outside"
        )
    return position, _config_error(position, message, "optimization_takes_no_rows")


def _refuses_injected_rows(
    part: _OptimizationPart, assumption: str = "population.accepts_injected_rows"
) -> Position | None:
    """Return the place in *part* whose component refuses *assumption*."""
    for position in part.positions:
        if _declares_assumption_false(part.tree[position], assumption):
            return position
    return None


def refuses_injected_rows(target: Any) -> Position | None:
    """Return the position of a component refusing injected rows, or ``None``.

    When *target* is an optimization component, checks its own optimization
    part (stopping at nested optimizations below it).  When *target* is a
    non-optimization component, checks whether it directly declares
    ``population.accepts_injected_rows=False``.
    """
    tree = build_tree(target)
    parts = _optimization_parts(tree)
    return _refuses_injected_rows(parts[tree.root_position])


def _seed_of(component: Any) -> Any:
    """Return the normalized seed of one entering component."""
    value = getattr(component, "seed")
    if value is None:
        return None
    return _normalize_seed(value)


def _mapping_changed(before: Any, after: Any) -> bool:
    """Return whether the position-to-component mapping changed."""
    if len(before) != len(after):
        return True
    return any(after[position] is not before.get(position) for position in after)


def _has_iter_protocol(value: Any) -> bool:
    """Return whether the type of a value declares a usable iteration protocol."""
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


def _close_iterator(iterator: Any) -> None:
    """Close a generator, or another iterator that can be closed."""
    close = getattr(iterator, "close", None)
    if callable(close):
        close()


def _is_callable_entry(entry: Any) -> bool:
    """Return whether an entry in a class namespace can run as a method."""
    if isinstance(entry, (classmethod, staticmethod)):
        entry = entry.__func__
    return callable(entry)


def _raw_value(component: Any, name: str) -> Any:
    """Return the value a name holds in raw storage, or `MISSING`."""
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


def _slot_descriptor_values(component: Any) -> dict[Any, Any]:
    """Return one component's raw member-descriptor values by descriptor."""
    values: dict[Any, Any] = {}
    for declared_in in type(component).__mro__:
        if declared_in is object:
            continue
        namespace = type.__dict__["__dict__"].__get__(declared_in)
        for name, entry in namespace.items():
            if type(entry) is not types.MemberDescriptorType or type(name) is not str:
                continue
            try:
                values[entry] = entry.__get__(component, declared_in)
            except AttributeError:
                values[entry] = MISSING
    return values


def _slot_names_of(cls: type) -> tuple[str, ...]:
    """Return the slot names of one class, read once per class."""
    names = _SLOT_NAMES.get(cls)
    if names is None:
        names = _slot_names(cls)
        _SLOT_NAMES[cls] = names
    return names


def _unchanged(value: Any, previous: Any) -> bool:
    """Return whether a change names the value already in effect."""
    if previous is MISSING:
        return False
    if value is previous:
        return True
    value_type = type(value)
    if value_type is not type(previous):
        return False
    if (
        value_type is bool
        or value_type is int
        or value_type is float
        or value_type is str
    ):
        return value == previous
    if not isinstance(value, np.generic) or value.dtype.kind not in "biufc":
        return False
    return value.dtype == previous.dtype and bool(value == previous)


def _rollback_failure(
    trial_error: BaseException | None = None,
) -> TrialRollbackError:
    """Return the error of a rollback that could not restore a managed value."""
    return TrialRollbackError(
        "the rollback could not restore every managed value",
        trial_error=trial_error,
    )


def _raise(error: BaseException, cause: BaseException | None) -> NoReturn:
    """Raise ``error``, chaining the first secondary failure when there is one."""
    if cause is None:
        raise error
    raise error from cause


def _run_commit_point(optimization: Any) -> None:
    """Run the commit point at the start of one trial."""
    _CommitPoint(optimization).run()


def _request_payloads(optimization: Any, tickets: list[Any]) -> list[tuple[Any, ...]]:
    """Return one request payload per final delivered result, in order."""
    from saealib.execution._step_execution import _request_payload

    payloads: list[tuple[Any, ...]] = []
    for ticket in tickets:
        arrivals = optimization.tables.ledger.logged_arrivals([ticket])
        final = sorted(
            (arrival for arrival in arrivals if arrival.final),
            key=lambda arrival: (arrival.request_index, arrival.serial),
        )
        payloads.extend(
            (_request_payload(arrival), request_origin_kind(arrival))
            for arrival in final
        )
    return payloads


def _request_event(observation: Any, payload: tuple[Any, ...], origin: int) -> Any:
    """Return the request event of one payload on a commit point's path."""
    return PostEvaluationRequestEvent(
        ctx=observation,
        request_id=payload[0],
        candidate_ids=payload[1],
        size=payload[2],
        status=payload[3],
        origin_kind=origin,
    )


_publish_public_module("saealib", [ReplaceComponent, ReplaceInPopulation, SetParameter])
