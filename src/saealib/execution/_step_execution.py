"""The runtime that advances one root optimization node step by step.

A run owns one component tree, one set of random streams, one ID
allocator, one binding store, and one evaluation record.  `step` runs one call
of the root node, issues the plan it returns, collects the results, delivers
them, and publishes the step.  A step that cannot finish stays open: the next
call continues collecting it, so a caller can wait without losing work.

Every plan the run issued stays in one collection keyed by its submission.  That
entry owns the plan's candidates, predictions, plan state, proposing step, the
chunk count it was split with, and every delivered result recorded for it, so a
delivered result
is routed to the trial that proposed it.  A trial waits inside its step for the
records a retry of the step did not adopt: a released record's delivered rows
enter the archives under fresh candidate IDs when the step publishes, and
nothing outlives the step.

Everything a trial changes that the runtime manages is undone when the trial
raises: the attributes its components wrote, the stream states, the ID
allocator, and the working collections.  Charges, evaluation record records, and
external
IDs stay, so a retried step reuses the evaluations its failed attempt started
instead of evaluating them again.

A change to a bound component is made through its `pending` view and waits for
the next commit point; a direct assignment, a deletion, or a `set_params` call
from outside the component's own role is refused at the statement.  A `step`
that returns ``WAITING`` with a trial open (`open_step is not None`) can still
hold pending records for the next commit point.  Before a trial begins, the
commit point validates the records the run holds -- the pending writes, the
`SetParameter` and `ReplaceComponent` requests callers and controllers queue,
and the controller commands of the step -- and applies them as one unit, so a
change either lands with its handlers and its construction record or the run
keeps the configuration it published.  A rejected change either warns and
leaves the published configuration in effect or stops the run, as the run's
``on_rejection`` setting says.

A row request is judged, validated, and detached from the caller's objects when
it is made, and it then waits in the run's row queue.  A trial fixes the head of
that queue before it calls anything: a fresh trial takes every entry queued now,
and a retry takes exactly the number that step's first trial took, so it
allocates the same candidate IDs and its plan matches the one the evaluation record can
adopt.  The rows enter the trial's working collections with the run's allocator,
a rollback of the trial discards them and rewinds their IDs, its publication
retires exactly the range it took, entries queued after a trial began wait for a
later trial, and a run that finishes without beginning a trial never applies
them.

The module is internal to the runtime.
"""

from __future__ import annotations

import contextlib
import copy
import enum
import re
import signal
import threading
import time
import uuid
import warnings
import weakref
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, NamedTuple, NoReturn, cast

import numpy as np

from saealib._component_names import _component_name
from saealib._identity import IDAllocator
from saealib.callback import (
    CallbackManager,
    GenerationEndEvent,
    GenerationStartEvent,
    InitialEvaluationStartEvent,
    PostEvaluationEvent,
    PostEvaluationRequestEvent,
    RunEndEvent,
    RunStartEvent,
)
from saealib.component._archives import (
    LIBRARY_ARCHIVES,
    AccessVersions,
    ArchiveSnapshotView,
    ArchivesView,
    OptimizationArchiveAccess,
    method_archive_names,
)
from saealib.component._bindings import (
    _already_bound,
    _binding_of,
    _BindingStore,
    _ExternalWrite,
    _TrialJournal,
)
from saealib.component.base import (
    _declaration_at,
    _suspended_role_context,
    _write_is_internal,
)
from saealib.component.boundary import (
    _ACTIVE_INVOCATION,
    RoleCallEvent,
    _assign_ids,
    _RoleHooks,
)
from saealib.component.config import (
    _construction_argument_value,
    _copy_recorded_value,
)
from saealib.component.parameters import _RESERVED_PARAMETER_NAMES
from saealib.component.position import Position
from saealib.component.roles import roles_of
from saealib.component.tree import ComponentTree, build_tree
from saealib.diagnostics import Severity
from saealib.evaluation_planner import (
    EvaluationPlan,
    PlannedEvaluation,
    _aggregate_repeated_updates,
    _combine_plan_updates,
)
from saealib.evaluator import (
    ORIGIN_KIND_APPENDED_ROWS,
    ORIGIN_KIND_METADATA,
    EvaluationResult,
    EvaluationStatus,
    EvaluationUpdate,
    _read_evaluation_limits,
)
from saealib.exceptions import (
    BudgetExhaustedError,
    ConfigurationError,
    EvaluationError,
    EvaluationFatalError,
    TrialRollbackError,
    ValidationError,
)
from saealib.execution._active_optimization import _activating
from saealib.execution._archive_rows import (
    apply_true_rows,
    rows_for,
)
from saealib.execution._component_streams import _bind_tree
from saealib.execution._event_delivery import (
    CollectionView,
    borrow_array,
    role_event_builder,
    role_event_roles,
)
from saealib.execution._event_translation import (
    _ACTIVE_TRANSLATOR,
    _EventTranslator,
    _translation_entry,
    _translation_roles,
)
from saealib.execution._fidelity_continuation import fidelity_continuation
from saealib.execution._history_recording import record_publication
from saealib.execution._optimization_parts import (
    _carries_optimization_role,
    _explicit_problem,
    _optimization_parts,
    _OptimizationPart,
    _prepare_child_comparators,
    _problem_decided,
    position_problems,
)
from saealib.execution._random_streams import _RandomStreams
from saealib.execution._row_recording import (
    _intake,
)
from saealib.execution._true_evaluations import (
    _COUNT_GIVEN,
    _COUNT_RUN,
    _Arrival,
    _ClosingReason,
    _EvaluationLedger,
    _HandleWalk,
    _PlanTicket,
    _ProblemCount,
    _Request,
    _RequestState,
    _source_chain_budget,
    _TicketState,
)
from saealib.execution.commit import (
    _POPULATION_TARGET,
    ReplaceComponent,
    ReplaceInPopulation,
    SetParameter,
    _accept_command,
    _AppendEvaluatedRows,
    _AppendUnevaluatedRows,
    _check_optimization,
    _CloseRequestedError,
    _CommitPoint,
    _config_error,
    _enclosing_problems,
    _exact_text,
    _injected_rows_refusal,
    _KnownCopy,
    _outside_tree_message,
    _place_key,
    _portable_checkpointing_refusal,
    _Record,
    _record_pending,
    _RecordStore,
    _request_payloads,
    _rollback_failure,
    _row_target,
    _run_commit_point,
    _value_key,
    same_evaluated_problem,
)
from saealib.execution.history import (
    SUPPORTED_HISTORY_TABLES,
    History,
    _evaluation_status_code,
)
from saealib.execution.observation import (
    OptimizationState,
    immutable_seed,
    problem_facts,
)
from saealib.execution.optimizer import (
    Optimizer,
    _bind_optimizer_runtime,
    _initial_replicates,
)
from saealib.execution.preparation._components import _required_component_diagnostics
from saealib.execution.step_status import (
    StepStatus,
)
from saealib.feedback import (
    OBJECTIVE_SOURCE_CODES,
)
from saealib.population import Archive, ParetoArchive, Population, PopulationAttribute
from saealib.population._archive import _validate_column_data
from saealib.population._population import (
    _CONSTRAINT_SOURCE_CODES,
    CONSTRAINT_SOURCE_COLUMN,
    IN_BOUNDS_COLUMN,
    OBJECTIVE_SOURCE_COLUMN,
    UNKNOWN_SOURCE_CODE,
    _in_bounds_rows,
    _same_column_spec,
)
from saealib.population.genome import DenseVectorBatch, GenomeBatch
from saealib.problem._problem import _problem_identity
from saealib.strategy import Progress, Proposal, ProposalResults
from saealib.surrogate.accuracy_evaluator import SurrogateAccuracy
from saealib.termination import _known_max_fe
from saealib.transition import _issue_and_wait, _outcome, _split_request

_ROLE = "optimization"
_MISSING = object()
_CLOSED = "runtime_closed"
_REENTERED = "runtime_reentered"
_COMPLETION_MODES = frozenset({"complete_batch", "partial_allowed"})
_RESULT_MODES = frozenset({"reproducible", "budget"})
_ON_REJECTION = frozenset({"continue", "stop"})
_INITIAL_CAPACITY = 64
_UNDECIDED: Any = object()
_ITERATION_END: Any = object()
_PARENT_OPTIMIZATIONS: ContextVar[Any] = ContextVar(
    "saealib_parent_optimization", default=None
)


def _refill_planner_conflict(root: Any) -> bool:
    """Return whether a refilling root holds a promotion planner."""
    return _declares(root, "promotion_planner") and bool(root.promotion_planner)


def _declares(root: Any, name: str) -> bool:
    """Return whether ``root`` declares ``name``, read without invoking it."""
    if any(name in getattr(klass, "__dict__", {}) for klass in type(root).__mro__):
        return True
    return name in getattr(root, "__dict__", {})


def _add_exception_note(error: BaseException, note: str) -> None:
    """Attach *note* to *error* on every supported Python version."""
    add_note = getattr(error, "add_note", None)
    if add_note is not None:
        try:
            add_note(note)
            return
        except (AttributeError, TypeError):
            pass
    notes = getattr(error, "__notes__", None)
    if notes is None:
        setattr(error, "__notes__", [note])
    elif isinstance(notes, list):
        notes.append(note)
    else:
        setattr(error, "__notes__", [*notes, note])


def _exception_label(error: BaseException) -> str:
    """Describe *error* without letting a failing ``str`` hide it."""
    try:
        message = str(error)
    except BaseException:
        message = ""
    name = type(error).__name__
    return f"{name}: {message}" if message else name


def _attach_later_failures(first: BaseException, later: list[BaseException]) -> None:
    """Attach later failures to the first as notes, warning if that fails."""
    notes = [f"a later failure occurred: {_exception_label(error)}" for error in later]
    try:
        for note in notes:
            _add_exception_note(first, note)
    except BaseException as error:
        with contextlib.suppress(BaseException):
            warnings.warn(
                f"could not attach {len(notes)} later failure note(s) to "
                f"{_exception_label(first)}: {'; '.join(notes)}; "
                f"note attachment failed with {_exception_label(error)}",
                RuntimeWarning,
                stacklevel=3,
            )


def _interrupt_outranks(in_progress: BaseException | None) -> bool:
    """Return whether an in-progress failure outranks one a cleanup raised."""
    return (
        in_progress is not None
        and not isinstance(in_progress, Exception)
        and not isinstance(in_progress, _CloseRequestedError)
    )


def _raise_delivery_failures(failures: list[BaseException]) -> None:
    first, *later = failures
    _attach_later_failures(first, later)
    raise first


class _SigintDeferral:
    """Defer the first SIGINT and raise delivery failures after restoring."""

    def __init__(self, runtime: _Runtime) -> None:
        self._runtime = runtime
        self._owner: _SigintDeferral | None = None
        self._failures: list[BaseException] = []
        self._count = 0
        self._saved: Any = None
        self._handler: Any = None
        self._enclosing = runtime._sigint_deferral

    def __enter__(self) -> _SigintDeferral:
        self._runtime._sigint_deferral = self
        current = signal.getsignal(signal.SIGINT)
        owner = getattr(current, "__self__", None)
        if isinstance(owner, _SigintDeferral):
            self._owner = owner
        elif (
            threading.current_thread() is threading.main_thread()
            and current is signal.default_int_handler
        ):
            self._saved = current
            self._handler = self._handle
            try:
                signal.signal(signal.SIGINT, self._handler)
            except BaseException as error:
                self._restore_after(error)
                raise
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> bool:
        self._restore_after(exc_value)
        if exc_value is None and self._failures:
            _raise_delivery_failures(self._failures)
        return False

    def restore(self) -> None:
        if signal.getsignal(signal.SIGINT) is self._handler:
            signal.signal(signal.SIGINT, self._saved)
        self._saved = None
        self._handler = None
        self._owner = None
        if self._runtime._sigint_deferral is self:
            self._runtime._sigint_deferral = self._enclosing
        self._enclosing = None

    def _restore_after(self, in_progress: BaseException | None) -> None:
        try:
            self.restore()
        except BaseException:
            if _interrupt_outranks(in_progress):
                assert in_progress is not None
                raise in_progress
            raise

    def _handle(self, signum: int, frame: Any) -> None:
        self._count += 1
        if self._count >= 2:
            self.restore()
            raise KeyboardInterrupt
        self._failures.append(KeyboardInterrupt())


def _pending_error(
    component: Any, names: tuple[str, ...], tables: Any
) -> ConfigurationError:
    """Return the refusal of a bound write outside the pending view."""
    inside = _component_name(component)
    try:
        position = tables.tree.position_of(component)
    except KeyError:
        return ConfigurationError(
            _outside_tree_message(component), code="component_write_needs_pending"
        )
    exact = tuple(_exact_text(name) for name in names)
    position_text = str(position)
    root = position == Position.root()
    position_ref = "Position.root()" if root else repr(position_text)
    pending_forms: list[str] = []
    replacements: list[str] = []
    parameters: list[str] = []
    reserved: list[str] = []
    for name in exact:
        if name in _RESERVED_PARAMETER_NAMES:
            reserved.append(name)
            continue
        child = None
        if name.isidentifier():
            child_position = position.child_attribute(name)
            if tables.tree.get(child_position) is not None:
                child = str(child_position)
        if child is not None:
            replacements.append(f"runtime.request(ReplaceComponent({child!r}, ...))")
        else:
            parameters.append(
                f"runtime.request(SetParameter({position_ref}, {name!r}, ...))"
            )
        if root:
            pending_forms.append(f"runtime.optimizer.pending.{name} = ...")
    hints: list[str] = []
    if pending_forms:
        hints.append(f"use {', '.join(pending_forms)} for a pending change")
    if replacements:
        hints.append(f"{' or '.join(replacements)} for a component place")
    if parameters:
        hints.append(f"{' or '.join(parameters)} for a settable value")
    if root:
        if reserved:
            reserved_names = ", ".join(repr(name) for name in reserved)
            where = "Position.root()"
            reserved_note = (
                f"{inside} at {where} keeps {reserved_names} as a reserved "
                "attribute, which cannot change during a run; assign it before "
                "the run"
            )
            if hints:
                message = (
                    f"{inside} is bound to a run, so it changes only through its "
                    f"pending view or a request: {' or '.join(hints)}; the run "
                    f"applies the change at the next commit point. {reserved_note}."
                )
            else:
                message = f"{reserved_note}."
        elif hints:
            message = (
                f"{inside} is bound to a run, so it changes only through its "
                f"pending view or a request: {' or '.join(hints)}; the run "
                "applies the change at the next commit point"
            )
        else:
            message = (
                f"{inside} at Position.root() is bound to a run, so it changes "
                "only through runtime.optimizer.pending or runtime.request"
            )
    else:
        if hints:
            message = (
                f"{inside} at {position_text} is bound to a run, so pending "
                f"changes go through a request: {' or '.join(hints)}; the run "
                "applies the change at the next commit point"
            )
        elif reserved:
            reserved_names = ", ".join(repr(name) for name in reserved)
            message = (
                f"{inside} at {position_text} keeps {reserved_names} as a "
                "reserved attribute, which cannot change during a run; assign it "
                "before the run"
            )
        else:
            message = (
                f"{inside} at {position_text} is bound to a run, so pending "
                "changes go through a request"
            )
    return ConfigurationError(message, code="component_write_needs_pending")


def _require_caller_component(
    component: Any, method: str
) -> tuple[_Optimization, Position]:
    """Return the caller's optimization and component position for one method."""
    binding = _binding_of(component)
    if binding is None:
        raise ConfigurationError(
            f"{_component_name(component)} is not bound to a run",
            code="component_unbound",
        )
    position = Position.root() if binding.position is None else binding.position
    owner = _require_parent_optimization(position, method)
    try:
        component_position = owner.tables.tree.position_of(component)
    except KeyError:
        raise ConfigurationError(
            f"{position}: the component is not in the caller's tree",
            code="component_unbound",
        ) from None
    if owner.tables.position_owners.get(component_position) != owner.position:
        raise ConfigurationError(
            f"{component_position}: the component is not owned by the caller",
            code="runtime_reentered",
        )
    return owner, component_position


def _take_from_component(component: Any, result: Any) -> None:
    """Take the truly evaluated rows of one observation into the caller."""
    owner, position = _require_caller_component(component, "take()")
    run = owner._run
    if not isinstance(result, OptimizationState):
        raise ValidationError(
            f"{position}: take() needs an OptimizationState, not "
            f"{_component_name(result)}"
        )
    if result.data is not run.data:
        raise ValidationError(f"{position}: the observation belongs to another run")
    if not same_evaluated_problem(result.problem, owner.problem):
        raise ConfigurationError(
            f"{position}: the observation solves a different problem",
            code="take_problem",
        )
    archive = result.archive
    count = len(archive)
    if count:
        absent = OBJECTIVE_SOURCE_COLUMN not in archive.schema
        source = (
            None
            if absent
            else np.asarray(archive.get_array(OBJECTIVE_SOURCE_COLUMN)[:count])
        )
        missing = any(
            name in archive.schema
            and np.isnan(np.asarray(archive.get_array(name)[:count])).any()
            for name in ("f", "g", "cv")
        )
        if absent or not np.all(source == OBJECTIVE_SOURCE_CODES["true"]) or missing:
            raise ConfigurationError(
                f"{position}: a taken row has no true evaluation or a missing value",
                code="take_unevaluated",
            )
    trial = owner._trial
    if trial is None:
        raise ConfigurationError(
            f"{position}: take() must be called inside a step",
            code="runtime_reentered",
        )
    existing = set(
        np.asarray(
            trial.archive.get_array("id")[: len(trial.archive)], dtype=np.int64
        ).tolist()
    )
    ids = np.asarray(archive.get_array("id")[:count], dtype=np.int64).tolist()
    selected = [row for row, identifier in enumerate(ids) if identifier not in existing]
    if selected:
        rows = archive.extract(np.asarray(selected, dtype=np.intp))
        if "g" in rows.schema and "cv" in rows.schema and rows.get_array("g").shape[1]:
            from saealib.execution._violation_values import collection_x

            x = collection_x(rows)
            rows.update_array("cv", owner.aggregate_cv(rows.get_array("g"), x))
        _intake(
            rows,
            range(len(rows)),
            trial.archive,
            trial.pareto_archive,
            run=run,
            problem=owner.problem,
        )
        owner._note_work()


def _require_parent_optimization(position: Position, method: str) -> _Optimization:
    """Return the active calling optimization for one method call."""
    caller = _PARENT_OPTIMIZATIONS.get()
    if caller is None:
        raise ConfigurationError(
            f"{position}: {method} must be called from the parent's initialize, "
            "propose, or apply_results itself, not from a callback or another thread",
            code="runtime_reentered",
        )
    attempt = caller._run.attempt
    if attempt is not None and attempt.failure is not None:
        raise ConfigurationError(
            f"{position}: a child optimization already failed in this step",
            code="runtime_reentered",
        )
    return caller


def _require_below(position: Position, caller: _Optimization, action: str) -> None:
    """Refuse a position that is not below the calling optimization."""
    prefix = caller.position.parts
    if len(position.parts) <= len(prefix) or (position.parts[: len(prefix)] != prefix):
        raise ConfigurationError(
            f"{position}: {action} is not below the calling optimization at "
            f"{caller.position}",
            code="runtime_reentered",
        )


def _declared_initial_population(initializer: Any) -> int | None:
    """Return the initial population an initializer declares, if it does."""
    required = getattr(initializer, "n_init_population", None)
    if isinstance(required, bool) or not isinstance(required, (int, np.integer)):
        return None
    required = int(required)
    return required if required > 0 else None


def _initial_evaluations(root: Any) -> int | None:
    """Return the evaluations the declared initial population of ``root`` needs."""
    required = _declared_initial_population(getattr(root, "initializer", None))
    return None if required is None else required * _initial_replicates(root)


def _check_initial_budgets(
    tree: Any, problems: dict[Position, Any], *, decided_only: bool
) -> None:
    """Refuse an optimization whose own budget cannot cover its initial rows."""
    for root_position, part in _optimization_parts(tree).items():
        if decided_only and not _problem_decided(part):
            continue
        problem = problems.get(root_position)
        if problem is None:
            continue
        initializer = getattr(part.tree[root_position], "initializer", None)
        if initializer is None:
            continue
        root = part.tree[root_position]
        required = _initial_evaluations(root)
        budget = _source_chain_budget(problem)
        label = str(root_position) or "root"
        replicates = _initial_replicates(root)
        if required is None:
            if budget is not None and 0 < budget < replicates:
                raise ConfigurationError(
                    f"{label}: the hard evaluation budget is {budget}, below the "
                    f"{replicates} replicates every candidate is evaluated with"
                )
            continue
        if budget is not None and 0 < budget < required:
            raise ConfigurationError(
                f"{label}: {_component_name(initializer)} needs {required} "
                f"initial evaluations and the hard evaluation budget is {budget}"
            )


@dataclass(frozen=True)
class _HistoryEntry:
    """One optimization history of a run, with where it belongs."""

    position: Position
    step: int | None
    key: Any
    history: History


_PATTERN_HINT_CHARACTERS = "*+?^$|("


def _checked_record(tables: Any) -> tuple[str, ...]:
    """Return checked table names, refusing unknown or non-string names."""
    try:
        names = tuple(tables)
    except TypeError as error:
        raise ValidationError(
            "record values must be sequences of table names"
        ) from error
    unknown = sorted(
        {
            str(name)
            for name in names
            if not isinstance(name, str) or name not in SUPPORTED_HISTORY_TABLES
        }
    )
    if unknown:
        accepted = ", ".join(sorted(SUPPORTED_HISTORY_TABLES))
        raise ValidationError(
            f"Unknown history table(s): {', '.join(unknown)}. "
            f"Accepted history tables: {accepted}."
        )
    return names


def _parse_record(tree: Any, record: Any) -> dict[Position, tuple[str, ...]]:
    """Return the table names each optimization position records."""
    if record is None:
        return {}
    if isinstance(record, str):
        raise ValidationError(
            "record must be a sequence of table names or a mapping "
            "of positions to table sequences, not a string; pass "
            "re.compile(...) for a pattern key."
        )
    if not isinstance(record, Mapping):
        names = _checked_record(record)
        return {Position.root(): names} if names else {}
    positions = list(_optimization_parts(tree))
    texts = [str(position) for position in positions]
    keys = list(record.keys())
    for key in keys:
        if not isinstance(key, (str, re.Pattern)):
            raise ValidationError(
                "record keys must be a position string or "
                f"re.compile(...) pattern, not {_component_name(key)}"
            )
    selected: dict[Position, tuple[str, ...]] = {}
    used: set[int] = set()
    for position, text in zip(positions, texts):
        for index, key in enumerate(keys):
            if isinstance(key, str):
                matches = key == text
            else:
                try:
                    matches = key.fullmatch(text) is not None
                except TypeError:
                    matches = False
            if matches:
                used.add(index)
                selected[position] = _checked_record(record[key])
                break
    unused = [key for index, key in enumerate(keys) if index not in used]
    if unused:
        displayed = [repr(key) for key in unused]
        hint = ""
        if any(
            isinstance(key, str)
            and any(character in key for character in _PATTERN_HINT_CHARACTERS)
            for key in unused
        ):
            hint = (
                " String keys are positions, not patterns; pass re.compile(...) "
                "for a pattern."
            )
        raise ValidationError(
            f"Cannot apply record: no optimization uses key(s) "
            f"{displayed}. Optimization positions: {texts}.{hint}"
        )
    return {position: names for position, names in selected.items() if names}


class _OptimizationTables:
    """Tables one optimization lives in.

    A set holds the component tree and its position owners, the optimizations
    indexed by position, the binding store and role hooks of its components,
    the random streams, and the evaluation record with the step its submissions
    issue in.  The runtime owns one set for its tree; attempts, undo, signals,
    callbacks, allocator, commit point, and controllers stay on the runtime.

    A set that does not outlive the step it was created in is dropped with that
    step, whether the step is published or undone.  Its optimizations therefore
    have no state to put back when the step fails.
    """

    def __init__(
        self,
        *,
        run: _Runtime,
        tree: Any,
        store: _BindingStore,
        hooks: _RoleHooks,
        streams: _RandomStreams,
        ledger: _EvaluationLedger,
        problem_scope: str | None = None,
        enclosing: tuple[Any, ...] = (),
        call_key: Any = None,
        call_step: int | None = None,
        copy_path: tuple[Any, ...] | None = None,
    ) -> None:
        self.run: Any = run
        self.tree: Any = tree
        self.position_owners: dict[Position, Position] = {}
        self.optimizations: dict[Position, _Optimization] = {}
        self.store: Any = store
        self.hooks: Any = hooks
        if hooks is not None:
            hooks.progress_at = self._progress_at
            hooks.shared_at = self._shared_at
            hooks.archives_at = self._archives_at
            hooks.finished_inner_generations_at = self._finished_inner_generations_at
        self.streams: Any = streams
        self.ledger: Any = ledger
        self.problem_scope = problem_scope
        # Problems around the caller of a short-lived optimization.
        self.enclosing = enclosing
        self.call_key = call_key
        self.call_step = call_step
        # Which solve() or branch() call made this set; a retry repeats it.
        self.copy_path = copy_path
        self.optimization: Any = None
        self.closed = False
        self.problems_checked = False

    @property
    def outlives_step(self) -> bool:
        """Return whether this table set outlives the step it was created in."""
        return self is self.run._tables

    @property
    def root_position(self) -> Position:
        """Return the position of the root component of this set's tree."""
        return self.tree.root_position

    @property
    def ledger_step(self) -> int:
        """Return the step every submission of this set is issued in."""
        tables = self.run._tables if self.ledger is self.run.ledger else self
        return int(tables.optimization.step_index)

    def stream(
        self,
        position: Position,
        *,
        explicit_seed: Any = None,
    ) -> Any:
        """Return the stream of a component position relative to the tree root."""
        root = self.root_position
        root_parts = root.parts
        if len(position.parts) < len(root_parts) or (
            position.parts[: len(root_parts)] != root_parts
        ):
            raise ValidationError(f"{position} is not below the tree root {root}")
        relative = Position(*position.parts[len(root_parts) :])
        return self.streams.stream(relative, explicit_seed=explicit_seed)

    def _refresh_optimization_positions(self) -> None:
        """Index the optimization owning every tree position and map components."""
        parts = _optimization_parts(self.tree)
        self.position_owners = {
            position: root
            for root, part in parts.items()
            for position in part.positions
        }
        for root in parts:
            if _carries_optimization_role(self.tree[root]):
                _bind_optimizer_runtime(self.tree[root], self)
        root_position = self.root_position
        for position, optimization in list(self.optimizations.items()):
            if position == root_position:
                continue
            if position not in parts or self.tree[position] is not optimization.root:
                self.optimizations.pop(position, None)

    def _capture_baselines(self) -> None:
        """Remember a lightweight state fingerprint of each tree component."""
        from saealib.component._state_snapshot import snapshot_component_fingerprint

        run = self.run
        for position in self.tree:
            component = self.tree[position]
            key = id(component)
            if key not in run._population_baselines:
                run._population_baselines[key] = (
                    component,
                    snapshot_component_fingerprint(component),
                )

    def _owning_optimization(self, position: Position) -> Any:
        """Return the optimization whose part holds ``position``."""
        owner = self.position_owners.get(position)
        return None if owner is None else self.optimizations.get(owner)

    def _started_optimization(self, position: Position) -> Any:
        """Return the started optimization that owns ``position``."""
        optimization = self._owning_optimization(position)
        if optimization is None:
            raise ConfigurationError(
                f"{position}: its optimization has not started; start it by "
                "stepping the run or a child with step_once(), or use solve() or "
                "branch() for a separate optimization copy",
                code="component_unbound",
            )
        return optimization

    def _progress_at(self, position: Position) -> Any:
        """Return the counters of the optimization that owns ``position``."""
        return self._started_optimization(position)._progress()

    def _shared_at(self, position: Position, component: Any) -> Any:
        """Return the shared values of the optimization that owns ``position``."""
        from saealib.component._shared import _SharedView

        optimization = self._started_optimization(position)
        return _SharedView(
            optimization._shared,
            component,
            lambda: self.hooks.journal,
            optimization._versions,
        )

    def _archives_at(self, position: Position, component: Any) -> Any:
        """Return the named archives of the optimization that owns ``position``."""
        optimization = self._started_optimization(position)
        return ArchivesView(
            component,
            OptimizationArchiveAccess(optimization, component),
        )

    def _finished_inner_generations_at(self, position: Position, count: int) -> None:
        """Record finished inner generations while a trial is open."""
        optimization = self._owning_optimization(position)
        if optimization is None:
            return
        trial = optimization._trial
        if trial is not None:
            trial.inner_generations = count

    def _route_role_call(self, event: Any) -> None:
        """Send one role call to the optimization owning its position."""
        optimization = self._owning_optimization(event.position)
        if optimization is not None:
            optimization._on_role_call(event)

    def _route_role_event(self, event: Any) -> None:
        """Send one role call to the optimization owning its position for callbacks."""
        optimization = self._owning_optimization(event.position)
        if optimization is not None:
            optimization._on_role_event(event)

    def _register_problem(self, position: Position, problem: Any) -> None:
        """Register one Problem and its sources with this set's evaluation record."""
        run = self.run
        ledger = self.ledger
        counts = run._problem_counts
        run_side = ledger is run.ledger
        side = _COUNT_RUN if run_side else _COUNT_GIVEN
        chain = [problem]
        while getattr(chain[-1], "source", None) is not None:
            chain.append(chain[-1].source)
        for node in chain:
            count = counts.get(_problem_identity(node))
            conflict = count is not None and count.owner not in (None, side)
            if not conflict and not run_side:
                conflict = run.ledger._knows_problem(node)
            if conflict:
                if run_side:
                    message = (
                        f"{position}: a given evaluator already evaluates this "
                        "Problem, its function, or a source of it; pass evaluator= "
                        "to evaluate the inner optimization with a given evaluator, "
                        "or give it its own Problem without that one as its source"
                    )
                else:
                    message = (
                        f"{position}: the run already evaluates this Problem, its "
                        "function, or a source of it; the function of the caller is "
                        "evaluated by the run's evaluator; give this optimization its "
                        "own Problem, without that one as its source"
                    )
                raise ConfigurationError(message, code="branch_problem")
        branch = run_side and not self.outlives_step
        journal = self.hooks.journal if branch or not run_side else None
        ledger.register_problem(
            position,
            problem,
            branch=branch,
            journal=journal if branch else None,
            scope=self.problem_scope,
        )
        snapshots = []
        for node in chain:
            count = counts[_problem_identity(node)]
            snapshots.append((count, count.owner, count.value))
        for count, _, _ in snapshots:
            if count.owner is None:
                count.owner = side
        if not run_side or branch:
            assert journal is not None

            def restore() -> None:
                for count, old_owner, old_value in snapshots:
                    if count.value == old_value:
                        count.owner = old_owner

            journal.record_restore(restore)

    def _optimization_for_component(self, component: Any) -> _Optimization:
        """Return the state of one bound optimizer, creating a child on first use."""
        try:
            position = self.tree.position_of(component)
        except KeyError as error:
            raise ConfigurationError(
                f"{_component_name(component)} is not bound to a run",
                code="component_unbound",
            ) from error
        if position == self.root_position:
            return self.optimization
        existing = self.optimizations.get(position)
        if existing is not None and existing.root is component:
            return existing
        parts = _optimization_parts(self.tree)
        if position not in parts or self.tree[position] is not component:
            raise ConfigurationError(
                f"{_component_name(component)} is not an optimization of this run",
                code="component_unbound",
            )
        problems = position_problems(self.tree, self.optimization.problem)
        problem = problems[position]
        completion, _refill, failure = _mode_facts(
            component, None, self.run.failed_trial_results
        )
        if failure is not None:
            raise failure
        self._register_problem(position, problem)
        optimization = _Optimization(
            self.run,
            component,
            position,
            problem,
            completion=completion,
            refill=False,
            record=self.run._record.get(position, ()),
            tables=self,
        )
        self.optimizations[position] = optimization
        return optimization

    def _start(
        self,
        root: Any,
        position: Position,
        problem: Any,
        *,
        completion: Any,
        refill: Any,
        record: Sequence[str] | None = None,
    ) -> _Optimization:
        """Bind the tree, create its root optimization, and route role calls."""
        self._register_problem(position, problem)
        _bind_tree(
            self.store,
            self.tree,
            self,
            position_problems(self.tree, problem),
            on_external_write=self.run._on_external_write,
            notify_previous=False,
            on_set_params=self.run._on_set_params,
            on_set_params_check=self.run._check_close,
            on_pending=self.run,
        )
        self._refresh_optimization_positions()
        self._capture_baselines()
        optimization = _Optimization(
            self.run,
            root,
            position,
            problem,
            completion=completion,
            refill=refill,
            record=record,
            tables=self,
        )
        self.optimization = optimization
        self.optimizations[position] = optimization
        for role in dict.fromkeys((*role_event_roles(), *_translation_roles())):
            self.hooks.subscribe(self._route_role_call, role=role)
        self.hooks.subscribe(
            self._route_role_event,
            enabled=lambda: self.run._has_handlers(RoleCallEvent),
        )
        return optimization

    def _close(self) -> None:
        """Release the bindings of a nested optimization table set."""
        if self.closed:
            return
        self.closed = True
        run = self.run
        for position in self.tree:
            component = self.tree[position]
            key = id(component)
            held = run._population_baselines.get(key)
            if held is not None and held[0] is component:
                run._population_baselines.pop(key, None)
            run._external_change_warned.discard(key)
        for optimization in self.optimizations.values():
            optimization._close_branches()
        self.store.close()

    def _bind(
        self, component: Any, position: Position, generator: Any, problem: Any
    ) -> None:
        """Bind one entering component to the prepared objects of this set."""
        self.store.bind(
            component,
            position=position,
            rng=generator,
            problem=problem,
            on_external_write=self.run._on_external_write,
            notify_previous=False,
            on_set_params=self.run._on_set_params,
            on_set_params_check=self.run._check_close,
            pending=self.run,
        )


class _Runtime:
    """Run one optimization node over a component tree.

    Parameters
    ----------
    root : Optimizer
        Root optimization component; it must carry the ``"optimization"`` role.
        The runtime creates the optimization object that holds the collections
        this node publishes.
    problem : Problem
        Problem the root optimization evaluates.
    evaluator : Evaluator
        Backend the evaluation record submits to and collects from.
    seed : int, sequence of int, or None, optional
        Seed of the run's stream table.
    namespace : str, optional
        External-ID namespace of the evaluation record; a fresh one per run instance
        when
        omitted.  It is an identifier only and takes no part in a plan's logical
        identity.
    failed_trial_results : str, optional
        Accepted result-mode name, either ``"reproducible"`` or ``"budget"``.
        In both modes delivered rows of a failed trial are recovered under
        fresh candidate IDs when a retry uses a different plan; ``"budget"`` is
        refused for a refilling run.
    trace : bool, optional
        Whether the role boundary keeps a trace of every call.  The trace is
        append-only: a rolled-back trial leaves the records it wrote in place.
    callbacks : CallbackManager, optional
        Manager that receives the run's events; a fresh one when omitted.
    record : sequence of str, mapping, or None, optional
        Tables of the optimization's owned history.  A sequence records the
        outermost optimization only; a mapping maps position strings or
        ``re.compile(...)`` patterns (matched with ``fullmatch``) to table
        sequences, first key wins, and refuses unused keys.  ``None`` and an
        empty sequence record no history.
    portable_checkpointing : bool, optional
        Whether the run must be able to write a portable checkpoint.  When
        true, a component that declares ``state.checkpointable=False`` is
        refused at construction and at the commit point.

    Raises
    ------
    ConfigurationError
        If ``root`` does not carry the ``"optimization"`` role, or if
        ``portable_checkpointing`` is true and a component of the initial tree
        declares ``state.checkpointable=False``.
    ValidationError
        If a mode or an evaluation record option is invalid.
    """

    def __init__(
        self,
        root: Optimizer,
        problem: Any,
        evaluator: Any,
        *,
        seed: Any = None,
        namespace: str | None = None,
        failed_trial_results: str = "reproducible",
        on_rejection: str = "continue",
        trace: bool = False,
        callbacks: CallbackManager | None = None,
        record: Any = None,
        portable_checkpointing: bool = False,
        original_optimizations: dict[int, tuple[Any, Any, Position]] | None = None,
        preparation_warnings: list[Any] | None = None,
    ) -> None:
        if not _carries_optimization_role(root):
            raise ConfigurationError(
                f"a run needs a root component with the {_ROLE!r} role, "
                f"not {_component_name(root)}"
            )
        limits = _read_evaluation_limits(evaluator)
        completion, refill, failure = _mode_facts(
            root, limits.max_pending, failed_trial_results
        )
        if failure is not None:
            raise failure
        refilling = bool(refill) and limits.max_pending is not None
        self.evaluator = evaluator
        self._skipped_failure_warned = False
        self._dropped_generation_warned = False
        self._reevaluated_point_warned = False
        self._infinite_training_rows_warned = False
        self._infinite_best_side_warned = False
        self._constraint_prediction_warned = False
        self._outside_rows = {"initial": 0, "late": 0}
        self._outside_warned: set[str] = set()
        self._population_baselines: dict[int, Any] = {}
        self._external_change_warned: set[int] = set()
        self._idle: tuple[int | None, int, bool] = (None, 0, False)
        self.callbacks = CallbackManager() if callbacks is None else callbacks
        self._started = False
        self.failed_trial_results = failed_trial_results
        self.data: dict[str, Any] = {}
        self.portable_checkpointing = bool(portable_checkpointing)
        from saealib.evaluation_planner import _fidelity_planner_error

        fidelity_refusal = _fidelity_planner_error(root)
        if fidelity_refusal is not None:
            raise fidelity_refusal
        if _carries_optimization_role(root):
            if _binding_of(root) is not None:
                raise _already_bound(root, Position.root())
            from saealib.execution._composition_defaults import _ensure_comparator

            _ensure_comparator(root, problem)
        tree = build_tree(root)
        prepared = _prepare_child_comparators(tree, problem)
        tree = build_tree(root) if prepared else tree
        if refilling and _refill_planner_conflict(root):
            raise ConfigurationError(
                "a refilling root and an evaluation planner that builds "
                "fidelity_promotion plans cannot be combined"
            )
        if self.portable_checkpointing:
            refusal = _portable_checkpointing_refusal(tree)
            if refusal is not None:
                raise refusal[1]
        self.on_rejection = on_rejection
        self.seed = immutable_seed(seed)
        self.allocator = IDAllocator()
        self._run_token = object()
        hooks = _RoleHooks(allocator=self.allocator, trace=[] if trace else None)
        store = _BindingStore(hooks=hooks)
        problems_by_position = position_problems(tree, problem)
        root_problem = _explicit_problem(root)
        if root_problem is not None and root_problem is not problem:
            raise _config_error(
                Position.root(),
                "the root optimization is configured with a problem other than "
                "the problem of the run",
                "root_problem_mismatch",
                (
                    "Build the root optimization without a problem, or with the "
                    "problem of the run.",
                ),
            )
        parts = _optimization_parts(tree)
        for root_position, part in parts.items():
            for diagnostic in _required_component_diagnostics(part):
                if diagnostic.severity is Severity.ERROR:
                    raise ConfigurationError(
                        diagnostic.message,
                        code=diagnostic.code,
                        diagnostics=(diagnostic,),
                    )
            if not _problem_decided(part):
                continue
            enclosing = (
                ()
                if root_position == Position.root()
                else _enclosing_problems(tree, root_position, problems_by_position)
            )
            _check_optimization(
                part,
                store.problem_view(problems_by_position[root_position]),
                enclosing,
                warnings_out=preparation_warnings,
            )
        _check_initial_budgets(tree, problems_by_position, decided_only=True)
        self._record = _parse_record(tree, record)
        self._histories: list[_HistoryEntry] = []
        self._original_optimizations = (
            {} if original_optimizations is None else original_optimizations
        )
        self._replacement_copies: dict[int, _KnownCopy] = {}
        self._own_components: dict[int, Callable[[], Any]] = {}
        streams = _RandomStreams(seed)
        self._problem_counts: Any = weakref.WeakKeyDictionary()
        self._total_count = _ProblemCount()
        ledger = _EvaluationLedger(
            evaluator,
            problem,
            namespace=(f"run-{uuid.uuid4().hex}" if namespace is None else namespace),
            max_pending=limits.max_pending,
            max_reserved_fe=limits.max_reserved_fe,
            max_reserved_cost=limits.max_reserved_cost,
            timeout=limits.timeout,
            retry_limit=limits.retry_limit,
            on_failure=limits.on_failure,
            counts=self._problem_counts,
            total_count=self._total_count,
        )
        self._tables = _OptimizationTables(
            run=self,
            tree=tree,
            store=store,
            hooks=hooks,
            streams=streams,
            ledger=ledger,
        )
        self.configuration_version = 0
        self._closed = False
        self._close_requested = False
        self._guarded = False
        self._fatal: BaseException | None = None
        self._sigint_deferral: _SigintDeferral | None = None
        self._closing = False
        self._records = _RecordStore()
        self._orphaned_write_targets: set[tuple[Any, str]] = set()
        self.attempt: _Attempt | None = None
        self._role_events: list[Any] = []
        self._role_event_drops = 0
        self._copy_chunks: dict[Any, int | None] = {}
        self._controllers: list[Any] = []
        self._controller_step: int | None = None
        self._commit: _CommitPoint | None = None
        try:
            self._tables._start(
                root,
                Position.root(),
                problem,
                completion=completion,
                refill=refill,
                record=self._record.get(Position.root(), ()),
            )
            if type(on_rejection) is not str or on_rejection not in _ON_REJECTION:
                raise ValidationError(
                    f"on_rejection must be 'continue' or 'stop', not {on_rejection!r}"
                )
        except BaseException:
            store.close()
            raise

    @property
    def optimization(self) -> _Optimization:
        """Return the optimization at the root of the run's tree."""
        return self._tables.optimization

    @property
    def _rows(self) -> list[Any]:
        """Return the root optimization's row queue."""
        return self.optimization._rows

    @property
    def tree(self) -> Any:
        """Return the component tree of the run's tables."""
        return self._tables.tree

    @property
    def streams(self) -> _RandomStreams:
        """Return the random stream table of the run's tables."""
        return self._tables.streams

    @property
    def store(self) -> _BindingStore:
        """Return the binding store of the run's tables."""
        return self._tables.store

    @property
    def hooks(self) -> _RoleHooks:
        """Return the role hooks of the run's tables."""
        return self._tables.hooks

    @property
    def ledger(self) -> _EvaluationLedger:
        """Return the evaluation record of the run's tables."""
        return self._tables.ledger

    @property
    def _optimizations(self) -> dict[Position, _Optimization]:
        """Return the optimizations of the run's tables by position."""
        return self._tables.optimizations

    def step(self) -> StepStatus:
        """Run one call of the runtime.

        Returns
        -------
        StepStatus
            ``ADVANCED`` when a step was published, ``WAITING`` when the trial
            stays open, and ``FINISHED`` when the run published its last step.

        Raises
        ------
        ConfigurationError
            When the run is closed (``runtime_closed``), or when this call
            reenters the runtime whose step is still running
            (``runtime_reentered``).
        EvaluationFatalError
            When the evaluation record is fatally broken; the check runs before any
            other
            work, and every later call raises it too.
        TrialRollbackError
            When a failed trial could not be restored exactly; every later call
            raises it too.
        BaseException
            Whatever a role, a handler, the ID check, the issue, the commit
            point, or the stop condition raised.  A raised trial is rolled back
            before it propagates.  An exception raised while collecting or
            acknowledging leaves the trial open, so the same exception object
            reaches the caller and the next call continues the trial.
        """
        if self._guarded:
            raise self._reentered_error()
        self._guarded = True
        failure: BaseException | None = None
        try:
            if self._closed:
                raise self._closed_error()
            if self._fatal is not None:
                raise self._fatal
            if self.ledger.fatal:
                self._raise_ledger_fatal()
            return self.optimization.step()
        except BaseException as exc:
            failure = exc
            raise
        finally:
            self._guarded = False
            if self._close_requested:
                try:
                    self._finish_close()
                finally:
                    if failure is not None and _interrupt_outranks(failure):
                        raise failure
                if isinstance(failure, TrialRollbackError) and (failure is self._fatal):
                    raise failure
                if failure is None or isinstance(failure, _CloseRequestedError):
                    raise self._closed_error() from None
                raise self._closed_error() from failure

    @property
    def fatal(self) -> bool:
        """Return whether the run reached a fatal state."""
        return self._fatal is not None

    @property
    def closed(self) -> bool:
        """Return whether `close` released the run."""
        return self._closed

    def _dispatch(self, event: Any) -> None:
        """Deliver one callback event to the registered handlers.

        The handlers run with the role context suspended and the boundary's
        active invocation cleared, so a write one makes is an external write.
        An event of a type nobody listens for costs one dictionary lookup; the
        close checks still run at the entry and the exit of the dispatch.

        Parameters
        ----------
        event : Event
            Event to deliver.
        """
        self._check_close()
        self._deliver_event(event)
        self._check_close()

    @contextlib.contextmanager
    def _callback_context(self) -> Generator[None]:
        """Suspend the role context and clear the active invocation for callbacks."""
        token = _ACTIVE_INVOCATION.set(None)
        parent_token = _PARENT_OPTIMIZATIONS.set(None)
        try:
            with _suspended_role_context():
                yield
        finally:
            _PARENT_OPTIMIZATIONS.reset(parent_token)
            _ACTIVE_INVOCATION.reset(token)

    def _deliver_event(self, event: Any) -> None:
        """Deliver one callback event without a close check.

        A caller that reports an event after the run already decided to stop
        uses this path, so the notification still runs and no further user code
        is started from it.

        Parameters
        ----------
        event : Event
            Event to deliver.
        """
        if not self.callbacks.handlers.get(type(event)):
            return
        with self._callback_context():
            self.callbacks.dispatch(event)

    def _deliver_after_publication(self, events: Iterator[Any]) -> None:
        """Deliver post-publication events, recording failures in order.

        Events are built lazily and each runs its handlers in registration
        order while the run stays open; a handler failure does not stop the
        later handlers of that event or later events.  Closing stops the next
        handler and event.  Handler exceptions, ``KeyboardInterrupt``, and a
        deferred commit interrupt join the scoped failures list in delivered result
        order; the surrounding deferral restores the handler it installed only
        if that handler is still active, then attaches later failures as notes
        and raises the first unchanged.  If a note cannot be attached, a
        warning reports the later failures without replacing the first error.
        ``SystemExit`` and ``GeneratorExit`` propagate at once, and a second
        SIGINT stops every nested deferral immediately instead of joining the
        failures.

        Parameters
        ----------
        events : iterator of Event
            Events to deliver in order.
        """
        deferral = self._sigint_deferral
        assert deferral is not None
        failures = deferral._failures
        owner = deferral._owner or deferral

        try:
            for event in events:
                self._check_close()
                handlers = self.callbacks.handlers.get(type(event))
                if not handlers:
                    continue
                with self._callback_context():
                    for handler in handlers:
                        self._check_close()
                        try:
                            handler(event)
                        except (Exception, KeyboardInterrupt) as error:
                            if owner._count >= 2:
                                raise
                            failures.append(error)
                        self._check_close()
            self._check_close()
        except _CloseRequestedError:
            if not failures:
                raise
        except (Exception, KeyboardInterrupt) as error:
            if owner._count >= 2:
                raise
            failures.append(error)

    def _take_role_events(self) -> list[Any]:
        """Take the queued role-call notifications for this delivery."""
        events, self._role_events = self._role_events, []
        return events

    def _has_handlers(self, event_type: type) -> bool:
        """Return whether a handler is registered for ``event_type``."""
        return bool(self.callbacks.handlers.get(event_type))

    def iterate(self) -> Generator[OptimizationState, None, OptimizationState]:
        """Yield the observation of every advancing publication until it ends.

        Yields
        ------
        OptimizationState
            The observation after every publication that advanced the step,
            including the publication of step 0.  A ``WAITING`` call yields
            nothing and is retried.

        Returns
        -------
        OptimizationState
            The observation of the run's last publication, carrying the reason
            the run finished.

        Raises
        ------
        BaseException
            Whatever :meth:`step` raises; it reaches the caller unchanged and
            this generator closes.  A later `iterate` call continues from the
            state the run holds.  A ``StopIteration`` raised by the stop
            condition or by a role while this generator runs reaches the
            consumer as ``RuntimeError`` chained from it, which is Python's
            rule for a generator; :meth:`run` propagates that failure.
        """
        while True:
            status = self.step()
            if status is StepStatus.ADVANCED:
                yield self.optimization._observation
            elif status is StepStatus.FINISHED:
                return self.optimization._observation

    def run(self) -> OptimizationState:
        """Run to its end and return its last observation.

        Returns
        -------
        OptimizationState
            The observation of the run's last publication.
        """
        iterator = self.iterate()
        while True:
            try:
                next(iterator)
            except StopIteration as stop:
                return stop.value

    def close(self) -> None:
        """Roll back an open trial, release owned submissions, and drop bindings."""
        if self._closing:
            return
        if self._guarded:
            self._close_requested = True
            return
        self._finish_close()

    def _finish_close(self) -> None:
        """Roll back an open trial, release every handle, and drop the bindings.

        A rollback that cannot restore every managed value is reported even
        when the cleanup that follows is interrupted: that error carries the
        restore failure as its cause and notes the interrupt, whose remaining
        handles a later close reclaims.  Without a rollback failure the saved
        interrupt is raised as the same object.
        """
        if self._closing:
            return
        walk: _HandleWalk | None = None
        rollback_error: TrialRollbackError | None = None
        try:
            self._closing = True
            walk = _HandleWalk(keep_going=True)
            try:
                if self._sigint_deferral is not None:
                    self._sigint_deferral.restore()
                self._closed = True
                self._close_requested = False
                self._copy_chunks.clear()
                failure = self._undo_attempt()
                for entry in list(self.optimization._plans.values()):
                    self.optimization._cancel_ticket(entry, walk)
                self.ledger.release_handles(walk=walk)
                if failure is not None:
                    rollback_error = _rollback_failure()
                    self._fatal = rollback_error
                    raise rollback_error from failure
            finally:
                self._records.clear()
                for optimization in self._optimizations.values():
                    optimization._rows = []
                self._controllers = []
                self._controller_step = None
                self.hooks.journal = None
                self._population_baselines.clear()
                self._external_change_warned.clear()
                self.store.close()
        finally:
            self._closing = False
            if walk is not None and walk.failure is not None:
                if rollback_error is None:
                    raise walk.failure
                _add_exception_note(
                    rollback_error,
                    f"the close was interrupted by {type(walk.failure).__name__}",
                )
                raise rollback_error

    def _closed_error(self) -> ConfigurationError:
        """Return the refusal of a closed run."""
        return ConfigurationError(
            "the runtime is closed; build a new runtime for this run",
            code=_CLOSED,
        )

    def _reentered_error(self) -> ConfigurationError:
        """Return the refusal of a call that reentered a running region."""
        return ConfigurationError(
            "a call-out of a guarded region cannot start another one",
            code=_REENTERED,
        )

    def _check_close(self) -> None:
        """Stop the running region when a call-out asked the run to close."""
        if self._close_requested or self._closed:
            raise _CloseRequestedError

    def _check_fatal(self) -> None:
        """Refuse a change on a run that is fatal or broken."""
        if self._fatal is not None:
            raise self._fatal
        if self.ledger.fatal:
            self._raise_ledger_fatal()

    def _commit_point(self) -> None:
        """Validate and apply every pending parameter change as one unit.

        The no-work check runs here, so a trial that begins with nothing to
        decide, no unevaluated row request, and nothing to evaluate pays a few
        list and flag tests and never enters the commit point.
        """
        if (
            not self._records
            and not self._controllers_due()
            and not any(
                isinstance(request, _AppendUnevaluatedRows) for request in self._rows
            )
        ):
            return
        _run_commit_point(self.optimization)

    def _controllers_due(self) -> bool:
        """Return whether the controllers decide the step that begins now."""
        return (
            bool(self._controllers)
            and self.optimization.step_index >= 1
            and self._controller_step != self.optimization.step_index
        )

    def _on_set_params(self, component: Any, changes: Any) -> None:
        """Refuse a ``set_params`` call the component's own role did not make."""
        if not _write_is_internal(component):
            raise _pending_error(component, tuple(changes), self._tables)

    def request(self, command: Any) -> None:
        """Queue one change for the next commit point.

        Parameters
        ----------
        command : SetParameter, ReplaceComponent, _AppendEvaluatedRows, or
            _AppendUnevaluatedRows
            Change the next commit point validates and applies, rows that
            already carry their values and join the next trial, or rows the
            commit point evaluates before they join it.

        Raises
        ------
        ValidationError
            If ``command`` is none of the accepted commands, if the rows of a
            row request are missing, misshaped, not numeric, or not accepted by
            the problem's space, if the values of an evaluated-row request are
            missing, misshaped, or NaN, or if a controller asks for rows while
            it decides.
        ConfigurationError
            If the run is closed (``runtime_closed``) or has finished
            (``runtime_finished``), if a change names the initializer after
            step 0 (``initializer_already_used``), if a `ReplaceComponent`
            names the root or a position that is not a place, if a
            `SetParameter` names an unplaced or unbound target, a reserved name,
            an undeclared name, or a structural value, if the published tree
            refuses rows for the target record
            (``population.accepts_injected_rows=False`` or
            ``archive.accepts_injected_rows=False``), or if the request is
            made while a commit point applies its records and is outside a
            controller's consultation (``commit_point_no_write``).
        BaseException
            The fatal error of a broken run, when the run is fatal.

        Notes
        -----
        A parameter or place change made while a step runs is taken by that
        step: inside a controller's ``decide`` it joins the running commit point
        with the controller as its source, and anywhere else in the guarded
        region it is held for the next commit point.  A change on
        a fatal run raises the fatal error and runs no rollback of its own: an
        open trial is rolled back by the next `step`, inside its guard.

        A row request is detached, converted, and validated when it is made, and it then
        waits in the run's row queue until a trial begins. The rows belong to the
        collections, problem, and budget of the root optimization. A request without
        rows changes no collection, so it is validated and not queued. A fresh trial
        fixes the head of the queue it takes before it calls anything: it takes the
        evaluated entries up to the first one that still needs its values, and a retry
        of a step takes exactly what that step's first trial took, so it allocates the
        same candidate IDs and its plan matches the one the evaluation record can
        adopt. Entries
        queued after a trial began wait for a later trial, the trial's publication
        retires exactly the range it took, and a run that finishes takes every evaluated
        entry that waits and drops the others without a charge. An unevaluated request
        is evaluated by the commit point at the start of a trial, which charges its rows
        to the budget and turns it into an evaluated entry with the IDs it allocated;
        the rows that come back with true values join the trial, and the rows that fail
        or never complete are dropped.
        """
        if not isinstance(
            command,
            (
                SetParameter,
                ReplaceComponent,
                _AppendEvaluatedRows,
                _AppendUnevaluatedRows,
            ),
        ):
            raise ValidationError(
                f"a run accepts SetParameter and ReplaceComponent requests, not "
                f"{_component_name(command)}"
            )
        self._refuse_unusable_request()
        self._refuse_finished()
        if isinstance(command, (_AppendEvaluatedRows, _AppendUnevaluatedRows)):
            rows = _owned_rows_request(self.optimization, command)
            self._refuse_unusable_request()
            if len(rows.genomes):
                self.optimization._rows = [*self.optimization._rows, rows]
            return
        self._refuse_commit_window()
        commit = self._commit
        if commit is not None:
            commit._accept_controller_command(command)
            return
        try:
            record = _accept_command(
                self, command, self._commit_source(), self._earlier
            )
        except ConfigurationError:
            if (
                isinstance(command, SetParameter)
                and (command.parsed, command.name) in self._orphaned_write_targets
            ):
                self._records.put(
                    _Record(
                        "value",
                        command.parsed,
                        command.value,
                        component=self._tables.tree.get(command.parsed),
                        name=command.name,
                        source=self._commit_source(),
                        command=command,
                        orphaned=True,
                    )
                )
                return
            raise
        self._records.put(record)

    def _keep_original_optimizations(self) -> None:
        """Map the optimizations among handed-in components to their copies."""
        tree = self._tables.tree
        for known in self._replacement_copies.values():
            original = known.original()
            if original is None or not _carries_optimization_role(original):
                continue
            with contextlib.suppress(KeyError):
                self._original_optimizations[id(original)] = (
                    original,
                    known.copied,
                    tree.position_of(known.copied),
                )

    def _refuse_finished(self) -> None:
        """Refuse a change that no later commit point would take."""
        if self.optimization._finished:
            raise ConfigurationError(
                "the run has finished "
                f"({self.optimization.finish_reason}), so the change would never "
                "take effect; create a new runtime to run with it",
                code="runtime_finished",
            )

    def _refuse_unusable_request(self) -> None:
        """Refuse a request the run cannot take, without touching an open trial.

        The stored fatal error and the evaluation record's fatal state are raised as
        they
        are; restoring an open trial is the rollback guard's work, not the
        request's.
        """
        if self._closed:
            raise self._closed_error()
        if self._fatal is not None:
            raise self._fatal
        if self.ledger.fatal:
            self.ledger._ensure_not_fatal()

    def _commit_source(self) -> str | None:
        """Return the controller a running commit point attributes to."""
        commit = self._commit
        return None if commit is None else commit.controller_source

    def _refuse_commit_window(self) -> None:
        """Refuse a held change while a commit point applies its records."""
        commit = self._commit
        if commit is not None and commit.controller_source is None:
            raise ConfigurationError(
                "a commit point is applying its records; a pending change is "
                "taken at the next commit point",
                code="commit_point_no_write",
            )

    def _earlier(self) -> list[Position]:
        """Return the accepted place positions an acceptance may rely on."""
        commit = self._commit
        if commit is None:
            return list(self._records.places())
        return commit.earlier()

    def read_pending(self, component: Any, name: str) -> Any:
        """Return the held value of one name, or the component's current value."""
        name = _exact_text(name)
        commit = self._commit
        key = _value_key(component, name)
        record = commit.lookup(key) if commit is not None else self._records.get(key)
        binding = _binding_of(component)
        position = None if binding is None else binding.position
        if record is None and name.isidentifier() and position is not None:
            place = _place_key(position.child_attribute(name))
            record = (
                commit.lookup(place) if commit is not None else self._records.get(place)
            )
        if record is None and position is not None:
            place = _place_key(position)
            owner = (
                commit.lookup(place) if commit is not None else self._records.get(place)
            )
            if owner is not None and owner.arguments:
                found, held = _construction_argument_value(owner.value, name)
                if found:
                    return _copy_recorded_value(held)
        if record is None:
            return _copy_recorded_value(getattr(component, name))
        return _copy_recorded_value(record.value)

    def write_pending(self, component: Any, name: str, value: Any) -> None:
        """Hold one value or place change for the next commit point."""
        self._refuse_unusable_request()
        self._refuse_finished()
        self._refuse_commit_window()
        record = _record_pending(self, component, name, value, self._commit_source())
        commit = self._commit
        if commit is not None:
            commit.add_operation(record)
            return
        self._records.put(record)

    def cancel_pending(self, component: Any, name: str) -> None:
        """Cancel the held change of one name, or do nothing."""
        self._refuse_unusable_request()
        self._refuse_commit_window()
        name = _exact_text(name)
        keys = [_value_key(component, name)]
        binding = _binding_of(component)
        position = None if binding is None else binding.position
        if name.isidentifier() and position is not None:
            keys.append(_place_key(position.child_attribute(name)))
        commit = self._commit
        if position is not None:
            place = _place_key(position)
            owner = (
                commit.lookup(place) if commit is not None else self._records.get(place)
            )
            if owner is not None and name in owner.arguments:
                keys.append(place)
        if commit is not None:
            for key in keys:
                commit.add_operation(key)
            return
        for key in keys:
            self._records.pop(key)

    def _optimization_for_component(self, component: Any) -> _Optimization:
        """Return the state of one bound optimizer from the run's tables."""
        return self._tables._optimization_for_component(component)

    def add_controller(self, controller: Any) -> None:
        """Register one controller the commit point consults once per step.

        Parameters
        ----------
        controller : object
            Object whose ``decide(observation)`` returns the commands the run
            applies at the commit point.  Registration order is evaluation
            order.

        Raises
        ------
        ValidationError
            If a step is running, a trial is open, or ``controller`` has no
            callable ``decide``.
        ConfigurationError
            If the run is closed (``runtime_closed``).
        """
        if self._guarded or self.optimization._trial is not None:
            raise ValidationError(
                "a controller can be added only while no step is running and "
                "no trial is open"
            )
        if self._closed:
            raise self._closed_error()
        if not callable(getattr(controller, "decide", None)):
            raise ValidationError(
                f"a controller needs a callable decide(observation), not "
                f"{_component_name(controller)}"
            )
        from saealib.component.parameters import settable_parameters
        from saealib.controller import EpsilonSchedule

        if isinstance(controller, EpsilonSchedule):
            rule_position = Position.parse("comparator.constraint_rule")
            rule = self.tree.get(rule_position)
            if rule is None or "eps_cv" not in settable_parameters(type(rule)):
                name = _component_name(rule) if rule is not None else "no rule"
                raise ConfigurationError(
                    "controller.EpsilonSchedule "
                    "writes eps_cv on comparator.constraint_rule, "
                    f"but the rule at {rule_position} ({name}) does not declare "
                    "eps_cv"
                )
        self._controllers.append(controller)

    def _defer_sigint(self) -> _SigintDeferral:
        """Return the context manager that defers the first SIGINT."""
        return _SigintDeferral(self)

    def _raise_ledger_fatal(self) -> NoReturn:
        """Roll back an open trial and raise the evaluation record's fatal error."""
        error: EvaluationFatalError | None = None
        try:
            self.ledger._ensure_not_fatal()
        except EvaluationFatalError as exc:
            error = exc
        restore_failure = self._undo_attempt(error)
        if restore_failure is not None:
            self._raise_rollback_fatal(error or restore_failure, restore_failure)
        assert error is not None
        self._fatal = error
        raise error

    def _record_fatal(self, cause: BaseException) -> EvaluationFatalError:
        """Record the fatal state of a run and return its error."""
        error = (
            cause
            if isinstance(cause, EvaluationFatalError)
            else EvaluationFatalError(
                f"the run failed with {type(cause).__name__}", self.ledger
            )
        )
        self._fatal = error
        return error

    def _warn_skipped_failure(self, error: BaseException) -> None:
        """Warn once about the first failed evaluation the run skipped."""
        if self._skipped_failure_warned:
            return
        self._skipped_failure_warned = True
        warnings.warn(
            f"an evaluation failed and was skipped: {type(error).__name__}: {error}",
            RuntimeWarning,
            stacklevel=3,
        )

    def _warn_outside_rows(self) -> None:
        """Warn once per run about rows outside the bounds, for each way in."""
        counts, self._outside_rows = self._outside_rows, {"initial": 0, "late": 0}
        messages = {
            "initial": f"{counts['initial']} initial rows lie outside the bounds",
            "late": "a row outside the bounds entered the archive during the run",
        }
        for kind, message in messages.items():
            if counts[kind] and kind not in self._outside_warned:
                self._outside_warned.add(kind)
                warnings.warn(
                    f"{message}; surrogates learn from such rows, but they are "
                    "never the answer",
                    RuntimeWarning,
                    stacklevel=3,
                )

    def _warn_without_evaluations(self) -> None:
        """Warn once per run after 100 committed steps with no new evaluation."""
        last, steps, warned = self._idle
        if warned:
            return
        charged = self._total_count.value
        steps = steps + 1 if charged == last and not self.ledger.outstanding() else 0
        if steps >= 100:
            self._idle = (charged, steps, True)
            strategy = getattr(self.optimization.root, "strategy", None)
            label = "" if strategy is None else f"{_component_name(strategy)}: "
            warnings.warn(
                f"{label}{steps} consecutive steps evaluated nothing and the run "
                "may not end; bound it with max_steps(...) or max_gen(...)",
                RuntimeWarning,
                stacklevel=3,
            )
            return
        self._idle = (charged, steps, False)

    def _enter_fatal(self, cause: BaseException) -> NoReturn:
        """Record the fatal state and raise it."""
        error = self._record_fatal(cause)
        if error is cause:
            raise error
        raise error from cause

    def _raise_rollback_fatal(
        self, trial_error: BaseException, restore_failure: BaseException
    ) -> NoReturn:
        """Record a failed rollback and raise it with both errors chained."""
        error = _rollback_failure(trial_error)
        self._fatal = error
        raise error from restore_failure

    @property
    def open_attempt(self) -> _Attempt:
        """Return the attempt of the step under way."""
        assert self.attempt is not None
        return self.attempt

    def _undo_attempt(self, error: BaseException | None = None) -> BaseException | None:
        """Undo the open attempt and return the first restore failure."""
        from saealib.component._state_snapshot import _rollback_warning_scope

        self._role_events.clear()
        self._role_event_drops += 1
        attempt = self.attempt
        if attempt is None:
            return None
        failures: list[BaseException] = []
        self.ledger.mark_left_behind(attempt.ticket_mark)
        self.hooks.journal = None
        with _rollback_warning_scope(error):
            try:
                attempt.journal.restore()
            except BaseException as exc:
                failures.append(exc)
            try:
                self.streams.restore(attempt.streams)
            except BaseException as exc:
                failures.append(exc)
            try:
                self.allocator._reset(attempt.allocator)
            except BaseException as exc:
                failures.append(exc)
        self.attempt = None
        return failures[0] if failures else None

    def _on_external_write(self, operation: _ExternalWrite) -> None:
        """Refuse a write outside a role; a change goes through ``pending``."""
        raise _pending_error(operation.component, (operation.name,), self._tables)


def _optimization_tree(tree: Any, position: Position) -> Any:
    """Return the component tree of the optimization rooted at ``position``."""
    if position == tree.root_position:
        return tree
    prefix = position.parts
    inside = [
        placed
        for placed in tree
        if len(placed.parts) >= len(prefix) and placed.parts[: len(prefix)] == prefix
    ]
    placements = [
        (
            placed,
            None if placed == position else tree.parent_of(placed),
            tree[placed],
        )
        for placed in inside
    ]
    diagnostics = [
        diagnostic
        for diagnostic in tree.diagnostics
        if isinstance(diagnostic.path, Position)
        and len(diagnostic.path.parts) >= len(prefix)
        and diagnostic.path.parts[: len(prefix)] == prefix
    ]
    return ComponentTree(tree[position], placements, diagnostics)


def _surrogate_accuracy_for(tree: Any, position: Position) -> dict[str, Any]:
    """Return the reported surrogate accuracies of one optimization subtree."""
    part = _optimization_parts(tree).get(position)
    if part is None:
        return {}
    reported: dict[str, Any] = {}
    for placed in part.positions:
        component = tree[placed]
        if getattr(component, "reports_surrogate_accuracy", False) is not True:
            continue
        accuracy = getattr(component, "last_accuracy", None)
        if accuracy is None:
            reported[str(placed)] = None
            continue
        reported[str(placed)] = SurrogateAccuracy(
            metrics=dict(getattr(accuracy, "metrics", {})),
            n_samples=int(getattr(accuracy, "n_samples", 0)),
        )
    return reported


class _Optimization:
    """One optimization node, its state, and the operations that advance it."""

    def __init__(
        self,
        run: _Runtime,
        root: Optimizer,
        position: Position,
        problem: Any,
        *,
        completion: Any,
        refill: Any,
        record: Sequence[str] | None = None,
        tables: _OptimizationTables | None = None,
    ) -> None:
        self._run = run
        self.tables = run._tables if tables is None else tables
        self.root = root
        self.position = position
        self.problem = problem
        self._advancing = False
        self._branches: list[_OptimizationTables] = []
        self._used_keys: set[tuple[Position, str | int]] = set()
        record_tables = None if record is None else tuple(record)
        self.history = None if not record_tables else History(record_tables)
        self.refill = refill
        self.completion = completion
        self._facts = problem_facts(problem)
        self._problem_checked = self.tables.problems_checked
        self.step_index = 0
        self.gen = 0
        self.decision_count = 0
        self.finish_reason: str | None = None
        self._stop_cause: str | None = None
        self._finished = False
        self._skipped_failure: BaseException | None = None
        self._generation_started: set[int] = set()
        self._stop_checked: OptimizationState | None = None
        self._stop_checked_count: int | None = None
        self._stop_result = False
        self._stop_events: list[Any] = []
        self._stop_event_drops = 0
        self._memory: dict[int, _StepMemory] = {}
        self._plans: dict[int, _Plan] = {}
        self._ticket_plans: dict[int, int] = {}
        self._row_tickets: set[int] = set()
        self._step_plans: dict[int, list[int]] = {}
        self._next_plan_key = 0
        self._orphan_ids: dict[int, dict[tuple[int, int], int]] = {}
        self._arrivals: list[_Arrival] = []
        self._seen: set[int] = set()
        self._continuation_state: dict[int, tuple[str, _PlanTicket]] = {}
        self._consumed_serial = 0
        self._trial: _Trial | None = None
        self._rows: list[Any] = []
        self._generation = 0
        self._candidates: Population | None = None
        self._translator = _EventTranslator(self)
        root_part = _optimization_parts(self.tables.tree)[position]
        attributes, declared, _first = _columns(problem, root_part)
        self._declared_names: dict[Position, frozenset[str]] = declared
        from saealib.component._shared import _shared_values

        self._shared = _shared_values(getattr(root, "_shared_values", None))
        self._versions = AccessVersions()
        population, archive, pareto_archive = _empty_collections(
            problem, attributes, self.tables.stream(position), self._run._run_token
        )
        evaluations = _empty_evaluations_archive(
            problem,
            attributes,
            self.tables.stream(position),
            self._run._run_token,
        )
        method_archives = {
            name: _empty_method_archive(
                problem,
                attributes,
                self.tables.stream(position),
                self._run._run_token,
            )
            for name in method_archive_names(root_part)
        }
        self._published = _PublishedCollections(
            population=population,
            archive=archive,
            pareto_archive=pareto_archive,
            evaluations=evaluations,
            method_archives=method_archives,
            method_archive_names=tuple(method_archives),
        )
        self._observation = self._observation_for(
            step=0,
            gen=0,
            decision_count=0,
            population=population,
            archive=archive,
            pareto_archive=pareto_archive,
            evaluations=evaluations,
            method_archives=method_archives,
            attempted=True,
        )

    def aggregate_cv(self, g: Any, x: Any) -> np.ndarray:
        """Derive aggregate constraint violations for rows of ``g`` and ``x``."""
        from saealib.execution._violation_values import aggregate_violations

        return aggregate_violations(
            getattr(self.root, "violation_aggregator", None),
            self.problem.constraints,
            g,
            x,
        )

    def _named_archive(self, name: str) -> Any:
        """Return the current working collection of one named archive."""
        source = self._trial if self._trial is not None else self._published
        if name == "main":
            return source.archive
        if name == "pareto":
            return source.pareto_archive
        if name == "evaluations":
            return source.evaluations
        if name in source.method_archives:
            return source.method_archives[name]
        return None

    def _read_named_archive(self, component: Any, name: str, path: str) -> Any:
        """Return a frozen snapshot view of one named archive."""
        collection = self._named_archive(name)
        if collection is None:
            raise ConfigurationError(
                f"{_component_name(component)} reads the named archive {name!r}, "
                "which this optimization does not hold",
                code="unknown_archive_name",
            )
        if _write_is_internal(component):
            self._versions.note_read(component, path, self.tables.hooks.journal)
        if name == "pareto":
            return ArchiveSnapshotView(_copy_collection(collection))
        return ArchiveSnapshotView(collection)

    def _write_named_archive(
        self, component: Any, name: str, path: str, rows: Any
    ) -> None:
        """Replace one method archive with an independent copy of ``rows``."""
        if name in LIBRARY_ARCHIVES:
            raise ConfigurationError(
                f"{_component_name(component)} cannot write the library archive "
                f"{name!r}; only the library updates {', '.join(LIBRARY_ARCHIVES)}",
                code="reserved_archive_name",
            )
        journal = self.tables.hooks.journal
        if journal is None or not _write_is_internal(component):
            raise ConfigurationError(
                f"{_component_name(component)} can write the archive {name!r} only "
                "inside the methods the run calls while a step runs",
                code="archive_write_outside_step",
            )
        trial = self._trial
        if trial is None:
            raise ConfigurationError(
                f"{_component_name(component)} can write the archive {name!r} only "
                "while a step runs",
                code="archive_write_outside_step",
            )
        self._versions.check_write(component, path)
        base = trial.method_archives.get(name)
        if base is None:
            base = _empty_archive_like(trial.archive)
        replacement = _archive_from_rows(base, rows, optimization=self)
        self._versions.record_write(component, path, journal)
        old = trial.method_archives.get(name, _MISSING)
        trial.method_archives[name] = replacement
        if old is _MISSING:
            journal.record_restore(
                lambda name=name: trial.method_archives.pop(name, None)
            )
        else:
            previous: Any = old
            journal.record_restore(
                lambda name=name, previous=previous: trial.method_archives.__setitem__(
                    name, previous
                )
            )

    def _refresh_collection_bounds(self, *collections: Any) -> None:
        """Recompute ``in_bounds`` of collections whose rows may have changed."""
        space = getattr(self.problem, "space", None)
        if space is None:
            return
        for collection in collections:
            if collection is None:
                continue
            changed = getattr(collection, "space", None) is not space
            if changed:
                try:
                    collection.space = space
                except AttributeError:
                    continue
            if (changed or getattr(collection, "_in_bounds_dirty", True)) and hasattr(
                collection, "_refresh_in_bounds"
            ):
                collection._refresh_in_bounds()

    def _refresh_named_bounds(self, *collections: Any) -> None:
        """Recompute named archive bounds only when the problem space changed."""
        space = getattr(self.problem, "space", None)
        if space is None:
            return
        for collection in collections:
            if collection is None:
                continue
            if getattr(collection, "space", None) is space:
                continue
            try:
                collection.space = space
            except AttributeError:
                continue
            if hasattr(collection, "_refresh_in_bounds"):
                collection._refresh_in_bounds()

    @property
    def _owns_run(self) -> bool:
        """Return whether this optimization owns the run's lifecycle."""
        return self is self._run.optimization

    @property
    def _owns_ledger(self) -> bool:
        """Return whether this optimization owns an evaluation record of its own."""
        return (
            self is self.tables.optimization
            and self.tables.ledger is not self._run.ledger
        )

    def _note_work(self) -> None:
        """Record that the open trial of this optimization did work."""
        if self._trial is not None:
            self._trial.worked = True

    def _pending_descendant_work(self) -> bool:
        """Return whether an optimization below this one has pending work."""
        prefix = self.position.parts
        for position, optimization in self.tables.optimizations.items():
            if optimization is self:
                continue
            if len(position.parts) <= len(prefix) or (
                position.parts[: len(prefix)] != prefix
            ):
                continue
            if optimization._rows:
                return True
        return False

    def _attempt_worked(self, trial: _Trial) -> bool:
        """Return whether this trial advanced in a way other than proposing rows."""
        return trial.worked or bool(self._used_keys) or self._pending_descendant_work()

    def _require_child_call(self, method: str) -> _Attempt:
        """Return the open attempt when a parent role calls this child."""
        if self._owns_run:
            raise ConfigurationError(
                f"{method} is not available on the root optimization",
                code="runtime_reentered",
            )
        caller = _require_parent_optimization(self.position, method)
        _require_below(self.position, caller, method)
        attempt = self._run.open_attempt
        if self._advancing:
            raise ConfigurationError(
                f"{self.position}: the optimization is already advancing",
                code="runtime_reentered",
            )
        return attempt

    def receive(self, x: Any, target: str = "archive") -> None:
        """Queue candidate rows for this optimization's next step."""
        _row_target(target)
        self._require_child_call("receive()")
        self._check_takes_rows(target)
        genomes = _receive_genomes(self, x)
        if not len(genomes) or self._finished:
            return
        entry = _AppendUnevaluatedRows(genomes=genomes, target=target)
        old = self._rows
        self._on_failure(lambda old=old: setattr(self, "_rows", old))
        self._rows = [*old, entry]

    def request(self, command: Any) -> None:
        """Apply a population edit command to this child optimization at once."""
        if not isinstance(command, ReplaceInPopulation):
            raise ValidationError(
                f"request() accepts ReplaceInPopulation, not {_component_name(command)}"
            )
        self._require_child_call("request()")
        self._check_takes_rows(_POPULATION_TARGET)
        self._apply_replace_in_population(command)

    def _discard_rows(self) -> None:
        """Drop this optimization's queued rows until the open step fails."""
        old = self._rows
        if not old:
            return
        self._on_failure(lambda old=old: setattr(self, "_rows", old))
        self._rows = []

    def step_once(self) -> StepStatus:
        """Advance this child optimization one step inside a parent method."""
        from saealib.component._state_snapshot import _warning_chain

        attempt = self._require_child_call("step_once()")
        if self._finished:
            self._discard_rows()
            return StepStatus.FINISHED
        with _warning_chain():
            self._advancing = True
            attempt.journal.record_restore(
                lambda old=self._stop_cause: setattr(self, "_stop_cause", old)
            )
            token = _PARENT_OPTIMIZATIONS.set(None)
            try:
                self._ensure_problem_checked()
                if self._trial is None:
                    self._resume_published_retries()
                    opened = self._open_trial()
                    if opened is not None:
                        return opened
                while True:
                    status = self._advance()
                    if status is not StepStatus.WAITING:
                        return status
            except _PollFailureError as failure:
                if attempt.failure is None:
                    attempt.failure = failure.error
                raise failure.error from None
            except BaseException as exc:
                if attempt.failure is None:
                    attempt.failure = exc
                raise
            finally:
                self._advancing = False
                _PARENT_OPTIMIZATIONS.reset(token)

    def _ensure_problem_checked(self) -> None:
        """Check this optimization and its components against its problem once."""
        if self._problem_checked:
            return
        tree = self.tables.tree
        parts = _optimization_parts(tree)
        part = parts.get(self.position)
        if part is None or tree.get(self.position) is not self.root:
            raise ConfigurationError(
                f"{self.position}: the optimization is no longer placed in its tree",
                code="component_unbound",
            )
        problems = position_problems(tree, self.tables.optimization.problem)
        _check_optimization(
            part,
            self.tables.store.problem_view(self.problem),
            _enclosing_problems(tree, self.position, problems),
        )
        self._problem_checked = True

    def _on_failure(self, restore: Any) -> None:
        """Register what puts this optimization back when the open step fails."""
        if self.tables.outlives_step and self._run.attempt is not None:
            self._run.open_attempt.journal.record_restore(restore)

    def _close_branches(self) -> None:
        """Close the nested optimizations and clear the used keys."""
        branches, self._branches = self._branches, []
        self._used_keys.clear()
        for tables in branches:
            tables._close()

    def _undo_trial(self, trial: _Trial) -> None:
        """Put back the bookkeeping one optimization's trial took."""
        self._close_branches()
        self._trial = None
        for arrival in self._arrivals[trial.arrivals :]:
            self._seen.discard(id(arrival))
        del self._arrivals[trial.arrivals :]
        self._refresh_plan_views()
        if trial.memory_created and not trial.memory.proposed:
            self._memory.pop(trial.step, None)
        self._consumed_serial = trial.consumed_serial
        self._stop_cause = trial.stop_cause
        self._translator.clear_trial()

    def step(self) -> StepStatus:
        """Advance one trial of this optimization and publish what it finished."""
        from saealib.component._state_snapshot import _warning_chain

        if self._finished:
            return StepStatus.FINISHED
        with _warning_chain():
            try:
                if self._trial is None:
                    self._resume_published_retries()
                    opened = self._open_trial()
                    if opened is not None:
                        return opened
                return self._advance()
            except _PollFailureError as failure:
                raise failure.error
            except BaseException as exc:
                restore_failure = self._run._undo_attempt(exc)
                if restore_failure is not None:
                    if self._run._close_requested or isinstance(
                        exc, _CloseRequestedError
                    ):
                        error = _rollback_failure()
                        self._run._fatal = error
                        raise error from restore_failure
                    self._run._raise_rollback_fatal(exc, restore_failure)
                if self._run._fatal is None and self.tables.ledger.fatal:
                    self._run._enter_fatal(exc)
                raise

    @property
    def finished(self) -> bool:
        """Return whether the optimization published its last step."""
        return self._finished

    @property
    def open_step(self) -> int | None:
        """Return the step whose trial is open, or ``None``."""
        return None if self._trial is None else self._trial.step

    @property
    def plans(self) -> tuple[_Plan, ...]:
        """Return every outstanding plan, in issue order."""
        return tuple(self._plans[key] for key in sorted(self._plans))

    @property
    def observation(self) -> OptimizationState:
        """Return the observation of the optimization's last publication."""
        return self._observation

    @property
    def published(self) -> _PublishedCollections:
        """Return the collections the optimization publishes for its node."""
        return self._published

    @property
    def waiting_on(self) -> str | None:
        """Return what the run waits for, or ``None``.

        Returns
        -------
        str or None
            ``"evaluations"`` while the open trial waits for its own plan or
            while a refilling run has a published plan still to deliver;
            ``"orphans"`` when the open trial's own plan is complete and only
            the released records of a budget-mode step are outstanding;
            ``None`` otherwise.
        """
        trial = self._trial
        if self._refilling_run and self._outstanding(trial):
            return "evaluations"
        if trial is None:
            return None
        entry = self._plan_of(trial)
        if entry is not None and not self._own_complete(trial, entry):
            return "evaluations"
        if not self._step_records_complete(trial):
            return "orphans"
        return None

    def orphan_ids(self, step: int) -> dict[tuple[int, int], int]:
        """Return the archived candidate ID of each kept row of ``step``.

        Parameters
        ----------
        step : int
            Step that proposed the released records whose rows were kept.

        Returns
        -------
        dict
            One ``(request_id, candidate_id)`` entry per kept row, holding the
            candidate ID the row carries in the published archive.
        """
        return dict(self._orphan_ids.get(step, {}))

    def _on_role_call(self, event: Any) -> None:
        """Translate one role call into the callback event it publishes.

        A role event is published when the role runs, so a failed attempt that
        called a role still publishes it even though its trial rolled back.
        """
        self._translator.observe_role_call(event)
        builder = role_event_builder(event.role, event.method, event.phase)
        if builder is None:
            entry = _translation_entry(event.role, event.method, event.phase)
            if entry is None:
                return
            builder, event_types = entry
            if not any(
                self._run._has_handlers(event_type) for event_type in event_types
            ):
                return
        token = _ACTIVE_TRANSLATOR.set(None if event._role_nested else self._translator)
        try:
            translated = builder(
                self._observation,
                event.inputs,
                event.output,
                event.position,
                event.component,
            )
        finally:
            _ACTIVE_TRANSLATOR.reset(token)
        if translated is None:
            return
        if isinstance(translated, tuple):
            for item in translated:
                self._show_role_event(item)
        else:
            self._show_role_event(translated)

    def _on_role_event(self, event: Any) -> None:
        """Queue one role call for delivery when its outermost step commits."""
        self._run._role_events.append(event)

    def _show_role_event(self, event: Any) -> None:
        """Publish one translated role event, holding an initial start for its trial."""
        if isinstance(event, InitialEvaluationStartEvent) and self._trial is not None:
            self._trial.deferred_events.append(event)
            return
        self._run._dispatch(event)

    def _run_start_events(self) -> Iterator[RunStartEvent]:
        """Yield the start-of-run event once, after its step-0 initial events."""
        if not self._owns_run or self._run._started:
            return
        self._run._started = True
        yield RunStartEvent(ctx=self._observation)

    def _finish_events(self, reason: str) -> Iterator[Any]:
        """Yield the notifications of one finishing run in order."""
        self._mark_finished(reason)
        self._drop_attempts()
        yield from self._run_start_events()
        yield RunEndEvent(ctx=self._observation)
        yield from self._run._take_role_events()

    def _generation_start(self, step: int) -> None:
        """Deliver the start of step ``step`` once, before its first trial."""
        if not self._owns_run or step < 1 or step in self._generation_started:
            return
        self._run._dispatch(GenerationStartEvent(ctx=self._observation))
        self._generation_started.add(step)

    def _refuse_unstarted_empty_proposal(self, trial: _Trial) -> None:
        """Refuse an empty proposal with an empty archive or population."""
        if not self._owns_run:
            return
        if any(
            record.charged > 0
            for record in self.tables.ledger._problem_records.values()
        ):
            return
        if len(trial.archive) != 0 and len(trial.population) != 0:
            return
        if len(trial.archive) != 0 and not _in_bounds_rows(trial.archive).any():
            return
        strategy = getattr(self.root, "strategy", None)
        name = (
            _component_name(strategy)
            if strategy is not None
            else _component_name(self.root)
        )
        raise ConfigurationError(
            f"{name}: the archive or the population is empty and no candidates "
            "were proposed, and nothing has been evaluated; use an initializer, "
            "or a strategy that proposes candidates from an empty population"
        )

    def _open_trial(self) -> StepStatus | None:
        """Run the commit point and begin, propose, and issue one trial."""
        step = self.step_index
        if self._owns_run:
            self._run._commit_point()
        if step >= 1 and self._stop_holds():
            self._stop_cause = "termination"
        if (
            step >= 1
            and self._stop_cause is None
            and self._inner_optimizations_finished()
        ):
            self._stop_cause = "children_finished"
        if step >= 1 and self._stop_cause is not None and not self._refilling(step):
            return self._take_rows_and_finish(self._stop_cause)
        if self._refilling(step):
            if self._stop_cause is None:
                self._generation_start(step)
            return self._open_refill_trial(step)
        row_requests: tuple[tuple[Any, ...], ...] = ()
        if not self._owns_run:
            row_requests = self._evaluate_child_rows()
        limit = self._limit()
        declared = None if step != 0 else _initial_evaluations(self.root)
        if limit == 0 or (
            declared is not None and limit is not None and limit < declared
        ):
            self._stop_cause = "hard_max_fe"
            return self._take_rows_and_finish("hard_max_fe", row_requests)
        self._generation_start(step)
        trial = self._begin(step, self._memory.get(step), limit)
        trial.row_requests = row_requests
        self._propose(trial)
        if trial.shortfall:
            return self._finish_shortfall(trial)
        self._run._check_close()
        entry = self._plan_of(trial)
        if entry is None:
            if trial.step == 0 or self._attempt_worked(trial):
                self._publish(trial)
                return StepStatus.ADVANCED
            self._refuse_unstarted_empty_proposal(trial)
            self._stop_cause = "empty_proposal"
            self._publish(trial, finish_reason="empty_proposal")
            return self._finish("empty_proposal")
        if entry.plan.requests:
            self._issue(trial, entry)
            self._run._check_close()
        return None

    def _dispatch_deferred_events(self, trial: _Trial) -> None:
        """Publish the initial-evaluation events the trial held for its proposal."""
        events, trial.deferred_events = trial.deferred_events, []
        for event in events:
            self._run._dispatch(event)

    def _finish_shortfall(self, trial: _Trial) -> StepStatus:
        """Finish a step whose plan is over budget without evaluating the plan.

        Already evaluated rows (queued row requests or evaluations recovered
        from a failed attempt) belong to the published state, so they are
        published with the stop reason; a step that established nothing is
        rolled back without a publication.
        """
        if not trial.recovered:
            keys = tuple(
                key
                for key in self._step_plans.get(trial.step, ())
                if key != trial.plan_key
            )
            if keys:
                self._fix_step_records(trial)
                self._keep_released_rows(trial, keys)
                trial.recovered = True
        published = self.published

        def grew(left: Any, right: Any) -> bool:
            if len(left) != len(right):
                return True
            if "id" in left.schema and "id" in right.schema:
                return not np.array_equal(
                    left.get_array("id")[: len(left)],
                    right.get_array("id")[: len(right)],
                )
            return False

        carried = bool(trial.row_requests) or grew(trial.archive, published.archive)
        if carried:
            self._stop_cause = "hard_max_fe"
            self._publish(trial, finish_reason="hard_max_fe")
            return self._finish("hard_max_fe")
        return self._finish_initial_shortfall(trial)

    def _finish_initial_shortfall(self, trial: _Trial) -> StepStatus:
        """Finish on an initial shortfall without publishing a step or its events."""
        if self._owns_run:
            failure = self._run._undo_attempt()
            if failure is not None:
                error = _rollback_failure()
                self._run._fatal = error
                raise error from failure
            self._stop_cause = "hard_max_fe"
            return self._finish("hard_max_fe")
        self._undo_trial(trial)
        self._memory.pop(trial.step, None)
        self._stop_cause = "hard_max_fe"
        return self._finish("hard_max_fe")

    def _stop_holds(self) -> bool:
        """Return whether the run stops on its current observation.

        The condition is evaluated against the evaluation count the evaluation record
        holds at decision time.  Its result is reused once while both the
        published observation and that count are unchanged, and not at all once
        a stop cause is decided; a condition that raised remembers nothing.
        A reused result queues the role calls that decided it again when a
        failed attempt dropped them, so they are delivered once.
        """
        if self._stop_cause is not None:
            return False
        observation = self._observation
        count, remaining = self._current_evaluation_counts()
        events = self._run._role_events
        if self._stop_checked is observation and self._stop_checked_count == count:
            if self._stop_event_drops != self._run._role_event_drops:
                self._stop_event_drops = self._run._role_event_drops
                events.extend(self._stop_events)
            return self._stop_result
        current = observation
        if observation.fe != count or observation.remaining_fe != remaining:
            current = observation._with_evaluation_counts(count, remaining)
        queued = len(events)
        result = self.root.should_stop(current)
        self._run._check_close()
        self._stop_events = events[queued:]
        self._stop_event_drops = self._run._role_event_drops
        self._stop_checked = observation
        self._stop_checked_count = count
        self._stop_result = result
        return result

    def _current_evaluation_counts(self) -> tuple[int, int | None]:
        """Return this optimization's current evaluation count and budget left."""
        ledger = self.tables.ledger
        return (
            ledger.attempt_charged(self.problem),
            ledger.attempt_remaining_fe(self.problem),
        )

    def _inner_optimizations_finished(self) -> bool:
        """Return whether a holder without a strategy has finished children."""
        if self._has_strategy_role():
            return False
        descendants = self._descendant_optimizations()
        return bool(descendants) and all(item._finished for item in descendants)

    def _has_strategy_role(self) -> bool:
        """Return whether the root has a component carrying the strategy role."""
        strategy = getattr(self.root, "strategy", None)
        if strategy is None:
            return False
        return any(role.name == "strategy" for role in roles_of(type(strategy)))

    def _descendant_optimizations(self) -> list[_Optimization]:
        """Return the live optimizations below this one in its tree."""
        prefix = self.position.parts
        found: list[_Optimization] = []
        for position, optimization in self.tables.optimizations.items():
            if optimization is self:
                continue
            parts = position.parts
            if len(parts) > len(prefix) and parts[: len(prefix)] == prefix:
                found.append(optimization)
        found.sort(key=lambda item: item.position)
        return found

    def _take_rows_and_finish(
        self, reason: str, row_requests: tuple[tuple[Any, ...], ...] = ()
    ) -> StepStatus:
        """Finish without a proposal, publishing the evaluated rows that wait."""
        if all(isinstance(entry, _AppendUnevaluatedRows) for entry in self._rows):
            return self._finish(reason, row_requests=row_requests)
        step = self.step_index
        self._generation_start(step)
        trial = self._begin(step, self._memory.get(step), self._limit())
        trial.row_requests = row_requests
        self._publish(trial, finish_reason=reason)
        return self._finish(reason)

    def _take_last_rows(self, trial: _Trial) -> None:
        """Take every evaluated row that still waits into the closing trial.

        No later trial follows, so rows that are not evaluated are dropped
        without a charge.
        """
        memory = trial.memory
        queued, taken = self._rows, memory.rows

        def restore() -> None:
            self._rows, memory.rows = queued, taken

        self._on_failure(restore)
        self._rows = [
            entry for entry in queued if not isinstance(entry, _AppendUnevaluatedRows)
        ]
        memory.rows = len(self._rows)
        _append_evaluated_rows(self, trial, self._rows[taken:])

    def _limit(self) -> int | None:
        """Return the rows the step may add, or ``None`` without a budget."""
        return self.tables.ledger.attempt_remaining_fe(self.problem)

    def _begin(
        self,
        step: int,
        memory: _StepMemory | None,
        limit: Any,
    ) -> _Trial:
        """Create the working state of one trial and take the queued rows into it.

        The head of the row queue this trial takes is fixed before any callout:
        a fresh trial takes the evaluated entries at the head, up to the first
        entry that still needs its values, and a retry takes the number that
        step's first trial took, so it allocates the same candidate IDs and its
        plan matches the one the evaluation record can adopt.  The count joins the step
        memory only once the trial is registered, so an attempt that fails before
        that leaves none behind and its next attempt takes the head again.  The
        rows enter the trial's copies through the run's allocator and `_intake`,
        the trial's rollback discards them and rewinds their IDs, and its
        publication retires exactly the range it took.  With an empty head the
        trial runs no row work, so a run without row requests calls no user code
        here.
        """
        created = memory is None
        if created:
            memory = _StepMemory()
            self._memory[step] = memory
        rows = _queued_row_count(self) if memory.rows is None else memory.rows
        if self._owns_run:
            assert self._run.attempt is None
            attempt = _Attempt(
                journal=_TrialJournal(),
                streams=self.tables.streams.snapshot(),
                allocator=self._run.allocator.next_value,
                ticket_mark=self.tables.ledger.ticket_mark,
            )
            self._run.attempt = attempt
            self.tables.hooks.journal = attempt.journal
        else:
            attempt = self._run.open_attempt
        published = self.published
        evaluations = published.evaluations
        if evaluations is not None:
            base = len(evaluations)
            journal = self.tables.hooks.journal
            if journal is not None:
                journal.record_restore(
                    lambda evaluations=evaluations, base=base: _restore_evaluations(
                        evaluations, base
                    )
                )
        space = getattr(self.problem, "space", None)
        trial = _Trial(
            step=step,
            start_gen=self.gen,
            start_fe=self.tables.ledger.attempt_charged(self.problem),
            limit=limit,
            memory=memory,
            population=_copy_collection(published.population),
            archive=_copy_collection(published.archive),
            pareto_archive=_copy_collection(published.pareto_archive),
            evaluations=evaluations,
            method_archives={
                name: (
                    value
                    if getattr(value, "space", None) is space
                    else _copy_collection(value)
                )
                for name, value in published.method_archives.items()
            },
            consumed_serial=self._consumed_serial,
            stop_cause=self._stop_cause,
            memory_created=created,
            arrivals=len(self._arrivals),
        )
        self._trial = trial
        self._translator.set_trial(trial)
        self._on_failure(lambda trial=trial: self._undo_trial(trial))
        self._refresh_named_bounds(
            trial.population,
            trial.archive,
            trial.pareto_archive,
            trial.evaluations,
            *trial.method_archives.values(),
        )
        memory.rows = rows
        if rows:
            _append_evaluated_rows(self, trial, self._rows[:rows])
        return trial

    def _progress(self) -> Progress:
        """Return the counters of this optimization as they stand now."""
        trial = self._trial
        step = self._observation.step if trial is None else trial.step
        return Progress(
            step=step,
            fe=self.tables.ledger.attempt_charged(self.problem),
            decision_count=self.decision_count,
            gen=self.gen + (0 if trial is None else trial.inner_generations),
            _max_fe=_known_max_fe(
                getattr(self.root, "termination", None), self.problem
            ),
        )

    def _propose(self, trial: _Trial) -> None:
        """Call the root for the trial's proposal and check it."""
        memory = trial.memory
        if trial.limit is _UNDECIDED:
            trial.limit = self._limit()
        memory.proposed = True
        role = "initialize" if trial.step == 0 else "propose"
        method = getattr(self.root, role)
        try:
            proposal = self._parent_call(
                lambda: method(
                    trial.population,
                    trial.archive,
                    trial.pareto_archive,
                    limit=trial.limit,
                )
            )
            if not isinstance(proposal, Proposal):
                raise ValidationError(
                    f"the root component returned {_component_name(proposal)} from "
                    f"role "
                    f"{_ROLE!r} method {role!r}; it must return a strategy.Proposal"
                )
            candidates = proposal.candidates
            if not isinstance(candidates, Population) or "id" not in candidates.schema:
                raise ValidationError(
                    "the root component's proposal carries candidates without a "
                    "candidate ID column"
                )
            _assign_ids(
                self.tables.hooks, (self.position, _ROLE, role), [candidates], False
            )
            if (
                self._refilling(trial.step)
                and proposal.plan.completion_rule == "fidelity_promotion"
            ):
                raise ConfigurationError(
                    "a refilling root cannot issue a plan whose completion rule is "
                    "fidelity_promotion"
                )
            if len(proposal.plan.requests) > 1 and any(
                request.replicates > 1 for request in proposal.plan.requests
            ):
                raise ValidationError(
                    "a plan with several requests cannot carry replicated requests"
                )
            plan = self._plan_for(trial, proposal.plan)
            _require_plan_rows(plan, candidates, role)
            if trial.limit is not None and plan.requests:
                unmatched = self._unmatched_plan_rows(
                    plan, candidates, self.tables.ledger_step
                )
                remaining = self.tables.ledger.remaining_fe(self.problem)
                if remaining is not None and unmatched > int(remaining):
                    trial.shortfall = True
        except BaseException:
            self._dispatch_deferred_events(trial)
            raise
        if trial.shortfall:
            return
        for event in trial.deferred_events:
            if trial.step == 0 and "x" in candidates.schema:
                event.candidates_x = borrow_array(np.asarray(candidates.get_array("x")))
        self._dispatch_deferred_events(trial)
        if not plan.requests and not len(candidates):
            trial.generations = proposal.generations
            return
        entry = self._register(trial, plan, proposal, candidates)
        trial.plan_key = entry.key

    def _plan_for(self, trial: _Trial, plan: EvaluationPlan) -> EvaluationPlan:
        """Return the plan to issue, with the step's remembered chunk count.

        Eligibility is structural, so a retry that returns an eligible plan is
        split with the count its first attempt decided whatever the current
        capacity.  A replicated request is split over its rows, and every part
        keeps all replicates.
        """
        _refuse_plan_fidelity(plan)
        for request in plan.requests:
            self.tables.ledger._estimated_cost(request)
        memory = trial.memory
        if memory.chunks is _UNDECIDED:
            memory.chunks = self._first_chunk_count(plan)
        chunks = memory.chunks
        if chunks is None or not self._splittable(plan):
            return plan
        return _split_plan(plan, int(chunks))

    def _splittable(self, plan: EvaluationPlan) -> bool:
        """Return whether a plan is a candidate for splitting.

        A plan is splittable when one request meets the batch conditions, and
        either the pending limit or a positive reserved-row limit applies.
        """
        ledger = self.tables.ledger
        if (
            ledger.max_pending is None
            and (ledger.max_reserved_fe is None or ledger.max_reserved_fe <= 0)
        ) or len(plan.requests) != 1:
            return False
        if plan.completion_rule == "fidelity_promotion":
            return False
        request = plan.requests[0]
        if len(request.candidate_ids) <= 1:
            return False
        return plan.completion_rule == "all_requests_completed"

    def _first_chunk_count(self, plan: EvaluationPlan) -> int | None:
        """Return the chunk count the first attempt of the step decided.

        A retry creates a ``solve()`` or ``branch()`` copy anew, while the
        requests of the failed attempt still use capacity.  The run therefore
        remembers the count of a copy's step until the outer step publishes, so
        that the retry divides the rows alike and adopts the computed ones.
        """
        path = self.tables.copy_path
        if path is None:
            return self._chunk_count(plan)
        key = (path, self.position, self.step_index)
        decided = self._run._copy_chunks
        if key not in decided:
            decided[key] = self._chunk_count(plan)
        return decided[key]

    def _chunk_count(self, plan: EvaluationPlan) -> int | None:
        """Return how many chunks the first attempt of the step splits into.

        A positive reserved-row limit caps each chunk at that many rows, also
        when the pending capacity alone would choose fewer chunks.
        """
        if not self._splittable(plan):
            return None
        ledger = self.tables.ledger
        rows = len(plan.requests[0].candidate_ids)
        chunks: int | None = None
        if ledger.max_pending is not None:
            capacity = ledger.max_pending - ledger.outstanding()
            if capacity >= 1:
                chunks = rows if capacity == 1 else min(capacity, rows)
        reserved = ledger.max_reserved_fe
        if reserved is not None and reserved > 0:
            reserved_chunks = -(-rows // reserved)
            chunks = reserved_chunks if chunks is None else max(chunks, reserved_chunks)
        return chunks

    def _register(
        self,
        trial: _Trial,
        plan: EvaluationPlan,
        proposal: Proposal,
        candidates: Population,
    ) -> _Plan:
        """Record one plan of the trial in the run's plan collection."""
        key = self._next_plan_key
        self._next_plan_key += 1
        chunks = trial.memory.chunks
        snapshot = _copy_collection(candidates)
        for name in candidates.schema:
            if name == "id":
                continue
            if not candidates._data[name].flags.writeable:
                snapshot._data[name].setflags(write=False)
        decision_count = self.decision_count
        if trial.step >= 1 and plan.requests:
            decision_count += 1
        decision_gen = 0
        decision_fe = 0
        if trial.step >= 1:
            decision_gen = trial.start_gen + int(proposal.generations)
            decision_fe = trial.start_fe
        entry = _Plan(
            key=key,
            step=trial.step,
            candidates=snapshot,
            predictions=proposal.predictions,
            plan_state=proposal.plan_state,
            chunks=None if chunks is _UNDECIDED or chunks is None else int(chunks),
            plan=plan,
            generations=proposal.generations,
            scores=proposal.scores,
            decision_count=decision_count,
            decision_gen=decision_gen,
            decision_fe=decision_fe,
        )
        self._plans[key] = entry
        self._step_plans.setdefault(trial.step, []).append(key)
        return entry

    def _issue(self, trial: _Trial, entry: _Plan) -> None:
        """Issue the trial's plan, adopting records a retry already started."""
        plan = entry.plan
        candidates = entry.candidates
        ledger_step = self.tables.ledger_step
        adopt = self._adoptable(plan, candidates, ledger_step)
        try:
            ticket = self.tables.ledger.issue(
                plan,
                candidates,
                owner=self.position,
                step=ledger_step,
                problem=self.problem,
                adopt=adopt or None,
                aggregate=getattr(self.root, "violation_aggregator", None),
            )
        except BaseException as exc:
            ticket = getattr(exc, "ticket", None)
            if ticket is not None:
                self._attach(entry, ticket)
            raise
        self._attach(entry, ticket)

    def _left_behind_record(self, identity: str | None) -> _Request | None:
        """Return the earliest adoptable left-behind record for one identity."""
        for record in self.tables.ledger.lookup(identity):
            if not record.ticket.left_behind:
                continue
            if (
                self.tables.ledger.on_failure == "raise"
                and record.state is _RequestState.CLOSED
                and record.final_produced
                and self._record_failed(record)
            ):
                continue
            return record
        return None

    def _unmatched_plan_rows(
        self,
        plan: EvaluationPlan,
        candidates: Population,
        step: int,
    ) -> int:
        """Return the row count of requests that are not already adoptable."""
        ledger = self.tables.ledger
        identities = ledger.identities(
            plan,
            candidates,
            owner=self.position,
            step=step,
            problem=self.problem,
        )
        total = 0
        identity_index = 0
        for request in plan.requests:
            rows = len(request.candidate_ids)
            for _ in range(request.replicates):
                identity = identities[identity_index]
                identity_index += 1
                if rows and self._left_behind_record(identity) is None:
                    total += rows
        return total

    def _adoptable(
        self,
        plan: EvaluationPlan,
        candidates: Population,
        step: int,
    ) -> list[_Request]:
        """Return the earliest left-behind record of each request's identity."""
        records: list[_Request] = []
        for identity in self.tables.ledger.identities(
            plan,
            candidates,
            owner=self.position,
            step=step,
            problem=self.problem,
        ):
            record = self._left_behind_record(identity)
            if record is not None:
                records.append(record)
        return records

    def _record_failed(self, record: _Request) -> bool:
        """Return whether a final record reports a failed or cancelled result."""
        for arrival in reversed(record.arrivals):
            if arrival.final and arrival.record is record:
                return arrival.block_status in {
                    EvaluationStatus.FAILED,
                    EvaluationStatus.CANCELLED,
                }
        return record.last_status in {
            EvaluationStatus.FAILED,
            EvaluationStatus.CANCELLED,
        }

    def _attach(self, entry: _Plan, ticket: _PlanTicket) -> None:
        """Record the submission of one plan in both directions."""
        entry.ticket = ticket
        self._ticket_plans[id(ticket)] = entry.key

    def _plan_of(self, trial: _Trial) -> _Plan | None:
        """Return the plan entry the trial proposes with."""
        key = trial.plan_key
        return None if key is None else self._plans.get(key)

    def _plan_for_ticket(self, ticket: _PlanTicket) -> _Plan | None:
        """Return the plan entry one submission belongs to."""
        key = self._ticket_plans.get(id(ticket))
        return None if key is None else self._plans.get(key)

    def _arrival_plan(self, arrival: _Arrival) -> _Plan | None:
        """Return the plan entry one delivered result belongs to."""
        ticket = _arrival_ticket(arrival)
        return None if ticket is None else self._plan_for_ticket(ticket)

    def _arrival_owner(self, arrival: _Arrival) -> _Optimization | None:
        """Return the optimization one delivered result belongs to."""
        ticket = _arrival_ticket(arrival)
        if ticket is None or (
            id(ticket) not in self._ticket_plans and id(ticket) not in self._row_tickets
        ):
            return None
        owner = self.tables.position_owners.get(ticket.owner)
        return None if owner is None else self.tables.optimizations.get(owner)

    def _advance(self) -> StepStatus:
        """Collect, deliver, and publish the open trial."""
        trial = self._trial
        assert trial is not None
        if self._refilling(trial.step):
            return self._advance_refill(trial)
        while True:
            self._run._check_close()
            entry = self._plan_of(trial)
            assert entry is not None
            own = self._own_complete(trial, entry)
            if own:
                self._fix_step_records(trial)
                if not self._next_arrivals() and self._step_records_complete(trial):
                    status = self._deliver(trial, entry)
                    if status is not None:
                        return status
                    continue
            if self._next_arrivals():
                brought = self._receive(trial)
            else:
                try:
                    self.tables.ledger.poll(wait=False)
                except BaseException as exc:
                    if self.tables.ledger.fatal:
                        raise
                    failure = self._poll_failure(trial, exc)
                    if failure is not None:
                        raise failure
                    continue
                self._run._check_close()
                brought = self._receive(trial)
            self._continue_plan(trial, entry)
            if not own and self._partial_ready(trial, entry, brought):
                status = self._deliver(trial, entry)
                if status is not None:
                    return status
                continue
            if brought or (own and self._step_records_complete(trial)):
                continue
            try:
                time.sleep(0.001)
            except BaseException as exc:
                raise _PollFailureError(exc) from exc
            return StepStatus.WAITING

    def _partial_ready(self, trial: _Trial, entry: _Plan, brought: bool) -> bool:
        """Return whether a non-final delivery of the trial's plan is due."""
        if not self._partial_allowed(entry) or not brought:
            return False
        prefix = self._plan_prefix(entry)
        if self._final_ready(entry, prefix):
            return False
        cursor = trial.delivered.get(entry.key)
        start = 0 if cursor is None else cursor.arrivals
        return len(prefix) > start

    def _partial_allowed(self, entry: _Plan) -> bool:
        """Return whether one plan may be delivered before it is complete."""
        return (
            self.completion == "partial_allowed"
            and len(entry.request_groups()) == 1
            and not entry.promotion
            and not entry.replicate
        )

    def _poll_failure(
        self, trial: _Trial, exc: BaseException
    ) -> _PollFailureError | None:
        """Handle a failure a poll raised and return the one to keep waiting on.

        A submission failure of a plan the trial does not own belongs to that
        plan's records: the evaluation record recorded its terminal delivered result,
        so the poll is
        retried and the delivered results are drained before any delivery is decided.  A
        submission failure of the trial's own plan propagates so the trial is
        rolled back.  An interrupt is a poll failure like any other: the caller
        sees the same object and the trial stays open, and nothing reads the
        exception for the submission a submission failure leaves behind.
        """
        if not isinstance(exc, Exception):
            return _PollFailureError(exc)
        ticket = getattr(exc, "ticket", None)
        if ticket is None:
            return _PollFailureError(exc)
        entry = self._plan_for_ticket(ticket)
        if entry is None:
            return _PollFailureError(exc)
        if entry is self._plan_of(trial):
            raise exc
        return None

    def _own_plans(self, step: int | None = None) -> list[_Plan]:
        """Return the plans whose delivered results this optimization reads."""
        if step is None and self._trial is not None and not self._refilling_run:
            step = self._trial.step
        if step is not None:
            keys = self._step_plans.get(step, ())
            return [self._plans[key] for key in keys if key in self._plans]
        return list(self._plans.values())

    def _next_arrivals(self) -> list[_Arrival]:
        """Return the next unseen poll group in the evaluation record log."""
        arrivals: list[_Arrival] = []
        poll_index: int | None = None
        tickets = [ticket for entry in self._own_plans() for ticket in entry.tickets]
        for arrival in self.tables.ledger.logged_arrivals(tickets):
            if id(arrival) in self._seen:
                continue
            if self._arrival_plan(arrival) is None:
                continue
            if poll_index is None:
                poll_index = arrival.poll_index
            elif arrival.poll_index != poll_index:
                break
            arrivals.append(arrival)
        return arrivals

    def _active_plan_arrival(self, arrival: _Arrival) -> bool:
        """Return whether *delivered result* belongs to an active plan of this trial."""
        entry = self._arrival_plan(arrival)
        if entry is None or entry.ignored:
            return False
        trial = self._trial
        if trial is not None:
            if not self._refilling(trial.step) and entry.key != trial.plan_key:
                return False
            if (
                self._refilling(trial.step)
                and not entry.published
                and entry.key != trial.plan_key
            ):
                return False
        if self._is_orphan(trial, entry):
            return False
        ticket = _arrival_ticket(arrival)
        return not (ticket is not None and ticket is entry.continuation_ticket)

    def _handle_arrival_failure(
        self, arrival: _Arrival, *, active: bool
    ) -> BaseException | None:
        """Warn for a skipped delivered result, record its first error, or return it."""
        if not active:
            return None
        ledger = self.tables.ledger
        error = _arrival_failure_error(arrival)
        if error is None:
            return None
        if ledger.on_failure == "skip" and isinstance(error, Exception):
            if self._skipped_failure is None and len(self.published.archive) == 0:
                self._skipped_failure = error
            self._run._warn_skipped_failure(error)
            return None
        return error

    def _receive(self, trial: _Trial) -> bool:
        """Incorporate this optimization's next unseen delivered result group."""
        arrivals = self._next_arrivals()
        brought = False
        failure: BaseException | None = None
        for arrival in arrivals:
            self._consumed_serial = max(self._consumed_serial, arrival.serial)
            if self._incorporate(arrival):
                brought = True
            error = self._handle_arrival_failure(
                arrival, active=self._active_plan_arrival(arrival)
            )
            if error is not None and failure is None:
                failure = error
        self._refresh_plan_views()
        self._record_evaluations(trial)
        if failure is not None:
            raise failure
        return brought

    def _evaluate_queued_rows(
        self,
        tickets: list[Any],
        *,
        on_issue: Any = None,
    ) -> list[Any]:
        """Return a new queue with every unevaluated entry evaluated."""
        initial = self._rows
        queue: list[Any] = []
        for entry in initial:
            if isinstance(entry, _AppendUnevaluatedRows):
                before = len(tickets)
                try:
                    entry = self._evaluate_row_entry(entry, tickets, on_issue=on_issue)
                finally:
                    self._row_tickets.update(id(ticket) for ticket in tickets[before:])
                if entry is None:
                    continue
            queue.append(entry)
        return [*queue, *self._rows[len(initial) :]]

    def _evaluate_row_entry(
        self,
        entry: Any,
        tickets: list[Any],
        *,
        on_issue: Any = None,
    ) -> Any:
        """Evaluate one queued row request and return its evaluated entry."""
        ledger = self.tables.ledger
        row_count = len(entry.genomes)
        saved_allocator = self._run.allocator.next_value
        ids = self._run.allocator.allocate(row_count)
        rows_owner = self.published.population.empty_like(capacity=row_count)
        rows_owner._extend_internal(
            {"id": ids, "genomes": entry.genomes}, preserve_ids=True
        )
        plan = _split_request(
            self,
            ids,
            {ORIGIN_KIND_METADATA: ORIGIN_KIND_APPENDED_ROWS},
        )
        adopt = self._adoptable(plan, rows_owner, self.tables.ledger_step)
        adopted_rows = sum(len(record.candidate_ids) for record in adopt)
        new_rows = row_count - adopted_rows
        hold = None
        if new_rows:
            try:
                hold = ledger.hold_budget(new_rows, problem=self.problem)
            except BudgetExhaustedError:
                self._run.allocator._reset(saved_allocator)
                warnings.warn(
                    f"a row request of {row_count} rows needs more than the remaining "
                    f"evaluation budget of {ledger.remaining_fe(self.problem)} rows; "
                    "it is dropped",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return None
        try:
            if on_issue is not None:
                on_issue()
            _issue_and_wait(
                self,
                plan,
                rows_owner,
                owner=self.position,
                hold=hold,
                tickets=tickets,
                apply=lambda arrival: _apply_row_arrival(self, rows_owner, arrival),
                adopt=adopt or None,
            )
            outcome = _outcome(rows_owner, ids)
        finally:
            if hold is not None and not ledger.fatal:
                ledger.release(hold)
        kept = outcome.candidate_ids
        dropped = row_count - len(kept)
        if dropped:
            warnings.warn(
                f"{dropped} of {row_count} rows of a row request did not complete "
                "and are dropped",
                RuntimeWarning,
                stacklevel=2,
            )
        if not len(kept):
            return None
        return _AppendEvaluatedRows(
            genomes=rows_owner.genomes.take(rows_for(rows_owner, kept)),
            f=outcome.f,
            g=outcome.g,
            cv=outcome.cv,
            target=entry.target,
            candidate_ids=kept,
        )

    def _evaluate_child_rows(self) -> tuple[tuple[Any, ...], ...]:
        """Evaluate this child's queued rows and return their event payloads."""
        if not any(isinstance(entry, _AppendUnevaluatedRows) for entry in self._rows):
            return ()
        old = self._rows
        self._on_failure(lambda old=old: setattr(self, "_rows", old))
        tickets: list[Any] = []
        queue = self._evaluate_queued_rows(tickets)
        self._rows = queue
        return tuple(_request_payloads(self, tickets))

    def _own_complete(self, trial: _Trial, entry: _Plan) -> bool:
        """Return whether every delivered result the plan needs was incorporated."""
        return self._final_ready(entry, self._plan_prefix(entry))

    def _parent_call(self, call: Any) -> Any:
        """Run one parent method with its context and failure propagation."""
        token = _PARENT_OPTIMIZATIONS.set(self)
        try:
            with _activating(self):
                result = call()
        except BaseException as exc:
            failure = self._run.open_attempt.failure
            if failure is not None and exc is not failure:
                raise failure from None
            raise
        finally:
            _PARENT_OPTIMIZATIONS.reset(token)
        failure = self._run.open_attempt.failure
        if failure is not None:
            raise failure
        if self._trial is not None:
            self._refresh_collection_bounds(
                self._trial.population,
                self._trial.archive,
                self._trial.pareto_archive,
            )
            self._refresh_named_bounds(
                self._trial.evaluations,
                *self._trial.method_archives.values(),
            )
        return result

    def _apply(self, trial: _Trial, results: ProposalResults) -> None:
        """Call the root's ``apply_results`` once and keep the next population."""
        from saealib.strategy._direct import _require_next_population

        population = trial.population
        result = self._parent_call(
            lambda: self.root.apply_results(
                results,
                population,
                trial.archive,
                trial.pareto_archive,
            )
        )
        next_population = _require_next_population(self.root, result, population)
        if next_population is not population:
            trial.population = next_population
        self._refresh_collection_bounds(
            trial.population,
            trial.archive,
            trial.pareto_archive,
        )
        self._refresh_named_bounds(
            trial.evaluations,
            *trial.method_archives.values(),
        )
        self._run._check_close()

    def _deliver(self, trial: _Trial, entry: _Plan) -> StepStatus | None:
        """Deliver what arrived of the plan and publish the step when it is final."""
        prefix = self._plan_prefix(entry)
        cursor = trial.delivered.setdefault(entry.key, _Cursor())
        new = prefix[cursor.arrivals :]
        final = self._final_ready(entry, prefix)
        written = self._write_delivery(trial, entry, new)
        cursor.arrivals = len(prefix)
        cursor.rows |= written
        results = self._plan_results(trial, entry, written, cursor.rows, final)
        trial.arrived = set(written)
        self._refresh_plan_views()
        if trial.step == 0 and final and self._owns_run:
            self._dispatch_initial_requests(trial)
        self._apply(trial, results)
        if not final:
            return None
        trial.finished.add(entry.key)
        if self._plan_budget_refused(entry):
            self._stop_cause = "hard_max_fe"
            self._publish(trial, finish_reason="hard_max_fe")
            return self._finish("hard_max_fe")
        self._publish(trial)
        return StepStatus.ADVANCED

    def _plan_budget_refused(self, entry: _Plan) -> bool:
        """Return whether the hard budget refused a row of one plan's requests.

        Only the primary submission (the requests the strategy proposed) is read.  A
        request in the continuation submission promotes rows whose low-fidelity
        values are already held, so its refusal leaves no proposed row without
        a value and does not end the optimization.
        """
        ticket = entry.ticket
        return ticket is not None and any(
            record.budget_exhausted for record in ticket.requests
        )

    @property
    def _refilling_run(self) -> bool:
        """Return whether the run refills with its pending limit."""
        return bool(self.refill) and self.tables.ledger.max_pending is not None

    def _refilling(self, step: int) -> bool:
        """Return whether a trial of *step* refills instead of waiting."""
        return self._refilling_run and step >= 1

    def _resume_published_retries(self) -> None:
        """Return failed records of already-published plans to their step."""
        for entry in self._plans.values():
            if not entry.published or entry.ignored:
                continue
            for ticket in entry.tickets:
                self.tables.ledger.resume_retries(ticket)

    def _open_refill_trial(self, step: int) -> StepStatus:
        """Begin a trial of a refilling run and deliver, propose, and publish."""
        trial = self._begin(step, self._memory.get(step), _UNDECIDED)
        return self._advance_refill(trial)

    def _advance_refill(self, trial: _Trial) -> StepStatus:
        """Deliver the plans that are due, propose when allowed, and publish."""
        while True:
            self._run._check_close()
            brought, delivered = self._refill_round(trial)
            self._run._check_close()
            if self._stop_cause is not None and not self._outstanding(trial):
                return self._close_refill(trial)
            if self._may_propose(trial):
                return self._refill_propose(trial)
            if delivered:
                self._publish_refill(trial, advance=False)
                return StepStatus.WAITING
            if brought:
                continue
            try:
                time.sleep(0.001)
            except BaseException as exc:
                raise _PollFailureError(exc) from exc
            return StepStatus.WAITING

    def _may_propose(self, trial: _Trial) -> bool:
        """Return whether this trial proposes the step's plan."""
        if self._stop_cause is not None:
            return False
        if trial.memory.proposed:
            return True
        if self._run._records.holds_waiting() and self._outstanding(None):
            return False
        return self._refill_capacity() >= 1

    def _refill_capacity(self) -> int:
        """Return how many logical requests fit before the pending limit."""
        max_pending = self.tables.ledger.max_pending
        assert max_pending is not None
        return max_pending - self.tables.ledger.outstanding()

    def _outstanding(self, trial: _Trial | None) -> bool:
        """Return whether any published plan still waits for a delivery."""
        finished = () if trial is None else trial.finished
        return any(
            entry.published
            and bool(entry.records)
            and not self._is_orphan(trial, entry)
            and not entry.ignored
            and entry.key not in finished
            for entry in self._plans.values()
        )

    def _refill_propose(self, trial: _Trial) -> StepStatus:
        """Propose the step's plan, issue it, and publish without waiting."""
        memory = trial.memory
        if not memory.proposed and self._limit() == 0:
            self._stop_cause = "hard_max_fe"
            return self._close_or_wait(trial)
        self._propose(trial)
        self._run._check_close()
        if trial.shortfall:
            self._stop_cause = "hard_max_fe"
            return self._close_or_wait(trial)
        entry = self._plan_of(trial)
        if entry is None:
            if self._attempt_worked(trial):
                self._publish_refill(trial, advance=True)
                return StepStatus.ADVANCED
            self._refuse_unstarted_empty_proposal(trial)
            self._stop_cause = "empty_proposal"
            return self._close_or_wait(trial)
        if not entry.plan.requests:
            self._deliver_proposal(trial, entry)
            self._run._check_close()
            self._publish_refill(trial, advance=True)
            return StepStatus.ADVANCED
        self._issue(trial, entry)
        self._run._check_close()
        self._publish_refill(trial, advance=True)
        return StepStatus.ADVANCED

    def _close_or_wait(self, trial: _Trial) -> StepStatus:
        """Publish the closing step, releasing what it leaves, and finish or wait."""
        if not self._outstanding(trial):
            return self._close_refill(trial, release=True)
        self._publish_refill(trial, advance=False, release=True)
        return StepStatus.WAITING

    def _close_refill(self, trial: _Trial, *, release: bool = False) -> StepStatus:
        """Publish what the closing trial delivered and finish the run."""
        cause = self._stop_cause
        assert cause is not None
        self._publish_refill(trial, advance=False, release=release, finish_reason=cause)
        return self._finish(cause)

    def _refill_round(self, trial: _Trial) -> tuple[bool, bool]:
        """Incorporate ready delivered results and one poll, delivering what is due."""
        brought = False
        delivered = False
        while True:
            if not self._next_arrivals():
                self._poll_arrivals(trial)
                if not self._next_arrivals():
                    break
            brought = self._receive(trial) or brought
            delivered = self._deliver_due(trial) or delivered
        delivered = self._deliver_due(trial) or delivered
        self._refresh_plan_views()
        return brought, delivered

    def _poll_arrivals(self, trial: _Trial) -> None:
        """Poll the evaluation record once, classifying what it raises."""
        while True:
            try:
                self.tables.ledger.poll(wait=False)
            except BaseException as exc:
                if self.tables.ledger.fatal or self._run._close_requested:
                    raise
                failure = self._refill_poll_failure(trial, exc)
                if failure is not None:
                    raise failure
                continue
            self._run._check_close()
            return

    def _refill_poll_failure(
        self, trial: _Trial, exc: BaseException
    ) -> _PollFailureError | None:
        """Classify a poll failure of a refilling trial.

        A submission failure belongs to the record it created: the evaluation record
        recorded its terminal delivered result, so the poll is retried.  An interrupt is
        a poll failure too, so the caller sees the same object and the trial
        stays open; anything else is a collect or acknowledge failure the
        caller keeps waiting on.
        """
        if not isinstance(exc, Exception) or getattr(exc, "ticket", None) is None:
            return _PollFailureError(exc)
        return None

    def _deliver_due(self, trial: _Trial) -> bool:
        """Deliver every published plan that is due, in the order they were made."""
        due: list[tuple[int, int]] = []
        for key, entry in self._plans.items():
            if not entry.published or entry.ignored or not entry.records:
                continue
            if key in trial.finished:
                continue
            cursor = trial.delivered.get(key)
            start = 0 if cursor is None else cursor.arrivals
            prefix = self._plan_prefix(entry)
            new = prefix[start:]
            if not new or not self._final_ready(entry, prefix):
                continue
            finals = [arrival.serial for arrival in new if arrival.final]
            due.append((max(finals) if finals else min(a.serial for a in new), key))
        delivered = False
        for _, key in sorted(due):
            self._deliver_plan(trial, self._plans[key])
            self._run._check_close()
            delivered = True
        return delivered

    def _deliver_plan(self, trial: _Trial, entry: _Plan) -> None:
        """Write one plan's new delivered results and deliver its results once."""
        prefix = self._plan_prefix(entry)
        cursor = trial.delivered.setdefault(entry.key, _Cursor())
        new = prefix[cursor.arrivals :]
        written = self._write_delivery(trial, entry, new)
        cursor.arrivals = len(prefix)
        cursor.rows |= written
        results = self._plan_results(trial, entry, written, cursor.rows)
        trial.arrived = set(written)
        self._apply(trial, results)
        trial.finished.add(entry.key)
        trial.delivered_plans.append(entry.key)
        if self._plan_budget_refused(entry):
            self._stop_cause = "hard_max_fe"

    def _deliver_proposal(self, trial: _Trial, entry: _Plan) -> None:
        """Deliver a proposal that has candidates but nothing to evaluate."""
        cursor = trial.delivered.setdefault(entry.key, _Cursor())
        results = self._plan_results(trial, entry, set(), cursor.rows, True)
        trial.arrived = set()
        self._apply(trial, results)
        trial.finished.add(entry.key)

    def _publish_refill(
        self,
        trial: _Trial,
        *,
        advance: bool,
        release: bool = False,
        finish_reason: str | None = None,
    ) -> None:
        """Publish a refilling trial, advancing the step or not.

        An advancing publication, or a closing one with ``release``, releases
        the step's unadopted records after everything that can fail before
        the evaluation record publishes.  ``finish_reason`` marks the run finished after
        the publication and before its events are delivered.
        """
        publication = self._prepare_refill(
            trial,
            advance=advance,
            release=release,
            finish_reason=finish_reason,
        )
        self._publish_and_deliver(publication)

    def _prune_plans(self, step: int, finished: set[int]) -> None:
        """Drop the plans of published steps that owe nothing more."""
        for key in list(self._plans):
            entry = self._plans[key]
            if entry.step > step:
                continue
            if (
                not entry.ignored
                and not entry.orphan
                and entry.published
                and entry.records
                and key not in finished
            ):
                continue
            del self._plans[key]
            for ticket in entry.tickets:
                self._ticket_plans.pop(id(ticket), None)
            low = entry.ticket
            if low is not None and low.requests:
                self._continuation_state.pop(int(low.requests[0].request_id), None)
        self._prune_arrivals()

    def _prune_arrivals(self) -> None:
        """Forget the incorporated delivered results of plans that are gone."""
        kept: list[_Arrival] = []
        for arrival in self._arrivals:
            if arrival.record is None or self._arrival_plan(arrival) is not None:
                kept.append(arrival)
            else:
                self._seen.discard(id(arrival))
        self._arrivals = kept

    def _swap_published(self, trial: _Trial) -> None:
        """Replace the published collections with the trial's ones.

        The swap runs no component code.
        """
        self._published = _PublishedCollections(
            population=trial.population,
            archive=trial.archive,
            pareto_archive=trial.pareto_archive,
            evaluations=trial.evaluations,
            method_archives=dict(trial.method_archives),
            method_archive_names=self._published.method_archive_names,
        )
        if trial.orphan_mapping:
            existing = self._orphan_ids.get(trial.step, {})
            self._orphan_ids = {
                **self._orphan_ids,
                trial.step: {**existing, **trial.orphan_mapping},
            }

    def _plan_prefix(self, entry: _Plan) -> list[_Arrival]:
        """Return the incorporated delivered results of a plan's records, in order."""
        if not entry.tickets:
            return []
        return [
            arrival
            for arrival in self.tables.ledger.logged_arrivals(
                entry.tickets, include_published=True
            )
            if id(arrival) in self._seen and self._arrival_plan(arrival) is entry
        ]

    def _final_ready(self, entry: _Plan, prefix: list[_Arrival]) -> bool:
        """Return whether all records of a plan have a final delivered result."""
        finals = {
            int(arrival.request_id)
            for arrival in prefix
            if arrival.final and arrival.record is not None
        }
        return all(int(record.request_id) in finals for record in entry.records)

    def _note_continuation(self, arrival: _Arrival) -> None:
        """Keep the terminal state of a failed continuation outside rollback."""
        record = arrival.record
        ticket = arrival.ticket if record is None else record.ticket
        if ticket is None or not arrival.final:
            return
        entry = self._plan_for_ticket(ticket)
        if entry is None or entry.continuation_ticket is not ticket:
            return
        status = arrival.status[0] if arrival.status else EvaluationStatus.COMPLETED
        if status is EvaluationStatus.COMPLETED:
            return
        low = (
            entry.ticket.requests[0] if entry.ticket and entry.ticket.requests else None
        )
        if low is None:
            return
        state = "refused" if arrival.budget_exhausted else "failed"
        self._continuation_state[int(low.request_id)] = (state, ticket)

    def _incorporate(self, arrival: _Arrival) -> bool:
        """Append one delivered result to the incorporated sequence, once."""
        if id(arrival) in self._seen:
            return False
        self._seen.add(id(arrival))
        self._arrivals.append(arrival)
        self._note_continuation(arrival)
        return True

    def _refresh_plan_views(self) -> None:
        """Refresh the observable per-plan copies."""
        entries = self._own_plans()
        for entry in entries:
            if not entry.published and entry.key not in self._step_plans.get(
                self._trial.step if self._trial is not None else -1, ()
            ):
                continue
            prefix = self._plan_prefix(entry)
            entry.arrivals = list(prefix)
            entry.seen = {id(arrival) for arrival in prefix}

    def _working(self, trial: _Trial, entry: _Plan) -> Population:
        """Return the trial's working copy of a plan's candidates.

        The copy keeps the write flags of the proposal's columns, so a proposal
        that hands over a read-only column fails its delivery write exactly as
        the proposal's own population would.
        """
        working = trial.populations.get(entry.key)
        if working is None:
            working = _copy_collection(entry.candidates)
            for name in entry.candidates.schema:
                if name == "id":
                    continue
                source = entry.candidates._data[name]
                if not source.flags.writeable:
                    working._data[name].setflags(write=False)
            trial.populations[entry.key] = working
        return working

    def _write_delivery(
        self, trial: _Trial, entry: _Plan, new: list[_Arrival]
    ) -> set[int]:
        """Write the values the delivered results establish; return their rows."""
        working = self._working(trial, entry)
        written: set[int] = set()
        orphans = (
            ()
            if trial.recovered
            else tuple(
                key
                for key in self._step_plans.get(trial.step, ())
                if key != entry.key and key in trial.orphans
            )
        )
        if entry.promotion or entry.replicate:
            if orphans:
                self._keep_released_rows(trial, orphans)
                trial.recovered = True
            for rows in _plan_rows(entry, self._plan_prefix(entry), self):
                written |= self._write_row_set(trial, entry, working, rows)
            return written
        events: list[tuple[int, int, int, str, Any, Any]] = []
        for index, arrival in enumerate(new):
            for rows in _plan_rows(entry, [arrival], self):
                events.append((int(arrival.serial), 0, index, "adopted", entry, rows))
        if orphans:
            for serial, owner, rows in self._released_row_events(orphans):
                events.append((int(serial), 1, 0, "orphan", owner, rows))
        events.sort(key=lambda item: (item[0], item[1], item[2]))
        for _, _, _, kind, owner, rows in events:
            if kind == "adopted":
                written |= self._write_row_set(trial, owner, working, rows)
            else:
                self._keep_rows(trial, owner, rows)
        if orphans:
            trial.recovered = True
        return written

    def _write_row_set(
        self,
        trial: _Trial,
        entry: _Plan,
        working: Population,
        rows: tuple[Any, ...],
    ) -> set[int]:
        """Write one established row set into the working candidates and archives."""
        ids = np.asarray(rows[0], dtype=np.int64)
        if not len(ids):
            return set()
        _apply_true_rows(working, rows)
        working_rows = rows_for(working, ids)
        recorded = working.extract(working_rows)
        candidate_rows = rows_for(entry.candidates, ids)
        fixed = {
            "id",
            "x",
            "genome",
            "f",
            "g",
            "cv",
            OBJECTIVE_SOURCE_COLUMN,
            CONSTRAINT_SOURCE_COLUMN,
            IN_BOUNDS_COLUMN,
        }
        for name in entry.candidates.schema:
            if name in fixed or name not in recorded.schema:
                continue
            recorded.update_array(
                name, entry.candidates.get_array(name)[candidate_rows]
            )
        _intake(
            recorded,
            np.arange(len(ids), dtype=np.intp),
            trial.archive,
            trial.pareto_archive,
            columns=None,
            run=self._run,
            problem=self.problem,
        )
        return {int(value) for value in ids}

    def _offspring_values(self, entry: _Plan) -> Any:
        """Return the plan's candidates with the values its results established.

        The rows are rebuilt from the incorporated delivered results, so what the
        strategy writes or deletes in the working population never reaches
        them.  A row no delivered result established keeps the value the proposal
        carried.
        """
        offspring = _copy_collection(entry.candidates)
        for rows in _plan_rows(entry, self._plan_prefix(entry), self):
            _apply_true_rows(offspring, rows)
        return offspring

    def _plan_results(
        self,
        trial: _Trial,
        entry: _Plan,
        written: set[int],
        rows: set[int],
        final: bool = True,
    ) -> ProposalResults:
        """Build a refill delivery from the plan's written rows."""
        candidates = self._working(trial, entry)
        ids = np.asarray(candidates.get_array("id")[: len(candidates)], dtype=np.int64)
        evaluated = np.fromiter(
            (int(value) in rows for value in ids),
            dtype=bool,
            count=len(ids),
        )
        arrived = np.fromiter(
            (int(value) in written for value in ids),
            dtype=bool,
            count=len(ids),
        )
        return ProposalResults(
            candidates=candidates,
            predictions=entry.predictions,
            plan_state=entry.plan_state,
            evaluated=evaluated,
            arrived=arrived,
            final=final,
        )

    def _continue_plan(self, trial: _Trial, entry: _Plan) -> None:
        """Issue the high-fidelity request of a promotion plan once."""
        if entry.ignored or not entry.promotion:
            return
        if entry.continuation_ticket is not None:
            return
        ticket = entry.ticket
        if ticket is None or not ticket.requests:
            return
        low_id = int(ticket.requests[0].request_id)
        known = self._continuation_state.get(low_id)
        if known is not None:
            self._attach_continuation(entry, known[1])
            return
        prefix = self._plan_prefix(entry)
        if not any(a.final and int(a.request_id) == low_id for a in prefix):
            return
        updates: dict[int, list[EvaluationUpdate]] = {}
        for arrival in prefix:
            updates.setdefault(int(arrival.request_id), []).append(
                _arrival_update(arrival)
            )
        continuation = fidelity_continuation(
            entry.plan,
            updates,
            low_id,
            self.problem,
        )
        if continuation is None:
            return
        plan = EvaluationPlan(requests=(continuation.request,))
        _refuse_plan_fidelity(plan)
        ledger_step = self.tables.ledger_step
        adopt = self._adoptable(plan, entry.candidates, ledger_step)
        high = self.tables.ledger.issue(
            plan,
            entry.candidates,
            owner=self.position,
            step=ledger_step,
            problem=self.problem,
            adopt=adopt or None,
            terminal_on_failure=True,
            aggregate=getattr(self.root, "violation_aggregator", None),
        )
        self._attach_continuation(entry, high)
        self._run._check_close()

    def _attach_continuation(self, entry: _Plan, ticket: _PlanTicket) -> None:
        """Record the continuation submission of one plan in both directions."""
        earlier = entry.continuation_ticket
        if earlier is not None and earlier is not ticket:
            self._ticket_plans.pop(id(earlier), None)
        entry.continuation_ticket = ticket
        self._ticket_plans[id(ticket)] = entry.key

    def _is_orphan(self, trial: _Trial | None, entry: _Plan) -> bool:
        """Return whether a plan is released, including inside an open trial."""
        return entry.orphan or (trial is not None and entry.key in trial.orphans)

    def _fix_step_records(self, trial: _Trial) -> None:
        """Stop the submission of the step's unadopted records."""
        if trial.records_fixed:
            return
        trial.records_fixed = True
        for key in self._step_plans.get(trial.step, ()):
            if trial.plan_key is not None and key == trial.plan_key:
                continue
            other = self._plans.get(key)
            if other is None or other.ignored or self._is_orphan(trial, other):
                continue
            if not other.records:
                continue
            trial.orphans.add(key)
            for ticket in other.tickets:
                self.tables.ledger.suspend_ticket(ticket)

    def _step_orphans(self, trial: _Trial, *, released_only: bool = False) -> list[int]:
        """Return the step's released record keys, in plan order."""
        keys: list[int] = []
        for key in self._step_plans.get(trial.step, ()):
            if trial.plan_key is not None and key == trial.plan_key:
                continue
            entry = self._plans.get(key)
            if entry is None or not self._is_orphan(trial, entry):
                continue
            if released_only and entry.ignored:
                continue
            keys.append(key)
        return keys

    def _step_records_complete(self, trial: _Trial) -> bool:
        """Return whether every record the step waits for was delivered."""
        for key in self._step_orphans(trial, released_only=True):
            entry = self._plans[key]
            finals = {
                int(arrival.request_id)
                for arrival in self._plan_prefix(entry)
                if arrival.final and arrival.record is not None
            }
            for record in entry.records:
                if record.final_produced or int(record.request_id) in finals:
                    continue
                if _suspended_record(record):
                    continue
                return False
        return True

    def _unadopted_keys(self, trial: _Trial) -> list[int]:
        """Return the keys of the step's plans the trial did not propose."""
        keys: list[int] = []
        for key in self._step_plans.get(trial.step, ()):
            if trial.plan_key is not None and key == trial.plan_key:
                continue
            entry = self._plans.get(key)
            if entry is None or entry.ignored:
                continue
            keys.append(key)
        return keys

    def _released_row_events(
        self, keys: tuple[int, ...]
    ) -> list[tuple[int, _Plan, _ReleasedRows]]:
        """Return released rows paired with their delivery serial, in log order."""
        orphans = frozenset(keys)
        if not orphans:
            return []
        replayed = self.tables.ledger.rewind()
        arrival_records: dict[int, list[_Arrival]] = {}
        for arrival in replayed:
            record = arrival.record
            if record is None:
                continue
            owner = self._arrival_plan(arrival)
            if owner is None or record.ticket not in owner.tickets:
                continue
            arrival_records.setdefault(owner.key, []).append(arrival)
        events: list[tuple[int, _Plan, _ReleasedRows]] = []
        folded: set[int] = set()
        for arrival in replayed:
            entry = self._arrival_plan(arrival)
            if entry is None or entry.key not in orphans:
                continue
            record = arrival.record
            if record is not None and record.ticket not in entry.tickets:
                continue
            if entry.promotion or entry.replicate:
                if entry.key in folded:
                    continue
                folded.add(entry.key)
                prefix = arrival_records.get(entry.key, [])
                final_status = (
                    self._projected_final_status(entry) if entry.replicate else None
                )
                if entry.replicate:
                    prefix = _finished_replicate_arrivals(entry, prefix)
                serial = int(arrival.serial)
                for rows in _plan_rows(entry, prefix, self, final_status=final_status):
                    events.append((serial, entry, rows))
                continue
            for rows in _plan_rows(entry, [arrival], self):
                events.append((int(arrival.serial), entry, rows))
        return events

    def _keep_released_rows(self, trial: _Trial, keys: tuple[int, ...]) -> None:
        """Add the released records' delivered valid rows to the archives.

        The rows are taken from the delivery log, so they enter in
        delivery-record order and each one enters once.  A promotion or
        replicate record is folded from every delivered result of its records the log
        holds, including delivered results the trial has not replayed yet.  A replicate
        record a suspension holds back is folded with the status its closing
        delivered result will carry, and a request with a replicate still being computed
        keeps no rows.  The target records are enumerated without
        changing them, so a failed publication leaves them adoptable.
        """
        for _, entry, rows in self._released_row_events(keys):
            self._keep_rows(trial, entry, rows)

    def _projected_final_status(self, entry: _Plan) -> EvaluationStatus | None:
        """Return the status a suspended replicate record will close with."""
        if not any(ticket.state is _TicketState.SUSPENDED for ticket in entry.tickets):
            return None
        for record in entry.records:
            if not _suspended_record(record):
                continue
            failure = record.retry_failure
            if failure is not None and getattr(failure, "suspended", True):
                return failure.status
            return EvaluationStatus.CANCELLED
        return None

    def _keep_rows(self, trial: _Trial, owner: _Plan, rows: _ReleasedRows) -> None:
        """Append one released record's valid rows under fresh candidate IDs.

        A retried step restores the run's ID allocator, so the candidates it
        proposes reuse the candidate IDs the failed attempt handed out.  A kept
        record's rows therefore receive an ID of their own, allocated in
        delivery order, and the archived ID of each row is recorded.  The kept
        row keeps every column of the failed attempt's candidate row and takes
        the delivered result's evaluation values.
        """
        ledger_ids, f, g, cv, request_id = rows
        source_rows = rows_for(owner.candidates, ledger_ids)
        archived = self._run.allocator.allocate(len(source_rows))
        kept = owner.candidates.empty_like(capacity=len(source_rows))
        for row, candidate_id in zip(source_rows, archived, strict=True):
            values: dict[str, Any] = {}
            for name in owner.candidates.schema:
                if name == "id":
                    continue
                column = owner.candidates.get_array(name)
                if np.dtype(column.dtype) == np.dtype(object):
                    values[name] = _deepcopy_object_cell(column[int(row)], name)
                else:
                    values[name] = np.asarray(column[int(row)])
            values["id"] = int(candidate_id)
            if "x" not in owner.candidates.schema:
                values["genome"] = owner.candidates.genomes.take([int(row)])
            kept._append_internal(values, preserve_ids=True)
        kept_rows = np.arange(len(kept), dtype=np.intp)
        apply_true_rows(kept, archived, f, g, cv)
        _intake(
            kept,
            kept_rows,
            trial.archive,
            trial.pareto_archive,
            columns=None,
            run=self._run,
            problem=self.problem,
        )
        for candidate_id, archived_id in zip(ledger_ids, archived, strict=True):
            trial.orphan_mapping[(request_id, int(candidate_id))] = int(archived_id)
        _remap_evaluation_ids(
            trial.evaluations,
            trial.orphan_mapping,
            journal=self.tables.hooks.journal,
        )

    def _record_evaluations(self, trial: _Trial) -> None:
        """Append every new delivered result of this optimization to evaluations."""
        archive = trial.evaluations
        if archive is None:
            return
        keys = _evaluation_record_keys(archive)
        additions: list[_Arrival] = []
        for arrival in self.tables.ledger.rewind():
            if self._arrival_owner(arrival) is not self:
                continue
            key = _evaluation_arrival_key(arrival)
            if key not in keys:
                additions.append(arrival)
        if not additions:
            return
        trial.evaluations = _append_evaluation_arrivals(
            archive,
            additions,
            self,
            trial.population,
            orphan_mapping=trial.orphan_mapping,
            journal=self.tables.hooks.journal,
        )

    def _take_pending(self, trial: _Trial) -> list[_Arrival]:
        """Incorporate delivered results the evaluation record has not returned."""
        taken: list[_Arrival] = []
        while self.tables.ledger.pending_arrivals():
            taken.extend(self.tables.ledger.deliver_pending())
        while self._next_arrivals():
            self._receive(trial)
        return taken

    def _check_takes_rows(self, target: str) -> None:
        """Refuse when a component of this optimization refuses outside rows."""
        refusal = _injected_rows_refusal(
            _optimization_parts(self.tables.tree)[self.position], target
        )
        if refusal is not None:
            raise refusal[1]

    def _notify_population_change(
        self, old_population: Any, new_population: Any
    ) -> None:
        """Tell each algorithm its population rows changed from outside."""
        from saealib.component._state_snapshot import (
            snapshot_component_fingerprint,
            state_snapshot,
        )
        from saealib.component.base import _role_context
        from saealib.component.roles import roles_of

        old_ids = np.asarray(old_population.get_array("id"), dtype=np.int64)
        new_ids = np.asarray(new_population.get_array("id"), dtype=np.int64)
        removed = np.setdiff1d(old_ids, new_ids)
        added = np.setdiff1d(new_ids, old_ids)
        if not len(removed) and not len(added):
            return
        parts = _optimization_parts(self.tables.tree)
        part = parts.get(self.position)
        if part is None:
            return
        for position in part.positions:
            component = part.tree[position]
            if not any(role.name == "algorithm" for role in roles_of(type(component))):
                continue
            hook = getattr(component, "on_population_change", None)
            if hook is not None and not callable(hook):
                raise ConfigurationError(
                    f"{_component_name(component)}.on_population_change "
                    f"must be callable",
                    code="invalid_population_change_declaration",
                )
            if callable(hook):
                with state_snapshot(component, "tell"), _role_context(component):
                    hook(new_population, removed, added)
                continue
            assumptions = getattr(component, "_assumptions", None)
            if isinstance(assumptions, Mapping):
                assumption_value = assumptions.get(
                    "population.accepts_injected_rows", True
                )
                if type(assumption_value) is not bool:
                    raise ConfigurationError(
                        f"{_component_name(component)}._assumptions"
                        "['population.accepts_injected_rows'] must be a boolean, "
                        f"not {_component_name(assumption_value)}",
                        code="invalid_assumption_value",
                    )
                if assumption_value is False:
                    continue
            accepts_change = getattr(component, "accepts_population_change", True)
            if type(accepts_change) is not bool:
                raise ConfigurationError(
                    f"{_component_name(component)}.accepts_population_change must be "
                    f"a boolean, not {_component_name(accepts_change)}",
                    code="invalid_population_change_declaration",
                )
            if accepts_change is False:
                continue
            run = self._run
            key = id(component)
            held = run._population_baselines.get(key)
            if held is None or held[0] is not component:
                run._population_baselines[key] = (
                    component,
                    snapshot_component_fingerprint(component),
                )
                continue
            names = held[1].changed_names(component)
            if names and key not in run._external_change_warned:
                run._external_change_warned.add(key)
                import warnings

                listed = ", ".join(repr(name) for name in names)
                warnings.warn(
                    f"{_component_name(component)} keeps running state {listed} "
                    "that was not rebuilt after rows of the population were "
                    "replaced from outside; implement "
                    "on_population_change(population, removed, added) to rebuild "
                    "state derived from the whole population, or declare "
                    "population.accepts_injected_rows=False or "
                    "accepts_population_change=False when it cannot take rows "
                    "from outside",
                    RuntimeWarning,
                    stacklevel=4,
                )

    def _apply_replace_in_population(self, command: ReplaceInPopulation) -> None:
        """Replace rows of this optimization's published population by migration.

        Incoming rows keep their candidate IDs when they come from this run and
        receive fresh ones otherwise.  Rows from another run are refused.  A row
        whose ID is already present is not replaced, and an ID that names
        another point is refused.  A point the receiver already holds keeps the
        receiver row; the incoming ID is recorded as an alias of it, and later
        rows cannot overwrite that receiver row.  Only true evaluations enter
        the answer archives, and every collection recomputes ``in_bounds`` under
        the receiver's bounds.
        """
        old_published = self._published
        old_observation = self._observation
        population = _copy_collection(old_published.population)
        archive = _copy_collection(old_published.archive)
        pareto_archive = _copy_collection(old_published.pareto_archive)
        ids = np.asarray(command.ids, dtype=np.int64)
        if len(ids) == 0:
            return
        target_ids = np.asarray(population.get_array("id"), dtype=np.int64)
        id_to_index = {int(cid): idx for idx, cid in enumerate(target_ids)}
        missing = [int(cid) for cid in ids if int(cid) not in id_to_index]
        if missing:
            raise ValidationError(
                f"ReplaceInPopulation target id(s) not found in population: {missing}"
            )
        source = command.rows
        source_count = len(source)
        source_token = getattr(source, "_run_token", None)
        same_run = source_token is not None and source_token is self._run._run_token
        if source_token is not None and not same_run:
            raise ValidationError(
                "ReplaceInPopulation rows belong to another run and cannot be migrated"
            )
        if same_run and "id" in source.schema:
            source_ids = np.asarray(source.get_array("id"), dtype=np.int64).copy()
            if np.any(source_ids == -1):
                missing_ids = int(np.count_nonzero(source_ids == -1))
                fresh = self._run.allocator.allocate(missing_ids)
                source_ids[source_ids == -1] = fresh
        else:
            source_ids = self._run.allocator.allocate(source_count)

        def resolved_id(collection: Any, value: int) -> int | None:
            if "id" not in getattr(collection, "schema", {}):
                return None
            try:
                return int(collection.resolve([int(value)])[0])
            except ValidationError:
                return None

        def record_archive_alias(source_id: int, target_id: int) -> None:
            archive_target = resolved_id(archive, target_id)
            if archive_target is None:
                return
            if source_id != archive_target:
                archive._record_alias(source_id, archive_target)
            pareto_target = resolved_id(pareto_archive, archive_target)
            if pareto_target is None and target_id != archive_target:
                pareto_target = resolved_id(pareto_archive, target_id)
            if pareto_target is not None and source_id != pareto_target:
                pareto_archive._record_alias(source_id, pareto_target)

        source_genomes = source.genomes
        if len(population) and source_count:
            initial_matches = archive._first_point_matches(
                population.genomes, source_genomes
            )
        else:
            initial_matches = np.full(source_count, -1, dtype=np.intp)
        for position in range(source_count):
            sid = int(source_ids[position])
            if sid in id_to_index:
                existing_row = id_to_index[sid]
                if not archive._same_point(
                    population.genomes.take([existing_row]),
                    source_genomes.take([position]),
                ):
                    raise ValidationError(
                        f"candidate id {sid} already names another point in the "
                        "target population"
                    )
        protected_ids: set[int] = set()
        for position in range(source_count):
            sid = int(source_ids[position])
            if sid in id_to_index:
                protected_ids.add(sid)
                continue
            match = int(initial_matches[position])
            if match >= 0:
                protected_ids.add(int(target_ids[match]))
        replacements: dict[int, dict[str, Any]] = {}
        incoming_true: list[dict[str, Any]] = []
        inserted_points: list[tuple[Any, int]] = []
        used_evictions: set[int] = set()
        for position in range(source_count):
            sid = int(source_ids[position])
            row_genome = source_genomes.take([position])
            existing_id = sid if sid in id_to_index else None
            if existing_id is None:
                match = int(initial_matches[position])
                if match >= 0:
                    existing_id = int(target_ids[match])
                else:
                    for inserted_genome, inserted_id in inserted_points:
                        if archive._same_point(inserted_genome, row_genome):
                            existing_id = inserted_id
                            break
            if existing_id is not None:
                population._record_alias(sid, int(existing_id))
                record_archive_alias(sid, int(existing_id))
                if self._is_true_evaluation(source, position):
                    incoming_true.append(
                        {
                            "position": position,
                            "source_id": sid,
                            "archive_id": int(existing_id),
                            "genome": row_genome,
                        }
                    )
                continue
            eviction_id = int(ids[position])
            if eviction_id in protected_ids or eviction_id in used_evictions:
                available = [
                    int(cid)
                    for cid in ids
                    if int(cid) not in protected_ids and int(cid) not in used_evictions
                ]
                if not available:
                    raise ValidationError(
                        "ReplaceInPopulation cannot keep every matched receiver "
                        "row because no target row is left to replace"
                    )
                eviction_id = available[0]
            used_evictions.add(eviction_id)
            source_row = source.extract(np.asarray([position], dtype=np.intp))
            values = _replace_row_values(source_row, population, 1)
            if "cv" in values and "g" in values:
                from saealib.execution._violation_values import collection_x

                row_x = collection_x(source_row, np.asarray([0], dtype=np.intp))
                values["cv"] = np.asarray(
                    self.aggregate_cv(values["g"], row_x),
                    dtype=population.schema["cv"].dtype,
                )
            values["id"] = np.asarray([sid], dtype=np.int64)
            replacements[eviction_id] = {
                "values": values,
                "genome": row_genome,
                "source_position": position,
                "source_id": sid,
            }
            inserted_points.append((row_genome, sid))
            if self._is_true_evaluation(source, position):
                incoming_true.append(
                    {
                        "position": position,
                        "source_id": sid,
                        "archive_id": sid,
                        "genome": row_genome,
                    }
                )

        if replacements:
            new_population = population.empty_like(
                capacity=max(len(population), len(replacements) + 1)
            )
            for row_index in range(len(population)):
                current_id = int(target_ids[row_index])
                replacement = replacements.get(current_id)
                if replacement is None:
                    new_population._extend_internal(
                        population.extract(np.asarray([row_index], dtype=np.intp)),
                        preserve_ids=True,
                    )
                    continue
                values = replacement["values"]
                new_population._extend_internal(
                    {
                        **{name: np.asarray(value) for name, value in values.items()},
                        "genome": replacement["genome"],
                    },
                    preserve_ids=True,
                )
            population = new_population

        for item in incoming_true:
            row = source.extract(np.asarray([item["position"]], dtype=np.intp))
            if "cv" in row.schema and "g" in row.schema:
                from saealib.execution._violation_values import collection_x

                row_x = collection_x(row, np.asarray([0], dtype=np.intp))
                row.update_array(
                    "cv",
                    np.asarray(
                        self.aggregate_cv(row.get_array("g"), row_x),
                        dtype=row.schema["cv"].dtype,
                    ),
                )
            archive_id = int(item["archive_id"])
            source_id = int(item["source_id"])
            if "id" in row.schema:
                row._data["id"][0] = archive_id
                row._load_present_ids()
            archive_target = resolved_id(archive, archive_id)
            if archive_target is not None:
                if archive_target == archive_id:
                    existing_row = int(
                        np.flatnonzero(
                            archive.get_array("id")[: len(archive)] == archive_target
                        )[0]
                    )
                    if not archive._same_point(
                        archive.genomes.take([existing_row]),
                        row.genomes.take([0]),
                    ):
                        raise ValidationError(
                            f"candidate id {archive_id} already names another point "
                            "in the target archive"
                        )
                record_archive_alias(source_id, archive_target)
                continue
            from saealib.execution._row_recording import _intake

            _intake(
                row,
                np.asarray([0], dtype=np.intp),
                archive,
                pareto_archive,
                columns=None,
                run=self._run,
                problem=self.problem,
            )
            record_archive_alias(source_id, archive_id)
        self._refresh_collection_bounds(population, archive, pareto_archive)
        self._refresh_named_bounds(
            old_published.evaluations,
            *old_published.method_archives.values(),
        )
        self._notify_population_change(old_published.population, population)
        self._published = _PublishedCollections(
            population=population,
            archive=archive,
            pareto_archive=pareto_archive,
            evaluations=old_published.evaluations,
            method_archives=dict(old_published.method_archives),
            method_archive_names=old_published.method_archive_names,
        )
        self._observation = old_observation._with_collections(
            population=population,
            archive=archive,
            pareto_archive=pareto_archive,
        )

        def restore() -> None:
            self._published = old_published
            self._observation = old_observation

        self._on_failure(restore)

    @staticmethod
    def _is_true_evaluation(source: Any, position: int) -> bool:
        if OBJECTIVE_SOURCE_COLUMN not in getattr(source, "schema", {}):
            return False
        codes = np.asarray(source.get_array(OBJECTIVE_SOURCE_COLUMN), dtype=np.uint8)
        if int(codes[position]) != int(OBJECTIVE_SOURCE_CODES["true"]):
            return False
        for name in ("f", "g", "cv"):
            if name not in source.schema:
                continue
            values = np.asarray(source.get_array(name)[position], dtype=float)
            if np.isnan(values).any():
                return False
        return True

    def _publish(
        self,
        trial: _Trial,
        *,
        finish_reason: str | None = None,
    ) -> None:
        """Prepare what a publication reports, then commit the step.

        Parameters
        ----------
        trial : _Trial
            Working state of the step.
        finish_reason : str or None
            Reason the run finishes with; the run is marked finished after the
            publication and before its events are delivered.  A publication
            that carries one closes the step and releases every plan the step
            left behind.
        """
        publication = self._prepare_publish(trial, finish_reason=finish_reason)
        if not self._owns_run:
            self._defer_publication(publication)
            return
        self._publish_and_deliver(publication)

    def _prepare_history_publication(self, publication: _Publication) -> None:
        """Capture what a deferred publication records at the outer commit."""
        if self.history is None:
            return
        publication.history_arrivals = tuple(
            (arrival, self._arrival_plan(arrival))
            for arrival in self.tables.ledger.rewind()
            if self._arrival_owner(arrival) is self
        )

    def _defer_publication(self, publication: _Publication) -> None:
        """Show a publication and settle what its consumers do not need."""
        self._show_publication(publication)
        self._prepare_history_publication(publication)
        if self._run.attempt is None:
            if self.history is not None:
                publication.record_history(
                    _publication_history_decision(publication),
                    publication.history_arrivals,
                )
            if not publication.settled:
                self._settle_publication(publication)
            publication.trial = None
            publication.entry = None
            publication.settled = True
            return
        if self._owns_ledger:
            self._prepare_publication_records(publication)
            serial = max(self._consumed_serial, self.tables.ledger.delivered_serial)
            self.tables.ledger.publish(serial, step=publication.step)
        if self._owns_ledger or not (
            self.tables.outlives_step
            or publication.cancel
            or publication.release
            or publication.orphans
            or self.history is not None
        ):
            self._settle_publication(publication)
            publication.trial = None
            if self.history is None:
                publication.entry = None
            publication.settled = True
        needs_dispatch = any(
            self._run._has_handlers(event_type)
            for event_type in (
                GenerationStartEvent,
                GenerationEndEvent,
                PostEvaluationEvent,
                PostEvaluationRequestEvent,
            )
        )
        if not publication.settled or needs_dispatch or self.history is not None:
            self._run.open_attempt.publications.append(publication)

    def _prepare_publish(
        self,
        trial: _Trial,
        *,
        finish_reason: str | None,
    ) -> _Publication:
        """Do the work of a step publication that a rollback can undo."""
        if finish_reason is not None:
            self._take_last_rows(trial)
        self._take_pending(trial)
        entry = self._plan_of(trial)
        if finish_reason is not None:
            cancel = tuple(self._unadopted_keys(trial))
            release, orphans = (), cancel
        elif entry is None:
            orphans = tuple(self._unadopted_keys(trial))
            release = orphans
            cancel = ()
        else:
            orphans = tuple(
                key
                for key in self._step_plans.get(trial.step, ())
                if key in trial.orphans
            )
            release = tuple(
                key
                for key in orphans
                if any(
                    ticket.state is _TicketState.SUSPENDED
                    for ticket in self._plans[key].tickets
                )
            )
            cancel = ()
        if finish_reason is not None:
            cancel += self._drop_keys(cancel)
        if not trial.recovered:
            self._keep_released_rows(trial, orphans)
            trial.recovered = True
        gen = self.gen
        if trial.step >= 1:
            gen += trial.generations if entry is None else entry.generations
        decisions = self.decision_count
        if trial.step >= 1 and entry is not None and entry.plan.requests:
            decisions += 1
        attempted = not self._owns_run
        self._record_evaluations(trial)
        observation = self._observation_for(
            step=trial.step,
            gen=gen,
            decision_count=decisions,
            population=trial.population,
            archive=trial.archive,
            pareto_archive=trial.pareto_archive,
            evaluations=trial.evaluations,
            method_archives=trial.method_archives,
            attempted=attempted,
        )
        requests, plan = self._publication_payloads(trial, entry, cancel)
        self._run._check_close()
        return _Publication(
            kind=_PublicationKind.ADVANCE,
            trial=trial,
            entry=entry,
            observation=observation,
            requests=requests,
            row_requests=trial.row_requests,
            plans=() if plan is None else (plan,),
            cancel=cancel,
            release=release,
            orphans=orphans,
            step=trial.step,
            gen=gen,
            decision_count=decisions,
            step_index=trial.step + 1,
            finish_reason=finish_reason,
            owner=self,
            generation_start=(
                self._observation if attempted and trial.step >= 1 else None
            ),
        )

    def _prepare_refill(
        self,
        trial: _Trial,
        *,
        advance: bool,
        release: bool,
        finish_reason: str | None,
    ) -> _Publication:
        """Do the work of a refilling publication that a rollback can undo."""
        if finish_reason is not None:
            self._take_last_rows(trial)
        self._take_pending(trial)
        entry = self._plan_of(trial)
        if advance or release:
            unadopted = tuple(self._unadopted_keys(trial))
            cancel, orphans = unadopted, unadopted
        else:
            cancel, orphans = (), ()
        if finish_reason is not None:
            cancel += self._drop_keys(cancel)
        if not trial.recovered:
            self._keep_released_rows(trial, orphans)
            trial.recovered = True
        gen = self.gen
        decisions = self.decision_count
        if advance and trial.step >= 1 and entry is not None:
            gen += entry.generations
            if entry.plan.requests:
                decisions += 1
        elif trial.step >= 1 and entry is None:
            gen += trial.generations
        step = trial.step if advance else self.step_index - 1
        self._record_evaluations(trial)
        observation = self._observation_for(
            step=step,
            gen=gen,
            decision_count=decisions,
            population=trial.population,
            archive=trial.archive,
            pareto_archive=trial.pareto_archive,
            evaluations=trial.evaluations,
            method_archives=trial.method_archives,
            attempted=False,
        )
        requests, plans = self._refill_payloads(trial)
        self._run._check_close()
        return _Publication(
            kind=(_PublicationKind.ADVANCE if advance else _PublicationKind.DELIVER),
            trial=trial,
            entry=entry,
            observation=observation,
            requests=requests,
            plans=plans,
            cancel=cancel,
            release=(),
            orphans=orphans,
            step=step,
            gen=gen,
            decision_count=decisions,
            step_index=trial.step + 1 if advance else self.step_index,
            finish_reason=finish_reason,
            owner=self,
            generation_start=None,
        )

    def _drop_keys(self, cancel: tuple[int, ...]) -> tuple[int, ...]:
        """Return the unpublished plans a closing publication also cancels."""
        return tuple(
            key
            for key, plan in self._plans.items()
            if not plan.published and not plan.ignored and key not in cancel
        )

    def _prepare_publication_records(self, publication: _Publication) -> None:
        """Mark the ignored plans and cancel or release their records."""
        for key in publication.orphans:
            entry = self._plans.get(key)
            if entry is not None:
                entry.orphan = True
        for key in publication.cancel:
            entry = self._plans.get(key)
            if entry is None:
                continue
            entry.ignored = True
            for ticket in entry.tickets:
                self.tables.ledger.cancel(ticket)
        for key in publication.release:
            entry = self._plans.get(key)
            if entry is None:
                continue
            for ticket in entry.tickets:
                self.tables.ledger.release_ticket(ticket)

    def _commit_publication(self, publication: _Publication) -> list[_Publication]:
        """Close the trial and settle what a publication cannot undo."""
        attempt = self._run.open_attempt
        trial = publication.trial
        assert trial is not None
        children = list(attempt.publications)
        try:
            self.tables.hooks.journal = None
            self._trial = None
            self._translator.clear_trial()
            for child in children:
                if not child.settled:
                    child.owner._prepare_publication_records(child)
            self._prepare_publication_records(publication)
            arrivals = self._take_pending(trial)
            if (
                publication.requests is not None
                and publication.advances
                and not self._refilling(trial.step)
            ):
                released: list[_Arrival] = []
                for arrival in arrivals:
                    if not arrival.final or arrival.record is None:
                        continue
                    owner = self._arrival_plan(arrival)
                    if owner is None or owner.step != trial.step:
                        continue
                    released.append(arrival)
                released.sort(key=lambda arrival: arrival.serial)
                publication.requests += tuple(
                    _request_payload(arrival) for arrival in released
                )
            history = self.history
            recorded_arrivals: list[tuple[_Arrival, _Plan | None]] = []
            recorded_decision: _Plan | None = None
            if history is not None:
                recorded_arrivals = [
                    (arrival, self._arrival_plan(arrival))
                    for arrival in self.tables.ledger.rewind()
                    if self._arrival_owner(arrival) is self
                ]
                if publication.decision_count > self.decision_count:
                    recorded_decision = publication.entry
            serial = max(self._consumed_serial, self.tables.ledger.delivered_serial)
            self.tables.ledger.publish(serial, step=publication.step)
            self._show_publication(publication)
            children = list(attempt.publications)
            self._run.attempt = None
            self._run._copy_chunks.clear()
            for child in children:
                if not child.settled:
                    child.owner._settle_publication(child)
            self._settle_publication(publication)
            for child in children:
                if child.owner.history is not None:
                    child.record_history(
                        _publication_history_decision(child),
                        child.history_arrivals,
                    )
            if history is not None:
                publication.record_history(recorded_decision, recorded_arrivals)
        except BaseException as error:
            if self._trial is None:
                self._run.attempt = None
                self.tables.hooks.journal = None
                self._run._record_fatal(error)
            raise
        return children

    def _committed_events(
        self, publication: _Publication, children: list[_Publication]
    ) -> Iterator[Any]:
        """Yield every notification of one committed publication in order."""
        for child in children:
            yield from child.owner._publication_events(
                child.step,
                child.requests or (),
                child.plans,
                child.advances,
                observation=child.observation,
                generation_start=child.generation_start,
                row_requests=child.row_requests,
            )
        trial = publication.trial
        assert trial is not None
        yield from self._publication_events(
            trial.step,
            publication.requests or (),
            publication.plans,
            publication.advances,
        )
        yield from self._run._take_role_events()
        if publication.finish_reason is not None:
            yield from self._run_start_events()
            yield RunEndEvent(ctx=self._observation)
            yield from self._run._take_role_events()

    def _publish_and_deliver(self, publication: _Publication) -> None:
        """Commit a publication and deliver its notifications."""
        with self._run._defer_sigint():
            children = self._commit_publication(publication)
            self._run._deliver_after_publication(
                self._committed_events(publication, children)
            )
        self._run._warn_outside_rows()
        if publication.advances:
            self._run._warn_without_evaluations()

    def _show_publication(self, publication: _Publication) -> None:
        """Show a published state and register the undo of that visible swap."""
        parent_position = self.tables.tree.parent_of(self.position)
        if parent_position is not None:
            owner_position = self.tables.position_owners.get(parent_position)
            parent = (
                None
                if owner_position is None
                else self.tables.optimizations.get(owner_position)
            )
            if parent is not None and parent is not self:
                parent._note_work()
        for name in (
            "_published",
            "_orphan_ids",
            "gen",
            "decision_count",
            "step_index",
            "_observation",
            "_finished",
            "finish_reason",
        ):
            self._on_failure(
                lambda name=name, old=getattr(self, name): setattr(self, name, old)
            )
        trial = publication.trial
        if publication.finish_reason is not None:
            publication.observation = publication.observation._with_finish_reason(
                publication.finish_reason
            )
        if trial is not None:
            self._count_outside_rows(trial)
            self._swap_published(trial)
            self.gen = publication.gen
            self.decision_count = publication.decision_count
            self.step_index = publication.step_index
        self._observation = publication.observation
        if publication.finish_reason is not None:
            self._mark_finished(publication.finish_reason)
        self._trial = None
        self._translator.clear_trial()
        self._close_branches()

    def _count_outside_rows(self, trial: _Trial) -> None:
        """Note the archive rows outside the bounds that a publication adds."""
        added = cast(int, np.count_nonzero(~_in_bounds_rows(trial.archive))) - cast(
            int, np.count_nonzero(~_in_bounds_rows(self.published.archive))
        )
        if added > 0:
            old = self._run._outside_rows
            if self._run.attempt is not None:
                self._run.attempt.journal.record_restore(
                    lambda: setattr(self._run, "_outside_rows", old)
                )
            kind = "initial" if trial.step == 0 else "late"
            self._run._outside_rows = {**old, kind: old[kind] + int(added)}

    def _settle_publication(self, publication: _Publication) -> None:
        """Settle what cannot be undone after the root commits a publication."""
        trial = publication.trial
        if trial is not None:
            if trial.memory.rows:
                self._rows = self._rows[trial.memory.rows :]
            trial.memory.rows = None
            if publication.advances and publication.entry is not None:
                publication.entry.published = True
            if publication.advances or not trial.memory.proposed:
                self._memory.pop(trial.step, None)
            if publication.advances:
                self._step_plans.pop(trial.step, None)
            self._prune_plans(publication.step, trial.finished)
            if publication.advances:
                self._generation_started.discard(trial.step)
            self._row_tickets.clear()
        if publication.finish_reason is not None:
            self._drop_attempts()

    def _final_arrivals(self, trial: _Trial) -> list[_Arrival]:
        """Return the trial's final delivered results from the delivery log."""
        final: list[_Arrival] = []
        tickets = [
            ticket for entry in self._own_plans(trial.step) for ticket in entry.tickets
        ]
        for arrival in self.tables.ledger.logged_arrivals(tickets):
            if not arrival.final or arrival.record is None:
                continue
            owner = self._arrival_plan(arrival)
            if owner is None or owner.step != trial.step:
                continue
            final.append(arrival)
        return final

    def _request_events(
        self,
        requests: tuple[tuple[Any, ...], ...],
        observation: OptimizationState,
        *,
        origin_kind: int = 0,
    ) -> Iterator[PostEvaluationRequestEvent]:
        """Yield one request event per payload in order."""
        for request_id, candidate_ids, size, status in requests:
            yield PostEvaluationRequestEvent(
                ctx=observation,
                request_id=request_id,
                candidate_ids=candidate_ids,
                size=size,
                status=status,
                origin_kind=origin_kind,
            )

    def _dispatch_request_events(
        self,
        requests: tuple[tuple[Any, ...], ...],
        observation: OptimizationState,
        *,
        origin_kind: int = 0,
    ) -> None:
        """Report an initial request before its publication; failure is fatal."""
        for event in self._request_events(
            requests, observation, origin_kind=origin_kind
        ):
            try:
                self._run._dispatch(event)
            except Exception as error:
                if self._run._close_requested:
                    raise
                failure = EvaluationFatalError(
                    "post-evaluation-request callback failed", observation
                )
                self._run._fatal = failure
                raise failure from error

    def _dispatch_initial_requests(self, trial: _Trial) -> None:
        """Report the settled initial request before the step-0 ranking."""
        final = self._final_arrivals(trial)
        requests = tuple(_request_payload(arrival) for arrival in final)
        trial.reported_requests.update(int(payload[0]) for payload in requests)
        if not requests or not self._run._has_handlers(PostEvaluationRequestEvent):
            return
        observation = self._observation_for(
            step=trial.step,
            gen=self.gen,
            decision_count=self.decision_count,
            population=_copy_collection(trial.population),
            archive=_copy_collection(trial.archive),
            pareto_archive=_copy_collection(trial.pareto_archive),
            evaluations=_copy_collection(trial.evaluations),
            method_archives={
                name: _copy_collection(value)
                for name, value in trial.method_archives.items()
            },
            attempted=True,
        )
        self._dispatch_request_events(requests, observation)

    def _publication_payloads(
        self,
        trial: _Trial,
        entry: _Plan | None,
        cancel: tuple[int, ...],
    ) -> tuple[tuple[tuple[Any, ...], ...] | None, tuple[Any, ...] | None]:
        """Return what the events of a publication report about its trial.

        A request payload is prepared only when a request handler is present
        now; a plan payload only when a plan handler is present now.  The
        delivery log is read before the publication retires it.
        """
        want_requests = self._run._has_handlers(PostEvaluationRequestEvent)
        want_plans = self._run._has_handlers(PostEvaluationEvent)
        if not want_requests and not want_plans:
            return None, None
        final = self._final_arrivals(trial)
        own_final = [
            arrival for arrival in final if self._arrival_plan(arrival) is entry
        ]
        plan: tuple[Any, ...] | None = None
        if (
            trial.step >= 1
            and entry is not None
            and entry.key not in cancel
            and entry.ticket is not None
            and entry.plan.requests
            and entry.ticket.complete
            and not entry.ignored
            and own_final
        ):
            plan = _plan_payload(entry, own_final, self._offspring_values(entry))
        if trial.step == 0:
            remaining = tuple(
                _request_payload(arrival)
                for arrival in final
                if int(arrival.request_id) not in trial.reported_requests
            )
            return (remaining if want_requests else None), plan
        return tuple(_request_payload(arrival) for arrival in final), plan

    def _refill_payloads(
        self, trial: _Trial
    ) -> tuple[tuple[tuple[Any, ...], ...] | None, tuple[tuple[Any, ...], ...]]:
        """Return what the events of a refilling publication report."""
        want_requests = self._run._has_handlers(PostEvaluationRequestEvent)
        want_plans = self._run._has_handlers(PostEvaluationEvent)
        if not trial.delivered_plans or not (want_requests or want_plans):
            return None, ()
        requests: list[tuple[Any, ...]] = []
        plans: list[tuple[Any, ...]] = []
        for key in trial.delivered_plans:
            entry = self._plans[key]
            final = sorted(
                (
                    arrival
                    for arrival in self._plan_prefix(entry)
                    if arrival.final and arrival.record is not None
                ),
                key=lambda arrival: arrival.serial,
            )
            requests.extend(_request_payload(arrival) for arrival in final)
            if final and entry.plan.requests:
                plans.append(_plan_payload(entry, final, self._offspring_values(entry)))
        return tuple(requests), tuple(plans)

    def _publication_events(
        self,
        step: int,
        requests: tuple[tuple[Any, ...], ...],
        plans: tuple[tuple[Any, ...], ...],
        advanced: bool,
        *,
        observation: Any = None,
        generation_start: Any = None,
        row_requests: tuple[tuple[Any, ...], ...] = (),
    ) -> Iterator[Any]:
        """Yield the events a publication produces, in publication order."""
        context = self._observation if observation is None else observation
        if generation_start is not None:
            yield GenerationStartEvent(ctx=generation_start)
        for payload, origin in row_requests:
            yield from self._request_events((payload,), context, origin_kind=origin)
        for offspring, candidate_ids, request_id, status in plans:
            yield PostEvaluationEvent(
                ctx=context,
                offspring=offspring,
                candidate_ids=candidate_ids,
                request_id=request_id,
                status=status,
            )
        yield from self._request_events(requests, context)
        if advanced and step >= 1:
            yield GenerationEndEvent(ctx=context)
        if step == 0 and advanced:
            yield from self._run_start_events()

    def _cancel_ticket(self, entry: _Plan, walk: _HandleWalk | None = None) -> None:
        """Release one plan's handles where the evaluator allows."""
        for ticket in entry.tickets:
            try:
                self.tables.ledger.cancel(ticket, walk=walk)
            except Exception:
                continue

    def _finish(
        self,
        reason: str,
        *,
        row_requests: tuple[tuple[Any, ...], ...] = (),
    ) -> StepStatus:
        """Mark the optimization finished with the cause it decided."""
        if self._finished:
            return StepStatus.FINISHED
        if self._owns_run:
            with self._run._defer_sigint():
                self._run._deliver_after_publication(self._finish_events(reason))
            return StepStatus.FINISHED
        self._discard_rows()
        observation = self._observation
        if row_requests:
            observation = self._observation_for(
                step=observation.step,
                gen=self.gen,
                decision_count=self.decision_count,
                population=self._published.population,
                archive=self._published.archive,
                pareto_archive=self._published.pareto_archive,
                attempted=True,
            )
        publication = _Publication(
            kind=_PublicationKind.FINISH,
            observation=observation,
            row_requests=row_requests,
            step=self.step_index,
            gen=self.gen,
            decision_count=self.decision_count,
            step_index=self.step_index,
            finish_reason=reason,
            owner=self,
        )
        self._defer_publication(publication)
        return StepStatus.FINISHED

    def _mark_finished(self, reason: str) -> None:
        """Record the terminal transition before any observer is notified.

        The caller passes the cause it decided, so an earlier stop of the run
        stays the finish reason wherever the finish is reached from.  The last
        observation is replaced by one carrying that reason, and every live
        descendant optimization not yet finished finishes with
        ``enclosing_finished`` through the same finish path; one that already
        finished keeps its own reason.
        """
        if self._finished:
            return
        self._finished = True
        self.finish_reason = reason
        self._observation = self._observation._with_finish_reason(self.finish_reason)
        for descendant in self._descendant_optimizations():
            if not descendant._finished:
                descendant._finish("enclosing_finished")

    def _drop_attempts(self) -> None:
        """Forget every plan and step the run left behind."""
        for key in list(self._plans):
            entry = self._plans[key]
            for ticket in entry.tickets:
                self._ticket_plans.pop(id(ticket), None)
        self._plans.clear()
        self._row_tickets.clear()
        self._step_plans.clear()
        self._memory.clear()
        self._arrivals.clear()
        self._seen.clear()
        self._continuation_state.clear()

    def _observation_for(
        self,
        *,
        step: int,
        gen: int,
        decision_count: int,
        population: Any,
        archive: Any,
        pareto_archive: Any,
        attempted: bool,
        evaluations: Any = None,
        method_archives: Mapping[str, Any] | None = None,
        fe: int | None = None,
    ) -> OptimizationState:
        """Build one observation from the run's facts and given collections."""
        direction, n_obj = self._facts
        ledger = self.tables.ledger
        if fe is None:
            fe = (
                ledger.attempt_charged(self.problem)
                if attempted
                else ledger.charged_for(self.problem)
            )
        remaining_fe = (
            ledger.attempt_remaining_fe(self.problem)
            if attempted
            else ledger.remaining_fe(self.problem)
        )
        stream_record = self.tables.streams.record()
        if evaluations is None:
            evaluations = self._published.evaluations
        if method_archives is None:
            method_archives = self._published.method_archives
        visible_archives = {
            name: method_archives[name]
            for name in self._published.method_archive_names
            if name in method_archives
        }
        named = {
            "main": archive,
            "pareto": pareto_archive,
            **({} if evaluations is None else {"evaluations": evaluations}),
            **visible_archives,
        }
        observation = OptimizationState(
            step=step,
            gen=gen,
            fe=fe,
            remaining_fe=remaining_fe,
            decision_count=decision_count,
            population=population,
            archive=archive,
            pareto_archive=pareto_archive,
            archives=named,
            problem=self.tables.store.problem_view(self.problem),
            direction=direction,
            n_obj=n_obj,
            entropy=stream_record["entropy"],
            seed=self._run.seed,
            derivation_version=stream_record["derivation_version"],
            explicit_seeds=stream_record["explicit_seeds"],
            data=self._run.data,
            position=self.position,
            key=self.tables.call_key,
            comparator=getattr(self.root, "comparator", None),
            tree=_optimization_tree(self.tables.tree, self.position),
            surrogate_accuracy=_surrogate_accuracy_for(self.tables.tree, self.position),
        )
        if self.finish_reason is None:
            return observation
        return observation._with_finish_reason(self.finish_reason)


class _PollFailureError(Exception):
    """A collect or acknowledge failure the trial keeps waiting on.

    The wrapper never formats the stored exception: a collector may raise an
    exception whose ``str`` raises, and the caller must receive the same object.
    """

    __slots__ = ("error",)

    def __init__(self, error: BaseException) -> None:
        super().__init__()
        self.error = error


@dataclass
class _PublishedCollections:
    """The collections one optimization publishes, replaced as a whole."""

    population: Population
    archive: Archive
    pareto_archive: ParetoArchive
    evaluations: Archive | None = None
    method_archives: dict[str, Archive] = field(default_factory=dict)
    method_archive_names: tuple[str, ...] = ()


@dataclass(kw_only=True)
class _StepMemory:
    """What a step keeps across the attempts of its trial."""

    chunks: Any = _UNDECIDED
    proposed: bool = False
    rows: int | None = None


@dataclass
class _Plan:
    """One issued plan of an optimization, keyed by its submission."""

    key: int
    step: int
    candidates: Any
    predictions: Any
    plan_state: Any
    chunks: int | None
    plan: EvaluationPlan
    generations: int = 1
    scores: Any = None
    decision_count: int = 0
    decision_gen: int = 0
    decision_fe: int = 0
    ticket: _PlanTicket | None = None
    continuation_ticket: _PlanTicket | None = None
    published: bool = False
    arrivals: list[_Arrival] = field(default_factory=list)
    seen: set[int] = field(default_factory=set)
    orphan: bool = False
    ignored: bool = False

    @property
    def tickets(self) -> tuple[_PlanTicket, ...]:
        """Return the plan's submissions in issue order."""
        return tuple(
            ticket
            for ticket in (self.ticket, self.continuation_ticket)
            if ticket is not None
        )

    @property
    def records(self) -> tuple[_Request, ...]:
        """Return the request records the plan owns."""
        return tuple(record for ticket in self.tickets for record in ticket.requests)

    def request_groups(self) -> dict[tuple[int, int], tuple[_Request, ...]]:
        """Return the plan's records grouped by submission and request index."""
        groups: dict[tuple[int, int], list[_Request]] = {}
        for record in self.records:
            key = (id(record.ticket), int(record.request_index))
            groups.setdefault(key, []).append(record)
        return {key: tuple(items) for key, items in groups.items()}

    @property
    def promotion(self) -> bool:
        """Return whether the plan asks for a fidelity promotion."""
        return self.plan.completion_rule == "fidelity_promotion" and (
            len(self.plan.requests) == 1
        )

    @property
    def replicate(self) -> bool:
        """Return whether the plan carries more than one record per request."""
        return any(len(group) > 1 for group in self.request_groups().values())

    @property
    def complete(self) -> bool:
        """Return whether every record has a final delivered result."""
        finals = {int(arrival.request_id) for arrival in self.arrivals if arrival.final}
        return all(int(record.request_id) in finals for record in self.records)


@dataclass
class _Cursor:
    """What one trial delivered of one plan."""

    arrivals: int = 0
    rows: set[int] = field(default_factory=set)


@dataclass
class _Attempt:
    """What one step of the run can take back and what it publishes."""

    journal: _TrialJournal
    streams: Any
    allocator: int
    ticket_mark: int
    publications: list[_Publication] = field(default_factory=list)
    failure: BaseException | None = None


@dataclass
class _Trial:
    """The working state of one trial."""

    step: int
    start_gen: int
    start_fe: int
    limit: Any
    memory: _StepMemory
    population: Population
    archive: Archive
    pareto_archive: ParetoArchive
    consumed_serial: int
    evaluations: Archive | None = None
    method_archives: dict[str, Archive] = field(default_factory=dict)
    stop_cause: str | None = None
    memory_created: bool = False
    arrivals: int = 0
    delivered: dict[int, _Cursor] = field(default_factory=dict)
    populations: dict[int, Population] = field(default_factory=dict)
    finished: set[int] = field(default_factory=set)
    plan_key: int | None = None
    evaluated: set[int] = field(default_factory=set)
    arrived: set[int] = field(default_factory=set)
    records_fixed: bool = False
    generations: int = 0
    delivered_plans: list[int] = field(default_factory=list)
    reported_requests: set[int] = field(default_factory=set)
    orphan_mapping: dict[tuple[int, int], int] = field(default_factory=dict)
    orphans: set[int] = field(default_factory=set)
    row_requests: tuple[tuple[Any, ...], ...] = ()
    deferred_events: list[Any] = field(default_factory=list)
    worked: bool = False
    shortfall: bool = False
    recovered: bool = False
    inner_generations: int = 0


class _PublicationKind(enum.Enum):
    """The operation a publication performs."""

    ADVANCE = "advance"
    DELIVER = "deliver"
    FINISH = "finish"


@dataclass
class _Publication:
    """What a publication decided before its irreversible stage."""

    kind: _PublicationKind
    trial: _Trial | None = None
    entry: _Plan | None = None
    observation: Any = None
    requests: tuple[tuple[Any, ...], ...] | None = None
    row_requests: tuple[tuple[Any, ...], ...] = ()
    plans: tuple[tuple[Any, ...], ...] = ()
    cancel: tuple[int, ...] = ()
    release: tuple[int, ...] = ()
    orphans: tuple[int, ...] = ()
    step: int = 0
    gen: int = 0
    decision_count: int = 0
    step_index: int = 0
    finish_reason: str | None = None
    owner: Any = None
    generation_start: Any = None
    settled: bool = False
    history_arrivals: tuple[tuple[Any, Any], ...] = ()

    def record_history(
        self,
        decision: Any,
        arrivals: Any,
    ) -> None:
        """Register the history entry on first advancing publication and record."""
        history = self.owner.history
        if self.advances and self.step == 0:
            tables = self.owner.tables
            self.owner._run._histories.append(
                _HistoryEntry(
                    position=self.owner.position,
                    step=tables.call_step,
                    key=tables.call_key,
                    history=history,
                )
            )
        record_publication(
            history,
            self.observation,
            advances=self.advances,
            decision=decision,
            arrivals=arrivals,
        )

    @property
    def advances(self) -> bool:
        """Return whether this publication advances the step."""
        return self.kind is _PublicationKind.ADVANCE


def _publication_history_decision(publication: _Publication) -> Any:
    """Return the plan entry a publication newly counts as a decision."""
    if (
        publication.advances
        and publication.step >= 1
        and publication.entry is not None
        and publication.entry.plan.requests
    ):
        return publication.entry
    return None


def _arrival_failure_error(arrival: _Arrival) -> BaseException | None:
    """Return the failure a delivered result reports to its step, or ``None``."""
    if not arrival.reports_failure:
        return None
    error = arrival.error
    if error is None:
        return EvaluationError("Unknown", "evaluation failed")
    if error._live_exception is not None:
        return error._live_exception
    return EvaluationError(error.error_type, error.message)


def _suspended_record(record: _Request) -> bool:
    """Return whether a suspended submission holds a record that is not final."""
    ticket = record.ticket
    if ticket is None or ticket.state is not _TicketState.SUSPENDED:
        return False
    if record.state is _RequestState.WAITING:
        return True
    return record.state is _RequestState.SETTLED_OPEN and not record.final_produced


def _arrival_update(arrival: _Arrival) -> EvaluationUpdate:
    """Return the update one delivered result carries over its valid rows."""
    valid = np.flatnonzero(np.asarray(arrival.valid, dtype=bool))
    ids = np.asarray(arrival.candidate_ids[valid], dtype=np.int64)
    result = None
    if len(ids):
        result = EvaluationResult(
            np.asarray(arrival.f, dtype=np.float64)[valid],
            np.asarray(arrival.g, dtype=np.float64)[valid],
            candidate_ids=np.array(ids, dtype=np.int64),
        )
    status = arrival.status[0] if arrival.status else EvaluationStatus.COMPLETED
    return EvaluationUpdate(
        np.int64(arrival.request_id),
        status,
        np.array(ids, dtype=np.int64),
        result,
        arrival.error,
        int(arrival.sequence),
    )


def _arrival_rows(
    arrival: _Arrival,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the valid rows one delivered result establishes, in its own order."""
    ids, f, g, _cv = _arrival_true_rows(arrival)
    return ids, f, g


def _arrival_true_rows(
    arrival: _Arrival,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the valid rows and their derived cv, in delivery order."""
    valid = np.flatnonzero(np.asarray(arrival.valid, dtype=bool))
    return (
        np.asarray(arrival.candidate_ids[valid], dtype=np.int64),
        np.asarray(arrival.f, dtype=np.float64)[valid],
        np.asarray(arrival.g, dtype=np.float64)[valid],
        np.asarray(arrival.cv, dtype=np.float64)[valid],
    )


class _ReleasedRows(NamedTuple):
    """The valid rows of one released delivered result or folded replicate record."""

    candidate_ids: np.ndarray
    f: np.ndarray
    g: np.ndarray
    cv: np.ndarray
    request_id: int


def _promotion_rows(
    entry: _Plan, prefix: list[_Arrival]
) -> tuple[np.ndarray, Any, Any] | None:
    """Return a promotion plan's combined rows once both parts arrived."""
    if not prefix or not any(len(record.candidate_ids) for record in entry.records):
        return None
    updates: dict[int, list[EvaluationUpdate]] = {}
    for arrival in prefix:
        updates.setdefault(int(arrival.request_id), []).append(_arrival_update(arrival))
    combined = _combine_plan_updates(
        entry.records,
        updates,
        _arrival_update(prefix[-1]),
    )
    if combined.result is None or not len(combined.candidate_ids):
        return None
    return (
        np.asarray(combined.candidate_ids, dtype=np.int64),
        combined.result.f,
        combined.result.g,
    )


def _first_request_id(entry: _Plan, arrivals: list[_Arrival]) -> int:
    """Return the request ID of the first request of a released record."""
    ticket = entry.ticket
    if ticket is None or not ticket.requests:
        return int(arrivals[-1].request_id)
    return int(ticket.requests[0].request_id)


def _cv_for_rows(optimization: Any, g: np.ndarray, x: Any = None) -> np.ndarray:
    if optimization is None:
        return np.zeros(len(g), dtype=np.float64)
    if x is None:
        x = np.empty((len(g), 0), dtype=float)
    return np.asarray(optimization.aggregate_cv(g, x), dtype=np.float64)


def _plan_rows(
    entry: _Plan,
    arrivals: list[_Arrival],
    optimization: Any = None,
    *,
    final_status: EvaluationStatus | None = None,
) -> list[_ReleasedRows]:
    """Return the row sets one plan's delivered results establish."""
    from saealib.execution._violation_values import collection_x

    def rows_x(ids: np.ndarray) -> Any:
        if optimization is None:
            return None
        x = collection_x(entry.candidates, rows_for(entry.candidates, ids))
        return x

    result: list[_ReleasedRows] = []
    if entry.promotion:
        rows = _promotion_rows(entry, arrivals)
        if rows is None:
            return []
        cv = _cv_for_rows(optimization, rows[2], rows_x(rows[0]))
        return [_ReleasedRows(*rows, cv, _first_request_id(entry, arrivals))]
    if entry.replicate:
        skips = (
            optimization is not None and optimization.tables.ledger.on_failure == "skip"
        )
        for records in entry.request_groups().values():
            own = {int(record.request_id) for record in records}
            part = [item for item in arrivals if int(item.request_id) in own]
            if final_status is not None and any(map(_suspended_record, records)):
                status = final_status
            elif skips and part and _skipped_replicate(part[-1]):
                status = EvaluationStatus.COMPLETED
            else:
                status = None
            rows = (
                _replicate_rows(entry, part)
                if status is None
                else _replicate_rows(entry, part, final_status=status)
            )
            if rows is not None:
                cv = _cv_for_rows(optimization, rows[2], rows_x(rows[0]))
                first = int(records[0].request_id)
                result.append(_ReleasedRows(*rows, cv, first))
        return result
    for arrival in arrivals:
        ids, f, g, cv = _arrival_true_rows(arrival)
        if len(ids):
            result.append(_ReleasedRows(ids, f, g, cv, int(arrival.request_id)))
    return result


def _finished_replicate_arrivals(
    entry: _Plan, arrivals: list[_Arrival]
) -> list[_Arrival]:
    """Leave out the delivered results of a request with a replicate still under way."""
    finals = {int(arrival.request_id) for arrival in arrivals if arrival.final}
    unfinished: set[int] = set()
    for records in entry.request_groups().values():
        own = {int(record.request_id) for record in records}
        under_way = {
            int(record.request_id)
            for record in records
            if not _suspended_record(record)
        }
        if not under_way <= finals:
            unfinished |= own
    return [item for item in arrivals if int(item.request_id) not in unfinished]


def _skipped_replicate(arrival: _Arrival) -> bool:
    """Return whether a delivered result closes its replicate as failed or timed out."""
    record = arrival.record
    return arrival.final and (
        arrival.block_status is EvaluationStatus.FAILED
        or (record is not None and record.closing_reason is _ClosingReason.TIMEOUT)
    )


def _replicate_rows(
    entry: _Plan,
    arrivals: list[_Arrival],
    *,
    final_status: EvaluationStatus | None = None,
) -> tuple[np.ndarray, Any, Any] | None:
    """Return the folded rows of one replicated request, or ``None`` when absent.

    The delivered results belong to the replicates of a single request of the plan.

    ``final_status`` replaces the status the fold gives its last update, with
    no value; a status other than ``COMPLETED`` therefore leaves no rows.
    """
    ticket = entry.ticket
    if ticket is None or not arrivals:
        return None
    requests = list(ticket.requests)
    if not any(len(request.candidate_ids) for request in requests):
        return None
    updates: dict[int, list[EvaluationUpdate]] = {}
    for arrival in arrivals:
        updates.setdefault(int(arrival.request_id), []).append(_arrival_update(arrival))
    final = _arrival_update(arrivals[-1])
    if final_status is not None:
        final = EvaluationUpdate(
            final.request_id,
            final_status,
            final.candidate_ids,
            None,
            final.error,
            final.sequence,
        )
    folded = _aggregate_repeated_updates(ticket, updates, final)
    if folded.result is None or not len(folded.candidate_ids):
        return None
    return (
        np.asarray(folded.candidate_ids, dtype=np.int64),
        np.asarray(folded.result.f, dtype=np.float64),
        np.asarray(folded.result.g, dtype=np.float64),
    )


def _apply_true_rows(owner: Any, rows: tuple[Any, ...]) -> None:
    """Write one established row set into the matching rows of *owner*."""
    ids = np.asarray(rows[0], dtype=np.int64)
    apply_true_rows(
        owner,
        ids,
        np.asarray(rows[1], dtype=np.float64),
        np.asarray(rows[2], dtype=np.float64),
        np.asarray(rows[3], dtype=np.float64),
    )


def _split_plan(plan: EvaluationPlan, chunks: int) -> EvaluationPlan:
    """Split a single-request plan into ``chunks`` requests over its rows."""
    if (
        chunks <= 1
        or len(plan.requests) != 1
        or plan.completion_rule != "all_requests_completed"
    ):
        return plan
    request = plan.requests[0]
    rows = len(request.candidate_ids)
    if rows <= 1:
        return plan
    chunks = min(chunks, rows)
    raw_cost = request.metadata.get("estimated_cost", rows)
    total_cost = (
        float(raw_cost)
        if isinstance(raw_cost, (int, float, np.integer, np.floating))
        and not isinstance(raw_cost, bool)
        else float(rows)
    )
    parts: list[PlannedEvaluation] = []
    chunks_of_ids = np.array_split(
        np.asarray(request.candidate_ids, dtype=np.int64), chunks
    )
    for ids in chunks_of_ids:
        cost = total_cost * len(ids) / rows
        metadata = dict(request.metadata)
        metadata["estimated_cost"] = float(cost)
        parts.append(
            PlannedEvaluation(
                candidate_ids=np.asarray(ids, dtype=np.int64),
                replicates=request.replicates,
                fidelity=request.fidelity,
                metadata=metadata,
            )
        )
    return EvaluationPlan(requests=tuple(parts), completion_rule=plan.completion_rule)


def _refuse_plan_fidelity(plan: EvaluationPlan) -> None:
    """Refuse a planned request that carries a fidelity level."""
    for request in plan.requests:
        if request.fidelity is not None:
            raise ValidationError(
                "a planned request cannot carry a fidelity level in this beta: "
                "a lower fidelity level could be returned as the answer; evaluate "
                "through the objective function instead"
            )


def _require_plan_rows(plan: EvaluationPlan, candidates: Population, role: str) -> None:
    """Refuse a plan that names a candidate the proposal does not carry."""
    known = set(np.asarray(candidates.get_array("id")[: len(candidates)]).tolist())
    for request in plan.requests:
        missing = [
            int(value) for value in request.candidate_ids if int(value) not in known
        ]
        if missing:
            raise ValidationError(
                f"the root component's role {_ROLE!r} method {role!r} returned a "
                f"plan naming candidate {missing[0]} that its candidates do not "
                "carry"
            )


def _replace_row_values(
    source: Population, target: Population, count: int
) -> dict[str, np.ndarray]:
    """Align *source* columns to *target* schema for ``ReplaceInPopulation``."""
    required = [name for name in ("f", "g", "cv") if name in target.schema]
    missing = [name for name in required if name not in source.schema]
    if missing:
        raise ValidationError(
            "ReplaceInPopulation rows are missing required evaluated column(s): "
            f"{missing}"
        )
    values: dict[str, np.ndarray] = {}
    for name, target_attr in target.schema.items():
        if name in {"id", "x"}:
            continue
        if name not in source.schema:
            values[name] = np.full(
                (count, *target_attr.shape),
                UNKNOWN_SOURCE_CODE
                if name == OBJECTIVE_SOURCE_COLUMN
                else target_attr.default,
                dtype=target_attr.dtype,
            )
            continue
        source_values = source.get_array(name)
        expected_shape = (count, *target_attr.shape)
        if source_values.shape != expected_shape:
            raise ValidationError(
                f"ReplaceInPopulation column {name!r} shape "
                f"{source_values.shape!r} does not match target schema shape "
                f"{expected_shape!r}"
            )
        if name in {"f", "g", "cv"}:
            values[name] = np.asarray(
                _rows_value(source_values, expected_shape, name),
                dtype=target_attr.dtype,
            )
            continue
        values[name] = np.asarray(source_values, dtype=target_attr.dtype).copy()
    return values


def _copy_collection(source: Any) -> Any:
    """Return a copy of a state collection with independent row storage.

    The copy keeps every option the published collection was built with, so a
    Pareto archive keeps its direction, constraints, and identity key, and a
    collection of a space without an ``x`` column keeps the key it was built
    with.
    """
    capacity = max(len(source), _INITIAL_CAPACITY)
    if isinstance(source, ParetoArchive):
        copied = _new_pareto_archive(
            source,
            source.attrs,
            capacity,
            genomes=(
                None
                if isinstance(source.genomes, DenseVectorBatch)
                else source.genomes.take([])
            ),
            dense=getattr(source, "_dense_numeric_view", None),
            stored_options=source,
        )
        copied._run_token = source._run_token
    else:
        copied = source.empty_like(capacity=capacity)
    copied._extend_internal(
        source,
        preserve_ids=True,
        allow_duplicate_ids=getattr(source, "duplicate_policy", None) == "append",
    )
    _isolate_object_columns(copied)
    copied._copy_alias_state_from(source)
    keys = getattr(source, "_evaluation_arrival_keys", None)
    if keys is not None:
        copied._evaluation_arrival_keys = set(keys)
    return copied


def _isolate_object_columns(collection: Any) -> None:
    """Deep-copy every object column so copies share no mutable cells."""
    data = getattr(collection, "_data", None)
    if not isinstance(data, dict):
        return
    for name, array in list(data.items()):
        if not isinstance(array, np.ndarray) or not array.dtype.hasobject:
            continue
        try:
            data[name] = copy.deepcopy(array)
        except Exception as error:
            raise ValidationError(
                f"object column {name!r} holds a value that cannot be copied "
                f"({type(error).__name__}: {error})"
            ) from error


def _deepcopy_object_cell(value: Any, name: str) -> Any:
    """Return an independent copy of one object-column cell."""
    try:
        return copy.deepcopy(value)
    except Exception as error:
        raise ValidationError(
            f"object column {name!r} holds a value that cannot be copied "
            f"({type(error).__name__}: {error})"
        ) from error


def _new_pareto_archive(
    owner: Any,
    attributes: list[PopulationAttribute],
    capacity: int,
    *,
    genomes: Any,
    dense: Any,
    stored_options: Any = None,
) -> ParetoArchive:
    """Create a Pareto archive with the direction and key of the problem."""
    options: dict[str, Any] = {
        "direction": owner.direction,
        "genomes": genomes,
        "dense_numeric_view": dense,
    }
    if stored_options is not None:
        options.update(
            {
                "dominator": stored_options.dominator,
                "eps_cv": stored_options.eps_cv,
                "constraints": (
                    list(stored_options.constraints)
                    if stored_options.constraints
                    else None
                ),
                "key_attr": stored_options.key_attr,
                "atol": stored_options.atol,
                "rtol": stored_options.rtol,
                "duplicate_policy": stored_options.duplicate_policy,
                "space": getattr(stored_options, "space", None),
            }
        )
    elif not any(attribute.name == "x" for attribute in attributes):
        options.update({"key_attr": "id", "space": owner.space})
    archive = ParetoArchive(attributes, capacity, **options)
    archive.constraints = list(owner.constraints) if owner.constraints else None
    return archive


def _arrival_ticket(arrival: _Arrival) -> _PlanTicket | None:
    """Return the current submission of one delivered result's request record."""
    record = arrival.record
    return arrival.ticket if record is None else record.ticket


def _apply_row_arrival(optimization: Any, rows_owner: Any, arrival: _Arrival) -> None:
    """Apply the confirmed rows of one delivered result to a row request owner."""
    rows = _arrival_true_rows(arrival)
    if len(rows[0]):
        _apply_true_rows(rows_owner, rows)


def _receive_genomes(optimization: Any, x: Any) -> Any:
    """Return the detached genome batch a child receive request names."""
    space = optimization.problem.space
    batch = type(optimization.published.population.genomes)
    try:
        if isinstance(x, GenomeBatch):
            genomes = x
        elif space.services.get("DenseNumericView") is not None:
            array = np.asarray(x)
            if array.dtype.kind not in "iuf":
                raise ValidationError("the values are not numeric")
            genomes = batch(np.atleast_2d(array))
        else:
            genomes = batch([x])
        genomes = genomes.take(np.arange(len(genomes), dtype=np.intp))
        _check_row_genomes(space, genomes)
        return genomes
    except (ValidationError, TypeError, ValueError) as error:
        raise ValidationError(
            f"{optimization.position}: receive refused x: {error}"
        ) from error


def _check_row_genomes(space: Any, genomes: Any) -> None:
    """Refuse the genomes of a row request the problem space does not accept."""
    result = space.validate(genomes)
    if not result.valid:
        reasons = "; ".join(result.errors) or "one or more rows are invalid"
        raise ValidationError(
            f"a row request needs genomes the problem space accepts: {reasons}"
        )


def _owned_rows_request(optimization: Any, command: Any) -> Any:
    """Return the row request the run holds for the next trial.

    The acceptance is one for both kinds of row request, in the order the
    evaluated-row request always used: the genomes are detached from the
    caller's batch, the values are copied into arrays when the command carries
    them, and the detached batch is validated by the problem's space.  The space
    therefore never sees a request whose values are missing, and the bytes the
    space accepted are the bytes the run stores even when converting the values
    calls back into user code.  A request is refused when a controller asks for
    it while it decides.

    Parameters
    ----------
    optimization : _Optimization
        Optimization the request is made for.
    command : _AppendEvaluatedRows or _AppendUnevaluatedRows
        Request the caller built.

    Returns
    -------
    _AppendEvaluatedRows or _AppendUnevaluatedRows
        Request holding the accepted values and the detached genomes, of the
        kind the caller built.

    Raises
    ------
    ValidationError
        If a controller asks for rows, if the problem's space refuses the
        batch, or if a value of an evaluated-row request is missing, misshaped,
        not numeric, or not a number, or if constraint values are given for an
        unconstrained problem.
    ConfigurationError
        If the published tree refuses rows for the target record.
    """
    runtime = optimization._run
    commit = runtime._commit
    if commit is not None and commit.controller_source is not None:
        raise ValidationError(
            f"{commit.controller_source} cannot add rows: a controller changes "
            "components and parameters only"
        )
    optimization._check_takes_rows(command.target)
    problem = optimization.problem
    rows = len(command.genomes)
    genomes = command.genomes.take(np.arange(rows, dtype=np.intp))
    if isinstance(command, _AppendUnevaluatedRows):
        values = None
    else:
        f = _rows_value(command.f, (rows, problem.n_obj), "f")
        if problem.n_constraints:
            g = _rows_value(command.g, (rows, problem.n_constraints), "g")
            cv = _rows_value(command.cv, (rows,), "cv")
        elif command.g is not None or command.cv is not None:
            raise ValidationError(
                "a row request on an unconstrained problem carries no constraint "
                "values; leave 'g' and 'cv' empty"
            )
        else:
            g = np.zeros((rows, 0))
            cv = np.zeros(rows)
        values = (f, g, cv)
    _check_row_genomes(problem.space, genomes)
    if values is None:
        return _AppendUnevaluatedRows(genomes=genomes, target=command.target)
    f, g, cv = values
    return _AppendEvaluatedRows(
        genomes=genomes,
        f=f,
        g=g,
        cv=cv,
        target=command.target,
    )


def _rows_value(value: Any, shape: tuple[int, ...], name: str) -> Any:
    """Return one value array of a row request, owned and refused unless it fits."""
    if value is None:
        raise ValidationError(f"a row request needs {name!r} values of shape {shape}")
    try:
        array = np.array(value, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as error:
        raise ValidationError(f"a row request needs numeric {name!r} values") from error
    if array.shape != shape:
        raise ValidationError(
            f"a row request needs {name!r} values of shape {shape}, not {array.shape}"
        )
    if np.isnan(array).any():
        raise ValidationError(f"a row request needs {name!r} values that are not NaN")
    return array


def _queued_row_count(optimization: Any) -> int:
    """Return how many queue entries a fresh trial takes.

    A trial takes the evaluated entries at the head of the queue and stops at
    the first entry that still needs its values, so an entry the commit point
    held back keeps the request order of everything behind it.
    """
    count = 0
    for request in optimization._rows:
        if isinstance(request, _AppendUnevaluatedRows):
            break
        count += 1
    return count


def _append_evaluated_rows(optimization: Any, trial: Any, requests: list[Any]) -> None:
    """Record evaluated rows of the queue in one trial's working collections.

    The rows are fixed by the caller before it runs any callout, so a request
    queued from inside the intake waits for a later trial.  A row takes the
    candidate ID the entry carries when it already has one, and an ID of the
    run's allocator otherwise; it enters through `_intake`, which records it
    without evaluating or charging it.  The trial is the unit of the change: its
    rollback discards these rows, and its publication retires them.
    """
    for request in requests:
        rows = len(request.genomes)
        ids = request.candidate_ids
        if ids is None:
            ids = optimization._run.allocator.allocate(rows)
        before_population = (
            trial.population.extract(np.arange(len(trial.population), dtype=np.intp))
            if request.target == _POPULATION_TARGET
            else None
        )
        owner = trial.population.empty_like(capacity=rows)
        owner._extend_internal(
            {"id": ids, "genomes": request.genomes}, preserve_ids=True
        )
        from saealib.execution._violation_values import collection_x

        x = collection_x(owner)
        cv = np.asarray(optimization.aggregate_cv(request.g, x), dtype=np.float64)
        apply_true_rows(owner, ids, request.f, request.g, cv)
        _intake(
            owner,
            np.arange(rows, dtype=np.intp),
            trial.archive,
            trial.pareto_archive,
            population=(
                trial.population if request.target == _POPULATION_TARGET else None
            ),
            columns=None,
            run=optimization._run,
            problem=optimization.problem,
        )
        if before_population is not None:
            optimization._notify_population_change(before_population, trial.population)
        optimization._run._check_close()
        optimization._run._check_fatal()


_EVALUATION_COLUMNS = (
    "request_id",
    "sequence",
    "attempt",
    "status_code",
    "failed",
    "cost",
    "noise",
    "function",
    "args",
)


def _evaluation_attributes(
    attributes: list[PopulationAttribute], problem: Any
) -> list[PopulationAttribute]:
    """Return the schema of the library evaluations archive."""
    attributes = list(attributes)
    present = {attribute.name for attribute in attributes}
    extra = (
        PopulationAttribute("request_id", np.int64, (), -1),
        PopulationAttribute("sequence", np.int64, (), -1),
        PopulationAttribute("attempt", np.int64, (), -1),
        PopulationAttribute("status_code", np.int64, (), -1),
        PopulationAttribute("failed", np.bool_, (), False),
        PopulationAttribute("cost", np.float64, (), np.nan),
        PopulationAttribute("noise", np.float64, (int(problem.n_obj),), np.nan),
        PopulationAttribute("function", np.dtype("U64"), (), "main"),
        PopulationAttribute("args", np.dtype("U64"), (), "{}"),
    )
    attributes.extend(item for item in extra if item.name not in present)
    return attributes


def _empty_named_archive(
    problem: Any,
    attributes: list[PopulationAttribute],
    rng: Any,
    run_token: object,
    *,
    duplicate_policy: str = "keep_first",
) -> Archive:
    """Create one empty named archive with the optimization's schema."""
    genomes = problem.space.sample(0, rng)
    dense = problem.space.services.get("DenseNumericView")
    archive = Archive(
        attributes,
        _INITIAL_CAPACITY,
        genomes=genomes.take([]),
        dense_numeric_view=dense,
        space=problem.space,
        duplicate_policy=duplicate_policy,
    )
    archive._run_token = run_token
    archive._refresh_in_bounds()
    return archive


def _empty_evaluations_archive(
    problem: Any,
    attributes: list[PopulationAttribute],
    rng: Any,
    run_token: object,
) -> Archive:
    """Create the empty library evaluations archive."""
    return _empty_named_archive(
        problem,
        _evaluation_attributes(attributes, problem),
        rng,
        run_token,
        duplicate_policy="append",
    )


def _empty_method_archive(
    problem: Any,
    attributes: list[PopulationAttribute],
    rng: Any,
    run_token: object,
) -> Archive:
    """Create an empty method archive with the optimization's schema."""
    return _empty_named_archive(problem, attributes, rng, run_token)


def _empty_archive_like(archive: Any) -> Any:
    """Return an empty archive of the same class and schema as ``archive``."""
    return archive.empty_like(capacity=max(len(archive), _INITIAL_CAPACITY))


def _archive_source_collection(rows: Any) -> Any:
    """Return the collection whose rows one assignment supplies."""
    if isinstance(rows, ArchiveSnapshotView):
        collection = object.__getattribute__(rows, "_collection")
        count = object.__getattribute__(rows, "_rows")
        if len(collection) != count:
            return collection.extract(np.arange(count, dtype=np.intp))
        return collection
    if isinstance(rows, Population):
        return rows
    if hasattr(rows, "extract") and hasattr(rows, "schema"):
        return rows.extract(np.arange(len(rows), dtype=np.intp))
    raise ValidationError(
        "a named archive can be replaced only by a Population or a named "
        f"archive view, not {_component_name(rows)}"
    )


def _archive_from_rows(base: Any, rows: Any, *, optimization: Any = None) -> Any:
    """Return an independent method archive holding exactly ``rows``."""
    source = _archive_source_collection(rows)
    base_token = getattr(base, "_run_token", None)
    source_token = getattr(source, "_run_token", None)
    if (
        base_token is not None
        and source_token is not None
        and source_token is not base_token
    ):
        raise ValidationError(
            "named archive rows belong to another run and cannot be assigned "
            "to this optimization"
        )
    schema = getattr(source, "schema", {})
    if "id" in getattr(base, "schema", {}) and "id" not in schema and len(source):
        raise ValidationError(
            "named archive rows need a candidate ID column; assign rows from a "
            "Population or archive view that carries candidate IDs"
        )
    if "id" in schema and len(source):
        ids = np.asarray(source.get_array("id")[: len(source)])
        if ids.dtype.kind not in "iu":
            raise ValidationError(
                "named archive rows need an integer candidate ID column"
            )
        if np.any(ids == -1):
            if isinstance(rows, Population) and optimization is not None:
                _assign_ids(
                    optimization.tables.hooks,
                    (optimization.position, _ROLE, "archives"),
                    [rows],
                    False,
                )
                ids = np.asarray(source.get_array("id")[: len(source)])
            if np.any(ids == -1):
                raise ValidationError(
                    "named archive rows need assigned candidate IDs; assign the "
                    "rows after the run numbers the candidates, or set the id "
                    "column before assigning the archive"
                )
        if np.any(ids < 0):
            raise ValidationError("named archive rows need non-negative candidate IDs")
    result = base.empty_like(capacity=max(len(source), _INITIAL_CAPACITY))
    result.clear()
    result._clear_aliases()
    columns = {
        name: source.get_array(name)
        for name in result.schema
        if name in getattr(source, "schema", {})
    }
    _validate_column_data(result.schema, columns)
    if getattr(result, "duplicate_policy", None) == "keep_first":
        plan = _assignment_first_rows(result, source)
        if plan is not None:
            kept_rows, duplicate_rows = plan
            _bulk_assign_rows(result, source, columns, kept_rows, duplicate_rows)
            for source_id, target_id in getattr(source, "_aliases", {}).items():
                result._record_alias(int(source_id), int(target_id))
            return result
    warned = False
    for row in range(len(source)):
        entry: dict[str, Any] = {
            "genome": source.genomes.take(np.asarray([row], dtype=np.intp))
        }
        for name, column in columns.items():
            value = column[row]
            if np.dtype(column.dtype) == np.dtype(object):
                entry[name] = _deepcopy_object_cell(value, name)
            else:
                entry[name] = np.array(column[row, ...], copy=True)
        before = len(result)
        kept = result.add(entry)
        if (
            not warned
            and kept is not None
            and 0 <= int(kept) < before
            and _assigned_row_differs(result, int(kept), entry)
        ):
            warned = True
            warnings.warn(
                "assigned rows repeat a point with different values; the named "
                "archive keeps the first row and its values",
                RuntimeWarning,
                stacklevel=3,
            )
    for source_id, target_id in getattr(source, "_aliases", {}).items():
        result._record_alias(int(source_id), int(target_id))
    return result


def _assignment_first_rows(
    result: Any, source: Any
) -> tuple[list[int], list[tuple[int, int]]] | None:
    """Return the first row of each point and each duplicate's first row."""
    count = len(source)
    identity = getattr(result, "_identity_mode", None)
    if identity == "fingerprint":
        service = getattr(result, "_fingerprint_service", None)
        if service is None:
            raise ValidationError(
                "Archive duplicate detection requires FingerprintService"
            )
        kept_rows: list[int] = []
        duplicate_rows: list[tuple[int, int]] = []
        if not count:
            return kept_rows, duplicate_rows
        fingerprints = service.fingerprint(source.genomes)
        if len(fingerprints) != count:
            raise ValidationError(
                "FingerprintService must return one fingerprint per genome"
            )
        first_by_fingerprint: dict[Any, int] = {}
        for row, fingerprint in enumerate(fingerprints):
            first = first_by_fingerprint.get(fingerprint)
            if first is None:
                first_by_fingerprint[fingerprint] = row
                kept_rows.append(row)
            else:
                duplicate_rows.append((row, first))
        return kept_rows, duplicate_rows
    if identity == "equivalence":
        genomes = source.genomes
        from saealib.population.genome import DenseVectorBatch
        from saealib.space._vector import _VectorEquivalenceService

        service = getattr(result, "_equivalence_service", None)
        if isinstance(genomes, DenseVectorBatch) and isinstance(
            service, _VectorEquivalenceService
        ):
            return _dense_equivalence_first_rows(
                genomes.array, float(result.atol), float(result.rtol)
            )
    return None


def _dense_equivalence_first_rows(
    matrix: np.ndarray, atol: float, rtol: float
) -> tuple[list[int], list[tuple[int, int]]] | None:
    """Find first rows under dense isclose equivalence using a KD-tree index."""
    values = np.asarray(matrix, dtype=float)
    count = len(values)
    if not count:
        return [], []
    if not np.isfinite(values).all():
        return None
    from scipy.spatial import (
        cKDTree,  # type: ignore  # cKDTree has no bundled type stubs
    )

    tree = cKDTree(values)
    kept_mask = np.zeros(count, dtype=bool)
    kept_rows: list[int] = []
    duplicate_rows: list[tuple[int, int]] = []
    chunk_size = 512
    for start in range(0, count, chunk_size):
        stop = min(count, start + chunk_size)
        query = values[start:stop]
        radii = atol + rtol * np.max(np.abs(query), axis=1) if rtol else atol
        candidates = tree.query_ball_point(query, r=radii, p=np.inf, return_sorted=True)
        for offset, row in enumerate(range(start, stop)):
            matched: int | None = None
            for candidate in candidates[offset]:
                earlier = int(candidate)
                if earlier >= row:
                    break
                if not kept_mask[earlier]:
                    continue
                if np.all(
                    np.isclose(values[earlier], values[row], atol=atol, rtol=rtol)
                ):
                    matched = earlier
                    break
            if matched is None:
                kept_mask[row] = True
                kept_rows.append(row)
            else:
                duplicate_rows.append((row, matched))
    return kept_rows, duplicate_rows


def _bulk_assign_rows(
    result: Any,
    source: Any,
    columns: Mapping[str, np.ndarray],
    kept_rows: list[int],
    duplicate_rows: list[tuple[int, int]],
) -> None:
    """Append the first row of each point once and record duplicate aliases."""
    count = len(source)
    ids_column = columns.get("id")
    kept_index = np.asarray(kept_rows, dtype=np.intp)
    if count and ids_column is not None:
        kept_ids = np.asarray(ids_column)[kept_index]
        kept_id_rows: dict[int, int] = {}
        for row, value in zip(kept_rows, kept_ids.tolist(), strict=True):
            candidate_id = int(value)
            if candidate_id in kept_id_rows:
                raise ValidationError(f"Duplicate candidate id {candidate_id}")
            kept_id_rows[candidate_id] = row
        for row, first_row in duplicate_rows:
            incoming = int(ids_column[row])
            existing = int(ids_column[first_row])
            if incoming != existing and incoming in kept_id_rows:
                raise ValidationError(f"Duplicate candidate id {incoming}")
    if kept_rows:
        payload: dict[str, Any] = {"genomes": source.genomes.take(kept_index)}
        for name, column in columns.items():
            selected = column[kept_index]
            if np.dtype(column.dtype).hasobject:
                copied = np.empty(selected.shape, dtype=selected.dtype)
                for position in np.ndindex(selected.shape):
                    copied[position] = _deepcopy_object_cell(selected[position], name)
                payload[name] = copied
            else:
                payload[name] = np.array(selected, copy=True)
        result._extend_internal(payload, preserve_ids=True)
    kept_position = {
        source_row: position for position, source_row in enumerate(kept_rows)
    }
    warned = False
    for row, first_row in duplicate_rows:
        if not warned:
            entry: dict[str, Any] = {
                "genome": source.genomes.take(np.asarray([row], dtype=np.intp))
            }
            for name, column in columns.items():
                value = column[row]
                if np.dtype(column.dtype).hasobject:
                    entry[name] = _deepcopy_object_cell(value, name)
                else:
                    entry[name] = np.array(value, copy=True)
            if _assigned_row_differs(result, kept_position[first_row], entry):
                warned = True
                warnings.warn(
                    "assigned rows repeat a point with different values; the named "
                    "archive keeps the first row and its values",
                    RuntimeWarning,
                    stacklevel=4,
                )
        if ids_column is not None:
            result._record_alias(int(ids_column[row]), int(ids_column[first_row]))


def _assigned_row_differs(archive: Any, index: int, entry: Mapping[str, Any]) -> bool:
    """Return whether a kept duplicate row carries values different from *entry*."""
    for name in archive.schema:
        if name in {"id", "genome"} or name not in entry:
            continue
        left = archive.get_array(name)[index]
        right = entry[name]
        try:
            left_array = np.asarray(left)
            right_array = np.asarray(right)
            if left_array.dtype != object and right_array.dtype != object:
                if left_array.shape != right_array.shape:
                    return True
                if not np.array_equal(left_array, right_array, equal_nan=True):
                    try:
                        if not np.allclose(
                            left_array,
                            right_array,
                            rtol=1e-12,
                            atol=0.0,
                            equal_nan=True,
                        ):
                            return True
                        continue
                    except (TypeError, ValueError):
                        return True
                continue
        except (TypeError, ValueError):
            pass
        try:
            if left != right:
                return True
        except (TypeError, ValueError):
            return True
        if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
            try:
                if not np.array_equal(left, right):
                    return True
            except (TypeError, ValueError):
                return True
    return False


def _evaluation_arrival_key(arrival: Any) -> tuple[int, int, int, int, int]:
    """Return the de-duplication key of one evaluation record.

    The delivery serial separates consecutive retries of a step whose request
    number, sequence, status, and attempt repeat.
    """
    return (
        int(arrival.request_id),
        int(arrival.sequence),
        _evaluation_status_code(arrival.block_status),
        int(arrival.attempt),
        int(arrival.serial),
    )


def _evaluation_record_keys(archive: Any) -> set[tuple[int, int, int, int, int]]:
    """Return the de-duplication keys already stored in this archive object."""
    keys = getattr(archive, "_evaluation_arrival_keys", None)
    if keys is None:
        keys = set()
        archive._evaluation_arrival_keys = keys
    return keys


def _restore_evaluations(archive: Any, size: int) -> None:
    """Drop evaluation rows appended during a failed attempt."""
    if len(archive) > size:
        archive.truncate(size)
    archive.__dict__.pop("_evaluation_arrival_keys", None)


def _evaluation_default(attribute: PopulationAttribute) -> Any:
    """Return the default value of one evaluation column."""
    if isinstance(attribute.default, np.ndarray):
        return np.array(attribute.default, copy=True)
    if tuple(attribute.shape):
        return np.full(attribute.shape, attribute.default, dtype=attribute.dtype)
    return attribute.default


def _source_row_values(
    archive: Any,
    source: Any,
    row: int | None,
    payload: Any,
    payload_index: int | None,
) -> dict[str, Any]:
    """Return the candidate column values of one evaluation record."""
    schema = archive.schema
    values: dict[str, Any] = {}
    for name, attribute in schema.items():
        if name in _EVALUATION_COLUMNS:
            continue
        if source is not None and row is not None and name in source.schema:
            column = source.get_array(name)
            if np.dtype(column.dtype) == np.dtype(object):
                values[name] = _deepcopy_object_cell(column[row], name)
            else:
                values[name] = np.asarray(column[row]).copy()
        elif name == "x" and payload is not None and payload_index is not None:
            from saealib.space._services import DenseNumericView

            view_service = getattr(archive, "space", None)
            services = getattr(view_service, "services", None)
            dense = None
            if services is not None:
                service = services.get("DenseNumericView")
                if isinstance(service, DenseNumericView):
                    dense = service
            if dense is not None:
                view = np.asarray(dense.get_view(payload))
                values[name] = np.array(view[payload_index], copy=True)
            else:
                values[name] = _evaluation_default(attribute)
        else:
            values[name] = _evaluation_default(attribute)
    return values


def _remap_evaluation_ids(
    archive: Any,
    orphan_mapping: Mapping[tuple[int, int], int] | None,
    *,
    journal: Any = None,
) -> None:
    """Apply retained candidate ID mappings to staged evaluation rows."""
    if archive is None or not orphan_mapping or not len(archive):
        return
    schema = archive.schema
    if "id" not in schema or "request_id" not in schema:
        return
    ids = np.asarray(archive.get_array("id")[: len(archive)], dtype=np.int64)
    requests = np.asarray(
        archive.get_array("request_id")[: len(archive)], dtype=np.int64
    )
    updated = ids.copy()
    changed: list[tuple[int, int]] = []
    for row in range(len(archive)):
        target = orphan_mapping.get((int(requests[row]), int(ids[row])))
        if target is not None and int(target) != int(ids[row]):
            changed.append((row, int(ids[row])))
            updated[row] = int(target)
    if changed:
        if journal is not None:

            def restore(
                archive: Any = archive, changed: list[tuple[int, int]] = changed
            ) -> None:
                column = archive._mutable_column("id")
                for row, old in changed:
                    column[row] = old
                archive.mod_value()

            journal.record_restore(restore)
        column = archive._mutable_column("id")
        column[: len(archive)] = updated
        archive.mod_value()


def _append_evaluation_arrivals(
    archive: Any,
    arrivals: list[_Arrival],
    optimization: Any,
    population: Any,
    *,
    orphan_mapping: Mapping[tuple[int, int], int] | None = None,
    journal: Any = None,
) -> Any:
    """Append every new delivered result once to the evaluations archive in place."""
    keys = _evaluation_record_keys(archive)
    if orphan_mapping:
        _remap_evaluation_ids(archive, orphan_mapping, journal=journal)
    for arrival in arrivals:
        key = _evaluation_arrival_key(arrival)
        if key in keys:
            continue
        _append_evaluation_arrival(
            archive,
            arrival,
            optimization,
            population,
            orphan_mapping=orphan_mapping,
        )
        keys.add(key)
        if journal is not None:
            journal.record_restore(lambda keys=keys, key=key: keys.discard(key))
    return archive


def _evaluation_genomes(parts: list[tuple[Any, int]]) -> Any:
    """Return one batch with the genome of each evaluation row."""
    first = parts[0][0]
    if first is not None and all(batch is first for batch, _row in parts):
        return first.take(np.asarray([row for _batch, row in parts], dtype=np.intp))
    batches = []
    for batch, row in parts:
        if batch is None:
            raise ValidationError("an evaluation row has no genome")
        batches.append(batch.take(np.asarray([row], dtype=np.intp)))
    return type(batches[0]).concat(batches)


def _evaluation_columns(
    archive: Any, entries: list[dict[str, Any]], genomes: Any
) -> dict[str, Any]:
    """Return column arrays of evaluation rows plus their genomes."""
    columns: dict[str, Any] = {}
    count = len(entries)
    for name, attr in archive.schema.items():
        dtype = np.dtype(attr.dtype)
        if dtype == np.dtype(object):
            if attr.shape:
                values = np.empty((count, *attr.shape), dtype=object)
                for index, entry in enumerate(entries):
                    values[index] = entry[name]
            else:
                values = np.empty(count, dtype=object)
                for index, entry in enumerate(entries):
                    values[index] = entry[name]
            columns[name] = values
            continue
        if dtype.hasobject:
            values = np.empty(count, dtype=dtype)
            for index, entry in enumerate(entries):
                values[index] = entry[name]
            columns[name] = values
            continue
        values = np.array([entry[name] for entry in entries], dtype=dtype)
        expected = (count, *attr.shape)
        if values.shape != expected:
            values = values.reshape(expected)
        columns[name] = values
    columns["genome"] = genomes
    return columns


def _append_evaluation_arrival(
    archive: Any,
    arrival: _Arrival,
    optimization: Any,
    population: Any,
    *,
    orphan_mapping: Mapping[tuple[int, int], int] | None = None,
) -> None:
    """Append every row of one delivered result, including failed rows."""
    entry = optimization._arrival_plan(arrival)
    plan_candidates = None if entry is None else entry.candidates
    plan_rows: dict[int, int] = {}
    if plan_candidates is not None:
        plan_rows = {
            int(candidate_id): row
            for row, candidate_id in enumerate(plan_candidates.get_array("id"))
        }
    population_rows: dict[int, int] = {}
    if plan_candidates is None and population is not None:
        population_rows = {
            int(candidate_id): row
            for row, candidate_id in enumerate(population.get_array("id"))
        }
    payload = None
    payload_positions: dict[int, int] = {}
    record = arrival.record
    if record is not None and record.payload is not None:
        payload = record.payload
        payload_positions = {
            int(candidate_id): index
            for index, candidate_id in enumerate(record.candidate_ids)
        }
    status = _evaluation_status_code(arrival.block_status)
    entries: list[dict[str, Any]] = []
    genome_parts: list[tuple[Any, int]] = []
    for row, raw_id in enumerate(np.asarray(arrival.candidate_ids).tolist()):
        candidate_id = int(raw_id)
        valid = bool(arrival.valid[row])
        if plan_candidates is not None and candidate_id in plan_rows:
            source = plan_candidates
            source_row: int | None = plan_rows[candidate_id]
            payload_index = None
            genome_parts.append((source.genomes, source_row))
        elif candidate_id in population_rows:
            source = population
            source_row = population_rows[candidate_id]
            payload_index = None
            genome_parts.append((source.genomes, source_row))
        else:
            source = None
            source_row = None
            payload_index = payload_positions.get(candidate_id)
            if payload is not None and payload_index is not None:
                genome_parts.append((payload, payload_index))
            else:
                genome_parts.append((None, 0))
        values = _source_row_values(archive, source, source_row, payload, payload_index)
        if "id" in archive.schema:
            stored_id = candidate_id
            if orphan_mapping is not None:
                stored_id = int(
                    orphan_mapping.get(
                        (int(arrival.request_id), candidate_id), candidate_id
                    )
                )
            values["id"] = np.int64(stored_id)
        if "f" in archive.schema:
            values["f"] = np.array(arrival.f[row], dtype=np.float64, copy=True)
        if "g" in archive.schema:
            values["g"] = np.array(arrival.g[row], dtype=np.float64, copy=True)
        if "cv" in archive.schema:
            values["cv"] = float(arrival.cv[row])
        if OBJECTIVE_SOURCE_COLUMN in archive.schema:
            values[OBJECTIVE_SOURCE_COLUMN] = np.uint8(
                OBJECTIVE_SOURCE_CODES["true"] if valid else UNKNOWN_SOURCE_CODE
            )
        if CONSTRAINT_SOURCE_COLUMN in archive.schema:
            values[CONSTRAINT_SOURCE_COLUMN] = np.uint8(
                _CONSTRAINT_SOURCE_CODES["true"]
                if valid
                else _CONSTRAINT_SOURCE_CODES["unrecorded"]
            )
        values["request_id"] = np.int64(arrival.request_id)
        values["sequence"] = np.int64(arrival.sequence)
        values["attempt"] = np.int64(arrival.attempt)
        values["status_code"] = np.int64(status)
        values["failed"] = np.bool_(not valid)
        values["cost"] = float(arrival.cost[row])
        values["noise"] = np.array(arrival.noise[row], dtype=np.float64, copy=True)
        values["function"] = "main"
        values["args"] = "{}"
        entries.append(values)
    if not entries:
        return
    genomes = _evaluation_genomes(genome_parts)
    columns = _evaluation_columns(archive, entries, genomes)
    from saealib.population._population import Population as _Population

    _Population._extend_internal(
        archive,
        columns,
        preserve_ids=True,
        allow_duplicate_ids=True,
    )


def _empty_collections(
    problem: Any, attributes: list[PopulationAttribute], rng: Any, run_token: object
) -> tuple[Population, Archive, ParetoArchive]:
    """Create the empty collections a run starts from."""
    genomes = problem.space.sample(0, rng)
    dense = problem.space.services.get("DenseNumericView")
    population = Population(
        attributes,
        _INITIAL_CAPACITY,
        genomes=genomes,
        dense_numeric_view=dense,
        space=problem.space,
    )
    archive = Archive(
        attributes,
        _INITIAL_CAPACITY,
        genomes=genomes.take([]),
        dense_numeric_view=dense,
        space=problem.space,
    )
    pareto_archive = _new_pareto_archive(
        problem,
        attributes,
        _INITIAL_CAPACITY,
        genomes=genomes.take([]),
        dense=dense,
    )
    population._run_token = run_token
    archive._run_token = run_token
    pareto_archive._run_token = run_token
    population._refresh_in_bounds()
    archive._refresh_in_bounds()
    pareto_archive._refresh_in_bounds()
    return population, archive, pareto_archive


def _mode_facts(
    root: Any,
    max_pending: int | None,
    failed_trial_results: str,
    call: Any = None,
    *,
    position: Position = Position.root(),
) -> tuple[Any, Any, BaseException | None]:
    """Read and validate an optimization's ``completion`` and ``refill`` facts.

    Parameters
    ----------
    root : Any
        Root component of the optimization.
    max_pending : int or None
        Pending limit the run was built with; without one, ``refill`` is off.
    failed_trial_results : str
        Result mode the run was built with.
    call : callable, optional
        Wrapper of every getter and user-defined comparison, called as
        ``call(position, fn)``.  Without one, the calls run directly.

    Returns
    -------
    completion : Any
        Value the root's ``completion`` getter returned.
    refill : Any
        Value the root's ``refill`` getter returned.
    failure : ValidationError or ConfigurationError or None
        The first invalid fact or combination, when one is invalid.
    """

    def read(fn: Any) -> Any:
        return fn() if call is None else call(position, fn)

    completion = read(lambda: getattr(root, "completion", "complete_batch"))
    failure = read(lambda: _mode_failure(completion, failed_trial_results))
    if failure is not None:
        return completion, False, failure
    refill = read(lambda: getattr(root, "refill", False))
    failure = read(
        lambda: _combination_failure(
            completion,
            bool(refill) and max_pending is not None,
            failed_trial_results,
        )
    )
    return completion, refill, failure


def _mode_failure(completion: Any, failed_trial_results: str) -> BaseException | None:
    """Return the error of an invalid completion or result mode."""
    if completion not in _COMPLETION_MODES:
        return ValidationError(
            f"completion must be one of {sorted(_COMPLETION_MODES)}, not {completion!r}"
        )
    if failed_trial_results not in _RESULT_MODES:
        return ValidationError(
            f"failed_trial_results must be one of {sorted(_RESULT_MODES)}, "
            f"not {failed_trial_results!r}"
        )
    return None


def _combination_failure(
    completion: Any, refilling: bool, failed_trial_results: str
) -> BaseException | None:
    """Return the error of a combination of facts the run cannot hold."""
    if refilling and failed_trial_results == "budget":
        return ConfigurationError(
            "a refilling root and failed_trial_results='budget' cannot be "
            "combined: an orphan would outlive its step"
        )
    if refilling and completion == "partial_allowed":
        return ConfigurationError(
            "a refilling root and completion='partial_allowed' cannot be "
            "combined: a refilling run delivers complete batches only"
        )
    return None


def _columns(
    problem: Any, part: _OptimizationPart, *, call: Any = None
) -> tuple[
    list[PopulationAttribute], dict[Position, frozenset[str]], dict[str, Position]
]:
    """Return one optimization part's columns and where each position declares them.

    Parameters
    ----------
    problem : Any
        Problem passed to every declaration.
    part : _OptimizationPart
        Optimization part whose components declare the columns, iterated in
        canonical order at their absolute positions.
    call : callable, optional
        Wrapper of every declaration call and every element of its iteration,
        called as ``call(position, fn)``.  It also makes the declaration's
        exception a positioned rejection.  Without one, the calls run directly.

    Returns
    -------
    attributes : list of PopulationAttribute
        The columns, in the order the walk first declares them.
    declared : dict
        The declared names of every position, as a frozenset, keyed by position.
    first : dict
        The first declaring position of every declared name.
    """
    attributes = [
        PopulationAttribute("f", float, (problem.n_obj,), default=np.nan),
        PopulationAttribute("g", float, (problem.n_constraints,), default=0.0),
        PopulationAttribute("cv", float, (), default=0.0),
        PopulationAttribute("id", np.int64, (), default=-1),
        PopulationAttribute(IN_BOUNDS_COLUMN, np.bool_, (), default=True),
        PopulationAttribute(
            OBJECTIVE_SOURCE_COLUMN, np.uint8, (), default=UNKNOWN_SOURCE_CODE
        ),
    ]
    if problem.n_constraints:
        attributes.append(
            PopulationAttribute(
                CONSTRAINT_SOURCE_COLUMN,
                np.uint8,
                (),
                default=_CONSTRAINT_SOURCE_CODES["unrecorded"],
            )
        )
    by_name = {attribute.name: attribute for attribute in attributes}
    declared: dict[Position, frozenset[str]] = {}
    first: dict[str, Position] = {}
    for position in part.positions:
        component: Any = part.tree[position]
        if not callable(getattr(component, "get_required_attrs", None)):
            continue
        names: list[str] = []
        with _declaration_at(position):
            declared_value = _invoke(
                call,
                position,
                lambda component=component: component.get_required_attrs(problem),
            )
            iterator = _invoke(call, position, lambda: iter(declared_value))
            while True:
                attribute = _invoke(
                    call, position, lambda: next(iterator, _ITERATION_END)
                )
                if attribute is _ITERATION_END:
                    break
                name = attribute.name
                if name == IN_BOUNDS_COLUMN:
                    raise ConfigurationError(
                        f"{position}: the runtime sets the archive column "
                        f"{name!r}; choose another name"
                    )
                if name in _EVALUATION_COLUMNS:

                    def reserved_column(
                        position: Position = position, name: str = name
                    ) -> NoReturn:
                        raise ConfigurationError(
                            f"{position}: the library evaluations archive uses "
                            f"the column name {name!r}; choose another name",
                            code="reserved_column_name",
                        )

                    _invoke(call, position, reserved_column)
                names.append(name)
                first.setdefault(name, position)
                existing = by_name.get(name)
                if existing is None:
                    attributes.append(attribute)
                    by_name[name] = attribute
                    continue
                same = _invoke(
                    call,
                    position,
                    lambda existing=existing, attribute=attribute: (
                        _same_column_spec(existing, attribute)
                    ),
                )
                if same:
                    continue

                def conflict(
                    name: str = name,
                    existing: Any = existing,
                    attribute: Any = attribute,
                ) -> NoReturn:
                    raise ConfigurationError(
                        "conflicting column declarations for "
                        f"{name!r} at {position}: {existing} vs {attribute}"
                    )

                _invoke(call, position, conflict)
        declared[position] = frozenset(names)
    return attributes, declared, first


def _invoke(call: Any, position: Position, fn: Any) -> Any:
    """Call one user operation directly, or through the commit point's wrapper."""
    if call is None:
        return fn()
    return call(position, fn)


def _request_payload(arrival: _Arrival) -> tuple[Any, ...]:
    """Return the request event fields of one final delivered result."""
    block = borrow_array(np.asarray(arrival.block_ids, dtype=np.int64))
    return (np.int64(arrival.request_id), block, len(block), arrival.block_status)


def _plan_payload(
    entry: _Plan, final: list[_Arrival], offspring: Any
) -> tuple[Any, ...]:
    """Return the plan event fields of one plan delivered final.

    The offspring are the proposal's candidates carrying the values the plan's
    delivered results established.  A standard single-request plan reports only the
    rows whose result is established, in delivery order.
    """
    ticket = entry.ticket
    assert ticket is not None
    if len(entry.plan.requests) == 1 and not entry.replicate and not entry.promotion:
        selected = list(
            dict.fromkeys(
                int(value)
                for rows in _plan_rows(entry, entry.arrivals or final)
                for value in rows[0]
            )
        )
        ids = np.asarray(offspring.get_array("id")[: len(offspring)], dtype=np.int64)
        positions = {int(value): row for row, value in enumerate(ids)}
        rows_to_keep = np.asarray(
            [positions[value] for value in selected if value in positions],
            dtype=np.intp,
        )
        offspring = offspring.extract(rows_to_keep)
        candidate_ids = borrow_array(np.asarray(selected, dtype=np.int64))
    else:
        candidate_ids = borrow_array(
            np.asarray(offspring.get_array("id")[: len(offspring)], dtype=np.int64)
        )
    return (
        CollectionView(offspring),
        candidate_ids,
        np.int64(ticket.requests[0].request_id),
        _plan_status(final),
    )


def _plan_status(arrivals: list[_Arrival]) -> EvaluationStatus:
    """Return the combined terminal status of one plan's final delivered results."""
    statuses = [arrival.block_status for arrival in arrivals]
    if not statuses:
        return EvaluationStatus.COMPLETED
    if EvaluationStatus.FAILED in statuses:
        return EvaluationStatus.FAILED
    if EvaluationStatus.CANCELLED in statuses:
        return EvaluationStatus.CANCELLED
    if all(status is EvaluationStatus.COMPLETED for status in statuses):
        return EvaluationStatus.COMPLETED
    return statuses[-1]
