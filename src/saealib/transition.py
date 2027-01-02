"""Transitions of a replacement's commit point and the evaluations they ask for.

``ReplaceComponent(position, component, transition=...)`` attaches a
:class:`Transition` to one structural change.  The commit point applies the
structure of its records and the values they change, then runs each attached
transition once, for real, in the order the records arrived.  A transition is a
generator: it yields an :class:`EvaluateRows` to have population rows
evaluated with the true objective, and the commit point sends the resulting
:class:`EvaluatedRows` back into it.  Anything else it yields is refused.

A transition changes the run only through two operations: requesting true
evaluations and staging column additions and drops for the population, archive,
and Pareto archive.  The commit point applies the staged operations to a
throwaway copy of the collections, so a refusal publishes no column change; the
values of the rows an evaluation confirmed are kept, because they are real work
that cannot be undone.  A transition that raises after the change leaves the
published configuration in place, publishes the confirmed values, and stops the
run.

The module is internal to the runtime except for the classes a transition uses.
"""

from __future__ import annotations

import pickle
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np

from saealib.component.position import Position
from saealib.evaluation_planner import EvaluationPlan
from saealib.evaluator import (
    ORIGIN_KIND_APPENDED_ROWS,
    ORIGIN_KIND_METADATA,
    ORIGIN_KIND_TRANSITION,
    request_origin_kind,
)
from saealib.exceptions import (
    BudgetExhaustedError,
    ValidationError,
)
from saealib.execution._archive_rows import rows_for
from saealib.feedback import (
    OBJECTIVE_SOURCE_CODES,
)
from saealib.population import PopulationAttribute
from saealib.population._population import OBJECTIVE_SOURCE_COLUMN

__all__ = [
    "Chain",
    "EvaluateRows",
    "EvaluatedRows",
    "StagedColumns",
    "Transition",
    "TransitionContext",
    "chain",
]

_ADD: Final = "add"
_DROP: Final = "drop"
_SLOTS: Final = ("population", "archive", "pareto_archive")


class StagedColumns:
    """Column operations a transition records for one state collection.

    The operations are recorded, not applied: the commit point applies them to
    a copy of the collection and publishes that copy, so a refused change leaves
    the published collection untouched.

    Parameters
    ----------
    collection : Population
        The published population, archive, or Pareto archive; only its schema
        is read.
    """

    def __init__(self, collection: Any) -> None:
        self._collection = collection
        self._operations: list[tuple[str, tuple[Any, ...], Position | None]] = []
        self._position: Position | None = None

    @property
    def schema(self) -> Mapping[str, PopulationAttribute]:
        """Return the published collection's schema, before staged writes."""
        return self._collection.schema

    def add_columns(self, specs: Iterable[PopulationAttribute]) -> tuple[str, ...]:
        """Stage column additions filled with each specification's default.

        Parameters
        ----------
        specs : iterable of PopulationAttribute
            Column definitions to add, in order.

        Returns
        -------
        tuple of str
            Names of the staged columns, in the given order.

        Raises
        ------
        ValidationError
            If an item is not a ``PopulationAttribute`` or a name is empty or
            repeated in this call.
        """
        staged: list[PopulationAttribute] = []
        names: set[str] = set()
        for spec in specs:
            if not isinstance(spec, PopulationAttribute):
                raise ValidationError(
                    "add_columns() expects PopulationAttribute definitions"
                )
            if not isinstance(spec.name, str) or not spec.name:
                raise ValidationError("a staged column requires a name")
            if spec.name in names:
                raise ValidationError(f"staged column {spec.name!r} is repeated")
            names.add(spec.name)
            staged.append(spec)
        self._operations.append((_ADD, tuple(staged), self._position))
        return tuple(spec.name for spec in staged)

    def drop_columns(self, names: Iterable[str]) -> tuple[str, ...]:
        """Stage column removals.

        Parameters
        ----------
        names : iterable of str
            Column names to remove, in order.

        Returns
        -------
        tuple of str
            Names of the staged removals, in the given order.

        Raises
        ------
        ValidationError
            If a name is not a non-empty string or is repeated in this call.
        """
        staged: list[str] = []
        seen: set[str] = set()
        for name in names:
            if not isinstance(name, str) or not name:
                raise ValidationError("drop_columns() requires a column name")
            if name in seen:
                raise ValidationError(f"staged column {name!r} is repeated")
            seen.add(name)
            staged.append(name)
        self._operations.append((_DROP, tuple(staged), self._position))
        return tuple(staged)

    def __repr__(self) -> str:
        return f"StagedColumns({type(self._collection).__name__})"


def _stage_at(views: Mapping[str, StagedColumns], position: Position) -> None:
    """Record the position of the transition that stages operations next."""
    for view in views.values():
        view._position = position


def _added_names(staged: StagedColumns) -> frozenset[str]:
    """Return the names of the columns the staged operations add."""
    return frozenset(
        spec.name
        for kind, payload, _position in staged._operations
        if kind is _ADD
        for spec in payload
    )


@dataclass(frozen=True, kw_only=True)
class TransitionContext:
    """Inputs and staged writes of one transition run.

    Attributes
    ----------
    observation : OptimizationState
        Observation the run published before the commit point started.  It is
        read-only by convention; a later evaluation request sees the new values
        only through its outcome.
    problem : Problem
        Problem the run optimizes.
    position : Position
        Typed absolute position of the record the transition is attached to.
    outgoing : object
        Value the position held in the published tree, captured before the
        commit point wrote anything, or `MISSING` when the published tree had
        no value there.
    incoming : object
        Value the record places at the position.
    rng : numpy.random.Generator or None
        Generator the position is bound with after the publication when the
        record places a component there; ``None`` otherwise.
    population, archive, pareto_archive : StagedColumns
        Staged column writes of the three collections.
    """

    observation: Any
    problem: Any
    position: Position
    outgoing: Any
    incoming: Any
    rng: np.random.Generator | None
    population: StagedColumns
    archive: StagedColumns
    pareto_archive: StagedColumns


@dataclass(frozen=True)
class EvaluateRows:
    """A transition's request to evaluate population rows with the true objective.

    The commit point evaluates the rows of the run's population whose candidate
    IDs this request names, records the results, and sends the outcome back into
    the transition's generator.  Rows whose objective values already come from a
    true evaluation are left out, so a request with nothing left evaluates
    nothing.

    Attributes
    ----------
    candidate_ids : numpy.ndarray
        Candidate IDs of the rows to evaluate, shape ``(n,)``; they must be
        unique and present in the population.
    metadata : mapping of str to object
        Extra metadata carried with every evaluation request the commit point
        derives from this one.
    """

    candidate_ids: np.ndarray
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        ids = np.array(self.candidate_ids, dtype=np.int64, copy=True)
        if ids.ndim != 1:
            raise ValidationError("EvaluateRows candidate_ids must be 1-D")
        if len(np.unique(ids)) != len(ids):
            raise ValidationError("EvaluateRows candidate_ids must be unique")
        metadata = dict(self.metadata)
        for key in metadata:
            if not isinstance(key, str):
                raise ValidationError("EvaluateRows metadata keys must be strings")
        pickle.dumps(metadata)
        ids.flags.writeable = False
        object.__setattr__(self, "candidate_ids", ids)
        object.__setattr__(self, "metadata", metadata)


@dataclass(frozen=True)
class EvaluatedRows:
    """What the commit point evaluated for one :class:`EvaluateRows`.

    Attributes
    ----------
    candidate_ids : numpy.ndarray
        Candidate IDs that were truly evaluated, in request order, shape
        ``(n,)``; empty when the request had nothing left to evaluate or the
        budget refused it.
    f, g, cv : numpy.ndarray
        True objective values, shape ``(n, n_obj)``, raw constraint values,
        shape ``(n, n_constraints)``, and constraint violations, shape ``(n,)``
        of the evaluated rows.
    refused : bool
        Whether the hard evaluation budget could not cover the request's
        remaining rows; nothing was issued then.
    """

    candidate_ids: np.ndarray
    f: np.ndarray
    g: np.ndarray
    cv: np.ndarray
    refused: bool = False


class Transition:
    """A change applied at a component replacement's commit point.

    ``apply`` is a generator: yield nothing to change the run, record collection
    writes on the context, and yield an :class:`EvaluateRows` to evaluate
    population rows at the commit point.  The runtime evaluates the request and
    sends an :class:`EvaluatedRows` back into the generator, so the
    transition can continue with the true values.  Any other yielded value is
    refused.

    A transition runs once per record, after the record's structure and values
    are applied, so its context sees the new tree.  A transition that raises
    stops the run at that commit point: the changes already made stay, the
    published configuration keeps its version, and the confirmed evaluations are
    published.
    """

    def apply(self, tctx: TransitionContext) -> Iterator[object]:
        """Perform the change, recording staged writes on *tctx*.

        Parameters
        ----------
        tctx : TransitionContext
            Inputs of this commit point and the staged writes to record.

        Yields
        ------
        EvaluateRows
            Rows to evaluate with the true objective before the transition
            continues.  The runtime sends an :class:`EvaluatedRows` back
            into the generator.

        Returns
        -------
        Iterator of object
            The values the transition yields, in order.
        """
        return iter(())

    @classmethod
    def from_function(
        cls,
        function: Callable[[TransitionContext], Iterator[object] | None],
    ) -> Transition:
        """Wrap a function as a transition.

        Parameters
        ----------
        function : callable
            Called with the context, returning an iterator of requests or
            ``None``.

        Returns
        -------
        Transition
            A transition whose ``apply`` calls *function*.

        Raises
        ------
        ValidationError
            If *function* is not callable.
        """
        if not callable(function):
            raise ValidationError("a transition function must be callable")
        return _FunctionTransition(function)


class _FunctionTransition(Transition):
    def __init__(
        self, function: Callable[[TransitionContext], Iterator[object] | None]
    ) -> None:
        self._function = function

    def apply(self, tctx: TransitionContext) -> Iterator[object]:
        steps = self._function(tctx)
        if steps is None:
            return
        yield from steps

    def __repr__(self) -> str:
        name = getattr(self._function, "__name__", type(self._function).__name__)
        return f"Transition.from_function({name})"


class Chain(Transition):
    """Several transitions applied in order at one commit point.

    Parameters
    ----------
    parts : Transition
        Transitions to apply, in the given order.

    Raises
    ------
    ValidationError
        If a part is not a :class:`Transition`.
    """

    def __init__(self, *parts: Transition) -> None:
        checked = tuple(parts)
        for part in checked:
            if not isinstance(part, Transition):
                raise ValidationError("Chain parts must be Transition instances")
        self._parts = checked

    @property
    def parts(self) -> tuple[Transition, ...]:
        """Return the chained transitions, in application order."""
        return self._parts

    def apply(self, tctx: TransitionContext) -> Iterator[object]:
        """Apply every part in order, forwarding their evaluation requests."""
        for part in self._parts:
            yield from _iter_applied(part, tctx)

    def __repr__(self) -> str:
        return f"Chain({', '.join(repr(part) for part in self._parts)})"


def chain(*parts: Transition) -> Chain:
    """Return a transition that applies *parts* in order.

    Parameters
    ----------
    parts : Transition
        Transitions to apply, in the given order.

    Returns
    -------
    Chain
        The composed transition.
    """
    return Chain(*parts)


def _iter_applied(transition: Transition, tctx: TransitionContext) -> Iterator[object]:
    """Return what *transition* asks the runtime to do, if anything.

    The inner generator is closed when this iterator is closed or exhausted, so
    a caller that stops a chain runs every part's cleanup once.

    Parameters
    ----------
    transition : Transition
        The transition to run.
    tctx : TransitionContext
        The context of the commit point.

    Returns
    -------
    Iterator of object
        Values yielded by the transition's ``apply``.

    Raises
    ------
    ValidationError
        If ``apply`` returns neither an iterator nor ``None``.
    """
    steps = transition.apply(tctx)
    if steps is None:
        return
    try:
        iterator = iter(steps)
    except TypeError as error:
        raise ValidationError(
            "Transition.apply must return an iterator or None"
        ) from error
    sender = getattr(iterator, "send", None)
    try:
        value = next(iterator)
        while True:
            sent = yield value
            value = sender(sent) if sender is not None else next(iterator)
    except StopIteration:
        return
    finally:
        close = getattr(iterator, "close", None)
        if close is not None:
            close()


def _request_rows(population: Any, request: EvaluateRows) -> np.ndarray:
    """Return the requested candidate IDs, refused unless the population holds them.

    Parameters
    ----------
    population : Population
        Population of the run's root.
    request : EvaluateRows
        Request being answered.

    Returns
    -------
    numpy.ndarray
        Candidate IDs of the request, as an owned int64 array.

    Raises
    ------
    ValidationError
        If a candidate ID is repeated or the population does not hold it.
    """
    try:
        ids = np.array(request.candidate_ids, dtype=np.int64, copy=True)
    except (TypeError, ValueError) as error:
        raise ValidationError("EvaluateRows candidate_ids must be integers") from error
    if ids.ndim != 1:
        raise ValidationError("EvaluateRows candidate_ids must be 1-D")
    if len(np.unique(ids)) != len(ids):
        raise ValidationError("EvaluateRows candidate_ids must be unique")
    if "id" not in population.schema:
        raise ValidationError("an evaluation request needs a population with IDs")
    known = np.asarray(population.get_array("id")[: len(population)], dtype=np.int64)
    missing = ids[~np.isin(ids, known)]
    if len(missing):
        raise ValidationError(
            f"an evaluation request names candidate {int(missing[0])} that the "
            "population does not hold"
        )
    return ids


def _not_true(population: Any, rows: np.ndarray) -> np.ndarray:
    """Return the mask of *rows* whose objective values are not true yet."""
    if OBJECTIVE_SOURCE_COLUMN not in population.schema:
        return np.ones(len(rows), dtype=bool)
    source = np.asarray(population.get_array(OBJECTIVE_SOURCE_COLUMN))[rows]
    return np.asarray(source, dtype=np.int64) != OBJECTIVE_SOURCE_CODES["true"]


def _split_request(
    optimization: Any, ids: np.ndarray, metadata: Mapping[str, object]
) -> EvaluationPlan:
    """Return the plan of one evaluation request, split by the batch limits.

    The batches are bounded by the pending limit and, when the run reserves a
    positive row count, by the row-reservation limit, including when only that
    limit is set; the evaluation record's queue waits when the free capacity is
    momentarily empty.
    """
    from saealib.execution._step_execution import _split_plan

    tables = optimization.tables
    plan = EvaluationPlan.of(ids, metadata=dict(metadata))
    limit = tables.ledger.max_pending
    reserved = tables.ledger.max_reserved_fe
    if limit is None:
        if reserved is None or reserved <= 0:
            return plan
        limit = reserved
    elif reserved is not None:
        limit = min(limit, reserved)
    limit = max(1, min(limit, len(ids)))
    chunks = -(-len(ids) // limit)
    if chunks > 1:
        tables.ledger._estimated_cost(plan.requests[0])
    return _split_plan(plan, chunks)


def _copy_values(
    optimization: Any,
    values: dict[str, Any],
    *,
    overrides: dict[str, Any] | None = None,
) -> None:
    """Fill *values* with copies of the optimization's current collections."""
    from saealib.execution._step_execution import _copy_collection

    for slot in _SLOTS:
        base = None if overrides is None else overrides.get(slot)
        if base is None:
            base = getattr(optimization.published, slot)
        values[slot] = _copy_collection(base)
    evaluations = None if overrides is None else overrides.get("evaluations")
    if evaluations is None:
        evaluations = getattr(optimization.published, "evaluations", None)
    if evaluations is not None:
        values["evaluations"] = _copy_collection(evaluations)


def _apply_arrival(values: dict[str, Any], arrival: Any, optimization: Any) -> None:
    """Write the confirmed rows of one delivered result into the values copies.

    The next copies are built before any of the references is rebound, so an
    interrupt leaves the copies built so far in place.  Evaluation records keep
    failed attempts that establish no row.
    """
    from saealib.execution._row_recording import _intake
    from saealib.execution._step_execution import (
        _append_evaluation_arrivals,
        _apply_true_rows,
        _arrival_true_rows,
        _copy_collection,
    )

    rows = _arrival_true_rows(arrival)
    population = values["population"]
    archive = values["archive"]
    pareto_archive = values["pareto_archive"]
    if len(rows[0]):
        population = _copy_collection(population)
        archive = _copy_collection(archive)
        pareto_archive = _copy_collection(pareto_archive)
        _apply_true_rows(population, rows)
        _intake(
            population,
            rows_for(population, rows[0]),
            archive,
            pareto_archive,
            columns=None,
            run=optimization._run,
            problem=optimization.problem,
        )
    evaluations = values.get("evaluations")
    if evaluations is not None:
        evaluations = _append_evaluation_arrivals(
            evaluations,
            [arrival],
            optimization,
            population,
        )
    if len(rows[0]):
        values["population"] = population
        values["archive"] = archive
        values["pareto_archive"] = pareto_archive
    if evaluations is not None:
        values["evaluations"] = evaluations


def _empty_outcome(problem: Any, *, refused: bool) -> EvaluatedRows:
    """Return the outcome of a request that evaluated nothing."""
    return EvaluatedRows(
        candidate_ids=np.empty(0, dtype=np.int64),
        f=np.empty((0, int(problem.n_obj))),
        g=np.empty((0, int(problem.n_constraints))),
        cv=np.empty(0),
        refused=refused,
    )


def _outcome(population: Any, candidate_ids: np.ndarray) -> EvaluatedRows:
    """Read the true values of the evaluated rows as an outcome."""
    rows = rows_for(population, candidate_ids)
    evaluated = ~_not_true(population, rows)
    rows = rows[evaluated]
    candidate_ids = np.asarray(candidate_ids, dtype=np.int64)[evaluated]
    width = len(candidate_ids)

    def column(name: str, empty: np.ndarray) -> np.ndarray:
        if name not in population.schema:
            return empty
        values = np.asarray(population.get_array(name))[rows]
        return np.array(values, dtype=np.float64, copy=True)

    return EvaluatedRows(
        candidate_ids=candidate_ids,
        f=column("f", np.empty((width, 0))),
        g=column("g", np.empty((width, 0))),
        cv=column("cv", np.empty(width)),
    )


def _issue_and_wait(
    optimization: Any,
    plan: Any,
    candidates: Any,
    *,
    owner: Position,
    hold: Any,
    tickets: list[Any],
    apply: Callable[[Any], None],
    adopt: Any = None,
) -> None:
    """Issue one plan and apply its submission's delivered results as they come.

    The submission is appended to *submissions* in issue order, also when the issue
    raises after registering it.  The run's close condition is checked around
    every non-blocking poll, so a stop request reaches the commit point while it
    waits, and every delivered result the evaluation record returns advances the
    consumed serial.
    Only the delivered results of this submission reach *apply*, which decides what a
    failed
    one means and where the established values go; other submissions' delivered
    results stay
    in the evaluation record's log for the next trial's replay.  The hold is released
    by the
    caller.

    Parameters
    ----------
    optimization : _Optimization
        Optimization whose commit point asks for the evaluation.
    plan : EvaluationPlan
        Physical requests to issue, already split.
    candidates : object
        Candidate population holding the rows' IDs and genomes.
    owner : Position
        Position the submission belongs to; the submission is issued for the run's
        current step.
    hold : _BudgetHold
        Budget rows reserved for the plan.
    submissions : list
        Submissions this commit point issued, in issue order.
    apply : callable
        Called with each own delivered result, in delivery order.

    Raises
    ------
    BaseException
        Whatever the evaluation record, the evaluator, the run's close condition, or
        *apply* raises.
    """
    runtime = optimization._run
    tables = optimization.tables
    ledger = tables.ledger
    try:
        ticket = ledger.issue(
            plan,
            candidates,
            owner=owner,
            step=tables.ledger_step,
            problem=optimization.problem,
            hold=hold,
            adopt=adopt,
            aggregate=getattr(optimization.root, "violation_aggregator", None),
        )
    except BaseException as error:
        ticket = getattr(error, "ticket", None)
        swallow = (
            ticket is not None
            and ledger.on_failure == "skip"
            and isinstance(error, Exception)
            and not ledger.fatal
        )
        if not swallow:
            if ticket is not None:
                tickets.append(ticket)
            raise
    tickets.append(ticket)
    seen: set[int] = set()
    for arrival in ticket.arrivals:
        seen.add(id(arrival))
        optimization._consumed_serial = max(
            optimization._consumed_serial, arrival.serial
        )
        apply(arrival)

    def unseen() -> list[Any]:
        return [
            arrival
            for arrival in ledger.logged_arrivals([ticket])
            if id(arrival) not in seen
        ]

    while True:
        runtime._check_close()
        arrivals = unseen()
        polled: list[Any] = []
        if not arrivals:
            if ticket.complete:
                break
            polled = ledger.poll(wait=False)
            runtime._check_close()
            arrivals = unseen()
        failure: BaseException | None = None
        for arrival in arrivals:
            seen.add(id(arrival))
            optimization._consumed_serial = max(
                optimization._consumed_serial, arrival.serial
            )
            apply(arrival)
            error = optimization._handle_arrival_failure(arrival, active=True)
            if error is not None and failure is None:
                failure = error
        if failure is not None:
            raise failure
        if not arrivals:
            if ticket.complete:
                break
            if not polled:
                time.sleep(0.001)


def _evaluate_request(
    optimization: Any,
    position: Position,
    request: EvaluateRows,
    values: dict[str, Any],
    tickets: list[Any],
) -> EvaluatedRows:
    """Evaluate one transition request at the commit point.

    The request is answered from one budget hold and one submission.  Every final
    delivered result the submission receives is applied to the values copies as it
    comes, so
    the confirmed rows of a request that later fails stay.  The close condition
    of the run is checked around every non-blocking poll, so a stop request
    reaches the commit point while it waits.

    Parameters
    ----------
    optimization : _Optimization
        Optimization whose commit point asks for the evaluation.
    position : Position
        Position of the record whose transition asked.
    request : EvaluateRows
        Request to evaluate.
    values : dict
        Values copies of this commit point; filled in place on the first issued
        request and rebound per delivered result.
    submissions : list
        Submissions this commit point issued, in issue order; the submission of this
        request is appended to it.

    Returns
    -------
    EvaluatedRows
        The rows that were truly evaluated, or an empty outcome when the
        request had nothing left or the hard budget refused it.

    Raises
    ------
    ValidationError
        If the request names a candidate the population does not hold.
    BaseException
        The evaluation failure of a delivered result when the evaluation record
        raises it.
    BaseException
        Whatever the evaluation record, the evaluator, or the run's close condition
        raises.
    """
    runtime = optimization._run
    ledger = optimization.tables.ledger
    population = values.get("population")
    if population is None:
        population = optimization.published.population
    ids = _request_rows(population, request)
    remaining = ids[_not_true(population, rows_for(population, ids))]
    if not len(remaining):
        return _empty_outcome(optimization.problem, refused=False)
    try:
        hold = ledger.hold_budget(len(remaining), problem=optimization.problem)
    except BudgetExhaustedError:
        return _empty_outcome(optimization.problem, refused=True)
    runtime._commit.hold = hold
    if not values:
        commit = runtime._commit
        prepared = (
            None if commit is None else commit.prepared.get(optimization.position)
        )
        _copy_values(
            optimization,
            values,
            overrides=None if prepared is None else prepared.collections,
        )

    def apply(arrival: Any) -> None:
        _apply_arrival(values, arrival, optimization)

    metadata = {
        **request.metadata,
        ORIGIN_KIND_METADATA: ORIGIN_KIND_TRANSITION,
    }
    _issue_and_wait(
        optimization,
        _split_request(optimization, remaining, metadata),
        values["population"],
        owner=position,
        hold=hold,
        tickets=tickets,
        apply=apply,
    )
    outcome = _outcome(values["population"], remaining)
    ledger.release(hold)
    runtime._commit.hold = None
    return outcome


def _rebuild_values(optimization: Any, tickets: Iterable[Any]) -> dict[str, Any]:
    """Rebuild values copies from published collections and own delivered results.

    Parameters
    ----------
    optimization : _Optimization
        Optimization whose commit point asks for the evaluation.
    submissions : iterable
        Submissions this commit point issued, in issue order; each keeps the
        delivered results it already received.

    Returns
    -------
    dict
        Population, archive, and Pareto archive carrying every confirmed row of
        those delivered results.  Delivered results of a row request the commit point
        evaluated
        are left out: the rows never belong to the published collections.
    """
    values: dict[str, Any] = {}
    _copy_values(optimization, values)
    for ticket in tickets:
        for arrival in ticket.arrivals:
            if request_origin_kind(arrival) == ORIGIN_KIND_APPENDED_ROWS:
                continue
            _apply_arrival(values, arrival, optimization)
    return values
