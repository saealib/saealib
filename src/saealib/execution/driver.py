"""The runtime that drives one root optimization node step by step.

A driven run owns one component tree, one set of random streams, one ID
allocator, one binding store, and one evaluation ledger.  `step` runs one call
of the root node, issues the plan it returns, collects the results, delivers
them, and publishes the step.  A step that cannot finish stays open: the next
call continues collecting it, so a caller can wait without losing work.

Every plan the run issued stays in one collection keyed by its ticket.  That
entry owns the plan's candidates, predictions, plan state, proposing step, the
chunk count it was split with, and every arrival recorded for it, so an arrival
is routed to the trial that proposed it.  A trial waits inside its step for the
records a retry of the step did not adopt: a released record's delivered rows
enter the archives under fresh candidate IDs when the step publishes, and
nothing outlives the step.

Everything a trial changes that the runtime manages is undone when the trial
raises: the attributes its components wrote, the stream states, the ID
allocator, and the working collections.  Charges, ledger records, and external
IDs stay, so a retried step reuses the evaluations its failed attempt started
instead of evaluating them again.

The module is internal to the runtime.
"""

from __future__ import annotations

import contextlib
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, NamedTuple, NoReturn

import numpy as np

from saealib.component.bindings import (
    _BindingStore,
    _ExternalWrite,
    _TrialJournal,
)
from saealib.component.boundary import _assign_ids, _RoleHooks
from saealib.component.position import Position
from saealib.component.roles import roles_of
from saealib.component.tree import build_tree
from saealib.exceptions import (
    ConfigurationError,
    EvaluationFatalError,
    TrialRollbackError,
    ValidationError,
)
from saealib.execution.archive_rows import append_archive_rows
from saealib.execution.component_streams import _bind_tree
from saealib.execution.driving import (
    OptimizationStrategy,
    Progress,
    Proposal,
    ProposalResults,
    StepStatus,
    StopRequest,
)
from saealib.execution.evaluator import (
    EvaluationResult,
    EvaluationStatus,
    EvaluationUpdate,
)
from saealib.execution.ledger import (
    EvaluationPlan,
    PlannedEvaluation,
    _Arrival,
    _EvaluationLedger,
    _PlanTicket,
    _Request,
)
from saealib.execution.random_streams import _RandomStreams
from saealib.execution.transition_evaluation import apply_true_rows, rows_for
from saealib.identity import IDAllocator
from saealib.policies.evaluation import _aggregate_repeated_updates
from saealib.population import Archive, ParetoArchive, Population, PopulationAttribute
from saealib.population.genome import DenseVectorBatch
from saealib.population.population import (
    OBJECTIVE_SOURCE_COLUMN,
    UNKNOWN_SOURCE_CODE,
)

_ROLE = "optimization"
_CLOSED = "runtime_closed"
_COMPLETION_MODES = frozenset({"complete_batch", "partial_allowed"})
_RESULT_MODES = frozenset({"reproducible", "budget"})
_INITIAL_CAPACITY = 64
_UNDECIDED: Any = object()


class _Runtime:
    """Drive one optimization node over a component tree.

    Parameters
    ----------
    root : OptimizationStrategy
        Node the runtime calls; it must be an `OptimizationStrategy`.
    problem : Problem
        Problem the run evaluates.
    evaluator : Evaluator
        Backend the ledger submits to and collects from.
    seed : int, sequence of int, or None, optional
        Seed of the run's stream table.
    namespace : str, optional
        External-ID namespace of the ledger; a fresh one per run instance when
        omitted.  It is an identifier only and takes no part in a plan's logical
        identity.
    max_pending : int or None, optional
        Largest number of submitted requests.
    max_reserved_fe : int or None, optional
        Largest number of rows submitted requests may reserve.
    max_reserved_cost : float or None, optional
        Largest estimated cost submitted requests may reserve.
    hard_max_fe : int or None, optional
        Largest charged row count of the run.
    timeout : float or None, optional
        Seconds after which a submitted request is cancelled or detached.
    retry_limit : int, optional
        Physical retries a failed request may receive.
    failed_trial_results : str, optional
        ``"reproducible"`` cancels the records a retry of their step does not
        adopt when the step publishes and ignores their later arrivals.
        ``"budget"`` waits for those records inside the step, keeps their
        delivered rows in the step's archives under fresh candidate IDs, and
        never delivers them to the population or to ``apply_results``.
    trace : bool, optional
        Whether the role boundary keeps a trace of every call.

    Raises
    ------
    ConfigurationError
        If ``root`` is not an `OptimizationStrategy`.
    ValidationError
        If a mode or a ledger option is invalid.
    """

    def __init__(
        self,
        root: OptimizationStrategy,
        problem: Any,
        evaluator: Any,
        *,
        seed: Any = None,
        namespace: str | None = None,
        max_pending: int | None = None,
        max_reserved_fe: int | None = None,
        max_reserved_cost: float | None = None,
        hard_max_fe: int | None = None,
        timeout: float | None = None,
        retry_limit: int = 0,
        failed_trial_results: str = "reproducible",
        trace: bool = False,
    ) -> None:
        if not isinstance(root, OptimizationStrategy):
            raise ConfigurationError(
                "a driven run needs an OptimizationStrategy at its root, not "
                f"{type(root).__name__}"
            )
        completion = getattr(root, "completion", "complete_batch")
        if completion not in _COMPLETION_MODES:
            raise ValidationError(
                f"completion must be one of {sorted(_COMPLETION_MODES)}, not "
                f"{completion!r}"
            )
        if failed_trial_results not in _RESULT_MODES:
            raise ValidationError(
                f"failed_trial_results must be one of {sorted(_RESULT_MODES)}, "
                f"not {failed_trial_results!r}"
            )
        self.root = root
        self.problem = problem
        self.evaluator = evaluator
        self.completion = completion
        self.failed_trial_results = failed_trial_results
        self.position = Position.root()
        self.tree = build_tree(root)
        self.streams = _RandomStreams(seed)
        self.allocator = IDAllocator()
        self.hooks = _RoleHooks(allocator=self.allocator, trace=[] if trace else None)
        self.store = _BindingStore(hooks=self.hooks)
        self.ledger = _EvaluationLedger(
            evaluator,
            problem,
            namespace=_fresh_namespace() if namespace is None else namespace,
            max_pending=max_pending,
            max_reserved_fe=max_reserved_fe,
            max_reserved_cost=max_reserved_cost,
            hard_max_fe=hard_max_fe,
            timeout=timeout,
            retry_limit=retry_limit,
        )
        self.step_index = 0
        self.decision_count = 0
        self.finish_reason: str | None = None
        self._finished = False
        self._closed = False
        self._close_requested = False
        self._stepping = 0
        self._fatal: BaseException | None = None
        self._trial: _Trial | None = None
        self._journal: _TrialJournal | None = None
        self._held: list[_ExternalWrite] = []
        self._consumed_serial = 0
        self._memory: dict[int, _StepMemory] = {}
        self._plans: dict[int, _Plan] = {}
        self._ticket_plans: dict[int, int] = {}
        self._step_plans: dict[int, list[int]] = {}
        self._next_plan_key = 0
        self._orphan_ids: dict[int, dict[tuple[int, int], int]] = {}
        try:
            _bind_tree(
                self.store,
                self.tree,
                self.streams,
                problem,
                on_external_write=self._on_external_write,
            )
            attributes = _columns(problem, self.tree)
            self.population, self.archive, self.pareto_archive = _empty_collections(
                problem, attributes, self.streams.stream(self.position)
            )
        except BaseException:
            self.store.close()
            raise

    # ------------------------------------------------------------- reporting

    @property
    def fatal(self) -> bool:
        """Return whether the run reached a fatal state."""
        return self._fatal is not None

    @property
    def finished(self) -> bool:
        """Return whether the run published its last step."""
        return self._finished

    @property
    def closed(self) -> bool:
        """Return whether `close` released the run."""
        return self._closed

    @property
    def open_step(self) -> int | None:
        """Return the step whose trial is open, or ``None``."""
        return None if self._trial is None else self._trial.step

    @property
    def held_writes(self) -> tuple[_ExternalWrite, ...]:
        """Return the external writes the run holds for the next commit point."""
        return tuple(self._held)

    @property
    def plans(self) -> tuple[_Plan, ...]:
        """Return every outstanding plan, in issue order."""
        return tuple(self._plans[key] for key in sorted(self._plans))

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

    # ------------------------------------------------------------- lifecycle

    def step(self) -> StepStatus:
        """Run one call of the driver.

        Returns
        -------
        StepStatus
            ``ADVANCED`` when a step was published, ``WAITING`` when the trial
            stays open, and ``FINISHED`` when the run published its last step.

        Raises
        ------
        ConfigurationError
            When the run is closed (``runtime_closed``).
        EvaluationFatalError
            When the ledger is fatally broken; the check runs before any other
            work, and every later call raises it too.
        TrialRollbackError
            When a failed trial could not be restored exactly; every later call
            raises it too.
        BaseException
            Whatever a role, a handler, the ID check, the issue, or the commit
            point raised.  A raised trial is rolled back before it propagates.
            An exception raised while collecting or acknowledging leaves the
            trial open, so the same exception object reaches the caller and the
            next call continues the trial.
        """
        self._guard_closed()
        if self._fatal is not None:
            raise self._fatal
        if self.ledger.fatal:
            self._raise_ledger_fatal()
        if self._finished:
            return StepStatus.FINISHED
        self._stepping += 1
        try:
            if self._trial is None:
                opened = self._open_trial()
                if opened is not None:
                    return opened
            return self._advance()
        except _PollFailureError as failure:
            raise failure.error
        except BaseException as exc:
            if self._close_requested:
                self._finish_close()
                raise self._closed_error() from exc
            trial = self._trial
            if trial is not None:
                restore_failure = self._rollback(trial)
                if restore_failure is not None:
                    self._raise_rollback_fatal(exc, restore_failure)
            if self.ledger.fatal:
                self._enter_fatal(exc)
            raise
        finally:
            self._stepping -= 1

    def close(self) -> None:
        """Roll back an open trial, release owned tickets, and drop bindings.

        Every ticket the run owns that still holds a physical handle is
        released through the ledger, including a settled ticket whose handle is
        still open.  The run keeps its recorded state; a later `step` raises
        `ConfigurationError` with the code ``runtime_closed``.

        Raises
        ------
        TrialRollbackError
            When rolling back the open trial failed to restore a managed value.
            Every handle and binding is released before it is raised.
        """
        if self._closed:
            return
        if self._stepping:
            self._close_requested = True
            return
        self._finish_close()

    def _finish_close(self) -> None:
        """Roll back, release every handle, and drop the bindings."""
        if self._closed:
            return
        self._closed = True
        self._close_requested = False
        failure: BaseException | None = None
        trial = self._trial
        if trial is not None:
            failure = self._rollback(trial)
        for entry in list(self._plans.values()):
            if entry.ticket is not None:
                self._cancel_ticket(entry)
        with contextlib.suppress(Exception):
            self.ledger.release_handles()
        self._held = []
        self.hooks.journal = None
        self._journal = None
        self.store.close()
        if failure is not None:
            error = TrialRollbackError(str(failure), trial_error=None)
            self._fatal = error
            raise error from failure

    def _closed_error(self) -> ConfigurationError:
        """Return the refusal of a closed run."""
        return ConfigurationError(
            "the runtime is closed; build a new runtime for this run",
            code=_CLOSED,
        )

    def _guard_closed(self) -> None:
        """Perform a deferred close and refuse work once the run is closed."""
        if self._close_requested:
            self._finish_close()
        if self._closed:
            raise self._closed_error()

    # ------------------------------------------------------------- idle state

    def _open_trial(self) -> StepStatus | None:
        """Run the commit point and begin, propose, and issue one trial."""
        self._commit_point()
        step = self.step_index
        memory = self._memory.get(step)
        limit = memory.limit if memory is not None else self._limit()
        if limit == 0:
            return self._finish("hard_max_fe")
        trial = self._begin(step, memory, limit)
        self._propose(trial)
        self._guard_closed()
        entry = self._plan_of(trial)
        assert entry is not None
        if not entry.plan.requests and len(entry.candidates) == 0:
            self._finish_step_records(trial)
            self._publish(trial)
            return self._finish("empty_proposal")
        if entry.plan.requests:
            self._issue(trial, entry)
            self._guard_closed()
        return None

    def _commit_point(self) -> None:
        """Apply the held external writes in arrival order."""
        while self._held:
            write = self._held.pop(0)
            self._guard_closed()
            write.reapply()
            self._guard_closed()

    def _limit(self) -> int | None:
        """Return the rows the step may add, or ``None`` without a budget."""
        hard_max_fe = self.ledger.hard_max_fe
        if hard_max_fe is None:
            return None
        held = sum(hold.rows for hold in self.ledger.holds if hold.limits)
        return max(0, hard_max_fe - self.ledger.charged - int(held))

    def _begin(
        self, step: int, memory: _StepMemory | None, limit: int | None
    ) -> _Trial:
        """Create the working state of one trial."""
        if memory is None:
            memory = _StepMemory(
                progress=Progress(
                    step=step,
                    fe=self.ledger.charged,
                    decision_count=self.decision_count,
                ),
                limit=limit,
            )
            self._memory[step] = memory
        trial = _Trial(
            step=step,
            progress=memory.progress,
            limit=memory.limit,
            memory=memory,
            population=_copy_collection(self.population),
            archive=_copy_collection(self.archive),
            pareto_archive=_copy_collection(self.pareto_archive),
            streams=self.streams.snapshot(),
            allocator=self.allocator.next_value,
            consumed_serial=self._consumed_serial,
        )
        self._journal = _TrialJournal()
        self.hooks.journal = self._journal
        self._trial = trial
        return trial

    def _propose(self, trial: _Trial) -> None:
        """Call the root node for the trial's proposal and check it."""
        role = "initialize" if trial.step == 0 else "propose"
        method = getattr(self.root, role)
        proposal = method(
            trial.population,
            trial.archive,
            progress=trial.progress,
            limit=trial.limit,
        )
        if not isinstance(proposal, Proposal):
            raise ValidationError(
                f"the root component returned {type(proposal).__name__} from role "
                f"{_ROLE!r} method {role!r}; it must return a Proposal"
            )
        candidates = proposal.candidates
        if not isinstance(candidates, Population) or "id" not in candidates.schema:
            raise ValidationError(
                "the root component's proposal carries candidates without a "
                "candidate ID column"
            )
        _assign_ids(self.hooks, (self.position, _ROLE, role), [candidates], False)
        plan = self._plan_for(trial, proposal.plan)
        _require_plan_rows(plan, candidates, role)
        entry = self._register(trial, plan, proposal, candidates)
        trial.plan_key = entry.key

    def _plan_for(self, trial: _Trial, plan: EvaluationPlan) -> EvaluationPlan:
        """Return the plan to issue, with the step's remembered chunk count.

        Eligibility is structural, so a retry that returns an eligible plan is
        split with the count its first attempt decided whatever the current
        capacity; a replicate request is never split.
        """
        for request in plan.requests:
            self.ledger._estimated_cost(request)
        memory = trial.memory
        if memory.chunks is _UNDECIDED:
            memory.chunks = self._chunk_count(plan)
        chunks = memory.chunks
        if chunks is None or not self._splittable(plan):
            return plan
        return _split_plan(plan, int(chunks))

    def _splittable(self, plan: EvaluationPlan) -> bool:
        """Return whether a plan is structurally a candidate for splitting."""
        if self.ledger.max_pending is None or len(plan.requests) != 1:
            return False
        request = plan.requests[0]
        if len(request.candidate_ids) <= 1 or request.replicates > 1:
            return False
        return plan.completion_rule == "all_requests_completed"

    def _chunk_count(self, plan: EvaluationPlan) -> int | None:
        """Return how many chunks the first attempt of the step splits into."""
        if not self._splittable(plan):
            return None
        max_pending = self.ledger.max_pending
        assert max_pending is not None
        capacity = max_pending - self.ledger.outstanding()
        if capacity < 1:
            return None
        rows = len(plan.requests[0].candidate_ids)
        return rows if capacity == 1 else min(capacity, rows)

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
        entry = _Plan(
            key=key,
            step=trial.step,
            candidates=candidates,
            predictions=proposal.predictions,
            plan_state=proposal.plan_state,
            chunks=None if chunks is _UNDECIDED or chunks is None else int(chunks),
            plan=plan,
            replicate=_is_replicate(plan),
        )
        self._plans[key] = entry
        self._step_plans.setdefault(trial.step, []).append(key)
        return entry

    def _issue(self, trial: _Trial, entry: _Plan) -> None:
        """Issue the trial's plan, adopting records a retry already started."""
        plan = entry.plan
        candidates = entry.candidates
        adopt = self._adoptable(plan, candidates, trial.step, trial.adopted)
        try:
            ticket = self.ledger.issue(
                plan,
                candidates,
                owner=self.position,
                step=trial.step,
                adopt=adopt or None,
            )
        except BaseException as exc:
            ticket = getattr(exc, "ticket", None)
            if ticket is not None:
                self._attach(entry, ticket)
            raise
        self._attach(entry, ticket)
        trial.rounds = self._replayed_rounds(trial.adopted)

    def _adoptable(
        self,
        plan: EvaluationPlan,
        candidates: Population,
        step: int,
        adopted: set[int],
    ) -> list[_Request]:
        """Return the earliest unpublished record of each request's identity."""
        records: list[_Request] = []
        for identity in self.ledger.identities(
            plan, candidates, owner=self.position, step=step
        ):
            for record in self.ledger.lookup(identity):
                if id(record) in adopted:
                    continue
                adopted.add(id(record))
                records.append(record)
                break
        return records

    def _attach(self, entry: _Plan, ticket: _PlanTicket) -> None:
        """Record the ticket of one plan in both directions."""
        entry.ticket = ticket
        self._ticket_plans[id(ticket)] = entry.key

    def _replayed_rounds(self, adopted: set[int]) -> list[list[_Arrival]]:
        """Return the arrivals a retry replays, grouped by their poll."""
        rounds: list[list[_Arrival]] = []
        index: int | None = None
        for arrival in self.ledger.rewind():
            if arrival.record is None or id(arrival.record) not in adopted:
                continue
            if index != arrival.poll_index:
                rounds.append([])
                index = arrival.poll_index
            rounds[-1].append(arrival)
        return rounds

    def _plan_of(self, trial: _Trial) -> _Plan | None:
        """Return the plan entry the trial proposes with."""
        key = trial.plan_key
        return None if key is None else self._plans.get(key)

    def _plan_for_ticket(self, ticket: _PlanTicket) -> _Plan | None:
        """Return the plan entry one ticket belongs to."""
        key = self._ticket_plans.get(id(ticket))
        return None if key is None else self._plans.get(key)

    def _arrival_plan(self, arrival: _Arrival) -> _Plan | None:
        """Return the plan entry one arrival belongs to."""
        record = arrival.record
        ticket = arrival.ticket if record is None else record.ticket
        return None if ticket is None else self._plan_for_ticket(ticket)

    # ------------------------------------------------------------ open state

    def _advance(self) -> StepStatus:
        """Collect, deliver, and publish the open trial."""
        trial = self._trial
        assert trial is not None
        while True:
            self._guard_closed()
            entry = self._plan_of(trial)
            assert entry is not None
            own = self._own_complete(trial, entry)
            if own:
                self._fix_step_records(trial)
                if not trial.rounds and self._step_records_complete(trial):
                    status = self._deliver(trial, entry)
                    if status is not None:
                        return status
                    continue
            if trial.rounds:
                brought = self._collect_round(trial, trial.rounds.pop(0))
            else:
                try:
                    arrivals = self.ledger.poll(wait=False)
                except BaseException as exc:
                    if self.ledger.fatal:
                        raise
                    failure = self._poll_failure(trial, exc)
                    if failure is not None:
                        raise failure
                    continue
                self._guard_closed()
                brought = self._receive(trial, arrivals)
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
        return (
            self.completion == "partial_allowed"
            and len(entry.plan.requests) == 1
            and not entry.replicate
            and not self._own_complete(trial, entry)
            and brought
        )

    def _poll_failure(
        self, trial: _Trial, exc: BaseException
    ) -> _PollFailureError | None:
        """Handle a failure a poll raised and return the one to keep waiting on.

        A submission failure of a plan the trial does not own belongs to that
        plan's records: the ledger recorded its terminal arrival, so the poll is
        retried and the arrivals are drained before any delivery is decided.  A
        submission failure of the trial's own plan propagates so the trial is
        rolled back.  Anything else is a collect or acknowledge failure the
        caller sees as the same object.
        """
        ticket = getattr(exc, "ticket", None)
        if ticket is None:
            return _PollFailureError(exc)
        entry = self._plan_for_ticket(ticket)
        if entry is None:
            return _PollFailureError(exc)
        if entry is self._plan_of(trial):
            raise exc
        return None

    def _receive(self, trial: _Trial, arrivals: list[_Arrival]) -> bool:
        """Route one poll's arrivals and apply those of the trial's plan."""
        entry = self._plan_of(trial)
        mine: list[_Arrival] = []
        for arrival in arrivals:
            self._consumed_serial = max(self._consumed_serial, arrival.serial)
            owner = self._arrival_plan(arrival)
            if owner is None:
                continue
            self._record(owner, arrival)
            if owner is entry:
                mine.append(arrival)
        return self._collect_round(trial, mine)

    def _record(self, entry: _Plan, arrival: _Arrival) -> None:
        """Record one arrival on the plan it belongs to, once."""
        if id(arrival) in entry.seen:
            return
        entry.seen.add(id(arrival))
        entry.arrivals.append(arrival)

    def _collect_round(self, trial: _Trial, arrivals: list[_Arrival]) -> bool:
        """Write the true values of one delivery round."""
        entry = self._plan_of(trial)
        assert entry is not None
        for arrival in arrivals:
            self._record(entry, arrival)
            self._consumed_serial = max(self._consumed_serial, arrival.serial)
            if entry.replicate:
                continue
            trial.arrived.update(self._write_rows(trial, entry, arrival))
        if entry.replicate and self._fold_ready(trial, entry):
            trial.arrived.update(self._fold_replicates(trial, entry))
            entry.folded = True
        return bool(arrivals)

    def _fold_ready(self, trial: _Trial, entry: _Plan) -> bool:
        """Return whether a replicate plan can be folded now."""
        return (
            not entry.folded
            and entry.ticket is not None
            and entry.ticket.complete
            and not trial.rounds
        )

    def _write_rows(self, trial: _Trial, entry: _Plan, arrival: _Arrival) -> set[int]:
        """Write one arrival's valid rows into the candidates and the archives."""
        valid = np.flatnonzero(np.asarray(arrival.valid, dtype=bool))
        if not len(valid):
            return set()
        ids = np.asarray(arrival.candidate_ids[valid], dtype=np.int64)
        _write_true_rows(
            entry.candidates,
            trial.archive,
            trial.pareto_archive,
            ids,
            np.asarray(arrival.f, dtype=np.float64)[valid],
            np.asarray(arrival.g, dtype=np.float64)[valid],
            np.asarray(arrival.cv, dtype=np.float64)[valid],
        )
        written = {int(value) for value in ids}
        trial.evaluated.update(written)
        return written

    def _fold_replicates(self, trial: _Trial, entry: _Plan) -> set[int]:
        """Fold a replicate plan's final results and write the folded rows."""
        assert entry.ticket is not None
        rows = _replicate_rows(entry)
        if rows is None:
            return set()
        ids, f, g, cv = rows
        _write_true_rows(
            entry.candidates,
            trial.archive,
            trial.pareto_archive,
            ids,
            f,
            g,
            cv,
        )
        written = {int(value) for value in ids}
        trial.evaluated.update(written)
        return written

    def _own_complete(self, trial: _Trial, entry: _Plan) -> bool:
        """Return whether every arrival the plan needs was delivered."""
        if trial.rounds:
            return False
        return entry.ticket is None or entry.ticket.complete

    def _deliver(self, trial: _Trial, entry: _Plan) -> StepStatus | None:
        """Call ``apply_results`` and publish the step when it is final."""
        final = self._own_complete(trial, entry)
        results = self._results(trial, entry, final)
        trial.arrived = set()
        outcome = self.root.apply_results(
            results,
            trial.population,
            trial.archive,
            progress=trial.progress,
        )
        self._guard_closed()
        if outcome is not None and not isinstance(outcome, StopRequest):
            raise ValidationError(
                f"the root component returned {type(outcome).__name__} from role "
                f"{_ROLE!r} method 'apply_results'; it must return a StopRequest "
                "or None"
            )
        if outcome is not None:
            if not final:
                self._release(entry)
            self._finish_step_records(trial)
            self._publish(trial)
            return self._finish(outcome.reason or "stop_request")
        if final:
            self._publish(trial)
            return StepStatus.ADVANCED
        return None

    def _results(self, trial: _Trial, entry: _Plan, final: bool) -> ProposalResults:
        """Build the delivery of one trial."""
        candidates = entry.candidates
        ids = np.asarray(candidates.get_array("id")[: len(candidates)], dtype=np.int64)
        evaluated = np.fromiter(
            (int(value) in trial.evaluated for value in ids),
            dtype=bool,
            count=len(ids),
        )
        arrived = np.fromiter(
            (int(value) in trial.arrived for value in ids),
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

    # ------------------------------------------------------------- orphans

    def _fix_step_records(self, trial: _Trial) -> None:
        """Fix the step's unadopted records once the trial's plan is complete."""
        if trial.records_fixed:
            return
        trial.records_fixed = True
        for key in self._step_plans.get(trial.step, ()):
            if trial.plan_key is not None and key == trial.plan_key:
                continue
            other = self._plans.get(key)
            if other is None or other.orphan or other.ignored:
                continue
            if other.ticket is None or not other.ticket.requests:
                continue
            other.orphan = True
            if self.failed_trial_results == "budget":
                try:
                    self.ledger.release_ticket(other.ticket)
                except Exception:
                    self._release(other)

    def _step_orphans(self, trial: _Trial, *, released_only: bool = False) -> list[int]:
        """Return the step's released record keys, in plan order."""
        keys: list[int] = []
        for key in self._step_plans.get(trial.step, ()):
            if trial.plan_key is not None and key == trial.plan_key:
                continue
            entry = self._plans.get(key)
            if entry is None or not entry.orphan:
                continue
            if released_only and entry.ignored:
                continue
            keys.append(key)
        return keys

    def _step_records_complete(self, trial: _Trial) -> bool:
        """Return whether every record the step waits for was delivered."""
        if self.failed_trial_results != "budget":
            return True
        for key in self._step_orphans(trial, released_only=True):
            entry = self._plans[key]
            if entry.ticket is None:
                continue
            if not entry.ticket.complete:
                return False
        return True

    def _finish_step_records(self, trial: _Trial) -> None:
        """Release every unadopted record of the step when the run stops."""
        for key in self._step_plans.get(trial.step, ()):
            if trial.plan_key is not None and key == trial.plan_key:
                continue
            other = self._plans.get(key)
            if other is None or other.ignored:
                continue
            other.orphan = True
            self._release(other)

    def _release_step_records(self, trial: _Trial) -> None:
        """Cancel the step's unreleased records when the step publishes."""
        if self.failed_trial_results == "budget":
            return
        for key in self._step_plans.get(trial.step, ()):
            if trial.plan_key is not None and key == trial.plan_key:
                continue
            other = self._plans.get(key)
            if other is None or other.ignored:
                continue
            other.orphan = True
            self._release(other)

    def _keep_released_rows(self, trial: _Trial) -> None:
        """Add the released records' delivered valid rows to the archives.

        The rows are taken from the delivery log, so they enter in
        delivery-record order and each one enters once.  A replicate record is
        folded first and keeps its rows once.
        """
        if self.failed_trial_results != "budget":
            return
        orphans = frozenset(self._step_orphans(trial))
        if not orphans:
            return
        folded: set[int] = set()
        for arrival in self.ledger.rewind():
            entry = self._arrival_plan(arrival)
            if entry is None or entry.key not in orphans:
                continue
            if arrival.record is not None and arrival.record.ticket is not entry.ticket:
                continue
            if entry.replicate:
                if entry.key in folded:
                    continue
                folded.add(entry.key)
                rows = _replicate_rows(entry)
                if rows is not None:
                    ids, f, g, cv = rows
                    self._keep_rows(
                        trial,
                        entry,
                        _ReleasedRows(ids, f, g, cv, _first_request_id(entry)),
                    )
                continue
            valid = np.flatnonzero(np.asarray(arrival.valid, dtype=bool))
            if not len(valid):
                continue
            self._keep_rows(
                trial,
                entry,
                _ReleasedRows(
                    np.asarray(arrival.candidate_ids[valid], dtype=np.int64),
                    np.asarray(arrival.f, dtype=np.float64)[valid],
                    np.asarray(arrival.g, dtype=np.float64)[valid],
                    np.asarray(arrival.cv, dtype=np.float64)[valid],
                    int(arrival.request_id),
                ),
            )

    def _keep_rows(self, trial: _Trial, owner: _Plan, rows: _ReleasedRows) -> None:
        """Append one released record's valid rows under fresh candidate IDs.

        A retried step restores the run's ID allocator, so the candidates it
        proposes reuse the candidate IDs the failed attempt handed out.  A kept
        record's rows therefore receive an ID of their own, allocated in
        delivery order, and the archived ID of each row is recorded.  The kept
        row keeps every column of the failed attempt's candidate row and takes
        the arrival's evaluation channels.
        """
        ledger_ids, f, g, cv, request_id = rows
        source_rows = rows_for(owner.candidates, ledger_ids)
        archived = self.allocator.allocate(len(source_rows))
        kept = owner.candidates.empty_like(capacity=len(source_rows))
        for row, candidate_id in zip(source_rows, archived, strict=True):
            values: dict[str, Any] = {
                name: np.asarray(owner.candidates.get_array(name)[int(row)])
                for name in owner.candidates.schema
                if name != "id"
            }
            values["id"] = int(candidate_id)
            if "x" not in owner.candidates.schema:
                values["genome"] = owner.candidates.genomes.take([int(row)])
            kept._append_internal(values, preserve_ids=True)
        kept_rows = np.arange(len(kept), dtype=np.intp)
        raw = EvaluationResult(
            f, g, cv, candidate_ids=np.array(archived, dtype=np.int64)
        )
        apply_true_rows(kept, archived, raw)
        append_archive_rows(
            trial.archive,
            trial.pareto_archive,
            kept,
            kept_rows,
            columns=None,
        )
        for candidate_id, archived_id in zip(ledger_ids, archived, strict=True):
            trial.orphan_mapping[(request_id, int(candidate_id))] = int(archived_id)

    def _drain_step(self, trial: _Trial) -> None:
        """Return the pending arrivals of the step before publishing."""
        while self._pending_for_step(trial):
            arrivals = self.ledger.poll(wait=False)
            self._receive(trial, arrivals)

    def _pending_for_step(self, trial: _Trial) -> bool:
        """Return whether an arrival of one of the step's tickets is pending."""
        for key in self._step_plans.get(trial.step, ()):
            entry = self._plans.get(key)
            if entry is None or entry.ticket is None:
                continue
            if self.ledger.pending_arrivals(entry.ticket):
                return True
        return False

    # ----------------------------------------------------------- publication

    def _publish(self, trial: _Trial) -> None:
        """Publish the trial's working state and advance the step."""
        entry = self._plan_of(trial)
        self._release_step_records(trial)
        self._drain_step(trial)
        if self.failed_trial_results == "budget":
            self._keep_released_rows(trial)
        serial = max(self._consumed_serial, self.ledger.delivered_serial)
        self.ledger.publish(serial, step=trial.step)
        self.population = trial.population
        self.archive = trial.archive
        self.pareto_archive = trial.pareto_archive
        if trial.orphan_mapping:
            mapping = self._orphan_ids.setdefault(trial.step, {})
            mapping.update(trial.orphan_mapping)
        if trial.step >= 1 and entry is not None and entry.plan.requests:
            self.decision_count += 1
        self.step_index = trial.step + 1
        self.hooks.journal = None
        self._journal = None
        self._trial = None
        self._memory.pop(trial.step, None)
        self._step_plans.pop(trial.step, None)
        self._prune_plans(trial.step)

    def _release(self, entry: _Plan) -> None:
        """Cancel a plan where the evaluator allows and ignore its later work."""
        entry.ignored = True
        ticket = entry.ticket
        if ticket is None:
            return
        try:
            self.ledger.cancel(ticket)
        except Exception:
            return

    def _cancel_ticket(self, entry: _Plan) -> None:
        """Release one ticket's handle where the evaluator allows."""
        ticket = entry.ticket
        if ticket is None:
            return
        try:
            self.ledger.cancel(ticket)
        except Exception:
            return

    def _prune_plans(self, step: int) -> None:
        """Drop the plans of published steps that can receive nothing more."""
        for key in list(self._plans):
            entry = self._plans[key]
            if entry.step > step:
                continue
            if (
                entry.ticket is not None
                and not entry.ignored
                and not entry.ticket.complete
            ):
                continue
            del self._plans[key]
            if entry.ticket is not None:
                self._ticket_plans.pop(id(entry.ticket), None)

    # -------------------------------------------------------------- rollback

    def _rollback(self, trial: _Trial) -> BaseException | None:
        """Undo what the trial changed and return the first restore failure."""
        failures: list[BaseException] = []
        journal = self._journal
        self.hooks.journal = None
        self._journal = None
        if journal is not None:
            try:
                journal.restore()
            except BaseException as exc:
                failures.append(exc)
        try:
            self.streams.restore(trial.streams)
        except BaseException as exc:
            failures.append(exc)
        try:
            self.allocator._reset(trial.allocator)
        except BaseException as exc:
            failures.append(exc)
        self._consumed_serial = trial.consumed_serial
        self._trial = None
        return failures[0] if failures else None

    def _finish(self, reason: str) -> StepStatus:
        """Mark the run finished and return its status."""
        self._finished = True
        self.finish_reason = reason
        return StepStatus.FINISHED

    def _raise_ledger_fatal(self) -> NoReturn:
        """Roll back an open trial and raise the ledger's fatal error."""
        error: EvaluationFatalError | None = None
        try:
            self.ledger._ensure_not_fatal()
        except EvaluationFatalError as exc:
            error = exc
        trial = self._trial
        if trial is not None:
            restore_failure = self._rollback(trial)
            if restore_failure is not None:
                self._raise_rollback_fatal(error or restore_failure, restore_failure)
        assert error is not None
        self._fatal = error
        raise error

    def _enter_fatal(self, cause: BaseException) -> NoReturn:
        """Record the fatal state and raise it."""
        error = (
            cause
            if isinstance(cause, EvaluationFatalError)
            else EvaluationFatalError(str(cause) or type(cause).__name__, self.ledger)
        )
        self._fatal = error
        raise error from cause

    def _raise_rollback_fatal(
        self, trial_error: BaseException, restore_failure: BaseException
    ) -> NoReturn:
        """Record a failed rollback and raise it with both errors chained."""
        error = TrialRollbackError(str(restore_failure), trial_error=trial_error)
        self._fatal = error
        raise error from restore_failure

    # ------------------------------------------------------------ external

    def _on_external_write(self, operation: _ExternalWrite) -> None:
        """Execute an external write now, or hold it for the commit point."""
        if self._trial is None:
            operation.apply()
            return
        self._held.append(operation)


class _PollFailureError(Exception):
    """A collect or acknowledge failure the trial keeps waiting on.

    The wrapper never formats the stored exception: a collector may raise an
    exception whose ``str`` raises, and the caller must receive the same object.
    """

    __slots__ = ("error",)

    def __init__(self, error: BaseException) -> None:
        super().__init__()
        self.error = error


@dataclass(kw_only=True)
class _StepMemory:
    """What a step keeps across the attempts of its trial."""

    progress: Progress
    limit: int | None
    chunks: Any = _UNDECIDED


@dataclass
class _Plan:
    """One issued plan of the run, keyed by its ticket."""

    key: int
    step: int
    candidates: Any
    predictions: Any
    plan_state: Any
    chunks: int | None
    plan: EvaluationPlan
    ticket: _PlanTicket | None = None
    replicate: bool = False
    arrivals: list[_Arrival] = field(default_factory=list)
    seen: set[int] = field(default_factory=set)
    folded: bool = False
    orphan: bool = False
    ignored: bool = False


@dataclass
class _Trial:
    """The working state of one trial."""

    step: int
    progress: Progress
    limit: int | None
    memory: _StepMemory
    population: Population
    archive: Archive
    pareto_archive: ParetoArchive
    streams: Any
    allocator: int
    consumed_serial: int
    plan_key: int | None = None
    adopted: set[int] = field(default_factory=set)
    rounds: list[list[_Arrival]] = field(default_factory=list)
    evaluated: set[int] = field(default_factory=set)
    arrived: set[int] = field(default_factory=set)
    records_fixed: bool = False
    orphan_mapping: dict[tuple[int, int], int] = field(default_factory=dict)


class _RequestView:
    """The request fields the replicate aggregation reads."""

    __slots__ = ("candidate_ids", "request_id")

    def __init__(self, candidate_ids: Any, request_id: Any) -> None:
        self.candidate_ids = np.asarray(candidate_ids, dtype=np.int64)
        self.request_id = np.int64(request_id)


class _PlanView:
    """The plan fields the replicate aggregation reads."""

    __slots__ = ("requests",)

    def __init__(self, requests: tuple[_RequestView, ...]) -> None:
        self.requests = requests


def _plan_view(ticket: _PlanTicket) -> Any:
    """Return the replicate aggregation view of an issued ticket."""
    return _PlanView(
        tuple(
            _RequestView(record.candidate_ids, record.request_id)
            for record in ticket.requests
        )
    )


def _arrival_update(arrival: _Arrival) -> EvaluationUpdate:
    """Return the update one arrival carries over its valid rows."""
    valid = np.flatnonzero(np.asarray(arrival.valid, dtype=bool))
    ids = np.asarray(arrival.candidate_ids[valid], dtype=np.int64)
    result = None
    if len(ids):
        result = EvaluationResult(
            np.asarray(arrival.f, dtype=np.float64)[valid],
            np.asarray(arrival.g, dtype=np.float64)[valid],
            np.asarray(arrival.cv, dtype=np.float64)[valid],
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


class _ReleasedRows(NamedTuple):
    """The valid rows of one released arrival or folded replicate record."""

    candidate_ids: np.ndarray
    f: np.ndarray
    g: np.ndarray
    cv: np.ndarray
    request_id: int


def _first_request_id(entry: _Plan) -> int:
    """Return the request ID of the first request of a released record."""
    ticket = entry.ticket
    if ticket is None or not ticket.requests:
        return int(entry.arrivals[-1].request_id)
    return int(ticket.requests[0].request_id)


def _replicate_rows(entry: _Plan) -> tuple[np.ndarray, Any, Any, Any] | None:
    """Return the folded rows of a replicate record, or ``None`` when absent."""
    ticket = entry.ticket
    if ticket is None or not entry.arrivals:
        return None
    requests = list(ticket.requests)
    if not any(len(request.candidate_ids) for request in requests):
        return None
    updates: dict[int, list[EvaluationUpdate]] = {}
    for arrival in entry.arrivals:
        updates.setdefault(int(arrival.request_id), []).append(_arrival_update(arrival))
    folded = _aggregate_repeated_updates(
        _plan_view(ticket), updates, _arrival_update(entry.arrivals[-1])
    )
    if folded.result is None or not len(folded.candidate_ids):
        return None
    return (
        np.asarray(folded.candidate_ids, dtype=np.int64),
        np.asarray(folded.result.f, dtype=np.float64),
        np.asarray(folded.result.g, dtype=np.float64),
        np.asarray(folded.result.cv, dtype=np.float64),
    )


def _write_true_rows(
    owner: Any,
    archive: Archive,
    pareto_archive: ParetoArchive,
    candidate_ids: np.ndarray,
    f: np.ndarray,
    g: np.ndarray,
    cv: np.ndarray,
) -> None:
    """Write true values into the owner rows and append them to the archives."""
    result = EvaluationResult(
        f, g, cv, candidate_ids=np.array(candidate_ids, dtype=np.int64)
    )
    apply_true_rows(owner, candidate_ids, result)
    append_archive_rows(archive, pareto_archive, owner, rows_for(owner, candidate_ids))


def _is_replicate(plan: EvaluationPlan) -> bool:
    """Return whether a plan carries one request per replicate."""
    requests = plan.requests
    return bool(requests) and all(
        "replicate" in request.metadata for request in requests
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
    allocated = 0.0
    parts: list[PlannedEvaluation] = []
    chunks_of_ids = np.array_split(
        np.asarray(request.candidate_ids, dtype=np.int64), chunks
    )
    for index, ids in enumerate(chunks_of_ids):
        if index == len(chunks_of_ids) - 1:
            cost = total_cost - allocated
        else:
            cost = total_cost * len(ids) / rows
        allocated += cost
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
            genomes=_genome_template(source),
            dense=getattr(source, "_dense_numeric_view", None),
            stored_options=source,
        )
    else:
        copied = source.empty_like(capacity=capacity)
    copied._extend_internal(source, preserve_ids=True)
    return copied


def _genome_template(source: Any) -> Any:
    """Return the empty genome batch a copy of ``source`` is built with."""
    if isinstance(source.genomes, DenseVectorBatch):
        return None
    return source.genomes.take([])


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


def _empty_collections(
    problem: Any, attributes: list[PopulationAttribute], rng: Any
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
    return population, archive, pareto_archive


def _columns(problem: Any, tree: Any) -> list[PopulationAttribute]:
    """Return the columns the run's population and archives carry."""
    attributes = [
        PopulationAttribute("f", float, (problem.n_obj,), default=np.nan),
        PopulationAttribute("g", float, (problem.n_constraints,), default=0.0),
        PopulationAttribute("cv", float, (), default=0.0),
        PopulationAttribute("id", np.int64, (), default=-1),
        PopulationAttribute(
            OBJECTIVE_SOURCE_COLUMN, np.uint8, (), default=UNKNOWN_SOURCE_CODE
        ),
    ]
    by_name = {attribute.name: attribute for attribute in attributes}
    for position in sorted(tree):
        component = tree[position]
        for role in roles_of(type(component)):
            if role.method("get_required_attrs") is None:
                continue
            for attribute in getattr(component, "get_required_attrs")(problem):
                existing = by_name.get(attribute.name)
                if existing is None:
                    attributes.append(attribute)
                    by_name[attribute.name] = attribute
                    continue
                if not _same_column(existing, attribute):
                    raise ConfigurationError(
                        "conflicting column declarations for "
                        f"{attribute.name!r} at {position}: {existing} vs "
                        f"{attribute}"
                    )
    return attributes


def _same_column(left: PopulationAttribute, right: PopulationAttribute) -> bool:
    """Return whether two column declarations produce equal storage."""
    if np.dtype(left.dtype) != np.dtype(right.dtype):
        return False
    if tuple(left.shape) != tuple(right.shape):
        return False
    try:
        return bool(
            np.array_equal(
                np.asarray(left.default),
                np.asarray(right.default),
                equal_nan=True,
            )
        )
    except TypeError:
        return bool(left.default == right.default)


def _fresh_namespace() -> str:
    """Return the external-ID namespace of a fresh run."""
    return f"run-{uuid.uuid4().hex}"
