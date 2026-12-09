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

A change to a bound component is held for the next commit point while the run
is busy -- a `step` is running, an idle commit point is running, or a trial is
open -- and otherwise it is applied at once as a commit point of its own, so
the assignment returns with the value in effect or raises from the assignment
statement.  A `step` that returns ``WAITING`` with a trial open
(`open_step is not None`) has held its writes; a ``WAITING`` return of a step
that published nothing (no trial open) left no write pending, because every
write outside a busy run applies at once.  Before a trial begins, the commit
point validates the changes the run held -- those writes and the
`SetParameter` requests callers and controllers queue -- and applies them as
one unit, so a change either lands with its handlers and its construction
record or leaves the run as it was at the step it was about to begin.

The module is internal to the runtime.
"""

from __future__ import annotations

import contextlib
import enum
import signal
import threading
import time
import uuid
from collections.abc import Generator, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple, NoReturn, cast

import numpy as np

from saealib.callback import (
    CallbackManager,
    GenerationEndEvent,
    GenerationStartEvent,
    PostEvaluationEvent,
    PostEvaluationRequestEvent,
    RunEndEvent,
    RunStartEvent,
)
from saealib.component.base import _suspended_role_context, _write_is_internal
from saealib.component.bindings import (
    _BindingStore,
    _ExternalWrite,
    _TrialJournal,
)
from saealib.component.boundary import (
    _ACTIVE_INVOCATION,
    _assign_ids,
    _RoleHooks,
)
from saealib.component.position import Position
from saealib.component.roles import roles_of
from saealib.component.tree import _instance_dictionary, _slot_values, build_tree
from saealib.exceptions import (
    ConfigurationError,
    EvaluationFatalError,
    TrialRollbackError,
    ValidationError,
)
from saealib.execution.archive_rows import append_archive_rows
from saealib.execution.commit import (
    SetParameter,
    _capture_name,
    _capture_request,
    _capture_write,
    _CloseRequestedError,
    _CommitPoint,
    _drop_superseded,
    _run_commit_point,
    _run_idle_commit_point,
)
from saealib.execution.component_streams import _bind_tree
from saealib.execution.continuation import fidelity_continuation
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
from saealib.execution.events import (
    CollectionView,
    borrow_array,
    role_event_builder,
    role_event_roles,
)
from saealib.execution.ledger import (
    EvaluationPlan,
    PlannedEvaluation,
    _Arrival,
    _EvaluationLedger,
    _PlanTicket,
    _Request,
    _RequestState,
    _TicketState,
)
from saealib.execution.observation import (
    OptimizationState,
    _StopPredicate,
    immutable_seed,
    problem_facts,
)
from saealib.execution.random_streams import _RandomStreams
from saealib.execution.transition_evaluation import apply_true_rows, rows_for
from saealib.identity import IDAllocator
from saealib.policies.evaluation import (
    FidelityPromotion,
    _aggregate_repeated_updates,
    _combine_plan_updates,
)
from saealib.population import Archive, ParetoArchive, Population, PopulationAttribute
from saealib.population.genome import DenseVectorBatch
from saealib.population.population import (
    OBJECTIVE_SOURCE_COLUMN,
    UNKNOWN_SOURCE_CODE,
)

_ROLE = "optimization"
_CLOSED = "runtime_closed"
_REENTERED = "runtime_reentered"
_COMPLETION_MODES = frozenset({"complete_batch", "partial_allowed"})
_SETTLE_PAUSE = 0.001
_RESULT_MODES = frozenset({"reproducible", "budget"})
_INITIAL_CAPACITY = 64
_UNDECIDED: Any = object()


def _promotion_planner(root: Any) -> bool:
    """Return whether the root's object fields hold a promotion planner."""
    seen: set[int] = set()
    queue: list[Any] = [root]
    while queue and len(seen) <= 10_000:
        value = queue.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, FidelityPromotion):
            if getattr(value, "next_fidelity", None) is not None:
                return True
            continue
        if isinstance(
            value,
            (np.ndarray, str, bytes, int, float, complex, bool, type(None)),
        ):
            continue
        if isinstance(value, Mapping):
            queue.extend(value.values())
            continue
        if isinstance(value, (list, tuple, set, frozenset)):
            queue.extend(value)
            continue
        dictionary, _ = _instance_dictionary(value)
        if dictionary:
            queue.extend(dictionary.values())
        queue.extend(_slot_values(value).values())
        if not isinstance(value, type):
            for klass in type(value).__mro__:
                if klass is object:
                    continue
                for attribute in getattr(klass, "__dict__", {}).values():
                    if isinstance(attribute, FidelityPromotion) and (
                        getattr(attribute, "next_fidelity", None) is not None
                    ):
                        return True
    return False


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
    termination : TerminationCondition, Termination, callable, or None, optional
        Condition the run stops on, evaluated once per published observation
        while no trial is open.  ``None`` never stops the run.
    trace : bool, optional
        Whether the role boundary keeps a trace of every call.
    callbacks : CallbackManager, optional
        Manager that receives the run's events; a fresh one when omitted.

    Raises
    ------
    ConfigurationError
        If ``root`` is not an `OptimizationStrategy`.
    ValidationError
        If a mode, a ledger option, or the termination condition is invalid.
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
        termination: Any = None,
        trace: bool = False,
        callbacks: CallbackManager | None = None,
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
        refilling = bool(getattr(root, "refill", False)) and max_pending is not None
        if refilling and failed_trial_results == "budget":
            raise ConfigurationError(
                "a refilling root and failed_trial_results='budget' cannot be "
                "combined: an orphan would outlive its step"
            )
        if refilling and completion == "partial_allowed":
            raise ConfigurationError(
                "a refilling root and completion='partial_allowed' cannot be "
                "combined: a refilling run delivers complete batches only"
            )
        self.root = root
        self.problem = problem
        self.evaluator = evaluator
        self.callbacks = CallbackManager() if callbacks is None else callbacks
        self._started = False
        self._generation_started: set[int] = set()
        self._run_end_pending = False
        self.completion = completion
        self.failed_trial_results = failed_trial_results
        self.termination = termination
        self.data: dict[str, Any] = {}
        self.position = Position.root()
        self.tree = build_tree(root)
        if refilling and _promotion_planner(root):
            raise ConfigurationError(
                "a refilling root and an evaluation planner that builds "
                "fidelity_promotion plans cannot be combined"
            )
        self.streams = _RandomStreams(seed)
        self.seed = immutable_seed(seed)
        self._facts = problem_facts(problem)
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
        self.gen = 0
        self.decision_count = 0
        self.configuration_version = 0
        self.finish_reason: str | None = None
        self.refill = bool(getattr(root, "refill", False)) and (
            self.ledger.max_pending is not None
        )
        self._stop_reason: str | None = None
        self._finished = False
        self._closed = False
        self._close_requested = False
        self._guarded = False
        self._fatal: BaseException | None = None
        self._commit_interrupt = False
        self._commit_sigint_count = 0
        self._commit_restore_handler: Any = None
        self._releasing_handles = False
        self._closing = False
        self._trial: _Trial | None = None
        self._journal: _TrialJournal | None = None
        self._pending: list[Any] = []
        self._controllers: list[Any] = []
        self._controller_step: int | None = None
        self._commit: _CommitPoint | None = None
        self._consumed_serial = 0
        self._memory: dict[int, _StepMemory] = {}
        self._plans: dict[int, _Plan] = {}
        self._ticket_plans: dict[int, int] = {}
        self._step_plans: dict[int, list[int]] = {}
        self._next_plan_key = 0
        self._orphan_ids: dict[int, dict[tuple[int, int], int]] = {}
        self._arrivals: list[_Arrival] = []
        self._seen: set[int] = set()
        self._continuation_state: dict[int, tuple[str, _PlanTicket]] = {}
        self._stop_predicate = _StopPredicate(termination)
        self._stop_predicate_held = False
        self._stop_checked: OptimizationState | None = None
        self._stop_result = False
        self._settling: int | None = None
        try:
            _bind_tree(
                self.store,
                self.tree,
                self.streams,
                problem,
                on_external_write=self._on_external_write,
                notify_previous=False,
                on_set_params=self._on_set_params,
                on_set_params_check=self._check_close,
            )
            attributes = _columns(problem, self.tree)
            self.population, self.archive, self.pareto_archive = _empty_collections(
                problem, attributes, self.streams.stream(self.position)
            )
            self._observation = self._observation_for(
                step=0,
                gen=0,
                fe=self.ledger.charged,
                decision_count=0,
                population=self.population,
                archive=self.archive,
                pareto_archive=self.pareto_archive,
            )
            for role in role_event_roles():
                self.hooks.subscribe(self._on_role_call, role=role)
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
        """Return the external writes the run holds for the next commit point.

        A write is held when it reached a bound component while the run was
        busy: a `step` ran, an idle commit point ran, or a trial was open.  A
        write outside a busy run applies at once and is never held.
        """
        return tuple(
            capture.write
            for capture in self._pending
            if capture.held and capture.write is not None
        )

    @property
    def plans(self) -> tuple[_Plan, ...]:
        """Return every outstanding plan, in issue order."""
        return tuple(self._plans[key] for key in sorted(self._plans))

    @property
    def observation(self) -> OptimizationState:
        """Return the observation of the run's last publication."""
        return self._observation

    @property
    def waiting_on(self) -> str | None:
        """Return what the run waits for, or ``None``.

        Returns
        -------
        str or None
            ``"evaluations"`` while the open trial waits for its own plan, while
            a refilling run has a published plan still to deliver, and while the
            run settles the records of a stopped step; ``"orphans"`` when the
            open trial's own plan is complete and only the released records of
            a budget-mode step are outstanding; ``None`` otherwise.
        """
        if self._settling is not None:
            return "evaluations"
        trial = self._trial
        if self.refill and self._outstanding(trial):
            return "evaluations"
        if trial is None:
            return None
        entry = self._plan_of(trial)
        if entry is not None and not self._own_complete(trial, entry):
            return "evaluations"
        if self.failed_trial_results == "budget" and not self._step_records_complete(
            trial
        ):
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

    # ------------------------------------------------------------- lifecycle

    # ---------------------------------------------------------------- events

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
        if not self.callbacks.handlers.get(type(event)):
            return
        token = _ACTIVE_INVOCATION.set(None)
        try:
            with _suspended_role_context():
                self.callbacks.dispatch(event)
        finally:
            _ACTIVE_INVOCATION.reset(token)
        self._check_close()

    def _on_role_call(self, event: Any) -> None:
        """Translate one role call into the callback event it publishes.

        A role event is published when the role runs, so a failed attempt that
        called a role still publishes it even though its trial rolled back.
        """
        builder = role_event_builder(event.role, event.method, event.phase)
        if builder is None:
            return
        translated = builder(
            self._observation,
            event.inputs,
            event.output,
            event.position,
            event.component,
        )
        self._dispatch(translated)

    def _has_handlers(self, event_type: type) -> bool:
        """Return whether a handler is registered for ``event_type``."""
        return bool(self.callbacks.handlers.get(event_type))

    def _generation_start(self, step: int) -> None:
        """Deliver the start of step ``step`` once, before its first trial."""
        if step < 1 or step in self._generation_started:
            return
        self._dispatch(GenerationStartEvent(ctx=self._observation))
        self._generation_started.add(step)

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
            When the run is closed (``runtime_closed``), or when this call
            reenters the runtime whose step is still running
            (``runtime_reentered``).
        EvaluationFatalError
            When the ledger is fatally broken; the check runs before any other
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
        with self._guard():
            if self._closed:
                raise self._closed_error()
            if self._fatal is not None:
                raise self._fatal
            if self.ledger.fatal:
                self._raise_ledger_fatal()
            if self._finished:
                self._dispatch_run_end()
                return StepStatus.FINISHED
            try:
                if not self._started:
                    self._dispatch(RunStartEvent(ctx=self._observation))
                    self._started = True
                if self._trial is None:
                    opened = self._open_trial()
                    if opened is not None:
                        return opened
                return self._advance()
            except _PollFailureError as failure:
                raise failure.error
            except BaseException as exc:
                trial = self._trial
                if trial is not None:
                    restore_failure = self._rollback(trial)
                    if restore_failure is not None:
                        if self._close_requested or isinstance(
                            exc, _CloseRequestedError
                        ):
                            error = TrialRollbackError(
                                "the rollback could not restore every managed value",
                                trial_error=None,
                            )
                            self._fatal = error
                            raise error from restore_failure
                        self._raise_rollback_fatal(exc, restore_failure)
                if self._fatal is None and self.ledger.fatal:
                    self._enter_fatal(exc)
                raise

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
                yield self._observation
            elif status is StepStatus.FINISHED:
                return self._observation

    def run(self) -> OptimizationState:
        """Drive the run to its end and return its last observation.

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
        """Roll back an open trial, release owned tickets, and drop bindings."""
        if self._closing:
            return
        if self._guarded:
            self._close_requested = True
            return
        self._finish_close()

    def _finish_close(self) -> None:
        """Roll back, release every handle, and drop the bindings."""
        if self._closing:
            return
        self._closing = True
        try:
            if self._closed:
                self._restore_commit_handler()
                self._release_ledger_handles()
                return
            self._restore_commit_handler()
            self._closed = True
            self._close_requested = False
            self._settling = None
            failure: BaseException | None = None
            first: BaseException | None = None
            trial = self._trial
            if trial is not None:
                failure = self._rollback(trial)
            for entry in list(self._plans.values()):
                if entry.ticket is None:
                    continue
                try:
                    self._cancel_ticket(entry)
                except BaseException as error:
                    first = first or error
            try:
                try:
                    self._release_ledger_handles()
                except BaseException as error:
                    first = first or error
            finally:
                self._pending = []
                self._controllers = []
                self._controller_step = None
                self.hooks.journal = None
                self._journal = None
                self.store.close()
            if failure is not None:
                error = TrialRollbackError(
                    "the rollback could not restore every managed value",
                    trial_error=None,
                )
                self._fatal = error
                raise error from failure
            if first is not None:
                raise first
        finally:
            self._closing = False

    def _release_ledger_handles(self) -> None:
        """Return the ledger's remaining handles without reentering close."""
        if self._releasing_handles:
            return
        self._releasing_handles = True
        try:
            self.ledger.release_handles()
        finally:
            self._releasing_handles = False
        self._closing = False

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

    @contextlib.contextmanager
    def _guard(self) -> Iterator[None]:
        """Guard one region of the run: a step or one idle commit point.

        The reentry check of the caller runs before the guard is entered.  A
        ``close`` inside the region only marks the run; at the exit the cleanup
        runs once, and the region reports ``runtime_closed`` with the fault that
        stopped it as the cause.  A failed rollback keeps its own error.
        """
        if self._guarded:
            raise self._reentered_error()
        self._guarded = True
        failure: BaseException | None = None
        try:
            yield
        except BaseException as exc:
            failure = exc
            raise
        finally:
            self._guarded = False
            if self._close_requested:
                cleanup: BaseException | None = None
                try:
                    self._finish_close()
                except BaseException as error:
                    cleanup = error
                if (
                    failure is not None
                    and not isinstance(failure, Exception)
                    and not isinstance(failure, _CloseRequestedError)
                ):
                    if cleanup is not None:
                        raise failure from cleanup
                    raise failure
                if cleanup is not None:
                    raise cleanup
                if isinstance(failure, TrialRollbackError) and failure is self._fatal:
                    raise failure
                if failure is None or isinstance(failure, _CloseRequestedError):
                    raise self._closed_error() from None
                raise self._closed_error() from failure

    def _check_fatal(self) -> None:
        """Refuse an idle change on a run that is fatal or broken."""
        if self._fatal is not None:
            raise self._fatal
        if self.ledger.fatal:
            self._raise_ledger_fatal()

    # ------------------------------------------------------------- idle state

    def _open_trial(self) -> StepStatus | None:
        """Run the commit point and begin, propose, and issue one trial."""
        if self._settling is not None:
            return self._poll_settling()
        step = self.step_index
        self._commit_point()
        if step >= 1 and self._proposals_allowed() and self._stop_holds():
            self._hold_stop_predicate()
        if step >= 1 and not self._proposals_allowed() and not self.refill:
            if self._attempt_records(step):
                return self._enter_settling(step)
            return self._finish("termination")
        if self._refilling(step):
            if self._proposals_allowed():
                self._generation_start(step)
            return self._open_refill_trial(step)
        memory = self._memory.get(step)
        limit = memory.limit if memory is not None else self._limit()
        if limit == 0:
            return self._finish("hard_max_fe")
        self._generation_start(step)
        trial = self._begin(step, memory, limit)
        self._propose(trial)
        self._check_close()
        entry = self._plan_of(trial)
        if entry is None:
            self._publish(trial, closing="empty", finish_reason="empty_proposal")
            return self._finish("empty_proposal")
        if entry.plan.requests:
            self._issue(trial, entry)
            self._check_close()
        return None

    def _stop_holds(self) -> bool:
        """Return whether the run stops on its current observation.

        The condition is evaluated once per published observation: the first
        call after a publication decides, later calls at the same observation
        reuse the answer, and a condition that raised remembers nothing.
        """
        observation = self._observation
        if self._stop_checked is observation:
            return self._stop_result
        result = self._stop_predicate.holds(observation)
        self._check_close()
        self._stop_checked = observation
        self._stop_result = result
        return result

    def _hold_stop_predicate(self) -> None:
        """Close the proposal gate because the stop condition holds."""
        self._stop_predicate_held = True
        if self._stop_reason is None:
            self._stop_reason = "termination"

    def _attempt_records(self, step: int) -> bool:
        """Return whether a record of an attempt of ``step`` is unsettled."""
        return self._step_records_live(step)

    def _enter_settling(self, step: int) -> StepStatus:
        """Release the failed attempt's records and settle them.

        The run reaches this only when the proposal gate closes while records
        of an attempt of the step are still unsettled, so no trial can be
        opened to settle them.  The step publishes no state, so the delivered
        rows of the released records are not kept, while the rows the ledger
        charged stay charged.
        """
        for key in self._step_plans.get(step, ()):
            entry = self._plans.get(key)
            if entry is None or entry.ignored:
                continue
            entry.orphan = True
            self._release(entry)
            self._check_close()
        self._settling = step
        return self._poll_settling()

    def _poll_settling(self) -> StepStatus:
        """Poll the released records of the settling step once.

        The stop predicate and the commit point do not run while the runtime
        settles; a poll failure or an interruption leaves every arrival pending
        and the next call resumes here.
        """
        step = self._settling
        assert step is not None
        try:
            arrivals = self.ledger.poll(wait=False)
        except BaseException as exc:
            if self.ledger.fatal:
                raise
            raise _PollFailureError(exc) from exc
        for arrival in arrivals:
            self._consumed_serial = max(self._consumed_serial, arrival.serial)
            if self._arrival_plan(arrival) is not None:
                self._incorporate(arrival)
        self._check_close()
        if self._step_records_live(step) or self.ledger.outstanding():
            try:
                time.sleep(_SETTLE_PAUSE)
            except BaseException as exc:
                raise _PollFailureError(exc) from exc
            return StepStatus.WAITING
        self._settling = None
        return self._finish("termination")

    def _step_records_live(self, step: int) -> bool:
        """Return whether a ticket of ``step`` still awaits its final arrival."""
        for key in self._step_plans.get(step, ()):
            entry = self._plans.get(key)
            if entry is None:
                continue
            if any(not ticket.complete for ticket in entry.tickets):
                return True
        return False

    def _commit_point(self) -> None:
        """Validate and apply every pending parameter change as one unit.

        The no-work check runs here, so a trial that begins with nothing to
        decide pays one list test and one flag test and never enters the commit
        point.
        """
        if not self._pending and not self._controllers_due():
            return
        _run_commit_point(self)

    def _controllers_due(self) -> bool:
        """Return whether the controllers decide the step that begins now."""
        return (
            bool(self._controllers)
            and self.step_index >= 1
            and self._controller_step != self.step_index
        )

    def _idle_commit(self, entries: list[Any]) -> None:
        """Validate and apply one idle change set as one commit point."""
        with self._guard():
            self._check_fatal()
            if not entries:
                return
            watermark = len(self._pending)
            _run_idle_commit_point(self, entries, watermark)
            _drop_superseded(self._pending, entries, watermark)

    def _on_set_params(self, component: Any, changes: Any) -> bool:
        """Take a ``set_params`` call the component's own role did not make."""
        if _write_is_internal(component):
            return False
        commit = self._commit
        if commit is not None:
            commit.set_params_change(component, changes)
            return True
        if self._guarded or self._trial is not None:
            for name, value in changes.items():
                self._pending.append(
                    _capture_name(self, component, name, value, held=True)
                )
            return True
        self._idle_commit(
            [
                _capture_name(self, component, name, value)
                for name, value in changes.items()
            ]
        )
        return True

    def request(self, command: Any) -> None:
        """Queue one change for the next commit point.

        Parameters
        ----------
        command : SetParameter
            Change the next commit point validates and applies.

        Raises
        ------
        ValidationError
            If ``command`` is not a `SetParameter`.
        ConfigurationError
            If the run is closed (``runtime_closed``).
        BaseException
            The fatal error of a broken run, when the run is fatal.

        Notes
        -----
        A request made while a step runs is taken by that step: inside a
        controller's ``decide`` it joins the running commit point with the
        controller as its source, and anywhere else in the guarded region it is
        held for the next commit point.  A request on a finished run is kept and
        never applied, because no commit point follows.  A request on a fatal
        run raises the fatal error and runs no rollback of its own: an open
        trial is rolled back by the next `step`, inside its guard.
        """
        if not isinstance(command, SetParameter):
            raise ValidationError(
                f"a run accepts SetParameter requests, not {type(command).__name__}"
            )
        if self._closed:
            raise self._closed_error()
        if self._fatal is not None:
            raise self._fatal
        if self.ledger.fatal:
            self.ledger._ensure_not_fatal()
        commit = self._commit
        if commit is not None:
            commit.request_command(command, self._commit_source())
            return
        self._pending.append(_capture_request(self, command))

    def _commit_source(self) -> str | None:
        """Return the controller a running commit point attributes to."""
        commit = self._commit
        return None if commit is None else commit.controller_source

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
            If a step or an idle commit point is running, a trial is open, or
            ``controller`` has no callable ``decide``.
        ConfigurationError
            If the run is closed (``runtime_closed``).
        """
        if self._guarded or self._trial is not None:
            raise ValidationError(
                "a controller can be added only while no step is running and "
                "no trial is open"
            )
        if self._closed:
            raise self._closed_error()
        if not callable(getattr(controller, "decide", None)):
            raise ValidationError(
                f"a controller needs a callable decide(observation), not "
                f"{type(controller).__name__}"
            )
        self._controllers.append(controller)

    def _limit(self) -> int | None:
        """Return the rows the step may add, or ``None`` without a budget."""
        hard_max_fe = self.ledger.hard_max_fe
        if hard_max_fe is None:
            return None
        held = sum(hold.rows for hold in self.ledger.holds if hold.limits)
        return max(0, hard_max_fe - self.ledger.charged - int(held))

    def _begin(
        self,
        step: int,
        memory: _StepMemory | None,
        limit: int | None,
        *,
        frozen: bool = True,
    ) -> _Trial:
        """Create the working state of one trial."""
        created = memory is None
        if created:
            memory = _StepMemory(
                progress=Progress(
                    step=step,
                    fe=self.ledger.charged,
                    decision_count=self.decision_count,
                    gen=self.gen,
                ),
                limit=limit if frozen else _UNDECIDED,
            )
            self._memory[step] = memory
        trial = _Trial(
            step=step,
            progress=(
                memory.progress
                if frozen
                else Progress(
                    step=step,
                    fe=self.ledger.charged,
                    decision_count=self.decision_count,
                    gen=self.gen,
                )
            ),
            limit=memory.limit,
            memory=memory,
            population=_copy_collection(self.population),
            archive=_copy_collection(self.archive),
            pareto_archive=_copy_collection(self.pareto_archive),
            streams=self.streams.snapshot(),
            allocator=self.allocator.next_value,
            consumed_serial=self._consumed_serial,
            memory_created=created,
            arrivals=len(self._arrivals),
        )
        journal = _TrialJournal()
        self._journal = journal
        self.hooks.journal = journal
        trial.journal = journal
        self._trial = trial
        return trial

    def _propose(self, trial: _Trial) -> None:
        """Call the root node for the trial's proposal and check it."""
        memory = trial.memory
        if memory.limit is _UNDECIDED:
            memory.limit = self._limit()
        memory.proposed = True
        role = "initialize" if trial.step == 0 else "propose"
        method = getattr(self.root, role)
        proposal = method(
            trial.population,
            trial.archive,
            progress=memory.progress,
            limit=memory.limit,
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
        if (
            self._refilling(trial.step)
            and proposal.plan.completion_rule == "fidelity_promotion"
        ):
            raise ConfigurationError(
                "a refilling root cannot issue a plan whose completion rule is "
                "fidelity_promotion"
            )
        plan = self._plan_for(trial, proposal.plan)
        if len(plan.requests) > 1 and any(
            request.replicates > 1 for request in plan.requests
        ):
            raise ValidationError(
                "a plan with several requests cannot carry replicated requests"
            )
        _require_plan_rows(plan, candidates, role)
        if not plan.requests and not len(candidates):
            trial.generations = proposal.generations
            return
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
        if plan.completion_rule == "fidelity_promotion":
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
        snapshot = _copy_collection(candidates)
        for name in candidates.schema:
            if name == "id":
                continue
            if not candidates._data[name].flags.writeable:
                snapshot._data[name].setflags(write=False)
        entry = _Plan(
            key=key,
            step=trial.step,
            candidates=snapshot,
            predictions=proposal.predictions,
            plan_state=proposal.plan_state,
            chunks=None if chunks is _UNDECIDED or chunks is None else int(chunks),
            plan=plan,
            generations=proposal.generations,
        )
        self._plans[key] = entry
        self._step_plans.setdefault(trial.step, []).append(key)
        if not self._refilling(trial.step):
            trial.rounds = self._replay_groups()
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
        if self._refilling(trial.step):
            return self._advance_refill(trial)
        while True:
            self._check_close()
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
                self._check_close()
                brought = self._receive(trial, arrivals)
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
            and not self._repeated(entry)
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
        """Incorporate one poll's arrivals; report whether any was new."""
        brought = False
        for arrival in arrivals:
            self._consumed_serial = max(self._consumed_serial, arrival.serial)
            owner = self._arrival_plan(arrival)
            if owner is None:
                continue
            if self._incorporate(arrival):
                brought = True
        self._refresh_plan_views()
        return brought

    def _collect_round(self, trial: _Trial, arrivals: list[_Arrival]) -> bool:
        """Incorporate one replayed poll's arrivals."""
        return self._receive(trial, arrivals)

    def _own_complete(self, trial: _Trial, entry: _Plan) -> bool:
        """Return whether every arrival the plan needs was incorporated."""
        return self._final_ready(entry, self._plan_prefix(entry))

    def _apply(self, trial: _Trial, results: ProposalResults) -> StopRequest | None:
        """Call the root's ``apply_results`` once and check what it returns."""
        outcome = self.root.apply_results(
            results,
            trial.population,
            trial.archive,
            progress=trial.progress,
        )
        self._check_close()
        if outcome is not None and not isinstance(outcome, StopRequest):
            raise ValidationError(
                f"the root component returned {type(outcome).__name__} from role "
                f"{_ROLE!r} method 'apply_results'; it must return a StopRequest "
                "or None"
            )
        return outcome

    def _deliver(self, trial: _Trial, entry: _Plan) -> StepStatus | None:
        """Call ``apply_results`` and publish the step when it is final."""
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
        outcome = self._apply(trial, results)
        if final:
            trial.finished.add(entry.key)
        if outcome is not None:
            trial.stop_reason = trial.stop_reason or outcome.reason or "stop_request"
            reason = outcome.reason or "stop_request"
            self._publish(
                trial, closing="stop" if final else "partial", finish_reason=reason
            )
            return self._finish(reason)
        if final:
            self._publish(trial)
            return StepStatus.ADVANCED
        return None

    # -------------------------------------------------------------- refill

    def _refilling(self, step: int) -> bool:
        """Return whether a trial of *step* refills instead of waiting."""
        return self.refill and step >= 1

    def _open_refill_trial(self, step: int) -> StepStatus:
        """Begin a trial of a refilling run and deliver, propose, and publish."""
        trial = self._begin(step, self._memory.get(step), None, frozen=False)
        return self._advance_refill(trial)

    def _advance_refill(self, trial: _Trial) -> StepStatus:
        """Deliver the plans that are due, propose when allowed, and publish."""
        while True:
            self._check_close()
            brought, delivered = self._refill_round(trial)
            self._check_close()
            if not self._proposals_allowed() and not self._outstanding(trial):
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

    def _proposals_allowed(self) -> bool:
        """Return whether a trial may call ``propose``.

        The gate closes for good on the first stop of the run: the stop
        condition, a stop request, an empty proposal, or an exhausted budget.
        """
        if self._stop_predicate_held or self._stop_reason is not None:
            return False
        trial = self._trial
        return trial is None or trial.stop_reason is None

    def _may_propose(self, trial: _Trial) -> bool:
        """Return whether this trial proposes the step's plan."""
        if not self._proposals_allowed():
            return False
        if trial.memory.proposed:
            return True
        return self._refill_capacity() >= 1

    def _refill_capacity(self) -> int:
        """Return how many logical requests fit before the pending limit."""
        max_pending = self.ledger.max_pending
        assert max_pending is not None
        return max_pending - self.ledger.outstanding()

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
        if not memory.proposed and memory.limit is _UNDECIDED:
            memory.limit = self._limit()
        if not memory.proposed and memory.limit == 0:
            trial.stop_reason = trial.stop_reason or "hard_max_fe"
            return self._close_or_wait(trial)
        self._propose(trial)
        self._check_close()
        entry = self._plan_of(trial)
        if entry is None:
            trial.stop_reason = trial.stop_reason or "empty_proposal"
            return self._close_or_wait(trial)
        if not entry.plan.requests:
            if not len(entry.candidates):
                trial.stop_reason = trial.stop_reason or "empty_proposal"
                return self._close_or_wait(trial)
            self._deliver_proposal(trial, entry)
            self._check_close()
            stopped = trial.stop_reason is not None and not self._outstanding(trial)
            reason = trial.stop_reason or "stop_request"
            self._publish_refill(
                trial, advance=True, finish_reason=reason if stopped else None
            )
            if stopped:
                return self._finish(reason)
            return StepStatus.ADVANCED
        self._issue(trial, entry)
        self._check_close()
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
        reason = trial.stop_reason or "stop_request"
        self._publish_refill(
            trial, advance=False, release=release, finish_reason=reason
        )
        return self._finish(reason)

    def _refill_round(self, trial: _Trial) -> tuple[bool, bool]:
        """Incorporate the replayed polls and one new poll, delivering what is due."""
        brought = False
        delivered = False
        for arrivals in self._replay_groups():
            if self._incorporate_all(arrivals):
                brought = True
            self._refresh_plan_views()
            delivered = self._deliver_due(trial) or delivered
        while True:
            arrivals = self._poll_arrivals(trial)
            if not self._incorporate_all(arrivals):
                break
            brought = True
            self._refresh_plan_views()
            delivered = self._deliver_due(trial) or delivered
        delivered = self._deliver_due(trial) or delivered
        self._refresh_plan_views()
        return brought, delivered

    def _replay_groups(self) -> list[list[_Arrival]]:
        """Return the unpublished arrivals grouped by the poll that carried them."""
        groups: list[list[_Arrival]] = []
        index: int | None = None
        for arrival in self.ledger.rewind():
            if self._arrival_plan(arrival) is None:
                continue
            if index != arrival.poll_index:
                groups.append([])
                index = arrival.poll_index
            groups[-1].append(arrival)
        return groups

    def _poll_arrivals(self, trial: _Trial) -> list[_Arrival]:
        """Return one poll's arrivals, classifying what it raises."""
        while True:
            try:
                arrived = self.ledger.poll(wait=False)
            except BaseException as exc:
                if self.ledger.fatal or self._close_requested:
                    raise
                failure = self._refill_poll_failure(trial, exc)
                if failure is not None:
                    raise failure
                continue
            self._check_close()
            return arrived

    def _refill_poll_failure(
        self, trial: _Trial, exc: BaseException
    ) -> _PollFailureError | None:
        """Classify a poll failure of a refilling trial.

        A submission failure belongs to the record it created: the ledger
        recorded its terminal arrival, so the poll is retried.  Anything else is
        a collect or acknowledge failure the caller keeps waiting on.
        """
        if getattr(exc, "ticket", None) is None:
            return _PollFailureError(exc)
        return None

    def _deliver_due(self, trial: _Trial) -> bool:
        """Deliver every published plan that is due, in making-arrival order."""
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
            self._check_close()
            delivered = True
        return delivered

    def _deliver_plan(self, trial: _Trial, entry: _Plan) -> None:
        """Write one plan's new arrivals and deliver its results once."""
        prefix = self._plan_prefix(entry)
        cursor = trial.delivered.setdefault(entry.key, _Cursor())
        new = prefix[cursor.arrivals :]
        written = self._write_delivery(trial, entry, new)
        cursor.arrivals = len(prefix)
        cursor.rows |= written
        results = self._plan_results(trial, entry, written, cursor.rows)
        trial.arrived = set(written)
        outcome = self._apply(trial, results)
        trial.finished.add(entry.key)
        trial.delivered_plans.append(entry.key)
        if outcome is not None:
            trial.stop_reason = trial.stop_reason or outcome.reason or "stop_request"

    def _deliver_proposal(self, trial: _Trial, entry: _Plan) -> None:
        """Deliver a proposal that has candidates but nothing to evaluate."""
        cursor = trial.delivered.setdefault(entry.key, _Cursor())
        results = self._plan_results(trial, entry, set(), cursor.rows, True)
        trial.arrived = set()
        outcome = self._apply(trial, results)
        trial.finished.add(entry.key)
        if outcome is not None:
            trial.stop_reason = trial.stop_reason or outcome.reason or "stop_request"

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
        the ledger publishes.  ``finish_reason`` marks the run finished after
        the publication and before its events are delivered.
        """
        publication = self._prepare_refill(
            trial,
            advance=advance,
            release=release,
            finish_reason=finish_reason,
        )
        self._run_commit(publication)
        self._dispatch_publication(
            trial.step, publication.requests or (), publication.plans, advance
        )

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
        """Forget the incorporated arrivals of plans that are gone."""
        kept: list[_Arrival] = []
        for arrival in self._arrivals:
            if arrival.record is None or self._arrival_plan(arrival) is not None:
                kept.append(arrival)
            else:
                self._seen.discard(id(arrival))
        self._arrivals = kept

    def _swap_published(self, trial: _Trial) -> None:
        """Replace the published collections with the trial's working ones."""
        self.population = trial.population
        self.archive = trial.archive
        self.pareto_archive = trial.pareto_archive
        if trial.orphan_mapping:
            mapping = self._orphan_ids.setdefault(trial.step, {})
            mapping.update(trial.orphan_mapping)

    # -------------------------------------------------- refill plan facts

    def _plan_prefix(self, entry: _Plan) -> list[_Arrival]:
        """Return the incorporated arrivals of a plan's records, in order."""
        records = {id(record) for record in entry.records}
        if not records:
            return []
        return [
            arrival
            for arrival in self._arrivals
            if arrival.record is not None and id(arrival.record) in records
        ]

    def _final_ready(self, entry: _Plan, prefix: list[_Arrival]) -> bool:
        """Return whether every record of a plan has a final arrival in *prefix*."""
        finals = {
            int(arrival.request_id)
            for arrival in prefix
            if arrival.final and arrival.record is not None
        }
        return all(int(record.request_id) in finals for record in entry.records)

    def _incorporate_all(self, arrivals: list[_Arrival]) -> bool:
        """Append every arrival to the incorporated sequence."""
        recorded = False
        for arrival in arrivals:
            recorded = self._incorporate(arrival) or recorded
        return recorded

    def _repeated(self, entry: _Plan) -> bool:
        """Return whether a plan carries more than one record per request."""
        return entry.replicate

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
        """Append one arrival to the incorporated sequence, once."""
        if id(arrival) in self._seen:
            return False
        self._seen.add(id(arrival))
        self._arrivals.append(arrival)
        self._note_continuation(arrival)
        return True

    def _refresh_plan_views(self) -> None:
        """Refresh the observable per-plan copies."""
        for entry in self._plans.values():
            if not entry.published and entry.key not in self._step_plans.get(
                self._trial.step if self._trial is not None else -1, ()
            ):
                continue
            prefix = self._plan_prefix(entry)
            entry.arrivals = list(prefix)
            entry.seen = {id(arrival) for arrival in prefix}

    # ------------------------------------------------------------- writes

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
        """Write the values the delivered arrivals establish; return their rows."""
        working = self._working(trial, entry)
        written: set[int] = set()
        if entry.promotion or entry.replicate:
            for rows in _plan_rows(entry, self._plan_prefix(entry)):
                written |= self._write_row_set(trial, working, rows)
            return written
        ordered: list[_Arrival] = []
        for records in entry.request_groups().values():
            record = records[0]
            ordered.extend(arrival for arrival in new if arrival.record is record)
        for rows in _plan_rows(entry, ordered):
            written |= self._write_row_set(trial, working, rows)
        return written

    def _write_row_set(
        self,
        trial: _Trial,
        working: Population,
        rows: tuple[Any, ...],
    ) -> set[int]:
        """Write one established row set into the working candidates and archives."""
        ids = np.asarray(rows[0], dtype=np.int64)
        if not len(ids):
            return set()
        _write_true_rows(working, trial.archive, trial.pareto_archive, rows)
        return {int(value) for value in ids}

    def _offspring_values(self, entry: _Plan) -> Any:
        """Return the plan's candidates with the values its arrivals established.

        The rows are rebuilt from the incorporated arrivals, so what the
        strategy writes or deletes in the working population never reaches
        them.  A row no arrival established keeps the value the proposal
        carried.
        """
        offspring = _copy_collection(entry.candidates)
        for rows in _plan_rows(entry, self._plan_prefix(entry)):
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

    # -------------------------------------------------------- continuation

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
            entry.candidates,
            updates,
            low_id,
            self.problem,
        )
        if continuation is None:
            return
        plan = EvaluationPlan(requests=(continuation.request,))
        adopt = self._adoptable(plan, entry.candidates, trial.step, trial.adopted)
        high = self.ledger.issue(
            plan,
            entry.candidates,
            owner=self.position,
            step=trial.step,
            adopt=adopt or None,
            terminal_on_failure=True,
        )
        self._attach_continuation(entry, high)
        self._check_close()

    def _attach_continuation(self, entry: _Plan, ticket: _PlanTicket) -> None:
        """Record the continuation ticket of one plan in both directions."""
        earlier = entry.continuation_ticket
        if earlier is not None and earlier is not ticket:
            self._ticket_plans.pop(id(earlier), None)
        entry.continuation_ticket = ticket
        self._ticket_plans[id(ticket)] = entry.key

    # ------------------------------------------------------------- orphans

    def _is_orphan(self, trial: _Trial | None, entry: _Plan) -> bool:
        """Return whether a plan is released, including inside an open trial."""
        return entry.orphan or (trial is not None and entry.key in trial.orphans)

    def _fix_step_records(self, trial: _Trial) -> None:
        """Stop the submission of the step's unadopted records."""
        if trial.records_fixed:
            return
        trial.records_fixed = True
        if self.failed_trial_results != "budget":
            return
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
                self.ledger.suspend_ticket(ticket)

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
        if self.failed_trial_results != "budget":
            return True
        for key in self._step_orphans(trial, released_only=True):
            entry = self._plans[key]
            finals = {
                int(arrival.request_id)
                for arrival in self._plan_prefix(entry)
                if arrival.final and arrival.record is not None
            }
            for record in entry.records:
                if int(record.request_id) in finals:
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

    def _keep_released_rows(self, trial: _Trial, keys: tuple[int, ...]) -> None:
        """Add the released records' delivered valid rows to the archives.

        The rows are taken from the delivery log, so they enter in
        delivery-record order and each one enters once.  A promotion or
        replicate record is folded from every arrival of its records the log
        holds, including arrivals the trial has not replayed yet.  A replicate
        record a suspension holds back is folded with the status its closing
        arrival will carry.  The target records are enumerated without
        changing them, so a failed publication leaves them adoptable.
        """
        if self.failed_trial_results != "budget":
            return
        orphans = frozenset(keys)
        if not orphans:
            return
        replayed = self.ledger.rewind()
        arrival_records: dict[int, list[_Arrival]] = {}
        for arrival in replayed:
            record = arrival.record
            if record is None:
                continue
            owner = self._arrival_plan(arrival)
            if owner is None or record.ticket not in owner.tickets:
                continue
            arrival_records.setdefault(owner.key, []).append(arrival)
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
                for rows in _plan_rows(entry, prefix, final_status=final_status):
                    self._keep_rows(trial, entry, rows)
                continue
            for rows in _plan_rows(entry, [arrival]):
                self._keep_rows(trial, entry, rows)

    def _projected_final_status(self, entry: _Plan) -> EvaluationStatus | None:
        """Return the status a suspended replicate record will close with."""
        if not any(ticket.state is _TicketState.SUSPENDED for ticket in entry.tickets):
            return None
        for record in entry.records:
            if not _suspended_record(record):
                continue
            failure = record.retry_failure
            return EvaluationStatus.CANCELLED if failure is None else failure.status
        return None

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

    def _take_pending(self, trial: _Trial) -> list[_Arrival]:
        """Incorporate the arrivals the ledger holds but has not returned yet."""
        taken: list[_Arrival] = []
        while self.ledger.pending_arrivals():
            arrivals = self.ledger.deliver_pending()
            taken.extend(arrivals)
            self._receive(trial, arrivals)
        return taken

    # ----------------------------------------------------------- publication

    def _publish(
        self,
        trial: _Trial,
        *,
        closing: str | None = None,
        finish_reason: str | None = None,
    ) -> None:
        """Prepare what a publication reports, then commit the step.

        Parameters
        ----------
        trial : _Trial
            Working state of the step.
        closing : str or None
            ``None`` for a step that advances, ``"empty"`` for an empty
            proposal, ``"stop"`` for a final stop request, and ``"partial"``
            for a non-final one.  A closing publication releases the step's own
            plan and every unadopted record, in both failure modes.
        finish_reason : str or None
            Reason the run finishes with; the run is marked finished after the
            publication and before its events are delivered.
        """
        publication = self._prepare_publish(
            trial, closing=closing, finish_reason=finish_reason
        )
        self._run_commit(publication)
        self._dispatch_publication(
            trial.step, publication.requests or (), publication.plans, True
        )

    def _prepare_publish(
        self,
        trial: _Trial,
        *,
        closing: str | None,
        finish_reason: str | None,
    ) -> _Publication:
        """Do the work of a step publication that a rollback can undo."""
        self._take_pending(trial)
        entry = self._plan_of(trial)
        cancel, release, orphans = self._publication_targets(
            trial, refill=False, advance=True, release=False, closing=closing
        )
        mark_published = entry is not None
        if finish_reason is not None:
            cancel += self._drop_keys(trial, entry, mark_published, cancel)
        if self.failed_trial_results == "budget":
            self._keep_released_rows(trial, orphans)
        gen = self.gen
        if trial.step >= 1:
            gen += trial.generations if entry is None else entry.generations
        decisions = self.decision_count
        if trial.step >= 1 and entry is not None and entry.plan.requests:
            decisions += 1
        observation = self._observation_for(
            step=trial.step,
            gen=gen,
            fe=self.ledger.charged,
            decision_count=decisions,
            population=trial.population,
            archive=trial.archive,
            pareto_archive=trial.pareto_archive,
        )
        requests, plan = self._publication_payloads(trial, entry, cancel)
        self._check_close()
        return _Publication(
            kind=_PublicationKind.ADVANCE,
            trial=trial,
            entry=entry,
            observation=observation,
            requests=requests,
            plans=() if plan is None else (plan,),
            cancel=cancel,
            release=release,
            orphans=orphans,
            step=trial.step,
            gen=gen,
            decision_count=decisions,
            step_index=trial.step + 1,
            stop_reason=None,
            finish_reason=finish_reason,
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
        self._take_pending(trial)
        entry = self._plan_of(trial)
        cancel, released, orphans = self._publication_targets(
            trial, refill=True, advance=advance, release=release, closing=None
        )
        mark_published = advance and entry is not None
        if finish_reason is not None:
            cancel += self._drop_keys(trial, entry, mark_published, cancel)
        gen = self.gen
        decisions = self.decision_count
        if advance and trial.step >= 1 and entry is not None:
            gen += entry.generations
            if entry.plan.requests:
                decisions += 1
        elif trial.step >= 1 and entry is None:
            gen += trial.generations
        step = trial.step if advance else self.step_index - 1
        observation = self._observation_for(
            step=step,
            gen=gen,
            fe=self.ledger.charged,
            decision_count=decisions,
            population=trial.population,
            archive=trial.archive,
            pareto_archive=trial.pareto_archive,
        )
        requests, plans = self._refill_payloads(trial)
        self._check_close()
        stop_reason = (
            trial.stop_reason
            if trial.stop_reason is not None and self._stop_reason is None
            else None
        )
        return _Publication(
            kind=(_PublicationKind.ADVANCE if advance else _PublicationKind.DELIVER),
            trial=trial,
            entry=entry,
            observation=observation,
            requests=requests,
            plans=plans,
            cancel=cancel,
            release=released,
            orphans=orphans,
            step=step,
            gen=gen,
            decision_count=decisions,
            step_index=trial.step + 1 if advance else self.step_index,
            stop_reason=stop_reason,
            finish_reason=finish_reason,
        )

    def _drop_keys(
        self,
        trial: _Trial,
        entry: _Plan | None,
        mark_published: bool,
        cancel: tuple[int, ...],
    ) -> tuple[int, ...]:
        """Return plans the closing publication releases after finishing."""
        return tuple(
            key
            for key, plan in self._plans.items()
            if not plan.published
            and not plan.ignored
            and key not in cancel
            and not (mark_published and plan is entry)
        )

    def _publication_targets(
        self,
        trial: _Trial,
        *,
        refill: bool,
        advance: bool,
        release: bool,
        closing: str | None,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        """Return the plans a publication cancels, releases, and marks orphan."""
        unadopted = tuple(self._unadopted_keys(trial))
        if refill:
            closing_refill = (
                advance
                or release
                or (
                    not self._proposals_allowed()
                    and trial.plan_key is None
                    and trial.memory.proposed
                )
            )
            if closing_refill:
                return unadopted, (), unadopted
            return (), (), ()
        if closing is not None:
            cancel = unadopted
            if closing == "partial" and trial.plan_key is not None:
                cancel = (trial.plan_key, *unadopted)
            return cancel, (), unadopted
        if self.failed_trial_results == "budget":
            orphans = tuple(
                key
                for key in self._step_plans.get(trial.step, ())
                if key in trial.orphans
            )
            releasing = tuple(
                key
                for key in orphans
                if any(
                    ticket.state is _TicketState.SUSPENDED
                    for ticket in self._plans[key].tickets
                )
            )
            return (), releasing, orphans
        return unadopted, (), unadopted

    def _run_commit(self, publication: _Publication) -> None:
        """Commit a publication."""
        self._commit_publication(publication)

    def _commit_publication(self, publication: _Publication) -> None:
        """Close the trial and apply the effects a publication cannot undo."""
        self._commit_interrupt = False
        self._commit_sigint_count = 0
        self._commit_restore_handler = None
        try:
            try:
                self._install_commit_handler()
                self.hooks.journal = None
                self._journal = None
                self._trial = None
                try:
                    for key in publication.orphans:
                        entry = self._plans.get(key)
                        if entry is not None:
                            entry.orphan = True
                    for key in publication.cancel:
                        entry = self._plans.get(key)
                        if entry is not None:
                            entry.ignored = True
                    for key in publication.cancel:
                        entry = self._plans.get(key)
                        if entry is None:
                            continue
                        for ticket in entry.tickets:
                            self.ledger.cancel(ticket)
                    for key in publication.release:
                        entry = self._plans.get(key)
                        if entry is None:
                            continue
                        for ticket in entry.tickets:
                            self.ledger.release_ticket(ticket)
                    arrivals = self._take_pending(publication.trial)
                    if (
                        publication.requests is not None
                        and publication.advances
                        and not self._refilling(publication.trial.step)
                    ):
                        released: list[_Arrival] = []
                        for arrival in arrivals:
                            if not arrival.final or arrival.record is None:
                                continue
                            owner = self._arrival_plan(arrival)
                            if owner is None or owner.step != publication.trial.step:
                                continue
                            released.append(arrival)
                        released.sort(key=lambda arrival: arrival.serial)
                        publication.requests += tuple(
                            _request_payload(arrival) for arrival in released
                        )
                    serial = max(self._consumed_serial, self.ledger.delivered_serial)
                    self.ledger.publish(serial, step=publication.step)
                    self._apply_publication(publication)
                    if publication.finish_reason is not None:
                        self._mark_finished(publication.finish_reason)
                except BaseException as error:
                    self._record_fatal(error)
                    raise
            finally:
                self._restore_commit_handler()
        except BaseException as error:
            if self._trial is None:
                self._record_fatal(error)
            raise
        if self._commit_interrupt:
            raise KeyboardInterrupt

    def _apply_publication(self, publication: _Publication) -> None:
        """Swap in the published state and clean up after the step."""
        trial = publication.trial
        self._swap_published(trial)
        self.gen = publication.gen
        self.decision_count = publication.decision_count
        self.step_index = publication.step_index
        self._observation = publication.observation
        if publication.stop_reason is not None and self._stop_reason is None:
            self._stop_reason = publication.stop_reason
        if publication.advances and publication.entry is not None:
            publication.entry.published = True
        if publication.advances or not trial.memory.proposed:
            self._memory.pop(trial.step, None)
        if publication.advances:
            self._step_plans.pop(trial.step, None)
        self._prune_plans(publication.step, trial.finished)
        if publication.advances:
            self._generation_started.discard(trial.step)

    def _install_commit_handler(self) -> None:
        """Swap the default SIGINT handler for the commit stage when allowed."""
        if not (
            threading.current_thread() is threading.main_thread()
            and signal.getsignal(signal.SIGINT) is signal.default_int_handler
        ):
            return
        self._commit_restore_handler = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, self._on_commit_sigint)

    def _restore_commit_handler(self) -> None:
        """Restore the saved SIGINT handler once, keeping it until success."""
        saved = self._commit_restore_handler
        if saved is None:
            return
        signal.signal(signal.SIGINT, saved)
        self._commit_restore_handler = None

    def _on_commit_sigint(self, signum: int, frame: Any) -> None:
        """Remember the first interrupt and raise immediately from the second."""
        self._commit_interrupt = True
        self._commit_sigint_count += 1
        if self._commit_sigint_count >= 2:
            self._restore_commit_handler()
            raise KeyboardInterrupt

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
        want_requests = self._has_handlers(PostEvaluationRequestEvent)
        want_plans = self._has_handlers(PostEvaluationEvent)
        if not want_requests and not want_plans:
            return None, None
        final: list[_Arrival] = []
        for arrival in self.ledger.rewind():
            if not arrival.final or arrival.record is None:
                continue
            owner = self._arrival_plan(arrival)
            if owner is None or owner.step != trial.step:
                continue
            final.append(arrival)
        final.sort(key=lambda arrival: arrival.serial)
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
        return tuple(_request_payload(arrival) for arrival in final), plan

    def _refill_payloads(
        self, trial: _Trial
    ) -> tuple[tuple[tuple[Any, ...], ...] | None, tuple[tuple[Any, ...], ...]]:
        """Return what the events of a refilling publication report."""
        want_requests = self._has_handlers(PostEvaluationRequestEvent)
        want_plans = self._has_handlers(PostEvaluationEvent)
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

    def _dispatch_publication(
        self,
        step: int,
        requests: tuple[tuple[Any, ...], ...],
        plans: tuple[tuple[Any, ...], ...],
        advanced: bool,
    ) -> None:
        """Deliver the events a publication produces, in publication order."""
        for request_id, candidate_ids, size, status in requests:
            try:
                self._dispatch(
                    PostEvaluationRequestEvent(
                        ctx=self._observation,
                        request_id=request_id,
                        candidate_ids=candidate_ids,
                        size=size,
                        status=status,
                        origin_kind=0,
                    )
                )
            except Exception as error:
                if self._close_requested:
                    raise
                failure = EvaluationFatalError(
                    "post-evaluation-request callback failed", self._observation
                )
                self._fatal = failure
                raise failure from error
        for offspring, candidate_ids, request_id, status in plans:
            self._dispatch(
                PostEvaluationEvent(
                    ctx=self._observation,
                    offspring=offspring,
                    candidate_ids=candidate_ids,
                    request_id=request_id,
                    status=status,
                )
            )
        if advanced and step >= 1:
            self._dispatch(GenerationEndEvent(ctx=self._observation))

    def _release(self, entry: _Plan) -> None:
        """Cancel a plan where the evaluator allows and ignore its later work."""
        entry.ignored = True
        self._cancel_ticket(entry)

    def _cancel_ticket(self, entry: _Plan) -> None:
        """Release one plan's handles where the evaluator allows."""
        for ticket in entry.tickets:
            try:
                self.ledger.cancel(ticket)
            except Exception:
                continue

    # -------------------------------------------------------------- rollback

    def _rollback(self, trial: _Trial) -> BaseException | None:
        """Undo what the trial changed and return the first restore failure."""
        failures: list[BaseException] = []
        journal = trial.journal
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
        removed = self._arrivals[trial.arrivals :]
        del self._arrivals[trial.arrivals :]
        for arrival in removed:
            self._seen.discard(id(arrival))
        self._refresh_plan_views()
        if trial.memory_created and not trial.memory.proposed:
            self._memory.pop(trial.step, None)
        self._consumed_serial = trial.consumed_serial
        self._trial = None
        return failures[0] if failures else None

    def _finish(self, reason: str) -> StepStatus:
        """Mark the run finished, notify the observers, and return its status."""
        self._mark_finished(reason)
        self._dispatch_run_end()
        return StepStatus.FINISHED

    def _mark_finished(self, reason: str) -> None:
        """Record the terminal transition before any observer is notified.

        The run-level latch wins over the reason the closing trial reports, so
        the first stop of a run is the finish reason wherever the finish is
        reached from.  The last observation is replaced by one carrying the
        finish reason.
        """
        if self._finished:
            return
        self._finished = True
        self.finish_reason = self._stop_reason or reason
        self._observation = self._observation._with_finish_reason(self.finish_reason)
        self._run_end_pending = True
        self._drop_attempts()

    def _dispatch_run_end(self) -> None:
        """Deliver the end-of-run event once, when the run finished."""
        if not self._run_end_pending:
            return
        self._run_end_pending = False
        self._dispatch(RunEndEvent(ctx=self._observation))

    def _drop_attempts(self) -> None:
        """Forget every plan and step the run left behind."""
        for key in list(self._plans):
            entry = self._plans[key]
            for ticket in entry.tickets:
                self._ticket_plans.pop(id(ticket), None)
        self._plans.clear()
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
        fe: int,
        decision_count: int,
        population: Any,
        archive: Any,
        pareto_archive: Any,
    ) -> OptimizationState:
        """Build one observation from the run's facts and given collections."""
        direction, n_obj = self._facts
        return OptimizationState(
            step=step,
            gen=gen,
            fe=fe,
            decision_count=decision_count,
            population=population,
            archive=archive,
            pareto_archive=pareto_archive,
            problem=self.problem,
            direction=direction,
            n_obj=n_obj,
            entropy=self.streams.entropy,
            seed=self.seed,
            data=self.data,
        )

    def _raise_ledger_fatal(self) -> NoReturn:
        """Roll back an open trial and raise the ledger's fatal error."""
        error: EvaluationFatalError | None = None
        try:
            self.ledger._ensure_not_fatal()
        except EvaluationFatalError as exc:
            error = exc
        trial = self._trial
        restore_failure = None if trial is None else self._rollback(trial)
        if restore_failure is not None:
            self._raise_rollback_fatal(error or restore_failure, restore_failure)
        assert error is not None
        self._settling = None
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
        self._settling = None
        self._fatal = error
        return error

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
        error = TrialRollbackError(
            "the rollback could not restore every managed value",
            trial_error=trial_error,
        )
        self._fatal = error
        raise error from restore_failure

    # ------------------------------------------------------------ external

    def _on_external_write(self, operation: _ExternalWrite) -> None:
        """Hold an external write, hand it to the commit point, or commit it.

        While the run is busy -- a step is running, an idle commit point is
        running, or a trial is open -- the write is held for the next commit
        point.  Otherwise the write becomes a commit point of its own, which
        applies it before the assignment returns or raises from it.
        """
        commit = self._commit
        if commit is not None:
            commit.external_write(operation)
            return
        if self._guarded or self._trial is not None:
            self._pending.append(_capture_write(self, operation, held=True))
            return
        self._idle_commit([_capture_write(self, operation)])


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
    limit: Any
    chunks: Any = _UNDECIDED
    proposed: bool = False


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
    generations: int = 1
    ticket: _PlanTicket | None = None
    continuation_ticket: _PlanTicket | None = None
    published: bool = False
    arrivals: list[_Arrival] = field(default_factory=list)
    seen: set[int] = field(default_factory=set)
    orphan: bool = False
    ignored: bool = False

    @property
    def tickets(self) -> tuple[_PlanTicket, ...]:
        """Return the plan's tickets in issue order."""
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
        """Return the plan's records grouped by ticket and request index."""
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
        """Return whether every record has a final arrival in the plan's view."""
        finals = {int(arrival.request_id) for arrival in self.arrivals if arrival.final}
        return all(int(record.request_id) in finals for record in self.records)


@dataclass
class _Cursor:
    """What one trial delivered of one plan."""

    arrivals: int = 0
    rows: set[int] = field(default_factory=set)


@dataclass
class _Trial:
    """The working state of one trial."""

    step: int
    progress: Progress
    limit: Any
    memory: _StepMemory
    population: Population
    archive: Archive
    pareto_archive: ParetoArchive
    streams: Any
    allocator: int
    consumed_serial: int
    memory_created: bool = False
    journal: Any = None
    arrivals: int = 0
    delivered: dict[int, _Cursor] = field(default_factory=dict)
    populations: dict[int, Population] = field(default_factory=dict)
    finished: set[int] = field(default_factory=set)
    plan_key: int | None = None
    adopted: set[int] = field(default_factory=set)
    rounds: list[list[_Arrival]] = field(default_factory=list)
    evaluated: set[int] = field(default_factory=set)
    arrived: set[int] = field(default_factory=set)
    records_fixed: bool = False
    stop_reason: str | None = None
    generations: int = 0
    delivered_plans: list[int] = field(default_factory=list)
    orphan_mapping: dict[tuple[int, int], int] = field(default_factory=dict)
    orphans: set[int] = field(default_factory=set)


class _PublicationKind(enum.Enum):
    """The operation a publication performs."""

    ADVANCE = "advance"
    DELIVER = "deliver"


@dataclass
class _Publication:
    """What a publication decided before its irreversible stage."""

    kind: _PublicationKind
    trial: _Trial
    entry: _Plan | None
    observation: Any
    requests: tuple[tuple[Any, ...], ...] | None
    plans: tuple[tuple[Any, ...], ...]
    cancel: tuple[int, ...]
    release: tuple[int, ...]
    orphans: tuple[int, ...]
    step: int
    gen: int
    decision_count: int
    step_index: int
    stop_reason: str | None
    finish_reason: str | None

    @property
    def advances(self) -> bool:
        """Return whether this publication advances the step."""
        return self.kind is _PublicationKind.ADVANCE


class _CombinedRequestView:
    """The request fields the combined-update helper reads."""

    __slots__ = ("candidate_ids", "metadata", "request_id")

    def __init__(self, request: _Request) -> None:
        self.request_id = np.int64(request.request_id)
        self.candidate_ids = np.asarray(request.candidate_ids, dtype=np.int64)
        metadata = dict(request.metadata)
        if "fidelity" not in metadata and request.fidelity is not None:
            metadata["fidelity"] = request.fidelity
        self.metadata = metadata


class _CombinedPlanView:
    """The plan fields the combined-update helper reads."""

    __slots__ = ("requests",)

    def __init__(self, requests: tuple[_CombinedRequestView, ...]) -> None:
        self.requests = requests


def _ticket_plan_view(entry: _Plan) -> _CombinedPlanView:
    """Return the combined-update view of a plan's issued requests."""
    return _CombinedPlanView(
        tuple(
            _CombinedRequestView(request)
            for ticket in entry.tickets
            for request in ticket.requests
        )
    )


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


def _suspended_record(record: _Request) -> bool:
    """Return whether a suspended ticket holds a record that is not final."""
    ticket = record.ticket
    if ticket is None or ticket.state is not _TicketState.SUSPENDED:
        return False
    if record.state is _RequestState.WAITING:
        return True
    return (
        record.state is _RequestState.SETTLED_OPEN
        and record.pending_retry_rows is not None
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


def _arrival_rows(
    arrival: _Arrival,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the valid rows one arrival establishes, in its own order."""
    valid = np.flatnonzero(np.asarray(arrival.valid, dtype=bool))
    return (
        np.asarray(arrival.candidate_ids[valid], dtype=np.int64),
        np.asarray(arrival.f, dtype=np.float64)[valid],
        np.asarray(arrival.g, dtype=np.float64)[valid],
        np.asarray(arrival.cv, dtype=np.float64)[valid],
    )


class _ReleasedRows(NamedTuple):
    """The valid rows of one released arrival or folded replicate record."""

    candidate_ids: np.ndarray
    f: np.ndarray
    g: np.ndarray
    cv: np.ndarray
    request_id: int


def _promotion_rows(
    entry: _Plan, prefix: list[_Arrival]
) -> tuple[np.ndarray, Any, Any, Any] | None:
    """Return a promotion plan's combined rows once both parts arrived."""
    if not prefix or not any(len(record.candidate_ids) for record in entry.records):
        return None
    updates: dict[int, list[EvaluationUpdate]] = {}
    for arrival in prefix:
        updates.setdefault(int(arrival.request_id), []).append(_arrival_update(arrival))
    combined = _combine_plan_updates(
        cast("Any", _ticket_plan_view(entry)),
        updates,
        _arrival_update(prefix[-1]),
    )
    if combined.result is None or not len(combined.candidate_ids):
        return None
    return (
        np.asarray(combined.candidate_ids, dtype=np.int64),
        combined.result.f,
        combined.result.g,
        combined.result.cv,
    )


def _first_request_id(entry: _Plan, arrivals: list[_Arrival]) -> int:
    """Return the request ID of the first request of a released record."""
    ticket = entry.ticket
    if ticket is None or not ticket.requests:
        return int(arrivals[-1].request_id)
    return int(ticket.requests[0].request_id)


def _plan_rows(
    entry: _Plan,
    arrivals: list[_Arrival],
    *,
    final_status: EvaluationStatus | None = None,
) -> list[_ReleasedRows]:
    """Return the row sets one plan's arrivals establish."""
    if entry.promotion:
        rows = _promotion_rows(entry, arrivals)
        if rows is None:
            return []
        return [_ReleasedRows(*rows, _first_request_id(entry, arrivals))]
    if entry.replicate:
        rows = (
            _replicate_rows(entry, arrivals)
            if final_status is None
            else _replicate_rows(entry, arrivals, final_status=final_status)
        )
        if rows is None:
            return []
        return [_ReleasedRows(*rows, _first_request_id(entry, arrivals))]
    result: list[_ReleasedRows] = []
    for arrival in arrivals:
        rows = _arrival_rows(arrival)
        if len(rows[0]):
            result.append(_ReleasedRows(*rows, int(arrival.request_id)))
    return result


def _replicate_rows(
    entry: _Plan,
    arrivals: list[_Arrival],
    *,
    final_status: EvaluationStatus | None = None,
) -> tuple[np.ndarray, Any, Any, Any] | None:
    """Return the folded rows of a replicate record, or ``None`` when absent.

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
    folded = _aggregate_repeated_updates(_plan_view(ticket), updates, final)
    if folded.result is None or not len(folded.candidate_ids):
        return None
    return (
        np.asarray(folded.candidate_ids, dtype=np.int64),
        np.asarray(folded.result.f, dtype=np.float64),
        np.asarray(folded.result.g, dtype=np.float64),
        np.asarray(folded.result.cv, dtype=np.float64),
    )


def _apply_true_rows(owner: Any, rows: tuple[Any, ...]) -> None:
    """Write one established row set into the matching rows of *owner*."""
    ids = np.asarray(rows[0], dtype=np.int64)
    result = EvaluationResult(
        np.asarray(rows[1], dtype=np.float64),
        np.asarray(rows[2], dtype=np.float64),
        np.asarray(rows[3], dtype=np.float64),
        candidate_ids=np.array(ids, dtype=np.int64),
    )
    apply_true_rows(owner, ids, result)


def _write_true_rows(
    owner: Any,
    archive: Archive,
    pareto_archive: ParetoArchive,
    rows: tuple[Any, ...],
) -> None:
    """Write true values into the owner rows and append them to the archives."""
    ids = np.asarray(rows[0], dtype=np.int64)
    _apply_true_rows(owner, rows)
    append_archive_rows(archive, pareto_archive, owner, rows_for(owner, ids))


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


def _request_payload(arrival: _Arrival) -> tuple[Any, ...]:
    """Return the request event fields of one final arrival."""
    block = borrow_array(np.asarray(arrival.block_ids, dtype=np.int64))
    return (np.int64(arrival.request_id), block, len(block), arrival.block_status)


def _plan_payload(
    entry: _Plan, final: list[_Arrival], offspring: Any
) -> tuple[Any, ...]:
    """Return the plan event fields of one plan delivered final.

    The offspring are the proposal's candidates carrying the values the plan's
    arrivals established.
    """
    ticket = entry.ticket
    assert ticket is not None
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
    """Return the combined terminal status of one plan's final arrivals."""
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


def _fresh_namespace() -> str:
    """Return the external-ID namespace of a fresh run."""
    return f"run-{uuid.uuid4().hex}"
