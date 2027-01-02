"""Two-stage publication: work before the commit and effects inside it."""

from __future__ import annotations

import contextlib
import signal
import sys
from datetime import date
from typing import Any

import numpy as np
import pytest
from _support.collection_helpers import collection_rows
from _support.driven_runtimes import scripted_runtime
from _support.evaluation_plans import (
    grouped_plan,
    replicated_request_plan,
    two_request_plan,
)
from _support.ledger_evaluators import LedgerScriptedEvaluator as LedgerEvaluator
from _support.ledger_evaluators import RepeatingEvaluator, SilentEvaluator
from _support.ledger_helpers import (
    CandidateRows,
    RefusingCandidateIdsEvaluator,
    checked_ledger,
    failed_update,
    ledger_owner,
)
from _support.narrowing import event_context, plan_ticket, require, root_strategy
from _support.runtime_control import fail_step, run_steps, settle_runtime
from _support.scripted_evaluators import RefusingEvaluator, ScriptedEvaluator
from _support.strategy_nodes import ScriptedStrategy

import saealib.execution._step_execution as driver_module
from saealib.callback import (
    GenerationEndEvent,
    PostEvaluationEvent,
    PostEvaluationRequestEvent,
    RunEndEvent,
    RunStartEvent,
)
from saealib.evaluation_planner import EvaluationPlan, PlannedEvaluation
from saealib.evaluator import (
    EvaluationErrorInfo,
    EvaluationStatus,
)
from saealib.exceptions import EvaluationError, EvaluationFatalError
from saealib.execution._step_execution import _Plan, _Publication, _Runtime
from saealib.execution._true_evaluations import (
    _ClosingReason,
    _EvaluationLedger,
    _PlanTicket,
    _RequestState,
    _RetryFailure,
    _TicketState,
)
from saealib.execution.step_status import StepStatus


class DistinctPlans(ScriptedStrategy):
    """Shrink the proposal of each attempt so every attempt is a new plan."""

    def _candidates(self, population: Any, attempt: int) -> Any:
        offspring = super()._candidates(population, attempt)
        x = np.asarray(offspring.get_array("x")[: len(offspring)])
        offspring.update_array("x", x / float(attempt + 1))
        return offspring


class RepeatingPlan(ScriptedStrategy):
    """Propose the first attempt's plan again on the third attempt."""

    def _candidates(self, population: Any, attempt: int) -> Any:
        offspring = super()._candidates(population, attempt)
        if attempt == 2:
            x = np.asarray(offspring.get_array("x")[: len(offspring)])
            offspring.update_array("x", x * 0.5)
        return offspring


class PlanAThenB(ScriptedStrategy):
    """Propose one plan, a different plan, then a third different plan."""

    def _candidates(self, population: Any, attempt: int) -> Any:
        offspring = super()._candidates(population, attempt)
        x = np.asarray(offspring.get_array("x")[: len(offspring)])
        offspring.update_array("x", x / float(attempt + 1))
        return offspring


def _empty_plan(strategy: ScriptedStrategy, offspring: Any) -> EvaluationPlan:
    return EvaluationPlan()


def _count_calls(runtime: _Runtime) -> dict[str, int]:
    """Count the ledger calls a publication makes that cannot be undone."""
    counts = {"cancel": 0, "release_ticket": 0, "publish": 0}
    for name in counts:
        original = getattr(runtime.ledger, name)

        def counted(*args, _original=original, _name=name, **kwargs):
            counts[_name] += 1
            return _original(*args, **kwargs)

        setattr(runtime.ledger, name, counted)
    return counts


def _stage_error() -> RuntimeError:
    return RuntimeError("the first stage failed")


def _raise_stage(*args: Any, **kwargs: Any) -> Any:
    raise _stage_error()


def _prepare_failure(runtime: _Runtime, name: str, failure: str) -> None:
    """Fail one first-stage operation of the named preparation."""
    optimization = runtime.optimization
    original = getattr(optimization, name)

    def failing(*args: Any, **kwargs: Any) -> Any:
        restores: list[tuple[Any, str, Any]] = []
        if failure == "take":
            restores.append((optimization, "_take_pending", optimization._take_pending))
            optimization._take_pending = _raise_stage
        elif failure == "keep":
            restores.append(
                (optimization, "_keep_released_rows", optimization._keep_released_rows)
            )
            optimization._keep_released_rows = _raise_stage
        elif failure == "payload":
            target = (
                "_publication_payloads"
                if name == "_prepare_publish"
                else "_refill_payloads"
            )
            restores.append((optimization, target, getattr(optimization, target)))
            setattr(optimization, target, _raise_stage)
        elif failure == "observation":
            restores.append(
                (driver_module, "OptimizationState", driver_module.OptimizationState)
            )
            setattr(driver_module, "OptimizationState", _raise_stage)
        elif failure == "close":
            restores.append((runtime, "_check_close", runtime._check_close))
            runtime._check_close = _raise_stage
        else:
            raise AssertionError(failure)
        try:
            return original(*args, **kwargs)
        finally:
            for owner, attribute, value in restores:
                setattr(owner, attribute, value)

    setattr(optimization, name, failing)


def _node(runtime: _Runtime) -> ScriptedStrategy:
    strategy = root_strategy(runtime, ScriptedStrategy)
    assert isinstance(strategy, ScriptedStrategy)
    return strategy


def _closing_node(node: ScriptedStrategy) -> ScriptedStrategy:
    """Make the next proposal empty, so the run publishes a closing step."""
    object.__setattr__(node, "n", 0)
    object.__setattr__(node, "plan_factory", _empty_plan)
    return node


def _publish_closing_runtime() -> _Runtime:
    runtime = scripted_runtime(ScriptedStrategy(n=2, completion="partial_allowed"))
    assert runtime.step() is StepStatus.ADVANCED
    _closing_node(_node(runtime))
    return runtime


def _refill_node() -> ScriptedStrategy:
    node = ScriptedStrategy(n=2)
    node.supports_async_refill = True
    return node


def _first_stage_entry(name: str) -> tuple[_Runtime, str, dict[str, int]]:
    """Return a runtime positioned to reach one publication entry point."""
    if name == "advance":
        runtime = scripted_runtime(ScriptedStrategy(n=2))
    elif name == "empty":
        runtime = scripted_runtime(ScriptedStrategy(n=0, plan_factory=_empty_plan))
    elif name == "refill-advance":
        runtime = scripted_runtime(_refill_node(), max_pending=2)
        assert runtime.step() is StepStatus.ADVANCED
    elif name == "refill-release":
        runtime = scripted_runtime(_refill_node(), max_pending=2)
        assert runtime.step() is StepStatus.ADVANCED
        _closing_node(_node(runtime))
    elif name == "refill-wait":
        evaluator = ScriptedEvaluator()
        runtime = scripted_runtime(_refill_node(), evaluator, max_pending=2)
        assert runtime.step() is StepStatus.ADVANCED
        evaluator.delays[2] = 20
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        _closing_node(_node(runtime))
        evaluator.delays[2] = 0
        evaluator.delays[3] = 20
    elif name == "refill-close":
        evaluator = ScriptedEvaluator()
        runtime = scripted_runtime(_refill_node(), evaluator, max_pending=2)
        assert runtime.step() is StepStatus.ADVANCED
        evaluator.delays[2] = 20
        assert runtime.step() is StepStatus.ADVANCED
        _closing_node(_node(runtime))
    else:
        raise AssertionError(name)
    counts = _count_calls(runtime)
    prepare = "_prepare_publish" if name in {"advance", "empty"} else "_prepare_refill"
    return runtime, prepare, counts


@pytest.mark.parametrize(
    "entry",
    [
        "advance",
        "empty",
        "refill-advance",
        "refill-release",
        "refill-wait",
        "refill-close",
    ],
)
@pytest.mark.parametrize("failure", ["take", "payload", "observation", "close"])
def test_a_first_stage_failure_makes_no_irreversible_call(
    entry: str, failure: str
) -> None:
    runtime, prepare, counts = _first_stage_entry(entry)
    _prepare_failure(runtime, prepare, failure)
    try:
        with pytest.raises(RuntimeError, match="first stage failed"):
            runtime.step()
        assert counts == {"cancel": 0, "release_ticket": 0, "publish": 0}
        if entry in {"advance", "empty"}:
            assert runtime.optimization.step_index == 0
    finally:
        runtime.close()


def test_a_budget_publication_failure_before_keeping_rows_calls_nothing() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2), failed_trial_results="budget")
    counts = _count_calls(runtime)
    original = runtime.optimization._keep_released_rows
    runtime.optimization._keep_released_rows = _raise_stage
    try:
        with pytest.raises(RuntimeError, match="first stage failed"):
            runtime.step()
        assert counts == {"cancel": 0, "release_ticket": 0, "publish": 0}
        assert runtime.optimization.step_index == 0
    finally:
        runtime.optimization._keep_released_rows = original
        runtime.close()


def test_a_trial_suspends_the_unadopted_tickets_instead_of_closing_them() -> None:
    evaluator = ScriptedEvaluator()
    node = DistinctPlans(n=2)
    error = RuntimeError("the node refused")
    node.fail_apply_on[1] = error
    node.fail_apply_on[2] = error
    runtime = scripted_runtime(node, evaluator, failed_trial_results="budget")
    counts = _count_calls(runtime)
    try:
        with pytest.raises(RuntimeError):
            runtime.step()
        old = runtime.optimization.plans[0]
        assert old.ticket is not None and old.ticket.state is not _TicketState.SUSPENDED
        with pytest.raises(RuntimeError):
            runtime.step()
        assert counts["cancel"] == 0
        assert counts["release_ticket"] == 0
        assert old.ticket.state is _TicketState.SUSPENDED
        assert old.ticket.closed is False
        assert old.orphan is False
        node.fail_apply_on.clear()
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert old.ticket.closed is True
    finally:
        runtime.close()


def test_a_suspended_retry_is_not_submitted_by_a_later_plan() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("partial", 1), ("silent", 0), ("silent", 0), ("fail", 0)]
    node = DistinctPlans(n=2, completion="partial_allowed")
    error = RuntimeError("the node refused")
    node.fail_apply_on[1] = error
    node.fail_apply_on[2] = error
    runtime = scripted_runtime(
        node, evaluator, retry_limit=1, failed_trial_results="budget"
    )
    try:
        with pytest.raises(RuntimeError):
            runtime.step()
        evaluator.delays[1] = 2
        fail_step(runtime, error)
        old = runtime.optimization.plans[0]
        assert old.ticket is not None and old.ticket.state is _TicketState.SUSPENDED
        record = old.ticket.requests[0]
        assert record.closing_reason is None
        assert record.state.name == "WAITING"
        assert record.retry_failure is not None
        submitted = len(evaluator.submitted)
        request_id = int(record.request_id)
        node.fail_apply_on.clear()
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert not [
            request
            for request in evaluator.submitted[submitted:]
            if int(request.request_id) == request_id
        ]
        assert record.closing_reason is not None
        assert record.arrivals[-1].status[0] is EvaluationStatus.FAILED
    finally:
        runtime.close()


def test_a_later_plan_adopts_a_suspended_retry_and_submits_only_its_rest() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("partial", 1), ("silent", 0), ("silent", 0), ("fail", 0)]
    node = RepeatingPlan(n=2, completion="partial_allowed")
    error = RuntimeError("the node refused")
    node.fail_apply_on[1] = error
    node.fail_apply_on[2] = error
    runtime = scripted_runtime(
        node, evaluator, retry_limit=1, failed_trial_results="budget"
    )
    try:
        with pytest.raises(RuntimeError):
            runtime.step()
        evaluator.delays[1] = 2
        fail_step(runtime, error)
        old = runtime.optimization.plans[0]
        assert old.ticket is not None and old.ticket.state is _TicketState.SUSPENDED
        request_id = int(old.ticket.requests[0].request_id)
        submitted = len(evaluator.submitted)
        charged = runtime.ledger.charged
        node.fail_apply_on.clear()
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        retried = [
            request
            for request in evaluator.submitted[submitted:]
            if int(request.request_id) == request_id
        ]
        assert retried
        assert len(retried[-1].candidate_ids) == 1
        assert runtime.ledger.charged == charged + 1
    finally:
        runtime.close()


def test_a_suspended_failed_record_closes_last() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [
        ("partial", 1),
        ("silent", 0),
        ("silent", 0),
        ("fail", 0),
    ]
    node = DistinctPlans(n=2, completion="partial_allowed")
    error = RuntimeError("the node refused")
    node.fail_apply_on[1] = error
    node.fail_apply_on[2] = error
    runtime = scripted_runtime(
        node, evaluator, retry_limit=1, failed_trial_results="budget"
    )
    seen: list[PostEvaluationRequestEvent] = []
    runtime.callbacks.register(PostEvaluationRequestEvent, seen.append)
    try:
        with pytest.raises(RuntimeError):
            runtime.step()
        evaluator.delays[1] = 2
        fail_step(runtime, error)
        failed = runtime.ledger._records[0]
        seen.clear()
        node.fail_apply_on.clear()
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        arrival = failed.arrivals[-1]
        closing = [event for event in seen if event.status is EvaluationStatus.FAILED]
        assert closing
        assert int(require(closing[-1].request_id)) == int(failed.request_id)
        assert closing[-1].size == len(failed.result_rows)
        assert seen[-1].request_id == failed.request_id
        assert arrival.status[0] is EvaluationStatus.FAILED
        assert arrival.rows_charged is True
    finally:
        runtime.close()


class FailsFailureAck(RefusingEvaluator):
    """Fail the acknowledgement of a terminal failure once."""

    def __init__(self) -> None:
        super().__init__()
        self.failed_request: int | None = None
        self.acked_failures: set[int] = set()

    def collect(self, handle: Any, *, wait: bool = True) -> Any:
        if int(handle.request_id) in self.acked_failures:
            return []
        updates = super().collect(handle, wait=wait)
        if any(update.status is EvaluationStatus.FAILED for update in updates):
            self.failed_request = int(handle.request_id)
        return updates

    def acknowledge(self, handle: Any, sequence: int) -> None:
        request_id = int(handle.request_id)
        if self.failed_request == request_id:
            self.failed_request = None
            self.acked_failures.add(request_id)
            raise RuntimeError("the acknowledgement failed")
        super().acknowledge(handle, sequence)


def test_a_suspended_settled_retry_closes_when_the_evaluator_refuses() -> None:
    evaluator = FailsFailureAck()
    evaluator.script[1] = [
        ("partial", 1),
        ("silent", 0),
        ("silent", 0),
        ("fail", 0),
    ]
    node = DistinctPlans(n=2, completion="partial_allowed")
    error = RuntimeError("the node refused")
    node.fail_apply_on[1] = error
    node.fail_apply_on[2] = error
    runtime = scripted_runtime(
        node, evaluator, retry_limit=1, failed_trial_results="budget"
    )
    try:
        with pytest.raises(RuntimeError):
            runtime.step()
        evaluator.delays[1] = 2
        seen: list[BaseException] = []
        for _ in range(12):
            try:
                runtime.step()
            except BaseException as raised:
                seen.append(raised)
            if any(str(item) == "the node refused" for item in seen):
                break
        record = runtime.ledger._records[0]
        assert record.state.name == "SETTLED_OPEN"
        assert not record.final_produced
        node.fail_apply_on.clear()
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert record.closing_reason is not None
        assert record.arrivals[-1].status[0] is EvaluationStatus.FAILED
        assert runtime.ledger.outstanding() == 0
        assert evaluator.cancelled == []
    finally:
        runtime.close()


def test_a_released_retry_is_cancelled_at_the_evaluator() -> None:
    class CancellingEvaluator(FailsFailureAck):
        def cancel(self, handle: Any) -> bool:
            return ScriptedEvaluator.cancel(self, handle)

    evaluator = CancellingEvaluator()
    evaluator.script[1] = [
        ("partial", 1),
        ("silent", 0),
        ("silent", 0),
        ("fail", 0),
    ]
    node = DistinctPlans(n=2, completion="partial_allowed")
    error = RuntimeError("the node refused")
    node.fail_apply_on[1] = error
    node.fail_apply_on[2] = error
    runtime = scripted_runtime(
        node, evaluator, retry_limit=1, failed_trial_results="budget"
    )
    try:
        with pytest.raises(RuntimeError):
            runtime.step()
        evaluator.delays[1] = 2
        for _ in range(12):
            try:
                runtime.step()
            except RuntimeError as raised:
                if raised is error:
                    break
        assert runtime.ledger._records[0].state.name == "SETTLED_OPEN"
        node.fail_apply_on.clear()
        assert evaluator.cancelled == []
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert evaluator.cancelled == [1]
        assert runtime.ledger.outstanding() == 0
    finally:
        runtime.close()


def test_closing_cancels_a_suspended_failed_record_with_its_attempt_values() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("complete", 0)]
    evaluator.script[2] = [("partial", 1), ("silent", 0), ("silent", 0), ("fail", 0)]
    node = DistinctPlans(n=2, completion="partial_allowed")
    error = RuntimeError("the node refused")
    runtime = scripted_runtime(
        node, evaluator, retry_limit=1, failed_trial_results="budget"
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        node.fail_apply_on[len(node.applied) + 1] = error
        node.fail_apply_on[len(node.applied) + 2] = error
        with pytest.raises(RuntimeError):
            runtime.step()
        evaluator.delays[2] = 2
        fail_step(runtime, error)
        first_entry = runtime.optimization.plans[0]
        assert first_entry.ticket is not None
        record = first_entry.ticket.requests[0]
        assert record.closing_reason is None
        assert record.ticket.state is _TicketState.SUSPENDED
        node.pending.n = 0
        node.pending.plan_factory = _empty_plan
        node.fail_apply_on.clear()
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "empty_proposal"
        assert runtime.optimization.step_index == 2
        assert record.closing_reason is not None
        assert record.ticket.state is _TicketState.CANCELLED
        assert record.arrivals[-1].status[0] is EvaluationStatus.FAILED
        assert runtime.optimization.orphan_ids(1)
    finally:
        runtime.close()


def test_a_suspended_replicate_record_projects_a_status_without_rows() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    try:
        ticket = plan_ticket([(1, [1])])
        ticket.state = _TicketState.SUSPENDED
        record = ticket.requests[0]
        record.state = _RequestState.SETTLED_OPEN
        entry = _Plan(
            key=0,
            step=0,
            candidates=None,
            predictions=None,
            plan_state=None,
            chunks=None,
            plan=EvaluationPlan(),
            ticket=ticket,
        )
        assert (
            runtime.optimization._projected_final_status(entry)
            is EvaluationStatus.CANCELLED
        )
        record.retry_failure = _RetryFailure(
            attempt=0,
            status=EvaluationStatus.FAILED,
            error=None,
        )
        assert (
            runtime.optimization._projected_final_status(entry)
            is EvaluationStatus.FAILED
        )
        record.state = _RequestState.WAITING
        assert (
            runtime.optimization._projected_final_status(entry)
            is EvaluationStatus.FAILED
        )
        ticket.state = _TicketState.OPEN
        assert runtime.optimization._projected_final_status(entry) is None
    finally:
        runtime.close()


def test_a_suspended_record_at_the_head_does_not_block_later_records() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[2] = [("silent", 0)] * 20
    node = DistinctPlans(n=2, plan_factory=two_request_plan)
    runtime = scripted_runtime(
        node, evaluator, max_pending=1, retry_limit=1, failed_trial_results="budget"
    )
    real_receive = runtime.optimization._receive

    def failing_receive(trial: Any) -> bool:
        arrivals = runtime.optimization._next_arrivals()
        brought = real_receive(trial)
        if any(arrival.final for arrival in arrivals):
            raise RuntimeError("the collection failed")
        return brought

    try:
        runtime.optimization._receive = failing_receive
        with pytest.raises(RuntimeError, match="collection failed"):
            runtime.step()
        runtime.optimization._receive = real_receive
        entry = runtime.optimization.plans[0]
        assert entry.ticket is not None
        waiting = entry.ticket.requests[1]
        waiting.state = _RequestState.WAITING
        if waiting in runtime.ledger._live:
            runtime.ledger._live.remove(waiting)
        if waiting not in runtime.ledger._waiting:
            runtime.ledger._waiting.append(waiting)
        for ticket in entry.tickets:
            runtime.ledger.suspend_ticket(ticket)
        runtime.ledger.max_pending = 3
        node.fail_apply_on[1] = RuntimeError("the node refused")
        submitted = len(evaluator.submitted)
        releases = 0
        original_release = runtime.ledger.release_ticket

        def counting_release(ticket: Any) -> None:
            nonlocal releases
            releases += 1
            return original_release(ticket)

        runtime.ledger.release_ticket = counting_release
        with pytest.raises(RuntimeError, match="node refused"):
            settle_runtime(runtime)
        runtime.ledger.release_ticket = original_release
        assert releases == 0
        later = [
            request
            for request in evaluator.submitted[submitted:]
            if int(request.request_id) != int(waiting.request_id)
        ]
        assert later
        assert waiting.state.name == "WAITING"
    finally:
        runtime.optimization._receive = real_receive
        runtime.close()


def _failed_attempts(node: ScriptedStrategy, runtime: _Runtime, count: int) -> None:
    error = RuntimeError("the node refused")
    for index in range(1, count + 1):
        node.fail_apply_on[index] = error
        with pytest.raises(RuntimeError):
            settle_runtime(runtime)


def _signal_inside(runtime: _Runtime, attribute: str, *, times: int = 1) -> None:
    original_commit = runtime.optimization._commit_publication

    def commit(publication: _Publication) -> list[_Publication]:
        if hasattr(runtime.ledger, attribute):
            target = runtime.ledger
        elif hasattr(runtime.optimization, attribute):
            target = runtime.optimization
        else:
            target = runtime
        original = getattr(target, attribute)
        fired: list[int] = []

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if not fired:
                fired.append(1)
                for _ in range(times):
                    signal.raise_signal(signal.SIGINT)
            return original(*args, **kwargs)

        setattr(target, attribute, wrapper)
        try:
            return original_commit(publication)
        finally:
            setattr(target, attribute, original)

    runtime.optimization._commit_publication = commit


@pytest.mark.parametrize(
    "position", ["release", "publish", "deliver", "swap", "finish"]
)
def test_a_sigint_at_each_commit_stage_finishes_the_publication(
    position: str,
) -> None:
    evaluator = ScriptedEvaluator()
    if position in {"release", "deliver"}:
        node = DistinctPlans(n=2, completion="partial_allowed")
        node.fail_apply_on[1] = RuntimeError("the node refused")
        node.fail_apply_on[2] = RuntimeError("the node refused")
        evaluator.script[1] = [
            ("partial", 1),
            ("silent", 0),
            ("silent", 0),
            ("fail", 0),
        ]
        runtime = scripted_runtime(
            node, evaluator, retry_limit=1, failed_trial_results="budget"
        )
        with pytest.raises(RuntimeError):
            runtime.step()
        evaluator.delays[1] = 2
        fail_step(runtime, node.fail_apply_on[2])
        node.fail_apply_on.clear()
    elif position == "finish":
        runtime = _publish_closing_runtime()
    else:
        runtime = scripted_runtime(ScriptedStrategy(n=2))
    events: list[Any] = []
    for event_type in (
        PostEvaluationRequestEvent,
        PostEvaluationEvent,
        GenerationEndEvent,
    ):
        runtime.callbacks.register(event_type, events.append)
    before = runtime.optimization.step_index
    attribute = {
        "cancel": "cancel",
        "release": "release_ticket",
        "publish": "publish",
        "deliver": "deliver_pending",
        "swap": "_swap_published",
        "finish": "_mark_finished",
    }[position]
    _signal_inside(runtime, attribute)
    try:
        with pytest.raises(KeyboardInterrupt):
            status = runtime.step()
            while status is StepStatus.WAITING:
                status = runtime.step()
        assert runtime.fatal is False
        assert runtime.optimization.step_index == before + 1
        assert runtime.optimization.open_step is None
        assert all(
            isinstance(event, PostEvaluationRequestEvent) and event.ctx.step == 0
            for event in events
            if not isinstance(event, GenerationEndEvent)
        )
        if position == "finish":
            finale = [
                event for event in events if isinstance(event, GenerationEndEvent)
            ]
            assert len(finale) == 1
            assert finale[0].ctx.step == before
            assert finale[0].ctx.finish_reason == "empty_proposal"
        else:
            assert not any(
                isinstance(event, (PostEvaluationEvent, GenerationEndEvent))
                for event in events
            )
        assert runtime.ledger._published_mark >= before
        if position == "finish":
            assert runtime.optimization.finished is True
    finally:
        runtime.close()


def test_a_sigint_while_a_closing_run_cancels_its_plan_finishes_it() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("complete", 0)]
    evaluator.script[2] = [
        ("partial", 1),
        ("silent", 0),
        ("silent", 0),
        ("fail", 0),
    ]
    node = DistinctPlans(n=2, completion="partial_allowed")
    error = RuntimeError("the node refused")
    runtime = scripted_runtime(
        node, evaluator, retry_limit=1, failed_trial_results="budget"
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        node.fail_apply_on[len(node.applied) + 1] = error
        node.fail_apply_on[len(node.applied) + 2] = error
        with pytest.raises(RuntimeError):
            runtime.step()
        evaluator.delays[2] = 2
        fail_step(runtime, error)
        record = runtime.optimization.plans[0].ticket.requests[0]
        node.pending.n = 0
        node.pending.plan_factory = _empty_plan
        node.fail_apply_on.clear()
        _signal_inside(runtime, "cancel")
        with pytest.raises(KeyboardInterrupt):
            runtime.step()
        assert runtime.fatal is False
        assert runtime.optimization.finished is True
        assert runtime.optimization.finish_reason == "empty_proposal"
        assert runtime.optimization.step_index == 2
        assert record.ticket.state is _TicketState.CANCELLED
    finally:
        runtime.close()


def test_a_sigint_inside_a_handler_keeps_its_arrival_before_the_handler_failure() -> (
    None
):
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    saved = signal.getsignal(signal.SIGINT)
    failure = RuntimeError("handler failed")
    seen: list[str] = []
    fired: list[bool] = []

    def handler(event: PostEvaluationEvent) -> None:
        if not fired:
            fired.append(True)
            signal.raise_signal(signal.SIGINT)
            raise failure

    runtime.callbacks.register(PostEvaluationEvent, handler)
    runtime.callbacks.register(
        PostEvaluationRequestEvent, lambda event: seen.append("request")
    )
    runtime.callbacks.register(GenerationEndEvent, lambda event: seen.append("end"))
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(KeyboardInterrupt) as info:
            runtime.step()
        assert seen[-1] == "end"
        assert "request" in seen
        assert "handler failed" in " ".join(getattr(info.value, "__notes__", ()))
        assert runtime.optimization.step_index == 2
        assert signal.getsignal(signal.SIGINT) is saved
        assert not runtime.fatal
    finally:
        signal.signal(signal.SIGINT, saved)
        runtime.close()


def test_a_sigint_between_publication_events_joins_the_failure_order() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    saved = signal.getsignal(signal.SIGINT)
    first = ValueError("plan observer")
    later = LookupError("request observer")
    seen: list[str] = []

    def fail_plan(event: PostEvaluationEvent) -> None:
        seen.append("plan")
        raise first

    assert runtime.step() is StepStatus.ADVANCED
    state = {"raised": False}

    def fail_request(event: PostEvaluationRequestEvent) -> None:
        seen.append("request")
        if not state["raised"]:
            state["raised"] = True
            raise later

    runtime.callbacks.register(PostEvaluationEvent, fail_plan)
    runtime.callbacks.register(PostEvaluationRequestEvent, fail_request)
    runtime.callbacks.register(GenerationEndEvent, lambda event: seen.append("end"))
    code = _Runtime._deliver_after_publication.__code__
    saved_trace = sys.gettrace()

    def trace(frame: Any, event: str, arg: Any) -> Any:
        if (
            event == "line"
            and frame.f_code is code
            and "plan" in seen
            and type(frame.f_locals.get("event")) is PostEvaluationRequestEvent
        ):
            sys.settrace(saved_trace)
            frame.f_trace = None
            signal.raise_signal(signal.SIGINT)
            return None
        return trace

    try:
        sys.settrace(trace)
        with pytest.raises(ValueError) as info:
            runtime.step()
    finally:
        sys.settrace(saved_trace)
        signal.signal(signal.SIGINT, saved)
        runtime.close()

    assert info.value is first
    notes = list(getattr(first, "__notes__", ()))
    assert len(notes) == 2
    assert "KeyboardInterrupt" in notes[0]
    assert "request observer" in notes[1]
    assert seen[0] == "plan"
    assert seen[-1] == "end"
    assert "request" in seen
    assert not runtime.fatal


def test_a_tail_sigint_after_the_last_event_without_handlers_is_raised() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    saved = signal.getsignal(signal.SIGINT)

    def events() -> Any:
        yield PostEvaluationRequestEvent(
            ctx=runtime.optimization.observation,
            request_id=np.int64(1),
            candidate_ids=np.array([0], dtype=np.int64),
            size=1,
            status=EvaluationStatus.COMPLETED,
        )
        signal.raise_signal(signal.SIGINT)

    try:
        with pytest.raises(KeyboardInterrupt), runtime._defer_sigint():
            runtime._deliver_after_publication(events())
        assert signal.getsignal(signal.SIGINT) is saved
        assert not runtime.fatal
    finally:
        signal.signal(signal.SIGINT, saved)
        runtime.close()


def test_a_second_sigint_during_delivery_bypasses_failure_collection() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    saved = signal.getsignal(signal.SIGINT)
    seen: list[str] = []
    assert runtime.step() is StepStatus.ADVANCED

    def interrupt_twice(event: PostEvaluationEvent) -> None:
        seen.append("first")
        signal.raise_signal(signal.SIGINT)
        signal.raise_signal(signal.SIGINT)
        seen.append("after")

    runtime.callbacks.register(PostEvaluationEvent, interrupt_twice)
    runtime.callbacks.register(GenerationEndEvent, lambda event: seen.append("end"))
    try:
        with pytest.raises(KeyboardInterrupt):
            runtime.step()
        assert seen == ["first"]
        assert signal.getsignal(signal.SIGINT) is saved
        assert not runtime.fatal
    finally:
        signal.signal(signal.SIGINT, saved)
        runtime.close()


def test_a_custom_sigint_handler_is_left_in_place_during_delivery() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    saved = signal.getsignal(signal.SIGINT)
    calls: list[int] = []
    seen: list[str] = []
    assert runtime.step() is StepStatus.ADVANCED

    def custom(signum: int, frame: Any) -> None:
        del signum, frame
        calls.append(1)
        raise KeyboardInterrupt

    def signal_once(event: PostEvaluationEvent) -> None:
        seen.append("first")
        signal.raise_signal(signal.SIGINT)

    signal.signal(signal.SIGINT, custom)
    runtime.callbacks.register(PostEvaluationEvent, signal_once)
    runtime.callbacks.register(GenerationEndEvent, lambda event: seen.append("end"))
    try:
        with pytest.raises(KeyboardInterrupt):
            runtime.step()
        assert calls == [1]
        assert seen == ["first", "end"]
        assert signal.getsignal(signal.SIGINT) is custom
        assert not runtime.fatal
    finally:
        signal.signal(signal.SIGINT, saved)
        runtime.close()


def test_a_stop_iteration_from_a_handler_is_raised_unchanged() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    first = StopIteration("exhausted")
    seen: list[str] = []
    assert runtime.step() is StepStatus.ADVANCED

    def handler(event: PostEvaluationEvent) -> None:
        raise first

    runtime.callbacks.register(PostEvaluationEvent, handler)
    runtime.callbacks.register(GenerationEndEvent, lambda event: seen.append("end"))
    try:
        with pytest.raises(StopIteration) as info:
            runtime.step()
        assert info.value is first
        assert seen == ["end"]
        assert not runtime.fatal
        assert runtime.optimization.step_index == 2
    finally:
        runtime.close()


def test_a_handler_that_installs_another_sigint_handler_keeps_it() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    saved = signal.getsignal(signal.SIGINT)
    calls: list[int] = []

    def custom(signum: int, frame: Any) -> None:
        del signum, frame
        calls.append(1)

    assert runtime.step() is StepStatus.ADVANCED

    def install_custom(event: PostEvaluationEvent) -> None:
        signal.signal(signal.SIGINT, custom)

    runtime.callbacks.register(PostEvaluationEvent, install_custom)
    runtime.callbacks.register(GenerationEndEvent, lambda event: calls.append(2))
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert signal.getsignal(signal.SIGINT) is custom
        signal.raise_signal(signal.SIGINT)
        assert calls == [2, 1]
    finally:
        signal.signal(signal.SIGINT, saved)
        runtime.close()


def test_a_second_sigint_stops_a_nested_delivery_immediately() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    child = scripted_runtime(ScriptedStrategy(n=2))
    saved = signal.getsignal(signal.SIGINT)
    seen: list[str] = []
    assert runtime.step() is StepStatus.ADVANCED

    def outer(event: PostEvaluationEvent) -> None:
        assert child.step() is StepStatus.ADVANCED

        def twice(inner_event: PostEvaluationEvent) -> None:
            signal.raise_signal(signal.SIGINT)
            seen.append("one")
            signal.raise_signal(signal.SIGINT)
            seen.append("after")

        child.callbacks.register(PostEvaluationEvent, twice)
        child.callbacks.register(
            GenerationEndEvent, lambda inner_event: seen.append("child-end")
        )
        child.step()

    runtime.callbacks.register(PostEvaluationEvent, outer)
    runtime.callbacks.register(GenerationEndEvent, lambda event: seen.append("end"))
    try:
        with pytest.raises(KeyboardInterrupt):
            runtime.step()
        assert seen == ["one"]
        assert signal.getsignal(signal.SIGINT) is saved
        assert not runtime.fatal
        assert not child.fatal
    finally:
        signal.signal(signal.SIGINT, saved)
        child.close()
        runtime.close()


def test_a_deferred_sigint_and_close_keep_interrupt_priority() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    saved = signal.getsignal(signal.SIGINT)
    log: list[str] = []
    assert runtime.step() is StepStatus.ADVANCED

    def signal_and_fail(event: PostEvaluationEvent) -> None:
        log.append("first")
        signal.raise_signal(signal.SIGINT)
        raise ValueError("first failure")

    def close_and_fail(event: PostEvaluationEvent) -> None:
        log.append("later")
        runtime.close()
        raise LookupError("later failure")

    runtime.callbacks.register(PostEvaluationEvent, signal_and_fail)
    runtime.callbacks.register(PostEvaluationEvent, close_and_fail)
    runtime.callbacks.register(GenerationEndEvent, lambda event: log.append("end"))
    try:
        with pytest.raises(KeyboardInterrupt) as info:
            runtime.step()
        assert info.value.__cause__ is None
        assert runtime.closed is True
        assert log == ["first", "later"]
        assert not runtime.fatal
    finally:
        signal.signal(signal.SIGINT, saved)
        runtime.close()


def test_a_sigint_during_a_standalone_finish_joins_its_failure_order() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2), hard_max_fe=0)
    saved = signal.getsignal(signal.SIGINT)
    failure = RuntimeError("run start failed")
    events: list[str] = []

    def fail_start(event: RunStartEvent) -> None:
        events.append("start")
        signal.raise_signal(signal.SIGINT)
        raise failure

    runtime.callbacks.register(RunStartEvent, fail_start)
    runtime.callbacks.register(RunEndEvent, lambda event: events.append("end"))
    try:
        with pytest.raises(KeyboardInterrupt) as info:
            runtime.step()
        assert events == ["start", "end"]
        assert "run start failed" in " ".join(getattr(info.value, "__notes__", ()))
        assert runtime.optimization.finished is True
        assert signal.getsignal(signal.SIGINT) is saved
        assert not runtime.fatal
    finally:
        signal.signal(signal.SIGINT, saved)
        runtime.close()


def test_a_deferred_sigint_delivers_publication_events_before_reraising() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    events: list[Any] = []
    runtime.callbacks.register(GenerationEndEvent, events.append)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        before = runtime.optimization.step_index
        _signal_inside(runtime, "_swap_published")
        with pytest.raises(KeyboardInterrupt):
            runtime.step()
        assert [event.ctx.step for event in events] == [before]
        assert runtime.optimization.step_index == before + 1
        assert runtime.optimization.open_step is None
        assert runtime.fatal is False
    finally:
        runtime.close()


def test_a_second_sigint_while_stopping_handles_makes_the_run_fatal() -> None:
    evaluator = ScriptedEvaluator()
    node = DistinctPlans(n=2)
    runtime = scripted_runtime(node, evaluator)
    _failed_attempts(node, runtime, 2)
    _closing_node(node)
    node.fail_apply_on.clear()
    _signal_inside(runtime, "release_ticket", times=2)
    try:
        with pytest.raises(KeyboardInterrupt):
            runtime.step()
        assert runtime.fatal is True
        runtime.close()
        assert runtime.closed
    finally:
        runtime.close()


def test_a_custom_handler_interrupt_makes_the_run_fatal() -> None:
    evaluator = ScriptedEvaluator()
    node = DistinctPlans(n=2)
    runtime = scripted_runtime(node, evaluator)
    _failed_attempts(node, runtime, 3)
    _closing_node(node)
    node.fail_apply_on.clear()
    saved = signal.getsignal(signal.SIGINT)
    attempts: list[int] = []

    def handler(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt

    def counting_cancel(ticket: _PlanTicket, *, walk: Any = None) -> None:
        del ticket, walk
        attempts.append(1)
        signal.raise_signal(signal.SIGINT)

    signal.signal(signal.SIGINT, handler)
    original = runtime.ledger.release_ticket
    runtime.ledger.release_ticket = counting_cancel
    try:
        with pytest.raises(KeyboardInterrupt):
            runtime.step()
        assert len(attempts) == 1
        assert runtime.fatal is True
        assert signal.getsignal(signal.SIGINT) is handler
    finally:
        runtime.ledger.release_ticket = original
        signal.signal(signal.SIGINT, saved)
        runtime.close()


def test_a_sigint_ignored_handler_is_left_in_place() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    saved = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        _signal_inside(runtime, "publish")
        assert runtime.step() is StepStatus.ADVANCED
        assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGINT, saved)
        runtime.close()


def test_a_base_exception_from_a_closing_call_makes_the_run_fatal() -> None:
    evaluator = ScriptedEvaluator()
    node = DistinctPlans(n=2)
    runtime = scripted_runtime(node, evaluator)
    _failed_attempts(node, runtime, 1)
    _closing_node(node)
    node.fail_apply_on.clear()
    events: list[Any] = []
    runtime.callbacks.register(PostEvaluationRequestEvent, events.append)
    original = runtime.ledger.release_ticket
    before = runtime.optimization.step_index

    def stop(ticket: _PlanTicket, *, walk: Any = None) -> None:
        del ticket, walk
        raise SystemExit("stop")

    runtime.ledger.release_ticket = stop
    try:
        with pytest.raises(SystemExit):
            runtime.step()
        assert runtime.fatal is True
        assert runtime.optimization.open_step is None
        assert runtime.optimization.step_index == before
        assert runtime.ledger._published_mark < before + 1
        assert events == []
    finally:
        runtime.ledger.release_ticket = original
        runtime.close()


def test_a_publication_takes_the_arrivals_its_closing_produced() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [
        ("partial", 1),
        ("silent", 0),
        ("silent", 0),
        ("fail", 0),
    ]
    node = DistinctPlans(n=2, completion="partial_allowed")
    node.fail_apply_on[1] = RuntimeError("the node refused")
    node.fail_apply_on[2] = RuntimeError("the node refused")
    runtime = scripted_runtime(
        node, evaluator, retry_limit=1, failed_trial_results="budget"
    )
    try:
        with pytest.raises(RuntimeError):
            runtime.step()
        evaluator.delays[1] = 2
        fail_step(runtime, node.fail_apply_on[2])
        node.fail_apply_on.clear()
        calls: list[int] = []
        original = runtime.ledger.deliver_pending

        def counting_deliver_pending() -> Any:
            calls.append(1)
            return original()

        runtime.ledger.deliver_pending = counting_deliver_pending
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert calls
        state = runtime.ledger.export_state()
        assert state["version"] == 5
        rebuilt = _EvaluationLedger.from_state(
            state, evaluator, {("", 0): runtime.optimization.problem}
        )
        assert rebuilt.charged == runtime.ledger.charged
    finally:
        runtime.close()


@pytest.mark.parametrize("failure", ["take", "payload", "observation", "close"])
def test_a_refill_delivery_failure_makes_no_irreversible_call(
    failure: str,
) -> None:
    runtime = scripted_runtime(_refill_node(), max_pending=2)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        step = runtime.optimization.step_index
        trial = runtime.optimization._begin(
            step, runtime.optimization._memory.get(step), None
        )
        counts = _count_calls(runtime)
        _prepare_failure(runtime, "_prepare_refill", failure)
        with pytest.raises(RuntimeError, match="first stage failed"):
            runtime.optimization._publish_refill(trial, advance=False)
        assert counts == {"cancel": 0, "release_ticket": 0, "publish": 0}
    finally:
        runtime.close()


@pytest.mark.parametrize("last", ["complete", "fail"])
def test_a_released_split_replicate_plan_keeps_its_finished_parts(
    last: str,
) -> None:
    evaluator = FailsFailureAck()
    node = DistinctPlans(n=4, plan_factory=replicated_request_plan)
    runtime = scripted_runtime(
        node, evaluator, max_pending=2, retry_limit=1, failed_trial_results="budget"
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert len(evaluator.submitted) == 4
        before = len(runtime.optimization.published.archive)
        if last != "complete":
            evaluator.script[8] = [(last, 0)]
        else:
            node.fail_apply_on[len(node.applied) + 1] = RuntimeError(
                "acknowledgement failed"
            )
        with pytest.raises(RuntimeError, match="acknowledgement failed"):
            runtime.step()
        parts = [item.candidate_ids.tolist() for item in evaluator.submitted[4:]]
        assert [len(part) for part in parts] == [2] * 4
        if last == "fail":
            runtime._undo_attempt()
            for ticket in runtime.optimization.plans[0].tickets:
                runtime.ledger.suspend_ticket(ticket)
        node.fail_apply_on.clear()
        _closing_node(_node(runtime))
        assert runtime.step() is StepStatus.FINISHED
        finished = [0, 2] if last == "complete" else [0]
        kept = [value for index in finished for value in parts[index]]
        mapping = runtime.optimization.orphan_ids(1)
        assert [key[1] for key in mapping] == kept
        assert [key[0] for key in mapping] == [
            5 + index for index in finished for _ in range(2)
        ]
        assert len(runtime.optimization.published.archive) == before + len(kept)
    finally:
        runtime.close()


@pytest.mark.parametrize("arrived", [True, False])
def test_a_released_part_with_a_replicate_under_way_keeps_no_rows(
    arrived: bool,
) -> None:
    evaluator = ScriptedEvaluator()
    node = DistinctPlans(n=4, plan_factory=replicated_request_plan)
    runtime = scripted_runtime(
        node, evaluator, max_pending=4, failed_trial_results="budget"
    )
    try:
        run_steps(runtime, 1)
        first, second, failing = (len(evaluator.submitted) + n for n in (1, 2, 3))
        evaluator.delays[second] = 0 if arrived else 50
        evaluator.script[failing] = [("fail", 0)]
        with pytest.raises(EvaluationError, match="scripted failure"):
            settle_runtime(runtime)
        rows = evaluator.submitted[first - 1].candidate_ids.tolist()
        _closing_node(_node(runtime))
        assert settle_runtime(runtime) is StepStatus.FINISHED
        kept = list(runtime.optimization.orphan_ids(1))
        assert kept == ([(first, row) for row in rows] if arrived else [])
        assert evaluator.cancelled == ([] if arrived else [second])
    finally:
        runtime.close()


@pytest.mark.parametrize("stored_failure", [True, False])
def test_a_suspended_replicate_orphan_keeps_no_kept_row(
    stored_failure: bool,
) -> None:
    evaluator = FailsFailureAck()
    evaluator.script[1] = [("complete", 0)]
    evaluator.script[2] = [("complete", 0)]
    node = DistinctPlans(n=2, plan_factory=replicated_request_plan)
    runtime = scripted_runtime(
        node, evaluator, retry_limit=1, failed_trial_results="budget"
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        evaluator.script[3] = [("complete", 0)]
        evaluator.script[4] = [("fail", 0)]
        archive_before = collection_rows(runtime.optimization.published.archive)
        population_before = collection_rows(runtime.optimization.published.population)
        with pytest.raises(RuntimeError, match="acknowledgement failed"):
            runtime.step()
        entry = runtime.optimization.plans[0]
        unfinished = next(
            record for record in entry.records if not record.final_produced
        )
        assert unfinished.state is _RequestState.SETTLED_OPEN
        if stored_failure:
            unfinished.retry_failure = _RetryFailure(
                attempt=int(unfinished.attempt),
                status=EvaluationStatus.FAILED,
                error=unfinished.arrivals[-1].error,
            )
        runtime._undo_attempt()
        for ticket in entry.tickets:
            runtime.ledger.suspend_ticket(ticket)
        _closing_node(_node(runtime))
        statuses: list[EvaluationStatus | None] = []
        kept: list[tuple[int, ...]] = []
        original_status = runtime.optimization._projected_final_status
        original_keep = runtime.optimization._keep_released_rows

        def project(entry: _Plan) -> EvaluationStatus | None:
            status = original_status(entry)
            statuses.append(status)
            return status

        def keep(trial: Any, keys: tuple[int, ...]) -> None:
            kept.append(keys)
            return original_keep(trial, keys)

        runtime.optimization._projected_final_status = project
        runtime.optimization._keep_released_rows = keep
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "empty_proposal"
        assert runtime.optimization.step_index == 2
        expected = (
            EvaluationStatus.FAILED if stored_failure else EvaluationStatus.CANCELLED
        )
        assert expected in statuses
        assert any(entry.key in keys for keys in kept)
        assert entry.ticket is not None
        assert entry.ticket.state is _TicketState.CANCELLED
        assert runtime.optimization.orphan_ids(1) == {}
        assert collection_rows(runtime.optimization.published.archive) == archive_before
        assert (
            collection_rows(runtime.optimization.published.population)
            == population_before
        )
    finally:
        runtime.close()


def test_a_second_interrupt_mid_bookkeeping_is_fatal_and_close_returns_handles() -> (
    None
):
    evaluator = ScriptedEvaluator()
    node = DistinctPlans(n=2)
    runtime = scripted_runtime(node, evaluator)
    _failed_attempts(node, runtime, 1)
    _closing_node(node)
    node.fail_apply_on.clear()
    cancel = runtime.ledger.release_ticket

    def interrupted(ticket: _PlanTicket, *, walk: Any = None) -> None:
        del ticket, walk
        raise KeyboardInterrupt

    runtime.ledger.release_ticket = interrupted
    try:
        with pytest.raises(KeyboardInterrupt):
            runtime.step()
        assert runtime.fatal is True
    finally:
        runtime.ledger.release_ticket = cancel
        runtime.close()
    assert runtime.closed


@pytest.mark.parametrize("twice", [False, True])
def test_a_sigint_right_after_the_handler_install_is_kept(
    twice: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    saved = signal.getsignal(signal.SIGINT)
    install = signal.signal
    fired: list[bool] = []

    def install_and_deliver(signum: int, handler: Any) -> Any:
        result = install(signum, handler)
        if (
            signum == signal.SIGINT
            and isinstance(
                getattr(handler, "__self__", None), driver_module._SigintDeferral
            )
            and not fired
        ):
            fired.append(True)
            signal.raise_signal(signal.SIGINT)
            if twice:
                signal.raise_signal(signal.SIGINT)
        return result

    monkeypatch.setattr(signal, "signal", install_and_deliver)
    try:
        with pytest.raises(KeyboardInterrupt):
            settle_runtime(runtime)
        assert runtime.fatal is False
        assert signal.getsignal(signal.SIGINT) is saved
    finally:
        signal.signal(signal.SIGINT, saved)
        runtime.close()


class AckFailsOnce(ScriptedEvaluator):
    """Fail the acknowledgement of one failed record once."""

    def __init__(self) -> None:
        super().__init__()
        self.unacknowledged: Any = None
        self.ack_error: RuntimeError | None = RuntimeError("ack failed")

    def collect(self, handle: Any, *, wait: bool = True) -> Any:
        if int(handle.request_id) == 2 and self.unacknowledged is not None:
            return [self.unacknowledged]
        updates = super().collect(handle, wait=wait)
        if int(handle.request_id) == 2 and updates:
            update = updates[0]
            if update.status is EvaluationStatus.FAILED:
                self.unacknowledged = update
        return updates

    def acknowledge(self, handle: Any, sequence: int) -> None:
        if int(handle.request_id) == 2 and self.unacknowledged is not None:
            if self.ack_error is not None:
                error, self.ack_error = self.ack_error, None
                raise error
            self.unacknowledged = None
        super().acknowledge(handle, sequence)


class NamesPlans(ScriptedStrategy):
    """Shrink every proposal so each attempt is its own plan."""

    def _candidates(self, population: Any, attempt: int) -> Any:
        candidates = super()._candidates(population, attempt)
        x = np.asarray(candidates.get_array("x")[: len(candidates)])
        candidates.update_array("x", x / float(attempt + 1))
        return candidates


def test_closing_request_events_come_after_the_real_arrivals() -> None:
    evaluator = AckFailsOnce()
    node = NamesPlans(n=2, completion="partial_allowed")
    runtime = scripted_runtime(
        node, evaluator, failed_trial_results="budget", retry_limit=1
    )
    events: list[PostEvaluationRequestEvent] = []
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        runtime.callbacks.register(PostEvaluationRequestEvent, events.append)
        for request_id in (2, 3):
            evaluator.script[request_id] = [("partial", 1)] + [("silent", 0)] * 100
            node.fail_apply_on[request_id] = RuntimeError(f"reject {request_id}")
            with pytest.raises(RuntimeError):
                settle_runtime(runtime)
        evaluator.script[2] = [("fail", 0)]
        error = evaluator.ack_error
        with pytest.raises(RuntimeError) as raised:
            runtime.step()
        assert raised.value is error
        assert runtime.step() is StepStatus.WAITING
        evaluator.script[3] = [("complete", 0)]
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        seen = [
            (int(require(event.request_id)), require(event.status).value)
            for event in events
        ]
        assert seen == [(4, "completed"), (3, "completed"), (2, "cancelled")]
    finally:
        runtime.close()


def test_a_handler_registered_during_cancel_receives_the_next_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RegisterOnCancel(ScriptedEvaluator):
        runtime: _Runtime

        def __init__(self) -> None:
            super().__init__()
            self.plan_events: list[PostEvaluationEvent] = []
            self.request_events: list[PostEvaluationRequestEvent] = []
            self.delay_requests = False

        def submit(self, request: Any, problem: Any) -> Any:
            handle = super().submit(request, problem)
            if self.delay_requests:
                self.delays[int(request.request_id)] = 2
            return handle

        def cancel(self, handle: Any) -> bool:
            self.runtime.callbacks.register(
                PostEvaluationEvent, self.plan_events.append
            )
            self.runtime.callbacks.register(
                PostEvaluationRequestEvent, self.request_events.append
            )
            return super().cancel(handle)

    evaluator = RegisterOnCancel()
    node = ScriptedStrategy(n=1, vary=True)
    node.supports_async_refill = True
    runtime = scripted_runtime(node, evaluator, max_pending=1)
    evaluator.runtime = runtime
    real_state = driver_module.OptimizationState
    failures = [1]

    def fail_once(**kwargs: Any) -> Any:
        if failures[0]:
            failures[0] -= 1
            raise RuntimeError("observation build")
        return real_state(**kwargs)

    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        evaluator.delay_requests = True
        monkeypatch.setattr(driver_module, "OptimizationState", fail_once)
        with pytest.raises(RuntimeError, match="observation build"):
            runtime.step()
        canceled_request = int(evaluator.submitted[-1].request_id)
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert evaluator.cancelled == [canceled_request]
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        request_ids = [
            int(require(event.request_id)) for event in evaluator.request_events
        ]
        plan_ids = [int(require(event.request_id)) for event in evaluator.plan_events]
        assert len(request_ids) == 1 and request_ids[0] != canceled_request
        assert plan_ids == request_ids
        assert request_ids[0] in {
            int(request.request_id) for request in evaluator.submitted
        }
        assert all(
            event_context(event).step == 2
            for event in (*evaluator.request_events, *evaluator.plan_events)
        )
    finally:
        runtime.close()


def test_a_late_handler_receives_this_step_with_another_subscriber() -> None:
    class RegisterOnCancel(ScriptedEvaluator):
        runtime: _Runtime

        def __init__(self) -> None:
            super().__init__()
            self.request_events: list[PostEvaluationRequestEvent] = []

        def cancel(self, handle: Any) -> bool:
            self.runtime.callbacks.register(
                PostEvaluationRequestEvent, self.request_events.append
            )
            return super().cancel(handle)

    evaluator = RegisterOnCancel()
    node = ScriptedStrategy(n=2, completion="partial_allowed", vary=True)
    runtime = scripted_runtime(node, evaluator, hard_max_fe=4)
    evaluator.runtime = runtime
    runtime.callbacks.register(PostEvaluationRequestEvent, lambda event: None)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        evaluator.script[2] = [("partial", 1)] + [("silent", 0)] * 30
        node.fail_apply_on[2] = RuntimeError("reject first attempt")
        with pytest.raises(RuntimeError):
            settle_runtime(runtime)
        evaluator.script[2] = [("complete", 0)]
        assert runtime.step() is StepStatus.FINISHED
        assert evaluator.cancelled
        assert [
            (int(require(event.request_id)), require(event.status))
            for event in evaluator.request_events
        ] == [(2, EvaluationStatus.CANCELLED)]
        assert all(event_context(event).step == 1 for event in evaluator.request_events)
    finally:
        runtime.close()


class RetainsProposal(ScriptedStrategy):
    """Keep the proposed population and mutate it after results arrive."""

    def __init__(self, mutation: str, **options: Any) -> None:
        super().__init__(**options)
        self.mutation = mutation
        self.retained: list[Any] = []
        self.proposed_x: list[np.ndarray] = []
        self.proposed_ids: list[np.ndarray] = []

    def _propose(
        self,
        population: Any,
        limit: int | None,
    ) -> Any:
        proposal = super()._propose(population, limit)
        candidates = proposal.candidates
        self.retained.append(candidates)
        self.proposed_x.append(
            np.array(candidates.get_array("x")[: len(candidates)], copy=True)
        )
        self.proposed_ids.append(
            np.array(candidates.get_array("id")[: len(candidates)], copy=True)
        )
        return proposal

    def apply_results(
        self,
        results: Any,
        population: Any,
        archive: Any,
        *,
        comparator=None,
    ) -> Any:
        outcome = super().apply_results(
            results, population, archive, comparator=comparator
        )
        target = self.retained[-1]
        if self.mutation == "delete":
            target.truncate(1)
        elif self.mutation == "append":
            target.append({})
        else:
            shifted = np.asarray(target.get_array("x")[: len(target)]) + 100.0
            target.update_array("x", shifted)
        return outcome


@pytest.mark.parametrize("mutation", ["delete", "append", "write"])
def test_the_proposal_snapshot_keeps_events_stable_under_strategy_writes(
    mutation: str,
) -> None:
    for handlers in ("none", "request", "plan"):
        node = RetainsProposal(mutation, n=3)
        runtime = scripted_runtime(node, seed=401)
        events: list[PostEvaluationEvent] = []
        if handlers == "request":
            runtime.callbacks.register(PostEvaluationRequestEvent, lambda event: None)
        elif handlers == "plan":
            runtime.callbacks.register(PostEvaluationEvent, events.append)
        try:
            assert run_steps(runtime, 3) == [StepStatus.ADVANCED] * 3
            assert runtime.optimization.step_index == 3
            population = runtime.optimization.published.population
            for event in events:
                ids = np.asarray(event.candidate_ids, dtype=np.int64)
                match = next(
                    (
                        index
                        for index, proposed in enumerate(node.proposed_ids)
                        if set(proposed.tolist()) == set(ids.tolist())
                    ),
                    None,
                )
                assert match is not None
                rows = [
                    int(np.flatnonzero(node.proposed_ids[match] == value)[0])
                    for value in ids
                ]
                np.testing.assert_allclose(
                    np.asarray(
                        require(event.offspring).get_array("x")[
                            : len(require(event.offspring))
                        ]
                    ),
                    np.asarray(node.proposed_x[match])[rows],
                )
                delivered = {
                    int(candidate): row
                    for row, candidate in enumerate(
                        population.get_array("id")[: len(population)]
                    )
                }
                for row, candidate in enumerate(ids):
                    if int(candidate) not in delivered:
                        continue
                    source = delivered[int(candidate)]
                    np.testing.assert_allclose(
                        np.asarray(
                            require(event.offspring).get_array("f")[
                                : len(require(event.offspring))
                            ]
                        )[row],
                        np.asarray(population.get_array("f")[: len(population)])[
                            source
                        ],
                    )
        finally:
            runtime.close()


@pytest.mark.parametrize("error", [KeyboardInterrupt("stop"), SystemExit("stop")])
def test_the_commit_stage_reraises_an_interrupt_with_its_own_type(
    error: BaseException,
) -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))

    def failing_publish(*args: Any, **kwargs: Any) -> None:
        raise error

    runtime.ledger.publish = failing_publish
    try:
        with pytest.raises(type(error)):
            runtime.step()
        assert runtime.fatal is True
        with pytest.raises(EvaluationFatalError):
            runtime.step()
    finally:
        runtime.close()


def test_arrivals_and_suspended_failures_serialize_error_details_the_same() -> None:
    from saealib.execution._true_evaluations import (
        _export_error_info,
        _export_retry_failure,
    )

    evaluator = LedgerEvaluator()
    ledger = checked_ledger(evaluator, retry_limit=1)
    ticket = ledger.issue(
        grouped_plan([1, 2]), CandidateRows([1, 2]), owner=ledger_owner(), step=0
    )
    ledger.suspend_ticket(ticket)
    record = ticket.requests[0]
    evaluator.steps[int(record.request_id)] = [("fail", 0)]
    evaluator.available = 1
    ledger.poll()
    error = EvaluationErrorInfo("Boom", "failed", {"when": date(2024, 1, 1)})
    record.retry_failure = _RetryFailure(
        attempt=0, status=EvaluationStatus.FAILED, error=error
    )
    exported = _export_retry_failure(record.retry_failure)
    assert exported is not None
    assert exported["error"] == _export_error_info(error)
    state = ledger.export_state()
    stored = next(
        item
        for item in state["records"]
        if int(item["request_id"]) == int(record.request_id)
    )
    assert stored["retry_failure"]["error"]["details"] == {"when": date(2024, 1, 1)}


def test_a_released_suspended_waiting_record_closes_on_the_next_poll() -> None:
    evaluator = LedgerEvaluator()
    ledger = checked_ledger(evaluator, max_pending=1)
    first = ledger.issue(
        grouped_plan([1]), CandidateRows([1]), owner=ledger_owner(), step=0
    )
    second = ledger.issue(
        grouped_plan([2]), CandidateRows([2]), owner=ledger_owner(), step=0
    )
    ledger.suspend_ticket(second)
    evaluator.available = 1
    assert ledger.poll()[0].final
    assert first.complete and ledger.outstanding() == 1
    ledger.release_handles()
    arrivals = ledger.poll()
    assert len(arrivals) == 1
    assert arrivals[0].final
    assert second.requests[0].state is _RequestState.CLOSED
    assert second.requests[0].closing_reason is not None
    assert ledger.outstanding() == 0


def _arrival_facts(arrival: Any) -> tuple[Any, ...]:
    error = (
        None
        if arrival.error is None
        else (arrival.error.error_type, arrival.error.message)
    )
    return (
        arrival.block_status.value,
        error,
        arrival.block_ids.tolist(),
        arrival.size,
        arrival.final,
        arrival.rows_charged,
        arrival.charged_before,
        arrival.charged_after,
        arrival.attempt,
        arrival.budget_exhausted,
    )


def _final_arrivals(ledger: Any) -> list[Any]:
    return [arrival for arrival in ledger.poll() if arrival.final]


def test_every_generated_final_arrival_keeps_its_fields() -> None:
    facts: list[tuple[Any, ...]] = []

    evaluator = LedgerEvaluator()
    ledger = checked_ledger(evaluator)
    ticket = ledger.issue(
        grouped_plan([1, 2]), CandidateRows([1, 2]), owner=ledger_owner(), step=0
    )
    ledger.cancel(ticket)
    facts.append(_arrival_facts(_final_arrivals(ledger)[-1]))

    evaluator = LedgerEvaluator()
    ledger = checked_ledger(evaluator, retry_limit=1)
    ticket = ledger.issue(
        grouped_plan([1, 2]), CandidateRows([1, 2]), owner=ledger_owner(), step=0
    )
    ledger.suspend_ticket(ticket)
    record = ticket.requests[0]
    evaluator.steps[int(record.request_id)] = [("fail", 0)]
    evaluator.available = 1
    ledger.poll()
    ledger.cancel(ticket)
    facts.append(_arrival_facts(_final_arrivals(ledger)[-1]))

    evaluator = RepeatingEvaluator(failed_update)
    evaluator.ack_failures[1] = 1
    ledger = checked_ledger(evaluator, retry_limit=1)
    ticket = ledger.issue(
        grouped_plan([1, 2]), CandidateRows([1, 2]), owner=ledger_owner(), step=0
    )
    with pytest.raises(RuntimeError):
        ledger.poll()
    ledger.poll()
    ledger.cancel(ticket)
    facts.append(_arrival_facts(_final_arrivals(ledger)[-1]))

    evaluator = LedgerEvaluator()
    ledger = checked_ledger(evaluator, max_pending=1)
    ledger.issue(
        grouped_plan([1], [2]), CandidateRows([1, 2]), owner=ledger_owner(), step=0
    )
    ticket = ledger._tickets[0]
    ledger.cancel(ticket)
    facts.append(_arrival_facts(_final_arrivals(ledger)[-1]))

    evaluator = LedgerEvaluator()
    ledger = checked_ledger(evaluator)
    ledger.issue(
        EvaluationPlan.of(np.empty(0, dtype=np.int64)),
        CandidateRows([]),
        owner=ledger_owner(),
        step=0,
    )
    facts.append(_arrival_facts(_final_arrivals(ledger)[-1]))

    evaluator = LedgerEvaluator()
    ledger = checked_ledger(evaluator, hard_max_fe=0)
    ledger.issue(grouped_plan([1]), CandidateRows([1]), owner=ledger_owner(), step=0)
    facts.append(_arrival_facts(_final_arrivals(ledger)[-1]))

    evaluator = RefusingCandidateIdsEvaluator({2})
    ledger = checked_ledger(evaluator, max_pending=3)
    plan = EvaluationPlan(
        requests=tuple(
            PlannedEvaluation(candidate_ids=np.array([value], dtype=np.int64))
            for value in (1, 2, 3)
        )
    )
    with contextlib.suppress(RuntimeError):
        ledger.issue(plan, CandidateRows([1, 2, 3]), owner=ledger_owner(), step=0)
    facts.extend(_arrival_facts(arrival) for arrival in _final_arrivals(ledger))

    evaluator = RepeatingEvaluator(failed_update)
    evaluator.ack_failures[1] = 1
    ledger = checked_ledger(evaluator, retry_limit=1, timeout=1.0)
    ticket = ledger.issue(
        grouped_plan([1, 2]), CandidateRows([1, 2]), owner=ledger_owner(), step=0
    )
    ledger.suspend_ticket(ticket)
    with pytest.raises(RuntimeError):
        ledger.poll()
    ledger.poll()
    handle = require(ticket.requests[0].handle)
    assert handle.started_at is not None
    handle.started_at -= 2.0
    evaluator.silent = True
    facts.append(_arrival_facts(_final_arrivals(ledger)[-1]))

    evaluator = SilentEvaluator()
    ledger = checked_ledger(evaluator, timeout=0.0)
    ledger.issue(
        grouped_plan([1, 2]), CandidateRows([1, 2]), owner=ledger_owner(), step=0
    )
    facts.append(_arrival_facts(_final_arrivals(ledger)[-1]))

    assert facts == [
        (
            "cancelled",
            ("Cancelled", "evaluation cancelled"),
            [],
            0,
            True,
            True,
            0,
            2,
            0,
            False,
        ),
        ("failed", ("Boom", "scripted failure"), [], 0, True, True, 0, 2, 0, False),
        (
            "cancelled",
            ("Cancelled", "evaluation cancelled"),
            [],
            0,
            True,
            True,
            0,
            2,
            0,
            False,
        ),
        (
            "cancelled",
            ("Cancelled", "evaluation cancelled"),
            [],
            0,
            True,
            False,
            1,
            1,
            0,
            False,
        ),
        ("completed", None, [], 0, True, False, 0, 0, 0, False),
        (
            "cancelled",
            ("BudgetExhausted", "the hard evaluation budget is exhausted"),
            [],
            0,
            True,
            False,
            0,
            0,
            0,
            True,
        ),
        (
            "cancelled",
            ("SubmissionAborted", "submission of the wave was aborted"),
            [],
            0,
            True,
            True,
            0,
            1,
            0,
            False,
        ),
        (
            "failed",
            ("RuntimeError", "the request cannot run"),
            [],
            0,
            True,
            True,
            1,
            2,
            0,
            False,
        ),
        (
            "cancelled",
            ("SubmissionAborted", "the plan was aborted after a submission failed"),
            [],
            0,
            True,
            False,
            2,
            2,
            0,
            False,
        ),
        ("failed", ("Boom", "scripted failure"), [], 0, True, True, 0, 2, 0, False),
        (
            "cancelled",
            ("Timeout", "evaluation timed out"),
            [],
            0,
            True,
            True,
            0,
            2,
            0,
            False,
        ),
    ]


def test_a_waiting_retry_closes_uncharged_with_the_current_ledger_charge() -> None:
    evaluator = LedgerEvaluator()
    ledger = checked_ledger(evaluator, retry_limit=1, max_pending=1)
    ticket = ledger.issue(
        grouped_plan([1, 2]), CandidateRows([1, 2]), owner=ledger_owner(), step=0
    )
    ledger.issue(grouped_plan([9]), CandidateRows([9]), owner=ledger_owner(), step=0)
    evaluator.steps[1] = [("fail", 0)]
    evaluator.steps[2] = [("silent", 0)] * 50
    evaluator.available = 1
    ledger.poll()
    record = ticket.requests[0]
    assert record.state is _RequestState.WAITING
    assert record.attempt == 1
    ledger.cancel(ticket)
    arrival = next(item for item in _final_arrivals(ledger) if item.record is record)
    assert _arrival_facts(arrival) == (
        "cancelled",
        ("Cancelled", "evaluation cancelled"),
        [],
        0,
        True,
        False,
        3,
        3,
        1,
        False,
    )


def test_a_budget_refused_waiting_retry_is_uncharged_at_the_current_charge() -> None:
    evaluator = LedgerEvaluator()
    ledger = checked_ledger(evaluator, retry_limit=1, hard_max_fe=3)
    ledger.issue(
        grouped_plan([1, 2]), CandidateRows([1, 2]), owner=ledger_owner(), step=0
    )
    evaluator.steps[1] = [("fail", 0)]
    evaluator.available = 5
    arrivals = _final_arrivals(ledger)
    arrivals += _final_arrivals(ledger)
    charged = next(item for item in arrivals if item.budget_exhausted)
    assert _arrival_facts(charged) == (
        "cancelled",
        ("BudgetExhausted", "the hard evaluation budget is exhausted"),
        [],
        0,
        True,
        False,
        2,
        2,
        1,
        True,
    )


def test_a_closed_retry_pending_handle_is_returned_to_the_evaluator() -> None:
    evaluator = RepeatingEvaluator(failed_update)
    evaluator.ack_failures[1] = 1
    ledger = checked_ledger(evaluator, retry_limit=1)
    ticket = ledger.issue(
        grouped_plan([1, 2]), CandidateRows([1, 2]), owner=ledger_owner(), step=0
    )
    ledger.suspend_ticket(ticket)
    with pytest.raises(RuntimeError):
        ledger.poll()
    ledger.poll()
    record = ticket.requests[0]
    assert record.handle is not None
    assert record.state is _RequestState.SETTLED_OPEN
    ledger.cancel(ticket)
    assert record.handle is None
    assert record.state is _RequestState.UNKNOWN


def test_release_handles_returns_a_handle_left_by_an_interrupted_stop() -> None:
    class CancelThenInterrupt(LedgerEvaluator):
        fired = False

        def cancel(self, handle: Any) -> bool:
            super().cancel(handle)
            if not self.fired:
                self.fired = True
                raise KeyboardInterrupt
            return True

    evaluator = CancelThenInterrupt()
    ledger = checked_ledger(evaluator)
    ticket = ledger.issue(
        grouped_plan([1]), CandidateRows([1]), owner=ledger_owner(), step=0
    )
    record = ticket.requests[0]
    with pytest.raises(KeyboardInterrupt):
        ledger.cancel(ticket)
    assert record.handle is not None
    ledger.release_handles()
    assert record.handle is None


def test_release_handles_detaches_when_cancel_raises() -> None:
    class CancelRaisesDetachSucceeds(LedgerEvaluator):
        def __init__(self) -> None:
            super().__init__()
            self.detach_calls = 0

        def cancel(self, handle: Any) -> bool:
            raise RuntimeError("cancel refused")

        def detach(self, handle: Any) -> bool:
            self.detach_calls += 1
            return True

    evaluator = CancelRaisesDetachSucceeds()
    ledger = checked_ledger(evaluator)
    ticket = ledger.issue(
        grouped_plan([1]), CandidateRows([1]), owner=ledger_owner(), step=0
    )
    record = ticket.requests[0]
    ledger.release_handles()
    assert evaluator.detach_calls == 1
    assert record.handle is None


def test_cancel_stops_calling_the_evaluator_after_an_interrupt() -> None:
    class InterruptFirstCancel(LedgerEvaluator):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[int] = []
            self.fired = False

        def cancel(self, handle: Any) -> bool:
            self.calls.append(int(handle.request_id))
            if not self.fired:
                self.fired = True
                raise KeyboardInterrupt("interrupted cancel")
            return super().cancel(handle)

    evaluator = InterruptFirstCancel()
    ledger = checked_ledger(evaluator, max_pending=3)
    ticket = ledger.issue(
        grouped_plan([1], [2], [3]),
        CandidateRows([1, 2, 3]),
        owner=ledger_owner(),
        step=0,
    )
    with pytest.raises(KeyboardInterrupt):
        ledger.cancel(ticket)
    assert evaluator.calls == [1]
    assert [record.handle is not None for record in ticket.requests] == [
        True,
        True,
        True,
    ]
    ledger.release_handles()
    assert evaluator.calls == [1, 1, 2, 3]
    assert [record.handle for record in ticket.requests] == [None, None, None]


def test_a_submission_wave_stops_cancelling_after_an_interrupt() -> None:
    class RejectThird(LedgerEvaluator):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[int] = []

        def submit(self, request: Any, problem: Any) -> Any:
            if int(request.request_id) == 3:
                raise ValueError("the third request was rejected")
            return super().submit(request, problem)

        def cancel(self, handle: Any) -> bool:
            self.calls.append(int(handle.request_id))
            if int(handle.request_id) == 1:
                raise KeyboardInterrupt("interrupted cancel")
            return super().cancel(handle)

    evaluator = RejectThird()
    ledger = checked_ledger(evaluator, max_pending=3)
    with pytest.raises(KeyboardInterrupt):
        ledger.issue(
            grouped_plan([1], [2], [3]),
            CandidateRows([1, 2, 3]),
            owner=ledger_owner(),
            step=0,
        )
    assert evaluator.calls == [1]
    assert [
        (record.state.value, record.handle is not None) for record in ledger._records
    ] == [("live", True), ("live", True), ("unknown", False)]


def test_a_falsy_interrupt_outlives_a_later_handle_that_returns() -> None:
    class FalseInterrupt(BaseException):
        def __bool__(self) -> bool:
            return False

    error = FalseInterrupt("interrupted cancel")

    class InterruptFirstCancel(LedgerEvaluator):
        def cancel(self, handle: Any) -> bool:
            if int(handle.request_id) == 1:
                raise error
            return super().cancel(handle)

    evaluator = InterruptFirstCancel()
    ledger = checked_ledger(evaluator, max_pending=3)
    ticket = ledger.issue(
        grouped_plan([1], [2], [3]),
        CandidateRows([1, 2, 3]),
        owner=ledger_owner(),
        step=0,
    )
    with pytest.raises(FalseInterrupt) as raised:
        ledger.release_handles()
    assert raised.value is error
    assert ticket.requests[0].handle is not None
    assert [record.handle is None for record in ticket.requests[1:]] == [True, True]


def test_a_zero_candidate_record_closes_through_the_generated_arrival_rule() -> None:
    ledger = checked_ledger(LedgerEvaluator())
    ticket = ledger.issue(
        EvaluationPlan.of(np.empty(0, dtype=np.int64)),
        CandidateRows([]),
        owner=ledger_owner(),
        step=0,
    )
    record = ticket.requests[0]
    assert record.closing_reason is _ClosingReason.EMPTY_REQUEST
    arrival = ledger.poll()[0]
    assert arrival.request_id == record.request_id
    assert arrival.block_status is EvaluationStatus.COMPLETED
    assert arrival.size == 0
    assert arrival.rows_charged is False
    assert arrival.error is None
    assert arrival.final is True


def test_an_interrupt_during_the_handler_restore_keeps_the_in_progress_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    error = SystemExit("stop")
    marker = KeyboardInterrupt("interrupted restore")

    def failing_publish(*args: Any, **kwargs: Any) -> None:
        raise error

    restore = driver_module._SigintDeferral.restore
    fired: list[bool] = []

    def interrupted_restore(self: Any) -> None:
        restore(self)
        if not fired:
            fired.append(True)
            raise marker

    runtime.ledger.publish = failing_publish
    monkeypatch.setattr(driver_module._SigintDeferral, "restore", interrupted_restore)
    try:
        caught: BaseException | None = None
        try:
            runtime.step()
        except BaseException as raised:
            caught = raised
        assert isinstance(caught, SystemExit)
        assert caught is error
        assert caught.__context__ is marker
        assert runtime.fatal is True
    finally:
        runtime.close()


def test_an_interrupted_restore_is_completed_by_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    saved = signal.getsignal(signal.SIGINT)
    real_signal = signal.signal
    error = SystemExit("restore interrupted")
    interrupted: list[bool] = []

    def terminate(signum: int, frame: Any) -> None:
        del signum, frame
        raise error

    saved_term = real_signal(signal.SIGTERM, terminate)

    def restore_interrupted(signum: int, handler: Any) -> Any:
        if signum == signal.SIGINT and handler is saved and not interrupted:
            interrupted.append(True)
            signal.raise_signal(signal.SIGTERM)
        return real_signal(signum, handler)

    try:
        assert runtime.step() is StepStatus.ADVANCED
        with monkeypatch.context() as patch:
            patch.setattr(signal, "signal", restore_interrupted)
            with pytest.raises(SystemExit) as info:
                runtime.step()
        assert info.value is error
        assert interrupted == [True]
        runtime.close()
        assert signal.getsignal(signal.SIGINT) is saved
        with pytest.raises(KeyboardInterrupt):
            signal.raise_signal(signal.SIGINT)
    finally:
        real_signal(signal.SIGINT, saved)
        real_signal(signal.SIGTERM, saved_term)
        runtime.close()


def test_a_collect_interrupt_stops_the_poll() -> None:
    class InterruptFirstCollect(LedgerEvaluator):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[int] = []

        def collect(self, handle: Any, *, wait: bool = True) -> Any:
            self.calls.append(int(handle.request_id))
            raise KeyboardInterrupt("interrupted collect")

    evaluator = InterruptFirstCollect()
    ledger = checked_ledger(evaluator, max_pending=3)
    ticket = ledger.issue(
        grouped_plan([1], [2], [3]),
        CandidateRows([1, 2, 3]),
        owner=ledger_owner(),
        step=0,
    )
    evaluator.calls.clear()
    with pytest.raises(KeyboardInterrupt):
        ledger.poll()
    assert evaluator.calls == [1]
    assert [record.state.value for record in ticket.requests] == [
        "live",
        "live",
        "live",
    ]


def test_a_submit_interrupt_keeps_the_handles_the_wave_started() -> None:
    error = SystemExit("submit stopped")

    class InterruptSecondSubmit(LedgerEvaluator):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[tuple[str, int]] = []

        def submit(self, request: Any, problem: Any) -> Any:
            ident = int(request.request_id)
            self.calls.append(("submit", ident))
            if ident == 2:
                raise error
            return super().submit(request, problem)

        def cancel(self, handle: Any) -> bool:
            self.calls.append(("cancel", int(handle.request_id)))
            return super().cancel(handle)

    evaluator = InterruptSecondSubmit()
    ledger = checked_ledger(evaluator, max_pending=3)
    caught: BaseException | None = None
    try:
        ledger.issue(
            grouped_plan([1], [2], [3]),
            CandidateRows([1, 2, 3]),
            owner=ledger_owner(),
            step=0,
        )
    except BaseException as raised:
        caught = raised
    assert caught is error
    assert evaluator.calls == [("submit", 1), ("submit", 2)]
    assert [
        (record.state.value, record.handle is not None) for record in ledger._records
    ] == [("live", True), ("unknown", False), ("closed", False)]


def test_an_interrupted_first_issue_keeps_its_records_in_the_published_plan() -> None:
    error = KeyboardInterrupt("submit interrupted")

    class InterruptSecondSubmit(ScriptedEvaluator):
        def submit(self, request: Any, problem: Any) -> Any:
            if int(request.request_id) == 2:
                raise error
            return super().submit(request, problem)

    def plan(node: Any, offspring: Any) -> Any:
        first, second, third = offspring.get_array("id")[:3]
        return grouped_plan([first], [second], [third])

    evaluator = InterruptSecondSubmit()
    runtime = scripted_runtime(
        ScriptedStrategy(n=3, plan_factory=plan, vary=True),
        evaluator,
        failed_trial_results="budget",
        max_pending=3,
    )
    events: list[tuple[int, str, list[int]]] = []
    runtime.callbacks.register(
        PostEvaluationRequestEvent,
        lambda event: events.append(
            (
                int(require(event.request_id)),
                require(event.status).value,
                require(event.candidate_ids).tolist(),
            )
        ),
    )
    try:
        caught: BaseException | None = None
        try:
            runtime.step()
        except BaseException as raised:
            caught = raised
        assert caught is error
        assert getattr(caught, "ticket", None) is not None
        assert [len(entry.records) for entry in runtime.optimization.plans] == [3]

        assert settle_runtime(runtime) is StepStatus.ADVANCED

        assert [(ident, status) for ident, status, _ in events] == [
            (2, "failed"),
            (3, "cancelled"),
            (1, "completed"),
            (4, "completed"),
            (5, "completed"),
            (6, "completed"),
        ]
        assert [rows for _, _, rows in events] == [[], [], [0], [0], [1], [2]]
        assert [int(request.request_id) for request in evaluator.submitted] == [
            1,
            4,
            5,
            6,
        ]
        assert runtime.ledger.charged == 5
        archived_ids = collection_rows(runtime.optimization.published.archive)["id"]
        assert set(archived_ids) == {0, 1, 2, 3}
        assert archived_ids[0] == 3
    finally:
        runtime.close()


def test_an_interrupt_while_installing_the_handler_keeps_the_in_progress_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    error = SystemExit("SIGTERM after installing the temporary handler")
    real_signal = signal.signal
    saved_sigint = signal.getsignal(signal.SIGINT)
    steps: list[str] = []

    def terminate(signum: int, frame: Any) -> None:
        raise error

    def install_and_deliver(signum: int, handler: Any) -> Any:
        result = real_signal(signum, handler)
        if signum != signal.SIGINT:
            return result
        if isinstance(
            getattr(handler, "__self__", None), driver_module._SigintDeferral
        ):
            steps.append("install")
            signal.raise_signal(signal.SIGTERM)
        elif handler is saved_sigint and steps == ["install"]:
            steps.append("restore")
            signal.raise_signal(signal.SIGINT)
        return result

    saved_sigterm = real_signal(signal.SIGTERM, terminate)
    monkeypatch.setattr(signal, "signal", install_and_deliver)
    try:
        caught: BaseException | None = None
        try:
            runtime.step()
        except BaseException as raised:
            caught = raised
        assert caught is error
        assert isinstance(caught.__context__, KeyboardInterrupt)
        assert steps == ["install", "restore"]
    finally:
        real_signal(signal.SIGTERM, saved_sigterm)
        runtime.close()


def test_a_terminal_wave_raises_the_cancellation_interrupt() -> None:
    marker = KeyboardInterrupt("interrupted cancel")

    class RejectThird(LedgerEvaluator):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[tuple[str, int]] = []

        def submit(self, request: Any, problem: Any) -> Any:
            ident = int(request.request_id)
            self.calls.append(("submit", ident))
            if ident == 3:
                raise ValueError("the third request was rejected")
            return super().submit(request, problem)

        def cancel(self, handle: Any) -> bool:
            ident = int(handle.request_id)
            self.calls.append(("cancel", ident))
            if ident == 1:
                raise marker
            return super().cancel(handle)

    evaluator = RejectThird()
    ledger = checked_ledger(evaluator, max_pending=3)
    caught: BaseException | None = None
    try:
        ledger.issue(
            grouped_plan([1], [2], [3]),
            CandidateRows([1, 2, 3]),
            owner=ledger_owner(),
            step=0,
            terminal_on_failure=True,
        )
    except BaseException as raised:
        caught = raised
    assert caught is marker
    assert evaluator.calls == [
        ("submit", 1),
        ("submit", 2),
        ("submit", 3),
        ("cancel", 1),
    ]
