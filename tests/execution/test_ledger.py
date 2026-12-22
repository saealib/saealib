"""Behaviour of the evaluation ledger."""

from __future__ import annotations

import ast
import math
from collections.abc import Iterable
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from _support.narrowing import require

from saealib.component.position import Position
from saealib.evaluators import (
    EvaluationErrorInfo,
    EvaluationHandle,
    EvaluationRequest,
    EvaluationResult,
    EvaluationStatus,
    EvaluationUpdate,
    Evaluator,
    SerialEvaluator,
)
from saealib.exceptions import (
    BudgetExhaustedError,
    CheckpointError,
    EvaluationFatalError,
    EvaluationProtocolError,
    ValidationError,
)
from saealib.execution._ledger import (
    EvaluationPlan,
    PlannedEvaluation,
    _Arrival,
    _BudgetHold,
    _EvaluationLedger,
    _PlanTicket,
    _Request,
    _TicketState,
)
from saealib.population.genome import DenseVectorBatch
from saealib.problem import InequalityConstraint, Problem
from saealib.space import ObjectSpace, SequenceSpace
from saealib.space.representation import RepresentationSpec


def _problem(hard_max_fe: int | None = None) -> Problem:
    return Problem(
        func=lambda x: np.array([float(np.sum(np.asarray(x) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=[InequalityConstraint(lambda x: x[0] - 1.0)],
        hard_max_fe=hard_max_fe,
    )


class _Candidates:
    """Candidate rows whose genomes are ``[candidate_id, 0.0]``."""

    def __init__(self, candidate_ids: Any) -> None:
        self.ids = np.asarray(candidate_ids, dtype=np.int64)
        genomes = np.column_stack([self.ids, np.zeros(len(self.ids))]).astype(float)
        self.genomes = DenseVectorBatch(genomes)

    def get_array(self, name: str) -> np.ndarray:
        if name != "id":
            raise KeyError(name)
        return self.ids


class _ScriptedEvaluator(Evaluator):
    """Deliver prepared update blocks, one per collect call, when enabled."""

    def __init__(self) -> None:
        self.submitted: list[EvaluationRequest] = []
        self.steps: dict[int, list[tuple[str, int]]] = {}
        self.available = 0
        self.rollback = True
        self.reattachable = True
        self.cancellation = True
        self.detachment = False
        self.cancelled: list[int] = []
        self.detached: list[int] = []
        self.applied: dict[int, set[int]] = {}
        self.completion_times: dict[int, float] = {}
        self.ack_failures: dict[int, int] = {}
        self.acknowledged: list[tuple[int, int]] = []
        self.collect_error: BaseException | None = None
        self.collect_errors: list[BaseException] = []
        self.reject_requests: set[int] = set()
        self.reject_attempts: set[int] = set()
        self.ledger: _EvaluationLedger | None = None
        self.submit_observations: list[tuple[int, str, int]] = []

    def evaluate_batch(self, x: Any, problem: Problem) -> EvaluationResult:
        return SerialEvaluator().evaluate_batch(x, problem)

    def supports_batch_rollback(self) -> bool:
        return self.rollback

    def can_reattach(self, pending: Any) -> bool:
        return self.reattachable

    def reattach(self, pending: Any, problem: Problem) -> EvaluationHandle:
        handle = EvaluationHandle(
            pending.request.request_id,
            EvaluationStatus.PENDING,
            backend_token=(pending.request, problem),
        )
        handle._delivered_sequence = pending.last_delivered_sequence
        handle._acknowledged_sequence = pending.last_acknowledged_sequence
        self.applied[int(pending.request.request_id)] = {
            int(value) for value in pending.applied_candidate_ids
        }
        return handle

    def submit(self, request: EvaluationRequest, problem: Problem) -> EvaluationHandle:
        attempt = int(request.metadata.get("attempt", 0))
        if self.ledger is not None:
            self.submit_observations.append(
                (
                    self.ledger.charged,
                    str(request.metadata["external_id"]),
                    attempt,
                )
            )
        if (
            int(request.request_id) in self.reject_requests
            or attempt in self.reject_attempts
        ):
            raise RuntimeError("rejected by script")
        self.submitted.append(request)
        handle = EvaluationHandle(
            request.request_id,
            EvaluationStatus.PENDING,
            backend_token=(request, problem),
        )
        completed_at = self.completion_times.get(int(request.request_id))
        if completed_at is not None:
            handle._completed_at = completed_at
        return handle

    def cancel(self, handle: EvaluationHandle) -> bool:
        if not self.cancellation:
            return False
        self.cancelled.append(int(handle.request_id))
        handle.status = EvaluationStatus.CANCELLED
        return True

    def detach(self, handle: EvaluationHandle) -> bool:
        if not self.detachment:
            return False
        self.detached.append(int(handle.request_id))
        handle._detached = True
        handle.status = EvaluationStatus.CANCELLED
        return True

    def acknowledge(self, handle: EvaluationHandle, sequence: int) -> None:
        request_id = int(handle.request_id)
        failures = self.ack_failures.get(request_id, 0)
        if failures:
            self.ack_failures[request_id] = failures - 1
            raise RuntimeError("ack did not reach backend")
        super().acknowledge(handle, sequence)
        self.acknowledged.append((request_id, sequence))

    def collect(
        self, handle: EvaluationHandle, *, wait: bool = True
    ) -> list[EvaluationUpdate]:
        if self.collect_error is not None:
            raise self.collect_error
        if self.collect_errors:
            raise self.collect_errors.pop(0)
        if self.available <= 0:
            return []
        request, problem = handle.backend_token
        request_id = int(request.request_id)
        steps = self.steps.setdefault(request_id, [("complete", 0)])
        kind, count = steps.pop(0) if steps else ("complete", 0)
        if kind == "silent":
            return []
        sequence = max(handle._delivered_sequence, handle._acknowledged_sequence) + 1
        handle._delivered_sequence = sequence
        self.available -= 1
        applied = set(self.applied.get(request_id, ()))
        remaining = [
            int(candidate_id)
            for candidate_id in request.candidate_ids
            if int(candidate_id) not in applied
        ]
        if kind == "fail":
            return [
                EvaluationUpdate(
                    request.request_id,
                    EvaluationStatus.FAILED,
                    np.empty(0, dtype=np.int64),
                    None,
                    EvaluationErrorInfo("Boom", "scripted failure"),
                    sequence,
                )
            ]
        if kind == "cancel":
            return [
                EvaluationUpdate(
                    request.request_id,
                    EvaluationStatus.CANCELLED,
                    np.empty(0, dtype=np.int64),
                    None,
                    EvaluationErrorInfo("Cancelled", "scripted cancellation"),
                    sequence,
                )
            ]
        rows = remaining
        if kind in {"partial", "fail_rows"}:
            rows = remaining[: max(1, count)]
        ids = np.asarray(rows, dtype=np.int64)
        applied.update(ids.tolist())
        self.applied[request_id] = applied
        if kind == "partial":
            status = EvaluationStatus.PARTIAL
            error = None
        elif kind == "fail_rows":
            status = EvaluationStatus.FAILED
            error = EvaluationErrorInfo("Boom", "scripted failure")
        else:
            status = EvaluationStatus.COMPLETED
            error = None
        return [
            EvaluationUpdate(
                request.request_id,
                status,
                ids,
                self._result(request, ids, problem),
                error,
                sequence,
            )
        ]

    def _result(
        self, request: EvaluationRequest, ids: np.ndarray, problem: Problem
    ) -> EvaluationResult:
        rows = [int(np.flatnonzero(request.candidate_ids == value)[0]) for value in ids]
        nested = EvaluationRequest(
            request.request_id,
            ids,
            request.payload.take(np.asarray(rows, dtype=np.intp)),
            request.outputs,
            request.metadata,
        )
        result = SerialEvaluator().evaluate_request(nested, problem)
        result.candidate_ids = np.array(ids, copy=True)
        result.__post_init__()
        return result


class _SilentEvaluator(Evaluator):
    """Accept submissions and never deliver an update."""

    def __init__(self) -> None:
        self.submitted: list[EvaluationRequest] = []
        self.cancelled: list[int] = []
        self.detached: list[int] = []
        self.cancellation = True

    def evaluate_batch(self, x: Any, problem: Problem) -> EvaluationResult:
        return SerialEvaluator().evaluate_batch(x, problem)

    def submit(self, request: EvaluationRequest, problem: Problem) -> EvaluationHandle:
        self.submitted.append(request)
        return EvaluationHandle(
            request.request_id, EvaluationStatus.PENDING, backend_token=None
        )

    def collect(
        self, handle: EvaluationHandle, *, wait: bool = True
    ) -> list[EvaluationUpdate]:
        return []

    def cancel(self, handle: EvaluationHandle) -> bool:
        if not self.cancellation:
            return False
        self.cancelled.append(int(handle.request_id))
        handle.status = EvaluationStatus.CANCELLED
        return True

    def detach(self, handle: EvaluationHandle) -> bool:
        self.detached.append(int(handle.request_id))
        handle._detached = True
        return True


def _owner() -> Position:
    return Position.parse("strategy")


def _assert_cap(ledger: _EvaluationLedger) -> None:
    limit = getattr(ledger.problem, "hard_max_fe", None)
    if limit is not None:
        assert ledger.charged <= limit


def _failure_ticket(error: BaseException) -> _PlanTicket:
    ticket = getattr(error, "ticket", None)
    assert isinstance(ticket, _PlanTicket)
    return ticket


def _restore(state: Any, evaluator: Evaluator, problem: Problem) -> _EvaluationLedger:
    return _EvaluationLedger.from_state(state, evaluator, {("", 0): problem})


class _TestLedger(_EvaluationLedger):
    """Ledger wrapper that supplies its registered problem by default."""

    def issue(
        self,
        plan: EvaluationPlan,
        candidates: Any,
        *,
        owner: Position,
        step: int,
        problem: Any | None = None,
        hold: _BudgetHold | None = None,
        adopt: _Request | Iterable[_Request] | None = None,
        terminal_on_failure: bool = False,
    ) -> _PlanTicket:
        resolved = self.problem if problem is None else problem
        ticket = super().issue(
            plan,
            candidates,
            owner=owner,
            step=step,
            problem=resolved,
            hold=hold,
            adopt=adopt,
            terminal_on_failure=terminal_on_failure,
        )
        _assert_cap(self)
        return ticket

    def poll(self, *, wait: bool = False) -> list[_Arrival]:
        arrivals = super().poll(wait=wait)
        _assert_cap(self)
        return arrivals

    def hold_budget(self, rows: int, *, problem: Any | None = None) -> _BudgetHold:
        resolved = self.problem if problem is None else problem
        return super().hold_budget(rows, problem=resolved)

    def identities(
        self,
        plan: EvaluationPlan,
        candidates: Any,
        *,
        owner: Position,
        step: int,
        problem: Any | None = None,
    ) -> tuple[str | None, ...]:
        resolved = self.problem if problem is None else problem
        return super().identities(
            plan, candidates, owner=owner, step=step, problem=resolved
        )


def _ledger(evaluator: Evaluator, **kwargs: Any) -> _TestLedger:
    hard_max_fe = kwargs.pop("hard_max_fe", None)
    problem = _problem(hard_max_fe=hard_max_fe)
    kwargs.setdefault("on_failure", "skip")
    ledger = _TestLedger(evaluator, problem, namespace="run-a", **kwargs)
    ledger.register_problem(Position.root(), problem)
    return ledger


def _ids(*groups: Any) -> EvaluationPlan:
    return EvaluationPlan(
        requests=tuple(
            PlannedEvaluation(candidate_ids=np.asarray(group, dtype=np.int64))
            for group in groups
        )
    )


def _walk_portable(value: Any) -> None:
    if isinstance(value, np.ndarray):
        assert value.dtype != object
        return
    if isinstance(value, dict):
        for key, item in value.items():
            assert isinstance(key, (str, int))
            _walk_portable(item)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _walk_portable(item)
        return
    assert value is None or isinstance(value, (bool, int, float, str))


class _RepeatingEvaluator(Evaluator):
    """Redeliver one prepared update on every collect call unless silent."""

    def __init__(self, build: Any) -> None:
        self._build = build
        self.submitted: list[EvaluationRequest] = []
        self.acknowledged: list[tuple[int, int]] = []
        self.ack_failures: dict[int, int] = {}
        self.cancellation = True
        self.detachment = True
        self.detached: list[int] = []
        self.silent = False

    def evaluate_batch(self, x: Any, problem: Problem) -> EvaluationResult:
        return SerialEvaluator().evaluate_batch(x, problem)

    def submit(self, request: EvaluationRequest, problem: Problem) -> EvaluationHandle:
        self.submitted.append(request)
        return EvaluationHandle(
            request.request_id,
            EvaluationStatus.PENDING,
            backend_token=(request, problem),
        )

    def collect(
        self, handle: EvaluationHandle, *, wait: bool = True
    ) -> list[EvaluationUpdate]:
        if self.silent:
            return []
        request, problem = handle.backend_token
        update = self._build(request, problem)
        handle._delivered_sequence = update.sequence
        return [update]

    def acknowledge(self, handle: EvaluationHandle, sequence: int) -> None:
        request_id = int(handle.request_id)
        failures = self.ack_failures.get(request_id, 0)
        if failures:
            self.ack_failures[request_id] = failures - 1
            raise RuntimeError("ack did not reach backend")
        super().acknowledge(handle, sequence)
        self.acknowledged.append((request_id, sequence))

    def can_reattach(self, pending: Any) -> bool:
        return True

    def reattach(self, pending: Any, problem: Problem) -> EvaluationHandle:
        handle = EvaluationHandle(
            pending.request.request_id,
            EvaluationStatus.PENDING,
            backend_token=(pending.request, problem),
        )
        handle._delivered_sequence = pending.last_delivered_sequence
        handle._acknowledged_sequence = pending.last_acknowledged_sequence
        return handle

    def cancel(self, handle: EvaluationHandle) -> bool:
        if not self.cancellation:
            return False
        handle.status = EvaluationStatus.CANCELLED
        return True

    def detach(self, handle: EvaluationHandle) -> bool:
        if not self.detachment:
            return False
        self.detached.append(int(handle.request_id))
        handle._detached = True
        handle.status = EvaluationStatus.CANCELLED
        return True


class _MultiUpdateEvaluator(Evaluator):
    """Return several prepared updates from one collect call."""

    def __init__(self, build: Any) -> None:
        self._build = build
        self.submitted: list[EvaluationRequest] = []
        self.acknowledged: list[tuple[int, int]] = []
        self.ack_failures: dict[int, int] = {}
        self.cancellation = True
        self.detachment = False
        self.delivered: set[int] = set()

    def evaluate_batch(self, x: Any, problem: Problem) -> EvaluationResult:
        return SerialEvaluator().evaluate_batch(x, problem)

    def submit(self, request: EvaluationRequest, problem: Problem) -> EvaluationHandle:
        self.submitted.append(request)
        return EvaluationHandle(
            request.request_id,
            EvaluationStatus.PENDING,
            backend_token=(request, problem),
        )

    def collect(
        self, handle: EvaluationHandle, *, wait: bool = True
    ) -> list[EvaluationUpdate]:
        request, problem = handle.backend_token
        request_id = int(request.request_id)
        if request_id in self.delivered:
            return []
        updates = self._build(request, problem)
        self.delivered.add(request_id)
        if updates:
            handle._delivered_sequence = updates[-1].sequence
        return updates

    def acknowledge(self, handle: EvaluationHandle, sequence: int) -> None:
        request_id = int(handle.request_id)
        failures = self.ack_failures.get(request_id, 0)
        if failures:
            self.ack_failures[request_id] = failures - 1
            raise RuntimeError("ack did not reach backend")
        super().acknowledge(handle, sequence)
        self.acknowledged.append((request_id, sequence))

    def can_reattach(self, pending: Any) -> bool:
        return True

    def reattach(self, pending: Any, problem: Problem) -> EvaluationHandle:
        handle = EvaluationHandle(
            pending.request.request_id,
            EvaluationStatus.PENDING,
            backend_token=(pending.request, problem),
        )
        handle._delivered_sequence = pending.last_delivered_sequence
        handle._acknowledged_sequence = pending.last_acknowledged_sequence
        return handle

    def cancel(self, handle: EvaluationHandle) -> bool:
        return True


class _GatedEvaluator(Evaluator):
    """Deliver one completed block per collect call when enabled."""

    def __init__(self, evaluate: Any) -> None:
        self._evaluate = evaluate
        self.jobs: dict[int, tuple[EvaluationRequest, Problem]] = {}
        self.available = 0

    def evaluate_batch(self, x: Any, problem: Problem) -> EvaluationResult:
        return SerialEvaluator().evaluate_batch(x, problem)

    def submit(self, request: EvaluationRequest, problem: Problem) -> EvaluationHandle:
        self.jobs[int(request.request_id)] = (request, problem)
        return EvaluationHandle(
            request.request_id,
            EvaluationStatus.PENDING,
            backend_token=(request, problem),
        )

    def collect(
        self, handle: EvaluationHandle, *, wait: bool = True
    ) -> list[EvaluationUpdate]:
        if self.available <= 0:
            return []
        request, problem = handle.backend_token
        request_id = int(request.request_id)
        if request_id not in self.jobs:
            return []
        self.available -= 1
        result = self._evaluate(request, problem)
        result.candidate_ids = request.candidate_ids
        result.__post_init__()
        handle._delivered_sequence = 0
        return [
            EvaluationUpdate(
                request.request_id,
                EvaluationStatus.COMPLETED,
                request.candidate_ids,
                result,
                None,
                0,
            )
        ]

    def can_reattach(self, pending: Any) -> bool:
        return True

    def reattach(self, pending: Any, problem: Problem) -> EvaluationHandle:
        handle = EvaluationHandle(
            pending.request.request_id,
            EvaluationStatus.PENDING,
            backend_token=(pending.request, problem),
        )
        handle._delivered_sequence = pending.last_delivered_sequence
        handle._acknowledged_sequence = pending.last_acknowledged_sequence
        return handle

    def cancel(self, handle: EvaluationHandle) -> bool:
        return True


def _completed_update(request: EvaluationRequest, problem: Problem) -> EvaluationUpdate:
    ids = np.asarray(request.candidate_ids, dtype=np.int64)
    result = SerialEvaluator().evaluate_request(request, problem)
    result.candidate_ids = ids
    result.__post_init__()
    return EvaluationUpdate(
        request.request_id,
        EvaluationStatus.COMPLETED,
        ids,
        result,
        None,
        0,
    )


def _failed_update(request: EvaluationRequest, problem: Problem) -> EvaluationUpdate:
    del problem
    return EvaluationUpdate(
        request.request_id,
        EvaluationStatus.FAILED,
        np.empty(0, dtype=np.int64),
        None,
        EvaluationErrorInfo("Boom", "scripted failure"),
        0,
    )


def test_invalid_issues_register_nothing() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator)
    candidates = _Candidates([1, 2])

    with pytest.raises(ValidationError):
        ledger.issue(_ids([1]), candidates, owner="strategy", step=0)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValidationError):
        ledger.issue(_ids([1]), candidates, owner=_owner(), step=True)
    with pytest.raises(ValidationError):
        ledger.issue(_ids([1]), candidates, owner=_owner(), step=-1)
    with pytest.raises(ValidationError):
        EvaluationPlan(
            requests=(
                PlannedEvaluation(candidate_ids=np.asarray([1], dtype=np.int64)),
                PlannedEvaluation(candidate_ids=np.asarray([1], dtype=np.int64)),
            )
        )
    bad = EvaluationPlan(
        requests=(
            PlannedEvaluation(candidate_ids=np.asarray([1], dtype=np.int64)),
            PlannedEvaluation(
                candidate_ids=np.asarray([2], dtype=np.int64),
                metadata={"estimated_cost": -1.0},
            ),
        )
    )
    with pytest.raises(ValidationError):
        ledger.issue(bad, candidates, owner=_owner(), step=0)
    assert ledger._records == []
    assert ledger._waiting == []
    assert ledger._tickets == []
    assert ledger.poll() == []
    assert ledger.charged == 0

    with pytest.raises(EvaluationProtocolError):
        _ledger(evaluator, max_reserved_fe=1).issue(
            _ids([1, 2]), candidates, owner=_owner(), step=0
        )
    with pytest.raises(EvaluationProtocolError):
        _ledger(evaluator, max_reserved_cost=1.0).issue(
            EvaluationPlan.of([1, 2], metadata={"estimated_cost": 2.0}),
            candidates,
            owner=_owner(),
            step=0,
        )
    with pytest.raises(BudgetExhaustedError):
        _ledger(evaluator, hard_max_fe=1).hold_budget(2)
    assert evaluator.submitted == []


def test_submit_records_the_charge_and_attempt_before_the_backend_call() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator)
    evaluator.ledger = ledger

    ticket = ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)

    assert evaluator.submit_observations == [
        (2, evaluator.submitted[0].metadata["external_id"], 0)
    ]
    assert ticket.requests[0].charged_before == 0
    assert ticket.requests[0].charged_after == 2
    assert [request.candidate_ids.tolist() for request in evaluator.submitted] == [
        [1, 2]
    ]


def test_a_rejected_submit_charges_the_attempt_and_cancels_the_rest() -> None:
    evaluator = _ScriptedEvaluator()
    evaluator.reject_requests.add(2)
    ledger = _ledger(evaluator, max_pending=3)

    with pytest.raises(RuntimeError) as failure:
        ledger.issue(
            _ids([1], [2], [3]), _Candidates([1, 2, 3]), owner=_owner(), step=0
        )

    ticket = _failure_ticket(failure.value)
    assert ledger._tickets[-1] is ticket
    assert ledger.charged == 2
    assert [request.candidate_ids.tolist() for request in evaluator.submitted] == [[1]]
    assert evaluator.cancelled == [1]
    arrivals = ledger.poll()
    assert [
        (arrival.size, arrival.final, arrival.rows_charged) for arrival in arrivals
    ] == [(0, True, True), (0, True, True), (0, True, False)]
    assert [arrival.charged_after - arrival.charged_before for arrival in arrivals] == [
        1,
        1,
        0,
    ]
    assert [request.state.value for request in ticket.requests] == [
        "unknown",
        "unknown",
        "closed",
    ]
    assert ticket.settled


def test_a_rejected_submit_without_rollback_keeps_earlier_requests_live() -> None:
    evaluator = _ScriptedEvaluator()
    evaluator.rollback = False
    evaluator.reject_requests.add(2)
    ledger = _ledger(evaluator, max_pending=2)

    with pytest.raises(RuntimeError) as failure:
        ledger.issue(_ids([1], [2]), _Candidates([1, 2]), owner=_owner(), step=0)

    ticket = _failure_ticket(failure.value)
    assert ledger.charged == 2
    assert [request.state.value for request in ticket.requests] == ["live", "unknown"]
    assert [request.candidate_ids.tolist() for request in evaluator.submitted] == [[1]]
    assert evaluator.cancelled == []

    evaluator.available = 1
    assert [arrival.size for arrival in ledger.poll()] == [0]
    arrivals = ledger.poll()
    assert [arrival.size for arrival in arrivals] == [1]
    assert arrivals[0].request_index == 0
    assert ticket.settled


def test_a_rejected_submit_of_one_ticket_leaves_the_other_ticket_running() -> None:
    evaluator = _ScriptedEvaluator()
    evaluator.reject_requests.add(4)
    ledger = _ledger(evaluator, max_pending=2)
    candidates = _Candidates([1, 2, 3, 7, 9])
    before = ledger.issue(_ids([9]), candidates, owner=Position.parse("before"), step=0)
    first = ledger.issue(_ids([1], [2]), candidates, owner=_owner(), step=0)
    second = ledger.issue(_ids([7]), candidates, owner=Position.parse("other"), step=0)
    assert [request.candidate_ids.tolist() for request in evaluator.submitted] == [
        [9],
        [1],
    ]

    evaluator.available = 2
    with pytest.raises(RuntimeError) as failure:
        ledger.poll()

    assert _failure_ticket(failure.value) is second
    assert evaluator.cancelled == []
    assert ledger.charged == 4
    assert [request.state.value for request in first.requests] == ["closed", "live"]
    assert [request.state.value for request in second.requests] == ["unknown"]
    assert before.settled


def test_a_failed_cleanup_of_a_started_submission_is_fatal() -> None:
    class NoStop(_ScriptedEvaluator):
        def cancel(self, handle: EvaluationHandle) -> bool:
            return False

        def detach(self, handle: EvaluationHandle) -> bool:
            return False

    evaluator = NoStop()
    evaluator.reject_requests.add(2)
    ledger = _ledger(evaluator, max_pending=3)

    with pytest.raises(RuntimeError):
        ledger.issue(_ids([1], [2]), _Candidates([1, 2]), owner=_owner(), step=0)
    assert ledger.fatal
    with pytest.raises(EvaluationFatalError):
        ledger.poll()
    assert ledger.export_state()["fatal"] is not None


def test_collect_errors_leave_the_submission_live_and_collected_again() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator, max_pending=1)
    ticket = ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)
    evaluator.collect_errors.append(OSError("transient transport error"))

    with pytest.raises(OSError):
        ledger.poll()

    assert ledger.charged == 1
    assert len(ledger._live) == 1
    assert len(evaluator.submitted) == 1
    assert not ticket.settled

    evaluator.available = 1
    arrivals = ledger.poll()
    assert [arrival.size for arrival in arrivals] == [1]
    assert ticket.settled


def test_a_failing_poll_returns_its_applied_arrivals_on_the_next_poll() -> None:
    evaluator = _ScriptedEvaluator()
    evaluator.ack_failures[2] = 1
    ledger = _ledger(evaluator, max_pending=2)
    ticket = ledger.issue(_ids([1], [2]), _Candidates([1, 2]), owner=_owner(), step=0)
    evaluator.available = 2

    with pytest.raises(RuntimeError):
        ledger.poll()
    assert len(ledger._pending_delivery) == 2
    with pytest.raises(CheckpointError):
        ledger.export_state()

    arrivals = ledger.poll()
    assert [arrival.size for arrival in arrivals] == [1, 1]
    assert [int(arrival.request_id) for arrival in arrivals] == [1, 2]
    assert ticket.requests[1].state.value == "settled-open"


def test_a_malformed_update_stops_the_cycle() -> None:
    class Wide(_ScriptedEvaluator):
        def _result(
            self, request: EvaluationRequest, ids: np.ndarray, problem: Problem
        ) -> EvaluationResult:
            result = super()._result(request, ids, problem)
            if int(request.request_id) == 1:
                result.f = np.repeat(result.f, 2, axis=1)
                result.__post_init__()
            return result

    evaluator = Wide()
    ledger = _ledger(evaluator, max_pending=2)
    ticket = ledger.issue(_ids([1], [2]), _Candidates([1, 2]), owner=_owner(), step=0)
    evaluator.available = 2

    with pytest.raises(EvaluationProtocolError):
        ledger.poll()

    assert ledger.fatal
    assert ticket.requests[0].applied_sequence == -1
    assert ticket.requests[1].applied_sequence == -1
    assert evaluator.acknowledged == []
    with pytest.raises(EvaluationFatalError):
        ledger.poll()


def test_incompatible_result_channels_are_fatal_before_state_advances() -> None:
    class Wide(_ScriptedEvaluator):
        def _result(
            self, request: EvaluationRequest, ids: np.ndarray, problem: Problem
        ) -> EvaluationResult:
            result = super()._result(request, ids, problem)
            result.f = np.repeat(result.f, 2, axis=1)
            result.__post_init__()
            return result

    evaluator = Wide()
    ledger = _ledger(evaluator)
    ticket = ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)
    evaluator.available = 1

    with pytest.raises(EvaluationProtocolError):
        ledger.poll()
    assert ledger.fatal
    with pytest.raises(EvaluationFatalError) as failure:
        ledger.poll()
    assert isinstance(failure.value.__cause__, EvaluationProtocolError)
    assert not ticket.settled
    state = ledger.export_state()
    assert state["fatal"] is not None
    assert state["records"][0]["applied_sequence"] == -1
    with pytest.raises(EvaluationFatalError):
        _restore(state, evaluator, _problem())


def test_a_sequence_gap_is_fatal() -> None:
    class Gapped(_ScriptedEvaluator):
        def collect(self, handle: EvaluationHandle, *, wait: bool = True):
            request, problem = handle.backend_token
            ids = np.asarray(request.candidate_ids, dtype=np.int64)
            return [
                EvaluationUpdate(
                    request.request_id,
                    EvaluationStatus.COMPLETED,
                    ids,
                    self._result(request, ids, problem),
                    None,
                    5,
                )
            ]

    evaluator = Gapped()
    ledger = _ledger(evaluator)
    ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)
    evaluator.available = 1

    with pytest.raises(EvaluationProtocolError):
        ledger.poll()
    assert ledger.fatal


def test_a_differing_redelivery_of_an_applied_sequence_is_fatal() -> None:
    class Diverging(_ScriptedEvaluator):
        def __init__(self) -> None:
            super().__init__()
            self.rounds = 0

        def collect(self, handle: EvaluationHandle, *, wait: bool = True):
            if self.available <= 0:
                return []
            self.available -= 1
            self.rounds += 1
            request, problem = handle.backend_token
            ids = np.asarray(request.candidate_ids[:1], dtype=np.int64)
            result = self._result(request, ids, problem)
            result.f = result.f + float(self.rounds)
            result.__post_init__()
            handle._delivered_sequence = 0
            return [
                EvaluationUpdate(
                    request.request_id,
                    EvaluationStatus.PARTIAL,
                    ids,
                    result,
                    None,
                    0,
                )
            ]

    evaluator = Diverging()
    ledger = _ledger(evaluator)
    ticket = ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)
    evaluator.available = 1
    assert [arrival.size for arrival in ledger.poll()] == [1]
    evaluator.available = 1
    with pytest.raises(EvaluationProtocolError):
        ledger.poll()
    assert ledger.fatal
    assert len(ticket.requests[0].arrivals) == 1


def test_a_partial_block_advances_the_applied_and_acknowledged_sequences() -> None:
    evaluator = _ScriptedEvaluator()
    evaluator.steps[1] = [("partial", 1)]
    ledger = _ledger(evaluator)
    ticket = ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)
    evaluator.available = 1

    arrivals = ledger.poll()

    assert [arrival.size for arrival in arrivals] == [1]
    request = ticket.requests[0]
    assert request.applied_sequence == 0
    assert request.acknowledged_sequence == 0
    assert request.state.value == "live"


def test_a_terminal_acknowledgment_closes_the_request_and_frees_the_slot() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator, max_pending=1)
    first = ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)
    second = ledger.issue(_ids([2]), _Candidates([2]), owner=_owner(), step=1)
    assert len(evaluator.submitted) == 1
    evaluator.available = 10

    arrivals = ledger.poll()

    assert [arrival.size for arrival in arrivals] == [1, 1]
    assert first.settled and second.settled
    assert (1, 0) in evaluator.acknowledged
    assert (2, 0) in evaluator.acknowledged
    assert ledger._live == []


def test_a_failed_terminal_acknowledgment_waits_for_a_redelivery() -> None:
    evaluator = _RepeatingEvaluator(_completed_update)
    evaluator.ack_failures[1] = 1
    ledger = _ledger(evaluator, max_pending=1)
    first = ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)
    ledger.issue(_ids([2]), _Candidates([2]), owner=_owner(), step=1)

    with pytest.raises(RuntimeError):
        ledger.poll()
    request = first.requests[0]
    assert request.state.value == "settled-open"
    assert request.applied_sequence == 0
    assert request.acknowledged_sequence == -1
    assert len(ledger._live) == 1
    assert len(evaluator.submitted) == 1

    arrivals = ledger.poll()
    assert [arrival.size for arrival in arrivals] == [1]
    assert request.state.value == "settled-open"
    assert [arrival.size for arrival in ledger.poll()] == [1]
    assert request.state.value == "closed"
    assert (1, 0) in evaluator.acknowledged
    assert ledger._live == []
    assert ledger.poll() == []


def test_a_multi_update_collect_stops_after_a_failed_ack() -> None:
    def build(request: EvaluationRequest, problem: Problem) -> list[EvaluationUpdate]:
        ids = np.asarray(request.candidate_ids, dtype=np.int64)
        partial = self_result(request, problem, ids[:1], EvaluationStatus.PARTIAL, 0)
        final = self_result(request, problem, ids[1:], EvaluationStatus.COMPLETED, 1)
        return [partial, final]

    def self_result(
        request: EvaluationRequest,
        problem: Problem,
        ids: np.ndarray,
        status: EvaluationStatus,
        sequence: int,
    ) -> EvaluationUpdate:
        rows = [int(np.flatnonzero(request.candidate_ids == value)[0]) for value in ids]
        nested = EvaluationRequest(
            request.request_id,
            ids,
            request.payload.take(np.asarray(rows, dtype=np.intp)),
            request.outputs,
            request.metadata,
        )
        result = SerialEvaluator().evaluate_request(nested, problem)
        result.candidate_ids = ids
        result.__post_init__()
        return EvaluationUpdate(request.request_id, status, ids, result, None, sequence)

    evaluator = _MultiUpdateEvaluator(build)
    evaluator.ack_failures[1] = 1
    ledger = _ledger(evaluator, max_pending=2)
    ticket = ledger.issue(
        _ids([1, 2], [3]), _Candidates([1, 2, 3]), owner=_owner(), step=0
    )

    with pytest.raises(RuntimeError):
        ledger.poll()

    first, second = ticket.requests
    assert first.applied_sequence == 0
    assert first.acknowledged_sequence == -1
    assert first.state.value == "live"
    assert second.applied_sequence == 1
    assert second.state.value == "closed"
    assert (2, 0) in evaluator.acknowledged


class _AttemptScript(_ScriptedEvaluator):
    """Deliver the first attempt's blocks, then complete retries."""

    def __init__(self) -> None:
        super().__init__()
        self.rounds = 0
        self.attempts: list[tuple[int, tuple[tuple[int, int], ...]]] = []

    def submit(self, request: EvaluationRequest, problem: Problem) -> EvaluationHandle:
        self.attempts.append(
            (int(request.metadata.get("attempt", 0)), tuple(self.acknowledged))
        )
        return super().submit(request, problem)

    def collect(self, handle: EvaluationHandle, *, wait: bool = True):
        if self.available <= 0:
            return []
        self.available -= 1
        request, problem = handle.backend_token
        ids = np.asarray(request.candidate_ids, dtype=np.int64)
        if int(request.metadata.get("attempt", 0)) == 0:
            if self.rounds == 0:
                self.rounds = 1
                handle._delivered_sequence = 0
                return [
                    EvaluationUpdate(
                        request.request_id,
                        EvaluationStatus.FAILED,
                        ids,
                        None,
                        EvaluationErrorInfo("Boom", "failed without values"),
                        0,
                    )
                ]
            handle._delivered_sequence = 1
            return [
                EvaluationUpdate(
                    request.request_id,
                    EvaluationStatus.COMPLETED,
                    ids,
                    self._result(request, ids, problem),
                    None,
                    1,
                )
            ]
        result = self._result(request, ids, problem)
        handle._delivered_sequence = 0
        return [
            EvaluationUpdate(
                request.request_id,
                EvaluationStatus.COMPLETED,
                ids,
                result,
                None,
                0,
            )
        ]


def test_a_retry_is_submitted_only_after_the_failed_block_is_acknowledged() -> None:
    evaluator = _AttemptScript()
    ledger = _ledger(evaluator, retry_limit=1)
    ticket = ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)
    evaluator.available = 10

    ledger.poll()

    assert evaluator.attempts == [(0, ()), (1, ((1, 0),))]
    assert [arrival.size for arrival in ticket.requests[0].arrivals] == [0, 2]
    assert ticket.settled
    assert ledger.charged == 4


def test_a_failed_block_with_rows_but_no_values_retries_every_row() -> None:
    evaluator = _AttemptScript()
    ledger = _ledger(evaluator, retry_limit=1)
    ticket = ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)
    evaluator.available = 10

    ledger.poll()

    assert len(evaluator.attempts) == 2
    assert evaluator.attempts[1][0] == 1
    assert [request.candidate_ids.tolist() for request in evaluator.submitted] == [
        [1, 2],
        [1, 2],
    ]
    assert ticket.settled
    assert ticket.requests[0].arrivals[0].size == 0


def test_a_full_retry_costs_the_original_estimate() -> None:
    evaluator = _AttemptScript()
    ledger = _ledger(evaluator, max_reserved_cost=0.1, retry_limit=1)
    rows = np.arange(1, 12, dtype=np.int64)
    ticket = ledger.issue(
        EvaluationPlan.of(rows, metadata={"estimated_cost": 0.1}),
        _Candidates(rows),
        owner=_owner(),
        step=0,
    )
    evaluator.available = 10

    ledger.poll()

    assert len(evaluator.attempts) == 2
    assert ticket.settled
    assert ledger.charged == 22


def test_a_terminal_failure_without_a_retry_stays_charged_and_closes() -> None:
    evaluator = _ScriptedEvaluator()
    evaluator.steps[1] = [("fail", 0)]
    ledger = _ledger(evaluator)
    ticket = ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)
    evaluator.available = 1

    arrivals = ledger.poll()

    assert [arrival.size for arrival in arrivals] == [0]
    assert arrivals[0].final
    assert arrivals[0].rows_charged
    assert arrivals[0].charged_before == 0
    assert arrivals[0].charged_after == 1
    assert ticket.settled
    assert ticket.requests[0].state.value == "closed"
    assert ledger.charged == 1
    assert ledger._live == []


def test_a_timeout_that_cancels_or_detaches_marks_the_request_unknown() -> None:
    evaluator = _SilentEvaluator()
    ledger = _ledger(evaluator, timeout=0.0)
    ticket = ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)
    evaluator.cancelled.clear()

    arrivals = ledger.poll()

    assert [arrival.size for arrival in arrivals] == [0]
    assert arrivals[0].final
    assert arrivals[0].error is not None
    assert arrivals[0].error.error_type == "Timeout"
    assert arrivals[0].rows_charged
    assert ledger.charged == 2
    assert ticket.settled
    assert ticket.requests[0].state.value == "unknown"
    assert ledger._live == []
    assert ledger.poll() == []
    assert evaluator.cancelled == [1]


def test_a_result_without_a_completion_time_is_collected_before_a_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr("saealib.execution._ledger.time.monotonic", lambda: clock.now)
    evaluator = _ScriptedEvaluator()
    evaluator.steps[1] = [("partial", 1)]
    ledger = _ledger(evaluator, timeout=0.1)
    ticket = ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)
    require(ticket.requests[0].handle).started_at = 0.0
    evaluator.available = 1
    clock.now = 1.0

    arrivals = ledger.poll()

    assert [(arrival.size, arrival.final) for arrival in arrivals] == [
        (1, False),
        (0, True),
    ]
    assert arrivals[1].block_status is EvaluationStatus.CANCELLED
    assert arrivals[1].error is not None
    assert arrivals[1].error.error_type == "Timeout"
    assert evaluator.cancelled == [1]
    assert ticket.settled


def test_a_completed_request_collected_after_its_timeout_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr("saealib.execution._ledger.time.monotonic", lambda: clock.now)
    evaluator = _ScriptedEvaluator()
    evaluator.completion_times = {1: 0.05}
    ledger = _ledger(evaluator, timeout=0.1)
    ticket = ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)
    require(ticket.requests[0].handle).started_at = 0.0
    evaluator.available = 1
    clock.now = 1.0

    arrivals = ledger.poll()

    assert [arrival.size for arrival in arrivals] == [1]
    assert arrivals[0].final
    assert arrivals[0].block_status is EvaluationStatus.COMPLETED
    assert evaluator.cancelled == []
    assert ticket.settled


def test_a_settled_request_times_out_by_its_recorded_completion_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr("saealib.execution._ledger.time.monotonic", lambda: clock.now)
    evaluator = _ScriptedEvaluator()
    evaluator.completion_times = {1: 0.05}
    evaluator.ack_failures[1] = 1
    ledger = _ledger(evaluator, timeout=0.1)
    ticket = ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)
    require(ticket.requests[0].handle).started_at = 0.0
    evaluator.available = 1

    with pytest.raises(RuntimeError):
        ledger.poll()
    assert [arrival.size for arrival in ledger.poll()] == [1]
    request = ticket.requests[0]
    assert request.state.value == "settled-open"

    clock.now = 1.0

    assert ledger.poll() == []
    assert request.state.value == "settled-open"
    assert evaluator.cancelled == []


@pytest.mark.parametrize("completed_at", [0.1, 0.2])
def test_a_terminal_result_completed_at_or_after_its_timeout_is_timed_out(
    monkeypatch: pytest.MonkeyPatch,
    completed_at: float,
) -> None:
    def poll_completion(at: float) -> tuple[Any, Any, list[Any]]:
        clock = SimpleNamespace(now=0.0)
        monkeypatch.setattr(
            "saealib.execution._ledger.time.monotonic", lambda: clock.now
        )
        evaluator = _ScriptedEvaluator()
        evaluator.completion_times = {1: at}
        ledger = _ledger(evaluator, timeout=0.1)
        ticket = ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)
        require(ticket.requests[0].handle).started_at = 0.0
        evaluator.available = 1
        clock.now = 1.0
        return evaluator, ticket, ledger.poll()

    timely_evaluator, timely_ticket, timely_arrivals = poll_completion(0.05)
    assert [arrival.size for arrival in timely_arrivals] == [1]
    assert timely_arrivals[0].final
    assert timely_arrivals[0].block_status is EvaluationStatus.COMPLETED
    assert timely_evaluator.cancelled == []
    assert timely_ticket.settled

    evaluator, ticket, arrivals = poll_completion(completed_at)

    assert [arrival.size for arrival in arrivals] == [0]
    assert arrivals[0].final
    assert arrivals[0].block_status is EvaluationStatus.CANCELLED
    assert arrivals[0].error is not None
    assert arrivals[0].error.error_type == "Timeout"
    assert evaluator.cancelled == [1]
    assert ticket.settled


def test_a_timeout_that_cannot_be_stopped_is_fatal_and_keeps_the_reservation() -> None:
    class Refuses(_ScriptedEvaluator):
        def cancel(self, handle: EvaluationHandle) -> bool:
            return False

        def detach(self, handle: EvaluationHandle) -> bool:
            return False

    evaluator = Refuses()
    ledger = _ledger(evaluator, timeout=0.0)
    ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)

    with pytest.raises(EvaluationFatalError):
        ledger.poll()
    assert ledger.fatal
    assert ledger.charged == 1
    assert len(ledger._live) == 1
    state = ledger.export_state()
    assert state["fatal"] is not None
    with pytest.raises(EvaluationFatalError):
        _restore(state, evaluator, _problem())


def test_a_settled_open_final_request_closes_through_the_timeout() -> None:
    evaluator = _RepeatingEvaluator(_completed_update)
    evaluator.ack_failures[1] = 1
    ledger = _ledger(evaluator, timeout=1.0)
    ticket = ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)

    with pytest.raises(RuntimeError):
        ledger.poll()
    assert [arrival.size for arrival in ledger.poll()] == [1]
    request = ticket.requests[0]
    assert request.state.value == "settled-open"
    assert request.handle is not None
    assert request.handle.started_at is not None
    request.handle.started_at -= 2.0

    assert ledger.poll() == []
    assert request.state.value == "closed"
    assert ticket.settled
    assert ledger._live == []


def test_a_settled_open_request_with_a_pending_retry_emits_a_final_on_timeout() -> None:
    evaluator = _RepeatingEvaluator(_failed_update)
    evaluator.ack_failures[1] = 1
    ledger = _ledger(evaluator, retry_limit=1, timeout=1.0)
    ticket = ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)

    with pytest.raises(RuntimeError):
        ledger.poll()
    assert [arrival.final for arrival in ledger.poll()] == [False]
    request = ticket.requests[0]
    assert request.state.value == "settled-open"
    assert not request.final_produced
    assert request.handle is not None
    assert request.handle.started_at is not None
    request.handle.started_at -= 2.0
    evaluator.silent = True

    arrivals = ledger.poll()

    assert [arrival.size for arrival in arrivals] == [0]
    assert arrivals[0].final
    assert arrivals[0].error is not None
    assert arrivals[0].error.error_type == "Timeout"
    assert [arrival.rows_charged for arrival in arrivals] == [True]
    assert request.state.value == "unknown"
    assert ticket.settled
    assert ledger._live == []


def test_cancelling_a_waiting_request_has_no_charge() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator, max_pending=1)
    ticket = ledger.issue(_ids([1], [2]), _Candidates([1, 2]), owner=_owner(), step=0)
    assert len(evaluator.submitted) == 1

    ledger.cancel(ticket)

    arrivals = ledger.poll()
    assert [(arrival.size, arrival.rows_charged) for arrival in arrivals] == [
        (0, True),
        (0, False),
    ]
    assert [arrival.charged_after - arrival.charged_before for arrival in arrivals] == [
        1,
        0,
    ]
    assert [arrival.final for arrival in arrivals] == [True, True]
    assert [request.state.value for request in ticket.requests] == [
        "unknown",
        "closed",
    ]
    assert ticket.settled
    assert ledger.charged == 1


def test_cancelling_a_live_request_releases_when_only_detach_succeeds() -> None:
    evaluator = _ScriptedEvaluator()
    evaluator.cancellation = False
    evaluator.detachment = True
    ledger = _ledger(evaluator, max_pending=1)
    ticket = ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)

    ledger.cancel(ticket)

    assert evaluator.detached == [1]
    assert ticket.settled
    arrivals = ledger.poll()
    assert [(arrival.size, arrival.final) for arrival in arrivals] == [(0, True)]
    assert ledger.charged == 1


def test_cancelling_a_live_request_that_cannot_be_stopped_keeps_it_live() -> None:
    evaluator = _ScriptedEvaluator()
    evaluator.cancellation = False
    ledger = _ledger(evaluator, max_pending=1)
    ticket = ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)

    ledger.cancel(ticket)

    assert ticket.requests[0].state.value == "live"
    assert not ticket.settled
    evaluator.available = 1
    arrivals = ledger.poll()
    assert [arrival.size for arrival in arrivals] == [1]
    assert ticket.settled
    assert ledger.charged == 1


def test_cancel_and_detach_exceptions_count_as_refusal() -> None:
    class Raising(_ScriptedEvaluator):
        def cancel(self, handle: EvaluationHandle) -> bool:
            raise RuntimeError("cancel refused")

        def detach(self, handle: EvaluationHandle) -> bool:
            raise RuntimeError("detach refused")

    evaluator = Raising()
    ledger = _ledger(evaluator, max_pending=1)
    ticket = ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)

    ledger.cancel(ticket)

    assert ticket.requests[0].state.value == "live"
    assert not ticket.settled
    evaluator.available = 1
    assert [arrival.size for arrival in ledger.poll()] == [1]


def test_cancelling_a_settled_open_request_with_a_pending_retry_emits_a_final() -> None:
    evaluator = _RepeatingEvaluator(_failed_update)
    evaluator.ack_failures[1] = 1
    ledger = _ledger(evaluator, retry_limit=1)
    ticket = ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)

    with pytest.raises(RuntimeError):
        ledger.poll()
    assert [arrival.final for arrival in ledger.poll()] == [False]
    request = ticket.requests[0]
    assert not request.final_produced

    ledger.cancel(ticket)

    arrivals = ledger.poll()
    assert [
        (arrival.size, arrival.final, arrival.rows_charged) for arrival in arrivals
    ] == [(0, True, True)]
    assert request.state.value == "unknown"
    assert ticket.settled
    assert ledger._live == []


def test_cancelling_a_settled_open_request_without_a_pending_retry_closes() -> None:
    evaluator = _RepeatingEvaluator(_completed_update)
    evaluator.ack_failures[1] = 1
    ledger = _ledger(evaluator)
    ticket = ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)

    with pytest.raises(RuntimeError):
        ledger.poll()
    assert [arrival.size for arrival in ledger.poll()] == [1]
    request = ticket.requests[0]
    assert request.state.value == "settled-open"

    ledger.cancel(ticket)

    assert ledger.poll() == []
    assert request.state.value == "closed"
    assert ticket.settled
    assert ledger._live == []


def test_cancelling_a_settled_open_request_that_cannot_be_stopped_leaves_it() -> None:
    evaluator = _RepeatingEvaluator(_completed_update)
    evaluator.ack_failures[1] = 1
    evaluator.cancellation = False
    evaluator.detachment = False
    ledger = _ledger(evaluator)
    ticket = ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)

    with pytest.raises(RuntimeError):
        ledger.poll()
    assert [arrival.size for arrival in ledger.poll()] == [1]

    ledger.cancel(ticket)

    assert ticket.requests[0].state.value == "settled-open"
    assert ledger._live == [ticket.requests[0]]


def test_the_pending_limit_serializes_submissions() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator, max_pending=1)
    first = ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)
    second = ledger.issue(_ids([2]), _Candidates([2]), owner=_owner(), step=1)

    assert len(evaluator.submitted) == 1
    assert not first.settled and not second.settled
    evaluator.available = 10
    arrivals = ledger.poll()
    assert [arrival.size for arrival in arrivals] == [1, 1]
    assert first.settled and second.settled


def test_the_reserved_row_limit_serializes_submissions() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator, max_pending=2, max_reserved_fe=1)
    ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)
    ledger.issue(_ids([2]), _Candidates([2]), owner=_owner(), step=1)

    assert len(evaluator.submitted) == 1
    assert ledger._reserved_rows() == 1
    evaluator.available = 10
    assert [arrival.size for arrival in ledger.poll()] == [1, 1]


def test_the_reserved_cost_limit_serializes_submissions() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator, max_pending=2, max_reserved_cost=1.0)
    ledger.issue(
        EvaluationPlan.of([1], metadata={"estimated_cost": 1.0}),
        _Candidates([1]),
        owner=_owner(),
        step=0,
    )
    ledger.issue(
        EvaluationPlan.of([2], metadata={"estimated_cost": 1.0}),
        _Candidates([2]),
        owner=_owner(),
        step=1,
    )

    assert len(evaluator.submitted) == 1
    assert ledger._reserved_cost() == pytest.approx(1.0)
    evaluator.available = 10
    assert [arrival.size for arrival in ledger.poll()] == [1, 1]


def test_a_rollback_capable_wave_never_exceeds_the_hard_budget() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator, hard_max_fe=5, max_pending=2)
    ticket = ledger.issue(
        _ids([1, 2, 3], [4, 5, 6]),
        _Candidates([1, 2, 3, 4, 5, 6]),
        owner=_owner(),
        step=0,
    )

    assert ledger.charged == 3 <= ledger.problem.hard_max_fe
    assert [request.candidate_ids.tolist() for request in evaluator.submitted] == [
        [1, 2, 3]
    ]
    arrivals = ledger.poll()
    assert [(arrival.size, arrival.budget_exhausted) for arrival in arrivals] == [
        (0, True)
    ]
    assert [request.state.value for request in ticket.requests] == ["live", "closed"]
    evaluator.available = 1
    assert [arrival.size for arrival in ledger.poll()] == [3]
    assert ticket.settled


def test_a_queued_request_refused_by_the_hard_budget_is_terminal() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator, hard_max_fe=1, max_pending=1)
    ticket = ledger.issue(
        _ids([1], [2]),
        _Candidates([1, 2]),
        owner=_owner(),
        step=0,
        terminal_on_failure=True,
    )
    arrivals = ledger.poll()
    assert [
        (arrival.size, arrival.final, arrival.budget_exhausted) for arrival in arrivals
    ] == [(0, True, True)]
    assert [request.state.value for request in ticket.requests] == ["live", "closed"]


def test_a_retry_cannot_spend_held_rows_and_release_returns_them() -> None:
    evaluator = _ScriptedEvaluator()
    evaluator.steps[1] = [("fail", 0)]
    ledger = _ledger(evaluator, hard_max_fe=4, retry_limit=1)
    hold = ledger.hold_budget(3)
    ticket = ledger.issue(
        _ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0, hold=hold
    )
    evaluator.available = 1

    arrivals = ledger.poll()

    assert ledger.charged == 2
    assert [arrival.budget_exhausted for arrival in arrivals] == [False, True]
    assert arrivals[-1].final
    assert ticket.settled

    ledger.release(hold)
    assert ledger._held_rows(ledger._record_for(ledger.problem)) == 0
    other = ledger.issue(_ids([3]), _Candidates([3]), owner=_owner(), step=1)
    evaluator.available = 1
    ledger.poll()
    assert other.settled
    assert ledger.charged == 3


def test_the_cost_comparison_is_exact_at_the_boundary() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator, max_pending=2, max_reserved_cost=0.3)
    ledger.issue(
        EvaluationPlan.of([1], metadata={"estimated_cost": 0.1}),
        _Candidates([1]),
        owner=_owner(),
        step=0,
    )
    ledger.issue(
        EvaluationPlan.of([2], metadata={"estimated_cost": 0.2}),
        _Candidates([2]),
        owner=_owner(),
        step=1,
    )

    assert math.fsum((0.1, 0.2)) > 0.3
    assert len(evaluator.submitted) == 1
    evaluator.available = 1
    assert [arrival.size for arrival in ledger.poll()] == [1]
    evaluator.available = 1
    assert [arrival.size for arrival in ledger.poll()] == [1]
    assert len(evaluator.submitted) == 2


def test_a_zero_row_request_skips_capacity_and_cost_checks() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator, max_reserved_cost=0.5)
    ticket = ledger.issue(
        EvaluationPlan.of(
            np.empty(0, dtype=np.int64), metadata={"estimated_cost": 1.0}
        ),
        None,
        owner=_owner(),
        step=0,
    )

    assert ticket.settled
    assert ledger.charged == 0
    assert evaluator.submitted == []
    arrivals = ledger.poll()
    assert len(arrivals) == 1
    assert arrivals[0].size == 0
    assert arrivals[0].final
    assert not arrivals[0].budget_exhausted
    assert not arrivals[0].rows_charged
    assert ledger.poll() == []


def test_a_budget_refusal_is_closed_and_uncharged() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator, hard_max_fe=1)
    first = ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)
    second = ledger.issue(_ids([2]), _Candidates([2]), owner=_owner(), step=1)

    assert ledger.charged == 1
    assert len(evaluator.submitted) == 1
    arrivals = ledger.poll()
    assert [(arrival.size, arrival.budget_exhausted) for arrival in arrivals] == [
        (0, True)
    ]
    assert not arrivals[0].rows_charged
    assert arrivals[0].final
    assert second.requests[0].state.value == "closed"
    assert second.settled
    evaluator.available = 1
    ledger.poll()
    assert first.settled
    assert ledger.charged == 1


def test_identity_covers_every_input_field() -> None:
    ledger = _ledger(SerialEvaluator())
    candidates = _Candidates([1, 2])

    def identity(plan: EvaluationPlan, pool: Any = candidates) -> tuple[Any, ...]:
        return ledger.identities(plan, pool, owner=_owner(), step=0)

    assert identity(EvaluationPlan.of([1], metadata={"config": ["ab"]})) != identity(
        EvaluationPlan.of([1], metadata={"config": ["a", "b"]})
    )
    assert identity(
        EvaluationPlan.of([1], metadata={"config": ["ab", "c"]})
    ) != identity(EvaluationPlan.of([1], metadata={"config": ["a", "bc"]}))
    assert identity(
        EvaluationPlan.of([1], metadata={"config": {"a": "bS"}})
    ) != identity(EvaluationPlan.of([1], metadata={"config": {"aSb": ""}}))
    assert identity(EvaluationPlan.of([1], metadata={"config": [1]})) != identity(
        EvaluationPlan.of([1], metadata={"config": (1,)})
    )
    assert identity(EvaluationPlan.of([1], metadata={"a": 1})) != identity(
        EvaluationPlan.of([1], metadata={"a": 2})
    )
    assert identity(EvaluationPlan.of([1], fidelity=1)) != identity(
        EvaluationPlan.of([1], fidelity=2)
    )
    assert identity(_ids([1])) != identity(_ids([1, 2]))
    assert identity(_ids([1, 2])) != identity(_ids([2, 1]))
    same_id_other_genome = SimpleNamespace(
        ids=np.asarray([1], dtype=np.int64),
        genomes=DenseVectorBatch(np.asarray([[1.0, 5.0]])),
    )
    assert identity(_ids([1])) != identity(_ids([1]), same_id_other_genome)
    assert identity(_ids([1])) != identity(
        _ids([2]),
        SimpleNamespace(
            ids=np.asarray([2], dtype=np.int64),
            genomes=DenseVectorBatch(np.asarray([[2.0, 0.0]])),
        ),
    )
    assert identity(EvaluationPlan.of([1])) == identity(EvaluationPlan.of([1]))


def test_lookup_returns_every_unpublished_record_in_issue_order() -> None:
    ledger = _ledger(SerialEvaluator())
    candidates = _Candidates([1])
    plan = _ids([1])
    first = ledger.issue(plan, candidates, owner=_owner(), step=0)
    second = ledger.issue(plan, candidates, owner=_owner(), step=0)
    identity = first.requests[0].identity
    assert identity is not None
    assert second.requests[0].identity == identity

    assert ledger.lookup(identity) == [first.requests[0], second.requests[0]]
    ledger.poll()
    assert ledger.lookup(identity) == [first.requests[0], second.requests[0]]

    ledger.publish(ledger._delivered_serial, step=0)
    assert ledger.lookup(identity) == []
    assert ledger.lookup(None) == []


def test_adopt_moves_the_record_to_the_new_ticket() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator)
    candidates = _Candidates([1])
    original = ledger.issue(_ids([1]), candidates, owner=_owner(), step=0)
    record = original.requests[0]
    assert ledger.lookup(record.identity) == [record]

    ledger.mark_left_behind(0)
    adopted = ledger.issue(_ids([1]), candidates, owner=_owner(), step=0, adopt=record)

    assert original.requests == []
    assert adopted.requests == [record]
    assert record.ticket is adopted
    assert record.plan_serial == adopted.plan_serial
    assert len(evaluator.submitted) == 1
    assert ledger.charged == 1

    state = ledger.export_state()
    assert state["records"][0]["key"] == [0, "strategy", 1]
    restored = _restore(state, evaluator, _problem())
    assert adopted.key in restored._tickets_by_key

    ledger.cancel(original)
    assert record.state.value == "live"
    evaluator.available = 1
    arrivals = ledger.poll()
    assert [arrival.size for arrival in arrivals] == [1]
    assert arrivals[0].ticket is adopted


def test_adopting_a_terminal_record_keeps_the_flag_on_the_new_ticket() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator)
    candidates = _Candidates([1])
    original = ledger.issue(
        _ids([1]), candidates, owner=_owner(), step=0, terminal_on_failure=True
    )
    record = original.requests[0]

    ledger.mark_left_behind(0)
    adopted = ledger.issue(_ids([1]), candidates, owner=_owner(), step=0, adopt=record)

    assert original.terminal_on_failure is True
    assert adopted.terminal_on_failure is True


def test_adopting_a_record_with_different_inputs_raises() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator)
    candidates = _Candidates([1, 2])
    original = ledger.issue(_ids([1]), candidates, owner=_owner(), step=0)
    record = original.requests[0]

    ledger.mark_left_behind(0)
    with pytest.raises(ValidationError):
        ledger.issue(_ids([2]), candidates, owner=_owner(), step=0, adopt=record)
    assert ledger.charged == 1
    assert record.ticket is original


def test_plan_serials_survive_other_steps_until_publication() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator)
    candidates = _Candidates([1, 2])
    empty = ledger.issue(EvaluationPlan(), None, owner=_owner(), step=0)
    other = ledger.issue(_ids([1]), candidates, owner=Position.parse("other"), step=1)
    evaluator.available = 1
    ledger.poll()

    again = ledger.issue(_ids([2]), candidates, owner=_owner(), step=0)

    assert empty.key == (0, "strategy", 0)
    assert other.key == (1, "other", 0)
    assert again.key == (0, "strategy", 1)

    ledger.publish(ledger._delivered_serial, step=0)
    with pytest.raises(ValidationError):
        ledger.issue(_ids([1]), candidates, owner=_owner(), step=0)


def test_ticket_keys_count_plans_per_owner_and_step() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator)
    candidates = _Candidates([1])
    plan = _ids([1])
    first = ledger.issue(plan, candidates, owner=_owner(), step=0)
    second = ledger.issue(plan, candidates, owner=_owner(), step=0)
    other = ledger.issue(plan, candidates, owner=Position.parse("algorithm"), step=0)
    later = ledger.issue(plan, candidates, owner=_owner(), step=1)

    assert first.key == (0, "strategy", 0)
    assert second.key == (0, "strategy", 1)
    assert other.key == (0, "algorithm", 0)
    assert later.key == (1, "strategy", 0)


@pytest.mark.parametrize("synchronous", [True, False])
def test_published_steps_do_not_grow_records_tickets_or_export(
    synchronous: bool,
) -> None:
    def run(step_count: int) -> tuple[int, int, dict[str, int]]:
        evaluator: Evaluator = (
            SerialEvaluator() if synchronous else _ScriptedEvaluator()
        )
        ledger = _ledger(evaluator)
        candidates = _Candidates([1])
        for step in range(step_count):
            ledger.issue(_ids([1]), candidates, owner=_owner(), step=step)
            if isinstance(evaluator, _ScriptedEvaluator):
                evaluator.available = 1
            arrivals = ledger.poll()
            assert len(arrivals) == 1
            ledger.publish(arrivals[0].serial, step=step)
        image = ledger.export_state()
        return (
            len(ledger._records),
            len(ledger._tickets),
            {key: len(image[key]) for key in ("records", "log", "plan_serials")},
        )

    assert run(20) == run(1)


def test_publishing_a_later_step_retires_every_step_below_it() -> None:
    ledger = _ledger(SerialEvaluator())

    ledger.publish(0, step=5)
    with pytest.raises(ValidationError):
        ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=2)

    ledger.publish(0, step=2)
    ledger.publish(0, step=7)
    for step in (0, 5, 6, 7):
        with pytest.raises(ValidationError):
            ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=step)


def test_a_cancelled_ticket_submits_nothing_more() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator, max_pending=1, retry_limit=1)
    ticket = ledger.issue(_ids([1], [2]), _Candidates([1, 2]), owner=_owner(), step=0)
    assert [request.candidate_ids.tolist() for request in evaluator.submitted] == [[1]]

    ledger.cancel(ticket)
    evaluator.available = 5
    ledger.poll()

    assert [request.candidate_ids.tolist() for request in evaluator.submitted] == [[1]]
    assert [request.state.value for request in ticket.requests] == ["unknown", "closed"]
    assert ledger.charged == 1


def test_a_cancelled_ticket_makes_no_physical_retry() -> None:
    evaluator = _ScriptedEvaluator()
    evaluator.steps[1] = [("fail", 0)]
    ledger = _ledger(evaluator, retry_limit=1)
    ticket = ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)
    ledger.cancel(ticket)
    evaluator.available = 5
    ledger.poll()

    assert len(evaluator.submitted) == 1
    assert ledger.charged == 2


def test_a_released_ticket_submits_nothing_more_and_keeps_delivering() -> None:
    evaluator = _ScriptedEvaluator()
    evaluator.steps[1] = [("partial", 1), ("complete", 0)]
    ledger = _ledger(evaluator, max_pending=1)
    ticket = ledger.issue(
        _ids([1, 2], [3]), _Candidates([1, 2, 3]), owner=_owner(), step=0
    )
    evaluator.available = 1
    first = ledger.poll()
    assert [arrival.size for arrival in first] == [1]
    ledger.release_ticket(ticket)
    evaluator.available = 5
    released = ledger.poll()
    second = ledger.poll()

    assert len(evaluator.submitted) == 1
    assert [arrival.size for arrival in released] == [0]
    assert [arrival.size for arrival in second] == [1]
    assert ticket.complete
    assert ledger.charged == 2


def test_cancelling_a_settled_ticket_releases_its_handle() -> None:
    class Unacknowledged(_ScriptedEvaluator):
        def acknowledge(self, handle: EvaluationHandle, sequence: int) -> None:
            raise RuntimeError("acknowledgement refused")

    evaluator = Unacknowledged()
    ledger = _ledger(evaluator)
    ticket = ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)
    evaluator.available = 1
    with pytest.raises(RuntimeError):
        ledger.poll()
    record = ticket.requests[0]
    assert record.state.value == "settled-open"
    assert record.handle is not None

    ledger.cancel(ticket)

    assert record.state.value == "closed"
    assert record.handle is None
    assert record.final_produced
    assert evaluator.cancelled == [1]
    assert ledger.charged == 1


def test_pending_arrivals_counts_what_the_next_poll_returns() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator)
    ticket = ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)
    evaluator.available = 1
    assert ledger.pending_arrivals() == 0
    ledger._drain(stamp=1)

    assert ledger.pending_arrivals() == 1
    assert ledger.pending_arrivals(ticket) == 1
    ledger.poll()
    assert ledger.pending_arrivals() == 0


def test_the_exported_retirement_watermark_survives_the_sweep() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator)
    ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=5)
    evaluator.available = 1
    arrivals = ledger.poll()
    ledger.publish(arrivals[-1].serial, step=5)

    state = ledger.export_state()
    restored = _restore(state, evaluator, ledger.problem)

    assert state["counters"]["published_mark"] == 5
    assert restored._published_mark == 5
    with pytest.raises(ValidationError, match="already published"):
        restored.issue(
            _ids([2]),
            _Candidates([2]),
            owner=_owner(),
            step=2,
            problem=restored.problem,
        )


def test_a_restored_ledger_refuses_a_request_at_a_retired_step() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator)
    ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=5)
    ledger.publish(0, step=5)
    restored = _restore(ledger.export_state(), evaluator, ledger.problem)

    restored.publish(0, step=6)

    with pytest.raises(ValidationError, match="already published"):
        restored.issue(
            _ids([2]),
            _Candidates([2]),
            owner=_owner(),
            step=2,
            problem=restored.problem,
        )


def test_publish_rejects_a_serial_beyond_the_delivered_serial() -> None:
    ledger = _ledger(SerialEvaluator())
    with pytest.raises(ValidationError):
        ledger.publish(1, step=0)
    ledger.publish(0, step=0)


def test_publish_marks_every_step_up_to_the_given_step() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator)
    candidates = _Candidates([1, 2])
    first = ledger.issue(_ids([1]), candidates, owner=_owner(), step=0)
    second = ledger.issue(_ids([2]), candidates, owner=_owner(), step=1)
    identity = second.requests[0].identity
    assert ledger.lookup(identity) == [second.requests[0]]

    ledger.publish(0, step=1)

    assert ledger.lookup(identity) == []
    assert ledger.lookup(first.requests[0].identity) == []


def test_a_request_live_at_publication_is_retained_until_its_final_arrival() -> None:
    evaluator = _ScriptedEvaluator()
    evaluator.steps[1] = [("partial", 1), ("complete", 0)]
    ledger = _ledger(evaluator)
    ticket = ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)
    identity = ticket.requests[0].identity

    evaluator.available = 1
    first = ledger.poll()
    ledger.publish(first[0].serial, step=0)
    assert len(ledger._records) == 1
    assert ledger.lookup(identity) == []

    evaluator.available = 1
    second = ledger.poll()
    assert [arrival.size for arrival in second] == [1]
    assert len(ledger._records) == 1

    ledger.publish(second[0].serial, step=0)
    assert ledger._records == []
    assert ledger._tickets == []
    image = ledger.export_state()
    assert image["records"] == [] and image["log"] == []


def test_rewind_returns_unpublished_arrivals_in_order_and_attribution() -> None:
    evaluator = _ScriptedEvaluator()
    evaluator.steps[1] = [("partial", 1), ("complete", 0)]
    evaluator.completion_times = {1: 2.0, 2: 1.0}
    ledger = _ledger(evaluator)
    first = ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)
    second = ledger.issue(_ids([3]), _Candidates([3]), owner=_owner(), step=1)

    evaluator.available = 1
    ledger.poll()
    ledger.publish(1, step=0)
    evaluator.available = 2
    arrivals = ledger.poll()

    rewound = ledger.rewind()
    assert all(arrival.ticket is not None for arrival in rewound + arrivals)
    assert [arrival.ticket for arrival in rewound] == [
        arrival.ticket for arrival in arrivals
    ]
    assert [
        arrival.ticket.key for arrival in rewound if arrival.ticket is not None
    ] == [
        second.key,
        first.key,
    ]
    assert ledger.rewind() == rewound
    ledger.publish(arrivals[-1].serial, step=1)
    assert ledger.rewind() == []


def test_reattaching_a_restored_request_records_an_event_and_uses_the_saved_id() -> (
    None
):
    class RecordsReattach(_ScriptedEvaluator):
        def __init__(self) -> None:
            super().__init__()
            self.reattached: list[str] = []

        def reattach(self, pending: Any, problem: Problem) -> EvaluationHandle:
            self.reattached.append(str(pending.request.metadata["external_id"]))
            return super().reattach(pending, problem)

    evaluator = RecordsReattach()
    ledger = _ledger(evaluator, max_pending=1)
    ticket = ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)
    charged = ledger.charged

    restored = _restore(ledger.export_state(), evaluator, _problem())

    assert restored.charged == charged
    assert evaluator.reattached == [ticket.external_ids[0]]
    assert any(event["type"] == "reattach" for event in restored.events)
    assert restored.events[-1]["external_id"] == ticket.external_ids[0]
    evaluator.available = 1
    arrivals = restored.poll()
    assert [arrival.size for arrival in arrivals] == [1]
    assert restored._tickets[-1].settled


def test_export_refuses_arrivals_that_poll_has_not_returned() -> None:
    evaluator = _ScriptedEvaluator()
    evaluator.ack_failures[1] = 1
    ledger = _ledger(evaluator)
    ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)
    evaluator.available = 1
    with pytest.raises(RuntimeError):
        ledger.poll()

    with pytest.raises(CheckpointError):
        ledger.export_state()

    assert [arrival.size for arrival in ledger.poll()] == [1]
    assert ledger.export_state()["records"]


def test_export_refuses_a_live_request_the_evaluator_cannot_reattach() -> None:
    evaluator = _ScriptedEvaluator()
    evaluator.reattachable = False
    ledger = _ledger(evaluator)
    ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)

    with pytest.raises(CheckpointError, match="cannot reattach"):
        ledger.export_state()


def test_export_refuses_a_settled_open_request_the_evaluator_cannot_reattach() -> None:
    evaluator = _RepeatingEvaluator(_completed_update)
    evaluator.ack_failures[1] = 1
    ledger = _ledger(evaluator)
    ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)
    with pytest.raises(RuntimeError):
        ledger.poll()
    assert [arrival.size for arrival in ledger.poll()] == [1]
    evaluator.can_reattach = lambda pending: False  # type: ignore[method-assign]

    with pytest.raises(CheckpointError, match="cannot reattach"):
        ledger.export_state()


def test_a_fatal_state_restores_before_reattaching() -> None:
    class Wide(_ScriptedEvaluator):
        def _result(
            self, request: EvaluationRequest, ids: np.ndarray, problem: Problem
        ) -> EvaluationResult:
            result = super()._result(request, ids, problem)
            result.f = np.repeat(result.f, 2, axis=1)
            result.__post_init__()
            return result

    evaluator = Wide()
    ledger = _ledger(evaluator)
    ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)
    evaluator.available = 1
    with pytest.raises(EvaluationProtocolError):
        ledger.poll()
    state = ledger.export_state()

    calls: list[int] = []

    def fail_reattach(pending: Any, problem: Problem) -> EvaluationHandle:
        calls.append(int(pending.request.request_id))
        raise AssertionError("reattach must not be called")

    resumed = _ScriptedEvaluator()
    resumed.reattach = fail_reattach
    with pytest.raises(EvaluationFatalError):
        _restore(state, resumed, _problem())
    assert calls == []


def test_restore_keeps_the_sequence_counter() -> None:
    evaluator = _ScriptedEvaluator()
    evaluator.steps[1] = [("partial", 1)]
    ledger = _ledger(evaluator)
    ticket = ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)
    evaluator.available = 1
    first = ledger.poll()
    assert [arrival.sequence for arrival in first] == [0]

    restored = _restore(ledger.export_state(), evaluator, _problem())
    restored_ticket = restored._tickets[-1]
    restored.cancel(restored_ticket)
    arrivals = restored.poll()

    assert [arrival.sequence for arrival in arrivals] == [1]
    assert restored_ticket.settled
    assert ticket.requests[0].applied_sequence == 0


def _sequence_problem() -> Problem:
    return Problem(
        func=lambda x: float(len(x)),
        dim=None,
        n_obj=1,
        direction=np.array([-1.0]),
        space=SequenceSpace(("a", "b"), min_length=1, max_length=2),
    )


def _sequence_candidates() -> Any:
    from saealib.population.genome import VariableLengthBatch

    return SimpleNamespace(
        ids=np.asarray([1, 2], dtype=np.int64),
        genomes=VariableLengthBatch([("a",), ("b", "a")]),
    )


def _compare_channels(left: list[Any], right: list[Any]) -> None:
    assert len(left) == len(right)
    for first, second in zip(left, right, strict=True):
        assert first.candidate_ids.tolist() == second.candidate_ids.tolist()
        assert first.size == second.size
        assert first.f.tolist() == second.f.tolist()
        assert first.g.tolist() == second.g.tolist()
        assert first.cv.tolist() == second.cv.tolist()
        assert first.final == second.final
        assert first.ticket.key == second.ticket.key


def test_a_restored_sequence_run_continues_with_the_same_channels_and_order() -> None:
    def run(interrupt: bool) -> list[Any]:
        evaluator = _GatedEvaluator(
            lambda request, problem: SerialEvaluator().evaluate_request(
                request, problem
            )
        )
        problem = _sequence_problem()
        ledger = _EvaluationLedger(
            evaluator, problem, namespace="sequence", max_pending=1
        )
        ledger.register_problem(Position.root(), problem)
        plan = _ids([1], [2])
        ledger.issue(
            plan, _sequence_candidates(), owner=_owner(), step=0, problem=problem
        )
        evaluator.available = 1
        first = ledger.poll()
        assert [arrival.size for arrival in first] == [1]
        if interrupt:
            state = ledger.export_state()
            _walk_portable(state)
            assert isinstance(state["records"][0]["payload"]["items"], list)
            assert state["records"][0]["payload"]["items"] == [["a"]]
            ledger = _restore(state, evaluator, problem)
        evaluator.available = 2
        second = ledger.poll()
        return [*first, *second]

    uninterrupted = run(interrupt=False)
    restored = run(interrupt=True)
    _compare_channels(restored, uninterrupted)
    assert [arrival.f[0, 0] for arrival in restored] == [1.0, 2.0]


def test_a_restored_run_keeps_an_external_codec_payload_unchanged() -> None:
    class Batch:
        def __init__(self, values: Any) -> None:
            self.values = tuple(values)

        def __len__(self) -> int:
            return len(self.values)

        def take(self, rows: Any) -> Batch:
            return Batch(tuple(self.values[i] for i in rows))

        @classmethod
        def concat(cls, batches: Any) -> Batch:
            return cls([value for batch in batches for value in batch.values])

    class Codec:
        def encode(self, batch: Batch) -> dict[str, Any]:
            return {"items": [list(row) for row in batch.values]}

        def decode(self, payload: dict[str, Any]) -> Batch:
            items = payload["items"]
            assert isinstance(items, list)
            assert all(isinstance(row, list) for row in items)
            return Batch(items)

    def evaluate(request: EvaluationRequest, problem: Problem) -> EvaluationResult:
        payload = request.payload
        assert isinstance(payload, Batch)
        value = np.asarray([row[0] for row in payload.values], dtype=float).reshape(
            -1, 1
        )
        return EvaluationResult(
            value, value, value[:, 0], candidate_ids=request.candidate_ids
        )

    space = ObjectSpace(RepresentationSpec(kind="vector"))
    space.services.register("GenomeCodec", Codec())
    problem = Problem(
        func=lambda x: np.zeros(1),
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        constraints=[InequalityConstraint(lambda x: 0.0)],
        space=space,
    )

    def run(interrupt: bool) -> list[Any]:
        evaluator = _GatedEvaluator(evaluate)
        ledger = _EvaluationLedger(evaluator, problem, namespace="codec", max_pending=1)
        ledger.register_problem(Position.root(), problem)
        plan = _ids([1], [2])
        candidates = SimpleNamespace(ids=[1, 2], genomes=Batch([(2.0,), (7.0,)]))
        ledger.issue(plan, candidates, owner=_owner(), step=0, problem=problem)
        evaluator.available = 1
        first = ledger.poll()
        assert [arrival.f[0, 0] for arrival in first] == [2.0]
        if interrupt:
            state = ledger.export_state()
            _walk_portable(state)
            assert isinstance(state["records"][0]["payload"]["items"], list)
            ledger = _restore(state, evaluator, problem)
        evaluator.available = 2
        second = ledger.poll()
        return [*first, *second]

    uninterrupted = run(interrupt=False)
    restored = run(interrupt=True)
    _compare_channels(restored, uninterrupted)
    assert [arrival.f[0, 0] for arrival in restored] == [2.0, 7.0]


def test_a_restored_log_matches_the_original_rewind() -> None:
    def make_evaluator() -> _ScriptedEvaluator:
        evaluator = _ScriptedEvaluator()
        evaluator.steps[1] = [("partial", 1), ("complete", 0)]
        return evaluator

    def run(interrupt: bool) -> tuple[list[Any], list[Any], list[Any]]:
        evaluator = make_evaluator()
        ledger = _ledger(evaluator, max_pending=2)
        candidates = _Candidates([1, 2, 3])
        ledger.issue(_ids([1, 2]), candidates, owner=_owner(), step=0)
        ledger.issue(_ids([3]), candidates, owner=Position.parse("other"), step=1)
        evaluator.available = 2
        first = ledger.poll()
        log_before = ledger.rewind()
        assert len(log_before) >= 2
        if interrupt:
            state = ledger.export_state()
            assert len(state["log"]) == len(log_before)
            restored = _restore(state, evaluator, _problem())
            evaluator.available = 2
            second = restored.poll()
            return [*first, *second], restored.rewind(), log_before
        evaluator.available = 2
        second = ledger.poll()
        return [*first, *second], ledger.rewind(), log_before

    uninterrupted_arrivals, uninterrupted_after, uninterrupted_before = run(
        interrupt=False
    )
    restored_arrivals, restored_after, restored_before = run(interrupt=True)

    _compare_channels(restored_arrivals, uninterrupted_arrivals)
    _compare_channels(restored_before, uninterrupted_before)
    _compare_channels(restored_after, uninterrupted_after)
    assert [arrival.serial for arrival in restored_before] == [
        arrival.serial for arrival in uninterrupted_before
    ]
    assert [arrival.serial for arrival in restored_after] == [
        arrival.serial for arrival in uninterrupted_after
    ]
    assert [arrival.poll_index for arrival in restored_before] == [
        arrival.poll_index for arrival in uninterrupted_before
    ]
    for arrival in restored_after:
        assert arrival.record is not None
        assert int(arrival.record.request_id) == int(arrival.request_id)


def test_a_restored_arrival_keeps_the_record_it_was_delivered_for() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator)
    plan = _ids([1, 2])
    candidates = _Candidates([1, 2])
    original = ledger.issue(plan, candidates, owner=_owner(), step=0)
    evaluator.available = 1
    (delivered,) = ledger.poll()
    assert delivered.final
    ledger.mark_left_behind(0)
    adopted = ledger.issue(
        plan, candidates, owner=_owner(), step=0, adopt=original.requests[0]
    )
    assert delivered.record is adopted.requests[0]

    restored = _restore(ledger.export_state(), evaluator, _problem())
    (logged,) = restored.rewind()
    assert logged.record is not None
    assert int(logged.record.request_id) == int(logged.request_id)
    assert logged.ticket is not logged.record.ticket

    def log_and_records(image: dict[str, Any]) -> tuple[list[Any], list[Any]]:
        records = [
            (item["request_id"], item["key"], item["state"], item["final_delivered"])
            for item in image["records"]
        ]
        return records, [
            (item["request_id"], item["key"], item["final"], item["serial"])
            for item in image["log"]
        ]

    ledger.publish(0, step=0)
    restored.publish(0, step=0)
    original_image = ledger.export_state()
    restored_image = restored.export_state()
    assert log_and_records(restored_image) == log_and_records(original_image)

    again = _restore(restored_image, evaluator, _problem())
    (logged_again,) = again.rewind()
    assert int(logged_again.request_id) == int(delivered.request_id)
    assert logged_again.record is not None
    assert int(logged_again.record.request_id) == int(logged_again.request_id)


def test_the_ledger_module_imports_no_runtime_state() -> None:
    module = Path(__file__).parents[2] / "src" / "saealib" / "execution" / "_ledger.py"
    tree = ast.parse(module.read_text())
    package = "saealib.execution"
    imported: set[str] = set()
    symbols: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[: len(base) - (node.level - 1)]
                prefix = ".".join(base + ([node.module] if node.module else []))
            else:
                prefix = node.module or ""
            imported.add(prefix)
            for alias in node.names:
                imported.add(f"{prefix}.{alias.name}")
                symbols.add(alias.name)
    forbidden = ("saealib.execution.scheduler",)
    for prefix in forbidden:
        assert not [
            name for name in imported if name == prefix or name.startswith(f"{prefix}.")
        ], prefix
    assert "OptimizationState" not in symbols


def test_a_hold_without_a_hard_cap_limits_nothing() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator)
    hold = ledger.hold_budget(5)
    ticket = ledger.issue(
        _ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0, hold=hold
    )
    assert not hold.limits
    assert ledger.charged == 2
    ledger.release(hold)
    evaluator.available = 1
    ledger.poll()
    assert ticket.settled


def test_capacity_for_rows_reflects_slots_rows_cost_and_holds() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator, max_pending=2, max_reserved_fe=3, hard_max_fe=6)
    assert ledger.capacity_for_rows() == 3
    ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)
    assert len(ledger._live) == 1
    assert ledger.capacity_for_rows() == 1
    hold = ledger.hold_budget(2)
    assert ledger.capacity_for_rows() == 1
    assert hold.rows == 2


def test_an_empty_plan_does_not_read_the_candidate_container() -> None:
    ledger = _ledger(SerialEvaluator())
    ticket = ledger.issue(EvaluationPlan(), None, owner=_owner(), step=0)
    assert ticket.settled
    assert ledger.poll() == []


def test_owner_must_be_a_position() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator)
    candidates = _Candidates([1])

    with pytest.raises(ValidationError):
        ledger.issue(_ids([1]), candidates, owner="strategy", step=0)  # ty: ignore[invalid-argument-type]

    ticket = ledger.issue(
        _ids([1]), candidates, owner=Position.parse("strategy"), step=0
    )
    state = ledger.export_state()
    assert state["records"][0]["key"][1] == "strategy"
    _walk_portable(state)
    assert ticket.requests[0].owner == Position.parse("strategy")


def test_walk_portable_rejects_object_dtype_arrays() -> None:
    with pytest.raises(AssertionError):
        _walk_portable({"items": np.asarray([object()], dtype=object)})
    _walk_portable({"items": np.asarray([1.0])})


def test_a_retry_waits_for_the_failed_blocks_acknowledgment() -> None:
    evaluator = _RepeatingEvaluator(_failed_update)
    evaluator.ack_failures[1] = 1
    ledger = _ledger(evaluator, retry_limit=1)
    ticket = ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)

    with pytest.raises(RuntimeError):
        ledger.poll()
    assert len(evaluator.submitted) == 1
    assert [arrival.final for arrival in ledger.poll()] == [False]
    assert len(evaluator.submitted) == 1

    arrivals = ledger.poll()

    assert (1, 0) in evaluator.acknowledged
    assert len(evaluator.submitted) == 2
    assert [arrival.final for arrival in arrivals] == [True]
    assert ticket.settled


def test_a_settled_open_timeout_that_cannot_be_stopped_is_fatal() -> None:
    evaluator = _RepeatingEvaluator(_failed_update)
    evaluator.ack_failures[1] = 1
    evaluator.cancellation = False
    evaluator.detachment = False
    ledger = _ledger(evaluator, retry_limit=1, timeout=1.0)
    ticket = ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)
    with pytest.raises(RuntimeError):
        ledger.poll()
    assert [arrival.final for arrival in ledger.poll()] == [False]
    request = ticket.requests[0]
    assert request.handle is not None
    assert request.handle.started_at is not None
    request.handle.started_at -= 2.0
    evaluator.silent = True

    with pytest.raises(EvaluationFatalError):
        ledger.poll()
    assert ledger.fatal
    assert len(ledger._live) == 1


def test_a_timeout_falls_back_to_detach() -> None:
    evaluator = _SilentEvaluator()
    evaluator.cancellation = False
    ledger = _ledger(evaluator, timeout=0.0)
    ticket = ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)

    arrivals = ledger.poll()

    assert evaluator.detached == [1]
    assert [arrival.final for arrival in arrivals] == [True]
    assert ticket.settled


def test_a_submit_failure_cleanup_falls_back_to_detach() -> None:
    class DetachOnly(_ScriptedEvaluator):
        def __init__(self) -> None:
            super().__init__()
            self.detachment = True

        def cancel(self, handle: EvaluationHandle) -> bool:
            return False

    evaluator = DetachOnly()
    evaluator.reject_requests.add(2)
    ledger = _ledger(evaluator, max_pending=2)

    with pytest.raises(RuntimeError):
        ledger.issue(_ids([1], [2]), _Candidates([1, 2]), owner=_owner(), step=0)

    assert evaluator.detached == [1]
    assert not ledger.fatal
    assert ledger.charged == 2


def test_issue_does_not_collect_or_raise_other_requests_errors() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator, max_pending=2)
    ledger.issue(_ids([1]), _Candidates([1, 2]), owner=_owner(), step=0)
    evaluator.collect_errors.append(RuntimeError("transient"))

    second = ledger.issue(_ids([2]), _Candidates([1, 2]), owner=_owner(), step=0)

    assert second.requests[0].state.value == "live"
    assert ledger.charged == 2
    with pytest.raises(RuntimeError):
        ledger.poll()


def test_an_ack_failure_does_not_starve_other_requests() -> None:
    evaluator = _RepeatingEvaluator(_completed_update)
    evaluator.ack_failures[1] = 2
    ledger = _ledger(evaluator, max_pending=2)
    first = ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)
    second = ledger.issue(_ids([2]), _Candidates([2]), owner=_owner(), step=1)

    with pytest.raises(RuntimeError):
        ledger.poll()

    arrivals = ledger.poll()
    assert [arrival.size for arrival in arrivals] == [1, 1]
    assert second.settled
    assert first.requests[0].state.value == "settled-open"

    with pytest.raises(RuntimeError):
        ledger.poll()
    assert ledger.poll() == []
    assert first.requests[0].state.value == "closed"
    assert first.settled


def test_a_synchronous_result_is_delivered_by_the_next_poll() -> None:
    ledger = _ledger(SerialEvaluator())
    ticket = ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)
    assert not ticket.settled
    arrivals = ledger.poll()
    assert [arrival.size for arrival in arrivals] == [1]
    assert ticket.settled


def test_a_fatal_ledger_keeps_read_only_operations_working() -> None:
    class Wide(_ScriptedEvaluator):
        def _result(
            self, request: EvaluationRequest, ids: np.ndarray, problem: Problem
        ) -> EvaluationResult:
            result = super()._result(request, ids, problem)
            result.f = np.repeat(result.f, 2, axis=1)
            result.__post_init__()
            return result

    evaluator = Wide()
    ledger = _ledger(evaluator)
    ticket = ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)
    identity = ticket.requests[0].identity
    evaluator.available = 1
    with pytest.raises(EvaluationProtocolError):
        ledger.poll()

    assert ledger.fatal
    assert ledger.charged == 1
    assert ledger.holds == ()
    assert ledger.events == ()
    assert ledger.outstanding() == 1
    assert ledger.rewind() == []
    assert ledger.lookup(identity) == [ticket.requests[0]]
    assert ledger.identities(_ids([1]), _Candidates([1]), owner=_owner(), step=0)
    assert ledger.export_state()["fatal"] is not None
    assert ledger.capacity_for_rows() is None

    for call in (
        lambda: ledger.issue(_ids([2]), _Candidates([2]), owner=_owner(), step=1),
        lambda: ledger.poll(),
        lambda: ledger.cancel(ticket),
        lambda: ledger.hold_budget(1),
        lambda: ledger.publish(0, step=0),
    ):
        with pytest.raises(EvaluationFatalError) as failure:
            call()
        assert failure.value.__cause__ is not None


def test_an_unavailable_hold_does_not_move_an_adopted_record() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator, hard_max_fe=2)
    candidates = _Candidates([1, 2])
    original = ledger.issue(_ids([1]), candidates, owner=_owner(), step=0)
    record = original.requests[0]
    hold = ledger.hold_budget(0)
    plan = EvaluationPlan(
        requests=(
            PlannedEvaluation(candidate_ids=np.asarray([1], dtype=np.int64)),
            PlannedEvaluation(candidate_ids=np.asarray([2], dtype=np.int64)),
        )
    )

    ledger.mark_left_behind(0)
    with pytest.raises(BudgetExhaustedError):
        ledger.issue(plan, candidates, owner=_owner(), step=0, hold=hold, adopt=record)

    assert record.ticket is original
    assert original.requests == [record]
    assert ledger.charged == 1
    assert len(ledger._tickets) == 1


class _RefusingEvaluator(_ScriptedEvaluator):
    """Refuse to cancel or detach a submitted request."""

    def cancel(self, handle: EvaluationHandle) -> bool:
        return False

    def detach(self, handle: EvaluationHandle) -> bool:
        return False


def test_a_released_ticket_ends_when_its_retry_is_refused() -> None:
    evaluator = _RefusingEvaluator()
    ledger = _ledger(evaluator, retry_limit=1)
    ticket = ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)
    ledger.release_ticket(ticket)
    evaluator.steps[1] = [("fail", 0)]
    evaluator.available = 1
    arrivals = ledger.poll()

    assert [arrival.final for arrival in arrivals] == [True]
    assert ticket.requests[0].state.value == "closed"
    assert ticket.requests[0].final_produced
    assert ticket.complete
    assert ledger.outstanding() == 0
    assert len(evaluator.submitted) == 1


def test_a_cancelled_ticket_ends_when_its_retry_is_refused() -> None:
    evaluator = _RefusingEvaluator()
    ledger = _ledger(evaluator, retry_limit=1)
    ticket = ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)
    ledger.cancel(ticket)
    evaluator.steps[1] = [("fail", 0)]
    evaluator.available = 1
    arrivals = ledger.poll()

    assert all(arrival.final for arrival in arrivals)
    assert ticket.complete
    assert ledger.outstanding() == 0
    assert len(evaluator.submitted) == 1


def test_a_released_ticket_state_survives_export_and_restore() -> None:
    evaluator = _ScriptedEvaluator()
    evaluator.steps[1] = [("partial", 1), ("silent", 0)]
    ledger = _ledger(evaluator, retry_limit=1)
    ticket = ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)
    ledger.release_ticket(ticket)
    restored = _restore(ledger.export_state(), evaluator, ledger.problem)

    released = [entry for entry in restored._tickets if entry.closed]
    assert len(released) == 1
    evaluator.available = 3
    restored.poll()
    assert len(evaluator.submitted) == 1
    restored.release_ticket(released[0])
    assert released[0].closed


class _RefusingSubmitEvaluator(_SilentEvaluator):
    """Refuse the first submission it receives."""

    def __init__(self) -> None:
        super().__init__()
        self.refused = False
        self.failure = RuntimeError("the submitted request cannot run")

    def submit(self, request: EvaluationRequest, problem: Problem) -> EvaluationHandle:
        if not self.refused:
            self.refused = True
            raise self.failure
        return super().submit(request, problem)


def test_a_ticket_that_ends_on_failure_records_its_submit_exception() -> None:
    evaluator = _RefusingSubmitEvaluator()
    ledger = _ledger(evaluator)
    candidates = _Candidates([1, 2])
    ticket = ledger.issue(
        EvaluationPlan.of(candidates.ids),
        candidates,
        owner=_owner(),
        step=0,
        terminal_on_failure=True,
    )
    assert ticket.terminal_on_failure
    arrivals = ledger.poll(wait=False)
    assert len(arrivals) == 1
    assert arrivals[0].final
    assert arrivals[0].status[0] is EvaluationStatus.FAILED
    assert ledger.outstanding() == 0


def test_a_fatal_submit_exception_is_not_a_terminal_arrival() -> None:
    evaluator = _RefusingSecondSubmit({1, 2})
    ledger = _ledger(evaluator)
    evaluator.failure = EvaluationFatalError("the backend died", ledger)
    candidates = _Candidates([1, 2])
    with pytest.raises(EvaluationFatalError):
        ledger.issue(
            EvaluationPlan.of(candidates.ids),
            candidates,
            owner=_owner(),
            step=0,
            terminal_on_failure=True,
        )


def test_a_base_exception_from_submit_is_not_a_terminal_arrival() -> None:
    evaluator = _RefusingSecondSubmit({1, 2})
    ledger = _ledger(evaluator)
    evaluator.failure = KeyboardInterrupt("interrupted")
    candidates = _Candidates([1, 2])
    with pytest.raises(KeyboardInterrupt):
        ledger.issue(
            EvaluationPlan.of(candidates.ids),
            candidates,
            owner=_owner(),
            step=0,
            terminal_on_failure=True,
        )


def test_a_ticket_without_the_flag_raises_its_submit_exception() -> None:
    evaluator = _RefusingSubmitEvaluator()
    ledger = _ledger(evaluator)
    candidates = _Candidates([1, 2])
    with pytest.raises(RuntimeError):
        ledger.issue(
            EvaluationPlan.of(candidates.ids), candidates, owner=_owner(), step=0
        )


class _RefusingSecondSubmit(_ScriptedEvaluator):
    """Refuse the submission whose candidate IDs are the chosen ones."""

    def __init__(self, refused: set[int]) -> None:
        super().__init__()
        self.refused = refused
        self.failure: BaseException = RuntimeError("the request cannot run")

    def submit(self, request: EvaluationRequest, problem: Problem) -> EvaluationHandle:
        if set(int(value) for value in request.candidate_ids) == self.refused:
            raise self.failure
        return super().submit(request, problem)


def test_a_queued_request_that_ends_on_failure_is_recorded_by_poll() -> None:
    evaluator = _RefusingSecondSubmit({2})
    ledger = _ledger(evaluator, max_pending=1)
    plan = EvaluationPlan(
        requests=(
            PlannedEvaluation(candidate_ids=np.array([1], dtype=np.int64)),
            PlannedEvaluation(candidate_ids=np.array([2], dtype=np.int64)),
        )
    )
    ticket = ledger.issue(
        plan,
        _Candidates([1, 2]),
        owner=_owner(),
        step=0,
        terminal_on_failure=True,
    )
    evaluator.steps[int(ticket.requests[0].request_id)] = [("complete", 0)]
    evaluator.available = 1
    arrivals = ledger.poll(wait=False)
    second = ticket.requests[1]
    assert second.final_produced
    assert second.state.value == "unknown"
    assert any(arrival.record is second for arrival in arrivals)
    assert ledger.outstanding() == 0


def test_a_budget_exhaustion_from_submit_ends_the_request() -> None:
    from saealib.exceptions import BudgetExhaustedError

    class Refusing(_RefusingSubmitEvaluator):
        def __init__(self) -> None:
            super().__init__()
            self.failure = BudgetExhaustedError("the backend budget is empty")

    evaluator = Refusing()
    ledger = _ledger(evaluator)
    candidates = _Candidates([1, 2])
    ticket = ledger.issue(
        EvaluationPlan.of(candidates.ids),
        candidates,
        owner=_owner(),
        step=0,
        terminal_on_failure=True,
    )
    arrivals = ledger.poll(wait=False)
    assert arrivals
    assert arrivals[0].final
    assert arrivals[0].status[0] is EvaluationStatus.FAILED
    assert ticket.requests[0].final_produced
    assert ledger.outstanding() == 0


def test_the_ending_on_failure_flag_survives_export_and_restore() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator)
    ticket = ledger.issue(
        EvaluationPlan.of([1, 2]),
        _Candidates([1, 2]),
        owner=_owner(),
        step=0,
        terminal_on_failure=True,
    )
    assert ticket.terminal_on_failure
    restored = _restore(ledger.export_state(), evaluator, _problem())
    assert restored._records
    assert all(record.ticket.terminal_on_failure for record in restored._records)


def test_a_suspended_waiting_record_is_skipped_and_the_queue_behind_it_still_runs() -> (
    None
):
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator, max_pending=1, hard_max_fe=10)
    suspended = ledger.issue(
        _ids([1], [2]), _Candidates([1, 2]), owner=_owner(), step=0
    )
    ledger.suspend_ticket(suspended)
    evaluator.steps[int(suspended.requests[0].request_id)] = [("complete", 0)]
    evaluator.available = 1
    ledger.poll()
    assert [request.candidate_ids.tolist() for request in evaluator.submitted] == [[1]]

    first_behind = ledger.issue(_ids([3]), _Candidates([3]), owner=_owner(), step=1)

    assert [request.candidate_ids.tolist() for request in evaluator.submitted] == [
        [1],
        [3],
    ]
    second_behind = ledger.issue(_ids([4]), _Candidates([4]), owner=_owner(), step=2)
    evaluator.steps[int(first_behind.requests[0].request_id)] = [("complete", 0)]
    evaluator.available = 1
    ledger.poll()

    assert [request.candidate_ids.tolist() for request in evaluator.submitted] == [
        [1],
        [3],
        [4],
    ]
    assert suspended.requests[1].state.value == "waiting"
    assert second_behind.requests[0].state.value == "live"


def test_a_suspended_record_is_not_refused_and_the_budget_refuses_the_next_ticket() -> (
    None
):
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator, max_pending=1, hard_max_fe=2)
    suspended = ledger.issue(
        _ids([1], [2]), _Candidates([1, 2]), owner=_owner(), step=0
    )
    ledger.suspend_ticket(suspended)
    evaluator.steps[int(suspended.requests[0].request_id)] = [("complete", 0)]
    evaluator.available = 1
    ledger.poll()

    behind = ledger.issue(_ids([3, 4]), _Candidates([3, 4]), owner=_owner(), step=1)

    assert [request.candidate_ids.tolist() for request in evaluator.submitted] == [[1]]
    assert suspended.requests[1].state.value == "waiting"
    assert not suspended.requests[1].budget_exhausted
    assert not suspended.requests[1].final_produced
    assert behind.requests[0].budget_exhausted
    assert behind.requests[0].state.value == "closed"


def test_adopting_a_suspended_record_submits_only_the_remaining_retry_rows() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator, retry_limit=1)
    original = ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)
    record = original.requests[0]
    ledger.suspend_ticket(original)
    evaluator.steps[int(record.request_id)] = [("fail_rows", 1)]
    evaluator.available = 1
    ledger.poll()
    assert record.state.value == "waiting"
    assert record.retry_failure is not None

    ledger.mark_left_behind(0)
    adopted = ledger.issue(
        _ids([1, 2]),
        _Candidates([1, 2]),
        owner=_owner(),
        step=0,
        adopt=record,
    )

    assert record.ticket is adopted
    assert record.retry_failure is None
    assert [request.candidate_ids.tolist() for request in evaluator.submitted] == [
        [1, 2],
        [2],
    ]
    assert ledger.charged == 3


def _failure_on_a_released_ticket(
    ack_fails: bool, script: tuple[str, int] = ("fail", 0)
) -> Any:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator, retry_limit=1)
    ticket = ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)
    record = ticket.requests[0]
    ledger.release_ticket(ticket)
    evaluator.steps[int(record.request_id)] = [script]
    if ack_fails:
        evaluator.ack_failures[int(record.request_id)] = 1
    evaluator.available = 1
    if ack_fails:
        with pytest.raises(RuntimeError):
            ledger.poll()
    ledger.poll()
    return next(arrival for arrival in record.arrivals if arrival.final)


def _valid_rows(arrivals: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ids: list[int] = []
    f: list[np.ndarray] = []
    g: list[np.ndarray] = []
    cv: list[float] = []
    for arrival in arrivals:
        for index, valid in enumerate(arrival.valid):
            if not valid:
                continue
            ids.append(int(arrival.candidate_ids[index]))
            f.append(arrival.f[index])
            g.append(arrival.g[index])
            cv.append(float(arrival.cv[index]))
    return (
        np.asarray(ids, dtype=np.int64),
        np.asarray(f, dtype=np.float64),
        np.asarray(g, dtype=np.float64),
        np.asarray(cv, dtype=np.float64),
    )


@pytest.mark.parametrize("closer", ["release", "cancel"])
@pytest.mark.parametrize("ack_fails", [False, True])
def test_closing_a_suspended_failure_matches_a_released_ticket(
    ack_fails: bool, closer: str
) -> None:
    released = _failure_on_a_released_ticket(ack_fails)
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator, retry_limit=1)
    ticket = ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)
    record = ticket.requests[0]
    ledger.suspend_ticket(ticket)
    evaluator.steps[int(record.request_id)] = [("fail", 0)]
    if ack_fails:
        evaluator.ack_failures[int(record.request_id)] = 1
    evaluator.available = 1
    if ack_fails:
        with pytest.raises(RuntimeError):
            ledger.poll()
        ledger.poll()
        assert record.state.value == "settled-open"
    else:
        ledger.poll()
        assert record.state.value == "waiting"

    if closer == "release":
        ledger.release_ticket(ticket)
    else:
        ledger.cancel(ticket)
    ledger.poll()

    closed = next(arrival for arrival in record.arrivals if arrival.final)
    assert closed.block_ids.tolist() == released.block_ids.tolist()
    assert closed.size == released.size == 0
    assert closed.block_status is released.block_status is EvaluationStatus.FAILED
    assert closed.status == released.status
    assert closed.attempt == released.attempt
    assert closed.rows_charged is released.rows_charged is True
    assert closed.charged_before == released.charged_before
    assert closed.charged_after == released.charged_after
    assert record.closing_reason is not None
    assert record.retry_failure is None


@pytest.mark.parametrize("closer", ["release", "cancel"])
@pytest.mark.parametrize("ack_fails", [False, True])
def test_closing_a_suspended_result_bearing_failure_keeps_the_failed_rows(
    ack_fails: bool, closer: str
) -> None:
    released = _failure_on_a_released_ticket(ack_fails, ("fail_rows", 1))
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator, retry_limit=1)
    ticket = ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)
    record = ticket.requests[0]
    ledger.suspend_ticket(ticket)
    evaluator.steps[int(record.request_id)] = [("fail_rows", 1)]
    if ack_fails:
        evaluator.ack_failures[int(record.request_id)] = 1
    evaluator.available = 1
    if ack_fails:
        with pytest.raises(RuntimeError):
            ledger.poll()
        ledger.poll()
        assert record.state.value == "settled-open"
    else:
        ledger.poll()
        assert record.state.value == "waiting"

    if closer == "release":
        ledger.release_ticket(ticket)
    else:
        ledger.cancel(ticket)
    ledger.poll()

    closed = next(arrival for arrival in record.arrivals if arrival.final)
    assert closed.request_id == released.request_id
    assert closed.block_ids.tolist() == released.block_ids.tolist()
    assert closed.block_status is released.block_status is EvaluationStatus.FAILED
    assert all(
        status is EvaluationStatus.FAILED
        for status in (*closed.status, *released.status)
    )
    assert closed.attempt == released.attempt
    assert closed.rows_charged is released.rows_charged is True
    assert closed.charged_before == released.charged_before
    assert closed.charged_after == released.charged_after
    assert closed.size == 0
    assert released.size == 1
    assert any(not arrival.final and arrival.size == 1 for arrival in record.arrivals)
    suspended_rows = _valid_rows(record.arrivals)
    released_rows = _valid_rows([released])
    for suspended_channel, released_channel in zip(
        suspended_rows, released_rows, strict=True
    ):
        np.testing.assert_array_equal(suspended_channel, released_channel)
    assert record.closing_reason is not None
    assert record.retry_failure is None


def test_a_suspended_failed_acknowledgement_closes_as_failed_on_timeout() -> None:
    evaluator = _RepeatingEvaluator(_failed_update)
    evaluator.ack_failures[1] = 1
    ledger = _ledger(evaluator, retry_limit=1, timeout=1.0)
    ticket = ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)
    ledger.suspend_ticket(ticket)
    with pytest.raises(RuntimeError):
        ledger.poll()
    assert [arrival.final for arrival in ledger.poll()] == [False]
    record = ticket.requests[0]
    assert record.state.value == "settled-open"
    assert record.retry_failure is not None
    assert record.handle is not None
    assert record.handle.started_at is not None
    record.handle.started_at -= 2.0
    evaluator.silent = True

    arrivals = ledger.poll()

    assert len(arrivals) == 1
    assert arrivals[0].final
    assert arrivals[0].block_status is EvaluationStatus.FAILED
    assert arrivals[0].error is not None
    assert arrivals[0].error.error_type == "Boom"
    assert arrivals[0].attempt == 0
    assert record.closing_reason is not None
    assert record.retry_failure is None
    assert record.state.value == "unknown"
    assert ticket.settled


def test_cancelling_a_refused_retry_wait_closes_it_and_never_resubmits() -> None:
    evaluator = _RepeatingEvaluator(_failed_update)
    evaluator.ack_failures[1] = 1
    evaluator.cancellation = False
    evaluator.detachment = False
    ledger = _ledger(evaluator, retry_limit=1)
    ticket = ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)
    with pytest.raises(RuntimeError):
        ledger.poll()
    assert [arrival.final for arrival in ledger.poll()] == [False]
    record = ticket.requests[0]
    assert record.state.value == "settled-open"
    assert not record.final_produced
    charged = ledger.charged

    ledger.cancel(ticket)
    arrivals = ledger.poll()

    assert len(arrivals) == 1
    assert arrivals[0].final
    assert arrivals[0].block_status is EvaluationStatus.CANCELLED
    assert record.closing_reason is not None
    assert ledger.charged == charged
    assert len(evaluator.submitted) == 1
    assert ledger.poll() == []


def test_lookup_skips_a_record_abandoned_after_a_released_failure() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator, retry_limit=1)
    ticket = ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)
    record = ticket.requests[0]
    ledger.release_ticket(ticket)
    evaluator.steps[int(record.request_id)] = [("fail", 0)]
    evaluator.available = 1
    ledger.poll()

    assert record.closing_reason is None
    assert record.ticket.closed
    assert ledger.lookup(record.identity) == []


def _ledger_with_a_pending_arrival() -> tuple[_EvaluationLedger, _RepeatingEvaluator]:
    evaluator = _RepeatingEvaluator(_completed_update)
    evaluator.ack_failures[1] = 1
    ledger = _ledger(evaluator)
    ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)
    with pytest.raises(RuntimeError):
        ledger.poll()
    return ledger, evaluator


def test_deliver_pending_returns_the_queue_without_calling_the_evaluator() -> None:
    delivered_ledger, delivered_evaluator = _ledger_with_a_pending_arrival()
    polled_ledger, _ = _ledger_with_a_pending_arrival()
    submitted = len(delivered_evaluator.submitted)

    delivered = delivered_ledger.deliver_pending()

    assert delivered
    assert len(delivered_evaluator.submitted) == submitted
    assert delivered_ledger._poll_index == 2
    assert delivered[0].poll_index == 2

    polled = polled_ledger.poll()

    assert [arrival.request_id for arrival in polled] == [
        arrival.request_id for arrival in delivered
    ]
    assert polled_ledger._poll_index == delivered_ledger._poll_index


def _ledger_with_suspended_failure_state() -> tuple[
    _EvaluationLedger, _ScriptedEvaluator, Any, Any
]:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator, max_pending=1, retry_limit=1, hard_max_fe=10)
    suspended = ledger.issue(
        _ids([1], [2]), _Candidates([1, 2]), owner=_owner(), step=0
    )
    ledger.suspend_ticket(suspended)
    evaluator.steps[int(suspended.requests[0].request_id)] = [("fail", 0)]
    evaluator.available = 1
    ledger.poll()

    abandoned = ledger.issue(_ids([3]), _Candidates([3]), owner=_owner(), step=1)
    ledger.release_ticket(abandoned)
    evaluator.steps[int(abandoned.requests[0].request_id)] = [("fail", 0)]
    evaluator.available = 1
    ledger.poll()
    return ledger, evaluator, suspended, abandoned


def test_a_suspended_failure_checkpoint_restores_order_lookup_and_closings() -> None:
    ledger, evaluator, suspended, abandoned = _ledger_with_suspended_failure_state()
    waiting_order = [int(request.request_id) for request in ledger._waiting]
    record_order = [
        int(request.request_id)
        for request in ledger._records
        if request.state.value == "waiting"
    ]
    stored_identity = suspended.requests[1].identity
    failed_identity = suspended.requests[0].identity
    assert len(waiting_order) == 2
    assert waiting_order != record_order
    assert abandoned.requests[0].closing_reason is None
    assert abandoned.closed

    state = ledger.export_state()
    restored = _restore(state, evaluator, ledger.problem)
    restored_suspended = next(
        ticket for ticket in restored._tickets if ticket.key == suspended.key
    )

    assert restored_suspended.state is _TicketState.SUSPENDED
    assert [int(request.request_id) for request in restored._waiting] == waiting_order
    assert [
        int(request.request_id) for request in restored.lookup(stored_identity)
    ] == [int(request.request_id) for request in ledger.lookup(stored_identity)]
    assert [
        int(request.request_id) for request in restored.lookup(failed_identity)
    ] == [int(request.request_id) for request in ledger.lookup(failed_identity)]
    assert restored.lookup(abandoned.requests[0].identity) == []

    submitted = len(evaluator.submitted)
    assert restored.poll() == []
    assert len(evaluator.submitted) == submitted

    ledger.release_ticket(suspended)
    restored.release_ticket(restored_suspended)
    ledger.poll()
    restored.poll()

    for original, copy in zip(
        suspended.requests, restored_suspended.requests, strict=True
    ):
        original_final = next(arrival for arrival in original.arrivals if arrival.final)
        restored_final = next(arrival for arrival in copy.arrivals if arrival.final)
        assert restored_final.block_status is original_final.block_status
        assert restored_final.block_ids.tolist() == original_final.block_ids.tolist()
        assert restored_final.size == original_final.size
        assert restored_final.attempt == original_final.attempt
        assert restored_final.rows_charged is original_final.rows_charged
        assert restored_final.charged_before == original_final.charged_before
        assert restored_final.charged_after == original_final.charged_after
        assert (copy.closing_reason is None) == (original.closing_reason is None)


def test_a_record_that_delivered_a_final_arrival_also_produced_it() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator, retry_limit=0)
    ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)
    evaluator.available = 1
    evaluator.ack_failures[1] = 1
    evaluator.steps[1] = [("fail_rows", 1)]
    with pytest.raises(RuntimeError):
        ledger.poll()
    assert [arrival.final for arrival in ledger.poll()] == [True]
    state = ledger.export_state()
    record = state["records"][0]
    assert record["final_produced"] and record["final_delivered"]
    assert any(item["final"] for item in state["log"])
    record["final_produced"] = False

    with pytest.raises(CheckpointError, match="final arrival does not match"):
        _restore(state, _ScriptedEvaluator(), ledger.problem)

    record["final_delivered"] = False

    with pytest.raises(CheckpointError, match="logged final arrival"):
        _restore(state, _ScriptedEvaluator(), ledger.problem)


def test_a_published_record_without_a_log_still_cancels_without_a_new_arrival() -> None:
    evaluator = _ScriptedEvaluator()
    evaluator.cancellation = False
    evaluator.detachment = False
    ledger = _ledger(evaluator, max_pending=1)
    ledger.issue(_ids([1], [2]), _Candidates([1, 2]), owner=_owner(), step=0)
    evaluator.ack_failures[1] = 1
    evaluator.available = 2
    with pytest.raises(RuntimeError):
        ledger.poll()
    delivered = ledger.poll()
    ledger.publish(delivered[0].serial, step=0)

    state = ledger.export_state()
    assert state["log"] == []
    finished = next(item for item in state["records"] if item["has_handle"])
    assert finished["final_produced"] and finished["final_delivered"]

    restored = _restore(state, evaluator, ledger.problem)
    restored_ticket = restored._tickets[0]
    restored.cancel(restored_ticket)

    assert [
        int(arrival.request_id) for arrival in restored.poll() if arrival.final
    ] == [int(restored._records[1].request_id)]
    assert restored_ticket.settled
    assert restored.outstanding() == 0


def test_an_image_that_the_reattach_record_refuses_is_a_checkpoint_error() -> None:
    class Counting(_ScriptedEvaluator):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[tuple[str, int]] = []

        def can_reattach(self, pending: Any) -> bool:
            self.calls.append(("can", int(pending.request.request_id)))
            return super().can_reattach(pending)

    ledger = _ledger(_ScriptedEvaluator())
    ledger.issue(_ids([1], [2]), _Candidates([1, 2]), owner=_owner(), step=0)
    image = ledger.export_state()

    for change in (
        lambda record: record.update(row_indices=np.asarray([99], dtype=np.intp)),
        lambda record: record["metadata"].update(invalid=memoryview(b"x")),
    ):
        state = deepcopy(image)
        change(state["records"][-1])
        evaluator = Counting()
        with pytest.raises(CheckpointError) as raised:
            _restore(state, evaluator, ledger.problem)
        assert raised.value.__cause__ is not None
        assert evaluator.calls == []


def test_a_budget_refusal_after_adopting_a_suspended_retry_keeps_its_reason() -> None:
    evaluator = _ScriptedEvaluator()
    ledger = _ledger(evaluator, retry_limit=1, hard_max_fe=2)
    candidates = _Candidates([1, 2])
    plan = _ids([1, 2])
    suspended = ledger.issue(plan, candidates, owner=_owner(), step=0)
    ledger.suspend_ticket(suspended)
    record = suspended.requests[0]
    evaluator.steps[1] = [("fail_rows", 1)]
    evaluator.available = 1
    ledger.poll()
    assert record.retry_failure is not None
    assert record.state.value == "waiting"

    ledger.mark_left_behind(0)
    ledger.issue(plan, candidates, owner=_owner(), step=0, adopt=record)

    assert record.retry_failure is None
    closing = ledger.poll()[0]
    assert closing.block_status is EvaluationStatus.CANCELLED
    assert closing.error is not None
    assert closing.error.error_type == "BudgetExhausted"
    assert closing.rows_charged is False


def _result_for(
    request: EvaluationRequest, ids: Any, problem: Problem
) -> EvaluationResult:
    values = np.asarray(ids, dtype=np.int64)
    rows = [int(np.flatnonzero(request.candidate_ids == value)[0]) for value in values]
    nested = EvaluationRequest(
        request.request_id,
        values,
        request.payload.take(np.asarray(rows, dtype=np.intp)),
        request.outputs,
        request.metadata,
    )
    result = SerialEvaluator().evaluate_request(nested, problem)
    result.candidate_ids = values
    result.__post_init__()
    return result


def _with_nan(result: EvaluationResult, *, row: int, channel: str) -> EvaluationResult:
    f = np.array(result.f, copy=True)
    g = np.array(result.g, copy=True)
    cv = np.array(result.cv, copy=True)
    if channel == "f":
        f[row, 0] = np.nan
    elif channel == "g":
        g[row, 0] = np.nan
    else:
        cv[row] = np.nan
    return EvaluationResult(f, g, cv, candidate_ids=result.candidate_ids)


def test_a_nan_partial_row_stays_unresolved_while_another_row_completes() -> None:
    def build(request: EvaluationRequest, problem: Problem) -> list[EvaluationUpdate]:
        ids = np.asarray(request.candidate_ids, dtype=np.int64)
        partial = _with_nan(_result_for(request, ids[:2], problem), row=1, channel="f")
        completed = _result_for(request, ids[2:], problem)
        return [
            EvaluationUpdate(
                request.request_id,
                EvaluationStatus.PARTIAL,
                ids[:2],
                partial,
                None,
                0,
            ),
            EvaluationUpdate(
                request.request_id,
                EvaluationStatus.COMPLETED,
                ids[2:],
                completed,
                None,
                1,
            ),
        ]

    evaluator = _MultiUpdateEvaluator(build)
    ledger = _ledger(evaluator)
    ticket = ledger.issue(
        _ids([1, 2, 3]), _Candidates([1, 2, 3]), owner=_owner(), step=0
    )

    arrivals = ledger.poll()

    assert len(arrivals) == 2
    partial, terminal = arrivals
    assert partial.block_status is EvaluationStatus.PARTIAL
    assert partial.candidate_ids.tolist() == [1, 2]
    assert partial.valid == (True, False)
    assert partial.size == 1
    assert partial.error is not None
    assert "NaN in objective 0 of candidate 2" in partial.error.message
    assert terminal.block_status is EvaluationStatus.FAILED
    assert terminal.final
    assert terminal.valid == (True, False)
    assert int(np.asarray(terminal.candidate_ids)[0]) == 3
    assert int(np.asarray(terminal.candidate_ids)[1]) == 2
    assert terminal.size == 1
    assert terminal.error is not None
    assert "NaN in objective 0 of candidate 2" in terminal.error.message
    assert ticket.requests[0].result_rows == [1, 3]
    assert ledger.charged == 3


def test_repeating_a_partial_nan_row_in_the_same_attempt_is_malformed() -> None:
    def build(request: EvaluationRequest, problem: Problem) -> list[EvaluationUpdate]:
        ids = np.asarray(request.candidate_ids, dtype=np.int64)
        partial = _with_nan(_result_for(request, ids[:1], problem), row=0, channel="f")
        completed = _result_for(request, ids[:1], problem)
        return [
            EvaluationUpdate(
                request.request_id,
                EvaluationStatus.PARTIAL,
                ids[:1],
                partial,
                None,
                0,
            ),
            EvaluationUpdate(
                request.request_id,
                EvaluationStatus.COMPLETED,
                ids[:1],
                completed,
                None,
                1,
            ),
        ]

    evaluator = _MultiUpdateEvaluator(build)
    ledger = _ledger(evaluator)
    ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)

    with pytest.raises(EvaluationProtocolError):
        ledger.poll()
    assert ledger.fatal


@pytest.mark.parametrize(
    ("error_type", "message"),
    [
        ("KeyboardInterrupt", "interrupted"),
        ("Timeout", "evaluation timed out"),
        ("TimeoutError", "backend timed out"),
    ],
)
def test_terminal_failure_preserves_interrupt_and_timeout_over_nan_values(
    error_type: str, message: str
) -> None:
    def build(request: EvaluationRequest, problem: Problem) -> EvaluationUpdate:
        ids = np.asarray(request.candidate_ids, dtype=np.int64)
        result = _with_nan(_result_for(request, ids[:1], problem), row=0, channel="f")
        return EvaluationUpdate(
            request.request_id,
            EvaluationStatus.FAILED,
            ids[:1],
            result,
            EvaluationErrorInfo(error_type, message),
            0,
        )

    evaluator = _RepeatingEvaluator(build)
    ledger = _ledger(evaluator)
    ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)

    arrival = ledger.poll()[0]

    assert arrival.block_status is EvaluationStatus.FAILED
    assert arrival.error is not None
    assert arrival.error.error_type == error_type


def test_terminal_live_timeout_error_wins_over_nan_values_whatever_its_type() -> None:
    def build(request: EvaluationRequest, problem: Problem) -> EvaluationUpdate:
        ids = np.asarray(request.candidate_ids, dtype=np.int64)
        result = _with_nan(_result_for(request, ids[:1], problem), row=0, channel="f")
        error = TimeoutError("backend timed out")
        return EvaluationUpdate(
            request.request_id,
            EvaluationStatus.FAILED,
            ids[:1],
            result,
            EvaluationErrorInfo("BackendTimeout", str(error), _live_exception=error),
            0,
        )

    evaluator = _RepeatingEvaluator(build)
    ledger = _ledger(evaluator)
    ledger.issue(_ids([1]), _Candidates([1]), owner=_owner(), step=0)

    arrival = ledger.poll()[0]

    assert arrival.block_status is EvaluationStatus.FAILED
    assert arrival.error is not None
    assert arrival.error.error_type == "BackendTimeout"


def test_terminal_live_timeout_error_survives_an_unresolved_partial_nan_error() -> None:
    def build(request: EvaluationRequest, problem: Problem) -> list[EvaluationUpdate]:
        ids = np.asarray(request.candidate_ids, dtype=np.int64)
        partial = _with_nan(_result_for(request, ids, problem), row=1, channel="cv")
        error = TimeoutError("backend timed out")
        return [
            EvaluationUpdate(
                request.request_id,
                EvaluationStatus.PARTIAL,
                ids,
                partial,
                None,
                0,
            ),
            EvaluationUpdate(
                request.request_id,
                EvaluationStatus.FAILED,
                np.empty(0, dtype=np.int64),
                None,
                EvaluationErrorInfo(
                    "BackendTimeout", str(error), _live_exception=error
                ),
                1,
            ),
        ]

    evaluator = _MultiUpdateEvaluator(build)
    ledger = _ledger(evaluator)
    ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)

    _, terminal = ledger.poll()

    assert terminal.block_status is EvaluationStatus.FAILED
    assert terminal.error is not None
    assert terminal.error.error_type == "BackendTimeout"


def test_a_completed_terminal_update_still_retries_the_unresolved_nan_row() -> None:
    class AttemptMultiUpdate(_MultiUpdateEvaluator):
        def __init__(self, build: Any) -> None:
            super().__init__(build)
            self.attempts: set[tuple[int, int]] = set()

        def collect(self, handle: EvaluationHandle, *, wait: bool = True):
            request, problem = handle.backend_token
            key = (
                int(request.request_id),
                int(request.metadata.get("attempt", 0)),
            )
            if key in self.attempts:
                return []
            self.attempts.add(key)
            updates = self._build(request, problem)
            if updates:
                handle._delivered_sequence = updates[-1].sequence
            return updates

    def build(request: EvaluationRequest, problem: Problem) -> list[EvaluationUpdate]:
        attempt = int(request.metadata.get("attempt", 0))
        ids = np.asarray(request.candidate_ids, dtype=np.int64)
        if attempt == 0:
            partial = _with_nan(
                _result_for(request, ids[:1], problem), row=0, channel="f"
            )
            completed = _result_for(request, ids[1:], problem)
            return [
                EvaluationUpdate(
                    request.request_id,
                    EvaluationStatus.PARTIAL,
                    ids[:1],
                    partial,
                    None,
                    0,
                ),
                EvaluationUpdate(
                    request.request_id,
                    EvaluationStatus.COMPLETED,
                    ids[1:],
                    completed,
                    None,
                    1,
                ),
            ]
        completed = _result_for(request, ids, problem)
        return [
            EvaluationUpdate(
                request.request_id,
                EvaluationStatus.COMPLETED,
                ids,
                completed,
                None,
                0,
            )
        ]

    evaluator = AttemptMultiUpdate(build)
    ledger = _ledger(evaluator, retry_limit=1)
    ticket = ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)

    arrivals = ledger.poll()

    assert len(arrivals) == 3
    partial, terminal, retried = arrivals
    assert partial.block_status is EvaluationStatus.PARTIAL
    assert partial.candidate_ids.tolist() == [1]
    assert partial.valid == (False,)
    assert terminal.block_status is EvaluationStatus.FAILED
    assert not terminal.final
    assert terminal.candidate_ids.tolist() == [2, 1]
    assert terminal.valid == (True, False)
    assert terminal.error is not None
    assert "NaN in objective 0 of candidate 1" in terminal.error.message
    assert retried.block_status is EvaluationStatus.COMPLETED
    assert retried.final
    assert retried.candidate_ids.tolist() == [1]
    assert retried.valid == (True,)
    assert ticket.requests[0].result_rows == [2, 1]
    assert ledger.charged == 3


def test_terminal_failure_recovers_an_unresolved_partial_nan_error() -> None:
    def build(request: EvaluationRequest, problem: Problem) -> list[EvaluationUpdate]:
        ids = np.asarray(request.candidate_ids, dtype=np.int64)
        partial = _with_nan(_result_for(request, ids, problem), row=1, channel="cv")
        return [
            EvaluationUpdate(
                request.request_id,
                EvaluationStatus.PARTIAL,
                ids,
                partial,
                None,
                0,
            ),
            EvaluationUpdate(
                request.request_id,
                EvaluationStatus.FAILED,
                np.empty(0, dtype=np.int64),
                None,
                EvaluationErrorInfo("Boom", "later terminal failure"),
                1,
            ),
        ]

    evaluator = _MultiUpdateEvaluator(build)
    ledger = _ledger(evaluator)
    ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)

    partial, terminal = ledger.poll()

    assert partial.error is not None
    assert "NaN in constraint violation of candidate 2" in partial.error.message
    assert terminal.block_status is EvaluationStatus.FAILED
    assert terminal.final
    assert terminal.candidate_ids.tolist() == [2]
    assert terminal.valid == (False,)
    assert terminal.error is not None
    assert "NaN in constraint violation of candidate 2" in terminal.error.message


def test_redelivered_nan_updates_use_the_raw_payload_digest() -> None:
    class RedeliveredNaN(_ScriptedEvaluator):
        def __init__(self) -> None:
            super().__init__()
            self.version = 1
            self.deliver = True

        def collect(
            self, handle: EvaluationHandle, *, wait: bool = True
        ) -> list[EvaluationUpdate]:
            if not self.deliver:
                return []
            request, problem = handle.backend_token
            ids = np.asarray(request.candidate_ids, dtype=np.int64)
            result = _result_for(request, ids, problem)
            if self.version == 1:
                result = _with_nan(result, row=1, channel="f")
            handle._delivered_sequence = 0
            return [
                EvaluationUpdate(
                    request.request_id,
                    EvaluationStatus.PARTIAL,
                    ids,
                    result,
                    None,
                    0,
                )
            ]

    evaluator = RedeliveredNaN()
    ledger = _ledger(evaluator)
    ledger.issue(_ids([1, 2]), _Candidates([1, 2]), owner=_owner(), step=0)
    assert len(ledger.poll()) == 1
    assert not ledger.fatal

    evaluator.version = 2
    with pytest.raises(EvaluationProtocolError):
        ledger.poll()
    assert ledger.fatal
