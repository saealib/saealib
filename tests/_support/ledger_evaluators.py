"""Evaluators that deliver prepared updates on demand from ledger tests."""

from __future__ import annotations

from typing import Any

import numpy as np

from _support.sticky import StickyDict, StickyList, StickySet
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
from saealib.problem import Problem


class LedgerScriptedEvaluator(Evaluator):
    """Deliver prepared update blocks, one per collect call, when enabled."""

    def __init__(self) -> None:
        self.submitted: list[EvaluationRequest] = StickyList()
        self.steps: dict[int, list[tuple[str, int]]] = StickyDict()
        self.available = 0
        self.rollback = True
        self.reattachable = True
        self.cancellation = True
        self.detachment = False
        self.cancelled: list[int] = StickyList()
        self.detached: list[int] = StickyList()
        self.applied: dict[int, set[int]] = StickyDict()
        self.completion_times: dict[int, float] = StickyDict()
        self.ack_failures: dict[int, int] = StickyDict()
        self.acknowledged: list[tuple[int, int]] = StickyList()
        self.collect_error: BaseException | None = None
        self.collect_errors: list[BaseException] = StickyList()
        self.reject_requests: set[int] = StickySet()
        self.reject_attempts: set[int] = StickySet()
        self.ledger: Any = None
        self.submit_observations: list[tuple[int, str, int]] = StickyList()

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


class SilentEvaluator(Evaluator):
    """Accept submissions and never deliver an update."""

    def __init__(self) -> None:
        self.submitted: list[EvaluationRequest] = StickyList()
        self.cancelled: list[int] = StickyList()
        self.detached: list[int] = StickyList()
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


class RepeatingEvaluator(Evaluator):
    """Redeliver one prepared update on every collect call unless silent."""

    def __init__(self, build: Any) -> None:
        self._build = build
        self.submitted: list[EvaluationRequest] = StickyList()
        self.acknowledged: list[tuple[int, int]] = StickyList()
        self.ack_failures: dict[int, int] = StickyDict()
        self.cancellation = True
        self.detachment = True
        self.detached: list[int] = StickyList()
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


class MultiUpdateEvaluator(Evaluator):
    """Return several prepared updates from one collect call."""

    def __init__(self, build: Any) -> None:
        self._build = build
        self.submitted: list[EvaluationRequest] = StickyList()
        self.acknowledged: list[tuple[int, int]] = StickyList()
        self.ack_failures: dict[int, int] = StickyDict()
        self.cancellation = True
        self.detachment = False
        self.delivered: set[int] = StickySet()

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
