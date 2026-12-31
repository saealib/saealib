"""Evaluators that deliver prepared updates after a number of polls."""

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


class PollEvaluator(Evaluator):
    """Complete each request after a fixed number of silent polls."""

    def __init__(self, *, delay: int = 1) -> None:
        self.delay = delay
        self.waiting: dict[int, int] = StickyDict()
        self.script: dict[int, list[str]] = StickyDict()
        self.submitted: list[EvaluationRequest] = StickyList()
        self.updates: list[EvaluationUpdate] = StickyList()
        self.failed: set[int] = StickySet()
        self.default_script: list[str] = ["complete"]
        self.fail_fidelity: set[int] = StickySet()
        self.fail_submit: BaseException | None = None
        self.fail_promotion: BaseException | None = None
        self.promotion_attempts: list[EvaluationRequest] = StickyList()
        self.cancelled: list[int] = StickyList()
        self.applied: dict[int, set[int]] = StickyDict()
        self.hold: dict[int, int] = StickyDict()
        self.advantage = 100.0

    def evaluate_batch(self, x: Any, problem: Problem) -> EvaluationResult:
        return SerialEvaluator().evaluate_batch(x, problem)

    def submit(self, request: EvaluationRequest, problem: Problem) -> EvaluationHandle:
        if "promotion_of" in request.metadata:
            self.promotion_attempts.append(request)
        if self.fail_promotion is not None and "promotion_of" in request.metadata:
            error, self.fail_promotion = self.fail_promotion, None
            raise error
        if self.fail_submit is not None:
            error, self.fail_submit = self.fail_submit, None
            raise error
        self.submitted.append(request)
        return EvaluationHandle(
            request.request_id,
            EvaluationStatus.PENDING,
            backend_token=(request, problem),
        )

    def acknowledge(self, handle: EvaluationHandle, sequence: int) -> None:
        super().acknowledge(handle, sequence)

    def cancel(self, handle: EvaluationHandle) -> bool:
        self.cancelled.append(int(handle.request_id))
        handle.status = EvaluationStatus.CANCELLED
        return True

    def collect(
        self, handle: EvaluationHandle, *, wait: bool = True
    ) -> list[EvaluationUpdate]:
        request, problem = handle.backend_token
        request_id = int(request.request_id)
        left = self.waiting.get(request_id, self.delay)
        if left > 0:
            self.waiting[request_id] = left - 1
            return []
        held = self.hold.get(request_id, 0)
        if held:
            self.hold[request_id] = held - 1
            return []
        kinds = self.script.setdefault(request_id, list(self.default_script))
        kind = kinds.pop(0) if len(kinds) > 1 else "complete"
        if kind == "silent":
            return []
        sequence = max(handle._delivered_sequence, handle._acknowledged_sequence) + 1
        handle._delivered_sequence = sequence
        ids = np.asarray(request.candidate_ids, dtype=np.int64)
        fidelity = int(request.metadata.get("fidelity", 0))
        if request_id in self.failed or fidelity in self.fail_fidelity:
            update = EvaluationUpdate(
                request.request_id,
                EvaluationStatus.FAILED,
                ids,
                None,
                EvaluationErrorInfo("Boom", "request failed"),
                sequence,
            )
            self.updates.append(update)
            return [update]
        done = self.applied.get(request_id, set())
        remaining = [int(value) for value in ids if int(value) not in done]
        ids = np.asarray(remaining, dtype=np.int64)
        if kind == "fail":
            update = EvaluationUpdate(
                request.request_id,
                EvaluationStatus.FAILED,
                ids,
                None,
                EvaluationErrorInfo("Boom", "the scripted request failed"),
                sequence,
            )
            self.updates.append(update)
            return [update]
        if kind == "partial":
            ids = ids[:1]
        self.applied[request_id] = set(done) | set(ids.tolist())
        result = self._result(request, ids, problem, fidelity)
        update = EvaluationUpdate(
            request.request_id,
            (
                EvaluationStatus.PARTIAL
                if kind == "partial"
                else EvaluationStatus.COMPLETED
            ),
            ids,
            result,
            None,
            sequence,
        )
        self.updates.append(update)
        return [update]

    def _result(
        self,
        request: EvaluationRequest,
        ids: np.ndarray,
        problem: Problem,
        fidelity: int,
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
        result.f = np.asarray(result.f, dtype=np.float64) + self.advantage * fidelity
        result.candidate_ids = np.array(ids, dtype=np.int64)
        result.__post_init__()
        return result


UNKNOWN_CANDIDATE_ID = 10_000


class HeldSerialEvaluator(SerialEvaluator):
    """Deliver the synchronous result only after one empty poll."""

    def __init__(self) -> None:
        self.held: set[int] = StickySet()

    def submit(self, request: Any, problem: Problem) -> Any:
        handle = super().submit(request, problem)
        self.held.add(int(handle.request_id))
        return handle

    def collect(self, handle: Any, *, wait: bool = True) -> Any:
        request_id = int(handle.request_id)
        if request_id in self.held:
            self.held.discard(request_id)
            return []
        return super().collect(handle, wait=wait)


class MalformedEvaluator(HeldSerialEvaluator):
    """Hold one poll, then name a candidate the request does not carry."""

    def collect(self, handle: Any, *, wait: bool = True) -> Any:
        updates = super().collect(handle, wait=wait)
        if not updates:
            return updates
        return [
            EvaluationUpdate(
                update.request_id,
                update.status,
                np.array([UNKNOWN_CANDIDATE_ID], dtype=np.int64),
                update.result,
                update.error,
                update.sequence,
            )
            for update in updates
        ]
