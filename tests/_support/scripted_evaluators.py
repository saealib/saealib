"""Evaluators that deliver prepared updates on demand."""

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


class ScriptedEvaluator(Evaluator):
    """Deliver prepared update blocks for the requests a run submits."""

    def __init__(self) -> None:
        self.submitted: list[EvaluationRequest] = StickyList()
        self.updates: list[EvaluationUpdate] = StickyList()
        self.script: dict[int, list[tuple[str, int]]] = StickyDict()
        self.default_script: list[tuple[str, int]] = [("complete", 0)]
        self.delays: dict[int, int] = StickyDict()
        self.applied: dict[int, set[int]] = StickyDict()
        self.fail_submit: BaseException | None = None
        self.fail_requests: set[int] = StickySet()
        self.fail_collect: BaseException | None = None
        self.fail_ack: BaseException | None = None
        self.malformed = False
        self.cancelled: list[int] = StickyList()
        self.collects = 0

    def evaluate_batch(self, x: Any, problem: Problem) -> EvaluationResult:
        return SerialEvaluator().evaluate_batch(x, problem)

    def submit(self, request: EvaluationRequest, problem: Problem) -> EvaluationHandle:
        if self.fail_submit is not None:
            error, self.fail_submit = self.fail_submit, None
            raise error
        if int(request.request_id) in self.fail_requests:
            raise RuntimeError("the queued request failed")
        self.applied.pop(int(request.request_id), None)
        self.submitted.append(request)
        return EvaluationHandle(
            request.request_id,
            EvaluationStatus.PENDING,
            backend_token=(request, problem),
        )

    def acknowledge(self, handle: EvaluationHandle, sequence: int) -> None:
        if self.fail_ack is not None:
            error, self.fail_ack = self.fail_ack, None
            raise error
        super().acknowledge(handle, sequence)

    def cancel(self, handle: EvaluationHandle) -> bool:
        self.cancelled.append(int(handle.request_id))
        handle.status = EvaluationStatus.CANCELLED
        return True

    def collect(
        self, handle: EvaluationHandle, *, wait: bool = True
    ) -> list[EvaluationUpdate]:
        self.collects += 1
        if self.fail_collect is not None:
            error, self.fail_collect = self.fail_collect, None
            raise error
        request, problem = handle.backend_token
        request_id = int(request.request_id)
        remaining = self.delays.get(request_id, 0)
        if remaining:
            self.delays[request_id] = remaining - 1
            return []
        steps = self.script.setdefault(request_id, list(self.default_script))
        kind, count = steps.pop(0) if steps else ("complete", 0)
        if kind == "silent":
            return []
        sequence = max(handle._delivered_sequence, handle._acknowledged_sequence) + 1
        handle._delivered_sequence = sequence
        done = set(self.applied.get(request_id, ()))
        remaining_ids = [
            int(value) for value in request.candidate_ids if int(value) not in done
        ]
        if kind in {"fail", "missing"}:
            if self.malformed:
                remaining_ids = [int(value) + 1000 for value in request.candidate_ids]
            update = EvaluationUpdate(
                request.request_id,
                EvaluationStatus.FAILED,
                np.asarray(remaining_ids, dtype=np.int64),
                None,
                EvaluationErrorInfo("Boom", "scripted failure"),
                sequence,
            )
            self.updates.append(update)
            return [update]
        ids = np.asarray(
            remaining_ids[: max(1, count)] if kind == "partial" else remaining_ids,
            dtype=np.int64,
        )
        self.applied[request_id] = done | set(ids.tolist())
        update = EvaluationUpdate(
            request.request_id,
            (
                EvaluationStatus.PARTIAL
                if kind == "partial"
                else EvaluationStatus.COMPLETED
            ),
            ids,
            self._result(request, ids, problem),
            None,
            sequence,
        )
        self.updates.append(update)
        return [update]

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
        result.candidate_ids = np.array(ids, dtype=np.int64)
        result.__post_init__()
        return result


class RefusingEvaluator(ScriptedEvaluator):
    """Refuse to cancel or detach a submitted request."""

    def cancel(self, handle: Any) -> bool:
        return False

    def detach(self, handle: Any) -> bool:
        return False


class PartialScriptedEvaluator(ScriptedEvaluator):
    def submit(self, request, problem):
        handle = super().submit(request, problem)
        if len(self.submitted) == 2:
            self.script[int(request.request_id)] = [
                ("partial", 1),
                ("partial", 1),
                ("complete", 0),
            ]
        return handle


class ReversedDelivery(ScriptedEvaluator):
    """Hold the first request of a plan and deliver its partner first."""

    def __init__(self) -> None:
        super().__init__()
        self.reverse = False
        self.held: int | None = None
        self.delivered: list[int] = StickyList()

    def collect(self, handle, *, wait=True):
        request, _problem = handle.backend_token
        request_id = int(request.request_id)
        if self.reverse and self.held is None:
            self.held = request_id
            return []
        updates = super().collect(handle, wait=wait)
        if updates:
            self.delivered.append(request_id)
        return updates


class HeldEvaluator(ScriptedEvaluator):
    """Delay every request and hold the ones a test keeps from arriving."""

    def __init__(self, *, delay: int = 0) -> None:
        super().__init__()
        self.delay = delay
        self.hold_new = False
        self.held: list[int] = StickyList()
        self.active = 0
        self.max_active = 0
        self.closed: set[int] = StickySet()

    def submit(self, request, problem):
        handle = super().submit(request, problem)
        request_id = int(request.request_id)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.delays[request_id] = 100_000 if self.hold_new else self.delay
        if self.hold_new:
            self.held.append(request_id)
        return handle

    def release(self, request_id: int) -> None:
        """Let a held request complete on the next poll."""
        self.delays[request_id] = 0

    def collect(self, handle, *, wait=True):
        updates = super().collect(handle, wait=wait)
        for update in updates:
            request_id = int(update.request_id)
            if (
                update.status in (EvaluationStatus.COMPLETED, EvaluationStatus.FAILED)
                and request_id not in self.closed
            ):
                self.closed.add(request_id)
                self.active -= 1
        return updates


class FidelityOffsetEvaluator(ScriptedEvaluator):
    """Add ten times the request fidelity to true values."""

    def _result(self, request, ids, problem):
        result = super()._result(request, ids, problem)
        offset = 10.0 * float(request.metadata.get("fidelity", 0) or 0)
        return EvaluationResult(
            result.f + offset,
            result.g,
            candidate_ids=result.candidate_ids,
            cost=result.cost,
            noise=result.noise,
            outputs=result.outputs,
        )
