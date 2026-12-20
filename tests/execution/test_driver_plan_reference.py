"""Differential test of the delivery rules against an independent reference model.

The reference model is written here, not imported from the runtime: from a
scripted sequence of arrivals grouped by the call that produced them it computes
the deliveries a run must make (plan, final flag, written row IDs, their values
and the archive rows they append).  The test compares the runtime's role calls
and working archive against it after every call.

The module runs by default; ``SAEALIB_DIFFERENTIAL_SEEDS`` widens the seed count.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from _support.warnings import allows_skipped_evaluation
from test_driver_refill import Node, PollEvaluator, _make

from saealib.execution.driving import StepStatus
from saealib.execution.evaluator import (
    EvaluationErrorInfo,
    EvaluationHandle,
    EvaluationRequest,
    EvaluationStatus,
    EvaluationUpdate,
    SerialEvaluator,
)
from saealib.execution.ledger import EvaluationPlan, PlannedEvaluation
from saealib.policies.evaluation import _aggregate_repeated_updates
from saealib.problem import Problem

_SHAPES = ("single", "multi", "split", "native_replicate", "metadata_replicate")
_BEHAVIOURS = (
    ("complete",),
    ("silent_complete", "complete"),
    ("partial_complete", "complete"),
    ("fail",),
)


# ------------------------------------------------------------- the script


@dataclass(frozen=True)
class Script:
    """One generated run: the plan shape of each step and the record outcomes."""

    seed: int
    refill: bool
    max_pending: int | None
    completion: str
    shapes: tuple[str, ...]
    behaviours: tuple[tuple[str, ...], ...]
    n: int = 2
    partial_first: bool = False


def _script(seed: int) -> Script:
    rng = random.Random(seed)
    refill = bool(rng.getrandbits(1))
    completion = (
        "complete_batch"
        if refill
        else rng.choice(("complete_batch", "partial_allowed"))
    )
    steps = rng.randint(2, 4)
    count = 1 if rng.getrandbits(1) else 2
    shapes = ["single"] + [
        rng.choice((*_SHAPES, "candidates_only")) for _ in range(steps - 1)
    ]
    behaviours = []
    for _ in range(12):
        kinds = tuple(rng.choice(_BEHAVIOURS))
        if completion != "partial_allowed":
            kinds = tuple(
                "complete" if kind == "partial_complete" else kind for kind in kinds
            )
        behaviours.append(kinds)
    pending: int | None = rng.choice((1, 2, 3))
    partial_first = False
    if seed % 3 == 0:
        # A family that reaches partial deliveries: nothing splits without a
        # pending limit, the plan is one request of several rows and the
        # records answer with a partial, then a silent collect, then a final.
        refill = False
        completion = "partial_allowed"
        count = 2
        pending = None
        shapes = ["single"] * len(shapes)
        behaviours[0] = ("partial_complete", "complete")
        partial_first = True
    return Script(
        seed=seed,
        refill=refill,
        max_pending=pending,
        completion=completion,
        shapes=tuple(shapes),
        behaviours=tuple(behaviours),
        n=count,
        partial_first=partial_first,
    )


def _plan(shape: str, ids: np.ndarray, step: int) -> EvaluationPlan:
    ids = np.asarray(ids, dtype=np.int64)
    marker = {"plan_step": step}
    if shape == "multi":
        half = max(1, len(ids) // 2)
        return EvaluationPlan(
            requests=(
                PlannedEvaluation(candidate_ids=ids[:half], metadata=marker),
                PlannedEvaluation(candidate_ids=ids[half:], metadata=marker),
            )
        )
    if shape == "native_replicate":
        return EvaluationPlan.of(ids, replicates=2, metadata=marker)
    if shape == "metadata_replicate":
        return EvaluationPlan(
            requests=(
                PlannedEvaluation(
                    candidate_ids=ids,
                    replicates=2,
                    metadata={**marker, "replicate": 0},
                ),
            )
        )
    return EvaluationPlan.of(ids, metadata=marker)


class ScriptedNode(Node):
    """A node whose proposal shape comes from the script and that logs deliveries."""

    def __init__(self, script: Script, calls: list[int]) -> None:
        super().__init__(n=script.n, completion=script.completion)
        self.supports_async_refill = script.refill
        self.script = script
        self.calls = calls
        self.plan_factory = self._plan
        self.delivery_log: list[dict[str, Any]] = []
        self.proposals: list[dict[str, Any]] = []
        self.completed_ids: list[tuple[int, ...]] = []
        self.payloads: dict[int, tuple[Any, int]] = {}

    def _proposal(self, population, progress, limit):
        proposal = super()._proposal(population, progress, limit)
        for position, identifier in enumerate(
            proposal.candidates.get_array("id")[: len(proposal.candidates)]
        ):
            self.payloads[int(identifier)] = (proposal.candidates, position)
        self.completed_ids.append(
            tuple(
                int(value)
                for value in proposal.candidates.get_array("id")[
                    : len(proposal.candidates)
                ]
            )
        )
        self.proposals.append(
            {
                "call": self.calls[0],
                "step": progress.step,
                "candidates": len(proposal.candidates),
                "requests": bool(proposal.plan.requests),
                "request_ids": [
                    tuple(int(value) for value in request.candidate_ids)
                    for request in proposal.plan.requests
                    for _ in range(
                        max(
                            1,
                            int(request.replicates),
                            int(getattr(proposal.plan, "replicates", 1) or 1),
                        )
                    )
                ],
                "shape": self.script.shapes[
                    min(progress.step, len(self.script.shapes) - 1)
                ],
                "max_pending": self.script.max_pending,
                "replicates": max(
                    1,
                    int(getattr(proposal.plan, "replicates", 1) or 1),
                    max(
                        (int(request.replicates) for request in proposal.plan.requests),
                        default=1,
                    ),
                ),
            }
        )
        return proposal

    def _plan(self, ids: np.ndarray, progress: Any) -> EvaluationPlan:
        shape = self.script.shapes[min(progress.step, len(self.script.shapes) - 1)]
        if shape == "candidates_only":
            return EvaluationPlan()
        return _plan(shape, ids, progress.step)

    def apply_results(self, results, population, archive, *, progress, comparator=None):
        evaluated = np.asarray(results.evaluated, dtype=bool)
        arrived = np.asarray(results.arrived, dtype=bool)
        ids = np.asarray(results.candidates.get_array("id")[: len(results.candidates)])
        self.delivery_log.append(
            {
                "call": self.calls[0],
                "plan": results.predictions,
                "final": results.final,
                "arrived": ids[arrived].tolist(),
                "evaluated": ids[evaluated].tolist(),
                "ids": ids.tolist(),
                "f": np.asarray(
                    results.candidates.get_array("f")[: len(results.candidates)]
                ).tolist(),
                "archive": archive.get_array("id")[: len(archive)].tolist(),
            }
        )
        return super().apply_results(
            results, population, archive, progress=progress, comparator=comparator
        )


# --------------------------------------------------------- the evaluator


@dataclass
class Produced:
    """One arrival the evaluator produced, with the call that produced it."""

    call: int
    order: int
    request_id: int
    candidate_ids: tuple[int, ...]
    plan_step: int
    final: bool
    valid_ids: tuple[int, ...]
    f: tuple[tuple[float, ...], ...]
    g: tuple[tuple[float, ...], ...]
    cv: tuple[float, ...]
    status: str
    partial_silent: bool = False
    sequence: int = 0
    serial: int = -1


class DifferentialEvaluator(PollEvaluator):
    """Produce the script's outcomes and record every arrival it produced."""

    def __init__(self, script: Script) -> None:
        super().__init__(delay=0)
        self.script = script
        self.call = 0
        self.records: dict[int, tuple[tuple[int, ...], int]] = {}
        self.behaviour: dict[int, tuple[str, ...]] = {}
        self.collects: dict[int, int] = {}
        self.applied: dict[int, set[int]] = {}
        self.created: dict[int, int] = {}
        self.order = 0
        self.produced: list[Produced] = []
        self.collected: dict[int, list[int]] = {}
        self.identities: dict[int, tuple[tuple[int, ...], int, int]] = {}
        self.variants: dict[int, int] = {}
        self.delivered_variant: dict[int, int] = {}
        self.delivered_request: dict[int, int] = {}
        self.request_payloads: dict[int, Any] = {}
        self.problem: Any = None

    def _record(self, request: EvaluationRequest) -> int:
        request_id = int(request.request_id)
        if request_id in self.records:
            return request_id
        index = len(self.records)
        self.records[request_id] = (
            tuple(int(value) for value in request.candidate_ids),
            int(request.metadata.get("plan_step", 0)),
        )
        self.variants[request_id] = int(request.metadata.get("variant", 0))
        self.request_payloads[request_id] = request.payload
        self.identities[request_id] = (
            *self.records[request_id],
            int(getattr(request, "replicate", 0)),
        )
        self.behaviour[request_id] = self.script.behaviours[
            index % len(self.script.behaviours)
        ]
        self.created[request_id] = self.call
        return request_id

    def submit(self, request: EvaluationRequest, problem: Problem) -> EvaluationHandle:
        self._record(request)
        return super().submit(request, problem)

    def collect(
        self, handle: EvaluationHandle, *, wait: bool = True
    ) -> list[EvaluationUpdate]:
        request, problem = handle.backend_token
        self.problem = problem
        request_id = int(request.request_id)
        self.collected.setdefault(self.call, []).append(request_id)
        held = self.hold.get(request_id, 0)
        if held:
            self.hold[request_id] = held - 1
            return []
        if self.call <= self.created.get(request_id, -1):
            return []
        kinds = self.behaviour.get(request_id, ("complete",))
        position = self.collects.get(request_id, 0)
        if position >= len(kinds):
            kind = "complete"
            self.collects[request_id] = position + 1
        else:
            self.collects[request_id] = position + 1
            kind = kinds[position]
        if kind == "silent_complete":
            if position == 0:
                return []
            kind = "complete"
        sequence = max(handle._delivered_sequence, handle._acknowledged_sequence) + 1
        handle._delivered_sequence = sequence
        ids = np.asarray(request.candidate_ids, dtype=np.int64)
        applied = self.applied.setdefault(request_id, set())
        ids = np.array(
            [value for value in ids if int(value) not in applied], dtype=np.int64
        )
        status = "completed"
        valid = ids
        final = True
        if kind == "partial_complete":
            valid = ids[:1]
            status = "partial"
            final = False
        elif kind == "fail":
            status = "failed"
        applied.update(map(int, valid))
        if kind == "partial_complete" and self.script.partial_first:
            self.hold[request_id] = 1
        for value in valid:
            self.delivered_variant[int(value)] = int(request.metadata.get("variant", 0))
            self.delivered_request[int(value)] = request_id
        rows = [
            int(np.flatnonzero(request.candidate_ids == value)[0]) for value in valid
        ]
        result = None
        if status != "failed":
            nested = EvaluationRequest(
                request.request_id,
                valid,
                request.payload.take(np.asarray(rows, dtype=np.intp)),
                request.outputs,
                request.metadata,
            )
            result = SerialEvaluator().evaluate_request(nested, problem)
            result.candidate_ids = np.array(valid, dtype=np.int64)
            result.__post_init__()
        candidate_ids, plan_step = self.records[request_id]
        self.produced.append(
            Produced(
                call=self.call,
                partial_silent=kind == "partial_complete" and self.script.partial_first,
                order=self.order,
                request_id=request_id,
                sequence=sequence,
                serial=self.order,
                candidate_ids=candidate_ids,
                plan_step=plan_step,
                final=final,
                valid_ids=tuple(int(v) for v in valid) if result is not None else (),
                f=() if result is None else tuple(tuple(row) for row in result.f),
                g=() if result is None else tuple(tuple(row) for row in result.g),
                cv=() if result is None else tuple(float(v) for v in result.cv),
                status=status,
            )
        )
        self.order += 1
        return [
            EvaluationUpdate(
                request.request_id,
                EvaluationStatus(status),
                np.asarray(valid, dtype=np.int64),
                result,
                (
                    EvaluationErrorInfo("Scripted", "the scripted request failed")
                    if result is None
                    else None
                ),
                sequence,
            )
        ]


# ------------------------------------------------------ the reference model


@dataclass(frozen=True)
class ExpectedDelivery:
    """One delivery the reference model expects."""

    plan_step: int
    final: bool
    arrived: tuple[int, ...]
    values: tuple[tuple[int, tuple[float, ...]], ...]
    archive: tuple[int, ...]


def _candidate_groups(arrivals: list[Produced]) -> dict[tuple[int, ...], list[int]]:
    """Return one plan's request IDs grouped by the candidate set they evaluate."""
    groups: dict[tuple[int, ...], list[int]] = {}
    for arrival in arrivals:
        groups.setdefault(arrival.candidate_ids, [])
        if arrival.request_id not in groups[arrival.candidate_ids]:
            groups[arrival.candidate_ids].append(arrival.request_id)
    return groups


def _expected_requests(
    requests: list[tuple[int, ...]], shape: str, max_pending: int | None
) -> list[tuple[int, ...]]:
    """Return the requests a plan issues after the contract's split rule."""
    if (
        max_pending is None
        or len(requests) != 1
        or shape not in ("single", "split")
        or len(requests[0]) <= 1
    ):
        return [ids for ids in requests if ids]
    ids = requests[0]
    chunks = len(ids) if max_pending == 1 else min(max_pending, len(ids))
    if chunks <= 1:
        return requests
    size, extra = divmod(len(ids), chunks)
    out: list[tuple[int, ...]] = []
    start = 0
    for index in range(chunks):
        width = size + (1 if index < extra else 0)
        out.append(ids[start : start + width])
        start += width
    return out


def reference_deliveries(
    produced: list[Produced],
    completion: str,
    proposals: list[dict[str, Any]],
) -> list[ExpectedDelivery]:
    """Return the deliveries the arrivals and proposals establish, in order."""
    polls: dict[int, int] = {}
    counters: dict[int, int] = {}
    for arrival in sorted(produced, key=lambda item: item.order):
        index = counters.get(arrival.request_id, 0)
        polls[id(arrival)] = index
        if arrival.status == "partial" and arrival.partial_silent:
            counters[arrival.request_id] = index + 1
        else:
            counters[arrival.request_id] = index
    ordered = sorted(produced, key=lambda arrival: (arrival.call, arrival.serial))
    by_step: dict[int, list[Produced]] = {}
    for arrival in ordered:
        by_step.setdefault(arrival.plan_step, []).append(arrival)
    groups: dict[int, dict[tuple[int, ...], list[int]]] = {
        step: _candidate_groups(arrivals) for step, arrivals in by_step.items()
    }
    expected_groups: dict[int, list[tuple[int, ...]]] = {}
    for proposal in proposals:
        if proposal["request_ids"]:
            expected_groups[proposal["step"]] = _expected_requests(
                proposal["request_ids"], proposal["shape"], proposal["max_pending"]
            )
    consumed: dict[int, int] = {step: 0 for step in by_step}
    written: dict[int, set[int]] = {}
    archive: list[int] = []
    expected: list[ExpectedDelivery] = []
    last_poll: dict[int, int] = {}
    for arrival in ordered:
        last_poll[arrival.call] = max(
            last_poll.get(arrival.call, 0), polls[id(arrival)]
        )
    proposal_moments = {
        (proposal["call"], last_poll.get(proposal["call"], 0) + 1): proposal["call"]
        for proposal in proposals
        if proposal["candidates"] and not proposal["requests"]
    }
    moments = sorted(
        {(arrival.call, polls[id(arrival)]) for arrival in ordered}
        | set(proposal_moments)
    )
    for call, poll in moments:
        due: list[
            tuple[int, int, list[int], list[tuple[int, tuple[float, ...]]], bool]
        ] = []
        for step, plan_arrivals in by_step.items():
            seen = [a for a in plan_arrivals if (a.call, polls[id(a)]) <= (call, poll)]
            new = seen[consumed[step] :]
            if not new:
                continue
            planned = expected_groups.get(step)
            if planned is not None:
                finals: dict[tuple[int, ...], int] = {}
                for arrival in seen:
                    if arrival.final:
                        finals[arrival.candidate_ids] = (
                            finals.get(arrival.candidate_ids, 0) + 1
                        )
                wanted_counts: dict[tuple[int, ...], int] = {}
                for wanted in planned:
                    wanted_counts[wanted] = wanted_counts.get(wanted, 0) + 1
                ready = all(
                    finals.get(wanted, 0) >= count
                    for wanted, count in wanted_counts.items()
                )
            else:
                ready = all(
                    any(a.final and a.request_id == request_id for a in seen)
                    for request_ids in groups[step].values()
                    for request_id in request_ids
                )
            proposal = next(
                (
                    item
                    for item in proposals
                    if int(item["step"]) == step and item["call"] <= call
                ),
                None,
            )
            if proposal is not None:
                # Only an unsplit, single-request, non-replicate plan
                # may be delivered before it is complete.
                single = planned is not None and len(planned) == 1
                repeated = int(proposal["replicates"]) > 1
            else:
                single = len(groups.get(step, {})) == 1
                repeated = any(len(ids) > 1 for ids in groups.get(step, {}).values())
            if not ready and not (
                completion == "partial_allowed" and single and not repeated
            ):
                continue
            ids, values = _reference_values(seen, new, groups[step])
            if not ready and not ids:
                continue
            written.setdefault(step, set()).update(ids)
            finals = [a.serial for a in new if a.final]
            keys = [a.serial for a in new]
            making = max(finals) if ready and finals else min(keys)
            due.append((making, step, ids, values, ready))
            consumed[step] = len(seen)
        for _, step, ids, values, ready in sorted(
            due, key=lambda item: (item[0], item[1])
        ):
            archive.extend(ids)
            expected.append(
                ExpectedDelivery(
                    plan_step=step,
                    final=ready,
                    arrived=tuple(ids),
                    values=tuple(values),
                    archive=tuple(archive),
                )
            )
        for proposal in proposals:
            if proposal_moments.get((call, poll)) is None:
                break
            if proposal["call"] != call:
                continue
            if proposal["candidates"] and not proposal["requests"]:
                expected.append(
                    ExpectedDelivery(
                        plan_step=proposal["step"],
                        final=True,
                        arrived=(),
                        values=(),
                        archive=tuple(archive),
                    )
                )
    return expected


def _reference_values(
    arrivals: list[Produced],
    new: list[Produced],
    requests: dict[tuple[int, ...], list[int]],
) -> tuple[list[int], list[tuple[int, tuple[float, ...]]]]:
    ids: list[int] = []
    values: list[tuple[int, tuple[float, ...]]] = []
    for candidate_ids, request_ids in sorted(
        requests.items(), key=lambda item: min(item[1])
    ):
        group = [a for a in arrivals if a.request_id in request_ids]
        if len(request_ids) > 1:
            view = _GroupView(
                tuple(
                    _RequestRow(request_id, candidate_ids) for request_id in request_ids
                )
            )
            updates = {
                request_id: [_as_update(a) for a in group if a.request_id == request_id]
                for request_id in request_ids
            }
            folded = _aggregate_repeated_updates(view, updates, _as_update(group[-1]))
            if folded.result is None:
                continue
            for row, candidate in enumerate(folded.candidate_ids):
                ids.append(int(candidate))
                values.append(
                    (int(candidate), tuple(float(v) for v in folded.result.f[row]))
                )
            continue
        for arrival in [a for a in new if a.request_id in request_ids]:
            for row, candidate in enumerate(arrival.valid_ids):
                ids.append(int(candidate))
                values.append((int(candidate), tuple(arrival.f[row])))
    return ids, values


class _RequestRow:
    """The request fields the repeat aggregation reads."""

    __slots__ = ("candidate_ids", "request_id")

    def __init__(self, request_id: int, candidate_ids: tuple[int, ...]) -> None:
        self.request_id = np.int64(request_id)
        self.candidate_ids = np.asarray(candidate_ids, dtype=np.int64)


class _GroupView:
    __slots__ = ("requests",)

    def __init__(self, requests: tuple[_RequestRow, ...]) -> None:
        self.requests = requests


class _Result:
    __slots__ = ("cv", "f", "g")

    def __init__(self, arrival: Produced) -> None:
        self.f = np.asarray(arrival.f, dtype=np.float64)
        self.g = np.asarray(arrival.g, dtype=np.float64)
        self.cv = np.asarray(arrival.cv, dtype=np.float64)


class _Update:
    __slots__ = ("candidate_ids", "error", "request_id", "result", "sequence", "status")

    def __init__(self, arrival: Produced) -> None:
        self.request_id = np.int64(arrival.request_id)
        self.candidate_ids = np.asarray(arrival.valid_ids, dtype=np.int64)
        self.result = _Result(arrival) if arrival.valid_ids else None
        self.status = EvaluationStatus(arrival.status)
        self.error = None
        self.sequence = int(arrival.order)


def _as_update(arrival: Produced) -> _Update:
    return _Update(arrival)


# ------------------------------------------------------------- the checks


def _physical_requests(proposal: dict[str, Any]) -> int:
    """Return how many physical requests one proposal's plan issues."""
    return len(
        _expected_requests(
            proposal["request_ids"], proposal["shape"], proposal["max_pending"]
        )
    )


def _assert_timing(
    call: int,
    script: Script,
    evaluator: Any,
    node: Any,
    statuses: dict[int, Any],
) -> None:
    """Check the contract's per-call timing properties."""
    produced = [item for item in evaluator.produced if item.call <= call]
    created = {int(key): value for key, value in evaluator.created.items()}
    submitted = [int(request.request_id) for request in evaluator.submitted]
    terminal = {item.request_id for item in produced if item.final}
    issued = sum(
        sum(
            1
            for ids in _expected_requests(
                proposal["request_ids"], proposal["shape"], proposal["max_pending"]
            )
            if ids
        )
        for proposal in node.proposals
        if proposal["call"] <= call
    )
    # A free slot is never left unused while an issued request waits to be submitted.
    limit = script.max_pending
    waiting = issued - len(terminal)
    expected = min(limit, waiting) if limit is not None else waiting
    assert len(submitted) - len(terminal) == expected, (
        "a free slot stayed unused while a request waited",
        call,
        len(submitted) - len(terminal),
        expected,
    )
    # Every handle live at the call's start is collected in that call.
    live_at_start = {
        request_id
        for request_id in submitted
        if created[request_id] < call
        and not any(
            item.request_id == request_id and item.final and item.call < call
            for item in produced
        )
    }
    assert live_at_start <= set(evaluator.collected.get(call, [])), (
        "a live handle was not collected",
        call,
        sorted(live_at_start - set(evaluator.collected.get(call, []))),
    )
    # A proposal happens in the call the step statuses require.
    proposed = {int(proposal["call"]) for proposal in node.proposals}
    if not script.refill:
        for index in range(call + 1):
            if index in proposed:
                assert index == 0 or statuses.get(index - 1) is StepStatus.ADVANCED, (
                    "a proposal happened in the wrong call",
                    call,
                    index,
                )
            elif index > 0 and statuses.get(index - 1) is StepStatus.ADVANCED:
                assert index in proposed, (
                    "a required proposal did not happen",
                    call,
                    index,
                )
    else:
        step_zero = [entry["call"] for entry in node.delivery_log if entry["plan"] == 0]
        first_refill = (min(step_zero) + 1) if step_zero else 2
        for index in range(first_refill, call + 1):
            before = sum(
                sum(
                    1
                    for ids in _expected_requests(
                        proposal["request_ids"],
                        proposal["shape"],
                        proposal["max_pending"],
                    )
                    if ids
                )
                for proposal in node.proposals
                if proposal["call"] < index
            )
            finished = sum(1 for item in produced if item.final and item.call <= index)
            capacity = (script.max_pending or 0) - (before - finished)
            expected_proposal = capacity >= 1
            assert (index in proposed) == expected_proposal, (
                "a refill proposal happened in the wrong call",
                call,
                index,
                capacity,
            )


def _payload_value(payload: Any, position: int, variant: int, problem: Any) -> float:
    """Return the problem function on one recorded payload row."""
    nested = EvaluationRequest(
        0,
        np.array([position], dtype=np.int64),
        payload.take(np.array([position], dtype=np.intp)),
        (),
        {"variant": variant},
    )
    result = SerialEvaluator().evaluate_request(nested, problem)
    return float(np.asarray(result.f).reshape(-1)[0])


def _assert_state(
    call: int, script: Script, evaluator: Any, node: Any, runtime: Any
) -> None:
    """Check the per-call state properties of the run."""
    produced = evaluator.produced
    submitted = [int(request.request_id) for request in evaluator.submitted]
    terminal = {item.request_id for item in produced if item.final}
    replicates = {
        int(proposal["step"]): int(proposal["replicates"])
        for proposal in node.proposals
    }
    counts: dict[tuple[tuple[int, ...], int], int] = {}
    for request_id in submitted:
        candidate_ids, plan_step, _ = evaluator.identities[request_id]
        key = (candidate_ids, plan_step)
        counts[key] = counts.get(key, 0) + 1
    for (candidate_ids, plan_step), count in counts.items():
        allowed = max(replicates.get(plan_step, 1), 1)
        assert count <= allowed, ("identity", call, candidate_ids, plan_step, count)
    limit = script.max_pending
    live = len(submitted) - len(terminal)
    assert live <= (limit or live), ("live", call, live, limit)
    for identifier in node.payloads:
        request_id = evaluator.delivered_request.get(int(identifier))
        if request_id is None:
            continue
        payload = evaluator.request_payloads[request_id]
        if payload is None:
            continue
        candidate_ids = list(evaluator.records[request_id][0])
        position = candidate_ids.index(int(identifier))
        expected = _payload_value(
            payload, position, evaluator.variants[request_id], evaluator.problem
        )
        for collection in (
            runtime.optimization.published.population,
            runtime.optimization.published.archive,
        ):
            ids = collection.get_array("id")[: len(collection)]
            values = collection.get_array("f")[: len(collection)]
            for row, value in zip(ids, values):
                if int(row) != int(identifier):
                    continue
                assert np.allclose(
                    np.asarray(value, dtype=float).reshape(-1)[0], expected
                ), (
                    "value",
                    call,
                    int(identifier),
                    float(np.asarray(value).reshape(-1)[0]),
                    expected,
                )


def _run(script: Script, *, cap: int = 40) -> list[dict[str, Any]]:
    calls = [0]
    node = ScriptedNode(script, calls)
    evaluator = DifferentialEvaluator(script)
    runtime = _make(
        node,
        evaluator,
        max_pending=script.max_pending,
        seed=script.seed,
        on_failure="skip",
    )
    statuses: dict[int, Any] = {}
    try:
        for call in range(cap):
            calls[0] = call
            evaluator.call = call
            step_before = runtime.optimization.step_index
            status = runtime.step()
            statuses[call] = status
            _assert_state(call, script, evaluator, node, runtime)
            if runtime.optimization.step_index > step_before:
                assert runtime.ledger.pending_arrivals() == 0, ("pending", call)
            _assert_timing(call, script, evaluator, node, statuses)
            expected = reference_deliveries(
                evaluator.produced, script.completion, node.proposals
            )
            observed = node.delivery_log
            assert len(observed) == len(expected), (
                f"call {call}: {len(observed)} deliveries, expected "
                f"{len(expected)}: observed={observed[len(expected) :]} "
                f"expected={expected[len(observed) :]}"
            )
            for entry, wanted in zip(observed, expected):
                assert entry["plan"] == wanted.plan_step, (call, entry, wanted)
                assert entry["final"] is wanted.final, (call, entry, wanted)
                assert tuple(sorted(entry["arrived"])) == tuple(
                    sorted(wanted.arrived)
                ), (call, entry, wanted)
                assert tuple(entry["archive"]) == tuple(wanted.archive), (
                    call,
                    entry,
                    wanted,
                )
                for candidate, value in wanted.values:
                    position = entry["ids"].index(candidate)
                    np.testing.assert_allclose(
                        entry["f"][position], value, rtol=1e-12, atol=0.0
                    )
            if runtime.optimization.open_step is None:
                assert runtime.ledger.rewind() == []
                assert runtime.ledger.pending_arrivals() == 0
            if status is StepStatus.FINISHED:
                break
        allocated = 0
        for ids in node.completed_ids:
            assert ids == tuple(range(allocated, allocated + len(ids))), (
                "allocator",
                ids,
                allocated,
            )
            allocated += len(ids)
        expected_steps = len(script.shapes)
        assert status is StepStatus.FINISHED or (
            runtime.optimization.step_index >= expected_steps
        ), (
            f"the run ended at {status}, step_index {runtime.optimization.step_index}, "
            f"expected FINISHED or {expected_steps} steps within {cap} calls"
        )
        return node.delivery_log
    finally:
        runtime.close()


def _seeds() -> list[int]:
    """Return the seeds to generate: thirty by default, more on demand."""
    count = int(os.environ.get("SAEALIB_DIFFERENTIAL_SEEDS", "30"))
    return list(range(count))


@pytest.mark.parametrize("seed", _seeds())
@allows_skipped_evaluation
def test_the_reference_model_matches_the_runtime(seed: int) -> None:
    _run(_script(seed))


def test_the_generator_is_deterministic() -> None:
    assert _script(3) == _script(3)
    assert _script(4) != _script(5)
