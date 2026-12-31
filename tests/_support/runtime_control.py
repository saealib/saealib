"""Driving and rollback helpers for runtimes in tests."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from _support.component_fixtures import WriteRecordingComponent
from _support.sticky import StickyList
from saealib.execution.commit import ReplaceComponent
from saealib.execution.driving import StepStatus
from saealib.execution.transition import (
    EvaluateRequest,
    EvaluationOutcome,
    Transition,
    TransitionContext,
)


def fail_step(runtime: Any, error: BaseException, cap: int = 10) -> None:
    """Drive the open trial until the scripted failure is raised."""
    for _ in range(cap):
        try:
            runtime.step()
        except BaseException as raised:
            assert raised is error, raised
            return
    raise AssertionError("the failure never surfaced")


def settle_runtime(runtime: Any) -> StepStatus:
    """Drive the open trial to its next status."""
    for _ in range(20):
        status = runtime.step()
        if status is not StepStatus.WAITING:
            return status
    raise AssertionError("the trial stayed open")


def run_steps(runtime: Any, steps: int) -> list[StepStatus]:
    """Drive published steps, waiting while a trial stays open."""
    statuses: list[StepStatus] = []
    published = 0
    for _ in range(steps * 20 + 20):
        status = runtime.step()
        statuses.append(status)
        if status is StepStatus.FINISHED:
            break
        if status is StepStatus.ADVANCED:
            published += 1
            if published >= steps:
                break
    return statuses


def drive_limited(runtime: Any, limit: int = 60) -> list[StepStatus]:
    statuses = []
    for _ in range(limit):
        statuses.append(runtime.step())
        if statuses[-1] is StepStatus.FINISHED:
            return statuses
    raise AssertionError("the run did not finish")


def drive_to_finish(runtime: Any) -> list[StepStatus]:
    statuses: list[StepStatus] = []
    while True:
        status = runtime.step()
        statuses.append(status)
        if status is StepStatus.FINISHED:
            return statuses


def _published_step(runtime: Any) -> int:
    """Return the publication step index of an internal or public runtime."""
    if hasattr(runtime, "optimization"):
        return int(runtime.optimization.step_index)
    return int(runtime._runtime.optimization.step_index)


def advance_to_step(runtime: Any, step: int, cap: int = 60) -> None:
    """Drive the run until it published *step* steps."""
    for _ in range(cap):
        if _published_step(runtime) >= step:
            return
        runtime.step()
    raise AssertionError(f"the run reached step {_published_step(runtime)}, not {step}")


class MetadataAskingTransition(Transition):
    """Ask for the rows it was built with and keep every outcome."""

    def __init__(self, ids: Any, metadata: Any = None) -> None:
        self.ids = np.asarray(ids, dtype=np.int64)
        self.metadata = {} if metadata is None else dict(metadata)
        self.outcomes: list[EvaluationOutcome] = StickyList()
        self.observations: list[Any] = StickyList()

    def apply(self, tctx: TransitionContext) -> Any:
        self.observations.append(tctx.observation)
        outcome = yield EvaluateRequest(self.ids, metadata=self.metadata)
        self.outcomes.append(outcome)


def request_transition_replacement(runtime: Any, transition: Transition) -> None:
    runtime.request(
        ReplaceComponent("strategy.target", WriteRecordingComponent(), transition)
    )


def abandon_issued_trial(runtime: Any) -> tuple[Any, np.ndarray]:
    """Begin a trial, issue its plan, and roll the trial back."""
    step = runtime.optimization.step_index
    trial = runtime.optimization._begin(step, None, None)
    runtime.optimization._propose(trial)
    entry = runtime.optimization._plan_of(trial)
    assert entry is not None
    runtime.optimization._issue(trial, entry)
    ids = np.asarray(entry.plan.requests[0].candidate_ids, dtype=np.int64).copy()
    runtime._undo_attempt()
    runtime.optimization._memory.pop(step, None)
    return entry.ticket, ids


def replayed_arrivals(runtime: Any) -> list[Any]:
    return [
        arrival
        for arrival in runtime.ledger.rewind()
        if runtime.optimization._arrival_plan(arrival) is not None
    ]


def drive_bounded(runtime: Any) -> list[StepStatus]:
    statuses: list[StepStatus] = []
    for _ in range(40):
        status = runtime.step()
        statuses.append(status)
        if status is StepStatus.FINISHED:
            return statuses
    raise AssertionError("the run stayed open")


def run_runtime_to_end(runtime) -> None:
    try:
        status = StepStatus.ADVANCED
        for _ in range(50):
            status = runtime.step()
            if status is StepStatus.FINISHED:
                break
        assert status is StepStatus.FINISHED
    finally:
        runtime.close()


def step_in_background_thread(
    runtime: Any, timeout: float = 5.0
) -> list[BaseException]:
    errors: list[BaseException] = StickyList([])

    def run() -> None:
        try:
            runtime.step()
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout)
    assert not thread.is_alive()
    return errors
