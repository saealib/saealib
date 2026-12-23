"""Operation sequences on the asynchronous evaluator's submitted work."""

from __future__ import annotations

import contextlib
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest
from _support.hypothesis_profiles import profile_settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    invariant,
    precondition,
    rule,
    run_state_machine_as_test,
)

from saealib import (
    AsyncEvaluator,
    EvaluationProtocolError,
    EvaluationRequest,
    EvaluationResult,
    EvaluationStatus,
    Evaluator,
    Problem,
    SerialEvaluator,
)

_RUN = {"running", "detached_running"}
_DONE = {"collected", "cancelled"}
_READY = {"done_inner", "detached_done"}


class _GatedEvaluator(Evaluator):
    def __init__(self, jobs):
        self.jobs, self.lock, self.active, self.peak = jobs, threading.Lock(), 0, 0
        self.calls: list[int] = []

    def evaluate_batch(self, x, problem):
        return SerialEvaluator().evaluate_batch(x, problem)

    def evaluate_request(self, request, problem):
        job = self.jobs[int(request.request_id)]
        with self.lock:
            self.calls.append(int(request.request_id))
            self.active += 1
            self.peak = max(self.peak, self.active)
        job.started.set()
        try:
            if not job.gate.wait(5.0):
                raise TimeoutError("the test did not open the gate")
            if job.fail:
                raise RuntimeError("the inner evaluation failed")
            payload, ids = request.x, np.asarray(request.candidate_ids, dtype=np.int64)
            f = (2.0 * payload[:, 0] + payload[:, 1] + ids).reshape(-1, 1)
            return EvaluationResult(
                f=f, g=np.empty((len(ids), 0), dtype=np.float64), candidate_ids=ids
            )
        finally:
            with self.lock:
                self.active -= 1
            job.finished.set()


def _problem():
    return Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )


@dataclass
class _Job:
    request_id: int
    candidate_ids: tuple[int, ...]
    expected_f: np.ndarray
    fail: bool
    gate: threading.Event = field(default_factory=threading.Event)
    started: threading.Event = field(default_factory=threading.Event)
    finished: threading.Event = field(default_factory=threading.Event)
    handle: Any = None
    thread: threading.Thread | None = None
    status: str = "queued"
    snapshot: Any = None


class _AsyncEvaluatorMachine(RuleBasedStateMachine):
    max_workers, max_pending = 2, 3

    def __init__(self):
        super().__init__()
        self.problem, self.jobs = _problem(), []
        self.by_request = {}
        self.inner = _GatedEvaluator(self.by_request)
        self.evaluator = AsyncEvaluator(self.inner, max_workers=2, max_pending=3)
        self.next_request, self.next_candidate = 1, 100
        self.closing = False
        self.close_done = threading.Event()
        self.close_done.set()
        self.close_thread: threading.Thread | None = None
        self.stopping = False
        self.base = set(threading.enumerate())
        self.threads: set[threading.Thread] = set()
        self.helpers: set[threading.Thread] = set()
        assert self.evaluator.evaluation_limits.max_pending == 3

    def _track(self):
        new = set(threading.enumerate()) - self.base
        self.threads |= new

    def _wait_until(self, predicate):
        assert _wait_for(lambda: self.stopping or predicate())

    def _pick(self, statuses, choice):
        jobs = [j for j in self.jobs if j.status in statuses]
        return jobs[choice % len(jobs)]

    def _live(self):
        return [j for j in self.jobs if j.status not in _DONE]

    def _started_thread(self, before, job):
        new = set(threading.enumerate()) - before - self.helpers
        self.threads |= new
        workers = [t for t in new if t not in self.helpers]
        assert len(workers) == 1
        job.thread = workers[0]

    def _check_close_waited(self):
        assert not any(j.status == "running" for j in self.jobs)
        for job in self.jobs:
            if job.status == "detached_running":
                assert job.thread is not None and job.thread.is_alive()
                assert not job.gate.is_set()
            elif job.status == "detached_done":
                assert job.handle.status is EvaluationStatus.CANCELLED

    @invariant()
    def _limits(self):
        assert self.inner.peak <= self.max_workers
        assert len([j for j in self.jobs if j.status in _RUN]) <= self.max_workers
        assert self.evaluator.evaluation_limits.max_pending == self.max_pending

    @precondition(lambda s: not s.closing)
    @rule(
        count=st.integers(1, 3),
        x0=st.integers(-3, 3),
        x1=st.integers(-3, 3),
        fail=st.booleans(),
    )
    def submit_rule(self, count, x0, x1, fail):
        rid = self.next_request
        self.next_request += 1
        ids = tuple(range(self.next_candidate, self.next_candidate + count))
        self.next_candidate += count
        values = np.asarray(
            [[float(x0 + i), float(x1 - i)] for i in range(count)], dtype=np.float64
        )
        f = (2.0 * values[:, 0] + values[:, 1] + np.asarray(ids)).reshape(-1, 1)
        job = _Job(rid, ids, f, fail)
        self.by_request[rid] = job
        self.jobs.append(job)
        request = EvaluationRequest(
            np.int64(rid), np.asarray(ids, dtype=np.int64), x=values
        )
        before = set(threading.enumerate())
        job.handle = self.evaluator.submit(request, self.problem)
        if len([j for j in self.jobs if j.status in _RUN]) < self.max_workers:
            assert job.started.wait(5.0)
            job.status = "running"
            self._started_thread(before, job)
        else:
            assert not job.started.is_set()
            job.status = "queued"

    @precondition(lambda s: any(j.status in _RUN for j in s.jobs))
    @rule(choice=st.integers(0, 7))
    def open_gate_rule(self, choice):
        job = self._pick(_RUN, choice)
        before = set(threading.enumerate())
        job.gate.set()
        assert job.finished.wait(5.0)
        job.status = "done_inner" if job.status == "running" else "detached_done"
        queued = [j for j in self.jobs if j.status == "queued"]
        if queued:
            assert _wait_for(lambda: any(job.started.is_set() for job in queued))
            started = next(job for job in queued if job.started.is_set())
            started.status = "running"
            self._started_thread(before, started)
        if self.closing and not any(j.status == "running" for j in self.jobs):
            assert self.close_done.wait(5.0)
            self._check_close_waited()

    @precondition(lambda s: any(j.status in _RUN for j in s.jobs))
    @rule(choice=st.integers(0, 7))
    def poll_rule(self, choice):
        job = self._pick(_RUN, choice)
        before = job.handle.status
        assert self.evaluator.collect(job.handle, wait=False) == []
        assert job.handle.status is before and not job.gate.is_set()

    @precondition(lambda s: any(j.status in _READY for j in s.jobs))
    @rule(choice=st.integers(0, 7))
    def collect_rule(self, choice):
        job = self._pick(_READY, choice)
        handle = job.handle
        if job.status == "detached_done":
            assert self.evaluator.collect(handle, wait=True) == []
            assert handle.status is EvaluationStatus.CANCELLED
            job.status, job.snapshot = (
                "collected",
                (
                    handle.status,
                    handle.request_id,
                    handle.started_at,
                ),
            )
            return
        updates = self.evaluator.collect(handle, wait=True)
        assert len(updates) == 1
        update = updates[0]
        assert update.request_id == handle.request_id == job.request_id
        if job.fail:
            assert update.status is EvaluationStatus.FAILED
            assert update.error is not None and update.result is None
            assert update.candidate_ids.size == 0
            assert handle.status is EvaluationStatus.FAILED
        else:
            assert update.status is EvaluationStatus.COMPLETED
            assert update.error is None
            result = update.result
            assert result is not None and handle.status is EvaluationStatus.COMPLETED
            expected_ids = np.asarray(job.candidate_ids, dtype=np.int64)
            np.testing.assert_array_equal(update.candidate_ids, expected_ids)
            np.testing.assert_array_equal(result.candidate_ids, expected_ids)
            np.testing.assert_array_equal(result.f, job.expected_f)
            assert not result.f.flags.writeable
        repeated = self.evaluator.collect(handle, wait=False)
        assert len(repeated) == 1 and repeated[0].status is update.status
        np.testing.assert_array_equal(repeated[0].candidate_ids, update.candidate_ids)
        self.evaluator.acknowledge(handle, update.sequence)
        assert self.evaluator.collect(handle, wait=False) == []
        job.status = "collected"
        job.snapshot = (
            handle.status,
            handle.request_id,
            handle.started_at,
            update.status,
            update.candidate_ids.copy(),
            None if update.result is None else update.result.f.copy(),
        )

    @precondition(lambda s: any(j.status == "collected" for j in s.jobs))
    @rule(choice=st.integers(0, 7))
    def finished_handle_rule(self, choice):
        job = self._pick({"collected"}, choice)
        handle = job.handle
        assert self.evaluator.collect(handle, wait=False) == []
        assert not self.evaluator.cancel(handle)
        assert (handle.status, handle.request_id, handle.started_at) == job.snapshot[:3]

    @precondition(lambda s: bool(s.jobs) and not s.closing)
    @rule(choice=st.integers(0, 7))
    def cancel_rule(self, choice):
        queued = [j for j in self.jobs if j.status == "queued"]
        if queued and choice % 2 == 0:
            job = queued[(choice // 2) % len(queued)]
        else:
            job = self.jobs[choice % len(self.jobs)]
        if job.status == "collected":
            return
        cancelled = self.evaluator.cancel(job.handle)
        if job.status == "queued":
            assert cancelled and not job.started.is_set()
            job.status = "cancelled"
            assert job.handle.status is EvaluationStatus.CANCELLED
        else:
            assert not cancelled
            expected = (
                EvaluationStatus.PENDING
                if job.status in {"running", "done_inner"}
                else EvaluationStatus.CANCELLED
            )
            assert job.handle.status is expected

    @precondition(
        lambda s: not s.closing
        and any(
            j.status in {"queued", "running", "detached_running", "done_inner"}
            for j in s.jobs
        )
    )
    @rule(choice=st.integers(0, 7))
    def detach_rule(self, choice):
        job = self._pick(
            {"queued", "running", "detached_running", "done_inner"}, choice
        )
        detached = self.evaluator.detach(job.handle)
        if job.status == "done_inner":
            if detached:
                assert job.handle.status is EvaluationStatus.CANCELLED
                job.status = "detached_done"
            else:
                assert job.handle.status is EvaluationStatus.PENDING
            return
        assert detached
        assert job.handle.status is EvaluationStatus.CANCELLED
        if job.status == "queued":
            assert not job.started.is_set()
            job.status = "cancelled"
        elif job.status == "running":
            job.status = "detached_running"

    @precondition(lambda s: not s.closing)
    @rule()
    def close_rule(self):
        self.closing = True
        self.close_done = threading.Event()
        entered = threading.Event()
        errors: list[BaseException] = []

        def run_close():
            entered.set()
            try:
                self.evaluator.close()
            except BaseException as exc:
                errors.append(exc)
            finally:
                self.close_done.set()

        thread = threading.Thread(target=run_close, daemon=True)
        self.close_thread = thread
        self.helpers.add(thread)
        self.threads.add(thread)
        thread.start()
        assert entered.wait(5.0)
        queued = [j for j in self.jobs if j.status == "queued"]
        if queued:
            self._wait_until(
                lambda: all(
                    j.handle.status is EvaluationStatus.CANCELLED for j in queued
                )
            )
            for job in queued:
                assert not job.started.is_set()
                job.status = "cancelled"
        if any(j.status == "running" for j in self.jobs):
            assert not self.close_done.is_set()
        else:
            assert self.close_done.wait(5.0)
            assert not errors
            self._check_close_waited()

    @precondition(lambda s: s.closing and s.close_done.is_set())
    @rule()
    def submit_after_close_rule(self):
        before = [(j.status, j.handle.status) for j in self.jobs]
        request = EvaluationRequest(
            np.int64(self.next_request + 1000),
            np.asarray([99999], dtype=np.int64),
            x=np.asarray([[0.0, 0.0]], dtype=np.float64),
        )
        with pytest.raises(EvaluationProtocolError):
            self.evaluator.submit(request, self.problem)
        assert [(j.status, j.handle.status) for j in self.jobs] == before
        assert self.next_request + 1000 not in self.inner.calls

    @precondition(
        lambda s: s.closing
        and s.close_done.is_set()
        and not any(j.status in _RUN for j in s.jobs)
    )
    @rule()
    def settle_threads_rule(self):
        self._track()
        for thread in list(self.threads):
            thread.join(5.0)
        assert all(not thread.is_alive() for thread in self.threads)
        assert set(threading.enumerate()) <= self.base

    def teardown(self):
        self.stopping = True
        try:
            if not self.closing:
                for job in self.jobs:
                    if job.status == "queued":
                        with contextlib.suppress(Exception):
                            self.evaluator.cancel(job.handle)
            for job in self.jobs:
                job.gate.set()
            if not self.closing:
                with contextlib.suppress(Exception):
                    self.evaluator.close()
                self.closing = True
            self._track()
            if self.close_thread is not None:
                self.close_thread.join(5.0)
            for thread in list(self.threads):
                thread.join(5.0)
        finally:
            assert self.inner.peak <= self.max_workers
            assert self.inner.active == 0


@pytest.mark.stateful
def test_async_evaluator_operation_sequences():
    run_state_machine_as_test(_AsyncEvaluatorMachine, settings=profile_settings())


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="detach() changes a completed handle's status to cancelled",
)
def test_detaching_a_finished_handle_keeps_its_status():
    evaluator = AsyncEvaluator(SerialEvaluator(), max_workers=1)
    try:
        request = EvaluationRequest(
            np.int64(1),
            np.asarray([5], dtype=np.int64),
            x=np.asarray([[1.0, 1.0]], dtype=np.float64),
        )
        handle = evaluator.submit(request, _problem())
        updates = evaluator.collect(handle, wait=True)
        assert updates[0].status is EvaluationStatus.COMPLETED
        assert handle.status is EvaluationStatus.COMPLETED
        evaluator.detach(handle)
        assert handle.status is EvaluationStatus.COMPLETED
    finally:
        evaluator.close()


def _wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.002)
    return True


def test_close_cancels_queued_work_waits_for_attached_and_not_detached_work():
    jobs, by_request = [], {}
    inner = _GatedEvaluator(by_request)
    evaluator = AsyncEvaluator(inner, max_workers=2, max_pending=3)
    problem = _problem()
    threads_before = set(threading.enumerate())
    close_done = threading.Event()
    close_errors: list[BaseException] = []
    try:
        handles = []
        for rid in (1, 2, 3, 4):
            job = _Job(rid, (100 + rid,), np.zeros((1, 1)), False)
            jobs.append(job)
            by_request[rid] = job
            job.handle = evaluator.submit(
                EvaluationRequest(
                    np.int64(rid),
                    np.asarray([100 + rid], dtype=np.int64),
                    x=np.full((1, 2), float(rid)),
                ),
                problem,
            )
            handles.append(job.handle)
        assert jobs[0].started.wait(5.0)
        assert jobs[1].started.wait(5.0)
        assert evaluator.detach(jobs[1].handle)
        assert jobs[1].handle.status is EvaluationStatus.CANCELLED
        assert not jobs[2].started.is_set()
        # A submission beyond max_pending is accepted into the waiting queue;
        # the driven runtime is what applies evaluation_limits.max_pending.
        assert not jobs[3].started.is_set()
        assert evaluator.cancel(jobs[2].handle)
        assert jobs[2].handle.status is EvaluationStatus.CANCELLED
        assert not jobs[2].started.is_set()
        assert not jobs[3].started.is_set()

        entered = threading.Event()

        def run_close():
            entered.set()
            try:
                evaluator.close()
            except BaseException as exc:
                close_errors.append(exc)
            finally:
                close_done.set()

        close_thread = threading.Thread(target=run_close, daemon=True)
        close_thread.start()
        assert entered.wait(5.0)
        _wait_for(lambda: jobs[3].handle.status is EvaluationStatus.CANCELLED)
        assert not jobs[3].started.is_set()
        assert not close_done.is_set()
        assert jobs[1].gate.is_set() is False
        jobs[0].gate.set()
        assert jobs[0].finished.wait(5.0)
        assert close_done.wait(5.0)
        assert close_thread.join(5.0) is None and not close_thread.is_alive()
        assert not close_errors
        assert not jobs[1].gate.is_set()
        assert not jobs[1].finished.is_set()
        with pytest.raises(EvaluationProtocolError):
            evaluator.submit(
                EvaluationRequest(
                    np.int64(9),
                    np.asarray([99], dtype=np.int64),
                    x=np.zeros((1, 2)),
                ),
                problem,
            )
        jobs[1].gate.set()
        assert jobs[1].finished.wait(5.0)
        assert evaluator.collect(jobs[0].handle, wait=True)[0].status is (
            EvaluationStatus.COMPLETED
        )
        assert evaluator.collect(jobs[1].handle, wait=True) == []
        assert evaluator.collect(jobs[2].handle, wait=True) == []
        assert evaluator.collect(jobs[3].handle, wait=True) == []
        assert 3 not in inner.calls and 4 not in inner.calls
        assert inner.calls.count(1) == 1 and inner.calls.count(2) == 1
    finally:
        for job in jobs:
            job.gate.set()
        with contextlib.suppress(Exception):
            evaluator.close()
        for thread in set(threading.enumerate()) - threads_before:
            thread.join(5.0)


def test_submitted_jobs_respect_limits_and_each_run_once():
    jobs, by_request = [], {}
    inner = _GatedEvaluator(by_request)
    evaluator = AsyncEvaluator(inner, max_workers=2, max_pending=3)
    problem = _problem()
    try:
        for rid in (1, 2, 3, 4):
            job = _Job(rid, (100 + rid,), np.zeros((1, 1)), False)
            jobs.append(job)
            by_request[rid] = job
            job.handle = evaluator.submit(
                EvaluationRequest(
                    np.int64(rid),
                    np.asarray([100 + rid], dtype=np.int64),
                    x=np.full((1, 2), float(rid)),
                ),
                problem,
            )
        assert jobs[0].started.wait(5.0)
        assert jobs[1].started.wait(5.0)
        assert not jobs[2].started.is_set()
        assert not jobs[3].started.is_set()
        assert inner.peak <= 2
        for job in jobs:
            job.gate.set()
        for job in jobs:
            assert job.finished.wait(5.0)
        assert inner.peak <= 2
        assert sorted(inner.calls) == [1, 2, 3, 4]
    finally:
        for job in jobs:
            job.gate.set()
        with contextlib.suppress(Exception):
            evaluator.close()
