"""Limits owned by evaluators, failures, timeouts, and their boundaries."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import warnings
from dataclasses import FrozenInstanceError
from types import MethodType
from typing import Any, cast

import numpy as np
import pytest
from _support.branch_templates import Caller, branch_template
from _support.branch_templates import run_branch_template as _branch_run
from _support.driven_runtimes import scripted_optimizer_root
from _support.evaluation_plans import two_request_plan
from _support.narrowing import root_strategy
from _support.problems import branch_sphere_problem as _branch_problem
from _support.problems import sphere_problem_bounded_by_five
from _support.recording_strategies import recording_ga
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_nodes import ScriptedStrategy
from _support.warnings import allows_skipped_evaluation

from saealib import (
    GA,
    AsyncEvaluator,
    JoblibEvaluator,
    SerialEvaluator,
)
from saealib.callback import PostEvaluationRequestEvent
from saealib.evaluators import (
    EvaluationLimits,
    EvaluationRequest,
    EvaluationResult,
    EvaluationStatus,
    EvaluationUpdate,
    Evaluator,
)
from saealib.exceptions import (
    EvaluationError,
    ReplacementRejectedError,
    ValidationError,
)
from saealib.execution._driver import _Runtime
from saealib.execution.commit import ReplaceComponent, _AppendUnevaluatedRows
from saealib.execution.driving import (
    Optimizer,
    StepStatus,
)
from saealib.execution.islands import Islands
from saealib.initializers import (
    LHSInitializer,
    RandomInitializer,
)
from saealib.planning import RepeatedEvaluation
from saealib.population.genome import DenseVectorBatch
from saealib.problem import InequalityConstraint, Problem
from saealib.strategies.direct import DirectStrategy, SteadyStateStrategy
from saealib.termination import max_fe, max_gen


def _row_problem(func: Any) -> Problem:
    return Problem(
        func=func,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )


class _LimitedScripted(ScriptedEvaluator):
    def __init__(self, limits: EvaluationLimits) -> None:
        super().__init__()
        self._test_limits = limits

    @property
    def evaluation_limits(self) -> EvaluationLimits:
        return self._test_limits


class _Clock:
    """Monotonic clock whose value a test advances explicitly."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _drive(runtime: _Runtime) -> list[StepStatus]:
    statuses: list[StepStatus] = []
    for _ in range(80):
        status = runtime.step()
        statuses.append(status)
        if status is StepStatus.FINISHED:
            return statuses
    raise AssertionError("the run did not finish")


def _settle(runtime: _Runtime) -> StepStatus:
    for _ in range(500):
        status = runtime.step()
        if status is not StepStatus.WAITING:
            return status
    raise AssertionError("the trial stayed open")


def _direct_root(n: int = 2, *, archive: int | None = None) -> Any:
    size = n if archive is None else archive
    algorithm = GA(
        crossover=_ga_operators()[0],
        mutation=_ga_operators()[1],
        parent_selection=_ga_operators()[2],
        survivor_selection=_ga_operators()[3],
    )
    return Optimizer(
        strategy=DirectStrategy(n, algorithm=algorithm),
        initializer=LHSInitializer(size, n, seed=7),
        termination=max_fe(2 * max(n, size)),
    )


def _ga_operators() -> tuple[Any, ...]:
    from saealib import (
        CrossoverBLXAlpha,
        MutationUniform,
        SequentialSelection,
        TruncationSelection,
    )

    return (
        CrossoverBLXAlpha(prob=0.9, alpha=0.4),
        MutationUniform(prob_var=0.3),
        SequentialSelection(),
        TruncationSelection(),
    )


def test_evaluator_limits_are_read_once_and_invalid_values_are_refused() -> None:
    class CountingLimits(SerialEvaluator):
        def __init__(self) -> None:
            self.current_limits = EvaluationLimits(max_pending=2)
            self.reads = 0

        @property
        def evaluation_limits(self) -> EvaluationLimits:
            self.reads += 1
            return self.current_limits

    problem = sphere_problem_bounded_by_five()
    evaluator = CountingLimits()
    runtime = _Runtime(
        scripted_optimizer_root(ScriptedStrategy(n=2), max_fe(2)),
        problem,
        evaluator,
        seed=3,
    )
    try:
        assert evaluator.reads == 1
        assert runtime.ledger.max_pending == 2
        evaluator.current_limits = EvaluationLimits()
        assert runtime.ledger.max_pending == 2
        assert runtime.step() is StepStatus.ADVANCED
        assert evaluator.reads == 1
    finally:
        runtime.close()

    class UserLimits(Evaluator):
        max_workers = 9
        timeout = 0.000001

        def evaluate_batch(self, x: Any, problem: Any) -> Any:
            return SerialEvaluator().evaluate_batch(x, problem)

    user = UserLimits()
    runtime = _Runtime(
        scripted_optimizer_root(ScriptedStrategy(n=2), max_fe(2)),
        problem,
        user,
        seed=3,
    )
    try:
        assert runtime.ledger.max_pending is None
        assert runtime.ledger.timeout is None
        assert runtime.step() is StepStatus.ADVANCED
    finally:
        runtime.close()

    class NotLimits(Evaluator):
        evaluation_limits = object()

        def evaluate_batch(self, x: Any, problem: Any) -> Any:
            raise AssertionError

    with pytest.raises(ValidationError, match="EvaluationLimits"):
        _Runtime(
            scripted_optimizer_root(ScriptedStrategy(n=2), max_fe(2)),
            problem,
            NotLimits(),
            seed=3,
        )

    class Timed(Evaluator):
        evaluation_limits = EvaluationLimits(timeout=1.0)

        def evaluate_batch(self, x: Any, problem: Any) -> Any:
            raise AssertionError

    with pytest.raises(ValidationError, match="cancellation or detach"):
        _Runtime(
            scripted_optimizer_root(ScriptedStrategy(n=2), max_fe(2)),
            problem,
            Timed(),
            seed=3,
        )

    with pytest.raises(ValidationError, match="wrap"):
        AsyncEvaluator(SerialEvaluator(retry_limit=1))

    limits = EvaluationLimits(max_pending=3, timeout=2.0, retry_limit=1)
    with pytest.raises(FrozenInstanceError):
        setattr(limits, "max_pending", 4)
    assert SerialEvaluator(retry_limit=2, on_failure="skip").evaluation_limits == (
        EvaluationLimits(retry_limit=2, on_failure="skip")
    )
    assert JoblibEvaluator(retry_limit=1, on_failure="skip").evaluation_limits == (
        EvaluationLimits(retry_limit=1, on_failure="skip")
    )
    assert AsyncEvaluator(SerialEvaluator(), max_workers=3).evaluation_limits == (
        EvaluationLimits(max_pending=3)
    )
    assert AsyncEvaluator(
        SerialEvaluator(),
        max_workers=3,
        max_pending=5,
        timeout=1.0,
        retry_limit=2,
        on_failure="skip",
    ).evaluation_limits == EvaluationLimits(
        max_pending=5,
        timeout=1.0,
        retry_limit=2,
        on_failure="skip",
    )

    class BareSerial(SerialEvaluator):
        def __init__(self) -> None:
            pass

    assert BareSerial().evaluation_limits == EvaluationLimits()


def test_async_evaluator_alone_runs_four_at_once_and_matches_serial() -> None:
    active = {"now": 0, "peak": 0}
    lock = threading.Lock()

    def run(evaluator: Evaluator, barrier: threading.Barrier | None = None) -> Any:
        active["now"] = 0
        active["peak"] = 0
        calls = {"n": 0}

        def objective(x: Any) -> float:
            with lock:
                active["now"] += 1
                active["peak"] = max(active["peak"], active["now"])
                calls["n"] += 1
                number = calls["n"]
            try:
                if barrier is not None and number <= 4:
                    barrier.wait()
                return float(np.sum(np.asarray(x, dtype=float) ** 2))
            finally:
                with lock:
                    active["now"] -= 1

        run_problem = _row_problem(objective)
        root = _direct_root(n=4, archive=8)
        runtime = _Runtime(root, run_problem, evaluator, seed=11)
        try:
            runtime.run()
            observation = runtime.optimization.observation
            return (
                observation,
                np.asarray(observation.archive.get_array("x"))[
                    : len(observation.archive)
                ].copy(),
                np.asarray(observation.archive.get_array("f"))[
                    : len(observation.archive)
                ].copy(),
            )
        finally:
            runtime.close()

    serial_obs, serial_x, serial_f = run(SerialEvaluator())
    evaluator = AsyncEvaluator(SerialEvaluator(), max_workers=4)
    barrier = threading.Barrier(4, timeout=5.0)
    try:
        _, async_x, async_f = run(evaluator, barrier)
    finally:
        evaluator.close()
    assert active["peak"] == 4
    assert np.array_equal(
        np.sort(serial_x.reshape(serial_x.shape[0], -1), axis=0),
        np.sort(async_x.reshape(async_x.shape[0], -1), axis=0),
    )
    assert np.array_equal(np.sort(serial_f.reshape(-1)), np.sort(async_f.reshape(-1)))
    assert len(serial_obs.archive) == len(async_x) == 16


@allows_skipped_evaluation
def test_timeout_starts_when_work_starts_and_waiting_work_never_times_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock()
    monkeypatch.setattr(time, "monotonic", clock)
    calls = {"n": 0}
    lock = threading.Lock()
    started = [threading.Event() for _ in range(4)]
    release = [threading.Event() for _ in range(4)]

    def objective(x: Any) -> float:
        with lock:
            number = calls["n"]
            calls["n"] += 1
        started[number].set()
        release[number].wait(5.0)
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    problem = _row_problem(objective)
    evaluator = AsyncEvaluator(
        SerialEvaluator(),
        max_workers=2,
        max_pending=4,
        timeout=0.05,
        on_failure="skip",
    )
    root = scripted_optimizer_root(
        ScriptedStrategy(n=4, plan_factory=_one_row_requests), max_gen(1)
    )
    runtime = _Runtime(root, problem, evaluator, seed=5)
    try:
        runtime.step()
        assert started[0].wait(5.0)
        assert started[1].wait(5.0)
        clock.now = 0.04
        release[1].set()
        assert started[2].wait(5.0)
        runtime.step()
        clock.now = 0.08
        release[2].set()
        assert started[3].wait(5.0)
        release[3].set()
        status = _settle(runtime)
        assert status is StepStatus.ADVANCED
        observation = runtime.optimization.observation
        assert len(observation.archive) == 3
        assert calls["n"] == 4
    finally:
        for event in release:
            event.set()
        runtime.close()
        evaluator.close()


def _one_row_requests(strategy: ScriptedStrategy, offspring: Any) -> Any:
    from saealib.execution._ledger import (
        EvaluationPlan,
        PlannedEvaluation,
    )

    ids = np.asarray(offspring.get_array("id")[: len(offspring)], dtype=np.int64)
    return EvaluationPlan(
        requests=tuple(
            PlannedEvaluation(candidate_ids=ids[i : i + 1]) for i in range(len(ids))
        )
    )


@allows_skipped_evaluation
def test_one_hung_slot_still_computes_waiting_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock()
    monkeypatch.setattr(time, "monotonic", clock)
    calls = {"n": 0}
    completed = {"n": 0}
    active = {"now": 0, "peak": 0}
    lock = threading.Lock()
    started = [threading.Event() for _ in range(8)]
    release = [threading.Event() for _ in range(8)]

    def objective(x: Any) -> float:
        with lock:
            number = calls["n"]
            calls["n"] += 1
            active["now"] += 1
            active["peak"] = max(active["peak"], active["now"])
        try:
            started[number].set()
            release[number].wait(5.0)
            if number != 0:
                with lock:
                    completed["n"] += 1
                return float(np.sum(np.asarray(x, dtype=float) ** 2))
            return 0.0
        finally:
            with lock:
                active["now"] -= 1

    problem = _row_problem(objective)
    evaluator = AsyncEvaluator(
        SerialEvaluator(),
        max_workers=4,
        max_pending=8,
        timeout=0.05,
        on_failure="skip",
    )
    root = scripted_optimizer_root(
        ScriptedStrategy(n=8, plan_factory=_one_row_requests), max_gen(1)
    )
    runtime = _Runtime(root, problem, evaluator, seed=7)
    try:
        runtime.step()
        for index in range(4):
            assert started[index].wait(5.0)
        clock.now = 0.03
        for index in range(1, 4):
            release[index].set()
        for index in range(4, 7):
            assert started[index].wait(5.0)
        assert runtime.step() is StepStatus.WAITING
        clock.now = 0.06
        for index in range(4, 7):
            release[index].set()
        assert started[7].wait(5.0)
        release[7].set()
        status = _settle(runtime)
        assert status is StepStatus.ADVANCED
        assert completed["n"] == 7
        assert active["peak"] <= 4
        assert len(runtime.optimization.observation.archive) == 7
    finally:
        for event in release:
            event.set()
        runtime.close()
        evaluator.close()


@allows_skipped_evaluation
def test_all_hung_slots_stop_the_run_also_when_skipping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock()
    monkeypatch.setattr(time, "monotonic", clock)
    calls = {"n": 0}
    lock = threading.Lock()
    hung = threading.Event()
    started = [threading.Event() for _ in range(4)]

    def objective(x: Any) -> float:
        with lock:
            calls["n"] += 1
            number = calls["n"]
        if number <= 4:
            started[number - 1].set()
            hung.wait(5.0)
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    problem = _row_problem(objective)
    evaluator = AsyncEvaluator(
        SerialEvaluator(),
        max_workers=4,
        max_pending=8,
        timeout=0.05,
        on_failure="skip",
    )
    root = scripted_optimizer_root(
        ScriptedStrategy(n=8, plan_factory=_one_row_requests), max_gen(1)
    )
    runtime = _Runtime(root, problem, evaluator, seed=9)
    try:
        runtime.step()
        for event in started:
            assert event.wait(5.0)
        clock.now = 0.06
        with pytest.raises(RuntimeError, match="worker slot"):
            for _ in range(100):
                status = runtime.step()
                if status is StepStatus.ADVANCED:
                    break
        assert not runtime.fatal
        assert not runtime.ledger.fatal
        with evaluator._condition:
            workers = [
                job.thread
                for job in evaluator._active.values()
                if job.thread is not None
            ]
        hung.set()
        for worker in workers:
            worker.join(5.0)
            assert not worker.is_alive()
        assert _settle(runtime) in {StepStatus.ADVANCED, StepStatus.FINISHED}
    finally:
        hung.set()
        runtime.close()
        evaluator.close()


def test_close_and_interpreter_exit_do_not_wait_for_detached_hung_work() -> None:
    started = threading.Event()
    release = threading.Event()

    def slow(x: Any) -> float:
        started.set()
        release.wait(5.0)
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    evaluator = AsyncEvaluator(SerialEvaluator(), max_workers=1)
    request = EvaluationRequest(
        np.int64(1),
        np.asarray([0], dtype=np.int64),
        DenseVectorBatch(np.asarray([[0.5, 0.5]])),
    )
    handle = evaluator.submit(request, _row_problem(slow))
    assert started.wait(5.0)
    assert handle.started_at is not None
    worker = handle.backend_token.thread
    assert worker is not None
    joined = threading.Event()
    original_join = worker.join

    def tracked_join(*args: Any, **kwargs: Any) -> None:
        joined.set()
        original_join(*args, **kwargs)

    worker.join = tracked_join  # type: ignore[method-assign]
    close_thread = threading.Thread(target=evaluator.close)
    close_thread.start()
    try:
        assert joined.wait(5.0)
        assert close_thread.is_alive()
    finally:
        release.set()
    close_thread.join(5.0)
    assert not close_thread.is_alive()

    hung_started = threading.Event()
    hung_release = threading.Event()
    expired = {"value": False}

    def hung(x: Any) -> float:
        hung_started.set()
        expired["value"] = not hung_release.wait(5.0)
        return 0.0

    hung_evaluator = AsyncEvaluator(SerialEvaluator(), max_workers=1)
    try:
        hung_handle = hung_evaluator.submit(request, _row_problem(hung))
        assert hung_started.wait(5.0)
        assert hung_handle.started_at is not None
        assert hung_evaluator.detach(hung_handle)
        hung_evaluator.close()
        assert not expired["value"]
    finally:
        hung_release.set()
        hung_evaluator.close()

    script = (
        "import threading, numpy as np\n"
        "from saealib import AsyncEvaluator, Problem, SerialEvaluator\n"
        "from saealib.evaluators import EvaluationRequest\n"
        "from saealib.population.genome import DenseVectorBatch\n"
        "started = threading.Event()\n"
        "release = threading.Event()\n"
        "def f(x):\n"
        "    started.set()\n"
        "    release.wait()\n"
        "    return 0.0\n"
        "p = Problem(\n"
        "    func=f, dim=2, n_obj=1, direction=np.array([-1.0]),\n"
        "    lb=[-5.0] * 2, ub=[5.0] * 2,\n"
        ")\n"
        "ev = AsyncEvaluator(SerialEvaluator(), max_workers=1)\n"
        "req = EvaluationRequest(\n"
        "    np.int64(1), np.array([0], dtype=np.int64),\n"
        "    DenseVectorBatch(np.array([[0.5, 0.5]])),\n"
        ")\n"
        "h = ev.submit(req, p)\n"
        "assert started.wait(5.0)\n"
        "assert ev.detach(h)\n"
        "ev.close()\n"
        "assert not release.is_set()\n"
    )
    subprocess.run([sys.executable, "-c", script], timeout=10, check=True)


def test_final_failure_raises_the_original_object_or_evaluation_error() -> None:
    failure = RuntimeError("objective failed")

    def objective(x: Any) -> float:
        raise failure

    problem = _row_problem(objective)
    for evaluator in (
        SerialEvaluator(),
        JoblibEvaluator(n_jobs=2, backend="threading"),
        AsyncEvaluator(SerialEvaluator(), max_workers=2),
    ):
        runtime = _Runtime(
            scripted_optimizer_root(ScriptedStrategy(n=2), max_fe(2)),
            problem,
            evaluator,
            seed=13,
        )
        try:
            with pytest.raises(RuntimeError) as raised:
                _settle(runtime)
            assert raised.value is failure
        finally:
            runtime.close()
            if isinstance(evaluator, AsyncEvaluator):
                evaluator.close()

    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("fail", 0)]
    runtime = _Runtime(
        scripted_optimizer_root(ScriptedStrategy(n=2), max_fe(2)),
        sphere_problem_bounded_by_five(),
        evaluator,
        seed=13,
    )
    try:
        with pytest.raises(EvaluationError) as raised:
            runtime.step()
        assert raised.value.error_type == "Boom"
        assert "scripted failure" in str(raised.value)
    finally:
        runtime.close()


def test_timeout_is_retried_then_raises_timeout_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock()
    monkeypatch.setattr(time, "monotonic", clock)
    calls = {"n": 0}
    lock = threading.Lock()
    release = threading.Event()

    def objective(x: Any) -> float:
        with lock:
            calls["n"] += 1
        clock.now += 0.03
        release.wait(5.0)
        return 0.0

    evaluator = AsyncEvaluator(
        SerialEvaluator(),
        max_workers=2,
        timeout=0.02,
        retry_limit=1,
    )
    runtime = _Runtime(
        scripted_optimizer_root(ScriptedStrategy(n=1), max_fe(1)),
        _row_problem(objective),
        evaluator,
        seed=3,
    )
    try:
        with pytest.raises(TimeoutError):
            _settle(runtime)
        assert calls["n"] == 2
        assert runtime.ledger.charged == 2
    finally:
        release.set()
        runtime.close()
        evaluator.close()


def test_transient_failure_retries_the_batch_and_partial_failure_retries_the_rest() -> (
    None
):
    state = {"failed": False}

    def objective(x: Any) -> float:
        if not state["failed"]:
            state["failed"] = True
            raise RuntimeError("transient")
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    problem = _row_problem(objective)
    runtime = _Runtime(
        scripted_optimizer_root(ScriptedStrategy(n=3), max_fe(3)),
        problem,
        SerialEvaluator(retry_limit=1),
        seed=17,
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert len(runtime.optimization.observation.archive) == 3
        assert runtime.ledger.charged == 4
    finally:
        runtime.close()

    evaluator = _LimitedScripted(EvaluationLimits(retry_limit=1))
    evaluator.script[1] = [("partial", 1), ("fail", 0), ("complete", 0)]
    runtime = _Runtime(
        scripted_optimizer_root(ScriptedStrategy(n=2), max_fe(2)),
        sphere_problem_bounded_by_five(),
        evaluator,
        seed=19,
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert len(runtime.optimization.observation.archive) == 2
        assert runtime.ledger.charged == 3
        assert [len(request.candidate_ids) for request in evaluator.submitted] == [2, 1]
    finally:
        runtime.close()


def test_failed_step_retry_reuses_rows_and_restarts_the_retry_count() -> None:
    class PartialRetry(ScriptedEvaluator):
        evaluation_limits = EvaluationLimits(retry_limit=1)

        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def collect(self, handle: Any, *, wait: bool = True) -> Any:
            request, problem = handle.backend_token
            self.calls += 1
            ids = np.asarray(request.candidate_ids, dtype=np.int64)
            handle._delivered_sequence = 0
            if self.calls == 1:
                valid = ids[:1]
                return [
                    EvaluationUpdate(
                        request.request_id,
                        EvaluationStatus.FAILED,
                        valid,
                        self._result(request, valid, problem),
                        _error_info("first"),
                        0,
                    )
                ]
            if self.calls <= 3:
                return [
                    EvaluationUpdate(
                        request.request_id,
                        EvaluationStatus.FAILED,
                        ids,
                        None,
                        _error_info("again"),
                        0,
                    )
                ]
            result = self._result(request, ids, problem)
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

    def _error_info(message: str) -> Any:
        from saealib.evaluators import EvaluationErrorInfo

        return EvaluationErrorInfo("Boom", message)

    evaluator = PartialRetry()
    root = scripted_optimizer_root(
        ScriptedStrategy(n=2, plan_factory=two_request_plan), max_fe(2)
    )
    runtime = _Runtime(root, sphere_problem_bounded_by_five(), evaluator, seed=23)
    try:
        with pytest.raises(EvaluationError, match="again"):
            runtime.step()
        assert len(runtime.optimization.published.archive) == 0
        assert runtime.ledger.charged == 3
        assert runtime.step() is StepStatus.ADVANCED
        assert len(runtime.optimization.published.archive) == 2
        assert runtime.ledger.charged == 5
        assert [len(request.candidate_ids) for request in evaluator.submitted] == [
            2,
            1,
            1,
            1,
        ]
    finally:
        runtime.close()


def test_failed_step_retry_reuses_completed_request_and_recharges_failed() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[2] = [("fail", 0)]
    root = scripted_optimizer_root(
        ScriptedStrategy(n=4, plan_factory=two_request_plan), max_fe(4)
    )
    runtime = _Runtime(root, sphere_problem_bounded_by_five(), evaluator, seed=29)
    try:
        with pytest.raises(EvaluationError, match="Boom"):
            runtime.step()
        assert len(runtime.optimization.published.archive) == 0
        assert runtime.ledger.charged == 4
        assert runtime.step() is StepStatus.ADVANCED
        assert len(runtime.optimization.published.archive) == 4
        assert runtime.ledger.charged == 6
        assert len(evaluator.submitted) == 3
        assert [len(request.candidate_ids) for request in evaluator.submitted] == [
            2,
            2,
            2,
        ]
    finally:
        runtime.close()


def test_skip_charges_failed_rows_warns_once_and_skips_the_archive() -> None:
    evaluator = _LimitedScripted(EvaluationLimits(on_failure="skip"))
    evaluator.default_script = [("fail", 0)]
    root = scripted_optimizer_root(
        ScriptedStrategy(n=4, plan_factory=two_request_plan), max_gen(1)
    )
    runtime = _Runtime(root, sphere_problem_bounded_by_five(), evaluator, seed=31)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert runtime.step() is StepStatus.ADVANCED
        skipped = [item for item in caught if "skipped" in str(item.message)]
        assert len(skipped) == 1
        assert "Boom" in str(skipped[0].message)
        assert runtime.ledger.charged == 4
        assert len(runtime.optimization.observation.archive) == 0
    finally:
        runtime.close()


def test_branch_and_commit_evaluations_follow_their_evaluators_limits() -> None:
    branch_failure = RuntimeError("branch failed once")
    state = {"failed": False}

    def branch_score(x: Any) -> np.ndarray:
        if not state["failed"]:
            state["failed"] = True
            raise branch_failure
        return np.array([-float(np.sum((np.asarray(x, dtype=float) - 0.25) ** 2))])

    given = _branch_problem(2, direction=1.0, func=branch_score)
    inner = branch_template(generations=2, n=2)
    results: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            results.append(
                strategy.solve(
                    strategy.inner,
                    key="retry",
                    problem=given,
                    evaluator=SerialEvaluator(retry_limit=1),
                )
            )

    runtime, _, _, _ = _branch_run(
        action,
        _branch_problem(2),
        attrs={"inner": inner},
        generations=1,
    )
    try:
        _drive(runtime)
        assert results and results[0].fe > 0
        assert len(results[0].archive) > 0
    finally:
        runtime.close()

    received = np.asarray([0.5, 0.25])
    receive_state = {"failed": False}

    def receive_score(x: Any) -> np.ndarray:
        if not receive_state["failed"] and np.allclose(x, received):
            receive_state["failed"] = True
            raise RuntimeError("received row failed once")
        return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

    receive_problem = _branch_problem(2, func=receive_score)
    inner_rows = branch_template(generations=2, n=2)
    observations: list[Any] = []

    def receive_action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            copied = strategy.branch(
                strategy.inner,
                key="rows",
                problem=receive_problem,
                evaluator=SerialEvaluator(retry_limit=1),
            )
            copied.receive(received)
            while copied.step_once() is not StepStatus.FINISHED:
                pass
            observations.append(copied.observation)

    runtime, _, _, _ = _branch_run(
        receive_action,
        _branch_problem(2),
        attrs={"inner": inner_rows},
        generations=1,
    )
    try:
        _drive(runtime)
        archived = np.asarray(
            observations[0].archive.get_array("x")[: len(observations[0].archive)]
        )
        assert any(np.allclose(row, received) for row in archived)
    finally:
        runtime.close()

    commit_state = {"failed": False}

    def commit_score(x: Any) -> np.ndarray:
        values = np.asarray(x, dtype=float)
        if not commit_state["failed"] and np.allclose(values, [2.0, 3.0]):
            commit_state["failed"] = True
            raise RuntimeError("commit row failed once")
        return np.array([float(np.sum(values**2))])

    commit_evaluator = SerialEvaluator(retry_limit=1)
    commit_runtime = _Runtime(
        scripted_optimizer_root(ScriptedStrategy(n=2), max_fe(5)),
        _row_problem(commit_score),
        commit_evaluator,
        seed=37,
    )
    try:
        assert commit_runtime.step() is StepStatus.ADVANCED
        commit_runtime.request(
            _AppendUnevaluatedRows(
                DenseVectorBatch(np.asarray([[2.0, 3.0]])),
                target="archive",
            )
        )
        assert commit_runtime.step() is StepStatus.ADVANCED
        archived = np.asarray(
            commit_runtime.optimization.published.archive.get_array("x")[
                : len(commit_runtime.optimization.published.archive)
            ]
        )
        assert any(np.allclose(row, [2.0, 3.0]) for row in archived)
    finally:
        commit_runtime.close()


def test_single_pending_algorithm_replacement_is_refused_at_the_commit_point() -> None:
    problem = sphere_problem_bounded_by_five()
    first = recording_ga(problem)
    replacement = recording_ga(problem)
    replacement._allows_concurrent_asks = False
    root = Optimizer(
        strategy=SteadyStateStrategy(algorithm=first),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
    )

    class LimitedEvaluator(ScriptedEvaluator):
        evaluation_limits = EvaluationLimits(max_pending=2)

    runtime = _Runtime(root, problem, LimitedEvaluator(), seed=41)
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        position = runtime.tree.position_of(first)
        runtime.request(ReplaceComponent(position, replacement))
        with pytest.warns(RuntimeWarning, match="refused a change"):
            for _ in range(80):
                status = runtime.step()
                if status is not StepStatus.WAITING:
                    break
        assert status is not StepStatus.WAITING
        assert root_strategy(runtime, SteadyStateStrategy).algorithm is first
        assert all(component is not replacement for component in runtime.tree.values())
        _drive(runtime)
    finally:
        runtime.close()

    second_root = Optimizer(
        strategy=SteadyStateStrategy(algorithm=recording_ga(problem)),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
    )
    stopping = _Runtime(
        second_root,
        problem,
        LimitedEvaluator(),
        seed=43,
        on_rejection="stop",
    )
    try:
        assert _settle(stopping) is StepStatus.ADVANCED
        stopping.request(
            ReplaceComponent(
                stopping.tree.position_of(second_root.strategy.algorithm),
                replacement,
            )
        )
        with pytest.raises(ReplacementRejectedError, match="updates every row"):
            stopping.step()
        assert root_strategy(stopping, SteadyStateStrategy).algorithm is not replacement
    finally:
        stopping.close()


def test_islands_refuse_an_algorithm_that_takes_no_rows_under_migration() -> None:
    from _support.component_fixtures import NoInjectedRowsAlgorithm
    from _support.composite_optimizers import island_optimizer
    from _support.problems import islands_sphere_problem as _island_problem

    base = _island_problem()

    def island(problem: Any, rows: Any) -> Any:
        algorithm = GA(
            crossover=_ga_operators()[0],
            mutation=_ga_operators()[1],
            parent_selection=_ga_operators()[2],
            survivor_selection=_ga_operators()[3],
        )
        return island_optimizer(
            problem,
            rows,
            generations=2,
            strategy=DirectStrategy(1, algorithm=algorithm),
        )

    first = island(base.derive(), [[0.0, 0.0], [1.0, 0.0]])
    second = island(base.derive(), [[2.0, 0.0], [3.0, 0.0]])
    root = Islands(
        [first, second],
        topology="ring",
        migration_interval=1,
        migration_size=1,
    )
    runtime = _Runtime(
        root,
        base,
        ScriptedEvaluator(),
        seed=47,
        on_rejection="stop",
    )
    try:
        position = runtime.tree.position_of(first.strategy.algorithm)
        runtime.request(ReplaceComponent(position, NoInjectedRowsAlgorithm()))
        with pytest.raises(
            ReplacementRejectedError,
            match=r"population\.accepts_injected_rows=False",
        ) as raised:
            runtime.step()
        assert str(raised.value.diagnostics[0].path) == (
            "islands[0].strategy.algorithm"
        )
    finally:
        runtime.close()


def test_async_collect_delivers_a_finished_job_while_slots_are_stalled() -> None:
    gate = threading.Event()
    started = {9.0: threading.Event(), 10.0: threading.Event()}

    def objective(x: Any) -> float:
        value = float(np.asarray(x)[0])
        event = started.get(value)
        if event is not None:
            event.set()
            gate.wait(5.0)
        return value

    problem = _row_problem(objective)
    evaluator = AsyncEvaluator(SerialEvaluator(), max_workers=2, timeout=0.02)
    from saealib.population.genome import DenseVectorBatch

    def request(request_id: int, value: float) -> EvaluationRequest:
        return EvaluationRequest(
            np.int64(request_id),
            np.asarray([request_id], dtype=np.int64),
            DenseVectorBatch(np.asarray([[value, 0.0]])),
        )

    handles: list[Any] = []
    try:
        finished = evaluator.submit(request(1, 3.0), problem)
        handles.append(finished)
        thread = finished.backend_token.thread
        assert thread is not None
        thread.join(5.0)
        assert not thread.is_alive()
        stalled = [
            evaluator.submit(request(2, 9.0), problem),
            evaluator.submit(request(3, 10.0), problem),
        ]
        handles.extend(stalled)
        for value, handle in zip((9.0, 10.0), stalled, strict=True):
            assert started[value].wait(5.0)
            assert handle.started_at is not None
        for handle in stalled:
            assert evaluator.detach(handle)
        waiting = evaluator.submit(request(4, 4.0), problem)
        handles.append(waiting)
        assert evaluator.collect(finished, wait=False)[0].status is (
            EvaluationStatus.COMPLETED
        )
        assert evaluator.collect(finished, wait=True)[0].status is (
            EvaluationStatus.COMPLETED
        )
        with pytest.raises(RuntimeError, match="worker slot"):
            evaluator.collect(waiting, wait=True)
        with pytest.raises(RuntimeError, match="worker slot"):
            evaluator.collect(waiting, wait=False)
    finally:
        gate.set()
        for handle in handles:
            thread = handle.backend_token.thread
            if thread is not None:
                thread.join(5.0)
        evaluator.close()


def _limited_run_setup(
    kind: str,
    failures: set[int],
) -> tuple[_Runtime, dict[str, Any], Any]:
    calls: dict[str, Any] = {"n": 0, "failed": []}

    def objective(x: Any) -> float:
        calls["n"] += 1
        if calls["n"] in failures:
            message = f"boom{calls['n']}"
            calls["failed"].append(message)
            raise ValueError(message)
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    problem = Problem(
        func=objective,
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0, -5.0],
        ub=[5.0, 5.0, 5.0],
    )
    operators = _ga_operators()
    algorithm = GA(
        crossover=operators[0],
        mutation=operators[1],
        parent_selection=operators[2],
        survivor_selection=operators[3],
    )
    strategy = (
        DirectStrategy(8, algorithm=algorithm)
        if kind == "batch"
        else SteadyStateStrategy(algorithm=algorithm)
    )
    root = Optimizer(
        strategy=strategy, initializer=RandomInitializer(8, 8), termination=max_fe(40)
    )
    evaluator: Evaluator
    if kind == "batch":
        evaluator = SerialEvaluator()
    else:
        evaluator = AsyncEvaluator(SerialEvaluator(), max_workers=4, max_pending=1)
    runtime = _Runtime(root, problem, evaluator, seed=1)
    return runtime, calls, evaluator


@pytest.mark.parametrize(
    ("kind", "failures", "expected_archive", "expected_charged", "expected_errors"),
    [
        ("batch", {20}, 40, 45, ["boom20"]),
        ("batch", {20, 21}, 32, 42, ["boom20", "boom21"]),
        ("refill", {20}, 37, 40, ["boom20"]),
        ("refill", {20, 21}, 36, 40, ["boom20", "boom21"]),
    ],
)
def test_a_failed_evaluation_does_not_hang_batch_or_refilling_runs(
    kind: str,
    failures: set[int],
    expected_archive: int,
    expected_charged: int,
    expected_errors: list[str],
) -> None:
    runtime, calls, _evaluator = _limited_run_setup(kind, failures)
    raised: list[str] = []
    try:
        for _ in range(400):
            try:
                status = runtime.step()
            except ValueError as error:
                raised.append(str(error))
                continue
            if status is StepStatus.FINISHED:
                break
        else:
            raise AssertionError("the run did not finish")
        observation = runtime.optimization.observation
        assert calls["failed"] == expected_errors
        assert raised == expected_errors
        assert observation.finish_reason == "termination"
        assert len(observation.archive) == expected_archive
        assert runtime.ledger.charged == expected_charged
    finally:
        runtime.close()
        if hasattr(_evaluator, "close"):
            _evaluator.close()


def test_a_child_receive_row_failure_retries_on_the_next_step() -> None:
    from _support.composite_optimizers import (
        RelayOptimizer,
        child_optimizer_and_strategy,
    )
    from _support.driven_runtimes import open_relay_runtime
    from _support.problems import callable_sphere_problem as _receive_problem

    from saealib.evaluators import (
        ORIGIN_KIND_APPENDED_ROWS,
        ORIGIN_KIND_METADATA,
        EvaluationErrorInfo,
    )

    class AppendedFailOnce(ScriptedEvaluator):
        def __init__(self) -> None:
            super().__init__()
            self.failed = False

        def collect(self, handle: Any, *, wait: bool = True) -> list[EvaluationUpdate]:
            request, _problem = handle.backend_token
            if (
                not self.failed
                and request.metadata.get(ORIGIN_KIND_METADATA)
                == ORIGIN_KIND_APPENDED_ROWS
            ):
                self.failed = True
                sequence = (
                    max(handle._delivered_sequence, handle._acknowledged_sequence) + 1
                )
                handle._delivered_sequence = sequence
                ids = np.asarray(request.candidate_ids, dtype=np.int64)
                return [
                    EvaluationUpdate(
                        request.request_id,
                        EvaluationStatus.FAILED,
                        ids,
                        None,
                        EvaluationErrorInfo("Boom", "appended failed"),
                        sequence,
                    )
                ]
            return super().collect(handle, wait=wait)

    child, _strategy = child_optimizer_and_strategy(_receive_problem(2))
    received = [[1.0, 2.0], [3.0, 4.0]]

    def action(target: Any, step: int) -> None:
        if step == 2:
            target.receive(received)

    evaluator = AppendedFailOnce()
    root = RelayOptimizer(child, action=action)
    with open_relay_runtime(root, _receive_problem(1), evaluator) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(EvaluationError, match="appended failed"):
            runtime.step()
        statuses = []
        for _ in range(40):
            status = runtime.step()
            statuses.append(status)
            if status is StepStatus.FINISHED:
                break
        assert statuses and statuses[-1] is StepStatus.FINISHED
        archived = np.asarray(
            child.observation.archive.get_array("x")[: len(child.observation.archive)]
        )
        assert all(
            any(np.allclose(row, expected) for row in archived) for expected in received
        )


@pytest.mark.parametrize("own", [False, True])
def test_a_branch_receive_row_failure_retries_on_the_next_step(own: bool) -> None:
    received = [0.5, 0.25]
    calls = {"received": 0}
    error = RuntimeError("receive boom")

    def objective(x: Any) -> np.ndarray:
        if np.allclose(x, received):
            calls["received"] += 1
            if calls["received"] == 1:
                raise error
        return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

    given = _branch_problem(2, func=objective)
    inner = branch_template(generations=2, n=2)
    observations: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step != 1:
            return
        copied = strategy.branch(
            strategy.inner,
            key="rows",
            problem=given,
            evaluator=SerialEvaluator() if own else None,
        )
        copied.receive(received)
        while copied.step_once() is not StepStatus.FINISHED:
            pass
        observations.append(copied.observation)

    runtime, _root, _caller, _ = _branch_run(
        action,
        _branch_problem(2),
        attrs={"inner": inner},
        generations=2,
    )
    try:
        raised: list[BaseException] = []
        statuses: list[StepStatus] = []
        for _ in range(12):
            try:
                status = runtime.step()
            except BaseException as exc:
                raised.append(exc)
                continue
            statuses.append(status)
            if status is StepStatus.FINISHED:
                break
        assert raised == [error]
        assert statuses[-1] is StepStatus.FINISHED
        assert calls["received"] == 2
        archive = observations[-1].archive
        archived = np.asarray(archive.get_array("x")[: len(archive)])
        assert any(np.allclose(row, received) for row in archived)
    finally:
        runtime.close()


@pytest.mark.parametrize("on_failure", ["raise", "skip"])
@pytest.mark.parametrize("kind", ["serial", "async"])
@pytest.mark.parametrize(
    "error_type", [SystemExit, KeyboardInterrupt], ids=["system-exit", "keyboard"]
)
def test_a_base_exception_from_an_objective_retries(
    kind: str, error_type: type[BaseException], on_failure: str
) -> None:
    marker = error_type("objective stopped")
    calls = {"n": 0}
    lock = threading.Lock()

    def objective(x: Any) -> float:
        with lock:
            calls["n"] += 1
            first = calls["n"] == 1
        if first:
            raise marker
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    evaluator: Evaluator
    if kind == "serial":
        evaluator = SerialEvaluator(on_failure=on_failure)
    else:
        evaluator = AsyncEvaluator(
            SerialEvaluator(), max_workers=2, on_failure=on_failure
        )
    runtime = _Runtime(
        scripted_optimizer_root(ScriptedStrategy(n=2), max_fe(2)),
        _row_problem(objective),
        evaluator,
        seed=1,
    )
    try:
        with pytest.raises(error_type) as raised:
            _settle(runtime)
        assert raised.value is marker
        assert not runtime.fatal
        assert _settle(runtime) in {StepStatus.ADVANCED, StepStatus.FINISHED}
        assert calls["n"] >= 2
        assert len(runtime.optimization.observation.archive) == 2
    finally:
        runtime.close()
        if isinstance(evaluator, AsyncEvaluator):
            evaluator.close()


def test_async_collect_returns_nothing_for_a_cancelled_or_closed_job() -> None:
    gate = threading.Event()
    started = threading.Event()

    def objective(x: Any) -> float:
        started.set()
        gate.wait(5.0)
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    problem = _row_problem(objective)

    def request(request_id: int) -> EvaluationRequest:
        return EvaluationRequest(
            np.int64(request_id),
            np.asarray([request_id], dtype=np.int64),
            DenseVectorBatch(np.asarray([[0.5, 0.25]])),
        )

    evaluator = AsyncEvaluator(SerialEvaluator(), max_workers=1)
    try:
        running = evaluator.submit(request(1), problem)
        queued = evaluator.submit(request(2), problem)
        assert started.wait(5.0)
        assert running.started_at is not None
        assert evaluator.cancel(queued)
        assert queued.status is EvaluationStatus.CANCELLED
        assert evaluator.collect(queued, wait=False) == []
    finally:
        gate.set()
        evaluator.close()

    closed_gate = threading.Event()
    closed_started = threading.Event()

    def closed_objective(x: Any) -> float:
        closed_started.set()
        closed_gate.wait(5.0)
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    closed_problem = _row_problem(closed_objective)
    closing = AsyncEvaluator(SerialEvaluator(), max_workers=1)
    try:
        running = closing.submit(request(1), closed_problem)
        queued = closing.submit(request(2), closed_problem)
        assert closed_started.wait(5.0)
        assert running.started_at is not None
        thread = threading.Thread(target=closing.close)
        thread.start()
        try:
            with closing._condition:
                assert closing._condition.wait_for(
                    lambda: queued.status is EvaluationStatus.CANCELLED,
                    timeout=5.0,
                )
            assert closing.collect(queued, wait=False) == []
        finally:
            closed_gate.set()
            thread.join(5.0)
        assert not thread.is_alive()
    finally:
        closed_gate.set()
        closing.close()


def test_a_budget_refusal_of_a_retry_raises_the_budget_failure() -> None:
    calls = {"n": 0}
    state = {"armed": False}

    def objective(x: Any) -> float:
        calls["n"] += 1
        if state["armed"]:
            state["armed"] = False
            raise ValueError("boom-retry")
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    runtime = _Runtime(
        scripted_optimizer_root(ScriptedStrategy(n=2), max_fe(10)),
        Problem(
            func=objective,
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-5.0, -5.0],
            ub=[5.0, 5.0],
            hard_max_fe=4,
        ),
        SerialEvaluator(retry_limit=1),
        seed=2,
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        state["armed"] = True
        with pytest.raises(EvaluationError, match="BudgetExhausted"):
            runtime.step()
        assert runtime.ledger.charged == 4
        statuses = _drive(runtime)
        assert statuses[-1] is StepStatus.FINISHED
        assert runtime.optimization.observation.finish_reason == "hard_max_fe"
        assert len(runtime.optimization.observation.archive) == 2
    finally:
        runtime.close()


class _RecordingSerial(SerialEvaluator):
    """Serial evaluator that records submitted requests through a wrapper hook."""

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.requests: list[EvaluationRequest] = []

    def evaluate_request(self, request: EvaluationRequest, problem: Problem) -> Any:
        self.requests.append(request)
        return super().evaluate_request(request, problem)


class _SplitRecordingSerial(_RecordingSerial):
    """Serial evaluator that records requests and asks for two-row splitting."""

    def __init__(self) -> None:
        super().__init__(on_failure="skip")
        self.evaluation_limits = EvaluationLimits(max_reserved_fe=2, on_failure="skip")


class _DelegatingEvaluator(Evaluator):
    """Custom evaluator that delegates batch work to the serial evaluator."""

    def __init__(self, limits: EvaluationLimits | None = None) -> None:
        self._limits = EvaluationLimits() if limits is None else limits

    @property
    def evaluation_limits(self) -> EvaluationLimits:
        return self._limits

    def evaluate_batch(self, x: Any, problem: Problem) -> Any:
        return SerialEvaluator().evaluate_batch(x, problem)


def _close_evaluator(evaluator: Any) -> None:
    if isinstance(evaluator, AsyncEvaluator):
        evaluator.close()


def test_serial_raise_without_retries_stops_at_first_failing_row() -> None:
    calls = {"n": 0}

    def objective(x: Any) -> float:
        calls["n"] += 1
        if calls["n"] == 2:
            raise ValueError("second row failed")
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    evaluator = _RecordingSerial()
    runtime = _Runtime(
        scripted_optimizer_root(ScriptedStrategy(n=4), max_fe(4)),
        _row_problem(objective),
        evaluator,
        seed=3,
    )
    try:
        with pytest.raises(ValueError, match="second row failed"):
            runtime.step()
        assert calls["n"] == 2
        assert len(evaluator.requests) == 1
        assert len(evaluator.requests[0].candidate_ids) == 4
        assert runtime.ledger.charged == 4
        assert len(runtime.optimization.observation.archive) == 0
    finally:
        runtime.close()


def test_serial_skip_keeps_computed_ids_and_evaluates_later_rows() -> None:
    calls = {"n": 0}

    def objective(x: Any) -> float:
        calls["n"] += 1
        if calls["n"] == 2:
            raise ValueError("second row failed")
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    evaluator = _RecordingSerial(on_failure="skip")
    runtime = _Runtime(
        scripted_optimizer_root(ScriptedStrategy(n=4), max_fe(4)),
        _row_problem(objective),
        evaluator,
        seed=5,
        history_channels=("evaluation",),
    )
    events: list[PostEvaluationRequestEvent] = []
    runtime.callbacks.register(PostEvaluationRequestEvent, events.append)
    try:
        with pytest.warns(RuntimeWarning, match="was skipped"):
            status = runtime.step()
        assert status is StepStatus.ADVANCED
        assert calls["n"] == 4
        assert runtime.ledger.charged == 4
        ids = np.asarray(evaluator.requests[0].candidate_ids, dtype=np.int64)
        assert len(ids) == 4
        failed = int(ids[1])
        successes = {int(ids[0]), int(ids[2]), int(ids[3])}
        archived = set(
            int(value)
            for value in runtime.optimization.observation.archive.get_array("id")[
                : len(runtime.optimization.observation.archive)
            ]
        )
        assert archived == successes
        assert failed not in archived
        assert len(events) == 1
        assert events[0].status is EvaluationStatus.FAILED
        assert events[0].size == 3
        assert set(int(value) for value in events[0].candidate_ids) == successes
        history = runtime.optimization.history
        assert history is not None
        channel = history.channel("evaluation")
        assert channel["status_code"].tolist() == [4]
        assert channel["size"].tolist() == [4]
        assert channel["charged"].tolist() == [4]
        assert channel["confirmed"].tolist() == [3]
        f_block = np.asarray(history.blocks("evaluation", "f")[0])
        assert np.isnan(f_block).sum() == 1
        assert np.isfinite(f_block).sum() == 3
    finally:
        runtime.close()


def test_serial_retry_recomputes_only_the_failed_row() -> None:
    calls = {"n": 0}
    failed_once = {"value": False}

    def objective(x: Any) -> float:
        calls["n"] += 1
        if calls["n"] == 2 and not failed_once["value"]:
            failed_once["value"] = True
            raise ValueError("second row failed")
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    evaluator = _RecordingSerial(retry_limit=1)
    runtime = _Runtime(
        scripted_optimizer_root(ScriptedStrategy(n=4), max_fe(4)),
        _row_problem(objective),
        evaluator,
        seed=7,
        history_channels=("evaluation",),
    )
    events: list[PostEvaluationRequestEvent] = []
    runtime.callbacks.register(PostEvaluationRequestEvent, events.append)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert calls["n"] == 5
        assert len(evaluator.requests) == 2
        first = np.asarray(evaluator.requests[0].candidate_ids, dtype=np.int64)
        second = np.asarray(evaluator.requests[1].candidate_ids, dtype=np.int64)
        assert len(first) == 4
        assert second.tolist() == [int(first[1])]
        assert runtime.ledger.charged == 5
        archived = set(
            int(value)
            for value in runtime.optimization.observation.archive.get_array("id")[
                : len(runtime.optimization.observation.archive)
            ]
        )
        assert archived == set(int(value) for value in first)
        history = runtime.optimization.history
        assert history is not None
        channel = history.channel("evaluation")
        assert channel["status_code"].tolist() == [4, 3]
        assert channel["attempt"].tolist() == [0, 1]
        assert channel["size"].tolist() == [4, 1]
        assert channel["charged"].tolist() == [4, 1]
        assert channel["confirmed"].tolist() == [3, 1]
        blocks = history.blocks("evaluation", "candidate_ids")
        assert len(blocks) == 2
        assert np.asarray(blocks[1]).reshape(-1).tolist() == [int(first[1])]
        assert [event.status for event in events] == [EvaluationStatus.COMPLETED]
    finally:
        runtime.close()


FAILING_ROWS = np.array([[-1.0, 0.2], [0.8, -0.3], [0.2, 0.4], [0.9, 0.1]])


class _FixedRows(RandomInitializer):
    def __init__(self) -> None:
        super().__init__(len(FAILING_ROWS), len(FAILING_ROWS))

    def initial_candidates(self, population, archive, *, progress, limit):
        rows = population.empty_like(capacity=len(FAILING_ROWS))
        rows.extend({"x": FAILING_ROWS})
        return rows


class _TwoArgumentError(Exception):
    """Pickle cannot restore this exception, because it calls it with one argument."""

    def __init__(self, name: str, row: float) -> None:
        super().__init__(f"{name} at {row}")


def _raise_plainly(x: Any) -> None:
    raise RuntimeError(f"row exploded at {x[0]}")


def _raise_unrestorable(x: Any) -> None:
    raise _TwoArgumentError("solver diverged", x[0])


def _joblib_run(fail: Any, evaluator: Any, *, steps: int = 0) -> Any:
    def objective(x: Any) -> float:
        if x[0] > 0.5:
            fail(x)
        return float(np.sum(x**2))

    return Optimizer(
        _row_problem(objective),
        algorithm=GA(*_ga_operators()),
        strategy=DirectStrategy(2),
        initializer=_FixedRows(),
        termination=max_gen(steps),
    ).create_runtime(seed=1, evaluator=evaluator)


def _first_values(runtime: Any) -> list[float]:
    return sorted(runtime.optimizer.observation.archive.get_array("x")[:, 0].tolist())


@pytest.mark.parametrize(
    ("backend", "fail", "message"),
    [
        ("threading", _raise_plainly, "RuntimeError: row exploded at 0.8"),
        ("loky", _raise_plainly, "RuntimeError: row exploded at 0.8"),
        ("loky", _raise_unrestorable, "_TwoArgumentError: solver diverged at 0.8"),
    ],
)
def test_joblib_loses_only_the_rows_that_raise(
    backend: str, fail: Any, message: str
) -> None:
    evaluator = JoblibEvaluator(n_jobs=2, backend=backend, on_failure="skip")
    with (
        _joblib_run(fail, evaluator) as runtime,
        pytest.warns(RuntimeWarning, match=message),
    ):
        runtime.run()
        assert _first_values(runtime) == [-1.0, 0.2]
        assert runtime.optimizer.observation.fe == 4


def test_joblib_raise_keeps_every_computed_row_for_the_next_step(tmp_path: Any) -> None:
    def fail_once(x: Any) -> None:
        marker = tmp_path / str(x[0])
        if not marker.exists():
            marker.touch()
            try:
                raise KeyError("missing mesh")
            except KeyError as error:
                raise RuntimeError(f"row exploded at {x[0]}") from error

    evaluator = JoblibEvaluator(n_jobs=2, backend="loky")
    with _joblib_run(fail_once, evaluator) as runtime:
        with pytest.raises(RuntimeError, match=r"row exploded at 0\.8") as raised:
            runtime.step()
        remote = str(raised.value.__cause__)
        assert "in fail_once" in remote and "missing mesh" in remote
        assert sorted(path.name for path in tmp_path.iterdir()) == ["0.8", "0.9"]
        runtime.step()
        assert _first_values(runtime) == [-1.0, 0.2, 0.8, 0.9]
        assert runtime.optimizer.observation.fe == 4 + 2


def test_joblib_refuses_an_objective_with_too_few_values() -> None:
    problem = Problem(
        lambda x: np.array([1.0]),
        dim=2,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )
    evaluator = JoblibEvaluator(n_jobs=2, backend="threading")
    with pytest.raises(ValueError, match=r"1 objective value.*defines 2"):
        evaluator.evaluate_batch(FAILING_ROWS, problem)


def _numbered_values(x: Any) -> list[float]:
    return [10 + x[0], 20 - x[0]]


def _numbered_problem(func: Any = _numbered_values, kind: Any = Problem) -> Problem:
    return kind(
        func,
        dim=2,
        n_obj=2,
        direction=np.array([-1.0, 1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=[InequalityConstraint(lambda x: x[0] - 2)],
    )


class _NumberedRows(_FixedRows):
    def initial_candidates(self, population, archive, *, progress, limit):
        rows = population.empty_like(capacity=4)
        rows.extend({"x": np.array([[float(i), 0.0] for i in range(4)])})
        return rows


def _numbered_run(evaluator: Any, problem: Problem, replicates: int = 1) -> Any:
    return Optimizer(
        problem,
        algorithm=GA(*_ga_operators()),
        strategy=DirectStrategy(2, evaluation_planner=RepeatedEvaluation(replicates)),
        initializer=_NumberedRows(),
        termination=max_gen(0),
    ).create_runtime(seed=1, evaluator=evaluator)


def _assert_numbered_archive(runtime: Any, fe: int) -> None:
    archive = runtime.optimizer.observation.archive
    first = archive.get_array("x")[:, 0]
    assert sorted(first) == [0, 1, 2, 3]
    np.testing.assert_allclose(
        archive.get_array("f"), np.column_stack([10 + first, 20 - first])
    )
    np.testing.assert_allclose(archive.get_array("g")[:, 0], first - 2)
    assert runtime.optimizer.observation.fe == fe


@pytest.mark.parametrize("failing", (None, 0, 1, 2, 3))
@pytest.mark.parametrize("replicates", (1, 3))
def test_joblib_rows_in_completion_order_keep_their_own_values(
    replicates: int, failing: int | None
) -> None:
    second_row_done = threading.Event()
    failed: list[int] = []

    def objective(x: Any) -> list[float]:
        row = int(x[0])
        if row == 0:
            assert second_row_done.wait(10)
        if row == 2:
            second_row_done.set()
        if row == failing and not failed:
            failed.append(row)
            raise RuntimeError("row exploded")
        return _numbered_values(x)

    evaluator = JoblibEvaluator(
        2, "threading", return_as="generator_unordered", batch_size=1, retry_limit=1
    )
    with _numbered_run(evaluator, _numbered_problem(objective), replicates) as runtime:
        runtime.run()
        _assert_numbered_archive(runtime, 4 * replicates + len(failed))


def test_joblib_raises_the_first_failure_in_row_order() -> None:
    last_row_failed = threading.Event()

    def objective(x: Any) -> list[float]:
        if x[0] == 0:
            assert last_row_failed.wait(10)
        if x[0] == 3:
            last_row_failed.set()
        raise RuntimeError(f"row {int(x[0])}")

    evaluator = JoblibEvaluator(
        2, "threading", return_as="generator_unordered", batch_size=1
    )
    rows = np.array([[float(i), 0.0] for i in range(4)])
    with pytest.raises(RuntimeError, match="row 0"):
        evaluator.evaluate_batch(rows, _numbered_problem(objective))


def test_a_surrounding_joblib_backend_does_not_change_the_worker_count() -> None:
    joblib = pytest.importorskip("joblib")
    both_started = threading.Barrier(2, timeout=10)

    def objective(x: Any) -> list[float]:
        both_started.wait()
        return _numbered_values(x)

    evaluator = JoblibEvaluator(2, "threading", batch_size=1)
    rows = np.array([[0.0, 0.0], [1.0, 0.0]])
    with joblib.parallel_backend("threading", n_jobs=1):
        result = evaluator.evaluate_batch(rows, _numbered_problem(objective))
    assert result.f[:, 0].tolist() == [10, 11]


class _FixedValue:
    def evaluate_batch(self, x: Any, problem: Any) -> EvaluationResult:
        return EvaluationResult(
            np.full((len(x), problem.n_obj), 77.0), np.zeros((len(x), 1))
        )


class _LaterFixedValue:
    def evaluate_batch(self, x: Any, problem: Any) -> EvaluationResult:
        return EvaluationResult(
            np.full((len(x), problem.n_obj), 66.0), np.zeros((len(x), 1))
        )


class _RequestValue:
    def evaluate_request(self, request: Any, problem: Any) -> EvaluationResult:
        rows = len(request.candidate_ids)
        return EvaluationResult(
            np.full((rows, problem.n_obj), 55.0), np.zeros((rows, 1))
        )


class _ForwardedRequest:
    def evaluate_request(self, request: Any, problem: Any) -> EvaluationResult:
        return cast(Any, super()).evaluate_request(request, problem)


def _bundled_options(bundled: Any) -> dict[str, Any]:
    return {"n_jobs": 1} if bundled is JoblibEvaluator else {}


@pytest.mark.parametrize("wrapped", (False, True))
@pytest.mark.parametrize("bundled", (SerialEvaluator, JoblibEvaluator))
def test_a_run_uses_an_overridden_evaluation_method(
    bundled: Any, wrapped: bool
) -> None:
    batch = type("Batch", (_FixedValue, bundled), {})
    inherited = type("Inherited", (batch,), {})
    forwarded = type("Forwarded", (_ForwardedRequest, batch), {})
    request_later = type("RequestLater", (_RequestValue, batch), {})
    batch_later = type("BatchLater", (_LaterFixedValue, request_later), {})
    both = type("Both", (bundled,), {**vars(_FixedValue), **vars(_RequestValue)})
    options = _bundled_options(bundled)
    on_instance = bundled(**options)
    on_instance.evaluate_batch = MethodType(_FixedValue.evaluate_batch, on_instance)
    expected = [
        (batch(**options), 77.0),
        (inherited(**options), 77.0),
        (on_instance, 77.0),
        (forwarded(**options), 77.0),
        (request_later(**options), 55.0),
        (batch_later(**options), 55.0),
        (both(**options), 55.0),
    ]
    for evaluator, value in expected:
        used = AsyncEvaluator(evaluator) if wrapped else evaluator
        with _numbered_run(used, _numbered_problem()) as runtime:
            runtime.run()
            values = runtime.optimizer.observation.archive.get_array("f")
            assert (values == value).all(), type(evaluator).__name__
        if wrapped:
            used.close()


class _DoubledValue:
    def evaluate_batch(self, x: Any, problem: Any) -> EvaluationResult:
        result = cast(Any, super()).evaluate_batch(x, problem)
        return EvaluationResult(2 * result.f, result.g)


@pytest.mark.parametrize("forwarded", (False, True))
@pytest.mark.parametrize("bundled", (SerialEvaluator, JoblibEvaluator))
def test_a_failed_override_leaves_no_unchanged_value(
    bundled: Any, forwarded: bool
) -> None:
    failed: list[float] = []

    def objective(x: Any) -> list[float]:
        if x[0] == 1 and not failed:
            failed.append(x[0])
            raise RuntimeError("row exploded")
        return _numbered_values(x)

    bases = (_ForwardedRequest,) if forwarded else ()
    kind = type("Doubling", (*bases, _DoubledValue, bundled), {})
    evaluator = kind(retry_limit=1, **_bundled_options(bundled))
    with _numbered_run(evaluator, _numbered_problem(objective)) as runtime:
        runtime.run()
        archive = runtime.optimizer.observation.archive
        first = archive.get_array("x")[:, 0]
        assert sorted(first) == [0, 1, 2, 3]
        assert archive.get_array("f")[:, 0].tolist() == (2 * (10 + first)).tolist()
        assert runtime.optimizer.observation.fe == 4 + 4


class _RecordingAdapter:
    def __init__(self) -> None:
        self.queries: list[Any] = []

    def transform(self, genomes: Any, request: Any) -> Any:
        ids = request.candidate_ids.tolist()
        metadata = dict(request.metadata)
        if "external_id" in metadata:
            # The part before the first colon is random for each run.
            metadata["external_id"] = metadata["external_id"].split(":", 1)[1]
        self.queries.append((int(request.request_id), ids, metadata))
        return genomes.array


class _ForwardedBatch:
    def evaluate_batch(self, x: Any, problem: Any) -> EvaluationResult:
        return cast(Any, super()).evaluate_batch(x, problem)


class _BatchFromRequest:
    def evaluate_request(self, request: Any, problem: Any) -> EvaluationResult:
        return cast(Any, self).evaluate_batch(request.payload, problem)


class _CopiedBatch:
    def evaluate_batch(self, x: Any, problem: Any) -> EvaluationResult:
        return cast(Any, super()).evaluate_batch(x.array.copy(), problem)


def test_an_adapter_reads_the_running_request_through_an_override() -> None:
    def queries(*bases: Any) -> list[Any]:
        adapter = _RecordingAdapter()
        problem = _numbered_problem()
        problem.evaluation_adapter = adapter
        evaluator = type("Used", (*bases, SerialEvaluator), {})()
        with _numbered_run(evaluator, problem, 3) as runtime:
            runtime.run()
            _assert_numbered_archive(runtime, 12)
        evaluator.evaluate_batch(DenseVectorBatch(np.zeros((2, 2))), problem)
        assert adapter.queries.pop() == (0, [0, 1], {})
        return adapter.queries

    expected = queries()
    assert len({request_id for request_id, _, _ in expected}) == 3
    assert queries(_ForwardedBatch) == expected
    assert queries(_ForwardedRequest, _ForwardedBatch) == expected
    assert queries(_BatchFromRequest) == expected
    assert queries(_CopiedBatch) == [(0, [0, 1, 2, 3], {})] * 3


def test_simultaneous_requests_give_the_adapter_their_own_candidate_ids() -> None:
    both_running = threading.Barrier(2, timeout=10)

    class Waiting(SerialEvaluator):
        def evaluate_batch(self, x: Any, problem: Any) -> EvaluationResult:
            both_running.wait()
            result = super().evaluate_batch(x, problem)
            both_running.wait()
            return result

    problem = _numbered_problem()
    adapter = _RecordingAdapter()
    problem.evaluation_adapter = cast(Any, adapter)
    evaluator = AsyncEvaluator(Waiting(), max_workers=2)
    try:
        handles = [
            evaluator.submit(
                EvaluationRequest(np.int64(number), ids, np.zeros((2, 2))), problem
            )
            for number, ids in ((1, np.array([4, 7])), (2, np.array([5, 9])))
        ]
        for handle in handles:
            (update,) = evaluator.collect(handle)
            assert update.status is EvaluationStatus.COMPLETED
    finally:
        evaluator.close()
    assert sorted(adapter.queries) == [(1, [4, 7], {}), (2, [5, 9], {})]


@pytest.mark.parametrize("bundled", (SerialEvaluator, JoblibEvaluator))
def test_an_override_that_only_counts_rows_changes_no_result(bundled: Any) -> None:
    counted: list[int] = []

    class Counting(bundled):
        def evaluate_batch(self, x: Any, problem: Any) -> EvaluationResult:
            counted.append(len(x))
            return super().evaluate_batch(x, problem)

    def objective(x: Any) -> list[float]:
        return [np.nan, 0.0] if x[0] == 1 else _numbered_values(x)

    evaluator = Counting(on_failure="skip", **_bundled_options(bundled))
    with (
        _numbered_run(evaluator, _numbered_problem(objective)) as runtime,
        pytest.warns(RuntimeWarning, match="NaN"),
    ):
        runtime.run()
        archive = runtime.optimizer.observation.archive
        assert sorted(archive.get_array("f")[:, 0]) == [10, 12, 13]
        assert runtime.optimizer.observation.fe == 4
    assert counted == [4]


class _WrongConstraintCount(Problem):
    def evaluate_constraints(self, x: Any) -> np.ndarray:
        values = super().evaluate_constraints(x)
        return np.append(values, 0.0) if x[0] == 1 else values


class _WrongBatchObjective(Problem):
    def evaluate_batch(self, x: Any) -> Any:
        values = [_numbered_values(row)[: 1 if row[0] == 1 else 2] for row in x]
        return values, [self.evaluate_constraints(row) for row in x]


@pytest.mark.parametrize(
    "evaluator",
    (
        SerialEvaluator(on_failure="skip"),
        JoblibEvaluator(2, "threading", on_failure="skip"),
    ),
    ids=("serial", "joblib"),
)
@pytest.mark.parametrize(
    ("func", "kind", "message"),
    (
        (lambda x: [1.0] if x[0] == 1 else _numbered_values(x), Problem, "1 objective"),
        (
            lambda x: [1.0] * 3 if x[0] == 1 else _numbered_values(x),
            Problem,
            "3 objective",
        ),
        (_numbered_values, _WrongConstraintCount, "2 constraint"),
    ),
)
def test_a_row_with_a_wrong_number_of_values_fails_alone(
    evaluator: Any, func: Any, kind: Any, message: str
) -> None:
    defined = 1 if "constraint" in message else 2
    with (
        _numbered_run(evaluator, _numbered_problem(func, kind)) as runtime,
        pytest.warns(RuntimeWarning, match=rf"{message} value.*defines {defined}"),
    ):
        runtime.run()
        archive = runtime.optimizer.observation.archive
        assert sorted(archive.get_array("f")[:, 0]) == [10, 12, 13]


def test_a_batch_problem_row_with_a_wrong_number_of_values_fails_alone() -> None:
    problem = _numbered_problem(kind=_WrongBatchObjective)
    with (
        _numbered_run(SerialEvaluator(on_failure="skip"), problem) as runtime,
        pytest.warns(RuntimeWarning, match=r"1 objective value.*defines 2"),
    ):
        runtime.run()
        archive = runtime.optimizer.observation.archive
        assert sorted(archive.get_array("f")[:, 0]) == [10, 12, 13]


_POOL_SCRIPT = """
import os, sys
import numpy as np
from saealib import (DirectStrategy, InequalityConstraint, JoblibEvaluator,
    Optimizer, Problem, RandomInitializer, max_gen)

def objective(x):
    if x[0] == 1 and sys.argv[1] in ("fail", "run"):
        raise RuntimeError("row exploded")
    return [10 + x[0], os.getpid()]

def constraint(x):
    return x[0] - 2

class FixedRows(RandomInitializer):
    def initial_candidates(self, population, archive, *, progress, limit):
        rows = population.empty_like(capacity=4)
        rows.extend({"x": np.array([[float(i), 0.0] for i in range(4)])})
        return rows

def run(problem):
    evaluator = JoblibEvaluator(2, "multiprocessing", on_failure="skip")
    optimizer = Optimizer(problem, strategy=DirectStrategy(2),
        initializer=FixedRows(4, 4), termination=max_gen(0))
    with optimizer.create_runtime(seed=1, evaluator=evaluator) as runtime:
        runtime.run()
        state = runtime.optimizer.observation
        f, g = state.archive.get_array("f"), state.archive.get_array("g")
        assert os.getpid() not in f[:, 1]
        print(state.fe, f[:, 0].tolist(), g[:, 0].tolist())

if __name__ == "__main__":
    function = (lambda x: objective(x)) if sys.argv[1] == "lambda" else objective
    problem = Problem(function, dim=2, n_obj=2, direction=np.array([-1.0, -1.0]),
        lb=[-5.0] * 2, ub=[5.0] * 2, constraints=[InequalityConstraint(constraint)])
    rows = np.array([[float(i), 0.0] for i in range(4)])
    if sys.argv[1] == "run":
        run(problem)
        sys.exit()
    try:
        result = JoblibEvaluator(2, "multiprocessing").evaluate_batch(rows, problem)
    except Exception as error:
        print(type(error).__name__, error, error.__cause__)
    else:
        assert os.getpid() not in result.f[:, 1]
        print(result.f[:, 0].tolist(), result.g[:, 0].tolist())
"""


@pytest.mark.parametrize(
    ("mode", "expected"),
    (
        ("plain", ["[10.0, 11.0, 12.0, 13.0] [-2.0, -1.0, 0.0, 1.0]"]),
        ("fail", ["RuntimeError row exploded", "in objective"]),
        ("run", ["4 [10.0, 12.0, 13.0] [-2.0, 0.0, 1.0]"]),
        ("lambda", ["ValidationError", "module level", "backend='loky'"]),
    ),
)
def test_a_multiprocessing_pool_needs_a_problem_that_pickle_can_serialize(
    tmp_path: Any, mode: str, expected: list[str]
) -> None:
    script = tmp_path / "pool_script.py"
    script.write_text(_POOL_SCRIPT)
    done = subprocess.run(
        [sys.executable, str(script), mode],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    for part in expected:
        assert part in done.stdout


def test_a_dead_worker_fails_its_request_and_the_retry_gets_a_new_one(
    tmp_path: Any,
) -> None:
    def die_once(x: Any) -> None:
        try:
            (tmp_path / "died").touch(exist_ok=False)
        except FileExistsError:
            return
        os._exit(3)

    evaluator = JoblibEvaluator(n_jobs=2, backend="loky", retry_limit=1)
    with _joblib_run(die_once, evaluator) as runtime:
        runtime.step()
        assert _first_values(runtime) == [-1.0, 0.2, 0.8, 0.9]
        assert runtime.optimizer.observation.fe == 4 + 4


def test_vector_batch_row_failure_keeps_successes_and_retries_only_failed_row() -> None:
    class VectorProblem(Problem):
        def evaluate_batch(self, x):
            charges.append(len(x))
            values = np.sum(np.asarray(x, dtype=float) ** 2, axis=1, keepdims=True)
            if len(x) > 1:
                values[1, 0] = np.nan
            return values, np.empty((len(x), 0))

    charges: list[int] = []
    problem = VectorProblem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        2,
        1,
        np.array([-1.0]),
        [-1.0, -1.0],
        [1.0, 1.0],
    )
    evaluator = SerialEvaluator(on_failure="skip", retry_limit=1)
    runtime = _Runtime(
        scripted_optimizer_root(ScriptedStrategy(n=5), max_fe(15)),
        problem,
        evaluator,
        seed=0,
    )
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        assert charges == [5, 1]
        assert runtime.ledger.charged == 6
        assert len(runtime.optimization.observation.archive) == 5
    finally:
        runtime.close()


def test_vector_batch_function_failure_fails_the_whole_submission() -> None:
    batch_calls: list[int] = []
    row_calls: list[float] = []

    class FailingBatchProblem(Problem):
        def evaluate_batch(self, x):
            batch_calls.append(len(x))
            raise RuntimeError("batch failed")

    def objective(x):
        row_calls.append(float(np.sum(np.asarray(x, dtype=float) ** 2)))
        return row_calls[-1]

    problem = FailingBatchProblem(
        objective,
        2,
        1,
        np.array([-1.0]),
        [-1.0, -1.0],
        [1.0, 1.0],
    )
    runtime = _Runtime(
        scripted_optimizer_root(ScriptedStrategy(n=3), max_fe(3)),
        problem,
        SerialEvaluator(),
        seed=1,
    )
    try:
        with pytest.raises(RuntimeError, match="batch failed"):
            runtime.step()
        assert batch_calls == [3]
        assert row_calls == []
        assert runtime.ledger.charged == 3
        assert len(runtime.optimization.observation.archive) == 0
    finally:
        runtime.close()


def test_async_serial_skip_runs_later_rows_of_a_multi_row_request() -> None:
    calls = {"n": 0}

    def objective(x: Any) -> float:
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("first row failed")
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    evaluator = AsyncEvaluator(
        SerialEvaluator(),
        max_workers=1,
        max_pending=2,
        on_failure="skip",
    )
    runtime = _Runtime(
        scripted_optimizer_root(ScriptedStrategy(n=4), max_fe(4)),
        _row_problem(objective),
        evaluator,
        seed=11,
    )
    try:
        with pytest.warns(RuntimeWarning, match="was skipped"):
            status = _settle(runtime)
        assert status is StepStatus.ADVANCED
        assert calls["n"] == 4
        assert runtime.ledger.charged == 4
        assert len(runtime.optimization.observation.archive) == 3
    finally:
        runtime.close()
        evaluator.close()


def test_async_serial_retry_last_attempt_stops_at_first_failing_row() -> None:
    calls = {"n": 0}

    def objective(x: Any) -> float:
        calls["n"] += 1
        if calls["n"] in {1, 2, 4}:
            raise ValueError(f"row failure {calls['n']}")
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    inner = _RecordingSerial()
    evaluator = AsyncEvaluator(
        inner,
        max_workers=1,
        max_pending=2,
        retry_limit=1,
    )
    runtime = _Runtime(
        scripted_optimizer_root(ScriptedStrategy(n=3), max_fe(3)),
        _row_problem(objective),
        evaluator,
        seed=13,
    )
    try:
        with pytest.raises(ValueError, match="row failure 4"):
            _settle(runtime)
        assert calls["n"] == 4
        assert len(inner.requests) == 3
        assert [len(request.candidate_ids) for request in inner.requests] == [2, 1, 2]
        assert inner.requests[2].candidate_ids.tolist() == [0, 1]
        assert runtime.ledger.charged == 5
    finally:
        runtime.close()
        evaluator.close()


def _channel_problem(channel: str) -> tuple[Problem, dict[str, int]]:
    calls = {"objective": 0, "constraint": 0}

    def objective(x: Any) -> float:
        calls["objective"] += 1
        if channel == "objective" and calls["objective"] == 2:
            return float("nan")
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    constraints: list[Any] = []
    if channel == "constraint":

        def constraint(x: Any) -> float:
            calls["constraint"] += 1
            if calls["constraint"] == 2:
                return float("nan")
            return float(np.asarray(x, dtype=float)[0] - 10.0)

        constraints = [InequalityConstraint(constraint)]

    problem = Problem(
        func=objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=constraints,
    )
    return problem, calls


def _nan_evaluator(kind: str, *, mode: str, retry_limit: int = 0) -> Any:
    if kind == "serial":
        return _RecordingSerial(on_failure=mode, retry_limit=retry_limit)
    if kind == "async":
        return AsyncEvaluator(
            SerialEvaluator(),
            max_workers=3,
            max_pending=2,
            on_failure=mode,
            retry_limit=retry_limit,
        )
    return _DelegatingEvaluator(
        EvaluationLimits(on_failure=mode, retry_limit=retry_limit)
    )


@pytest.mark.parametrize("kind", ["serial", "async", "custom"])
@pytest.mark.parametrize("channel", ["objective", "constraint"])
def test_nan_row_follows_skip_for_every_evaluator_and_names_its_channel(
    kind: str, channel: str
) -> None:
    problem, calls = _channel_problem(channel)
    evaluator = _nan_evaluator(kind, mode="skip")
    runtime = _Runtime(
        scripted_optimizer_root(ScriptedStrategy(n=3), max_fe(3)),
        problem,
        evaluator,
        seed=17,
        history_channels=("evaluation",),
    )
    events: list[PostEvaluationRequestEvent] = []
    runtime.callbacks.register(PostEvaluationRequestEvent, events.append)
    try:
        with pytest.warns(RuntimeWarning, match="NaN in") as caught:
            status = _settle(runtime)
        assert status is StepStatus.ADVANCED
        assert calls["objective"] == 3
        if channel == "constraint":
            assert calls["constraint"] == 3
        assert runtime.ledger.charged == 3
        observation = runtime.optimization.observation
        assert len(observation.archive) == 2
        archived = observation.archive
        f = np.asarray(archived.get_array("f")[:2])
        g = np.asarray(archived.get_array("g")[:2])
        cv = np.asarray(archived.get_array("cv")[:2])
        assert np.isfinite(f).all()
        assert np.isfinite(g).all()
        assert np.isfinite(cv).all()
        message = str(caught[0].message)
        channel_text = {
            "objective": "objective 0",
            "constraint": "constraint 0",
            "violation": "constraint violation",
        }[channel]
        assert "NaN" in message
        assert channel_text in message
        assert "candidate" in message
        failed_events = [
            event for event in events if event.status is EvaluationStatus.FAILED
        ]
        assert len(failed_events) == 1
        assert sum(event.size for event in events) == 2
        event_ids: set[int] = set()
        for event in events:
            assert event.candidate_ids is not None
            event_ids.update(int(value) for value in event.candidate_ids)
        archive_ids = {int(value) for value in observation.archive.get_array("id")[:2]}
        assert event_ids == archive_ids
        history = runtime.optimization.history
        assert history is not None
        recorded = history.channel("evaluation")
        assert int(np.count_nonzero(recorded["status_code"] == 4)) == 1
        assert int(recorded["size"].sum()) == 3
        assert int(recorded["charged"].sum()) == 3
        assert int(recorded["confirmed"].sum()) == 2
        f_blocks = [np.asarray(block) for block in history.blocks("evaluation", "f")]
        assert sum(block.shape[0] for block in f_blocks) == 3
        assert sum(int(np.isnan(block).sum()) for block in f_blocks) == 1
    finally:
        runtime.close()
        _close_evaluator(evaluator)


@pytest.mark.parametrize("kind", ["serial", "async", "custom"])
def test_nan_row_follows_retry_and_only_the_failed_row_is_recomputed(
    kind: str,
) -> None:
    calls = {"n": 0}

    def objective(x: Any) -> float:
        calls["n"] += 1
        if calls["n"] == 1:
            return float("nan")
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    evaluator = _nan_evaluator(kind, mode="raise", retry_limit=1)
    runtime = _Runtime(
        scripted_optimizer_root(ScriptedStrategy(n=3), max_fe(3)),
        _row_problem(objective),
        evaluator,
        seed=19,
        history_channels=("evaluation",),
    )
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        assert calls["n"] == 4
        assert runtime.ledger.charged == 4
        assert len(runtime.optimization.observation.archive) == 3
        history = runtime.optimization.history
        assert history is not None
        recorded = history.channel("evaluation")
        assert int(np.count_nonzero(recorded["status_code"] == 4)) == 1
        assert int(recorded["charged"].sum()) == 4
        assert int(recorded["confirmed"].sum()) == 3
        retry_rows = np.flatnonzero(recorded["attempt"] == 1)
        assert len(retry_rows) == 1
        row = int(retry_rows[0])
        assert int(recorded["status_code"][row]) == 3
        assert int(recorded["charged"][row]) == 1
        assert int(recorded["confirmed"][row]) == 1
        assert int(recorded["size"][row]) == 1
        block = np.asarray(history.blocks("evaluation", "candidate_ids")[row])
        assert block.reshape(-1).size == 1
    finally:
        runtime.close()
        _close_evaluator(evaluator)


@pytest.mark.parametrize("kind", ["serial", "async", "custom"])
@pytest.mark.parametrize("channel", ["objective", "constraint"])
@pytest.mark.parametrize("value", [float("inf"), float("-inf")])
def test_infinite_objective_and_constraint_rows_stay_valid(
    kind: str, channel: str, value: float
) -> None:
    def objective(x: Any) -> float:
        if channel == "objective":
            return value
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    constraints = (
        [InequalityConstraint(lambda x: value)] if channel == "constraint" else []
    )
    problem = Problem(
        func=objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=constraints,
    )
    evaluator = _nan_evaluator(kind, mode="raise")
    runtime = _Runtime(
        scripted_optimizer_root(ScriptedStrategy(n=3), max_fe(3)),
        problem,
        evaluator,
        seed=23,
    )
    try:
        if channel == "objective" and value < 0:
            with pytest.warns(RuntimeWarning, match="infinite on its best side"):
                assert _settle(runtime) is StepStatus.ADVANCED
        else:
            assert _settle(runtime) is StepStatus.ADVANCED
        assert runtime.ledger.charged == 3
        observation = runtime.optimization.observation
        assert len(observation.archive) == 3
        archived = observation.archive
        if channel == "objective":
            values = np.asarray(archived.get_array("f")[:3], dtype=float).reshape(-1)
            assert len(values) == 3
            assert all(item == value for item in values)
        else:
            g = np.asarray(archived.get_array("g")[:3], dtype=float)
            cv = np.asarray(archived.get_array("cv")[:3], dtype=float)
            assert all(item == value for item in g.reshape(-1))
            if value > 0:
                assert (cv == value).all()
            else:
                assert (cv == 0.0).all()
    finally:
        runtime.close()
        _close_evaluator(evaluator)


def test_runtime_split_requests_preserve_the_submission_failure_policy() -> None:
    calls = {"n": 0}

    def objective(x: Any) -> float:
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("first row failed")
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    evaluator = _SplitRecordingSerial()
    runtime = _Runtime(
        scripted_optimizer_root(ScriptedStrategy(n=4), max_fe(4)),
        _row_problem(objective),
        evaluator,
        seed=29,
    )
    try:
        with pytest.warns(RuntimeWarning, match="was skipped"):
            assert runtime.step() is StepStatus.ADVANCED
        requests = evaluator.requests
        assert [len(request.candidate_ids) for request in requests] == [2, 2]
        assert all(
            getattr(request, "_stop_at_first_row_failure") is False
            for request in requests
        )
        assert calls["n"] == 4
    finally:
        runtime.close()
