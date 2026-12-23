"""A run whose evaluations wait in worker threads until the test releases them."""

from __future__ import annotations

import threading
from typing import Any

from _support.run_components import (
    ScopedEvaluator,
    Script,
    scripted_optimizer,
    scripted_problem,
)
from _support.run_model import reached, same
from _support.values import check_publication, recorded_problem
from saealib import AsyncEvaluator, GenerationEndEvent, SetParameter
from saealib.execution.driving import StepStatus

WAIT = 5.0


class GatedEvaluator(ScopedEvaluator):
    """Hold every request until ``gate`` is open."""

    def __init__(self, script: Script) -> None:
        super().__init__(script)
        self.gate, self.started = threading.Event(), threading.Event()
        self.timed_out = False

    def evaluate_request(self, request, problem):
        self.started.set()
        if not self.gate.wait(WAIT):
            self.timed_out = True
            raise TimeoutError("nobody opened the gate")
        return super().evaluate_request(request, problem)


class InterruptedEvaluator(AsyncEvaluator):
    """Reach the script when the run polls, cancels or detaches a request."""

    def __init__(self, inner: Any, script: Script, **options: Any) -> None:
        super().__init__(inner, **options)
        self.script = script

    def collect(self, handle, *, wait=False):
        self.script.reach("collect")
        return super().collect(handle, wait=wait)

    def cancel(self, handle):
        self.script.reach("cancel")
        return super().cancel(handle)

    def detach(self, handle):
        self.script.reach("detach")
        return super().detach(handle)


class GatedRun:
    """Drive one optimization while its evaluations are held or released."""

    def __init__(self, *, generations: int = 3, hard_max_fe: int | None = None):
        self.script = Script()
        self.problem, self.recorder = recorded_problem(
            scripted_problem(self.script, hard_max_fe=hard_max_fe)
        )
        self.threads = set(threading.enumerate())
        self.inner = GatedEvaluator(self.script)
        self.evaluator = InterruptedEvaluator(self.inner, self.script, max_workers=1)
        self.runtime: Any = scripted_optimizer(
            self.script, self.problem, generations=generations
        ).create_runtime(seed=1, evaluator=self.evaluator)
        self.generations = generations
        self.step, self.finished, self.closed = -1, False, False
        self.scale, self.requested = 1.0, None
        self.waiting = False
        self.sound = True
        self.delivered: list[int] = []
        self.runtime.callbacks.register(GenerationEndEvent, self._delivered)

    def _delivered(self, event: Any) -> None:
        self.delivered.append(event.ctx.step)

    def _publications(self) -> list[Any]:
        state = self.runtime.optimizer.observation
        return [state.step, state.fe, state.finish_reason] + [
            rows.get_array(name).tolist()
            for rows in (state.population, state.archive)
            for name in ("id", "x", "f")
        ]

    def hold(self) -> None:
        """Start the next step and leave its evaluation running."""
        if self.waiting or self.step >= self.generations or self.finished:
            return
        self.inner.gate.clear()
        self.inner.started.clear()
        before = self._publications()
        for _ in range(2):
            same("status", self.runtime.step(), StepStatus.WAITING)
            same("publications while waiting", self._publications(), before)
        assert self.inner.started.wait(WAIT)
        self.waiting = True
        if self.requested is not None:
            self.scale, self.requested = self.requested, None
        self.check()

    def release(self) -> None:
        """Let the evaluation finish, and step until the run publishes."""
        self.inner.gate.set()
        status = self._settle()
        if status is StepStatus.ADVANCED:
            self.step += 1
        else:
            self.finished = True
        if not self.waiting and self.requested is not None:
            self.scale, self.requested = self.requested, None
        self.waiting = False
        self.check()

    def _settle(self) -> StepStatus:
        while (status := self.runtime.step()) is StepStatus.WAITING:
            pass
        return status

    def request(self, scale: float) -> None:
        self.runtime.request(SetParameter("strategy.source", "scale", scale))
        self.requested = scale
        self.check()

    def interrupt(self, times: int) -> None:
        """Interrupt the poll of a held evaluation, and keep the trial open."""
        before = self._publications()
        for number in range(times):
            failure = KeyboardInterrupt(f"poll {number}")
            self.script.failures["collect"].append(failure)
            try:
                self.runtime.step()
            except KeyboardInterrupt as error:
                assert error is failure
            else:
                raise AssertionError("the interrupt was lost")
            same("publications after an interrupt", self._publications(), before)
            reached["interrupt while polling"] += 1

    def close(self, *interrupted: str) -> None:
        """Close while evaluations may run; interrupted closes are repeated."""
        failures = [KeyboardInterrupt(place) for place in interrupted]
        for place, failure in zip(interrupted, failures, strict=True):
            self.script.failures[place].append(failure)
        for _ in range(len(interrupted) + 1):
            try:
                self.runtime.close()
            except KeyboardInterrupt as error:
                assert any(error is failure for failure in failures)
                reached["interrupt while closing"] += 1
        self.closed = True
        for failures_left in self.script.failures.values():
            failures_left.clear()
        self.runtime.close()
        calls = len(self.recorder.objective_calls)
        held, rows = self.waiting, 3 if self.step < 0 else 2
        self.evaluator.close()
        assert not self.inner.timed_out, "a closed run still waits for its evaluation"
        self.inner.gate.set()
        for thread in set(threading.enumerate()) - self.threads:
            thread.join(WAIT)
        same("threads", set(threading.enumerate()) - self.threads, set())
        late = len(self.recorder.objective_calls) - calls
        assert late <= (rows if held else 0)
        same("deliveries after close", self.delivered, self._generations())
        reached["closed while an evaluation runs"] += held
        for call in (self.runtime.step, lambda: self.runtime.request(
            SetParameter("strategy.source", "scale", 0.5))):  # fmt: skip
            try:
                call()
            except Exception as error:
                same("code", getattr(error, "code", None), "runtime_closed")
            else:
                raise AssertionError("a closed run accepted an operation")

    def _generations(self) -> list[int]:
        return list(range(1, self.step + 1))

    def check(self) -> None:
        self.sound = False
        state = self.runtime.optimizer.observation
        done = self.step + 1
        rows = 3 + 2 * self.step if done else 0
        same("step", state.step, max(self.step, 0))
        same("fe", state.fe, rows)
        same("archive rows", len(state.archive), rows)
        same("finished", state.finish_reason is not None, self.finished)
        same("deliveries", self.delivered, self._generations())
        if not self.waiting:
            same("evaluations", len(self.recorder.objective_calls), rows)
            if done:
                check_publication(state, self.recorder)
                if self.step >= 1 and self.requested is None:
                    x = self.runtime.optimizer.strategy.source.scale
                    same("scale", x, self.scale)
        self.sound = True
