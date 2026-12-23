"""Recording wrapper around a Problem's true objective and constraints."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from threading import Lock
from typing import Any

import numpy as np

from saealib.evaluators import AsyncEvaluator, JoblibEvaluator
from saealib.feedback import IMPUTED, OBJECTIVE_SOURCE_CODES, SURROGATE, TRUE
from saealib.problem import Problem

TRUE_CODE = int(OBJECTIVE_SOURCE_CODES[TRUE])
NON_TRUE_CODES = frozenset(
    {int(OBJECTIVE_SOURCE_CODES[SURROGATE]), int(OBJECTIVE_SOURCE_CODES[IMPUTED])}
)


@dataclass
class _Call:
    x: np.ndarray
    value: Any = None
    failed: bool = False


@dataclass(frozen=True)
class Published:
    """One observation and the objective-call count up to its publication."""

    observation: Any
    calls_before: int


class Recorder:
    """Thread-safe record of every x passed to the wrapped objective and constraints."""

    def __init__(self, problem, func, constraints, aggregate):
        self.problem, self._func, self.aggregate = problem, func, aggregate
        self._funcs = [c.func for c in constraints]
        self.objective_calls, self.constraint_calls = [], [[] for _ in constraints]
        self.failures, self._lock = [], Lock()

    def _append(self, calls, x, value=None, failed=False):
        entry = _Call(np.array(x, dtype=float, copy=True), value, failed)
        with self._lock:
            calls.append(entry)
        return entry

    def _fail(self, entry, error):
        """Mark a call failed, with the objective call of the same evaluation."""
        with self._lock:
            entry.failed = True
            self.failures.append(error)
            for call in reversed(self.objective_calls):
                if np.array_equal(call.x, entry.x):
                    call.failed = True
                    break

    def _record(self, calls, original, *, scalar=False):
        def call(x):
            entry = self._append(calls, x)
            try:
                value = original(x)
            except BaseException as exc:
                self._fail(entry, exc)
                raise
            recorded = (
                float(value)
                if scalar
                else np.atleast_1d(np.asarray(value, dtype=float)).copy()
            )
            entry.value = recorded
            if np.isnan(recorded).any():
                self._fail(entry, ValueError("NaN evaluation value"))
            return value

        return call

    def _batch(self, original, n_constraints):
        def evaluate_batch(x):
            rows = np.atleast_2d(np.array(x, dtype=float, copy=True))
            try:
                raw = original(x)
                if raw is None:
                    return None
                f_raw, g_raw = raw
                fs = np.asarray(f_raw, dtype=float).reshape(len(rows), -1)
                gs = np.asarray(g_raw, dtype=float).reshape(len(rows), -1)
            except BaseException as exc:
                with self._lock:
                    self.failures.append(exc)
                for row in rows:
                    self._append(self.objective_calls, row, failed=True)
                raise
            for i, row in enumerate(rows):
                values = [
                    float(gs[i, col]) if col < gs.shape[1] else 0.0
                    for col in range(n_constraints)
                ]
                failed = bool(np.isnan(fs[i]).any() or np.isnan(values).any())
                self._append(self.objective_calls, row, fs[i].copy(), failed)
                for col, value in enumerate(values):
                    self._append(self.constraint_calls[col], row, value, failed)
            return raw

        return evaluate_batch

    def fresh_f(self, x):
        value = self._func(np.array(x, dtype=float, copy=True))
        return np.atleast_1d(np.asarray(value, dtype=float)).copy()

    def fresh_g(self, x):
        return np.asarray(
            [float(f(np.array(x, dtype=float, copy=True))) for f in self._funcs],
            dtype=float,
        )

    def values_at(self, x, column=None):
        target = np.asarray(x, dtype=float)
        with self._lock:
            calls = list(
                self.objective_calls
                if column is None
                else self.constraint_calls[column]
            )
        return [
            c.value
            for c in calls
            if not c.failed and c.value is not None and np.array_equal(c.x, target)
        ]


def recorded_problem(problem, *, aggregate=None):
    """Return a plain Problem whose objective and constraints feed a fresh recorder."""
    if not isinstance(problem, Problem):
        raise TypeError("recorded_problem requires a Problem")
    kind = type(problem)
    for name in ("evaluate", "evaluate_constraints"):
        if getattr(kind, name) is not getattr(Problem, name):
            raise TypeError(f"cannot observe {kind.__name__}.{name}: it bypasses func")
    if problem.evaluation_adapter is not None:
        raise TypeError("cannot observe an evaluation_adapter; it changes the payload")
    wrapped, originals = copy.copy(problem), list(problem.constraints)
    rec = Recorder(problem, problem.func, originals, aggregate)
    wrapped.func = rec._record(rec.objective_calls, problem.func)
    constraints = []
    for index, c in enumerate(originals):
        item = copy.copy(c)
        item.func = rec._record(rec.constraint_calls[index], c.func, scalar=True)
        constraints.append(item)
    wrapped.constraints = constraints
    if getattr(kind, "evaluate_batch") is not getattr(Problem, "evaluate_batch"):
        wrapped.evaluate_batch = rec._batch(problem.evaluate_batch, len(originals))
    return wrapped, rec


def refuse_process_evaluator(evaluator):
    """Refuse only evaluators that leave this process and cannot feed the recorder."""
    seen = set()
    while evaluator is not None and id(evaluator) not in seen:
        seen.add(id(evaluator))
        if (
            isinstance(evaluator, JoblibEvaluator)
            and evaluator.n_jobs != 1
            and evaluator.backend not in {"threading", "sequential"}
        ):
            raise TypeError(
                f"process-based JoblibEvaluator({evaluator.n_jobs!r}, "
                f"{evaluator.backend!r}) cannot be observed; use threading"
            )
        evaluator = getattr(evaluator, "_evaluator", None)


def pending_evaluations(evaluator):
    """Return queued or active asynchronous evaluations for the recorder."""
    count, seen = 0, set()
    while evaluator is not None and id(evaluator) not in seen:
        seen.add(id(evaluator))
        if isinstance(evaluator, AsyncEvaluator):
            with evaluator._condition:
                count += len(evaluator._queue) + len(evaluator._active)
        evaluator = getattr(evaluator, "_evaluator", None)
    return count
