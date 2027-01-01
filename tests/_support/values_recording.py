"""Recording wrapper around a Problem's true objective and constraints."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from threading import Lock, local
from typing import Any

import numpy as np

from saealib import RoleCallEvent
from saealib.evaluator import (
    AsyncEvaluator,
    JoblibEvaluator,
)
from saealib.feedback import IMPUTED, OBJECTIVE_SOURCE_CODES, SURROGATE, TRUE
from saealib.problem import Problem

TRUE_CODE = int(OBJECTIVE_SOURCE_CODES[TRUE])
NON_TRUE_CODES = frozenset(
    {int(OBJECTIVE_SOURCE_CODES[SURROGATE]), int(OBJECTIVE_SOURCE_CODES[IMPUTED])}
)


@dataclass
class _Call:
    """One evaluation of ``x``: its objective value and its constraint values."""

    x: np.ndarray
    g: np.ndarray
    value: Any = None
    failed: bool = False


@dataclass(frozen=True)
class Published:
    """One observation and the objective-call count up to its publication."""

    observation: Any
    calls_before: int


class Recorder:
    """Thread-safe record of every evaluation the wrapped problem performed."""

    def __init__(self, problem, func, constraints, aggregate):
        self.problem, self._func, self.aggregate = problem, func, aggregate
        self._funcs = [c.func for c in constraints]
        self.objective_calls, self.failures, self._lock = [], [], Lock()
        self.batch_sizes, self.delivered, self._current = [], {}, local()

    def _evaluation(self, x, slot):
        """Return this thread's evaluation of ``x`` that has not called ``slot``."""
        entry, called = getattr(self._current, "evaluation", (None, set()))
        if entry is None or slot in called or not np.array_equal(entry.x, x):
            entry = _Call(np.array(x, dtype=float), np.full(len(self._funcs), np.nan))
            called = set()
            self._current.evaluation = entry, called
        called.add(slot)
        return entry

    def _fail(self, entry, error):
        with self._lock:
            entry.failed = True
            self.failures.append(error)

    def _record(self, original, column=None):
        def call(x):
            entry = self._evaluation(x, column)
            if column is None:
                with self._lock:
                    self.objective_calls.append(entry)
            try:
                value = original(x)
            except BaseException as exc:
                self._fail(entry, exc)
                raise
            recorded = np.array(value, dtype=float, ndmin=1)
            if column is None:
                entry.value = recorded
            else:
                entry.g[column] = float(value)
            if np.isnan(recorded).any():
                self._fail(entry, ValueError("NaN evaluation value"))
            return value

        return call

    def _batch(self, original):
        def evaluate_batch(x):
            rows = np.atleast_2d(np.array(x, dtype=float))
            entries = [_Call(x, np.full(len(self._funcs), np.nan)) for x in rows]
            try:
                raw = original(x)
                if raw is None:
                    return None
                fs, gs = (np.array(v, dtype=float).reshape(len(rows), -1) for v in raw)
            except BaseException as exc:
                for entry in entries:
                    entry.failed = True
                with self._lock:
                    self.failures.append(exc)
                    self.objective_calls.extend(entries)
                raise
            for entry, f, g in zip(entries, fs, gs, strict=True):
                entry.value, entry.g = f, g
                entry.failed = bool(np.isnan(f).any() or np.isnan(g).any())
            with self._lock:
                self.batch_sizes.append(len(rows))
                self.objective_calls.extend(entries)
            return raw

        return evaluate_batch

    def watch(self, runtime):
        """Keep the true rows the root optimization receives, by candidate id."""

        def role(event):
            if event.phase == "after" and event.component is runtime.optimizer:
                self._deliver(event)

        runtime.callbacks.register(RoleCallEvent, role)

    def _deliver(self, event):
        # A step that fails publishes no role calls, so its rows never arrive here.
        if event.method == "initialize":
            rows, step = event.output.candidates, 0
            known = ~np.isnan(rows.get_array("f")).any(axis=1)
        elif event.method == "apply_results":
            results = event.inputs["results"]
            step = event.progress.step
            rows, known = results.candidates, np.asarray(results.evaluated)
        else:
            return
        for row in np.flatnonzero(known):
            g = rows.get_array("g")[row] if "g" in rows.schema else np.empty(0)
            x, f = (np.array(rows.get_array(name)[row], float) for name in ("x", "f"))
            self.delivered[int(rows.get_array("id")[row])] = step, x, f, np.array(g)

    def fresh_f(self, x):
        value = self._func(np.array(x, dtype=float, copy=True))
        return np.atleast_1d(np.asarray(value, dtype=float)).copy()

    def fresh_g(self, x):
        return np.asarray(
            [float(f(np.array(x, dtype=float, copy=True))) for f in self._funcs],
            dtype=float,
        )

    def outcomes_at(self, x):
        """Return ``(f, g)`` of every successful evaluation of ``x``."""
        with self._lock:
            calls = list(self.objective_calls)
        return [
            (c.value, c.g)
            for c in calls
            if not c.failed and c.value is not None and np.array_equal(c.x, x)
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
    wrapped.func = rec._record(problem.func)
    constraints = []
    for index, c in enumerate(originals):
        item = copy.copy(c)
        item.func = rec._record(c.func, index)
        constraints.append(item)
    wrapped.constraints = constraints
    if getattr(kind, "evaluate_batch") is not getattr(Problem, "evaluate_batch"):
        wrapped.evaluate_batch = rec._batch(problem.evaluate_batch)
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
