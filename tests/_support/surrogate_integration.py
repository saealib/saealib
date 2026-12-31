"""Fixtures for integrating SingleSurrogateManager with the driven runtime."""

from __future__ import annotations

import itertools
import threading
import time
from typing import Any, ClassVar

import numpy as np

from _support.sticky import StickyList
from saealib import (
    CategoricalVariable,
    ContinuousVariable,
    IntegerVariable,
    PreSelectionStrategy,
    Problem,
    SerialEvaluator,
)
from saealib.surrogate import RegressionSurrogate, SurrogatePrediction

_GATE_TOKENS = itertools.count(1)
_GATE_COUNTERS: dict[int, list[int]] = {}


class FailureGate:
    """Shared failure script that state copies and rollback keep by identity."""

    __slots__ = ("_token",)

    def __init__(self) -> None:
        self._token = next(_GATE_TOKENS)
        _GATE_COUNTERS[self._token] = [0, 0]

    @property
    def predict_failures(self) -> int:
        return _GATE_COUNTERS[self._token][0]

    @predict_failures.setter
    def predict_failures(self, value: int) -> None:
        _GATE_COUNTERS[self._token][0] = value

    @property
    def fit_failures(self) -> int:
        return _GATE_COUNTERS[self._token][1]

    @fit_failures.setter
    def fit_failures(self, value: int) -> None:
        _GATE_COUNTERS[self._token][1] = value

    def __deepcopy__(self, memo: dict[int, Any]) -> FailureGate:
        del memo
        return self


class InPlaceRngModel(RegressionSurrogate):
    """A model whose fit draws from its stream and rewrites arrays in place."""

    provides_uncertainty = False
    default_transform: ClassVar = {"x": None}

    def __init__(self, offset: float = 0.0) -> None:
        self.offset = float(offset)
        self._state = np.zeros(2)
        self._seen = np.zeros(1)
        self.fit_count = 0
        self.width: int | None = None
        self.gate = FailureGate()

    def fit(self, train_x: Any, train_y: Any) -> None:
        values = np.asarray(train_y, dtype=float).reshape(len(train_x), -1)[:, 0]
        self.fit_count += 1
        self.width = np.asarray(train_x).shape[1]
        self._state[0] = float(np.mean(values)) + self.offset + float(self.rng.random())
        self._state[1] = float(len(train_x))
        self._seen[:] = values[:1]
        if self.gate.fit_failures > 0:
            self.gate.fit_failures -= 1
            raise RuntimeError("injected fit failure")

    def predict(self, test_x: Any) -> SurrogatePrediction:
        if self.gate.predict_failures > 0:
            self.gate.predict_failures -= 1
            raise RuntimeError("injected prediction failure")
        rows = np.atleast_2d(np.asarray(test_x, dtype=float))
        if self.width is not None:
            assert rows.shape[1] == self.width
        value = np.full((len(rows), 1), float(self._state[0]))
        return SurrogatePrediction.objective(value=value)


class MixedEncoder:
    """Encode continuous, integer, and categorical coordinates."""

    def encode(self, genomes: Any) -> np.ndarray:
        x = np.asarray(genomes.array, dtype=float)
        return np.column_stack([x[:, :2], np.eye(3)[x[:, 2].astype(int)]])


def mixed_problem() -> Problem:
    """Return a mixed-variable one-objective problem."""

    return Problem(
        func=lambda x: float(x[0] + x[1]),
        dim=3,
        n_obj=1,
        direction=np.asarray([-1.0]),
        variables=[
            ContinuousVariable(0.0, 1.0),
            IntegerVariable(0, 4),
            CategoricalVariable(["a", "b", "c"]),
        ],
    )


class DelayedSerialEvaluator(SerialEvaluator):
    """Evaluate serially in a worker thread after a per-request delay."""

    def __init__(self, delays: list[float]) -> None:
        super().__init__()
        self.delays = list(delays)
        self.lock = threading.Lock()
        self.submissions = 0
        self.completion_order: list[int] = StickyList()

    def evaluate_batch(self, x: Any, problem: Problem) -> Any:
        with self.lock:
            index = self.submissions
            self.submissions += 1
        delay = self.delays[index] if index < len(self.delays) else 0.0
        if delay:
            time.sleep(delay)
        result = super().evaluate_batch(x, problem)
        with self.lock:
            self.completion_order.append(index)
        return result


class OutOfOrderSerialEvaluator(SerialEvaluator):
    """Block the first worker's evaluation until the second worker finishes."""

    def __init__(self) -> None:
        super().__init__()
        self.lock = threading.Lock()
        self.condition = threading.Condition(self.lock)
        self.submissions = 0
        self.completion_order: list[int] = StickyList()
        self.released = False

    def evaluate_batch(self, x: Any, problem: Problem) -> Any:
        with self.condition:
            index = self.submissions
            self.submissions += 1
        if index == 0:
            with self.condition:
                if not self.condition.wait_for(lambda: self.released, timeout=5.0):
                    raise RuntimeError("parallel evaluation requests did not overlap")
        result = super().evaluate_batch(x, problem)
        with self.condition:
            self.completion_order.append(index)
            if index == 1:
                self.released = True
                self.condition.notify_all()
        return result


class RefillingPreSelection(PreSelectionStrategy):
    """A pre-selection strategy that lets its plans outlive one step."""

    supports_async_refill = True
