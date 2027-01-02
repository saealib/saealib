"""Components that record the values they read, and small runs around them."""

from __future__ import annotations

from typing import Any

import numpy as np

from _support.sticky import StickyList
from saealib import (
    AcquisitionResult,
    Optimizer,
    Problem,
    max_gen,
)
from saealib.acquisition import AcquisitionFunction
from saealib.initializer import LHS
from saealib.strategy import IndividualBased
from saealib.surrogate import (
    RegressionSurrogate,
    SurrogatePrediction,
)
from saealib.surrogate.manager import Global

LOWER = np.array([10.0, -200.0])
UPPER = np.array([14.0, 200.0])


class ProbeSurrogate(RegressionSurrogate):
    """Record what it reads and predict 0.5 with a standard deviation of 2."""

    provides_uncertainty = True

    def __init__(self) -> None:
        self.fitted: list[tuple[np.ndarray, np.ndarray]] = StickyList()
        self.asked: list[np.ndarray] = StickyList()

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        self.fitted.append((np.array(train_x), np.array(train_y)))

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        self.asked.append(np.array(test_x))
        columns = np.atleast_2d(self.fitted[-1][1].T).shape[0]
        shape = (len(test_x), columns)
        return SurrogatePrediction.objective(
            value=np.full(shape, 0.5), std=np.full(shape, 2.0)
        )


class ProbeAcquisition(AcquisitionFunction):
    """Record what it reads and score every candidate alike."""

    accepts = ("objective",)
    requires_uncertainty = False

    def __init__(self) -> None:
        self.seen: list[dict[str, np.ndarray]] = StickyList()

    def evaluate(
        self, candidates_x, prediction, archive, rng=None, **options
    ) -> AcquisitionResult:
        point = candidates_x[0]
        rows, distances = archive.get_knn(point, 3)
        quantity = prediction.quantities["objective"]
        self.seen.append(
            {
                "candidates": np.array(candidates_x),
                "id": np.array(archive.get_array("id")),
                "x": np.array(archive.x),
                "f": np.array(archive.f),
                "column_f": np.array(archive.columns["f"]),
                "nearest": np.array(rows),
                "distances": np.array(distances),
                "value": np.array(prediction.value),
                "std": np.array(prediction.std),
                "covariance": np.array(quantity.covariance),
                "samples": np.array(quantity.samples),
                "type": np.array(type(archive).__name__),
            }
        )
        return AcquisitionResult(scores=np.zeros(len(candidates_x)))


def probe_problem(n_obj: int = 1, lower: Any = LOWER, upper: Any = UPPER) -> Problem:
    """Return a problem whose variables and objectives differ in scale."""

    def func(x: Any) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        first = 1000.0 * float(np.sum(((x - lower) / (upper - lower)) ** 2))
        return np.array([first, 5.0 + float(x[0])][:n_obj])

    return Problem(
        func=func,
        dim=len(lower),
        n_obj=n_obj,
        direction=-np.ones(n_obj),
        lb=list(lower),
        ub=list(upper),
    )


def probe_optimizer(
    surrogate: Any = None,
    *,
    problem: Problem | None = None,
    manager: Any = None,
    acquisition: Any = None,
    strategy: Any = None,
    steps: int = 2,
    **options: Any,
) -> Any:
    """Return an optimizer around probes, individual-based unless told."""
    if strategy is None:
        if manager is None:
            manager = Global(surrogate or ProbeSurrogate())
        strategy = IndividualBased(
            0.25,
            surrogate_manager=manager,
            acquisition=acquisition or ProbeAcquisition(),
            **options,
        )
    return Optimizer(
        problem or probe_problem(),
        strategy=strategy,
        initializer=LHS(12, 12, 0),
        termination=max_gen(steps),
    )


def to_unit(x: np.ndarray, lower: Any = LOWER, upper: Any = UPPER) -> np.ndarray:
    """Return ``x`` with the bounds at 0 and 1."""
    return (x - np.asarray(lower)) / (np.asarray(upper) - np.asarray(lower))
