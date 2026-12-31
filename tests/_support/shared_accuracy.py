"""Surrogates and problems that use shared values during accuracy evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np

from saealib.problem import Problem
from saealib.surrogate.base import Surrogate
from saealib.surrogate.prediction import SurrogatePrediction


def shared_accuracy_problem(dim: int = 2) -> Problem:
    """Return a sphere problem with one objective."""
    return Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=dim,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0] * dim,
        ub=[5.0] * dim,
    )


def shared_accuracy_surrogate(
    events: list[tuple[Any, ...]], *, writes: bool
) -> Surrogate:
    """Return a surrogate that records shared reads and optionally writes."""

    shared_writes = ("shared.v",) if writes else ()

    class SharedAccuracySurrogate(Surrogate):
        reads = ("shared.v",)
        writes = shared_writes

        def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
            del train_x, train_y
            events.append(("fit", self.shared["v"]))

        def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
            before = self.shared["v"]
            if writes:
                self.shared["v"] = before + 1
                events.append(("predict", before, self.shared["v"]))
            else:
                events.append(("predict", before))
            return SurrogatePrediction.objective(
                value=np.zeros((len(test_x), 1), dtype=float)
            )

    return SharedAccuracySurrogate()
