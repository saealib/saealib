"""Acquisition selection paired with the selected surrogate manager."""

from __future__ import annotations

import numpy as np

import saealib
from saealib.surrogate.base import ComparisonSurrogate
from saealib.surrogate.manager import (
    PairwiseSurrogateManager,
)
from saealib.surrogate.prediction import PredictionChannel, SurrogatePrediction

DIM = 2


class QuietComparisonSurrogate(ComparisonSurrogate):
    """Deterministic comparison surrogate; keeps pairwise prediction working."""

    def fit(self, train_x, train_y) -> None:
        self.n_train = len(train_x)

    def predict_proba(self, test_x) -> SurrogatePrediction:
        n = len(test_x)
        return SurrogatePrediction(
            channels={
                "objective": PredictionChannel(
                    value=np.linspace(0.2, 0.8, n).reshape(n, 1)
                )
            }
        )


def _sphere(x) -> np.ndarray:
    return np.array([float(np.sum(np.asarray(x) ** 2))])


def _pairwise(
    manager_type: type[PairwiseSurrogateManager] = PairwiseSurrogateManager,
) -> PairwiseSurrogateManager:
    return manager_type(surrogate=QuietComparisonSurrogate(), n_ref=3)


def test_minimize_with_pairwise_manager_uses_win_rate_acquisition() -> None:
    result = saealib.minimize(
        _sphere,
        surrogate=_pairwise(),
        dim=DIM,
        lb=[-1.0] * DIM,
        ub=[1.0] * DIM,
        max_fe=60,
        seed=1,
        verbose=False,
    )

    assert np.isfinite(np.asarray(result.f)).all()
