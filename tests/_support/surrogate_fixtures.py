"""Surrogate, accuracy, acquisition, and training-data doubles."""

from __future__ import annotations

from typing import Any

import numpy as np

from saealib import standalone
from saealib.surrogate.accuracy_evaluator import (
    AccuracyEvaluator,
    SurrogateAccuracy,
)
from saealib.surrogate.base import Surrogate
from saealib.surrogate.prediction import SurrogatePrediction


class UncopyableSurrogate(Surrogate):
    def __deepcopy__(self, memo: dict[int, Any]) -> Surrogate:
        del memo
        raise RuntimeError("copy failed")

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        del train_x, train_y

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        return SurrogatePrediction.objective(value=np.zeros((len(test_x), 1)))


class FixedAccuracyEvaluator(AccuracyEvaluator):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def evaluate(self, surrogate: Any, train_x: Any, train_y: Any) -> SurrogateAccuracy:
        del surrogate, train_y
        return SurrogateAccuracy(
            metrics={"spearman": float(self.value)}, n_samples=len(train_x)
        )


def acquisition_call_arguments():
    """Return the generator an unbound acquisition call takes."""
    return {
        "rng": np.random.default_rng(0),
    }


def score_in_direction(
    acquisition, prediction, direction, archive=None, *, decision_count=0
):
    """Prepare and score ``prediction`` with a passed direction, outside a run."""
    arguments = {"direction": direction}
    with standalone(acquisition, decision_count=decision_count):
        prepared = None
        if archive is not None:
            prepared = acquisition.prepare(
                archive, np.random.default_rng(0), **arguments
            )
        return acquisition.evaluate(
            np.zeros((len(prediction.value), 1)),
            prediction,
            archive,
            np.random.default_rng(1),
            prepared=prepared,
            **arguments,
        ).scores


def objective_prediction(value, std=None):
    """Build a SurrogatePrediction from plain arrays."""
    m = np.asarray(value, dtype=float)
    s = np.asarray(std, dtype=float) if std is not None else None
    return SurrogatePrediction.objective(value=m, std=s)
