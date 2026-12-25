"""Joint batch improvement acquisitions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from saealib._rng import _operator_rng
from saealib.acquisition.base import (
    AcquisitionFunction,
    AcquisitionResult,
    _reads_declared_channel,
    _require_comparable,
    direction_to_minimize_sign,
)
from saealib.component._direction import _refuse_direction
from saealib.exceptions import ValidationError
from saealib.population.population import _finite_in_bounds_objectives
from saealib.registry import register
from saealib.surrogate._prediction_meaning import _channel_read
from saealib.surrogate.prediction import _reading_channel

if TYPE_CHECKING:
    from saealib.execution.driving import Progress


def _normal_draws(prediction, rng: np.random.Generator, n_draws: int) -> np.ndarray:
    channel = prediction.channels[getattr(prediction, "_main", "objective")]
    mean = channel.value
    if mean.shape[1] != 1:
        raise ValidationError("joint expected improvement requires one objective")
    if channel.std is None:
        raise ValidationError("joint improvement requires uncertainty")
    std = channel.std[:, 0]
    covariance = channel.covariance
    if covariance is None:
        covariance = np.diag(std * std)
    covariance = np.asarray(covariance, dtype=np.float64)
    if covariance.shape != (len(mean), len(mean)):
        raise ValidationError("joint covariance must have shape (n, n)")
    return rng.multivariate_normal(mean[:, 0], covariance, size=n_draws)


def _qei_order(values: np.ndarray, best: float) -> tuple[np.ndarray, np.ndarray]:
    selected: list[int] = []
    marginal = np.zeros(values.shape[1], dtype=np.float64)
    current = np.zeros(values.shape[0], dtype=np.float64)
    for _ in range(values.shape[1]):
        utilities = np.empty(values.shape[1], dtype=np.float64)
        for index in range(values.shape[1]):
            if index in selected:
                utilities[index] = -np.inf
                continue
            next_value = (
                np.minimum(current, values[:, index]) if selected else values[:, index]
            )
            utilities[index] = np.maximum(best - next_value, 0.0).mean()
        index = int(np.argmax(utilities))
        selected.append(index)
        next_value = (
            np.minimum(current, values[:, index])
            if len(selected) > 1
            else values[:, index]
        )
        utility = np.maximum(best - next_value, 0.0).mean()
        marginal[index] = utility - (
            np.maximum(best - current, 0.0).mean() if len(selected) > 1 else 0.0
        )
        current = next_value
    return np.asarray(selected, dtype=np.intp), marginal


@register()
class BatchExpectedImprovement(AcquisitionFunction):
    """Monte Carlo qEI with candidate-joint covariance and greedy set utility."""

    reads = ("objective",)
    requires_uncertainty = True
    _compares_with_objectives = True

    @_refuse_direction(1)
    def __init__(self, n_draws: int = 4096):
        if n_draws < 1:
            raise ValidationError("n_draws must be positive")
        self.n_draws = n_draws

    @_reads_declared_channel
    def evaluate(
        self,
        candidates_x,
        prediction,
        archive,
        rng: np.random.Generator | None = None,
        *,
        prepared=None,
        progress: Progress,
        direction: np.ndarray | None = None,
    ):
        """Return greedy qEI marginal scores from joint normal draws."""
        if prediction is None:
            raise ValidationError("qEI requires a prediction")
        prediction = _reading_channel(prediction, _channel_read(self))
        _require_comparable(self, prediction)
        draws = _normal_draws(prediction, _operator_rng(self, rng), self.n_draws)
        sign = float(
            np.asarray(direction_to_minimize_sign(self.direction)).reshape(-1)[0]
        )
        best = float(np.min(_finite_in_bounds_objectives(archive)[:, 0] * sign))
        order, marginal = _qei_order(draws * sign, best)
        scores = np.full(len(order), -np.inf, dtype=np.float64)
        scores[order] = np.arange(len(order), 0, -1, dtype=np.float64)
        return AcquisitionResult(
            scores=scores,
            artifacts={"joint": True, "order": order, "qei": marginal},
        )
