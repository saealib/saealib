"""Joint batch improvement acquisitions."""

from __future__ import annotations

import numpy as np

from saealib._argument_checks import _positive_int
from saealib._public_module import _publish_public_module
from saealib._rng import _operator_rng
from saealib.acquisition.base import (
    AcquisitionFunction,
    AcquisitionResult,
    _finite_prediction_rows,
    _reading,
    _require_comparable,
    _scores_without_reference,
    _scoring_view,
    direction_to_minimize_sign,
)
from saealib.component._direction import _refuse_direction
from saealib.exceptions import ValidationError
from saealib.population._population import _incumbent_objectives
from saealib.registry import register


def _normal_draws_inputs(prediction) -> tuple[np.ndarray, np.ndarray]:
    quantity = prediction.quantities[getattr(prediction, "_main", "objective")]
    mean = quantity.value
    if mean.shape[1] != 1:
        raise ValidationError("joint expected improvement requires one objective")
    if quantity.std is None:
        raise ValidationError("joint improvement requires uncertainty")
    std = quantity.std[:, 0]
    covariance = quantity.covariance
    if covariance is None:
        covariance = np.diag(std * std)
    covariance = np.asarray(covariance, dtype=np.float64)
    if covariance.shape != (len(mean), len(mean)):
        raise ValidationError("joint covariance must have shape (n, n)")
    return mean, covariance


def _normal_draws(prediction, rng: np.random.Generator, n_draws: int) -> np.ndarray:
    mean, covariance = _normal_draws_inputs(prediction)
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


@register("acquisition.BatchExpectedImprovement")
class BatchExpectedImprovement(AcquisitionFunction):
    """Monte Carlo qEI with candidate-joint covariance and greedy set utility."""

    accepts = ("objective",)
    requires_uncertainty = True
    _compares_with_objectives = True

    @_refuse_direction(1)
    def __init__(self, n_draws: int = 4096):
        self.n_draws = _positive_int("n_draws", n_draws)

    def evaluate(
        self,
        candidates_x,
        prediction,
        archive,
        rng: np.random.Generator | None = None,
        *,
        prepared=None,
        direction: np.ndarray | None = None,
    ):
        """Return greedy qEI marginal scores from joint normal draws."""
        if prediction is None:
            raise ValidationError("qEI requires a prediction")
        prediction = _scoring_view(self, prediction, direction)
        with _reading(self, prediction):
            _require_comparable(self, prediction)
            sign = float(
                np.asarray(direction_to_minimize_sign(self.direction)).reshape(-1)[0]
            )
            known = _incumbent_objectives(self, archive)
            if known is None:
                mean, covariance = _normal_draws_inputs(prediction)
                if _finite_prediction_rows(prediction).all():
                    _operator_rng(self, rng).multivariate_normal(
                        mean[:, 0], covariance, size=self.n_draws
                    )
                return AcquisitionResult(scores=_scores_without_reference(prediction))
            draws = _normal_draws(prediction, _operator_rng(self, rng), self.n_draws)
            best = float(np.min(known[:, 0] * sign))
            order, marginal = _qei_order(draws * sign, best)
            scores = np.full(len(order), -np.inf, dtype=np.float64)
            scores[order] = np.arange(len(order), 0, -1, dtype=np.float64)
            return AcquisitionResult(
                scores=scores,
                artifacts={"joint": True, "order": order, "qei": marginal},
            )


_publish_public_module("saealib.acquisition", [BatchExpectedImprovement])
