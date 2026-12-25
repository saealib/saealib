"""Importance of each objective in the acquisition functions that take weights."""

from __future__ import annotations

from typing import Any

import numpy as np

from saealib.exceptions import ValidationError
from saealib.surrogate.prediction import (
    _SCORE_TARGET,
    SurrogatePrediction,
    _target_kind_of_prediction,
)


def _validate_weights(acquisition: Any, weights: Any) -> np.ndarray | None:
    """Return ``weights`` as an array, or refuse what is not an importance."""
    if weights is None:
        return None
    try:
        values = np.asarray(weights, dtype=float)
    except (TypeError, ValueError):
        values = np.empty(0)
    if (
        values.ndim != 1
        or not len(values)
        or not np.isfinite(values).all()
        or (values < 0).any()
        or not values.any()
    ):
        raise ValidationError(
            f"{type(acquisition).__name__}.weights must hold one finite, non-negative "
            f"importance per objective, at least one of them positive; "
            f"got {weights!r}. "
            "Whether an objective is minimized or maximized is the problem's "
            "direction, or the acquisition function's direction argument."
        )
    return values


def _weights_for(
    acquisition: Any, prediction: SurrogatePrediction, values: np.ndarray
) -> tuple[np.ndarray, Any] | None:
    """Return the weights that count and the columns of ``values`` they belong to.

    A column of weight 0 is left out, so that a value missing there cannot reach
    the sum. The columns of a score are not objectives, so weights do not apply
    to them.
    """
    weights = _validate_weights(acquisition, acquisition.weights)
    if weights is None or _target_kind_of_prediction(prediction) == _SCORE_TARGET:
        return None
    if len(weights) != values.shape[1]:
        raise ValidationError(
            f"{type(acquisition).__name__}.weights has {len(weights)} entries, but "
            f"the prediction has {values.shape[1]} columns"
        )
    columns = slice(None) if weights.all() else weights > 0
    return weights[columns], columns


def _directed_mean(acquisition: Any, prediction: SurrogatePrediction) -> np.ndarray:
    """Return the predicted mean summed by direction and weight."""
    m = prediction.value  # (n_samples, n_obj)
    direction = acquisition.direction
    weighted = _weights_for(acquisition, prediction, m)
    if weighted is None:
        # The first objective alone is the default without a direction.
        return m[:, 0] if direction is None else m @ np.asarray(direction)
    weights, columns = weighted
    if direction is None:
        return m[:, columns] @ weights
    return (m[:, columns] * weights) @ np.asarray(direction)[columns]
