"""Importance of each objective in the acquisition functions that take weights."""

from __future__ import annotations

from typing import Any

import numpy as np

from saealib._weights import _validate_weights
from saealib.exceptions import ValidationError
from saealib.surrogate._prediction_meaning import _channel_read
from saealib.surrogate.prediction import (
    _OBJECTIVE_TARGET,
    _SCORE_TARGET,
    SurrogatePrediction,
    _channel_kind,
)


def _weights_for(
    acquisition: Any, prediction: SurrogatePrediction, values: np.ndarray
) -> tuple[np.ndarray, Any] | None:
    """Return the weights that count and the columns of ``values`` they belong to.

    A column of weight 0 is left out, so that a value missing there cannot reach
    the sum. The columns of a score are not objectives, so weights do not apply
    to them.
    """
    weights = _validate_weights(acquisition, acquisition.weights)
    channel = prediction.channels.get(_channel_read(acquisition))
    kind = _OBJECTIVE_TARGET if channel is None else _channel_kind(channel)
    if weights is None or kind == _SCORE_TARGET:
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
    if direction is None:
        direction = np.full(m.shape[1], -1.0)
    weighted = _weights_for(acquisition, prediction, m)
    if weighted is None:
        return m @ np.asarray(direction)
    weights, columns = weighted
    return (m[:, columns] * weights) @ np.asarray(direction)[columns]
