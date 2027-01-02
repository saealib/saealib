"""Shared validation of training arrays for dependency-free surrogates."""

from __future__ import annotations

from typing import Any

import numpy as np

from saealib.exceptions import ValidationError


def _validated_train_x(train_x: Any) -> np.ndarray:
    try:
        array = np.asarray(train_x, dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValidationError(
            "train_x must be convertible to a finite 2-D array"
        ) from error
    if array.ndim != 2:
        raise ValidationError("train_x must be a 2-D array")
    if array.shape[0] == 0:
        raise ValidationError("train_x must contain at least one sample")
    if array.shape[1] == 0:
        raise ValidationError("train_x must have at least one feature")
    if not np.all(np.isfinite(array)):
        raise ValidationError("train_x must contain only finite values")
    return array


def _validated_train_y(train_y: Any, n_samples: int) -> np.ndarray:
    try:
        array = np.asarray(train_y, dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValidationError(
            "train_y must be convertible to a finite 1-D or 2-D array"
        ) from error
    if array.ndim not in (1, 2):
        raise ValidationError("train_y must be a 1-D or 2-D array")
    if not np.all(np.isfinite(array)):
        raise ValidationError("train_y must contain only finite values")
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.shape[1] == 0:
        raise ValidationError("train_y must have at least one objective")
    if array.shape[0] != n_samples:
        raise ValidationError(
            "train_x and train_y must contain the same number of samples"
        )
    return array


__all__ = ["_validated_train_x", "_validated_train_y"]
