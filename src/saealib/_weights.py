"""Importance of each objective, for every component that takes weights."""

from __future__ import annotations

from typing import Any

import numpy as np

from saealib.exceptions import ValidationError


def _validate_weights(component: Any, weights: Any) -> np.ndarray | None:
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
            f"{type(component).__name__}.weights must hold one finite, non-negative "
            f"importance per objective, at least one of them positive; "
            f"got {weights!r}. "
            "Whether an objective is minimized or maximized is the direction of the "
            "Problem."
        )
    return values
