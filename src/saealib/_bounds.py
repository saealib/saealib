"""Shared finite-bound projection helpers."""

from __future__ import annotations

from typing import Any

import numpy as np


def _clip_finite(values: np.ndarray, bounds: tuple[Any, ...] | None) -> np.ndarray:
    """Project ``values`` onto finite bounds, leaving unbounded axes unchanged."""
    if bounds is None:
        return values
    lb = np.asarray(bounds[0], dtype=float)
    ub = np.asarray(bounds[1], dtype=float)
    lower = np.where(np.isfinite(lb), lb, -np.inf)
    upper = np.where(np.isfinite(ub), ub, np.inf)
    return np.clip(values, lower, upper)
