"""Steps that change the values a component is given, right before it reads them."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable

import numpy as np

__all__ = [
    "BoundsScaling",
    "LogTransform",
    "RangeScaling",
    "Scaling",
    "StandardScaling",
    "Transform",
]


class _Step(ABC):
    """One step of a transform; ``columns`` selects the columns it changes."""

    columns: tuple[int, ...] | None = None

    def __init__(self, columns: Iterable[int] | None = None) -> None:
        self.columns = None if columns is None else tuple(columns)

    def __repr__(self) -> str:
        shown = "" if self.columns is None else f"columns={self.columns}"
        return f"{type(self).__name__}({shown})"


class Transform(_Step):
    """Base of a step that applies one strictly monotone function to each value.

    Usable for variables only: a mean and a standard deviation cannot be
    transformed back through a general function.

    Parameters
    ----------
    columns : iterable of int or None, optional
        Columns the step changes; every column when omitted.
    """

    @abstractmethod
    def apply(self, values: np.ndarray) -> np.ndarray:
        """Return the transformed ``values``, shape ``(n, columns)``."""


class Scaling(_Step):
    """Base of a step that subtracts a shift and divides by a width.

    Parameters
    ----------
    columns : iterable of int or None, optional
        Columns the step changes; every column when omitted.
    """

    @abstractmethod
    def fit(
        self, values: np.ndarray, bounds: tuple[np.ndarray, np.ndarray] | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the shift and the width of each column.

        Parameters
        ----------
        values : np.ndarray
            Rows to measure, as the earlier steps left them. shape: (n, columns)
        bounds : tuple of np.ndarray or None
            Lower and upper bounds, as the earlier steps left them. ``None`` for
            objectives and for encoded variables.

        Returns
        -------
        tuple of np.ndarray
            ``(shift, width)``. A width of 0 leaves the column undivided.
        """


class BoundsScaling(Scaling):
    """Scale variables so that their bounds become 0 and 1.

    A column without two finite bounds is left as it is.
    """

    def fit(
        self, values: np.ndarray, bounds: tuple[np.ndarray, np.ndarray] | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the lower bounds and the distances to the upper bounds."""
        assert bounds is not None
        lower, upper = bounds
        finite = np.isfinite(lower) & np.isfinite(upper)
        shift = np.where(finite, lower, 0.0)
        return shift, np.where(finite, np.where(finite, upper, 1.0) - shift, 1.0)


class RangeScaling(Scaling):
    """Scale so that the smallest and the largest measured value become 0 and 1."""

    def fit(
        self, values: np.ndarray, bounds: tuple[np.ndarray, np.ndarray] | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the minimum and the range of each column."""
        return values.min(axis=0), np.ptp(values, axis=0)


class StandardScaling(Scaling):
    """Scale to mean 0 and standard deviation 1 over the measured values."""

    def fit(
        self, values: np.ndarray, bounds: tuple[np.ndarray, np.ndarray] | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the mean and the standard deviation of each column."""
        return values.mean(axis=0), values.std(axis=0)


class LogTransform(Transform):
    """Take the base-10 logarithm, so that one unit is a factor of ten."""

    def apply(self, values: np.ndarray) -> np.ndarray:
        """Return the base-10 logarithm of ``values``."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log10(values)
