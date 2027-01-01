"""Row selectors for the rows one surrogate model learns from."""

from __future__ import annotations

from typing import Any

import numpy as np

from saealib._argument_checks import _non_negative_int
from saealib.component.base import Component
from saealib.exceptions import ValidationError
from saealib.registry import register
from saealib.surrogate._learning import _nearest, _role
from saealib.surrogate.training_set import Data


class RowSelector(Component):
    """Choose the source collection and the rows used to learn one model.

    ``select(data)`` returns unique row numbers into ``data.x``.
    """

    needs_candidates = False
    selects_all = False

    def source(self, data: Data) -> Any:
        """Return the source collection; the archive is the default."""
        return data.archive

    def select(self, data: Data) -> np.ndarray:
        """Return row numbers into ``data.x``."""
        raise NotImplementedError


_role(RowSelector, "row_selector", ("source", "source rows"), ("select", "row numbers"))


@register("surrogate.rows.AllRows")
class AllRows(RowSelector):
    """Use every row of the selected collection."""

    selects_all = True

    def select(self, data: Data) -> np.ndarray:
        """Return every row number of ``data.x``."""
        return np.arange(len(data.x), dtype=np.intp)


@register("surrogate.rows.PopulationRows")
class PopulationRows(AllRows):
    """Use the population instead of the archive as the source collection."""

    def source(self, data: Data) -> Any:
        """Return the population, refusing when there is none."""
        population = data.population
        if population is None:
            raise ValidationError("PopulationRows needs a population")
        return population


@register("surrogate.rows.Nearest")
class Nearest(RowSelector):
    """Use the ``k`` rows nearest to the candidates or the population."""

    def __init__(self, k: int = 50, around: str | None = None) -> None:
        self.k = _non_negative_int("k", k)
        if around not in (None, "candidate", "population"):
            raise ValidationError(
                f"around must be None, 'candidate', or 'population', got {around!r}"
            )
        self.around = around

    @property
    def needs_candidates(self) -> bool:
        """Whether candidates are the centres of the neighbourhoods."""
        return self.around != "population"

    def select(self, data: Data) -> np.ndarray:
        """Return the nearest row numbers around the selected centres."""
        if self.around == "population":
            points = data.population_x
            if points is None:
                raise ValidationError("Nearest needs the population")
        else:
            points = data.candidates
            if points is None:
                raise ValidationError("Nearest needs candidates")
        return _nearest(data.distances(points), self.k)


__all__ = [
    "AllRows",
    "Nearest",
    "PopulationRows",
    "RowSelector",
]
