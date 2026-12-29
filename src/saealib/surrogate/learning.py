"""Prediction targets, row selectors, fit scopes, and their array helpers."""

from __future__ import annotations

from typing import Any, cast

import numpy as np

from saealib._argument_checks import _non_negative_int
from saealib.component.base import Component
from saealib.component.roles import ParameterSpec, Role, RoleMethod, register_role
from saealib.exceptions import ValidationError
from saealib.registry import register

_MISSING_DATA = "data has no {name!r}; available: {available}"


def _readonly(array: Any) -> np.ndarray | None:
    """Return a read-only view that cannot become writable again."""
    if array is None:
        return None
    value = np.asarray(array)
    try:
        return np.asarray(memoryview(cast(Any, value)).toreadonly())
    except (TypeError, ValueError):
        copied = np.array(value, copy=True)
        copied.setflags(write=False)
        return copied


class Data:
    """Read-only attribute container for the prediction roles.

    Missing attributes report the available names; arrays are read-only.
    """

    def __init__(self, **values: Any) -> None:
        for name, value in values.items():
            self.__dict__[name] = (
                _readonly(value) if isinstance(value, np.ndarray) else value
            )

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("data is read-only")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("data is read-only")

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        available = ", ".join(sorted(self.__dict__))
        raise AttributeError(_MISSING_DATA.format(name=name, available=available))


def _distances(rows: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Return the Euclidean distances from every point to every row."""
    row_array = np.asarray(rows, dtype=float)
    point_array = np.atleast_2d(np.asarray(points, dtype=float))
    if row_array.ndim != 2 or point_array.ndim != 2:
        raise ValidationError("distances needs two-dimensional rows and points")
    if row_array.shape[1] != point_array.shape[1]:
        raise ValidationError(
            f"distances width differs: {row_array.shape}, {point_array.shape}"
        )
    if not len(point_array):
        return np.empty((0, len(row_array)), dtype=float)
    return np.sqrt(
        np.stack([np.sum((point - row_array) ** 2, axis=1) for point in point_array])
    )


def _nearest(distance_rows: np.ndarray, k: int) -> np.ndarray:
    """Return the row numbers nearest to one or more points."""
    matrix = np.asarray(distance_rows, dtype=float)
    if matrix.ndim != 2:
        raise ValidationError(
            f"distances must be two-dimensional, got shape {matrix.shape}"
        )
    count = _non_negative_int("k", k)
    near = [np.argsort(row, kind="stable")[:count] for row in matrix]
    if not near:
        return np.empty(0, dtype=np.intp)
    if len(near) == 1:
        return near[0].astype(np.intp, copy=False)
    return np.unique(np.concatenate(near)).astype(np.intp, copy=False)


def _split(usable: np.ndarray, together: bool) -> list[tuple[list[int], np.ndarray]]:
    """Group columns that can use the same rows."""
    mask = np.asarray(usable, dtype=bool)
    if mask.ndim != 2:
        raise ValidationError(f"usable must be two-dimensional, got {mask.shape}")
    columns = list(range(mask.shape[1]))
    if together:
        return [(columns, np.asarray(mask.all(axis=1), dtype=bool))]
    groups: dict[bytes, list[int]] = {}
    for column in columns:
        groups.setdefault(mask[:, column].tobytes(), []).append(column)
    return [(cols, mask[:, cols[0]]) for cols in groups.values()]


def _checked_groups(labels: Any, n: int) -> list[np.ndarray]:
    """Return the candidate row numbers of each group label."""
    group = np.asarray(labels, dtype=object)
    if group.shape != (n,):
        raise ValidationError(
            "groups() must return one group per candidate, shape "
            f"({n},); got shape {group.shape}"
        )
    found = [np.flatnonzero(group == key) for key in dict.fromkeys(group.tolist())]
    seen = np.concatenate(found) if found else np.empty(0, dtype=np.intp)
    if len(seen) != n or len(np.unique(seen)) != n:
        raise ValidationError(
            "groups() must return labels that place every candidate in exactly "
            f"one group, without NaN; got labels {labels!r}"
        )
    return found


def _checked_rows(rows: Any, n: int) -> np.ndarray:
    """Return unique row numbers in ``[0, n)`` as an integer array."""
    picked = np.asarray(rows)
    bad = f"select() must return unique row numbers in [0, {n}); got {rows!r}"
    if picked.ndim != 1:
        raise ValidationError(bad)
    if len(picked) and (
        not np.issubdtype(picked.dtype, np.integer)
        or picked.min() < 0
        or picked.max() >= n
        or len(set(picked.tolist())) != len(picked)
    ):
        raise ValidationError(bad)
    return picked.astype(np.intp, copy=True)


def _role(base: type[Component], name: str, *methods: tuple[str, str]) -> None:
    register_role(
        base,
        Role(
            name,
            tuple(
                RoleMethod(method, (ParameterSpec("data"),), returns)
                for method, returns in methods
            ),
        ),
    )


class PredictionTarget(Component):
    """A quantity predicted for every row of the selected collection."""

    direction: float | None = None
    levels: tuple[Any, ...] | None = None
    accuracy_target = False

    def values(self, data: Data) -> np.ndarray:
        """Return one value for every row of ``data.rows``."""
        raise NotImplementedError


_role(PredictionTarget, "prediction_target", ("values", "one value per row"))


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


class FitScope(Component):
    """Split candidates into the groups that share one fitted model.

    ``groups(data)`` returns one group label per candidate.
    """

    one_fit = False

    def groups(self, data: Data) -> np.ndarray:
        """Return one group label per candidate."""
        raise NotImplementedError


_role(FitScope, "fit_scope", ("groups", "one group per candidate"))


def _candidate_count(data: Data) -> int:
    candidates = data.candidates
    if candidates is None:
        raise ValidationError("groups() needs candidates")
    return len(candidates)


@register()
class F(PredictionTarget):
    """The ``i``-th objective column of the selected rows."""

    accuracy_target = True

    def __init__(self, i: int = 0) -> None:
        self.i = _non_negative_int("i", i)

    @property
    def direction(self) -> float:  # ty: ignore[incompatible-property-override]
        """Return the direction of objective ``i``."""
        return float(self.problem.direction[self.i])

    def values(self, data: Data) -> np.ndarray:
        """Return objective column ``i``, one value per selected row."""
        return np.asarray(data.rows.get_array("f"), dtype=float)[:, self.i]


@register()
class G(PredictionTarget):
    """The ``i``-th constraint column of the selected rows."""

    def __init__(self, i: int = 0) -> None:
        self.i = _non_negative_int("i", i)

    def values(self, data: Data) -> np.ndarray:
        """Return constraint column ``i``, one value per selected row."""
        return np.asarray(data.rows.get_array("g"), dtype=float)[:, self.i]


@register()
class AllRows(RowSelector):
    """Use every row of the selected collection."""

    selects_all = True

    def select(self, data: Data) -> np.ndarray:
        """Return every row number of ``data.x``."""
        return np.arange(len(data.x), dtype=np.intp)


@register()
class PopulationRows(AllRows):
    """Use the population instead of the archive as the source collection."""

    def source(self, data: Data) -> Any:
        """Return the population, refusing when there is none."""
        population = data.population
        if population is None:
            raise ValidationError("PopulationRows needs a population")
        return population


@register()
class NearestRows(RowSelector):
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
                raise ValidationError("NearestRows needs the population")
        else:
            points = data.candidates
            if points is None:
                raise ValidationError("NearestRows needs candidates")
        return _nearest(data.distances(points), self.k)


@register()
class Shared(FitScope):
    """Learn one model for all candidates together."""

    one_fit = True

    def groups(self, data: Data) -> np.ndarray:
        """Return one group holding every candidate."""
        return np.zeros(_candidate_count(data), dtype=np.intp)


@register()
class PerCandidate(FitScope):
    """Learn one model for each candidate."""

    def groups(self, data: Data) -> np.ndarray:
        """Return one distinct group for each candidate."""
        return np.arange(_candidate_count(data), dtype=np.intp)
