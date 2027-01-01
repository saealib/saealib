"""Private array and role helpers for surrogate learning descriptors."""

from __future__ import annotations

from typing import Any

import numpy as np

from saealib._argument_checks import _non_negative_int
from saealib.component.base import Component
from saealib.component.roles import ParameterSpec, Role, RoleMethod, register_role
from saealib.exceptions import ValidationError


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
