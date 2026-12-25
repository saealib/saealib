"""A read-only archive whose ``x`` or ``f`` is replaced for one call."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any

import numpy as np

_SHARED = frozenset(
    {"schema", "attrs", "candidate_ids", "structure_version", "value_version"}
)


class _ReplacedColumns:
    """The rows of an archive with some columns replaced.

    Every way to read a replaced column returns the replaced values. What would
    hand out the original ones, such as ``genomes``, is refused. A replaced column
    may be given as a function, which runs when the column is first read.
    """

    def __init__(
        self,
        rows: Any,
        columns: Mapping[str, np.ndarray | Callable[[], np.ndarray]],
        *,
        encoded: bool = False,
    ) -> None:
        self._rows = rows
        self._replaced = dict(columns)
        self._encoded = encoded or getattr(rows, "_encoded", False)

    def _column(self, name: str) -> np.ndarray:
        value = self._replaced[name]
        if callable(value):
            value = value()
        value = np.asarray(value).view()
        value.setflags(write=False)
        self._replaced[name] = value
        return value

    def __len__(self) -> int:
        return len(self._rows)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name in ("_rows", "_replaced", "_encoded"):
            raise AttributeError(name)
        if name in self._replaced:
            return self._column(name)
        if name in _SHARED or name in self._rows.schema:
            return getattr(self._rows, name)
        raise AttributeError(
            f"the archive an acquisition function is given has no {name!r}: its "
            + (
                "variables are encoded. Read archive.x, which holds the encoded rows."
                if self._encoded
                else "variables or objectives are transformed. Read the columns, such "
                "as archive.x and archive.f, or keep the units of the problem with "
                "with_transform(x=None, f=None)."
            )
        )

    @property
    def columns(self) -> Mapping[str, np.ndarray]:
        """Return the columns, replaced where the archive lists them."""
        return MappingProxyType(
            {
                name: self._column(name) if name in self._replaced else values
                for name, values in self._rows.columns.items()
            }
        )

    def get_array(self, key: str) -> np.ndarray:
        """Return one column."""
        if key in self._replaced:
            return self._column(key)
        return self._rows.get_array(key)

    def get(self, key: str, default: Any = None) -> Any:
        """Return one column, or ``default``."""
        if key in self._replaced:
            return self._column(key)
        return self._rows.get(key, default)

    def get_knn(self, x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the ``k`` rows nearest to ``x`` and their distances."""
        return _nearest_rows(self.x, x, k)


def _nearest_rows(
    rows: np.ndarray, point: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the ``k`` nearest rows, equal distances in row order."""
    k = min(int(k), len(rows))
    if k < 1:
        return np.empty(0, dtype=np.intp), np.empty(0)
    difference = rows - np.asarray(point, dtype=float).reshape(1, -1)
    squared = np.einsum("ij,ij->i", difference, difference)
    near = np.flatnonzero(squared <= np.partition(squared, k - 1)[k - 1])
    near = near[np.argsort(squared[near], kind="stable")][:k]
    return near, np.sqrt(squared[near])
