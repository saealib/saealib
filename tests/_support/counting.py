"""Containers that count elements read from them in tests."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any


class _CountingCopies:
    """Share the counting copy methods of the list and set containers."""

    _copy_type: type[Any]
    reads: int

    def __copy__(self) -> Any:
        return self.copy()

    def copy(self) -> Any:
        kind = self._copy_type
        self.reads += kind.__len__(self)
        return kind(kind.__iter__(self))


class CountingList(_CountingCopies, list[Any]):
    """A list that counts elements read by iteration, index, slice, or copy."""

    _copy_type = list

    def __init__(self, iterable: Any = ()) -> None:
        super().__init__(iterable)
        self.reads = 0

    def __iter__(self) -> Iterator[Any]:
        for item in list.__iter__(self):
            self.reads += 1
            yield item

    def __getitem__(self, key: Any) -> Any:
        result = list.__getitem__(self, key)
        self.reads += len(result) if isinstance(key, slice) else 1
        return result


class CountingSet(_CountingCopies, set[Any]):
    """A set that counts elements read by iteration or copy."""

    _copy_type = set

    def __init__(self, iterable: Any = ()) -> None:
        super().__init__(iterable)
        self.reads = 0

    def __iter__(self) -> Iterator[Any]:
        for item in set.__iter__(self):
            self.reads += 1
            yield item
