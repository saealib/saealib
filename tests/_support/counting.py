"""Containers that count elements read from them in tests."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any


class CountingList(list[Any]):
    """A list that counts elements read by iteration, index, slice, or copy."""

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

    def __copy__(self) -> list[Any]:
        self.reads += len(self)
        return list(list.__iter__(self))

    def copy(self) -> list[Any]:
        self.reads += len(self)
        return list(list.__iter__(self))


class CountingSet(set[Any]):
    """A set that counts elements read by iteration or copy."""

    def __init__(self, iterable: Any = ()) -> None:
        super().__init__(iterable)
        self.reads = 0

    def __iter__(self) -> Iterator[Any]:
        for item in set.__iter__(self):
            self.reads += 1
            yield item

    def __copy__(self) -> set[Any]:
        self.reads += len(self)
        return set(set.__iter__(self))

    def copy(self) -> set[Any]:
        self.reads += len(self)
        return set(set.__iter__(self))
