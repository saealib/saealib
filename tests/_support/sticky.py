"""Test observations and failure scripts kept outside component state.

Containers record observations, failure scripts, and counters that tests read
after a failed call.  Their contents live in module-level stores, while the
object held by a component carries only an immutable token, so a state rollback
leaves the recorded observations intact.
"""

from __future__ import annotations

import copy
import itertools
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any, SupportsIndex

_NEXT_TOKEN = itertools.count(1)
_LISTS: dict[int, list[Any]] = {}
_DICTS: dict[int, dict[Any, Any]] = {}
_SETS: dict[int, set[Any]] = {}


def _sequence(other: Any) -> Any:
    if isinstance(other, StickyList):
        return other._data
    return other


def _mapping(other: Any) -> Any:
    if isinstance(other, StickyDict):
        return other._data
    return other


def _set_value(other: Any) -> Any:
    if isinstance(other, StickySet):
        return other._data
    return other


class StickyList(list[Any]):
    __slots__ = ("__weakref__", "_token")

    def __init__(self, iterable: Iterable[Any] = ()) -> None:
        self._token = next(_NEXT_TOKEN)
        _LISTS[self._token] = list(iterable)
        weakref.finalize(self, _LISTS.pop, self._token, None)

    @property
    def _data(self) -> list[Any]:
        return _LISTS[self._token]

    def __getitem__(self, index: Any) -> Any:
        return self._data[index]

    def __setitem__(self, index: Any, value: Any) -> None:
        self._data[index] = value

    def __delitem__(self, index: Any) -> None:
        del self._data[index]

    def __iter__(self) -> Iterator[Any]:
        return iter(self._data)

    def __reversed__(self) -> Iterator[Any]:
        return reversed(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, item: object) -> bool:
        return item in self._data

    def __bool__(self) -> bool:
        return bool(self._data)

    def __eq__(self, other: object) -> bool:
        return self._data == _sequence(other)

    def __ne__(self, other: object) -> bool:
        return not self == other

    def __repr__(self) -> str:
        return repr(self._data)

    def __str__(self) -> str:
        return str(self._data)

    def __add__(self, other: Any) -> list[Any]:
        return self._data + list(other)

    def __radd__(self, other: Any) -> list[Any]:
        return list(other) + self._data

    def __iadd__(self, other: Iterable[Any]) -> StickyList:
        self._data.extend(other)
        return self

    def __mul__(self, value: SupportsIndex, /) -> list[Any]:
        return self._data * value

    def __array__(self, dtype: Any = None, copy: Any = None) -> Any:
        import numpy as np

        array = np.asarray(self._data, dtype=dtype)
        return array.copy() if copy else array

    def append(self, item: Any) -> None:
        self._data.append(item)

    def extend(self, items: Iterable[Any]) -> None:
        self._data.extend(items)

    def insert(self, index: SupportsIndex, item: Any, /) -> None:
        self._data.insert(index, item)

    def pop(self, index: SupportsIndex = -1, /) -> Any:
        return self._data.pop(index)

    def remove(self, item: Any) -> None:
        self._data.remove(item)

    def clear(self) -> None:
        self._data.clear()

    def index(self, item: Any, *args: Any) -> int:
        return self._data.index(item, *args)

    def count(self, item: Any) -> int:
        return self._data.count(item)

    def reverse(self) -> None:
        self._data.reverse()

    def sort(self, *args: Any, **kwargs: Any) -> None:
        self._data.sort(*args, **kwargs)

    def copy(self) -> list[Any]:
        return list(self._data)

    def __copy__(self) -> StickyList:
        return type(self)(list(self._data))

    def __deepcopy__(self, memo: dict[int, Any]) -> StickyList:
        copied = type(self)()
        memo[id(self)] = copied
        _LISTS[copied._token].extend(copy.deepcopy(item, memo) for item in self._data)
        return copied


class StickyDict(dict[Any, Any]):
    __slots__ = ("__weakref__", "_token")

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._token = next(_NEXT_TOKEN)
        _DICTS[self._token] = dict(*args, **kwargs)
        weakref.finalize(self, _DICTS.pop, self._token, None)

    @property
    def _data(self) -> dict[Any, Any]:
        return _DICTS[self._token]

    def __getitem__(self, key: Any) -> Any:
        return self._data[key]

    def __setitem__(self, key: Any, value: Any) -> None:
        self._data[key] = value

    def __delitem__(self, key: Any) -> None:
        del self._data[key]

    def __iter__(self) -> Iterator[Any]:
        return iter(self._data)

    def __reversed__(self) -> Iterator[Any]:
        return reversed(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def __bool__(self) -> bool:
        return bool(self._data)

    def __eq__(self, other: object) -> bool:
        return self._data == _mapping(other)

    def __ne__(self, other: object) -> bool:
        return not self == other

    def __repr__(self) -> str:
        return repr(self._data)

    def __str__(self) -> str:
        return str(self._data)

    def get(self, key: Any, default: Any = None) -> Any:
        return self._data.get(key, default)

    def setdefault(self, key: Any, default: Any = None) -> Any:
        return self._data.setdefault(key, default)

    def pop(self, key: Any, *args: Any) -> Any:
        return self._data.pop(key, *args)

    def popitem(self) -> tuple[Any, Any]:
        return self._data.popitem()

    def clear(self) -> None:
        self._data.clear()

    def update(self, *args: Any, **kwargs: Any) -> None:
        self._data.update(*args, **kwargs)

    def keys(self) -> Any:
        return self._data.keys()

    def values(self) -> Any:
        return self._data.values()

    def items(self) -> Any:
        return self._data.items()

    def copy(self) -> dict[Any, Any]:
        return dict(self._data)

    def __or__(self, other: Mapping[Any, Any]) -> dict[Any, Any]:
        return self._data | dict(other)

    def __ior__(self, value: Any, /) -> StickyDict:
        self._data.update(value)
        return self

    def __copy__(self) -> StickyDict:
        return type(self)(self._data)

    def __deepcopy__(self, memo: dict[int, Any]) -> StickyDict:
        copied = type(self)()
        memo[id(self)] = copied
        _DICTS[copied._token].update(
            {
                copy.deepcopy(key, memo): copy.deepcopy(value, memo)
                for key, value in self._data.items()
            }
        )
        return copied


class StickySet(set[Any]):
    __slots__ = ("_token",)

    def __init__(self, iterable: Iterable[Any] = ()) -> None:
        self._token = next(_NEXT_TOKEN)
        _SETS[self._token] = set(iterable)
        weakref.finalize(self, _SETS.pop, self._token, None)

    @property
    def _data(self) -> set[Any]:
        return _SETS[self._token]

    def __iter__(self) -> Iterator[Any]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, item: object) -> bool:
        return item in self._data

    def __bool__(self) -> bool:
        return bool(self._data)

    def __eq__(self, other: object) -> bool:
        return self._data == _set_value(other)

    def __ne__(self, other: object) -> bool:
        return not self == other

    def __repr__(self) -> str:
        return repr(self._data)

    def add(self, item: Any) -> None:
        self._data.add(item)

    def discard(self, item: Any) -> None:
        self._data.discard(item)

    def remove(self, item: Any) -> None:
        self._data.remove(item)

    def clear(self) -> None:
        self._data.clear()

    def update(self, *others: Iterable[Any]) -> None:
        self._data.update(*others)

    def pop(self) -> Any:
        return self._data.pop()

    def copy(self) -> set[Any]:
        return set(self._data)

    def __ior__(self, value: Any, /) -> StickySet:
        self._data.update(value)
        return self

    def __isub__(self, value: Any, /) -> StickySet:
        self._data.difference_update(value)
        return self

    def __copy__(self) -> StickySet:
        return type(self)(self._data)

    def __deepcopy__(self, memo: dict[int, Any]) -> StickySet:
        copied = type(self)()
        memo[id(self)] = copied
        _SETS[copied._token].update(copy.deepcopy(item, memo) for item in self._data)
        return copied


class StickyDefaultDict(StickyDict):
    """Sticky mapping that creates a value with a factory for missing keys."""

    __slots__ = ("_factory",)

    def __init__(self, factory: Callable[[], Any], *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._factory = factory

    def __getitem__(self, key: Any) -> Any:
        if key not in self._data:
            return self.__missing__(key)
        return self._data[key]

    def __missing__(self, key: Any) -> Any:
        value = self._factory()
        self._data[key] = value
        return value

    def __copy__(self) -> StickyDefaultDict:
        return type(self)(self._factory, self._data)

    def __deepcopy__(self, memo: dict[int, Any]) -> StickyDefaultDict:
        copied = type(self)(copy.deepcopy(self._factory, memo))
        memo[id(self)] = copied
        _DICTS[copied._token].update(
            {
                copy.deepcopy(key, memo): copy.deepcopy(value, memo)
                for key, value in self._data.items()
            }
        )
        return copied
