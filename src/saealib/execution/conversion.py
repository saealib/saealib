"""Conversion of component arguments into driven components.

One conversion rule serves every entry point that accepts a value: an object
of an old-style class is copied, its attributes and built-in list, tuple, and
dict values are converted, and the copy's ``_for_driver`` is called.  A
component that is already a driven component keeps its identity unless one of
its attributes holds an old-style value, in which case a shallow copy carries
the converted attributes.  A public comparator becomes the comparison
component the owning optimization prepares for its problem, which is also the
preparation construction applies to an explicit comparator argument.  Shared
objects convert once to one result, and cycles in built-in containers point to
the converted containers.  Provenance records naming converted children are
remapped to the converted objects.
"""

from __future__ import annotations

from copy import copy
from typing import Any

from saealib.component.tree import _is_component


def _convert_components(value: Any, *, problem: Any = None) -> Any:
    """Return ``value`` with component arguments converted.

    Parameters
    ----------
    value : object
        Old-style component object, driven component, public comparator,
        container, or plain value.
    problem : Problem or None, optional
        Problem of the optimization that owns the place the value enters.
        Required to prepare a public comparator for that problem.

    Returns
    -------
    object
        The driven component for an old-style object or public comparator, a
        converted copy for a driven component holding old-style values, a
        converted container of the same built-in type, or the unchanged
        original value.
    """
    memo: dict[int, Any] = {}
    result, changed = _convert(value, memo, set(), problem, allow_comparator=True)
    return result if changed else value


def _is_comparator(value: Any) -> bool:
    from saealib.comparators.comparators import Comparator

    return isinstance(value, Comparator)


def _convert_comparator(value: Any, problem: Any) -> tuple[Any, bool]:
    if problem is None:
        return value, False
    from saealib.comparators._component import _comparator_component

    return _comparator_component(value, problem), True


def _convert(
    value: Any,
    memo: dict[int, Any],
    active: set[int],
    problem: Any,
    *,
    allow_comparator: bool,
) -> tuple[Any, bool]:
    if _is_component(value):
        return _convert_component(value, memo, active, problem)
    converter = getattr(value, "_for_driver", None)
    if callable(converter):
        return _convert_old_style(value, converter, memo, active, problem)
    if allow_comparator and _is_comparator(value):
        return _convert_comparator(value, problem)
    value_type = type(value)
    if value_type is dict:
        return _convert_dict(value, memo, active, problem, allow_comparator)
    if value_type is list:
        return _convert_list(value, memo, active, problem, allow_comparator)
    if value_type is tuple:
        return _convert_tuple(value, memo, active, problem, allow_comparator)
    return value, False


def _memo_result(value: Any, memo: dict[int, Any]) -> tuple[Any, bool] | None:
    identity = id(value)
    if identity not in memo:
        return None
    result = memo[identity]
    return result, result is not value


def _convert_component(
    value: Any, memo: dict[int, Any], active: set[int], problem: Any
) -> tuple[Any, bool]:
    identity = id(value)
    if identity in active:
        return value, False
    cached = _memo_result(value, memo)
    if cached is not None:
        return cached
    active.add(identity)
    try:
        records = tuple(getattr(value, "_default_component_provenance", ()))
        attributes = getattr(value, "__dict__", None)
        updates: list[tuple[str, Any]] = []
        changed = False
        if isinstance(attributes, dict):
            for name, attribute in list(attributes.items()):
                converted, attribute_changed = _convert(
                    attribute, memo, active, problem, allow_comparator=False
                )
                if attribute_changed:
                    updates.append((name, converted))
                    changed = True
        if changed:
            copied = copy(value)
            for name, converted in updates:
                object.__setattr__(copied, name, converted)
            mapped = _remap_records(records, memo)
            if mapped != records:
                object.__setattr__(copied, "_default_component_provenance", mapped)
            result = copied
        else:
            result = value
    finally:
        active.discard(identity)
    memo[identity] = result
    return result, changed


def _convert_old_style(
    value: Any,
    converter: Any,
    memo: dict[int, Any],
    active: set[int],
    problem: Any,
) -> tuple[Any, bool]:
    identity = id(value)
    if identity in active:
        return value, False
    cached = _memo_result(value, memo)
    if cached is not None:
        return cached
    records = tuple(getattr(value, "_default_component_provenance", ()))
    copied = copy(value)
    memo[identity] = copied
    active.add(identity)
    try:
        attributes = getattr(value, "__dict__", None)
        if isinstance(attributes, dict):
            for name, attribute in list(attributes.items()):
                converted, attribute_changed = _convert(
                    attribute, memo, active, problem, allow_comparator=False
                )
                if attribute_changed:
                    object.__setattr__(copied, name, converted)
        result = copied._for_driver()
    finally:
        active.discard(identity)
    memo[identity] = result
    if records:
        mapped = _remap_records(records, memo)
        _merge_records(result, mapped)
    return result, True


def _needs_conversion(value: Any, seen: set[int]) -> bool:
    identity = id(value)
    if identity in seen:
        return False
    if _is_component(value):
        seen.add(identity)
        attributes = getattr(value, "__dict__", None)
        if not isinstance(attributes, dict):
            return False
        return any(
            _needs_conversion(attribute, seen) for attribute in attributes.values()
        )
    if callable(getattr(value, "_for_driver", None)):
        return True
    if _is_comparator(value):
        return True
    value_type = type(value)
    if value_type is dict:
        seen.add(identity)
        return any(_needs_conversion(item, seen) for item in value.values())
    if value_type is list or value_type is tuple:
        seen.add(identity)
        return any(_needs_conversion(item, seen) for item in value)
    return False


def _convert_dict(
    value: dict[Any, Any],
    memo: dict[int, Any],
    active: set[int],
    problem: Any,
    allow_comparator: bool,
) -> tuple[Any, bool]:
    identity = id(value)
    if identity in active:
        return memo[identity], False
    cached = _memo_result(value, memo)
    if cached is not None:
        return cached
    if not _needs_conversion(value, set()):
        memo[identity] = value
        return value, False
    converted: dict[Any, Any] = {}
    memo[identity] = converted
    active.add(identity)
    try:
        changed = False
        for key, item in value.items():
            replacement, item_changed = _convert(
                item, memo, active, problem, allow_comparator=allow_comparator
            )
            converted[key] = replacement
            changed = changed or item_changed
    finally:
        active.discard(identity)
    if not changed:
        memo[identity] = value
        return value, False
    return converted, True


def _convert_list(
    value: list[Any],
    memo: dict[int, Any],
    active: set[int],
    problem: Any,
    allow_comparator: bool,
) -> tuple[Any, bool]:
    identity = id(value)
    if identity in active:
        return memo[identity], False
    cached = _memo_result(value, memo)
    if cached is not None:
        return cached
    converted: list[Any] = []
    memo[identity] = converted
    active.add(identity)
    try:
        changed = False
        for item in value:
            replacement, item_changed = _convert(
                item, memo, active, problem, allow_comparator=allow_comparator
            )
            converted.append(replacement)
            changed = changed or item_changed
    finally:
        active.discard(identity)
    if not changed:
        memo[identity] = value
        return value, False
    return converted, True


def _convert_tuple(
    value: tuple[Any, ...],
    memo: dict[int, Any],
    active: set[int],
    problem: Any,
    allow_comparator: bool,
) -> tuple[Any, bool]:
    identity = id(value)
    if identity in active:
        return value, False
    cached = _memo_result(value, memo)
    if cached is not None:
        return cached
    active.add(identity)
    try:
        items: list[Any] = []
        changed = False
        for item in value:
            replacement, item_changed = _convert(
                item, memo, active, problem, allow_comparator=allow_comparator
            )
            items.append(replacement)
            changed = changed or item_changed
    finally:
        active.discard(identity)
    result = tuple(items) if changed else value
    memo[identity] = result
    return result, changed


def _remap_records(records: tuple[Any, ...], remap: dict[int, Any]) -> tuple[Any, ...]:
    mapped: list[Any] = []
    for record in records:
        if len(record) == 4 and isinstance(record[3], int) and record[3] in remap:
            record = (
                record[0],
                record[1],
                record[2],
                id(remap[record[3]]),
            )
        mapped.append(record)
    return tuple(mapped)


def _merge_records(component: Any, records: tuple[Any, ...]) -> None:
    if not records:
        return
    existing = tuple(getattr(component, "_default_component_provenance", ()))
    merged = list(existing)
    for record in records:
        if record not in merged:
            merged.append(record)
    if merged:
        object.__setattr__(component, "_default_component_provenance", tuple(merged))
