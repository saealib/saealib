"""Shared declaration-reading helpers for preparation checks."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from inspect import getattr_static

from saealib._component_names import _component_name
from saealib.component.base import Component
from saealib.component.position import Attribute, Position
from saealib.crossover._crossover import Post as _CrossoverPost
from saealib.diagnostics import Diagnostic, Severity
from saealib.execution._optimization_parts import _carries_role, _OptimizationPart
from saealib.mutation._mutation import Post as _MutationPost
from saealib.surrogate.base import PostFitSurrogate

_MISSING = object()
_WRAPPER_TYPES = (_CrossoverPost, _MutationPost, PostFitSurrogate)


def _read_declaration(
    component: object, name: str
) -> tuple[object, BaseException | None]:
    try:
        getattr_static(component, name)
    except AttributeError:
        return _MISSING, None
    except Exception as error:
        return _MISSING, error
    try:
        return getattr(component, name), None
    except Exception as error:
        return _MISSING, error


def _declared_flag(component: object, name: str) -> tuple[bool | None, str | None]:
    value, error = _read_declaration(component, name)
    if error is not None:
        return None, f"{type(error).__name__}: {error}"
    if value is _MISSING:
        return None, None
    if isinstance(value, bool):
        return value, None
    return None, f"{name} is not a boolean, but {_component_name(value)}"


def _uncertainty_requirement(
    component: object, quantity: str, kind: str | None = None
) -> tuple[bool | None, str | None]:
    value, error = _read_declaration(component, "requires_uncertainty")
    if error is not None:
        return None, f"{type(error).__name__}: {error}"
    if value is _MISSING:
        return None, None
    if isinstance(value, bool):
        return value, None
    if isinstance(value, Mapping):
        held = value.get(quantity)
        if isinstance(held, bool):
            return held, None
        if isinstance(held, tuple):
            return (
                (quantity in held) or (kind is not None and kind in held),
                None,
            )
        if held is None:
            return False, None
        return None, (
            "requires_uncertainty mapping is not a quantity-to-boolean or tuple "
            f"mapping, but {value!r}"
        )
    if isinstance(value, tuple):
        if not value or any(not isinstance(name, str) for name in value):
            return None, (
                "requires_uncertainty is not a boolean, a tuple of target names, "
                f"or a mapping, but {_component_name(value)}"
            )
        return (quantity in value) or (kind is not None and kind in value), None
    return (
        None,
        "requires_uncertainty is not a boolean, a tuple of names, or a mapping, "
        f"but {_component_name(value)}",
    )


def _string_sequence(value: object, name: str) -> tuple[tuple[str, ...], str | None]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Iterable):
        return (), f"{name} is not a sequence of strings, but {_component_name(value)}"
    try:
        names = tuple(value)
    except Exception as error:
        return (), f"{type(error).__name__}: {error}"
    if any(not isinstance(item, str) for item in names):
        return (), f"{name} contains a non-string entry"
    return names, None


def _declaration(
    component: object,
    position: Position,
    name: str,
    requirement: str,
    *,
    mapping: bool = False,
    string_single: bool = False,
) -> tuple[tuple[str, ...], Diagnostic | None]:
    value, error = _read_declaration(component, name)
    if error is not None:
        reason: str | None = f"{type(error).__name__}: {error}"
    elif value is _MISSING:
        return (), None
    elif string_single and isinstance(value, str):
        return (value,), None
    elif mapping:
        if not isinstance(value, Mapping):
            reason = f"{name} is not a mapping, but {_component_name(value)}"
        else:
            try:
                keys = tuple(value)
            except Exception as read_error:
                reason = f"{type(read_error).__name__}: {read_error}"
            else:
                if all(isinstance(key, str) for key in keys):
                    return keys, None
                reason = f"{name} contains a non-string key"
    else:
        names, reason = _string_sequence(value, name)
        if reason is None:
            return names, None
    return (), _cannot_verify_requirement(
        component,
        position,
        requirement=requirement,
        declaration=name,
        unreadable=reason,
    )


def _declaration_positions(
    part: _OptimizationPart,
) -> Iterator[tuple[Position, Component]]:
    for position in part.positions:
        if position != part.root:
            parent = part.tree.parent_of(position)
            if parent is not None and isinstance(part.tree[parent], _WRAPPER_TYPES):
                last = position.parts[-1]
                if isinstance(last, Attribute) and last.name == "inner":
                    continue
        yield position, part.tree[position]


def _strategy_component(
    part: _OptimizationPart,
) -> tuple[Position, Component] | None:
    position = part.root.child_attribute("strategy")
    strategy = part.tree.get(position)
    if strategy is None or not _carries_role(strategy, "strategy"):
        return None
    return position, strategy


def _strategy_subtree(
    part: _OptimizationPart, strategy_position: Position
) -> tuple[Position, ...]:
    parts = strategy_position.parts
    return tuple(
        position
        for position in part.positions
        if position != strategy_position and position.parts[: len(parts)] == parts
    )


def _cannot_verify_requirement(
    component: object,
    position: Position,
    *,
    requirement: str,
    declaration: str,
    unreadable: str | None,
) -> Diagnostic:
    name = _component_name(component)
    if unreadable is None:
        message = (
            f"The {requirement} for {name} cannot be verified because it does not "
            f"declare {declaration}."
        )
        resolution = f"Declare {declaration} when the component needs {requirement}."
    else:
        message = f"The {requirement} for {name} cannot be read: {unreadable}."
        resolution = f"Make the {requirement} readable."
    return Diagnostic(
        severity=Severity.WARNING,
        code="cannot_verify_component_requirement",
        message=message,
        path=position,
        resolutions=(resolution,),
    )
