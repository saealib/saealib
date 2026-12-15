"""Shared helpers for adapters that wrap objects from external libraries."""

from __future__ import annotations

import copy
import enum
import functools
import types
from typing import Any

import numpy as np

from saealib.diagnostics import ContractPath, Diagnostic, Severity


def _deepcopy_or_none(value: object) -> object | None:
    """Return a deep copy of ``value``, or ``None`` when it cannot be copied."""
    try:
        return copy.deepcopy(value)
    except Exception:
        return None


def _pristine_copy_diagnostic(
    message: str,
    resolutions: tuple[str, ...],
) -> Diagnostic:
    """Return the refusal of a component whose wrapped object cannot be copied."""
    return Diagnostic(
        severity=Severity.ERROR,
        code="pristine_copy_unavailable",
        message=message,
        path=ContractPath(components=("algorithm",)),
        resolutions=resolutions,
    )


def _external_settings(value: Any) -> Any:
    """Return a plain view of an external object's settings."""
    return _settings_value(value, set())


def _has_other_slots(cls: type) -> bool:
    """Return whether a class keeps state in slots other than its dictionary."""
    for base in cls.__mro__:
        slots = base.__dict__.get("__slots__")
        if slots is None:
            continue
        if isinstance(slots, str):
            slots = (slots,)
        if any(slot not in ("__dict__", "__weakref__") for slot in slots):
            return True
    return False


def _settings_value(value: Any, active: set[int]) -> Any:
    if value is None or type(value) in (bool, int, float, str, bytes):
        return value
    value_type = type(value)
    if isinstance(value, (np.ndarray, np.generic)):
        return value
    if isinstance(value, (type, enum.Enum)):
        return value
    if isinstance(
        value, (types.FunctionType, types.BuiltinFunctionType, types.MethodType)
    ):
        return value
    if isinstance(value, functools.partial):
        return _partial_view(value, active)
    if value_type in (list, tuple, dict):
        return _container_view(value, active)
    if isinstance(
        value,
        (
            bool,
            int,
            float,
            complex,
            str,
            bytes,
            bytearray,
            list,
            tuple,
            dict,
            set,
            frozenset,
        ),
    ):
        return value
    if _has_other_slots(value_type):
        return value
    attrs = getattr(value, "__dict__", None)
    if type(attrs) is not dict:
        return value
    identifier = id(value)
    if identifier in active:
        return value
    active.add(identifier)
    try:
        return {
            "type": f"{value_type.__module__}.{value_type.__qualname__}",
            "attributes": {
                name: _settings_value(item, active) for name, item in attrs.items()
            },
        }
    finally:
        active.discard(identifier)


def _partial_view(value: functools.partial, active: set[int]) -> Any:
    identifier = id(value)
    if identifier in active:
        return value
    active.add(identifier)
    try:
        return {
            "type": f"{type(value).__module__}.{type(value).__qualname__}",
            "func": _settings_value(value.func, active),
            "args": [_settings_value(item, active) for item in value.args],
            "keywords": {
                name: _settings_value(item, active)
                for name, item in (value.keywords or {}).items()
            },
        }
    finally:
        active.discard(identifier)


def _container_view(value: Any, active: set[int]) -> Any:
    identifier = id(value)
    if identifier in active:
        return value
    active.add(identifier)
    try:
        if type(value) is list:
            return [_settings_value(item, active) for item in value]
        if type(value) is tuple:
            return tuple(_settings_value(item, active) for item in value)
        return {key: _settings_value(item, active) for key, item in value.items()}
    finally:
        active.discard(identifier)
