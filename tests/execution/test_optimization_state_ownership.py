"""State ownership of the optimization object separated from its run."""

from __future__ import annotations

import enum
import types
from collections.abc import Mapping
from typing import Any

import numpy as np
from _support.driven_runtimes import scripted_runtime
from _support.strategy_nodes import ScriptedStrategy

from saealib.execution._driver import _Optimization


def _is_scalar(value: Any) -> bool:
    return isinstance(
        value,
        (
            str,
            bytes,
            int,
            float,
            complex,
            bool,
            type(None),
            type,
            enum.Enum,
            types.ModuleType,
            types.FunctionType,
            types.MethodType,
            types.BuiltinFunctionType,
        ),
    )


def _children(value: Any) -> list[Any]:
    if isinstance(value, np.ndarray):
        return []
    children: list[Any] = []
    if isinstance(value, Mapping):
        children.extend(value.keys())
        children.extend(value.values())
    elif isinstance(value, (list, tuple, set, frozenset, bytearray)):
        children.extend(value)
    if hasattr(value, "__dict__"):
        children.extend(vars(value).values())
    for klass in type(value).__mro__:
        slots = klass.__dict__.get("__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for slot in slots:
            if slot in ("__dict__", "__weakref__"):
                continue
            try:
                children.append(getattr(value, slot))
            except (AttributeError, TypeError):
                continue
    return children


def _reachable_ids(value: Any, seen: set[int], stop: set[int]) -> set[int]:
    identity = id(value)
    if identity in seen or identity in stop or _is_scalar(value):
        return set()
    seen.add(identity)
    ids = {identity}
    for child in _children(value):
        ids |= _reachable_ids(child, seen, stop)
    return ids


def _state_containers(
    value: Any, shared: set[int], seen: set[int], found: dict[int, Any]
) -> None:
    identity = id(value)
    if identity in shared or identity in seen or _is_scalar(value):
        return
    seen.add(identity)
    if isinstance(value, np.ndarray):
        if value.flags.writeable:
            found[identity] = value
        return
    if isinstance(value, (Mapping, list, set, bytearray)) or hasattr(value, "__dict__"):
        found[identity] = value
    for child in _children(value):
        _state_containers(child, shared, seen, found)


def test_two_optimization_objects_on_one_run_share_no_optimization_state() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=1), history_channels=("summary",))
    first = runtime.optimization
    try:
        second = _Optimization(
            runtime,
            first.root,
            first.position,
            first.problem,
            completion=first.completion,
            refill=first.refill,
            history_channels=("summary",),
        )
        stop = {id(first), id(second)}
        shared: set[int] = set()
        for key, value in vars(runtime).items():
            if key != "optimization":
                shared |= _reachable_ids(value, set(), stop)
        shared |= _reachable_ids(first.root, set(), stop)
        shared |= _reachable_ids(first.problem, set(), stop)
        shared |= _reachable_ids(first.position, set(), stop)
        first_state: dict[int, Any] = {}
        second_state: dict[int, Any] = {}
        _state_containers(first, shared, set(), first_state)
        _state_containers(second, shared, set(), second_state)
        assert first_state
        assert second_state
        assert first_state.keys().isdisjoint(second_state.keys())
    finally:
        runtime.close()
