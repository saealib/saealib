"""Preparation checks for planners that are unavailable in this beta."""

from __future__ import annotations

import types
from collections.abc import Iterator, Mapping

import numpy as np

from saealib._component_names import _component_name
from saealib.component.position import Position
from saealib.component.tree import _instance_dictionary, _slot_values
from saealib.diagnostics import Diagnostic, Severity
from saealib.execution._optimization_parts import _OptimizationPart

__all__ = ["_fidelity_checks"]

_PROBLEM_TYPES: tuple[type, ...] | None = None

_LEAVES = (
    str,
    bytes,
    bytearray,
    int,
    float,
    complex,
    bool,
    range,
    slice,
    type,
    types.ModuleType,
    types.FunctionType,
    types.BuiltinFunctionType,
    np.ndarray,
    np.generic,
)


def _problem_types() -> tuple[type, ...]:
    """Return the problem and constraint classes skipped as configuration leaves."""
    global _PROBLEM_TYPES
    if _PROBLEM_TYPES is None:
        from saealib.problem import (
            EqualityConstraint,
            InequalityConstraint,
            Problem,
            PymooProblem,
            ViolationAggregator,
        )
        from saealib.problem._view import ProblemView

        _PROBLEM_TYPES = (
            Problem,
            PymooProblem,
            ProblemView,
            EqualityConstraint,
            InequalityConstraint,
            ViolationAggregator,
        )
    return _PROBLEM_TYPES


def _child_attr(path: Position, name: object) -> Position:
    if isinstance(name, str):
        if name.isidentifier():
            return path.child_attribute(name)
        return path.child_key(name)
    if isinstance(name, int):
        return path.child_key(name)
    return path


def _iter_configured(
    value: object, path: Position, seen: set[int]
) -> Iterator[tuple[object, Position]]:
    """Yield reachable configured values with their positions."""
    from saealib.evaluation_planner import _fidelity_planner_name

    if value is None or isinstance(value, _LEAVES):
        return
    if _fidelity_planner_name(value) is not None:
        yield value, path
        return
    identity = id(value)
    if identity in seen:
        return
    seen.add(identity)
    if isinstance(value, _problem_types()):
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            child = path.child_key(key) if type(key) in (str, int) else path
            yield from _iter_configured(item, child, seen)
        return
    if isinstance(value, (list, tuple, set, frozenset)):
        for index, item in enumerate(value):
            yield from _iter_configured(item, path.child_index(index), seen)
        return
    for klass in type(value).__mro__:
        if klass is object:
            continue
        for name, attribute in vars(klass).items():
            if _fidelity_planner_name(attribute) is not None:
                yield attribute, _child_attr(path, name)
    attributes, _ = _instance_dictionary(value)
    if attributes:
        for name, attribute in attributes.items():
            yield from _iter_configured(attribute, _child_attr(path, name), seen)
    for name, attribute in _slot_values(value).items():
        yield from _iter_configured(attribute, _child_attr(path, name), seen)


def _fidelity_checks(part: _OptimizationPart) -> tuple[Diagnostic, ...]:
    """Refuse configurations that contain a fidelity planner unavailable in beta."""
    from saealib.evaluation_planner import (
        _fidelity_planner_message,
        _fidelity_planner_name,
    )

    root = part.tree[part.root]
    seen: set[int] = set()
    reported: set[int] = set()
    diagnostics: list[Diagnostic] = []
    for value, path in _iter_configured(root, part.root, seen):
        if id(value) in reported:
            continue
        reported.add(id(value))
        name = _fidelity_planner_name(value) or _component_name(value)
        diagnostics.append(
            Diagnostic(
                severity=Severity.ERROR,
                code="fidelity_planner_unavailable",
                message=_fidelity_planner_message(name),
                path=path,
                resolutions=(
                    "Use a custom evaluation_planner.EvaluationPlanner until the "
                    "new way to name evaluation functions is available.",
                ),
            )
        )
    return tuple(diagnostics)
