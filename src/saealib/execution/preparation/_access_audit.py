"""Detect readable names a component uses without declaring them."""

from __future__ import annotations

import ast
import contextlib
import inspect
import textwrap
import weakref
from typing import Any

_PLACES = frozenset({"shared", "archives", "progress"})
_CACHE: weakref.WeakKeyDictionary[type, tuple[tuple[str, ...], tuple[str, ...]]] = (
    weakref.WeakKeyDictionary()
)


def _self_place(node: ast.AST) -> str | None:
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
        and node.attr in _PLACES
    ):
        return node.attr
    return None


def _used_names(cls: type) -> tuple[tuple[str, ...], tuple[str, ...]]:
    try:
        source = inspect.getsource(cls)
    except (OSError, TypeError, IndentationError):
        return (), ()
    try:
        tree = ast.parse(textwrap.dedent(source))
    except SyntaxError:
        return (), ()
    reads: set[str] = set()
    writes: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            text = ast.unparse(node)
            if text in ("self.progress.max_fe", "self.progress.ratio"):
                reads.add(
                    "progress.max_fe" if text.endswith("max_fe") else "progress.ratio"
                )
            elif isinstance(node.value, ast.Attribute):
                place = _self_place(node.value)
                if place == "progress" and node.attr in (
                    "step",
                    "fe",
                    "gen",
                    "decision_count",
                    "max_fe",
                    "ratio",
                ):
                    reads.add(f"progress.{node.attr}")
        if isinstance(node, ast.Subscript):
            place = _self_place(node.value)
            if (
                place is not None
                and place != "progress"
                and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str)
            ):
                name = f"{place}.{node.slice.value}"
                if isinstance(node.ctx, (ast.Store, ast.Del)):
                    writes.add(name)
                else:
                    reads.add(name)
        if isinstance(node, ast.AugAssign):
            target = node.target
            if isinstance(target, ast.Subscript):
                place = _self_place(target.value)
                if (
                    place is not None
                    and place != "progress"
                    and isinstance(target.slice, ast.Constant)
                    and isinstance(target.slice.value, str)
                ):
                    name = f"{place}.{target.slice.value}"
                    reads.add(name)
                    writes.add(name)
        if isinstance(node, ast.Call):
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "get"
                and _self_place(func.value) in ("shared", "archives")
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                reads.add(f"{_self_place(func.value)}.{node.args[0].value}")
        if isinstance(node, ast.Compare) and (
            node.left
            and isinstance(node.left, ast.Constant)
            and isinstance(node.left.value, str)
            and node.comparators
        ):
            place = _self_place(node.comparators[0])
            if place in ("shared", "archives"):
                reads.add(f"{place}.{node.left.value}")
    return tuple(sorted(reads)), tuple(sorted(writes))


_ALIASES = {"progress.ratio": ("progress.max_fe",)}


def _covered(name: str, declared: set[str]) -> bool:
    return name in declared or any(
        alias in declared for alias in _ALIASES.get(name, ())
    )


def _cached_used_names(cls: type) -> tuple[tuple[str, ...], tuple[str, ...]]:
    used = _CACHE.get(cls)
    if used is None:
        used = _used_names(cls)
        with contextlib.suppress(TypeError):
            _CACHE[cls] = used
    return used


def audit_component_access(
    component: Any, reads: tuple[str, ...], writes: tuple[str, ...]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return missing read names and missing write names separately."""
    cls = type(component)
    declared_reads = set(reads) | set(writes)
    declared_writes = set(writes)
    found_reads: list[str] = []
    found_writes: list[str] = []
    for base in (cls, *cls.__mro__[1:]):
        if base is object or (
            base is not cls
            and (base.__module__ == "saealib" or base.__module__.startswith("saealib."))
        ):
            continue
        used = _cached_used_names(base)
        for name in used[0]:
            if not _covered(name, declared_reads) and name not in found_reads:
                found_reads.append(name)
        for name in used[1]:
            if name not in declared_writes and name not in found_writes:
                found_writes.append(name)
    return tuple(found_reads), tuple(found_writes)


def audit_component(
    component: Any, reads: tuple[str, ...], writes: tuple[str, ...]
) -> tuple[str, ...]:
    """Return names the class source uses but ``reads`` and ``writes`` omit."""
    missing_reads, missing_writes = audit_component_access(component, reads, writes)
    return tuple(dict.fromkeys((*missing_reads, *missing_writes)))
