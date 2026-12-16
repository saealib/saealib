"""Partition of a component tree into one part per optimization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

from saealib.component.base import Component
from saealib.component.position import Position
from saealib.component.roles import roles_of
from saealib.component.tree import ComponentTree


@dataclass(frozen=True)
class _OptimizationPart:
    """Positions of one optimization in the tree that holds its components."""

    tree: ComponentTree
    root: Position
    positions: tuple[Position, ...]


def _carries_role(component: Component, name: str) -> bool:
    return any(role.name == name for role in roles_of(type(component)))


def _optimization_parts(
    tree: ComponentTree,
) -> dict[Position, _OptimizationPart]:
    """Partition the tree at every optimization node below the root."""
    roots = [Position.root()]
    roots.extend(
        position
        for position in tree
        if position != roots[0] and _carries_role(tree[position], "optimization")
    )
    buckets: dict[Position, list[Position]] = {root: [] for root in roots}
    owner: dict[Position, Position] = {}
    for position in tree:
        if position in buckets:
            current = position
        else:
            current = owner[cast(Position, tree.parent_of(position))]
        owner[position] = current
        buckets[current].append(position)
    return {root: _OptimizationPart(tree, root, tuple(buckets[root])) for root in roots}


def _explicit_problem(component: Any) -> Any | None:
    """Return the problem configured on an optimizer component, if any."""
    return getattr(component, "_requested_problem", None)


def _problem_decided(part: _OptimizationPart) -> bool:
    """Return whether an optimization's problem is known at construction."""
    return (
        part.root == Position.root()
        or _explicit_problem(part.tree[part.root]) is not None
    )


def _position_problems(tree: ComponentTree, root_problem: Any) -> dict[Position, Any]:
    """Return the problem every position of a tree is bound to."""
    problems: dict[Position, Any] = {}
    for position in tree:
        parent = tree.parent_of(position)
        if parent is None:
            problems[position] = root_problem
            continue
        explicit = _explicit_problem(tree[position])
        problems[position] = problems[parent] if explicit is None else explicit
    return problems
