"""Partition of a component tree into one part per optimization."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

from saealib.component.base import Component
from saealib.component.position import Position
from saealib.component.roles import roles_of
from saealib.component.tree import ComponentTree
from saealib.execution.driving import OPTIMIZATION_ROLE


@dataclass(frozen=True)
class _OptimizationPart:
    """Positions of one optimization in the tree that holds its components."""

    tree: ComponentTree
    root: Position
    positions: tuple[Position, ...]


def _carries_role(component: Component, name: str) -> bool:
    return any(role.name == name for role in roles_of(type(component)))


def _carries_optimization_role(component: Any) -> bool:
    """Return whether ``component`` carries the optimization role."""
    return any(role is OPTIMIZATION_ROLE for role in roles_of(type(component)))


def _optimization_parts(
    tree: ComponentTree,
) -> dict[Position, _OptimizationPart]:
    """Partition the tree at every optimization node below the root."""
    root_position = tree.root_position
    roots = [root_position]
    roots.extend(
        position
        for position in tree
        if position != root_position and _carries_optimization_role(tree[position])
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
        part.root == part.tree.root_position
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


def position_problems(tree: ComponentTree, root_problem: Any) -> dict[Position, Any]:
    """Return the problem every position of *tree* is bound to."""
    return _position_problems(tree, root_problem)


def _prepare_child_comparators(
    tree: ComponentTree,
    root_problem: Any,
    *,
    entering: set[int] | None = None,
    before: Callable[[Any], None] | None = None,
) -> bool:
    """Prepare the comparators of nested optimizers selected in ``tree``."""
    problems = _position_problems(tree, root_problem)
    prepared = False
    for position in _optimization_parts(tree):
        if position == tree.root_position:
            continue
        component = tree[position]
        if entering is not None and id(component) not in entering:
            continue
        prepare = getattr(component, "_prepare_comparator", None)
        if not callable(prepare):
            continue
        if before is not None:
            before(component)
        prepare(problems[position])
        prepared = True
    return prepared
