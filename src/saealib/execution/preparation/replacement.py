"""Preparation check for the replacement diagnostics components report."""

from __future__ import annotations

from typing import Any

from saealib.component.tree import ComponentTree
from saealib.diagnostics import Diagnostic
from saealib.execution.commit import _component_replacement_diagnostics


def _replacement_checks(
    tree: ComponentTree, problem: Any, evaluator: Any
) -> tuple[Diagnostic, ...]:
    """Return the replacement diagnostics of every component in the tree."""
    del evaluator
    return tuple(
        diagnostic
        for position in tree
        for diagnostic in _component_replacement_diagnostics(
            tree[position], position, problem, None
        )
    )
