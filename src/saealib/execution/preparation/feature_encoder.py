"""Collect the preparation diagnostics components recorded at construction."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from saealib.component.base import Component
from saealib.component.tree import ComponentTree, _instance_dictionary
from saealib.diagnostics import Diagnostic


def _component_diagnostics(component: Component) -> Iterator[Diagnostic]:
    """Yield the preparation diagnostics a component records on its instance."""
    attributes, _ = _instance_dictionary(component)
    if attributes is None:
        return
    recorded = attributes.get("preparation_diagnostics")
    if not isinstance(recorded, (list, tuple)):
        return
    for diagnostic in recorded:
        if isinstance(diagnostic, Diagnostic):
            yield diagnostic


def _collect_component_diagnostics(
    tree: ComponentTree, problem: Any, evaluator: Any
) -> tuple[Diagnostic, ...]:
    """Return the preparation diagnostics held by tree components."""
    del problem, evaluator
    return tuple(
        diagnostic
        for position in tree
        for diagnostic in _component_diagnostics(tree[position])
    )
