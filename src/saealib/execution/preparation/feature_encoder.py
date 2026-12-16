"""Collect the preparation diagnostics components recorded at construction."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from saealib.component.base import Component
from saealib.component.tree import _instance_dictionary
from saealib.diagnostics import Diagnostic
from saealib.execution._optimization_parts import _OptimizationPart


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
    part: _OptimizationPart, problem: Any
) -> tuple[Diagnostic, ...]:
    """Return the preparation diagnostics held by tree components."""
    return tuple(
        diagnostic
        for position in part.positions
        for diagnostic in _component_diagnostics(part.tree[position])
    )
