"""Report the provenance of components selected by framework defaults."""

from __future__ import annotations

from typing import Any

from saealib.component.base import Component
from saealib.component.tree import ComponentTree, _instance_dictionary
from saealib.diagnostics import Diagnostic, Severity

_PROVENANCE_ATTRIBUTE = "_default_component_provenance"


def _provenance(component: Component) -> tuple[tuple[str, str, str, int], ...]:
    """Return the default-component provenance records of one component."""
    attributes, _ = _instance_dictionary(component)
    if attributes is None:
        return ()
    records = attributes.get(_PROVENANCE_ATTRIBUTE)
    if records is None:
        return ()
    return tuple(records)


def _check_default_component_provenance(
    tree: ComponentTree, problem: Any, evaluator: Any
) -> tuple[Diagnostic, ...]:
    """Return INFO diagnostics for components selected by framework defaults."""
    del problem, evaluator
    diagnostics: list[Diagnostic] = []
    for position in tree:
        for attribute, source, reason, recorded_id in _provenance(tree[position]):
            selected_position = position.child_attribute(attribute)
            selected = tree.get(selected_position)
            if selected is None or id(selected) != recorded_id:
                continue
            diagnostics.append(
                Diagnostic(
                    severity=Severity.INFO,
                    code="component_binding_selected",
                    message=(
                        f"{attribute} selected {type(selected).__name__} "
                        f"from {source}: {reason}"
                    ),
                    path=selected_position,
                )
            )
    return tuple(diagnostics)
