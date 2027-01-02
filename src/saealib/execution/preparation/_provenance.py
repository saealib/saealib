"""Report the provenance of components selected by framework defaults."""

from __future__ import annotations

from saealib._component_names import _component_name
from saealib.comparator._comparator import _is_framework_default_comparator
from saealib.component.base import Component
from saealib.component.tree import _instance_dictionary
from saealib.diagnostics import Diagnostic, Severity
from saealib.execution._optimization_parts import _OptimizationPart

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
    part: _OptimizationPart,
) -> tuple[Diagnostic, ...]:
    """Return INFO diagnostics for components selected by framework defaults."""
    diagnostics: list[Diagnostic] = []
    for position in part.positions:
        for attribute, source, reason, recorded_id in _provenance(part.tree[position]):
            selected_position = position.child_attribute(attribute)
            selected = part.tree.get(selected_position)
            if selected is None or id(selected) != recorded_id:
                continue
            if attribute == "comparator" and not _is_framework_default_comparator(
                selected
            ):
                continue
            diagnostics.append(
                Diagnostic(
                    severity=Severity.INFO,
                    code="component_binding_selected",
                    message=(
                        f"{attribute} selected {_component_name(selected)} "
                        f"from {source}: {reason}"
                    ),
                    path=selected_position,
                )
            )
    return tuple(diagnostics)
