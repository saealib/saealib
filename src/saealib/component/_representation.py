"""Read and match a component's representation requirement against a space."""

from __future__ import annotations

from saealib._component_names import _component_name
from saealib.exceptions import ValidationError
from saealib.space._representation import (
    RepresentationSpec,
    UnificationResult,
    unify_representation_specs,
)

__all__ = [
    "_component_representation_match",
    "_component_representation_requirement",
]


def _component_representation_requirement(
    component: object,
) -> RepresentationSpec | None:
    """Return the component's declared RepresentationSpec, or None.

    Reads ``component._representation_requirement``. None (or an absent
    attribute) means the component imposes no representation requirement.
    Raises ValidationError when the attribute is present and is neither
    None nor a RepresentationSpec.
    """
    requirement = getattr(component, "_representation_requirement", None)
    if requirement is None or isinstance(requirement, RepresentationSpec):
        return requirement
    raise ValidationError(
        "_representation_requirement must be a RepresentationSpec or None, "
        f"but {_component_name(component)} declares "
        f"{_component_name(requirement)}"
    )


def _component_representation_match(
    component: object,
    space_representation: RepresentationSpec,
) -> UnificationResult | None:
    """Match a component's requirement against the space's RepresentationSpec.

    Returns None when the component declares no requirement.
    Otherwise returns unify_representation_specs(space_representation,
    requirement). Callers report ``incompatible_representation`` when the
    result is not unified (both kinds known, severity ERROR), and
    ``cannot_verify_component_requirement`` / a WARNING when the declaration
    or the space representation cannot be read.
    """
    requirement = _component_representation_requirement(component)
    if requirement is None:
        return None
    return unify_representation_specs(space_representation, requirement)
