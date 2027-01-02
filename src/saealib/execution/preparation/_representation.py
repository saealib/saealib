"""Check component representation requirements against the problem's space."""

from __future__ import annotations

from typing import Any

from saealib._component_names import _component_name
from saealib.component._representation import _component_representation_requirement
from saealib.component.position import Position
from saealib.diagnostics import ContractPath, Diagnostic, Severity
from saealib.execution._optimization_parts import _OptimizationPart
from saealib.execution.preparation._declaration_helpers import (
    _MISSING,
    _cannot_verify_requirement,
    _declaration_positions,
    _read_declaration,
)
from saealib.space._representation import (
    RepresentationSpec,
    UnificationResult,
    unify_representation_specs,
)

__all__ = ["_check_representation"]

_SPACE_PATH = ContractPath(components=("problem", "space"))


def _space_representation(problem: Any) -> tuple[RepresentationSpec | None, str | None]:
    space, error = _read_declaration(problem, "space")
    if error is not None:
        return None, (f"problem.space cannot be read: {type(error).__name__}: {error}")
    if space is _MISSING:
        return None, "problem.space is not available"
    representation, error = _read_declaration(space, "representation")
    if error is not None:
        return None, (
            f"problem.space.representation cannot be read: "
            f"{type(error).__name__}: {error}"
        )
    if not isinstance(representation, RepresentationSpec):
        return None, "problem.space has no RepresentationSpec representation"
    return representation, None


def _incompatible_representation(
    component: object,
    position: Position,
    space_representation: RepresentationSpec,
    requirement: RepresentationSpec,
    result: UnificationResult,
) -> Diagnostic:
    details = [str(item) for item in (*result.conflicts, *result.deferred)]
    details.extend(f"unknown variable {name!r}" for name in result.unknown_variables)
    mismatch = "; ".join(details) if details else "representation mismatch"
    space = space_representation.kind
    required = requirement.kind
    if required == space:
        relation = f"and the space provides {space!r}, but the parameters do not unify"
    else:
        relation = f"but the space provides {space!r}"
    return Diagnostic(
        severity=Severity.ERROR,
        code="incompatible_representation",
        message=(
            f"{_component_name(component)} requires representation kind "
            f"{required!r}, {relation}: {mismatch}."
        ),
        path=position,
        resolutions=(
            f"Configure a component whose representation matches the space's "
            f"{space!r} representation, or use a space that provides {required!r}.",
        ),
    )


def _check_representation(
    part: _OptimizationPart, problem: Any
) -> tuple[Diagnostic, ...]:
    """Return representation compatibility diagnostics for tree components."""
    space_representation, space_problem = _space_representation(problem)
    diagnostics: list[Diagnostic] = []
    has_requirement = False
    for position, component in _declaration_positions(part):
        try:
            requirement = _component_representation_requirement(component)
        except Exception as error:
            diagnostics.append(
                _cannot_verify_requirement(
                    component,
                    position,
                    requirement="representation requirement",
                    declaration="_representation_requirement",
                    unreadable=f"{type(error).__name__}: {error}",
                )
            )
            continue
        if requirement is None:
            continue
        has_requirement = True
        if space_representation is None:
            continue
        result = unify_representation_specs(space_representation, requirement)
        if result.unified:
            continue
        diagnostics.append(
            _incompatible_representation(
                component, position, space_representation, requirement, result
            )
        )
    if space_representation is None and has_requirement:
        assert space_problem is not None
        diagnostics.append(
            Diagnostic(
                severity=Severity.WARNING,
                code="cannot_verify_component_requirement",
                message=(
                    "The representation requirements of the prepared component tree "
                    f"cannot be verified because {space_problem}."
                ),
                path=_SPACE_PATH,
                resolutions=(
                    "Expose a RepresentationSpec at problem.space.representation.",
                ),
            )
        )
    return tuple(diagnostics)
