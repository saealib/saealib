"""Preparation checks for component requirements and declaration vocabularies."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from saealib._annotations import signature
from saealib._component_names import _component_name
from saealib._preparation_vocabulary import (
    ASSUMPTION_KEYS,
    RUNTIME_CAPABILITIES,
)
from saealib._vocabulary import Vocabulary
from saealib.component.base import Component
from saealib.component.position import Position
from saealib.component.roles import roles_of
from saealib.diagnostics import Diagnostic, Severity, near_miss_suggestions
from saealib.execution._optimization_parts import (
    _carries_role,
    _OptimizationPart,
)
from saealib.execution.preparation._declaration_helpers import (
    _MISSING,
    _cannot_verify_requirement,
    _declaration,
    _declaration_positions,
    _declared_flag,
    _read_declaration,
    _strategy_component,
    _strategy_subtree,
)

__all__ = ["_requirement_checks"]

_SURROGATE_ROLES = frozenset({"surrogate_manager", "surrogate", "comparison_surrogate"})


def _suggestion_note(name: str, vocabulary: Vocabulary[Any]) -> str:
    suggestions = near_miss_suggestions(name, vocabulary)
    if not suggestions:
        return ""
    return f" Registered names similar to {name!r}: {', '.join(suggestions)}."


def _subtree_roles(
    part: _OptimizationPart, positions: Iterable[Position]
) -> frozenset[str]:
    return frozenset(
        role.name
        for position in positions
        for role in roles_of(type(part.tree[position]))
    )


def _has_role_ancestor(part: _OptimizationPart, position: Position, role: str) -> bool:
    parent = part.tree.parent_of(position)
    while parent is not None and len(parent.parts) >= len(part.root.parts):
        if _carries_role(part.tree[parent], role):
            return True
        parent = part.tree.parent_of(parent)
    return False


def _missing_surrogate_diagnostic(strategy: object, position: Position) -> Diagnostic:
    return Diagnostic(
        severity=Severity.ERROR,
        code="missing_surrogate_manager",
        message=(
            f"{_component_name(strategy)} requires a surrogate manager, but no "
            "surrogate manager is available in the prepared component tree."
        ),
        path=position.child_attribute("surrogate_manager"),
        resolutions=(
            "Configure a surrogate manager or choose a strategy that does not "
            "require one.",
        ),
    )


def _missing_acquisition_diagnostic(strategy: object, position: Position) -> Diagnostic:
    return Diagnostic(
        severity=Severity.ERROR,
        code="missing_acquisition",
        message=(
            f"{_component_name(strategy)} requires an acquisition, but no "
            "acquisition is available in the prepared component tree."
        ),
        path=position.child_attribute("acquisition"),
        resolutions=(
            "Configure an acquisition component for the selected surrogate manager.",
        ),
    )


def _unresolved_input_diagnostic(
    component: object, position: Position, message: str, resolution: str
) -> Diagnostic:
    return Diagnostic(
        severity=Severity.ERROR,
        code="unresolved_input",
        message=message,
        path=position,
        resolutions=(resolution,),
    )


def _strategy_diagnostics(
    part: _OptimizationPart,
    found: tuple[Position, Component],
    subtree: Iterable[Position],
    roles: frozenset[str],
) -> tuple[Diagnostic, ...]:
    position, strategy = found
    required_children, required_warning = _declaration(
        strategy,
        position,
        "_required_children",
        "required child declaration",
    )
    surrogate_slot = part.tree.get(position.child_attribute("surrogate_manager"))
    acquisition_slot = part.tree.get(position.child_attribute("acquisition"))
    # Such a strategy reads its own two slots, whatever else its subtree holds.
    scores_from_surrogate, _ = _declared_flag(strategy, "_scores_from_surrogate")
    nested = frozenset() if scores_from_surrogate else roles
    has_surrogate = surrogate_slot is not None or bool(nested & _SURROGATE_ROLES)
    has_acquisition = acquisition_slot is not None or "acquisition" in nested
    diagnostics: list[Diagnostic] = []
    flag, unreadable = _declared_flag(strategy, "requires_surrogate")
    missing_surrogate = False
    missing_acquisition = False
    if flag is None:
        diagnostics.append(
            _cannot_verify_requirement(
                strategy,
                position,
                requirement="surrogate requirement",
                declaration="requires_surrogate",
                unreadable=unreadable,
            )
        )
    elif flag:
        if required_warning is not None:
            diagnostics.append(required_warning)
        missing_surrogate = (
            "surrogate_manager" not in required_children and not has_surrogate
        )
        if missing_surrogate:
            diagnostics.append(_missing_surrogate_diagnostic(strategy, position))
        missing_acquisition = (
            "acquisition" not in required_children and not has_acquisition
        )
        if missing_acquisition:
            diagnostics.append(_missing_acquisition_diagnostic(strategy, position))
    lacks_acquisition = (
        "acquisition" not in required_children
        and not missing_acquisition
        and not has_acquisition
    )
    lacks_surrogate = (
        "surrogate_manager" not in required_children
        and not missing_surrogate
        and not has_surrogate
    )
    strategy_position = position
    for position in subtree:
        component = part.tree[position]
        if _carries_role(component, "evaluation_planner"):
            flag, unreadable = _declared_flag(component, "_requires_acquisition_scores")
            if flag is None:
                diagnostics.append(
                    _cannot_verify_requirement(
                        component,
                        position,
                        requirement="acquisition score requirement",
                        declaration="_requires_acquisition_scores",
                        unreadable=unreadable,
                    )
                )
            if flag and lacks_acquisition:
                diagnostics.append(
                    _unresolved_input_diagnostic(
                        component,
                        position,
                        f"evaluation_planner {_component_name(component)} requires "
                        "acquisition scores, but the prepared component tree has no "
                        "score-producing component.",
                        "Use a strategy that produces acquisition scores or select a "
                        "planner that does not require them.",
                    )
                )
            if flag and scores_from_surrogate and lacks_surrogate:
                diagnostics.append(
                    _missing_surrogate_diagnostic(strategy, strategy_position)
                )
        if _carries_role(component, "feedback") and not _has_role_ancestor(
            part, position, "feedback"
        ):
            flag, unreadable = _declared_flag(component, "_requires_predictions")
            if flag is None:
                diagnostics.append(
                    _cannot_verify_requirement(
                        component,
                        position,
                        requirement="prediction requirement",
                        declaration="_requires_predictions",
                        unreadable=unreadable,
                    )
                )
            elif flag and lacks_surrogate:
                diagnostics.append(
                    _unresolved_input_diagnostic(
                        component,
                        position,
                        f"feedback {_component_name(component)} requires "
                        "objective predictions, but the prepared component tree has "
                        "no prediction-producing component.",
                        "Use a strategy that produces objective predictions or select "
                        "a feedback builder that does not require them.",
                    )
                )
    return tuple(diagnostics)


def _vocabulary_diagnostics(part: _OptimizationPart) -> tuple[Diagnostic, ...]:
    diagnostics: list[Diagnostic] = []
    for position, component in _declaration_positions(part):
        for attribute in (
            "_required_runtime_capabilities",
            "_offered_runtime_capabilities",
        ):
            capabilities, warning = _declaration(
                component,
                position,
                attribute,
                "runtime capability declaration",
                string_single=True,
            )
            if warning is not None:
                diagnostics.append(warning)
                continue
            for capability in capabilities:
                if RUNTIME_CAPABILITIES.get(capability) is None:
                    diagnostics.append(
                        Diagnostic(
                            severity=Severity.WARNING,
                            code="unknown_runtime_capability",
                            message=(
                                f"Runtime capability {capability!r} is not registered "
                                f"at {position}, so this requirement cannot be "
                                "verified."
                                f"{_suggestion_note(capability, RUNTIME_CAPABILITIES)}"
                            ),
                            path=position,
                            resolutions=(
                                f"Register {capability!r} in RUNTIME_CAPABILITIES, or "
                                "use a registered capability.",
                            ),
                        )
                    )
        assumptions, warning = _declaration(
            component, position, "_assumptions", "assumption declaration", mapping=True
        )
        if warning is not None:
            diagnostics.append(warning)
            continue
        raw_assumptions, assumptions_error = _read_declaration(
            component, "_assumptions"
        )
        if assumptions_error is None and isinstance(raw_assumptions, Mapping):
            for assumption, value in raw_assumptions.items():
                if type(value) is not bool:
                    diagnostics.append(
                        Diagnostic(
                            severity=Severity.ERROR,
                            code="invalid_assumption_value",
                            message=(
                                f"{_component_name(component)}._assumptions"
                                f"[{assumption!r}] must be a boolean, not "
                                f"{_component_name(value)}"
                            ),
                            path=position,
                        )
                    )
        pop_value, pop_error = _read_declaration(component, "accepts_population_change")
        if pop_error is not None:
            diagnostics.append(
                Diagnostic(
                    severity=Severity.ERROR,
                    code="invalid_population_change_declaration",
                    message=(
                        f"{_component_name(component)}.accepts_population_change "
                        f"cannot "
                        f"be read: {type(pop_error).__name__}: {pop_error}"
                    ),
                    path=position,
                )
            )
        elif pop_value is not _MISSING and type(pop_value) is not bool:
            diagnostics.append(
                Diagnostic(
                    severity=Severity.ERROR,
                    code="invalid_population_change_declaration",
                    message=(
                        f"{_component_name(component)}.accepts_population_change "
                        f"must be "
                        f"a boolean, not {_component_name(pop_value)}"
                    ),
                    path=position,
                )
            )
        hook, hook_error = _read_declaration(component, "on_population_change")
        if hook_error is not None:
            diagnostics.append(
                Diagnostic(
                    severity=Severity.ERROR,
                    code="invalid_population_change_declaration",
                    message=(
                        f"{_component_name(component)}.on_population_change cannot be "
                        f"read: {type(hook_error).__name__}: {hook_error}"
                    ),
                    path=position,
                )
            )
        elif hook is not _MISSING:
            if not callable(hook):
                diagnostics.append(
                    Diagnostic(
                        severity=Severity.ERROR,
                        code="invalid_population_change_declaration",
                        message=(
                            f"{_component_name(component)}.on_population_change "
                            f"must be "
                            "callable"
                        ),
                        path=position,
                    )
                )
            else:
                try:
                    signature(hook).bind(None, None, None)
                except TypeError as error:
                    diagnostics.append(
                        Diagnostic(
                            severity=Severity.ERROR,
                            code="invalid_population_change_declaration",
                            message=(
                                f"{_component_name(component)}.on_population_change "
                                f"must "
                                "take (population, removed, added): "
                                f"{type(error).__name__}: {error}"
                            ),
                            path=position,
                        )
                    )
        for assumption in assumptions:
            if ASSUMPTION_KEYS.get(assumption) is None:
                diagnostics.append(
                    Diagnostic(
                        severity=Severity.WARNING,
                        code="unknown_assumption_key",
                        message=(
                            f"Assumption key {assumption!r} is not registered at "
                            f"{position}, so this assumption cannot be verified."
                            f"{_suggestion_note(assumption, ASSUMPTION_KEYS)}"
                        ),
                        path=position,
                        resolutions=(
                            f"Register {assumption!r} in ASSUMPTION_KEYS, or use a "
                            "registered assumption key.",
                        ),
                    )
                )
    return tuple(diagnostics)


def _requirement_checks(part: _OptimizationPart) -> tuple[Diagnostic, ...]:
    found = _strategy_component(part)
    diagnostics: list[Diagnostic] = []
    if found is not None:
        subtree = _strategy_subtree(part, found[0])
        roles = _subtree_roles(part, subtree)
        diagnostics.extend(_strategy_diagnostics(part, found, subtree, roles))
    diagnostics.extend(_vocabulary_diagnostics(part))
    return tuple(diagnostics)
