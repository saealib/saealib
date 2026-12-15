"""Preparation checks for component requirements and declaration vocabularies."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from saealib.component.base import Component
from saealib.component.position import Position
from saealib.component.roles import roles_of
from saealib.component.tree import ComponentTree
from saealib.core.contracts import ASSUMPTION_KEYS, RUNTIME_CAPABILITIES
from saealib.core.contracts.vocabulary import Vocabulary
from saealib.diagnostics import Diagnostic, Severity, near_miss_suggestions
from saealib.execution.preparation.components import _carries_role

__all__ = ["_requirement_checks"]

_MISSING = object()
_SURROGATE_ROLES = frozenset({"surrogate_manager", "surrogate", "comparison_surrogate"})


def _read_declaration(
    component: object, name: str
) -> tuple[object, BaseException | None]:
    try:
        return getattr(component, name), None
    except AttributeError:
        return _MISSING, None
    except Exception as error:
        return _MISSING, error


def _declared_flag(component: object, name: str) -> tuple[bool | None, str | None]:
    value, error = _read_declaration(component, name)
    if error is not None:
        return None, f"{type(error).__name__}: {error}"
    if value is _MISSING:
        return None, None
    if isinstance(value, bool):
        return value, None
    return None, f"{name} is not a boolean, but {type(value).__name__}"


def _suggestion_note(name: str, vocabulary: Vocabulary[Any]) -> str:
    suggestions = near_miss_suggestions(name, vocabulary)
    if not suggestions:
        return ""
    return f" Registered names similar to {name!r}: {', '.join(suggestions)}."


def _strategy_subtree(
    tree: ComponentTree, strategy_position: Position
) -> tuple[Position, ...]:
    parts = strategy_position.parts
    return tuple(
        position
        for position in tree
        if position != strategy_position and position.parts[: len(parts)] == parts
    )


def _subtree_roles(
    tree: ComponentTree, positions: Iterable[Position]
) -> frozenset[str]:
    return frozenset(
        role.name for position in positions for role in roles_of(type(tree[position]))
    )


def _has_role_ancestor(tree: ComponentTree, position: Position, role: str) -> bool:
    parent = tree.parent_of(position)
    while parent is not None:
        if _carries_role(tree[parent], role):
            return True
        parent = tree.parent_of(parent)
    return False


def _strategy_component(tree: ComponentTree) -> tuple[Position, Component] | None:
    position = Position.parse("strategy")
    try:
        strategy = tree[position]
    except KeyError:
        return None
    if not _carries_role(strategy, "strategy"):
        return None
    return position, strategy


def _cannot_verify_requirement(
    component: object,
    position: Position,
    *,
    requirement: str,
    declaration: str,
    unreadable: str | None,
) -> Diagnostic:
    name = type(component).__name__
    if unreadable is None:
        message = (
            f"The {requirement} for {name} cannot be verified because it does not "
            f"declare {declaration}."
        )
        resolution = f"Declare {declaration} when the component needs {requirement}."
    else:
        message = f"The {requirement} for {name} cannot be read: {unreadable}."
        resolution = f"Make the {requirement} readable."
    return Diagnostic(
        severity=Severity.WARNING,
        code="cannot_verify_component_requirement",
        message=message,
        path=position,
        resolutions=(resolution,),
    )


def _missing_surrogate_diagnostic(strategy: object, position: Position) -> Diagnostic:
    return Diagnostic(
        severity=Severity.ERROR,
        code="missing_surrogate_manager",
        message=(
            f"{type(strategy).__name__} requires a surrogate manager, but no "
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
            f"{type(strategy).__name__} requires an acquisition, but no "
            "acquisition is available in the prepared component tree."
        ),
        path=position.child_attribute("acquisition"),
        resolutions=(
            "Configure an acquisition component for the selected surrogate manager.",
        ),
    )


def _strategy_requirement_diagnostics(
    found: tuple[Position, Component], roles: frozenset[str]
) -> tuple[Diagnostic, ...]:
    position, strategy = found
    flag, unreadable = _declared_flag(strategy, "requires_surrogate")
    if flag is None:
        return (
            _cannot_verify_requirement(
                strategy,
                position,
                requirement="surrogate requirement",
                declaration="requires_surrogate",
                unreadable=unreadable,
            ),
        )
    if not flag:
        return ()
    required_children = getattr(type(strategy), "_required_children", ())
    diagnostics: list[Diagnostic] = []
    if "surrogate_manager" not in required_children and not roles & _SURROGATE_ROLES:
        diagnostics.append(_missing_surrogate_diagnostic(strategy, position))
    if "acquisition" not in required_children and "acquisition" not in roles:
        diagnostics.append(_missing_acquisition_diagnostic(strategy, position))
    return tuple(diagnostics)


def _role_requirement_diagnostics(
    tree: ComponentTree,
    strategy: Component,
    subtree: Iterable[Position],
    roles: frozenset[str],
) -> tuple[Diagnostic, ...]:
    required_children = getattr(type(strategy), "_required_children", ())
    diagnostics: list[Diagnostic] = []
    for position in subtree:
        component = tree[position]
        if _carries_role(component, "evaluation_planner") and not _has_role_ancestor(
            tree, position, "evaluation_planner"
        ):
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
            elif (
                flag
                and "acquisition" not in roles
                and "acquisition" not in required_children
            ):
                diagnostics.append(
                    Diagnostic(
                        severity=Severity.ERROR,
                        code="unresolved_input",
                        message=(
                            f"evaluation_planner {type(component).__name__} requires "
                            "acquisition scores, but the prepared component tree has "
                            "no score-producing component."
                        ),
                        path=position,
                        resolutions=(
                            "Use a strategy that produces acquisition scores or select "
                            "a planner that does not require them.",
                        ),
                    )
                )
        if _carries_role(component, "feedback") and not _has_role_ancestor(
            tree, position, "feedback"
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
            elif (
                flag
                and not roles & _SURROGATE_ROLES
                and "surrogate_manager" not in required_children
            ):
                diagnostics.append(
                    Diagnostic(
                        severity=Severity.ERROR,
                        code="unresolved_input",
                        message=(
                            f"feedback_builder {type(component).__name__} requires "
                            "objective predictions, but the prepared component tree "
                            "has no prediction-producing component."
                        ),
                        path=position,
                        resolutions=(
                            "Use a strategy that produces objective predictions or "
                            "select a feedback builder that does not require them.",
                        ),
                    )
                )
    return tuple(diagnostics)


def _assumption_keys(component: object) -> tuple[str, ...]:
    """Return keys of a mapping declaration; other declaration values are ignored."""
    value, error = _read_declaration(component, "_assumptions")
    if error is not None or not isinstance(value, Mapping):
        return ()
    return tuple(key for key in value if isinstance(key, str))


def _capability_names(component: object, name: str) -> tuple[str, ...]:
    """Return names of an iterable declaration; other values are ignored."""
    value, error = _read_declaration(component, name)
    if error is not None or value is _MISSING:
        return ()
    if isinstance(value, str):
        return (value,)
    if isinstance(value, Iterable) and not isinstance(value, (bytes, bytearray)):
        return tuple(item for item in value if isinstance(item, str))
    return ()


def _vocabulary_diagnostics(tree: ComponentTree) -> tuple[Diagnostic, ...]:
    diagnostics: list[Diagnostic] = []
    for position in tree:
        component = tree[position]
        for capability in (
            *_capability_names(component, "_required_runtime_capabilities"),
            *_capability_names(component, "_offered_runtime_capabilities"),
        ):
            if RUNTIME_CAPABILITIES.get(capability) is None:
                diagnostics.append(
                    Diagnostic(
                        severity=Severity.WARNING,
                        code="unknown_runtime_capability",
                        message=(
                            f"Runtime capability {capability!r} is not registered at "
                            f"{position}, so this requirement cannot be verified."
                            f"{_suggestion_note(capability, RUNTIME_CAPABILITIES)}"
                        ),
                        path=position,
                        resolutions=(
                            f"Register {capability!r} in RUNTIME_CAPABILITIES, or use "
                            "a registered capability.",
                        ),
                    )
                )
        for assumption in _assumption_keys(component):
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


def _requirement_checks(
    tree: ComponentTree, problem: Any, evaluator: Any
) -> tuple[Diagnostic, ...]:
    del problem, evaluator
    found = _strategy_component(tree)
    diagnostics: list[Diagnostic] = []
    if found is not None:
        subtree = _strategy_subtree(tree, found[0])
        roles = _subtree_roles(tree, subtree)
        diagnostics.extend(_strategy_requirement_diagnostics(found, roles))
        diagnostics.extend(
            _role_requirement_diagnostics(tree, found[1], subtree, roles)
        )
    diagnostics.extend(_vocabulary_diagnostics(tree))
    return tuple(diagnostics)
