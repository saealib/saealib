"""Preparation checks for components, the evaluator, the problem and the tree."""

from __future__ import annotations

from collections.abc import Sized
from typing import Any, cast

from saealib.component.base import Component
from saealib.component.position import Position
from saealib.diagnostics import ContractPath, Diagnostic, Severity
from saealib.execution._optimization_parts import (
    _carries_role,
    _OptimizationPart,
)
from saealib.execution.preparation._common import (
    _MISSING,
    _declaration,
    _read_declaration,
)

__all__ = ["_component_checks"]

# A root termination may be any callable, so it is not required to carry a role.
_ROOT_SLOTS = ("strategy", "initializer", "comparator", "repair")
_STRATEGY_SLOTS = (
    "algorithm",
    "evaluation_planner",
    "feedback_builder",
    "surrogate_manager",
    "acquisition",
)
_SLOT_ROLES = {
    "strategy": "strategy",
    "initializer": "initialization",
    "comparator": "comparator",
    "repair": "repair",
    "algorithm": "algorithm",
    "evaluation_planner": "evaluation_planner",
    "feedback_builder": "feedback",
    "surrogate_manager": "surrogate_manager",
    "acquisition": "acquisition",
}


def _known_length(value: object) -> object:
    try:
        return len(cast(Sized, value))
    except Exception:
        return _MISSING


def _missing_component(name: str, position: Position) -> Diagnostic:
    return Diagnostic(
        severity=Severity.ERROR,
        code="missing_required_component",
        message=(
            f"{name} is not set in the prepared component tree; configure "
            f"{name} or select a composition that provides it."
        ),
        path=position,
        resolutions=(f"Configure {name} before execution.",),
    )


def _required_component_diagnostics(
    part: _OptimizationPart,
) -> tuple[Diagnostic, ...]:
    diagnostics: list[Diagnostic] = []
    required_children, warning = _declaration(
        part.tree[part.root],
        part.root,
        "_required_children",
        "required child declaration",
    )
    if warning is not None:
        diagnostics.append(warning)
    for name in required_children:
        position = part.root.child_attribute(name)
        if part.tree.get(position) is None:
            diagnostics.append(_missing_component(name, position))
    strategy_position = part.root.child_attribute("strategy")
    strategy = part.tree.get(strategy_position)
    if strategy is not None:
        strategy_required, warning = _declaration(
            strategy,
            strategy_position,
            "_required_children",
            "required child declaration",
        )
        if warning is not None:
            diagnostics.append(warning)
        for name in strategy_required:
            position = strategy_position.child_attribute(name)
            if part.tree.get(position) is None:
                diagnostics.append(_missing_component(name, position))
    return tuple(diagnostics)


def _protocol_diagnostic(
    component: Component, name: str, position: Position
) -> Diagnostic:
    role = _SLOT_ROLES[name]
    return Diagnostic(
        severity=Severity.ERROR,
        code="component_protocol_mismatch",
        message=(
            f"{type(component).__name__} in the {name} position does not carry "
            f"the required {role!r} role."
        ),
        path=position,
        resolutions=(f"Place a component that carries the {role!r} role at {name}.",),
    )


def _root_attribute_positions(
    part: _OptimizationPart, name: str
) -> list[Position]:
    """Return direct slot positions below ``part.root`` that name ``name``."""
    from saealib.component.position import Attribute, Index, Key

    found: list[Position] = []
    for position in part.positions:
        if position == part.root:
            continue
        remainder = position.parts[len(part.root.parts) :]
        if not remainder or type(remainder[0]) is not Attribute:
            continue
        if remainder[0].name != name:
            continue
        if len(remainder) == 1 or (
            len(remainder) == 2 and type(remainder[1]) in (Index, Key)
        ):
            found.append(position)
    return found


def _protocol_diagnostics(part: _OptimizationPart) -> tuple[Diagnostic, ...]:
    diagnostics: list[Diagnostic] = []
    for name in _ROOT_SLOTS:
        for position in _root_attribute_positions(part, name):
            component = part.tree[position]
            if not _carries_role(component, _SLOT_ROLES[name]):
                diagnostics.append(_protocol_diagnostic(component, name, position))
    strategy_position = part.root.child_attribute("strategy")
    strategy = part.tree.get(strategy_position)
    if strategy is not None:
        for name in _STRATEGY_SLOTS:
            position = strategy_position.child_attribute(name)
            component = part.tree.get(position)
            if component is not None and not _carries_role(
                component, _SLOT_ROLES[name]
            ):
                diagnostics.append(_protocol_diagnostic(component, name, position))
    return tuple(diagnostics)


def _cannot_verify_direction_diagnostic(
    component: object, position: Position
) -> Diagnostic:
    return Diagnostic(
        severity=Severity.WARNING,
        code="cannot_verify_direction_length",
        message=(
            f"The direction length for {type(component).__name__} cannot be determined."
        ),
        path=position,
        resolutions=("Provide a direction value with a known length.",),
    )


def _direction_length_diagnostics(
    component: object, position: Position, n_obj: object
) -> tuple[Diagnostic, ...]:
    direction, error = _read_declaration(component, "direction")
    if error is not None:
        return (_cannot_verify_direction_diagnostic(component, position),)
    if direction is _MISSING or direction is None:
        return ()
    if not isinstance(direction, Sized):
        return (_cannot_verify_direction_diagnostic(component, position),)
    try:
        length = len(direction)
    except Exception:
        return (_cannot_verify_direction_diagnostic(component, position),)
    if length == 0 or not isinstance(n_obj, int) or length == n_obj:
        return ()
    return (
        Diagnostic(
            severity=Severity.ERROR,
            code="direction_length_mismatch",
            message=(
                f"{type(component).__name__} direction length ({length}) does not "
                f"match problem.n_obj ({n_obj})."
            ),
            path=position,
            resolutions=(
                f"Provide a direction vector with {n_obj} entries, or leave the "
                "direction unset for automatic injection.",
            ),
        ),
    )


def _length_diagnostic(
    length: object,
    *,
    component: object,
    attribute: str,
    code: str,
    position: Position,
    n_obj: object,
) -> tuple[Diagnostic, ...]:
    if length is _MISSING or length is None:
        return ()
    if not isinstance(length, int) or length == 0:
        return ()
    if not isinstance(n_obj, int) or length == n_obj:
        return ()
    return (
        Diagnostic(
            severity=Severity.ERROR,
            code=code,
            message=(
                f"{type(component).__name__} {attribute} ({length}) does not "
                f"match problem.n_obj ({n_obj})."
            ),
            path=position,
            resolutions=(
                f"Provide {attribute} with {n_obj} entries, or configure the "
                "comparator for the problem's objective count.",
            ),
        ),
    )


def _comparator_diagnostics(
    part: _OptimizationPart, problem: object
) -> tuple[Diagnostic, ...]:
    position = part.root.child_attribute("comparator")
    comparator = part.tree.get(position)
    if comparator is None or not _carries_role(comparator, "comparator"):
        return ()
    n_obj, _ = _read_declaration(problem, "n_obj")
    diagnostics = list(_direction_length_diagnostics(comparator, position, n_obj))
    weights, _ = _read_declaration(comparator, "weights")
    diagnostics.extend(
        _length_diagnostic(
            _known_length(weights),
            component=comparator,
            attribute="weights",
            code="objective_count_mismatch",
            position=position,
            n_obj=n_obj,
        )
    )
    reference_points, _ = _read_declaration(comparator, "reference_points")
    shape, _ = _read_declaration(reference_points, "shape")
    dimensions = shape if isinstance(shape, tuple) else ()
    if len(dimensions) == 2:
        diagnostics.extend(
            _length_diagnostic(
                dimensions[1],
                component=comparator,
                attribute="reference point dimension",
                code="reference_points_dimension_mismatch",
                position=position,
                n_obj=n_obj,
            )
        )
    return tuple(diagnostics)


def _acquisition_diagnostics(
    part: _OptimizationPart, problem: object
) -> tuple[Diagnostic, ...]:
    n_obj, _ = _read_declaration(problem, "n_obj")
    return tuple(
        diagnostic
        for position in part.positions
        if _carries_role(part.tree[position], "acquisition")
        for diagnostic in _direction_length_diagnostics(
            part.tree[position], position, n_obj
        )
    )


def _evaluator_lifecycle_status(evaluator: object) -> bool | None:
    checker, error = _read_declaration(evaluator, "has_partial_lifecycle_override")
    if error is None and callable(checker):
        try:
            return bool(cast(Any, checker)())
        except Exception:
            return None
    methods = ("submit", "collect", "acknowledge")
    if any(not callable(getattr(evaluator, name, None)) for name in methods):
        return True
    return None


def _evaluator_diagnostics(evaluator: object | None) -> tuple[Diagnostic, ...]:
    if evaluator is None:
        return ()
    status = _evaluator_lifecycle_status(evaluator)
    if status is True:
        return (
            Diagnostic(
                severity=Severity.ERROR,
                code="inconsistent_evaluator_lifecycle",
                message=(
                    "submit(), collect(), and acknowledge() must be overridden "
                    "together."
                ),
                path=ContractPath(components=("evaluator",)),
                resolutions=(
                    "Override submit(), collect(), and acknowledge() together, or "
                    "inherit all three methods.",
                ),
            ),
        )
    if status is None:
        return (
            Diagnostic(
                severity=Severity.WARNING,
                code="cannot_verify_component_requirement",
                message=(
                    f"The lifecycle consistency of {type(evaluator).__name__} "
                    "cannot be verified because it does not provide a lifecycle "
                    "verification method."
                ),
                path=ContractPath(components=("evaluator",)),
                resolutions=(
                    "Ensure submit(), collect(), and acknowledge() implement one "
                    "consistent lifecycle.",
                ),
            ),
        )
    return ()


def _overrides_generation_end(handler: object) -> bool:
    declaring = [
        base for base in type(handler).__mro__ if "on_generation_end" in vars(base)
    ]
    return len(declaring) > 1


def _constraint_handler_diagnostics(problem: object) -> tuple[Diagnostic, ...]:
    handler, error = _read_declaration(problem, "handler")
    if (
        error is not None
        or handler is _MISSING
        or handler is None
        or not _overrides_generation_end(handler)
    ):
        return ()
    return (
        Diagnostic(
            severity=Severity.WARNING,
            code="constraint_handler_threshold_moves",
            message=(
                f"{type(handler).__name__} overrides on_generation_end, so its "
                "feasibility threshold moves during a run; the search-side "
                "relaxation is the comparator rule's eps_cv, written by "
                "EpsilonSchedule at the commit point, and does not follow it."
            ),
            path=ContractPath(components=("optimizer", "problem")),
            resolutions=(
                "Register EpsilonSchedule with Runtime.add_controller() to "
                "schedule the relaxation.",
                "Move the violation aggregation to Problem(cv_aggregator=...).",
            ),
        ),
    )


def _pymoo_constraint_rule_diagnostics(
    part: _OptimizationPart,
) -> tuple[Diagnostic, ...]:
    """Refuse a constraint rule a pymoo algorithm cannot rank with."""
    from saealib.algorithms.pymoo_algorithm import (
        PymooAlgorithm,
        _pymoo_rule_error,
        _pymoo_rule_supported,
    )

    if not any(
        isinstance(part.tree[position], PymooAlgorithm) for position in part.positions
    ):
        return ()
    comparator_position = part.root.child_attribute("comparator")
    comparator = part.tree.get(comparator_position)
    if comparator is None:
        return ()
    rule = getattr(comparator, "constraint_rule", None)
    if _pymoo_rule_supported(rule):
        return ()
    if rule is None:
        path = comparator_position
    else:
        try:
            path = part.tree.position_of(rule)
        except KeyError:
            path = comparator_position
    error = _pymoo_rule_error(rule)
    return (
        Diagnostic(
            severity=Severity.ERROR,
            code="pymoo_unsupported_constraint_rule",
            message=str(error),
            path=path,
            resolutions=("Use FeasibilityFirst or Penalty for a PymooAlgorithm run.",),
        ),
    )


def _component_checks(part: _OptimizationPart) -> tuple[Diagnostic, ...]:
    """Return the slot checks of one optimization part."""
    return (
        *_required_component_diagnostics(part),
        *_protocol_diagnostics(part),
    )


def _repair_diagnostics(
    part: _OptimizationPart, problem: object
) -> tuple[Diagnostic, ...]:
    """Refuse repair parts for a problem whose space is not vectors."""
    positions = _root_attribute_positions(part, "repair")
    if not positions:
        return ()
    space, error = _read_declaration(problem, "space")
    if error is not None or space is _MISSING or space is None:
        return ()
    representation, error = _read_declaration(space, "representation")
    if error is not None or representation is _MISSING or representation is None:
        return ()
    kind = getattr(representation, "kind", "unknown")
    if kind == "vector":
        return ()
    return tuple(
        Diagnostic(
            severity=Severity.ERROR,
            code="repair_requires_vector_space",
            message=(
                "repair= requires a vector space; this problem uses the "
                f"{kind!r} representation, which has no candidate repair."
            ),
            path=position,
            resolutions=(
                "Drop repair= for this problem, or use a vector space for the "
                "problem's variables.",
            ),
        )
        for position in positions
    )


def _problem_component_checks(
    part: _OptimizationPart, problem: object
) -> tuple[Diagnostic, ...]:
    """Return the problem-dependent component checks of one optimization part."""
    return (
        *_comparator_diagnostics(part, problem),
        *_pymoo_constraint_rule_diagnostics(part),
        *_acquisition_diagnostics(part, problem),
        *_repair_diagnostics(part, problem),
        *_constraint_handler_diagnostics(problem),
    )
