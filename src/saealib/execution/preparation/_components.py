"""Preparation checks for components, the evaluator, the problem and the tree."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sized
from typing import Any, cast

from saealib._component_names import _component_name
from saealib.component._access import (
    effective_reads,
    effective_writes,
    resolved_names,
)
from saealib.component._shared import _missing_shared_advice
from saealib.component.base import Component
from saealib.component.position import Attribute, Index, Key, Position
from saealib.diagnostics import ContractPath, Diagnostic, Severity
from saealib.exceptions import ValidationError
from saealib.execution._optimization_parts import (
    _carries_role,
    _OptimizationPart,
)
from saealib.execution.preparation._declaration_helpers import (
    _MISSING,
    _declaration,
    _read_declaration,
)
from saealib.execution.preparation._fidelity import _fidelity_checks
from saealib.execution.preparation._report import (
    _check_constraint_columns,
    _check_weights,
)
from saealib.problem.constraint import _feasible_intervals
from saealib.repair import Gradient

__all__ = ["_component_checks"]

# A root termination may be any callable, so it is not required to carry a role.
_ROOT_SLOTS = (
    "strategy",
    "initializer",
    "comparator",
    "repair",
    "violation_aggregator",
)
_STRATEGY_SLOTS = (
    "algorithm",
    "evaluation_planner",
    "feedback",
    "surrogate_manager",
    "acquisition",
)
_SLOT_ROLES = {
    "strategy": "strategy",
    "initializer": "initialization",
    "comparator": "comparator",
    "repair": "repair",
    "violation_aggregator": "violation_aggregator",
    "algorithm": "algorithm",
    "evaluation_planner": "evaluation_planner",
    "feedback": "feedback",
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
    for position in (part.root, part.root.child_attribute("strategy")):
        owner = part.tree.get(position)
        if owner is None:
            continue
        required, warning = _declaration(
            owner, position, "_required_children", "required child declaration"
        )
        if warning is not None:
            diagnostics.append(warning)
        for name in required:
            place = position.child_attribute(name)
            if part.tree.get(place) is not None:
                continue
            if name in _single_children(owner) and vars(owner).get(name) is not None:
                # The value is there, and the check of its form reports it.
                continue
            if _direct_positions(part.tree, position, name):
                continue
            diagnostics.append(_missing_component(name, place))
    return tuple(diagnostics)


def _protocol_diagnostic(
    component: Component, name: str, position: Position
) -> Diagnostic:
    return _role_mismatch(component, name, _SLOT_ROLES[name], position)


def _role_mismatch(
    component: Component, name: str, role: str, position: Position
) -> Diagnostic:
    return Diagnostic(
        severity=Severity.ERROR,
        code="component_protocol_mismatch",
        message=(
            f"{_component_name(component)} in the {name} position does not carry "
            f"the required {role!r} role."
        ),
        path=position,
        resolutions=(f"Place a component that carries the {role!r} role at {name}.",),
    )


def _root_attribute_positions(part: _OptimizationPart, name: str) -> list[Position]:
    """Return direct slot positions below ``part.root`` that name ``name``."""
    return _direct_positions(part.positions, part.root, name)


def _direct_positions(
    positions: Iterable[Position], owner: Position, name: str
) -> list[Position]:
    """Return the ``positions`` below ``owner`` at ``name``, also in a container."""
    found: list[Position] = []
    for position in positions:
        if position.parts[: len(owner.parts)] != owner.parts:
            continue
        remainder = position.parts[len(owner.parts) :]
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
            for position in _direct_positions(part.tree, strategy_position, name):
                component = part.tree[position]
                if not _carries_role(component, _SLOT_ROLES[name]):
                    diagnostics.append(_protocol_diagnostic(component, name, position))
    from saealib.comparator.constraint_rule import ConstraintRule

    for comparator_position in _root_attribute_positions(part, "comparator"):
        comparator = part.tree[comparator_position]
        rule = getattr(comparator, "constraint_rule", None)
        if rule is None:
            continue
        try:
            rule_position = part.tree.position_of(rule)
        except KeyError:
            continue
        if not isinstance(rule, ConstraintRule):
            diagnostics.append(
                Diagnostic(
                    severity=Severity.ERROR,
                    code="component_protocol_mismatch",
                    message=(
                        f"{_component_name(rule)} in the constraint_rule position "
                        "does not carry the required 'constraint_rule' role."
                    ),
                    path=rule_position,
                    resolutions=(
                        "Place a comparator.constraint_rule.ConstraintRule at "
                        "constraint_rule.",
                    ),
                )
            )
    return tuple(diagnostics)


def _is_slot(owner: Component, name: str) -> bool:
    """Return whether the slot checks cover an attribute of ``owner``."""
    return (name in _STRATEGY_SLOTS and _carries_role(owner, "strategy")) or (
        name in (*_ROOT_SLOTS, "termination") and _carries_role(owner, "optimization")
    )


def _empty_place(owner: Component, name: str, role: str, path: Position) -> Diagnostic:
    return Diagnostic(
        severity=Severity.ERROR,
        code="missing_required_component",
        message=(
            f"{_component_name(owner)}.{name} is empty, but it needs a component "
            f"with the {role!r} role."
        ),
        path=path,
        resolutions=(f"Provide a component with the {role!r} role.",),
    )


def _form_diagnostic(
    owner: Component, name: str, role: str, path: Position, value: Any, needed: str
) -> Diagnostic:
    return Diagnostic(
        severity=Severity.ERROR,
        code="component_protocol_mismatch",
        message=(
            f"{_component_name(owner)}.{name} holds a {_component_name(value)}, but it "
            f"needs {needed} with the {role!r} role."
        ),
        path=path,
        resolutions=(f"Provide {needed} with the {role!r} role.",),
    )


def _place_form_diagnostics(
    owner: Component, position: Position
) -> Iterator[Diagnostic]:
    """Report the declared places of one component that hold the wrong kind of value.

    A place holds one component, or a container of components when the class of the
    owner names the container type in ``_child_collections``.  The roles of the
    components themselves are checked at their own positions.
    """
    values = vars(owner)
    for name, role in _declared_places(owner).items():
        if name not in values:
            continue
        value, path = values[name], position.child_attribute(name)
        collection = getattr(type(owner), "_child_collections", {}).get(name)
        if value is None or (type(value) in (list, tuple, dict) and not value):
            if name not in getattr(type(owner), "_optional_children", ()):
                yield _empty_place(owner, name, role, path)
                continue
            if value is None:
                continue
        if collection is None:
            if not isinstance(value, Component):
                yield _form_diagnostic(owner, name, role, path, value, "one component")
        elif type(value) is not collection:
            yield _form_diagnostic(
                owner, name, role, path, value, f"a {collection.__name__} of components"
            )
        else:
            for key, item in value.items() if collection is dict else enumerate(value):
                if not isinstance(item, Component):
                    segment = Key(value=key) if collection is dict else Index(value=key)
                    yield _form_diagnostic(
                        owner,
                        name,
                        role,
                        Position(*path.parts, segment),
                        item,
                        "one component",
                    )


def _declared_places(owner: Component) -> Mapping[str, str]:
    """Return the attributes of a component whose class fixes their role."""
    roles = getattr(type(owner), "_child_roles", None)
    return roles if isinstance(roles, Mapping) else {}


def _single_children(owner: Component) -> tuple[str, ...]:
    """Return the slots whose reader takes one component, as its class declares."""
    return getattr(type(owner), "_single_children", ())


def _slot_form_diagnostics(part: _OptimizationPart) -> Iterator[Diagnostic]:
    """Report the slots of an optimization that need one component and hold another.

    A missing component is reported by the check of the required children.
    """
    for position in (part.root, part.root.child_attribute("strategy")):
        owner = part.tree.get(position)
        if owner is None:
            continue
        for name in _single_children(owner):
            value = vars(owner).get(name)
            if value is not None and not isinstance(value, Component):
                yield _form_diagnostic(
                    owner,
                    name,
                    _SLOT_ROLES[name],
                    position.child_attribute(name),
                    value,
                    "one component",
                )


def _child_role_diagnostics(part: _OptimizationPart) -> tuple[Diagnostic, ...]:
    """Check the children against the roles the class of their owner declares.

    ``_child_roles`` maps an attribute name to the role a component held there,
    directly or in a container, has to carry.  ``_child_collections`` maps the
    attributes that hold a container to its type; every other one holds one
    component.  An attribute cannot be empty unless ``_optional_children`` names it.
    """
    diagnostics: list[Diagnostic] = []
    for position in part.positions:
        diagnostics.extend(_place_form_diagnostics(part.tree[position], position))
        if position == part.root:
            continue
        owner_position = part.tree.parent_of(position)
        if owner_position is None:
            continue
        segment = position.parts[len(owner_position.parts)]
        if type(segment) is not Attribute:
            continue
        name = segment.name
        role = _declared_places(part.tree[owner_position]).get(name)
        if role is None:
            continue
        component = part.tree[position]
        if not _carries_role(component, role):
            diagnostics.append(_role_mismatch(component, name, role, position))
    return tuple(diagnostics)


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
                f"{_component_name(component)} {attribute} ({length}) does not "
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
    diagnostics: list[Diagnostic] = []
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
                    f"The lifecycle consistency of {_component_name(evaluator)} "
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


def _pymoo_constraint_rule_diagnostics(
    part: _OptimizationPart,
) -> tuple[Diagnostic, ...]:
    """Refuse a constraint rule a pymoo algorithm cannot rank with."""
    from saealib.algorithm._pymoo_algorithm import (
        Pymoo,
        _pymoo_rule_error,
        _pymoo_rule_supported,
    )

    if not any(isinstance(part.tree[position], Pymoo) for position in part.positions):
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
            resolutions=(
                "Use comparator.constraint_rule.FeasibilityFirst or "
                "comparator.constraint_rule.Penalty for an algorithm.Pymoo run.",
            ),
        ),
    )


def _component_checks(part: _OptimizationPart) -> tuple[Diagnostic, ...]:
    """Return the slot checks of one optimization part."""
    return (
        *_required_component_diagnostics(part),
        *_protocol_diagnostics(part),
        *_slot_form_diagnostics(part),
        *_child_role_diagnostics(part),
        *_shared_value_diagnostics(part),
        *_fidelity_checks(part),
    )


def _access_declaration(
    component: Component, attribute: str, position: Position
) -> tuple[tuple[str, ...], Diagnostic | None]:
    """Return one resolved read or write declaration or its refusal."""
    try:
        names = resolved_names(component, attribute)
    except Exception as error:
        reason = f"cannot be read ({type(error).__name__}: {error})"
    else:
        return names, None
    return (), Diagnostic(
        severity=Severity.ERROR,
        code="unknown_declared_value",
        message=f"{_component_name(component)}.{attribute} {reason}",
        path=position,
        resolutions=(
            f"Set {attribute} to a tuple of dotted names, or make its property "
            "return one.",
        ),
    )


def _shared_value_diagnostics(part: _OptimizationPart) -> tuple[Diagnostic, ...]:
    """Check shared-value declarations against the optimization's start values."""
    root = part.tree[part.root]
    given = getattr(root, "_shared_values", None)
    if not isinstance(given, Mapping):
        given = {}
    found: list[Diagnostic] = []
    for position in part.positions:
        component = part.tree[position]
        reads, reads_error = _access_declaration(component, "reads", position)
        writes, writes_error = _access_declaration(component, "writes", position)
        for error in (reads_error, writes_error):
            if error is not None:
                found.append(error)
        if reads_error is not None or writes_error is not None:
            continue
        for path_name in dict.fromkeys((*reads, *writes)):
            if not path_name.startswith("shared."):
                continue
            name = path_name[7:]
            if name in given:
                continue
            advice, resolutions = _missing_shared_advice(root, name)
            found.append(
                Diagnostic(
                    severity=Severity.ERROR,
                    code="unknown_shared_value",
                    message=(
                        f"{_component_name(component)} uses the shared value "
                        f"{name!r}, and the optimization has no start value for "
                        f"it; {advice}"
                    ),
                    path=position,
                    resolutions=(
                        *resolutions,
                        f"Or remove {name!r} from the component's shared declaration.",
                    ),
                )
            )
        shared_reads = [name[7:] for name in reads if name.startswith("shared.")]
        shared_writes = [name[7:] for name in writes if name.startswith("shared.")]
        if not shared_reads and not shared_writes:
            continue
        parts: list[str] = []
        if shared_reads:
            parts.append(
                "reads " + ", ".join(f"'shared.{name}'" for name in shared_reads)
            )
        if shared_writes:
            parts.append(
                "writes " + ", ".join(f"'shared.{name}'" for name in shared_writes)
            )
        found.append(
            Diagnostic(
                severity=Severity.INFO,
                code="shared_access",
                message=f"{_component_name(component)} {'; '.join(parts)}",
                path=position,
                resolutions=(),
            )
        )
    return tuple(found)


def _archive_diagnostics(
    part: _OptimizationPart, problem: object
) -> tuple[Diagnostic, ...]:
    """Validate declared named archives and report who accesses each one."""
    from saealib.component._access import resolved_names
    from saealib.component._archives import (
        LIBRARY_ARCHIVES,
        archive_declarations,
    )

    del problem
    try:
        writers, readers = archive_declarations(part)
    except Exception:
        return ()
    found: list[Diagnostic] = []
    for name in LIBRARY_ARCHIVES:
        for position in writers.get(name, ()):
            component = part.tree[position]
            found.append(
                Diagnostic(
                    severity=Severity.ERROR,
                    code="reserved_archive_name",
                    message=(
                        f"{_component_name(component)} writes the library archive "
                        f"'archives.{name}'; only the library writes "
                        f"{', '.join(LIBRARY_ARCHIVES)}"
                    ),
                    path=position,
                    resolutions=(
                        f"Remove 'archives.{name}' from writes; read it instead "
                        "if the component needs its rows.",
                    ),
                )
            )
    for name, positions in readers.items():
        if name in LIBRARY_ARCHIVES or name in writers:
            continue
        for position in positions:
            component = part.tree[position]
            found.append(
                Diagnostic(
                    severity=Severity.ERROR,
                    code="missing_archive_writer",
                    message=(
                        f"{_component_name(component)} reads archives.{name}, but "
                        "the optimization has no writer for it; add a writer "
                        f"declaring 'archives.{name}' in writes on the component "
                        "that replaces it"
                    ),
                    path=position,
                    resolutions=(
                        f"Add 'archives.{name}' to the writes declaration of the "
                        "component that owns the archive.",
                    ),
                )
            )
    for position in part.positions:
        component = part.tree[position]
        try:
            reads = [
                name[9:]
                for name in resolved_names(component, "reads")
                if name.startswith("archives.")
            ]
            writes = [
                name[9:]
                for name in resolved_names(component, "writes")
                if name.startswith("archives.")
            ]
        except Exception:
            continue
        if not reads and not writes:
            continue
        parts: list[str] = []
        if reads:
            parts.append("reads " + ", ".join(f"'archives.{name}'" for name in reads))
        if writes:
            parts.append("writes " + ", ".join(f"'archives.{name}'" for name in writes))
        found.append(
            Diagnostic(
                severity=Severity.INFO,
                code="archive_access",
                message=f"{_component_name(component)} {'; '.join(parts)}",
                path=position,
                resolutions=(),
            )
        )
    return tuple(found)


def _evaluation_column_diagnostics(
    part: _OptimizationPart, problem: object
) -> tuple[Diagnostic, ...]:
    """Refuse declared columns whose names belong to the evaluations archive."""
    from saealib.execution._step_execution import _EVALUATION_COLUMNS

    found: list[Diagnostic] = []
    for position in part.positions:
        component: Any = part.tree[position]
        if not callable(getattr(component, "get_required_attrs", None)):
            continue
        try:
            declared = component.get_required_attrs(problem)
            names = [attribute.name for attribute in declared]
        except Exception:
            continue
        for name in dict.fromkeys(names):
            if name not in _EVALUATION_COLUMNS:
                continue
            found.append(
                Diagnostic(
                    severity=Severity.ERROR,
                    code="reserved_column_name",
                    message=(
                        f"{_component_name(component)} declares the column {name!r}, "
                        "which the library evaluations archive uses; choose "
                        "another name"
                    ),
                    path=position,
                    resolutions=(
                        "Rename the declared column to a name the evaluations "
                        "archive does not use.",
                    ),
                )
            )
    return tuple(found)


def _repair_diagnostics(
    part: _OptimizationPart, problem: object
) -> tuple[Diagnostic, ...]:
    """Refuse repair for a non-vector space or unusable constraint intervals."""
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
    if kind != "vector":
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
    return _repair_interval_diagnostics(part, problem)


def _repair_interval_diagnostics(
    part: _OptimizationPart, problem: object
) -> tuple[Diagnostic, ...]:
    """Refuse repair parts whose constraints have unusable feasible intervals."""
    constraints = getattr(problem, "constraints", None) or ()
    from saealib.problem._problem import _integer_only_problem

    integer_only = _integer_only_problem(problem)
    found: list[Diagnostic] = []
    for position in part.positions:
        if not isinstance(part.tree[position], Gradient):
            continue
        if integer_only:
            found.append(
                Diagnostic(
                    severity=Severity.ERROR,
                    code="gradient_repair_integer_only",
                    message=(
                        "repair.Gradient cannot repair an integer-only problem: "
                        "constraint functions receive integer arrays and "
                        "finite-difference gradients need fractional perturbations."
                    ),
                    path=position,
                    resolutions=(
                        "Drop repair.Gradient, or use continuous variables for the "
                        "problem.",
                    ),
                )
            )
            continue
        if not constraints:
            continue
        try:
            for constraint in constraints:
                _feasible_intervals(constraint)
        except ValidationError as error:
            found.append(
                Diagnostic(
                    severity=Severity.ERROR,
                    code="invalid_constraint_intervals",
                    message=str(error),
                    path=position,
                    resolutions=(
                        "Fix the constraint's feasible_intervals() so it agrees "
                        "with violation_from_value().",
                    ),
                )
            )
    return tuple(found)


def _max_fe_diagnostics(
    part: _OptimizationPart, problem: object
) -> tuple[Diagnostic, ...]:
    """Check progress.max_fe declarations and an unknown evaluation bound."""
    from saealib.termination import _known_max_fe

    known = _known_max_fe(getattr(part.tree[part.root], "termination", None), problem)
    found: list[Diagnostic] = []
    for position in part.positions:
        component = part.tree[position]
        try:
            reads = effective_reads(component)
        except Exception:
            continue
        if ("progress.max_fe" in reads or "progress.ratio" in reads) and known is None:
            found.append(
                Diagnostic(
                    severity=Severity.ERROR,
                    code="unknown_max_fe",
                    message=(
                        f"{_component_name(component)} reads max_fe, and the "
                        "optimization's evaluation bound is unknown; add "
                        "max_fe(...) to the termination or set hard_max_fe on the "
                        "problem"
                    ),
                    path=position,
                    resolutions=(
                        "Add max_fe(...) to the termination, or set hard_max_fe "
                        "on the problem.",
                    ),
                )
            )
    return tuple(found)


def _access_declaration_diagnostics(
    part: _OptimizationPart, problem: object
) -> tuple[Diagnostic, ...]:
    """Validate reads and writes and warn about detectable missing declarations."""
    from saealib.execution.preparation._access_audit import audit_component_access

    del problem
    found: list[Diagnostic] = []
    for position in part.positions:
        component = part.tree[position]
        for attribute in ("reads", "writes"):
            _, error = _access_declaration(component, attribute, position)
            if error is not None:
                found.append(error)
        try:
            reads = effective_reads(component)
            writes = effective_writes(component)
        except Exception:
            continue
        missing_reads, missing_writes = audit_component_access(component, reads, writes)
        if missing_reads:
            names = ", ".join(repr(name) for name in missing_reads)
            found.append(
                Diagnostic(
                    severity=Severity.WARNING,
                    code="missing_access_declaration",
                    message=(
                        f"{_component_name(component)} uses {names} without "
                        "declaring it in reads or writes"
                    ),
                    path=position,
                    resolutions=(
                        f"Add the name(s) to reads = {(*reads, *missing_reads)!r} "
                        "on the class.",
                    ),
                )
            )
        if missing_writes:
            names = ", ".join(repr(name) for name in missing_writes)
            found.append(
                Diagnostic(
                    severity=Severity.WARNING,
                    code="missing_access_declaration",
                    message=(
                        f"{_component_name(component)} assigns {names} without "
                        "declaring it in writes"
                    ),
                    path=position,
                    resolutions=(
                        f"Add the name(s) to writes = {(*writes, *missing_writes)!r} "
                        "on the class.",
                    ),
                )
            )
    return tuple(found)


def _problem_component_checks(
    part: _OptimizationPart, problem: object
) -> tuple[Diagnostic, ...]:
    """Return the problem-dependent component checks of one optimization part."""
    return (
        *_comparator_diagnostics(part, problem),
        *_pymoo_constraint_rule_diagnostics(part),
        *_check_weights(part, problem),
        *_check_constraint_columns(part, problem),
        *_repair_diagnostics(part, problem),
        *_access_declaration_diagnostics(part, problem),
        *_archive_diagnostics(part, problem),
    )
