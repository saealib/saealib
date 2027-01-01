"""Preparation checks for surrogate managers that declare targets."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np

from saealib._component_names import _component_name
from saealib.diagnostics import Diagnostic, Severity
from saealib.execution._optimization_parts import _carries_role, _OptimizationPart


class _TargetInfo(NamedTuple):
    name: str
    levels: Any = None


def _diagnostic(
    code: str,
    message: str,
    path: Any,
    *,
    severity: Severity = Severity.ERROR,
    related: tuple[Any, ...] = (),
    resolutions: tuple[str, ...] = (),
) -> Diagnostic:
    return Diagnostic(
        severity=severity,
        code=code,
        message=message,
        path=path,
        related=related,
        resolutions=resolutions,
    )


def _feature_width(part: _OptimizationPart, problem: Any) -> int | None:
    from saealib.execution.preparation._declaration_helpers import _strategy_component

    space = getattr(problem, "space", None)
    found = _strategy_component(part)
    strategy = None if found is None else found[1]
    encoder = None if strategy is None else getattr(strategy, "feature_encoder", None)
    if encoder is None and space is not None:
        services = getattr(space, "services", None)
        getter = getattr(services, "get", None)
        if callable(getter):
            encoder = getter("FeatureEncoder")
    if encoder is None and space is not None:
        from saealib.execution._composition_defaults import _feature_encoder_default

        found = _feature_encoder_default(space)
        if found is not None:
            encoder = found[0]
    if encoder is not None:
        sample = getattr(space, "sample", None)
        encode = getattr(encoder, "encode", None)
        if callable(sample) and callable(encode):
            try:
                shaped = np.asarray(encode(sample(0)))
            except Exception:
                shaped = None
            if shaped is not None and shaped.ndim == 2:
                return int(shaped.shape[1])
    return None


def _declarations_of(component: Any) -> tuple[Any, ...] | None:
    value = getattr(component, "_target_declarations", None)
    return value if isinstance(value, tuple) else None


def _missing_quantity_diagnostics(
    part: _OptimizationPart,
    position: Any,
    component: Any,
    missing: set[str],
    problem: Any = None,
) -> list[Diagnostic]:
    from saealib.execution.preparation._flow import _facts_of

    if not missing:
        return []
    found: list[Diagnostic] = []
    seen: set[tuple[Any, str]] = set()
    for flow in _facts_of(part, problem).flows:
        if flow.manager_position != position:
            continue
        for path, readings in flow.readings:
            for reading in readings:
                key = (path, reading.quantity)
                if reading.quantity not in missing or key in seen:
                    continue
                seen.add(key)
                found.append(
                    _diagnostic(
                        "missing_acquisition_quantity",
                        f"{_component_name(part.tree[path])} requires prediction "
                        f"quantity {reading.quantity!r}, but "
                        f"{_component_name(component)} does not provide it.",
                        path,
                        related=(position,),
                        resolutions=(
                            f"Provide prediction quantity {reading.quantity!r}, or "
                            "choose targets that include it.",
                        ),
                    )
                )
    return found


def _selection_diagnostics(component: Any, position: Any) -> list[Diagnostic]:
    rows = getattr(component, "rows", None)
    scope = getattr(component, "fit_scope", None)
    if rows is None or scope is None:
        return []
    found: list[Diagnostic] = []
    if getattr(rows, "needs_candidates", False) and getattr(scope, "one_fit", False):
        found.append(
            _diagnostic(
                "rows_need_candidates",
                f"{_component_name(rows)} needs candidates; give "
                'fit_scope="candidate" or use rows centered on the population.',
                position,
                resolutions=(
                    'Set fit_scope="candidate", or use Nearest with '
                    'around="population".',
                ),
            )
        )
    if getattr(rows, "selects_all", False) and not getattr(scope, "one_fit", False):
        found.append(
            _diagnostic(
                "all_rows_with_candidate",
                f"{_component_name(rows)} selects every row for each candidate; "
                'use fit_scope="shared" or a local row selector.',
                position,
                severity=Severity.WARNING,
                resolutions=(
                    'Set fit_scope="shared", or choose a row selector that limits '
                    "the rows.",
                ),
            )
        )
    return found


def _diagnostic_from_fit_decision(
    decision: Any,
    surrogate: Any,
    items: tuple[_TargetInfo, ...],
    position: Any,
) -> Diagnostic | None:
    text = ", ".join(item.name for item in items)
    if decision.kind in ("accepted", "fallback"):
        return None
    if decision.kind == "error":
        error = decision.error
        return _diagnostic(
            "check_fit_error",
            f"{_component_name(surrogate)}.check_fit failed for {text}: "
            f"{type(error).__name__}: {error}",
            position,
            resolutions=("Return True, a reason string, or None from check_fit().",),
        )
    if decision.kind == "refused":
        return _diagnostic(
            "check_fit_refused",
            f"{_component_name(surrogate)} cannot fit {text}: {decision.reason}",
            position,
            resolutions=(
                "Choose a surrogate that supports these target columns, or "
                "change targets.",
            ),
        )
    return _diagnostic(
        "invalid_check_fit_answer",
        "surrogate.Surrogate.check_fit: expected True, a non-empty reason string, "
        f"or None, got {decision.answer!r}.",
        position,
        resolutions=(
            "Return True, a non-empty reason string, or None from check_fit().",
        ),
    )


def _fit_diagnostic(
    surrogate: Any,
    items: tuple[_TargetInfo, ...],
    n_features: int | None,
    position: Any,
) -> Diagnostic | None:
    from saealib.surrogate.manager import _check_fit_targets

    decision = _check_fit_targets(
        surrogate, items, (), n_features, allow_fallback=False
    )
    return _diagnostic_from_fit_decision(decision, surrogate, items, position)


def _learnable_constraints(problem: Any) -> list[Any]:
    from saealib.surrogate.training_set import _learned_constraint_indices

    constraints = tuple(getattr(problem, "constraints", None) or ())
    return [constraints[index] for index in _learned_constraint_indices(problem)]


def _manager_learns_constraints(component: Any, problem: Any) -> bool | None:
    declarations = _declarations_of(component)
    if declarations is not None:
        return any(spec.quantity_name == "constraint" for spec in declarations)
    from saealib.surrogate._manager import (
        _FROM_TRAINING_SET,
        _PREDICTS,
    )
    from saealib.surrogate._prediction import _SCORE_TARGET
    from saealib.surrogate.manager import Composite
    from saealib.surrogate.training_set import _target_kind_of

    if isinstance(component, Composite):
        results = [
            _manager_learns_constraints(child, problem)
            for child in component.managers.values()
        ]
        if any(result is True for result in results):
            return True
        if any(result is None for result in results):
            return None
        return False
    training_set = getattr(component, "training_set", None)
    if training_set is not None:
        try:
            kind = _target_kind_of(training_set)
        except Exception:
            return None
        if kind == "constraint":
            return True
        if kind == _SCORE_TARGET:
            return bool(getattr(training_set, "learns_constraints", False))
        return False
    try:
        stated = _PREDICTS.read(component)
    except Exception:
        return None
    if isinstance(stated, str):
        if stated == _FROM_TRAINING_SET:
            return None
        if stated == "constraint":
            return True
        if stated == "unknown":
            return None
        return False
    if isinstance(stated, Mapping):
        kinds = list(stated.values())
        if any(kind == "constraint" for kind in kinds):
            return True
        if any(kind == _FROM_TRAINING_SET for kind in kinds):
            return None
        if all(kind in ("objective", "score") for kind in kinds):
            return False
        return None
    return None


def _targeted_checks(part: _OptimizationPart, problem: Any) -> tuple[Diagnostic, ...]:
    found: list[Diagnostic] = []
    for position in part.positions:
        component = part.tree[position]
        if not _carries_role(component, "surrogate_manager"):
            continue
        parent = part.tree.parent_of(position)
        if parent is not None and _carries_role(part.tree[parent], "surrogate_manager"):
            if _declarations_of(component) is not None:
                found.append(
                    _diagnostic(
                        "unsupported_surrogate_targets",
                        f"{_component_name(component)} with targets is not supported "
                        f"inside {_component_name(part.tree[parent])} yet.",
                        position,
                        resolutions=(
                            "Use the manager with targets directly, or keep "
                            "training_set for a composite child.",
                        ),
                    )
                )
            continue
        if _learnable_constraints(problem) and (
            _manager_learns_constraints(component, problem) is False
        ):
            found.append(
                _diagnostic(
                    "constraints_not_learned",
                    f"{_component_name(component)} does not learn the problem's "
                    "constraints; an explicit manager is used as configured. The "
                    "default manager learns the objective and all constraints.",
                    position,
                    severity=Severity.WARNING,
                    resolutions=(
                        "Add 'g' to targets, use a constraint training set, or omit "
                        "surrogate to use the default manager.",
                    ),
                )
            )
        declarations = _declarations_of(component)
        if declarations is None:
            continue
        from saealib.surrogate.manager import (
            _columns_for_specs,
            _target_quantity_counts,
        )

        columns = _columns_for_specs(declarations, problem)
        counts = _target_quantity_counts(component, problem)
        if not columns and not any(count > 0 for count in counts.values()):
            found.append(
                _diagnostic(
                    "empty_targets",
                    f"{_component_name(component)} targets "
                    f"{list(getattr(component, 'targets', ()))!r} select no "
                    "columns for this problem.",
                    position,
                    resolutions=(
                        "Choose targets that the problem provides, or use "
                        "training_set instead.",
                    ),
                )
            )
            continue
        missing_quantities = {name for name, count in counts.items() if count == 0}
        found.extend(
            _missing_quantity_diagnostics(
                part, position, component, missing_quantities, problem
            )
        )
        found.extend(_selection_diagnostics(component, position))
        if not columns:
            continue
        from saealib.surrogate.manager import (
            _allows_constraint_fallback,
            _target_decision,
        )

        surrogate = getattr(component, "surrogate", None)
        if surrogate is None:
            continue
        n_features = _feature_width(part, problem)
        items = tuple(_TargetInfo(column.name) for column in columns)
        objective_items = tuple(
            _TargetInfo(column.name)
            for column in columns
            if column.quantity_name == "objective"
        )
        constraint_items = tuple(
            _TargetInfo(column.name)
            for column in columns
            if column.quantity_name == "constraint"
        )
        decision = _target_decision(
            surrogate,
            columns,
            n_features,
            allow_fallback=_allows_constraint_fallback(component),
        )
        diagnostic = _diagnostic_from_fit_decision(decision, surrogate, items, position)
        if decision.fallback and objective_items and constraint_items:
            from saealib.surrogate.manager import _CONSTRAINT_FALLBACK_ADVICE

            found.append(
                _diagnostic(
                    "constraint_learning_fallback",
                    f"{_component_name(component)} cannot learn the problem's "
                    f"constraints with {_component_name(surrogate)}: "
                    f"{decision.reason}. Learning objective values only. "
                    f"{_CONSTRAINT_FALLBACK_ADVICE}",
                    position,
                    severity=Severity.WARNING,
                    resolutions=(_CONSTRAINT_FALLBACK_ADVICE,),
                )
            )
            found.extend(
                _missing_quantity_diagnostics(
                    part, position, component, {"constraint"}, problem
                )
            )
            continue
        if diagnostic is not None:
            found.append(diagnostic)
            continue
        objective_items = tuple(
            _TargetInfo(column.name)
            for column in columns
            if column.quantity.accuracy_target
        )
        if (
            objective_items
            and len(objective_items) != len(items)
            and getattr(component, "accuracy_evaluator", None) is not None
        ):
            diagnostic = _fit_diagnostic(
                surrogate, objective_items, n_features, position
            )
            if diagnostic is not None:
                found.append(diagnostic)
    return tuple(found)
