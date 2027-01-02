"""What reaches each component of one optimization, followed along the data flow."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from typing import Any

from saealib.acquisition.base import _hands_on_quantities
from saealib.component._declared import _UNKNOWN_CODE, _declaration_errors
from saealib.component.position import Position
from saealib.exceptions import ConfigurationError
from saealib.execution._optimization_parts import _carries_role, _OptimizationPart
from saealib.execution.preparation._declaration_helpers import (
    _read_declaration,
)
from saealib.surrogate._manager import (
    _PREDICTS,
    _predicts_declared,
    _quantity_walk,
)
from saealib.surrogate._prediction_meaning import _quantities, _quantity_read, _reads
from saealib.surrogate.training_set import (
    ArchiveObjective,
    ConstraintObjective,
    KNNConstraintObjective,
    KNNObjective,
    TrainingSet,
)


@dataclass(frozen=True)
class _Reading:
    """One prediction quantity and the acquisition function that reads it.

    ``present``, ``kind``, and ``uncertainty`` are ``None`` when not known.
    ``acquisition`` is ``None`` when no part of a nested composite reads the
    quantity.
    """

    quantity: str
    acquisition: Any
    provider: Any
    present: bool | None = True
    lacks_objective: Any = None
    kind: str | None = None
    uncertainty: bool | None = None
    uncertainty_from: str = ""
    # Names asked for inside a composite, where only "objective" is handed on.
    unreachable: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Flow:
    """A strategy, its surrogate manager, and everyone who reads the predictions."""

    position: Position
    strategy: Any
    manager_position: Position
    manager: Any
    kind: str | None
    readings: tuple[tuple[Position, tuple[_Reading, ...]], ...]
    feedback: tuple[Position, ...]


@dataclass(frozen=True)
class _Facts:
    flows: tuple[_Flow, ...]
    broken_declarations: tuple[tuple[Position, str, ConfigurationError], ...]


def _role_positions(part: _OptimizationPart, role: str) -> list[Position]:
    """Return the positions of the components that carry ``role``."""
    return [at for at in part.positions if _carries_role(part.tree[at], role)]


def _named(component: Any, attribute: str) -> Mapping[str, Any] | None:
    """Return the parts ``component`` holds by quantity name, if it declares them."""
    parts, error = _read_declaration(component, attribute)
    return parts if error is None and isinstance(parts, Mapping) else None


def _kind_of(manager: Any, quantity: str = "objective") -> str | None:
    return manager._quantity_kind(quantity)


def _innermost(acquisition: Any) -> tuple[Any, tuple[str, ...]]:
    """Return who reads the quantity handed to ``acquisition``.

    A composite hands on one quantity under the name ``"objective"``, so a
    composite inside another one can only serve its part of that name. The other
    names are returned too.
    """
    unreachable: list[str] = []
    while _hands_on_quantities(acquisition):
        parts = acquisition.acquisitions
        unreachable.extend(name for name in parts if name != "objective")
        acquisition = parts.get("objective")
    if _reads(acquisition) and _quantity_read(acquisition) != "objective":
        unreachable.append(_quantity_read(acquisition))
    return acquisition, tuple(unreachable)


def _all_constraints_computed(problem: Any) -> bool:
    constraints = tuple(getattr(problem, "constraints", None) or ())
    return bool(constraints) and all(
        getattr(constraint, "computed", False) for constraint in constraints
    )


def _reading(
    quantity: str,
    acquisition: Any,
    manager: Any,
    *,
    kind_known: bool,
    unreachable: tuple[str, ...] = (),
    problem: Any = None,
) -> _Reading:
    step = next(_quantity_walk(manager, quantity, kind_known=kind_known))
    reading = _Reading(
        quantity,
        acquisition,
        step.provider,
        step.present,
        step.lacks_objective,
        step.kind,
        step.uncertainty,
        step.uncertainty_from,
        unreachable,
    )
    if (
        problem is not None
        and quantity == "constraint"
        and _all_constraints_computed(problem)
    ):
        reading = replace(
            reading,
            provider=manager,
            present=True,
            lacks_objective=None,
            kind="constraint",
            uncertainty=True,
        )
    return reading


def _readings(
    acquisition: Any, manager: Any, kind_known: bool, problem: Any = None
) -> Iterator[_Reading]:
    """Yield every quantity ``acquisition`` or a part of it reads from ``manager``."""
    parts = _named(acquisition, "acquisitions")
    if parts is None:
        for quantity in _quantities(acquisition):
            reading = _reading(
                quantity,
                acquisition,
                manager,
                kind_known=kind_known,
                problem=problem,
            )
            if reading.present is not None or _reads(acquisition, quantity) != ():
                yield reading
        return
    if _hands_on_quantities(acquisition):
        for name, part in parts.items():
            reader, unreachable = _innermost(part)
            yield _reading(
                name,
                reader,
                manager,
                kind_known=kind_known,
                unreachable=unreachable,
                problem=problem,
            )
        return
    # How an evaluate of its own uses the parts is not known.
    for name, part in parts.items():
        yield _reading(name, part, manager, kind_known=False, problem=problem)
    quantity = _quantity_read(acquisition)
    if quantity in parts:
        whole = _reading(
            quantity, acquisition, manager, kind_known=kind_known, problem=problem
        )
        if whole.present:
            # Another part may be the one that needs the standard deviation.
            yield whole if len(parts) == 1 else replace(whole, uncertainty=True)


def _facts_of(part: _OptimizationPart, problem: Any = None) -> _Facts:
    """Follow the predictions of one optimization from the training set on."""
    broken = [
        (position, name, error)
        for role in ("training_set", "surrogate_manager", "acquisition")
        for position in _role_positions(part, role)
        for name, error in _declaration_errors(part.tree[position])
        # A warning says where an unreadable one of these is needed.
        if name not in ("requires_uncertainty", "provides_uncertainty")
        or error.code != _UNKNOWN_CODE
    ]
    kinds_known = not any(
        name in ("target_kind", _PREDICTS.name) for _, name, _ in broken
    )
    if kinds_known:
        for position in _role_positions(part, "surrogate_manager"):
            try:
                _kind_of(part.tree[position])
            except ConfigurationError as error:
                broken.append((position, _PREDICTS.name, error))
                kinds_known = False
    flows: list[_Flow] = []
    for position in _role_positions(part, "surrogate_manager"):
        owner = part.tree.parent_of(position)
        if owner is None or _carries_role(part.tree[owner], "surrogate_manager"):
            continue
        manager = part.tree[position]
        several = any(
            sum(part.tree.parent_of(at) == owner for at in _role_positions(part, role))
            > 1
            for role in ("surrogate_manager", "acquisition")
        )
        used = owner.child_attribute("surrogate_manager")
        read = owner.child_attribute("acquisition")
        beside = {
            role: tuple(
                at
                for at in _role_positions(part, role)
                if part.tree.parent_of(at) == owner
                and (
                    not several
                    or (position == used and (role == "feedback" or at == read))
                )
            )
            for role in ("acquisition", "feedback")
        }
        flows.append(
            _Flow(
                owner,
                part.tree[owner],
                position,
                manager,
                _kind_of(manager) if kinds_known else None,
                tuple(
                    (
                        at,
                        tuple(
                            _readings(
                                part.tree[at],
                                manager,
                                kinds_known,
                                problem=problem,
                            )
                        ),
                    )
                    for at in beside["acquisition"]
                ),
                beside["feedback"],
            )
        )
    return _Facts(tuple(flows), tuple(broken))


def _innermost_manager(manager: Any, quantity: str) -> Any:
    """Return the manager that predicts ``quantity``."""
    innermost = manager
    for step in _quantity_walk(manager, quantity, kind_known=False):
        innermost = step.manager
    return innermost


def _has_known_columns(manager: Any, quantity: str) -> bool:
    """Return whether the number of columns of ``quantity`` follows from its kind.

    What a manager with its own ``predict`` returns has any number of them.
    """
    return _predicts_declared(_innermost_manager(manager, quantity)) is None


def _has_one_column_per_constraint(manager: Any, quantity: str) -> bool:
    """Return whether a bundled set builds the constraint values of ``quantity``."""
    manager = _innermost_manager(manager, quantity)
    own = type(manager.training_set)
    return own.build is TrainingSet.build and own._build in (
        ConstraintObjective._build,
        KNNConstraintObjective._build,
    )


def _has_one_column_per_objective(manager: Any, quantity: str) -> bool:
    """Return whether a bundled set builds the objective values of ``quantity``."""
    manager = _innermost_manager(manager, quantity)
    own = type(manager.training_set)
    return own.build is TrainingSet.build and own._build in (
        ArchiveObjective._build,
        KNNObjective._build,
    )
