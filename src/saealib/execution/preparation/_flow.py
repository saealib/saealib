"""What reaches each component of one optimization, followed along the data flow."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from saealib.acquisition.base import _hands_on_channels
from saealib.component._declared import _UNKNOWN_CODE, _declaration_errors
from saealib.component.position import Position
from saealib.exceptions import ConfigurationError
from saealib.execution._optimization_parts import _carries_role, _OptimizationPart
from saealib.execution.preparation._common import (
    _MISSING,
    _declared_flag,
    _read_declaration,
)
from saealib.surrogate._prediction_meaning import _channel_read, _reads
from saealib.surrogate.manager import (
    _PREDICTS,
    CompositeSurrogateManager,
    SurrogateManager,
)
from saealib.surrogate.training_set import (
    ConstraintObjectiveSet,
    KNNConstraintObjectiveSet,
    TrainingSet,
)


@dataclass(frozen=True)
class _Reading:
    """One prediction channel and the acquisition function that reads it.

    ``present``, ``kind``, and ``uncertainty`` are ``None`` when not known.
    ``acquisition`` is ``None`` when no part of a nested composite reads the
    channel.
    """

    channel: str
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
    """Return the parts ``component`` holds by channel name, if it declares them."""
    parts, error = _read_declaration(component, attribute)
    return parts if error is None and isinstance(parts, Mapping) else None


def _predicts(manager: Any) -> Any:
    """Return what ``manager`` declares to predict, ``None`` if nothing usable."""
    if not isinstance(manager, SurrogateManager):
        return None
    try:
        return _PREDICTS.read(manager)
    except Exception:
        return None


def _providers(manager: Any) -> Mapping[str, Any] | None:
    """Return who provides each channel of ``manager``, if the names are known."""
    predicts = _predicts(manager)
    if isinstance(predicts, Mapping):
        return dict.fromkeys(predicts, manager)
    return _named(manager, "managers") if predicts is None else None


def _lacking_objective(manager: Any) -> Any:
    """Return a manager inside ``manager`` that has no objective channel."""
    providers = _providers(manager)
    if providers is None:
        return None
    if "objective" not in providers:
        return manager
    inner = providers["objective"]
    return None if inner is manager else _lacking_objective(inner)


def _uncertainty_of(
    provider: Any, channel: str = "objective"
) -> tuple[bool | None, str]:
    """Return whether ``provider`` gives uncertainty and which class says so."""
    declared, error = _read_declaration(provider, "provides_uncertainty")
    if isinstance(declared, Mapping):
        declared = declared.get(channel)
    if error is not None or (declared is not _MISSING and declared is not None):
        known = declared if isinstance(declared, bool) else None
        return known, type(provider).__name__
    surrogate, error = _read_declaration(provider, "surrogate")
    if error is None and surrogate is not _MISSING:
        declared, _ = _declared_flag(surrogate, "provides_uncertainty")
        return declared, type(surrogate).__name__
    managers = _named(provider, "managers")
    if managers is not None and "objective" in managers:
        return _uncertainty_of(managers["objective"])
    return None, type(provider).__name__


def _kind_of(manager: Any, channel: str = "objective") -> str | None:
    if not isinstance(manager, SurrogateManager):
        return None
    return manager._channel_kind(channel)


def _innermost(acquisition: Any) -> tuple[Any, tuple[str, ...]]:
    """Return who reads the channel handed to ``acquisition``.

    A composite hands on one channel under the name ``"objective"``, so a
    composite inside another one can only serve its part of that name. The other
    names are returned too.
    """
    unreachable: list[str] = []
    while _hands_on_channels(acquisition):
        parts = acquisition.acquisitions
        unreachable.extend(name for name in parts if name != "objective")
        acquisition = parts.get("objective")
    if _reads(acquisition) and _channel_read(acquisition) != "objective":
        unreachable.append(_channel_read(acquisition))
    return acquisition, tuple(unreachable)


def _reading(
    channel: str,
    acquisition: Any,
    manager: Any,
    *,
    kind_known: bool,
    unreachable: tuple[str, ...] = (),
) -> _Reading:
    kind = _kind_of(manager, channel) if kind_known else None
    named = _providers(manager)
    providers = {"objective": manager} if named is None else named
    if named is None and kind:
        providers = {channel: manager}
    if channel not in providers:
        return _Reading(
            channel,
            acquisition,
            manager,
            None if named is None else False,
            unreachable=unreachable,
        )
    provider = providers[channel]
    whole = provider is manager
    uncertainty, source = _uncertainty_of(provider, channel if whole else "objective")
    return _Reading(
        channel,
        acquisition,
        provider,
        True,
        None if whole else _lacking_objective(provider),
        kind,
        uncertainty,
        source,
        unreachable,
    )


def _readings(acquisition: Any, manager: Any, kind_known: bool) -> Iterator[_Reading]:
    """Yield every channel ``acquisition`` or a part of it reads from ``manager``."""
    parts = _named(acquisition, "acquisitions")
    if parts is None:
        reading = _reading(
            _channel_read(acquisition), acquisition, manager, kind_known=kind_known
        )
        if reading.present is not None:
            yield reading
        return
    if _hands_on_channels(acquisition):
        for name, part in parts.items():
            reader, unreachable = _innermost(part)
            yield _reading(
                name, reader, manager, kind_known=kind_known, unreachable=unreachable
            )
        return
    # How an evaluate of its own uses the parts is not known.
    for name, part in parts.items():
        yield _reading(name, part, manager, kind_known=False)
    whole = _reading(
        _channel_read(acquisition), acquisition, manager, kind_known=kind_known
    )
    if whole.present:
        yield whole


def _facts_of(part: _OptimizationPart) -> _Facts:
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
        beside = {
            role: tuple(
                at
                for at in _role_positions(part, role)
                if part.tree.parent_of(at) == owner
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
                    (at, tuple(_readings(part.tree[at], manager, kinds_known)))
                    for at in beside["acquisition"]
                ),
                beside["feedback"],
            )
        )
    return _Facts(tuple(flows), tuple(broken))


def _innermost_manager(manager: Any, channel: str) -> Any:
    """Return the manager that predicts ``channel``."""
    while isinstance(manager, CompositeSurrogateManager) and _predicts(manager) is None:
        manager, channel = manager.managers[channel], "objective"
    return manager


def _has_known_columns(manager: Any, channel: str) -> bool:
    """Return whether the number of columns of ``channel`` follows from its kind.

    What a manager with its own ``predict`` returns has any number of them.
    """
    return _predicts(_innermost_manager(manager, channel)) is None


def _has_one_column_per_constraint(manager: Any, channel: str) -> bool:
    """Return whether a bundled set builds the constraint values of ``channel``."""
    manager = _innermost_manager(manager, channel)
    own = type(manager.training_set)
    return own.build is TrainingSet.build and own._build in (
        ConstraintObjectiveSet._build,
        KNNConstraintObjectiveSet._build,
    )
