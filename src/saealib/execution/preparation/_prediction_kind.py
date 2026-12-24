"""Refuse labels, ranks, and constraint values where objective values are needed."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any, TypeGuard

from saealib.acquisition._weights import _validate_weights
from saealib.acquisition.base import CompositeAcquisition
from saealib.component._declared import _check_component_declarations
from saealib.diagnostics import Diagnostic, Severity
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution._optimization_parts import _carries_role, _OptimizationPart
from saealib.execution.preparation._common import _read_declaration
from saealib.execution.preparation._uncertainty import _channels, _role_positions
from saealib.surrogate._prediction_meaning import (
    _KIND_NAMES,
    _WORKING_PAIRS,
    _acquisition_mismatch,
    _declares,
    _mismatch_message,
)
from saealib.surrogate.manager import (
    CompositeSurrogateManager,
    PairwiseSurrogateManager,
    SurrogateManager,
)
from saealib.surrogate.prediction import (
    _CONSTRAINT_TARGET,
    _OBJECTIVE_TARGET,
    _SCORE_TARGET,
)
from saealib.surrogate.training_set import (
    ConstraintObjectiveSet,
    KNNConstraintObjectiveSet,
    TrainingSet,
    _target_kind_of,
)

_PAIRWISE_PAIR = (
    "For example, use PreSelectionStrategy or IndividualBasedStrategy with its "
    "default feedback builder and WinRateAcquisition."
)


def _other_kind(manager: object, channel: str = "objective") -> str | None:
    """Return what ``channel`` holds when that is known not to be objectives."""
    if not isinstance(manager, SurrogateManager):
        return None
    kind = manager._channel_kind(channel)
    return kind if kind in _KIND_NAMES else None


def _working_pair(manager: object, kind: str) -> str:
    if isinstance(manager, PairwiseSurrogateManager):
        return _PAIRWISE_PAIR
    return _WORKING_PAIRS[kind]


def _channel_readers(
    acquisition: object, channel: str | None = None
) -> Iterator[tuple[str, object]]:
    """Yield the manager's channel and the acquisition for everyone who reads one.

    A composite hands each child one channel under the name ``"objective"``, so
    the children of a nested composite read the channel chosen for it.
    """
    if (
        isinstance(acquisition, CompositeAcquisition)
        and type(acquisition).evaluate is CompositeAcquisition.evaluate
        and isinstance(acquisition.acquisitions, Mapping)
    ):
        for name, child in acquisition.acquisitions.items():
            if channel is None:
                yield from _channel_readers(child, name)
            elif name == "objective":
                yield from _channel_readers(child, channel)
        return
    yield channel or "objective", acquisition


def _unknown_target_kinds(part: _OptimizationPart) -> list[Diagnostic]:
    """Return an ERROR for every training set without a known target kind."""
    diagnostics: list[Diagnostic] = []
    for position in _role_positions(part, "training_set"):
        try:
            _check_component_declarations(part.tree[position])
            _target_kind_of(part.tree[position])
        except (ConfigurationError, ValidationError) as error:
            diagnostics.append(
                Diagnostic(
                    severity=Severity.ERROR,
                    code=getattr(error, "code", None) or "unknown_target_kind",
                    message=str(error),
                    path=position,
                    resolutions=("Set target_kind to one of the three values.",),
                )
            )
    return diagnostics


def _weights_diagnostics(
    part: _OptimizationPart, problem: object
) -> tuple[Diagnostic, ...]:
    """Return an ERROR for weights that are no importance of what they weigh.

    There is one weight per objective, or per constraint on a channel trained by
    a bundled set of constraint values. The number of columns of any other
    channel is not known in advance.
    """
    n_obj, _ = _read_declaration(problem, "n_obj")
    n_constraints, _ = _read_declaration(problem, "n_constraints")
    diagnostics: list[Diagnostic] = []

    def refuse(position, code, message, unit="objective"):
        diagnostics.append(
            Diagnostic(
                severity=Severity.ERROR,
                code=code,
                message=message,
                path=position,
                resolutions=(f"Pass one finite, non-negative weight per {unit}.",),
            )
        )

    for position in _role_positions(part, "acquisition"):
        acquisition = part.tree[position]
        if _weighs_objectives(acquisition):
            try:
                _validate_weights(acquisition, acquisition.weights)
            except ValidationError as error:
                refuse(position, "invalid_acquisition_weights", str(error))
    if diagnostics:
        return tuple(diagnostics)
    for manager_position in _role_positions(part, "surrogate_manager"):
        manager = part.tree[manager_position]
        owner = part.tree.parent_of(manager_position)
        if owner is None or not isinstance(manager, SurrogateManager):
            continue
        for position in _role_positions(part, "acquisition"):
            if part.tree.parent_of(position) != owner:
                continue
            for channel, acquisition in _channel_readers(part.tree[position]):
                if not _weighs_objectives(acquisition) or acquisition.weights is None:
                    continue
                count = len(acquisition.weights)
                kind = manager._channel_kind(channel)
                if _acquisition_mismatch(acquisition, kind) is not None:
                    continue
                if kind in (_OBJECTIVE_TARGET, _SCORE_TARGET):
                    unit, name, expected = "objective", "n_obj", n_obj
                elif kind == _CONSTRAINT_TARGET and _has_one_column_per_constraint(
                    manager, channel
                ):
                    unit, name, expected = "constraint", "n_constraints", n_constraints
                else:
                    continue
                if isinstance(expected, int) and count != expected:
                    refuse(
                        position,
                        f"{unit}_count_mismatch",
                        f"{type(acquisition).__name__} weights ({count}) does not "
                        f"match problem.{name} ({expected}).",
                        unit,
                    )
    return tuple(diagnostics)


def _has_one_column_per_constraint(manager: Any, channel: str) -> bool:
    """Return whether a bundled set builds the constraint values of ``channel``."""
    while isinstance(manager, CompositeSurrogateManager):
        manager, channel = manager.managers[channel], "objective"
    own = type(manager.training_set)
    return own.build is TrainingSet.build and own._build in (
        ConstraintObjectiveSet._build,
        KNNConstraintObjectiveSet._build,
    )


def _weighs_objectives(acquisition: Any) -> TypeGuard[Any]:
    return hasattr(acquisition, "weights") and _declares(
        acquisition, "_weighs_objectives", ("evaluate", "score")
    )


def _check_prediction_kind(part: _OptimizationPart) -> tuple[Diagnostic, ...]:
    """Return an ERROR for every reader of objective values that gets others."""
    from saealib.strategies.gb import GenerationBasedStrategy
    from saealib.strategies.ib import (
        IndividualBasedStrategy,
        _needs_every_candidate,
        _unevaluated_rows_message,
    )

    diagnostics = _unknown_target_kinds(part)
    if diagnostics:
        return tuple(diagnostics)
    for manager_position in _role_positions(part, "surrogate_manager"):
        owner_position = part.tree.parent_of(manager_position)
        if owner_position is None:
            continue
        manager = part.tree[manager_position]
        owner = part.tree[owner_position]
        if _carries_role(owner, "surrogate_manager"):
            continue

        def refuse(position, reads, provider, kind, *, related=manager_position):
            resolution = _working_pair(provider, kind)
            diagnostics.append(
                Diagnostic(
                    severity=Severity.ERROR,
                    code="prediction_kind_mismatch",
                    message=_mismatch_message(
                        reads, type(provider).__name__, kind, resolution
                    ),
                    path=position,
                    related=(related,),
                    resolutions=(resolution,),
                )
            )

        kind = _other_kind(manager)
        if kind is not None:
            if isinstance(owner, GenerationBasedStrategy) and owner.gen_ctrl > 0:
                refuse(
                    owner_position,
                    f"{type(owner).__name__} with gen_ctrl > 0 selects survivors by "
                    "predicted objective values",
                    manager,
                    kind,
                )
            if (
                isinstance(owner, IndividualBasedStrategy)
                and _needs_every_candidate(owner)
                and owner._leaves_candidates_unevaluated()
            ):
                message = _unevaluated_rows_message(owner.algorithm)
                diagnostics.append(
                    Diagnostic(
                        severity=Severity.ERROR,
                        code="prediction_kind_mismatch",
                        message=message,
                        path=owner_position,
                        related=(manager_position,),
                        resolutions=(message[message.index("Evaluate every") :],),
                    )
                )
            for position in _role_positions(part, "feedback"):
                builder = part.tree[position]
                if part.tree.parent_of(position) == owner_position and _declares(
                    builder, "_requires_predictions", ("build",)
                ):
                    refuse(
                        position,
                        f"{type(builder).__name__} feeds predicted objective values "
                        "back",
                        manager,
                        kind,
                    )
        providers, _ = _channels(manager, "managers")
        for position in _role_positions(part, "acquisition"):
            if part.tree.parent_of(position) != owner_position:
                continue
            for channel, acquisition in _channel_readers(part.tree[position]):
                kind = _other_kind(manager, channel)
                reads = _acquisition_mismatch(acquisition, kind)
                if reads is None or kind is None:
                    continue
                if channel == "objective" and channel not in providers:
                    continue
                refuse(position, reads, providers.get(channel, manager), kind)
    return tuple(diagnostics)
