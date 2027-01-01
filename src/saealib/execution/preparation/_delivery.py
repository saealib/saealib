"""Preparation checks for feedback delivery and runtime capabilities."""

from __future__ import annotations

from saealib._component_names import _component_name
from saealib._preparation_vocabulary import (
    COMPLETE_BATCH,
    COMPLETION_MODES,
    RUNTIME_CAPABILITIES,
)
from saealib.component.base import Component
from saealib.component.position import Position
from saealib.diagnostics import Diagnostic, Severity
from saealib.execution._optimization_parts import _carries_role, _OptimizationPart
from saealib.execution.preparation._declaration_helpers import (
    _MISSING,
    _declaration,
    _declaration_positions,
    _declared_flag,
    _read_declaration,
    _strategy_component,
    _strategy_subtree,
)

__all__ = ["_delivery_checks"]

_COMPLETE_BATCH_DECLARATION = "_requires_complete_batch"


def _top_level_planner(
    part: _OptimizationPart, strategy_position: Position
) -> Component | None:
    """Return the strategy's top-level evaluation planner component."""
    for position in _strategy_subtree(part, strategy_position):
        component = part.tree[position]
        if _carries_role(component, "evaluation_planner"):
            return component
    return None


def _planner_allows_partial(planner: Component | None) -> bool | None:
    """Return whether a plan of ``planner`` may be delivered partially."""
    if planner is None:
        return True
    next_fidelity, error = _read_declaration(planner, "next_fidelity")
    if error is not None:
        return None
    if next_fidelity is not _MISSING and next_fidelity is not None:
        return False
    replicates, error = _read_declaration(planner, "replicates")
    if error is not None:
        return None
    if replicates is _MISSING or replicates is None:
        return True
    if isinstance(replicates, bool) or not isinstance(replicates, int):
        return None
    return replicates <= 1


def _delivery_facts(
    part: _OptimizationPart,
) -> tuple[Position, frozenset[str] | None]:
    """Return the strategy position and the runtime capabilities the part offers."""
    found = _strategy_component(part)
    if found is None:
        return part.root, None
    strategy_position, strategy = found
    completion, error = _read_declaration(strategy, "completion")
    if error is not None:
        return strategy_position, None
    if completion is _MISSING:
        completion = COMPLETE_BATCH
    if not isinstance(completion, str) or COMPLETION_MODES.get(completion) is None:
        return strategy_position, None
    if completion == COMPLETE_BATCH:
        return strategy_position, frozenset()
    allows_partial = _planner_allows_partial(
        _top_level_planner(part, strategy_position)
    )
    if allows_partial is None:
        return strategy_position, None
    if not allows_partial:
        return strategy_position, frozenset()
    return strategy_position, frozenset({"partial_feedback"})


def _missing_capability_diagnostic(
    position: Position,
    capability: str,
    offered: frozenset[str] | None,
) -> Diagnostic:
    """Return the diagnostic for one required capability the run does not offer."""
    resolution = (
        f"Provide a runtime offering {capability!r}, or change the component's "
        "declared runtime capabilities."
    )
    if offered is None:
        return Diagnostic(
            severity=Severity.WARNING,
            code="missing_runtime_capability",
            message=(
                f"Node {position} requires runtime capability {capability!r}; the "
                "runtime delivery cannot be verified."
            ),
            path=position,
            resolutions=(resolution,),
        )
    return Diagnostic(
        severity=Severity.ERROR,
        code="missing_runtime_capability",
        message=(
            f"Node {position} requires runtime capability {capability!r}; the "
            f"effective runtime offers [{', '.join(sorted(offered)) or 'none'}]."
        ),
        path=position,
        resolutions=(resolution,),
    )


def _capability_diagnostics(
    part: _OptimizationPart, offered: frozenset[str] | None
) -> tuple[Diagnostic, ...]:
    """Return diagnostics for required capabilities absent from the delivery."""
    diagnostics: list[Diagnostic] = []
    for position, component in _declaration_positions(part):
        capabilities, warning = _declaration(
            component,
            position,
            "_required_runtime_capabilities",
            "runtime capability declaration",
            string_single=True,
        )
        if warning is not None:
            diagnostics.append(warning)
            continue
        for capability in capabilities:
            if RUNTIME_CAPABILITIES.get(capability) is None:
                continue
            if offered is not None and capability in offered:
                continue
            diagnostics.append(
                _missing_capability_diagnostic(position, capability, offered)
            )
    return tuple(diagnostics)


def _pymoo_partial_diagnostic(
    position: Position, strategy_position: Position
) -> Diagnostic:
    """Return the complete-batch pymoo diagnostic against a partial delivery."""
    return Diagnostic(
        severity=Severity.ERROR,
        code="pymoo_partial_feedback_unsupported",
        message=(
            f"Feedback consumer at {position} requires a complete batch, but "
            f"the partial runtime at {strategy_position} may deliver partial "
            "feedback."
        ),
        path=position,
        related=(strategy_position,),
        resolutions=(
            "Configure the feedback consumer to accept partial feedback, or "
            "disable partial delivery in the runtime.",
        ),
    )


def _lifecycle_diagnostic(
    severity: Severity,
    message: str,
    position: Position,
    strategy_position: Position,
    resolution: str,
) -> Diagnostic:
    """Return one feedback-delivery compatibility diagnostic."""
    return Diagnostic(
        severity=severity,
        code="incompatible_feedback_lifecycle",
        message=message,
        path=position,
        related=(strategy_position,),
        resolutions=(resolution,),
    )


def _lifecycle_diagnostics(
    part: _OptimizationPart,
    offered: frozenset[str] | None,
    strategy_position: Position,
) -> tuple[Diagnostic, ...]:
    """Return diagnostics for feedback consumers against the delivery mode."""
    partial = offered is not None and "partial_feedback" in offered
    diagnostics: list[Diagnostic] = []
    for position, component in _declaration_positions(part):
        required, unreadable = _declared_flag(component, _COMPLETE_BATCH_DECLARATION)
        if unreadable is not None:
            diagnostics.append(
                _lifecycle_diagnostic(
                    Severity.WARNING,
                    "The feedback completion requirement for "
                    f"{_component_name(component)} cannot be read: {unreadable}.",
                    position,
                    strategy_position,
                    f"Declare {_COMPLETE_BATCH_DECLARATION} as a boolean when the "
                    "consumer requires a complete batch.",
                )
            )
            continue
        if required is not True:
            continue
        if offered is None:
            diagnostics.append(
                _lifecycle_diagnostic(
                    Severity.WARNING,
                    "Feedback delivery for the complete-batch consumer "
                    f"{_component_name(component)} at {position} cannot be verified "
                    "because the strategy completion mode cannot be determined.",
                    position,
                    strategy_position,
                    "Configure the strategy completion mode as 'complete_batch' "
                    "or 'partial_allowed'.",
                )
            )
            continue
        if not partial:
            continue
        from saealib.algorithm._pymoo_algorithm import Pymoo

        if isinstance(component, Pymoo):
            diagnostics.append(_pymoo_partial_diagnostic(position, strategy_position))
            continue
        diagnostics.append(
            _lifecycle_diagnostic(
                Severity.ERROR,
                f"Feedback delivery at {strategy_position} may deliver partial "
                "batches, which is incompatible with the complete-batch consumer "
                f"{_component_name(component)} at {position} on: completion.",
                position,
                strategy_position,
                "Configure the feedback consumer to accept partial feedback, or "
                "use a strategy whose completion mode delivers complete batches.",
            )
        )
    return tuple(diagnostics)


def _delivery_checks(part: _OptimizationPart) -> tuple[Diagnostic, ...]:
    """Return runtime-capability and feedback-delivery diagnostics."""
    strategy_position, offered = _delivery_facts(part)
    return (
        *_capability_diagnostics(part, offered),
        *_lifecycle_diagnostics(part, offered, strategy_position),
    )
