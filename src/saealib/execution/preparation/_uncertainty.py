"""Check acquisition uncertainty requirements against surrogate managers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from saealib.component.position import Position
from saealib.diagnostics import Diagnostic, Severity
from saealib.execution._optimization_parts import _carries_role, _OptimizationPart
from saealib.execution.preparation._common import (
    _MISSING,
    _cannot_verify_requirement,
    _declared_flag,
    _read_declaration,
)


def _role_positions(part: _OptimizationPart, role_name: str) -> list[Position]:
    """Return positions of role-bearing components."""
    return [
        position
        for position in part.positions
        if _carries_role(part.tree[position], role_name)
    ]


def _channels(component: object, attribute: str) -> tuple[Mapping[str, object], bool]:
    """Return named channels and whether the component declares them."""
    channels, error = _read_declaration(component, attribute)
    if error is None and isinstance(channels, Mapping):
        return channels, True
    return {"objective": component}, False


def _missing_nested_objective(manager: object) -> object | None:
    """Return a nested composite manager that lacks an objective channel."""
    managers, error = _read_declaration(manager, "managers")
    if error is not None or not isinstance(managers, Mapping):
        return None
    objective = managers.get("objective", _MISSING)
    if objective is _MISSING:
        return manager
    return _missing_nested_objective(objective)


def _uncertainty_support(provider: object) -> tuple[bool | None, str]:
    """Return the provider's uncertainty declaration and the declaring type name."""
    declared, unreadable = _declared_flag(provider, "provides_uncertainty")
    if unreadable is not None:
        return None, type(provider).__name__
    if declared is not None:
        return declared, type(provider).__name__

    surrogate, error = _read_declaration(provider, "surrogate")
    if error is None and surrogate is not _MISSING:
        declared, _ = _declared_flag(surrogate, "provides_uncertainty")
        return declared, type(surrogate).__name__

    managers, error = _read_declaration(provider, "managers")
    if error is None and isinstance(managers, Mapping):
        primary = managers.get("objective", _MISSING)
        if primary is not _MISSING:
            return _uncertainty_support(primary)

    return None, type(provider).__name__


def _check_pair(
    manager: object,
    acquisition: object,
    path: Any,
    manager_path: Any,
) -> list[Diagnostic]:
    """Return capability and channel diagnostics for one acquisition/manager pair."""
    channels, _ = _channels(acquisition, "acquisitions")
    manager_channels, channel_names_known = _channels(manager, "managers")
    diagnostics: list[Diagnostic] = []

    def report(severity: Severity, code: str, message: str, resolution: str) -> None:
        diagnostics.append(
            Diagnostic(
                severity=severity,
                code=code,
                message=message,
                path=path,
                related=(manager_path,),
                resolutions=(resolution,),
            )
        )

    for name, channel_acquisition in channels.items():
        if name not in manager_channels:
            if channel_names_known:
                report(
                    Severity.ERROR,
                    "missing_acquisition_channel",
                    f"{type(acquisition).__name__} requires prediction channel "
                    f"{name!r}, but {type(manager).__name__} does not provide it.",
                    f"Provide a surrogate-manager channel named {name!r}, or "
                    "configure an acquisition channel that exists.",
                )
            else:
                report(
                    Severity.WARNING,
                    "cannot_verify_acquisition_channel",
                    f"Prediction channel {name!r} required by "
                    f"{type(acquisition).__name__} cannot be checked because "
                    f"{type(manager).__name__} does not declare its channel names.",
                    "Declare the manager's prediction channel names.",
                )
            continue
        provider = manager_channels[name]
        missing_nested_objective = _missing_nested_objective(provider)
        if missing_nested_objective is not None:
            report(
                Severity.ERROR,
                "missing_acquisition_channel",
                f"{type(acquisition).__name__} requires prediction channel {name!r}, "
                f"but nested {type(missing_nested_objective).__name__} does not "
                "provide the required 'objective' channel.",
                "Provide an 'objective' channel from each nested composite manager, "
                "or remove the nested manager.",
            )
            continue
        requires, unreadable = _declared_flag(
            channel_acquisition, "requires_uncertainty"
        )
        if unreadable is not None:
            diagnostics.append(
                _cannot_verify_requirement(
                    channel_acquisition,
                    path,
                    requirement="uncertainty requirement",
                    declaration="requires_uncertainty",
                    unreadable=unreadable,
                )
            )
            continue
        if requires is not True:
            continue
        support, provider_name = _uncertainty_support(provider)
        if support is True:
            continue
        if support is False:
            report(
                Severity.ERROR,
                "surrogate_uncertainty_mismatch",
                f"{type(channel_acquisition).__name__} requires uncertainty "
                f"estimates, but {provider_name} does not provide them for "
                f"prediction channel {name!r}.",
                "Use a surrogate that provides uncertainty estimates, or choose an "
                "acquisition function that does not require them.",
            )
        else:
            report(
                Severity.WARNING,
                "cannot_verify_surrogate_uncertainty",
                f"Uncertainty support for prediction channel {name!r} cannot be "
                f"determined from {provider_name}.",
                "Declare whether the surrogate or manager provides uncertainty "
                "estimates.",
            )
    return diagnostics


def _check_acquisition_uncertainty(part: _OptimizationPart) -> tuple[Diagnostic, ...]:
    """Return acquisition capability and channel diagnostics for tree components."""
    acquisitions = _role_positions(part, "acquisition")
    managers = _role_positions(part, "surrogate_manager")
    diagnostics: list[Diagnostic] = []
    for acquisition_position in acquisitions:
        owner = part.tree.parent_of(acquisition_position)
        for manager_position in managers:
            if part.tree.parent_of(manager_position) != owner:
                continue
            diagnostics.extend(
                _check_pair(
                    part.tree[manager_position],
                    part.tree[acquisition_position],
                    acquisition_position,
                    manager_position,
                )
            )
    return tuple(diagnostics)
