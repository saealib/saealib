"""Check acquisition uncertainty requirements against surrogate managers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from saealib.component.position import Position
from saealib.component.roles import roles_of
from saealib.component.tree import ComponentTree
from saealib.diagnostics import Diagnostic, Severity

_MISSING = object()


def _has_role(component: object, name: str) -> bool:
    """Return whether a component carries the named role."""
    return any(role.name == name for role in roles_of(type(component)))


def _role_positions(tree: ComponentTree, role_name: str) -> list[Position]:
    """Return positions of role-bearing components."""
    return [position for position in tree if _has_role(tree[position], role_name)]


def _attribute(value: object, name: str) -> object:
    """Return an attribute value, or the missing marker when lookup fails."""
    try:
        return getattr(value, name)
    except Exception:
        return _MISSING


def _boolean_declaration(value: object, name: str) -> bool | None:
    """Return a boolean capability declaration, or ``None`` when undeclared."""
    declaration = _attribute(value, name)
    return declaration if isinstance(declaration, bool) else None


def _channels(component: object, attribute: str) -> tuple[Mapping[str, object], bool]:
    """Return named channels and whether the component declares them."""
    channels = _attribute(component, attribute)
    if isinstance(channels, Mapping):
        return channels, True
    return {"objective": component}, False


def _missing_nested_objective(manager: object) -> object | None:
    """Return a nested composite manager that lacks an objective channel."""
    managers = _attribute(manager, "managers")
    if not isinstance(managers, Mapping):
        return None
    objective = managers.get("objective", _MISSING)
    if objective is _MISSING:
        return manager
    return _missing_nested_objective(objective)


def _uncertainty_support(provider: object) -> tuple[bool | None, str]:
    """Return the provider's uncertainty declaration and the declaring type name."""
    declared = _boolean_declaration(provider, "provides_uncertainty")
    if declared is not None:
        return declared, type(provider).__name__

    surrogate = _attribute(provider, "surrogate")
    if surrogate is not _MISSING:
        declared = _boolean_declaration(surrogate, "provides_uncertainty")
        if declared is not None:
            return declared, type(surrogate).__name__
        return None, type(surrogate).__name__

    managers = _attribute(provider, "managers")
    if isinstance(managers, Mapping):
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
        if _attribute(channel_acquisition, "requires_uncertainty") is not True:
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


def _check_acquisition_uncertainty(
    tree: ComponentTree, problem: Any, evaluator: Any
) -> tuple[Diagnostic, ...]:
    """Return acquisition capability and channel diagnostics for tree components."""
    del problem, evaluator
    acquisitions = _role_positions(tree, "acquisition")
    managers = _role_positions(tree, "surrogate_manager")
    diagnostics: list[Diagnostic] = []
    for acquisition_position in acquisitions:
        owner = tree.parent_of(acquisition_position)
        for manager_position in managers:
            if tree.parent_of(manager_position) != owner:
                continue
            diagnostics.extend(
                _check_pair(
                    tree[manager_position],
                    tree[acquisition_position],
                    acquisition_position,
                    manager_position,
                )
            )
    return tuple(diagnostics)
