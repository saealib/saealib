"""Check the transform settings and report the ones in effect."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np

from saealib.component._transformed_calls import (
    _ENCODED_TEXT,
    _NOT_APPLICABLE,
    _learned_kind,
    _same_role_inside,
    _text,
    _uses_bounds,
)
from saealib.component._transforms import (
    _UNSET,
    _choose,
    _Fitted,
    _own_setting,
)
from saealib.component.position import Position
from saealib.component.roles import roles_of
from saealib.component.tree import ComponentTree
from saealib.diagnostics import Diagnostic, Severity
from saealib.exceptions import ValidationError
from saealib.execution._optimization_parts import _OptimizationPart
from saealib.execution.preparation._common import _read_declaration
from saealib.space.vector import VectorSpace
from saealib.transforms import Transform

__all__ = ["_check_transforms", "_unused_settings"]

_READS = {
    "surrogate": ("x", "f"),
    "acquisition": ("x", "f"),
    "training_set": ("x",),
}


def _settings(tree: ComponentTree) -> dict[Position, Any]:
    held = {position: _own_setting(tree[position]) for position in tree}
    return {position: s for position, s in held.items() if s is not None}


def _reads(component: Any) -> tuple[str, ...]:
    """Return which values are transformed for ``component``."""
    for role in roles_of(type(component)):
        if role.name in _READS and not _same_role_inside(component, role.name):
            return _READS[role.name]
    return ()


def _encoded(part: _OptimizationPart, problem: Any) -> bool:
    from saealib.surrogate.training_set import (
        _dense_feature_path,
        _effective_feature_encoder,
    )

    strategy = part.tree.get(part.root.child_attribute("strategy"))
    encoder = getattr(strategy, "feature_encoder", None)
    space, _ = _read_declaration(problem, "space")
    if not isinstance(space, VectorSpace):
        return True
    return not _dense_feature_path(space, _effective_feature_encoder(space, encoder))


def _probe(lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Return rows that run through the bounds of every column."""
    low = np.where(
        np.isfinite(lower), lower, np.where(np.isfinite(upper), upper, 0) - 1
    )
    high = np.where(np.isfinite(upper), upper, low + 1)
    return np.linspace(low, high, 33)


def _problem_with_steps(steps: tuple[Any, ...], problem: Any) -> str | None:
    """Return why ``steps`` cannot be applied inside the bounds, if so."""
    bounds = np.asarray(problem.lb, float), np.asarray(problem.ub, float)
    rows = _probe(*bounds)
    for count in range(1, len(steps) + 1):
        try:
            changed = _Fitted(steps[:count], rows, bounds, len(bounds[0]))
        except ValidationError as error:
            return str(error)
        if isinstance(steps[count - 1], Transform):
            change = np.diff(changed.forward(rows), axis=0)
            change = change[:, bounds[0] < bounds[1]]
            if not ((change > 0).all(axis=0) | (change < 0).all(axis=0)).all():
                return (
                    f"{type(steps[count - 1]).__name__}.apply() is not strictly "
                    "increasing or decreasing between the bounds"
                )
    return None


def _in_effect(
    part: _OptimizationPart, problem: Any
) -> Iterator[tuple[Position, Any, str, Any, bool]]:
    """Yield position, component, ``x`` or ``f``, the steps, and if they apply."""
    settings = _settings(part.tree)
    encoded = _encoded(part, problem)
    for position in part.positions:
        component = part.tree[position]
        for name in _reads(component):
            chosen = _choose(settings, position, component, name)
            applies = name == "f" or chosen.explicit or not encoded
            if name == "f" and _learns_no_objective(part.tree, position):
                applies = False
            yield position, component, name, chosen, applies


def _learns_no_objective(tree: ComponentTree, position: Position) -> bool:
    """Return whether the surrogate at ``position`` learns labels or constraints."""
    if not any(role.name == "surrogate" for role in roles_of(type(tree[position]))):
        return False
    owner = tree.parent_of(position)
    while owner is not None:
        if any(
            role.name == "surrogate_manager" for role in roles_of(type(tree[owner]))
        ):
            return _learned_kind(tree[owner]) != "objective"
        owner = tree.parent_of(owner)
    return False


def _error(position: Position, text: str, *resolutions: str) -> Diagnostic:
    return Diagnostic(
        severity=Severity.ERROR,
        code=_NOT_APPLICABLE,
        message=text,
        path=position,
        resolutions=resolutions,
    )


def _check_transforms(part: _OptimizationPart, problem: Any) -> Iterator[Diagnostic]:
    """Yield what is wrong with the settings, then the defaults in effect."""
    encoded = _encoded(part, problem)
    refused: set[str] = set()
    shown: list[str] = []
    for position, component, name, chosen, applies in _in_effect(part, problem):
        own = getattr(_own_setting(component), name, None)
        label = f"{type(component).__name__} at {position}"
        if name == "f" and not applies and own and chosen.source == "own setting":
            yield _error(
                position,
                f"{label} does not learn objective values, so with_transform(f=...) "
                "cannot be applied to it.",
                "Remove f from with_transform().",
            )
            continue
        if applies and name == "x" and chosen.steps:
            text = None
            if not encoded:
                text = _problem_with_steps(chosen.steps, problem)
            elif _uses_bounds(chosen.steps):
                text = _ENCODED_TEXT.format(steps=_text(chosen.steps))
            if text is not None and text not in refused:
                refused.add(text)
                yield _error(
                    position,
                    f"{label} cannot use x = [{_text(chosen.steps)}]: {text}.",
                    "Choose the columns with columns=, change the bounds, or use "
                    "with_transform(x=None).",
                )
        if applies and chosen.steps:
            shown.append(
                f"{position}: {name} = {_text(chosen.steps)} [{chosen.source}]"
            )
        declared = type(component).default_transform.get(name)
        switched_off = chosen.explicit and not chosen.steps
        if declared is not None and switched_off and chosen.source != "own setting":
            yield Diagnostic(
                severity=Severity.WARNING,
                code="transform_default_switched_off",
                message=(
                    f"{name}=None ({chosen.source}) also switches off {declared!r}, "
                    f"which {label} uses by default. Its result then depends on the "
                    "units of the objectives."
                ),
                path=position,
                resolutions=(
                    f"Call with_transform({name}={declared!r}) on "
                    f"{type(component).__name__} to keep it.",
                ),
            )
    if shown:
        yield Diagnostic(
            severity=Severity.INFO,
            code="transform_selected",
            message=(
                "Values are transformed right before these components read them "
                f"({'; '.join(shown)}). Lengths and distances given to them, such "
                "as length_scale, eps, or delta, count in the transformed units. "
                "with_transform(x=None, f=None) keeps the units of the problem."
            ),
            path=part.root,
        )


def _unused_settings(part: _OptimizationPart, problem: Any) -> Iterator[Diagnostic]:
    """Yield a warning for each setting that no component below it uses."""
    readers = [
        (position, name)
        for position, _component, name, _chosen, _applies in _in_effect(part, problem)
    ]
    for position in part.positions:
        setting = _own_setting(part.tree[position])
        if setting is None:
            continue
        for name in ("x", "f"):
            if getattr(setting, name) is _UNSET:
                continue
            if any(
                name == read and at.parts[: len(position.parts)] == position.parts
                for at, read in readers
            ):
                continue
            yield Diagnostic(
                severity=Severity.WARNING,
                code="transform_without_effect",
                message=(
                    f"with_transform({name}=...) on "
                    f"{type(part.tree[position]).__name__} has no effect: neither it "
                    f"nor a component below it reads transformed "
                    f"{'variables' if name == 'x' else 'objectives'}."
                ),
                path=position,
                resolutions=(
                    "Call it on a surrogate, a training set, or an acquisition "
                    "function, or on the Optimizer.",
                ),
            )
