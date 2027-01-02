"""Check the transform settings and report the ones in effect."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np

from saealib._component_names import _component_name
from saealib.component._transform_selection import (
    _NO_OBJECTIVE_TEXT,
    _NOT_APPLICABLE,
    _decide,
    _Part,
    _text,
)
from saealib.component._transforms import _UNSET, _Fitted, _own_setting
from saealib.component.position import Position
from saealib.component.tree import ComponentTree
from saealib.diagnostics import Diagnostic, Severity
from saealib.exceptions import ValidationError
from saealib.execution._optimization_parts import _OptimizationPart
from saealib.execution.preparation._declaration_helpers import _read_declaration
from saealib.space._vector import VectorSpace
from saealib.transform import Transform

__all__ = ["_check_transforms", "_unused_settings"]


def _settings(tree: ComponentTree) -> dict[Position, Any]:
    held = {position: _own_setting(tree[position]) for position in tree}
    return {position: s for position, s in held.items() if s is not None}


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


def _problem_with_steps(
    steps: tuple[Any, ...], bounds: tuple[np.ndarray, np.ndarray]
) -> str | None:
    """Return why ``steps`` cannot be applied inside ``bounds``, if so."""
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
                    f"{_component_name(steps[count - 1])}.apply() is not strictly "
                    "increasing or decreasing between the bounds"
                )
    return None


def _read_parts(
    part: _OptimizationPart, problem: Any
) -> Iterator[tuple[Position, Any, str, _Part]]:
    """Yield position, component, ``x`` or ``f``, and what counts for it."""
    settings = _settings(part.tree)
    encoded = _encoded(part, problem)
    for position in part.positions:
        component = part.tree[position]
        parts = _decide(
            component,
            settings,
            position,
            _owners(part.tree, position),
            problem,
            encoded=encoded,
        )
        for name, read in parts.items():
            yield position, component, name, read


def _owners(tree: ComponentTree, position: Position) -> Iterator[Any]:
    owner = tree.parent_of(position)
    while owner is not None:
        yield tree[owner]
        owner = tree.parent_of(owner)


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
    refused: set[str] = set()
    shown: list[str] = []
    for position, component, name, read in _read_parts(part, problem):
        chosen = read.chosen
        label = f"{_component_name(component)} at {position}"
        text = read.refusal
        if text is None and read.steps and read.bounds is not None:
            text = _problem_with_steps(read.steps, read.bounds)
        if text == _NO_OBJECTIVE_TEXT:
            yield _error(
                position, f"{label} {text}.", "Remove f from with_transform()."
            )
            continue
        if text is not None and text not in refused:
            refused.add(text)
            yield _error(
                position,
                f"{label} cannot use {name} = [{_text(chosen.steps)}]: {text}.",
                "Choose the columns with columns=, change the bounds, or use "
                "with_transform(x=None)."
                if name == "x"
                else "Choose the columns with columns=, or use with_transform(f=None).",
            )
        if read.steps:
            shown.append(f"{position}: {name} = {_text(read.steps)} [{chosen.source}]")
        declared = type(component).default_transform.get(name)
        switched_off = read.default_counts and not chosen.own and not chosen.steps
        if declared is not None and switched_off:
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
                    f"{_component_name(component)} to keep it.",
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
        for position, _component, name, _read in _read_parts(part, problem)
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
                    f"{_component_name(part.tree[position])} has no effect: neither it "
                    f"nor a component below it reads transformed "
                    f"{'variables' if name == 'x' else 'objectives'}."
                ),
                path=position,
                resolutions=(
                    "Call it on a surrogate, a training set, or an acquisition "
                    "function, or on the Optimizer.",
                ),
            )
