"""Fitted model state as data, and learned predictions that restore it."""

from __future__ import annotations

import copy
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from types import MemberDescriptorType
from typing import Any, NoReturn

import numpy as np

from saealib._component_names import _component_name
from saealib.component.base import Component
from saealib.component.config import _CONSTRUCTION_KEY
from saealib.component.position import Attribute, Position
from saealib.component.tree import build_tree
from saealib.exceptions import ValidationError
from saealib.surrogate.base import Surrogate

_MISSING = object()


def _tree_components(model: Component) -> tuple[Component, ...]:
    """Return ``model`` and its child components without copying them."""
    tree = build_tree(model)
    return tuple(tree[position] for position in tree)


def _refuse_joint(model: Any, covariance: Any, samples: Any, reason: str) -> NoReturn:
    returned = ", ".join(
        name
        for name, value in (("covariance", covariance), ("samples", samples))
        if value is not None
    )
    raise ValidationError(
        f"{_component_name(model)} returned {returned} while {reason}; use targets "
        "of one kind or have the model return std only."
    )


def _quantity_joints(
    model: Any,
    names: list[str],
    joints: dict[tuple[int, ...], tuple[Any, Any]],
) -> dict[str, tuple[Any, Any]]:
    """Return each quantity's joint output, refusing splits and cross-quantity fits."""
    quantities: dict[str, tuple[int, ...]] = {}
    for index, name in enumerate(names):
        quantities[name] = (*quantities.get(name, ()), index)
    found: dict[str, tuple[Any, Any]] = {}
    for columns, joint in joints.items():
        if joint[0] is None and joint[1] is None:
            continue
        used = {names[column] for column in columns}
        if len(used) != 1:
            _refuse_joint(
                model,
                joint[0],
                joint[1],
                "one fit spans more than one prediction quantity",
            )
        name = next(iter(used))
        if tuple(columns) != quantities.get(name):
            _refuse_joint(
                model,
                joint[0],
                joint[1],
                "the target columns were split across several fits",
            )
        found[name] = joint
    return found


def _slot_state(component: Component) -> tuple[str, str] | None:
    """Return the class name and the first set slot attribute of a component."""
    for base in type(component).__mro__:
        for name, value in vars(base).items():
            if not isinstance(value, MemberDescriptorType):
                continue
            try:
                value.__get__(component, type(component))
            except AttributeError:
                continue
            return _component_name(component), name
    return None


def _take_state(
    model: Component,
) -> list[tuple[Component, dict[str, Any]]]:
    """Return the fitted state of ``model`` and its children as data."""
    components = _tree_components(model)
    for component in components:
        found = _slot_state(component)
        if found is not None:
            owner, attribute = found
            raise ValidationError(
                f"{owner} keeps fitted state in __slots__ attribute "
                f"{attribute!r}; use ordinary instance attributes so the manager "
                "can save and restore the fitted state"
            )
    memo: dict[int, Any] = {id(component): component for component in components}
    state: list[tuple[Component, dict[str, Any]]] = []
    for component in components:
        values = {
            name: value
            for name, value in vars(component).items()
            if name != _CONSTRUCTION_KEY
        }
        state.append((component, copy.deepcopy(values, memo)))
    return state


@contextmanager
def _with_state(
    state: Iterable[tuple[Component, dict[str, Any]]] | None,
) -> Generator[None]:
    """Swap in fitted state while running, then put the previous state back."""
    if state is None:
        yield
        return
    entries = list(state)
    previous = [(component, dict(vars(component))) for component, _ in entries]
    try:
        for component, values in entries:
            held = vars(component)
            record = held.get(_CONSTRUCTION_KEY, _MISSING)
            held.clear()
            held.update(values)
            if record is not _MISSING:
                held[_CONSTRUCTION_KEY] = record
        yield
    finally:
        for component, values in previous:
            held = vars(component)
            held.clear()
            held.update(values)


class _PredictionShapeError(ValidationError):
    """A prediction returned a different value shape than was requested."""

    def __init__(
        self, model: Any, got: tuple[int, ...], expected: tuple[int, ...]
    ) -> None:
        self.model_name = model if isinstance(model, str) else _component_name(model)
        self.got = got
        self.expected = expected
        super().__init__(
            f"{self.model_name}.predict returned shape {got}; expected {expected}"
        )

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        return (type(self), (self.model_name, self.got, self.expected))


def _component_at(model: Any, position: str) -> Any:
    """Return what ``model`` holds at ``position`` without walking its tree."""
    current = model
    for segment in Position.parse(position).parts:
        if isinstance(segment, Attribute):
            current = vars(current)[segment.name]
        else:
            current = current[segment.value]
    return current


class _Learned:
    """Predict columns from ``x`` while restoring the fitted state per part.

    ``parts`` holds ``(columns, state)`` entries.  A state of ``None`` uses
    the model as it is and is not put back.
    """

    __slots__ = ("model", "n", "parts", "places")

    def __init__(self, model: Surrogate, parts: Iterable[Any], n: int) -> None:
        self.model = model
        self.parts = tuple(parts)
        self.n = n
        self.places: tuple[tuple[str, Component], ...] = ()

    def remember(self, model: Surrogate) -> None:
        """Record the components ``model`` holds now that it has been fitted."""
        tree = build_tree(model)
        self.places = tuple((str(position), tree[position]) for position in tree)

    def still_fits(self, model: Surrogate) -> bool:
        """Return whether the recorded components are still at their positions."""
        try:
            return all(
                _component_at(model, place) is held for place, held in self.places
            )
        except (AttributeError, KeyError, IndexError, TypeError):
            return False

    def __call__(self, candidates_x: Any) -> Any:
        """Return predicted values, standard deviations, and joints per fit."""
        x = np.atleast_2d(np.asarray(candidates_x, dtype=float))
        value = np.full((len(x), self.n), np.nan, dtype=float)
        std: np.ndarray | None = None
        joints: dict[tuple[int, ...], tuple[Any, Any]] = {}
        for cols, state in self.parts:
            with _with_state(state):
                prediction = self.model.predict(x)
            if prediction.value.shape != (len(x), len(cols)):
                raise _PredictionShapeError(
                    self.model,
                    tuple(prediction.value.shape),
                    (len(x), len(cols)),
                )
            value[:, cols] = prediction.value
            if prediction.std is not None:
                if std is None:
                    std = np.full_like(value, np.nan)
                std[:, cols] = prediction.std
            main = prediction.quantities[prediction._main]
            joints[tuple(cols)] = (main.covariance, main.samples)
        return value, std, joints
