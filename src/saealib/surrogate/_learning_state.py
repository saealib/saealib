"""Fitted model state as data, and learned predictions that restore it."""

from __future__ import annotations

import copy
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from typing import Any

import numpy as np

from saealib.component._transformed_calls import _rescaled_samples
from saealib.component.base import Component
from saealib.component.config import _CONSTRUCTION_KEY
from saealib.component.tree import build_tree
from saealib.exceptions import ValidationError
from saealib.surrogate.base import Surrogate

_MISSING = object()


def _tree_components(model: Component) -> tuple[Component, ...]:
    """Return ``model`` and its child components without copying them."""
    tree = build_tree(model)
    return tuple(tree[position] for position in tree)


def _take_state(
    model: Component,
) -> list[tuple[Component, dict[str, Any]]]:
    """Return the fitted state of ``model`` and its children as data."""
    components = _tree_components(model)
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


class _Learned:
    """Predict columns from ``x`` while restoring the fitted state per part.

    ``parts`` holds ``(columns, state, maps)`` entries.  ``maps`` holds the
    shift and width of each column in ``columns``.  A state of ``None`` uses
    the model as it is and is not put back.
    """

    def __init__(self, model: Surrogate, parts: Iterable[Any], n: int) -> None:
        self.model = model
        self.parts = tuple(parts)
        self.n = n

    def __call__(
        self, candidates_x: Any
    ) -> tuple[np.ndarray, np.ndarray | None, tuple[Any, Any] | None]:
        """Return predicted values, standard deviations, and joint information."""
        x = np.atleast_2d(np.asarray(candidates_x, dtype=float))
        value = np.full((len(x), self.n), np.nan, dtype=float)
        std: np.ndarray | None = None
        joint: tuple[Any, Any] | None = None
        for cols, state, maps in self.parts:
            if len(maps) != len(cols):
                raise ValidationError(
                    f"maps has {len(maps)} entries for {len(cols)} columns"
                )
            with _with_state(state):
                prediction = self.model.predict(x)
            if prediction.value.shape != (len(x), len(cols)):
                raise ValidationError(
                    f"{type(self.model).__name__}.predict returned shape "
                    f"{prediction.value.shape}; expected {(len(x), len(cols))}"
                )
            for position, target in enumerate(cols):
                shift, width = maps[position]
                value[:, target] = prediction.value[:, position] * width + shift
                if prediction.std is not None:
                    if std is None:
                        std = np.full_like(value, np.nan)
                    std[:, target] = prediction.std[:, position] * width
            if len(cols) == self.n:
                main = prediction.channels[prediction._main]
                widths = np.asarray([width for _, width in maps], dtype=float)
                shifts = np.asarray([shift for shift, _ in maps], dtype=float)
                covariance = main.covariance
                if covariance is not None and not (
                    self.n == 1 or bool(np.all(widths == widths[0]))
                ):
                    covariance = None
                elif covariance is not None:
                    covariance = covariance * widths[0] ** 2
                samples = main.samples
                if samples is not None:
                    samples = _rescaled_samples(samples, shifts, widths, True)
                joint = (covariance, samples)
        return value, std, joint
