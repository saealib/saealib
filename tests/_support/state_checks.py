"""Helpers that build observations and compare or protect runtime state."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from saealib import SURROGATE
from saealib.component.base import Component
from saealib.component.config import _CONSTRUCTION_KEY
from saealib.component.position import Position
from saealib.component.tree import _instance_dictionary
from saealib.feedback import OBJECTIVE_SOURCE_CODES
from saealib.population.population import OBJECTIVE_SOURCE_COLUMN
from saealib.problem import Problem


def observation_state(
    problem: Problem,
    population: Any,
    *,
    archive: Any = None,
    pareto_archive: Any = None,
    gen: int = 3,
    fe: int = 7,
    remaining_fe: int | None = None,
    decision_count: int = 1,
    entropy: Any = 0,
    seed: Any = 0,
    derivation_version: int = 1,
    explicit_seeds: Any = (),
):
    from saealib.execution.observation import OptimizationState

    return OptimizationState(
        step=1,
        gen=gen,
        fe=fe,
        remaining_fe=remaining_fe,
        decision_count=decision_count,
        population=population,
        archive=population if archive is None else archive,
        pareto_archive=(population if pareto_archive is None else pareto_archive),
        problem=problem,
        direction=problem.direction,
        n_obj=problem.n_obj,
        entropy=entropy,
        seed=seed,
        derivation_version=derivation_version,
        explicit_seeds=explicit_seeds,
        data={},
        position=Position.root(),
    )


def assert_unwritable_chain(array: Any) -> None:
    current: Any = array
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, np.ndarray):
            assert current.flags.writeable is False
            with pytest.raises(ValueError):
                current.setflags(write=True)
            current = current.base
            continue
        if isinstance(current, memoryview):
            current = current.obj
            continue
        current = getattr(current, "base", None)


def comparable_state(value: object, seen: set[int]) -> object:
    if isinstance(value, Component):
        return ("component", id(value))
    if isinstance(value, np.ndarray):
        return ("array", value.dtype.str, value.shape, value.tobytes())
    value_type = type(value)
    if value is None or (
        isinstance(value, (bool, int, str, bytes))
        and value_type in (bool, int, str, bytes)
    ):
        return ("value", value_type.__name__, value)
    if isinstance(value, float) and value_type is float:
        return ("value", "float", value.hex())
    if isinstance(value, complex) and value_type is complex:
        return (
            "value",
            "complex",
            float(value.real).hex(),
            float(value.imag).hex(),
        )
    identity = id(value)
    if identity in seen:
        return ("cycle", identity)
    seen.add(identity)
    try:
        if isinstance(value, (list, tuple)) and value_type in (list, tuple):
            return (
                value_type.__name__,
                tuple(comparable_state(item, seen) for item in value),
            )
        if isinstance(value, dict) and value_type is dict:
            return (
                "dict",
                tuple(
                    (comparable_state(key, seen), comparable_state(item, seen))
                    for key, item in value.items()
                ),
            )
        if isinstance(value, (set, frozenset)) and value_type in (set, frozenset):
            return (
                value_type.__name__,
                tuple(
                    sorted((comparable_state(item, seen) for item in value), key=repr)
                ),
            )
        attributes, hidden = _instance_dictionary(value)
        if attributes is not None and not hidden:
            return (
                "object",
                value_type.__module__,
                value_type.__qualname__,
                tuple(
                    (key, comparable_state(item, seen))
                    for key, item in sorted(
                        attributes.items(), key=lambda pair: pair[0]
                    )
                    if key != _CONSTRUCTION_KEY
                ),
            )
        return ("object", value_type.__module__, value_type.__qualname__, id(value))
    finally:
        seen.remove(identity)


def tree_state(tree) -> dict[object, object]:
    states: dict[object, object] = {}
    for position in sorted(tree):
        attributes, hidden = _instance_dictionary(tree[position])
        if attributes is None or hidden:
            states[position] = ("hidden", id(tree[position]))
            continue
        states[position] = tuple(
            (key, comparable_state(value, set()))
            for key, value in sorted(attributes.items())
            if key != _CONSTRUCTION_KEY
        )
    return states


def mark_predicted_rows(runtime: Any) -> np.ndarray:
    """Mark every published population row as a prediction and return its ID."""
    optimization = runtime.optimization
    population = optimization.published.population
    ids = np.asarray(
        population.get_array("id")[: len(population)], dtype=np.int64
    ).copy()
    population.update_array(
        OBJECTIVE_SOURCE_COLUMN,
        np.full(len(population), OBJECTIVE_SOURCE_CODES[SURROGATE], dtype=np.uint8),
    )
    optimization._observation = optimization._observation._with_population(population)
    return ids
