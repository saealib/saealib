"""Preparation diagnostics leave the tree, components, and later runs unchanged."""

from __future__ import annotations

from typing import Any

import numpy as np
from _evaluator_limits import _runtime_configured
from test_individual_based_runtime import _drive, _ib, _problem, _same
from test_preparation_diagnostics import _root

from saealib.component._bindings import (
    _binding_of,
    _BindingStore,
)
from saealib.component.base import Component
from saealib.component.config import _CONSTRUCTION_KEY, capture_configuration
from saealib.component.tree import _instance_dictionary, build_tree
from saealib.evaluators import SerialEvaluator
from saealib.execution.preparation import preparation_diagnostics

_COLUMNS = ("x", "f", "g", "cv", "id", "objective_source")


def _state(value: object, seen: set[int]) -> object:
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
                tuple(_state(item, seen) for item in value),
            )
        if isinstance(value, dict) and value_type is dict:
            return (
                "dict",
                tuple(
                    (_state(key, seen), _state(item, seen))
                    for key, item in value.items()
                ),
            )
        if isinstance(value, (set, frozenset)) and value_type in (set, frozenset):
            return (
                value_type.__name__,
                tuple(sorted((_state(item, seen) for item in value), key=repr)),
            )
        attributes, hidden = _instance_dictionary(value)
        if attributes is not None and not hidden:
            return (
                "object",
                value_type.__module__,
                value_type.__qualname__,
                tuple(
                    (key, _state(item, seen))
                    for key, item in sorted(
                        attributes.items(), key=lambda pair: pair[0]
                    )
                    if key != _CONSTRUCTION_KEY
                ),
            )
        return ("object", value_type.__module__, value_type.__qualname__, id(value))
    finally:
        seen.remove(identity)


def _tree_state(tree) -> dict[object, object]:
    states: dict[object, object] = {}
    for position in sorted(tree):
        attributes, hidden = _instance_dictionary(tree[position])
        if attributes is None or hidden:
            states[position] = ("hidden", id(tree[position]))
            continue
        states[position] = tuple(
            (key, _state(value, set()))
            for key, value in sorted(attributes.items())
            if key != _CONSTRUCTION_KEY
        )
    return states


def _run_state(root, problem) -> tuple[Any, ...]:
    run = _runtime_configured(root, problem, SerialEvaluator(), seed=23)
    try:
        statuses = _drive(run)
        observation = run.optimization.observation
        counters = (
            observation.step,
            observation.gen,
            observation.fe,
            observation.decision_count,
            observation.finish_reason,
        )
        collections = (observation.population, observation.archive)
        return statuses, counters, collections
    finally:
        run.close()


def _assert_same_run(left: tuple[Any, ...], right: tuple[Any, ...]) -> None:
    left_statuses, left_counters, left_collections = left
    right_statuses, right_counters, right_collections = right
    assert left_statuses == right_statuses
    assert left_counters == right_counters
    assert len(left_collections) == len(right_collections)
    for left_collection, right_collection in zip(
        left_collections, right_collections, strict=True
    ):
        _same(left_collection, right_collection, _COLUMNS)


def test_preparation_does_not_change_configuration_attributes_or_later_run(
    monkeypatch,
) -> None:
    bind_calls: list[object] = []
    original_bind = _BindingStore.bind

    def recording_bind(self, component, *args, **kwargs):
        bind_calls.append(component)
        return original_bind(self, component, *args, **kwargs)

    monkeypatch.setattr(_BindingStore, "bind", recording_bind)
    problem = _problem()
    root = _root(_ib(problem))
    before_tree = build_tree(root)
    before_fingerprint = capture_configuration(before_tree).fingerprint()
    before_state = _tree_state(before_tree)
    assert all(_binding_of(component) is None for component in before_tree.values())

    _, diagnostics = preparation_diagnostics(root, problem)

    assert any(item.code == "feature_encoder_default_selected" for item in diagnostics)
    assert bind_calls == []
    after_tree = build_tree(root)
    assert capture_configuration(after_tree).fingerprint() == before_fingerprint
    assert _tree_state(after_tree) == before_state
    assert all(_binding_of(component) is None for component in after_tree.values())

    baseline_problem = _problem()
    baseline_root = _root(_ib(baseline_problem))
    prepared_problem = _problem()
    prepared_root = _root(_ib(prepared_problem))
    preparation_diagnostics(prepared_root, prepared_problem)

    _assert_same_run(
        _run_state(baseline_root, baseline_problem),
        _run_state(prepared_root, prepared_problem),
    )
