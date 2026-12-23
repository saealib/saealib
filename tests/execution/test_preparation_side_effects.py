"""Preparation diagnostics leave the tree, components, and later runs unchanged."""

from __future__ import annotations

from typing import Any

from _evaluator_limits import _runtime_configured
from _support.collection_helpers import assert_same_collections
from _support.problems import optional_constraint_sphere_problem
from _support.runtime_control import drive_limited
from _support.state_checks import tree_state
from _support.strategy_builders import diagnostics_root, individual_strategy

from saealib.component._bindings import (
    _binding_of,
    _BindingStore,
)
from saealib.component.config import capture_configuration
from saealib.component.tree import build_tree
from saealib.evaluators import SerialEvaluator
from saealib.execution.preparation import preparation_diagnostics

_COLUMNS = ("x", "f", "g", "cv", "id", "objective_source")


def _run_state(root, problem) -> tuple[Any, ...]:
    run = _runtime_configured(root, problem, SerialEvaluator(), seed=23)
    try:
        statuses = drive_limited(run)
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
        assert_same_collections(left_collection, right_collection, _COLUMNS)


def test_preparation_does_not_change_configuration_attributes_or_later_run(
    monkeypatch,
) -> None:
    bind_calls: list[object] = []
    original_bind = _BindingStore.bind

    def recording_bind(self, component, *args, **kwargs):
        bind_calls.append(component)
        return original_bind(self, component, *args, **kwargs)

    monkeypatch.setattr(_BindingStore, "bind", recording_bind)
    problem = optional_constraint_sphere_problem()
    root = diagnostics_root(individual_strategy(problem))
    before_tree = build_tree(root)
    before_fingerprint = capture_configuration(before_tree).fingerprint()
    before_state = tree_state(before_tree)
    assert all(_binding_of(component) is None for component in before_tree.values())

    _, diagnostics = preparation_diagnostics(root, problem)

    assert any(item.code == "feature_encoder_default_selected" for item in diagnostics)
    assert bind_calls == []
    after_tree = build_tree(root)
    assert capture_configuration(after_tree).fingerprint() == before_fingerprint
    assert tree_state(after_tree) == before_state
    assert all(_binding_of(component) is None for component in after_tree.values())

    baseline_problem = optional_constraint_sphere_problem()
    baseline_root = diagnostics_root(individual_strategy(baseline_problem))
    prepared_problem = optional_constraint_sphere_problem()
    prepared_root = diagnostics_root(individual_strategy(prepared_problem))
    preparation_diagnostics(prepared_root, prepared_problem)

    _assert_same_run(
        _run_state(baseline_root, baseline_problem),
        _run_state(prepared_root, prepared_problem),
    )
