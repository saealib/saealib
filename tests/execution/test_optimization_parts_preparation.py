"""Preparation checks and columns of trees that hold more than one optimization."""

from __future__ import annotations

from contextlib import closing
from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.component_fixtures import (
    InnerOptimizationStrategy,
    IntegerScoreColumns,
    NamedScoreColumns,
    PartialFeedbackRequiringAlgorithm,
    _RequiringStrategy,
)
from _support.problems import optional_constraint_sphere_problem
from _support.strategy_builders import (
    baseline_ga,
    diagnostics_for_code,
    diagnostics_root,
    rbf_surrogate_manager,
)

from saealib import SwapMutation
from saealib.acquisition import MeanPrediction
from saealib.component.position import Position
from saealib.component.tree import build_tree
from saealib.diagnostics import Severity
from saealib.evaluation_planner import RepeatedEvaluation
from saealib.evaluator import SerialEvaluator
from saealib.execution._driver import _columns
from saealib.execution._optimization_parts import _optimization_parts
from saealib.execution.driving import Optimizer
from saealib.execution.preparation import validate_preparation
from saealib.feedback import PredictedFeedback
from saealib.strategy import OptimizationStrategy


class _ValidStrategy(OptimizationStrategy):
    requires_surrogate = False


class _BrokenStrategy(OptimizationStrategy):
    requires_surrogate = False
    _required_children = ("algorithm",)


def _nested(inner_strategy: Any, **outer: Any) -> Optimizer:
    inner = Optimizer(strategy=inner_strategy, initializer=None, termination=None)
    return diagnostics_root(InnerOptimizationStrategy(inner=inner, **outer))


def test_outer_requirement_ignores_inner_surrogate_manager() -> None:
    problem = optional_constraint_sphere_problem()
    inner_strategy = _ValidStrategy()
    inner_strategy.requires_surrogate = True
    inner_strategy.acquisition = MeanPrediction()
    inner_strategy.surrogate_manager = rbf_surrogate_manager()
    inner = Optimizer(strategy=inner_strategy, initializer=None, termination=None)
    outer_strategy = _RequiringStrategy()
    outer_strategy.acquisition = MeanPrediction()
    outer_strategy.inner = inner
    root = diagnostics_root(outer_strategy)

    missing = diagnostics_for_code(root, problem, "missing_surrogate_manager")

    assert len(missing) == 1
    assert missing[0].severity is Severity.ERROR
    assert missing[0].path == Position.parse("strategy.surrogate_manager")


def test_required_child_that_is_an_inner_optimization_is_not_missing() -> None:
    problem = optional_constraint_sphere_problem()
    inner = Optimizer(strategy=_ValidStrategy(), initializer=None, termination=None)
    strategy = InnerOptimizationStrategy(inner=inner)
    strategy._required_children = ("inner",)
    root = diagnostics_root(strategy)

    assert diagnostics_for_code(root, problem, "missing_required_component") == []


def test_inner_optimization_in_algorithm_slot_is_a_protocol_mismatch() -> None:
    problem = optional_constraint_sphere_problem()
    inner = Optimizer(strategy=_ValidStrategy(), initializer=None, termination=None)
    strategy = _BrokenStrategy()
    strategy.algorithm = inner
    root = diagnostics_root(strategy)

    mismatches = diagnostics_for_code(root, problem, "component_protocol_mismatch")

    assert [(item.severity, item.path) for item in mismatches] == [
        (Severity.ERROR, Position.parse("strategy.algorithm"))
    ]
    assert diagnostics_for_code(root, problem, "missing_required_component") == []


@pytest.mark.parametrize(
    ("inner_strategy", "path"),
    (
        (None, "strategy.inner.strategy"),
        (_BrokenStrategy(), "strategy.inner.strategy.algorithm"),
    ),
    ids=("missing-strategy", "missing-required-child"),
)
def test_placed_inner_optimization_is_checked_at_its_absolute_position(
    inner_strategy: Any, path: str
) -> None:
    problem = optional_constraint_sphere_problem()
    root = _nested(inner_strategy)

    missing = diagnostics_for_code(root, problem, "missing_required_component")

    assert [item.path for item in missing] == [Position.parse(path)]
    assert validate_preparation(root, problem) == [str(missing[0])]


def test_inner_requirement_fault_uses_the_root_code_at_its_absolute_position() -> None:
    problem = optional_constraint_sphere_problem()
    broken = _RequiringStrategy()
    broken.acquisition = MeanPrediction()
    root_only = diagnostics_root(broken)
    inner = Optimizer(strategy=_RequiringStrategy(), initializer=None, termination=None)
    inner.strategy.acquisition = MeanPrediction()
    nested = diagnostics_root(InnerOptimizationStrategy(inner=inner))

    root_missing = diagnostics_for_code(root_only, problem, "missing_surrogate_manager")
    inner_missing = diagnostics_for_code(nested, problem, "missing_surrogate_manager")

    assert len(root_missing) == 1
    assert len(inner_missing) == 1
    assert root_missing[0].path == Position.parse("strategy.surrogate_manager")
    assert inner_missing[0].path == Position.parse(
        "strategy.inner.strategy.surrogate_manager"
    )
    assert (
        inner_missing[0].severity,
        inner_missing[0].code,
        inner_missing[0].resolutions,
    ) == (
        root_missing[0].severity,
        root_missing[0].code,
        root_missing[0].resolutions,
    )


def test_outer_feedback_ancestor_does_not_resolve_an_inner_prediction_input() -> None:
    problem = optional_constraint_sphere_problem()
    inner_strategy = _ValidStrategy()
    inner_strategy.feedback_builder = PredictedFeedback()
    carrier = PredictedFeedback()
    carrier.inner = Optimizer(
        strategy=inner_strategy, initializer=None, termination=None
    )
    root = diagnostics_root(InnerOptimizationStrategy(extra=carrier))

    unresolved = diagnostics_for_code(root, problem, "unresolved_input")

    assert {item.path for item in unresolved} == {
        Position.parse("strategy.extra"),
        Position.parse("strategy.extra.inner.strategy.feedback_builder"),
    }


def test_outer_delivery_ignores_inner_evaluation_planner() -> None:
    problem = optional_constraint_sphere_problem()
    inner_strategy = InnerOptimizationStrategy(
        algorithm=baseline_ga(problem),
    )
    inner_strategy.evaluation_planner = RepeatedEvaluation(2)
    root = _nested(
        inner_strategy,
        algorithm=PartialFeedbackRequiringAlgorithm(),
        completion="partial_allowed",
    )

    diagnostics = diagnostics_for_code(root, problem, "missing_runtime_capability")

    assert diagnostics == []
    assert validate_preparation(root, problem) == []


def test_inner_delivery_fault_uses_its_own_mode_at_its_absolute_position() -> None:
    problem = optional_constraint_sphere_problem()
    broken = InnerOptimizationStrategy(
        algorithm=PartialFeedbackRequiringAlgorithm(), completion="complete_batch"
    )
    root_only = diagnostics_root(broken)
    inner_strategy = InnerOptimizationStrategy(
        algorithm=PartialFeedbackRequiringAlgorithm(), completion="complete_batch"
    )
    nested = diagnostics_root(
        InnerOptimizationStrategy(
            inner=Optimizer(
                strategy=inner_strategy, initializer=None, termination=None
            ),
            completion="partial_allowed",
        )
    )

    root_missing = diagnostics_for_code(
        root_only, problem, "missing_runtime_capability"
    )
    inner_missing = diagnostics_for_code(nested, problem, "missing_runtime_capability")

    assert len(root_missing) == 1
    assert len(inner_missing) == 1
    assert root_missing[0].path == Position.parse("strategy.algorithm")
    assert inner_missing[0].path == Position.parse("strategy.inner.strategy.algorithm")
    assert inner_missing[0].severity is Severity.ERROR
    assert inner_missing[0].code == root_missing[0].code
    assert inner_missing[0].resolutions == root_missing[0].resolutions


def test_inner_problem_dependent_check_waits_for_the_inner_problem() -> None:
    problem = optional_constraint_sphere_problem()
    control = diagnostics_root(InnerOptimizationStrategy(extra=SwapMutation()))
    nested = _nested(InnerOptimizationStrategy(extra=SwapMutation()))

    control_diagnostics = diagnostics_for_code(
        control, problem, "incompatible_representation"
    )
    nested_diagnostics = diagnostics_for_code(
        nested, problem, "incompatible_representation"
    )

    assert [item.path for item in control_diagnostics] == [
        Position.parse("strategy.extra")
    ]
    assert nested_diagnostics == []


def test_inner_declarations_stay_out_of_outer_runtime_columns() -> None:
    problem = optional_constraint_sphere_problem()
    inner = Optimizer(strategy=_ValidStrategy(), initializer=None, termination=None)
    inner.nested = NamedScoreColumns("nested_only")
    inner.conflict = IntegerScoreColumns()
    outer_strategy = InnerOptimizationStrategy(
        inner=inner, extra=NamedScoreColumns("outer_only")
    )
    outer_strategy.conflict = NamedScoreColumns("score")
    root = diagnostics_root(outer_strategy)

    with closing(
        _runtime_configured(root, problem, SerialEvaluator(), seed=7)
    ) as runtime:
        schema = runtime.optimization.published.population.schema
        assert "outer_only" in schema
        assert "nested_only" not in schema
        assert np.dtype(schema["score"].dtype) == np.dtype(np.float64)


def test_inner_part_columns_are_computed_by_the_same_function() -> None:
    problem = optional_constraint_sphere_problem()
    inner = Optimizer(strategy=_ValidStrategy(), initializer=None, termination=None)
    inner.nested = NamedScoreColumns("nested_only")
    inner.conflict = IntegerScoreColumns()
    outer_strategy = InnerOptimizationStrategy(
        inner=inner, extra=NamedScoreColumns("outer_only")
    )
    outer_strategy.conflict = NamedScoreColumns("score")
    root = diagnostics_root(outer_strategy)
    tree = build_tree(root)
    parts = _optimization_parts(tree)
    inner_position = tree.position_of(inner)

    assert set(parts) == {Position.root(), inner_position}
    outer_attributes, outer_declared, outer_first = _columns(
        problem, parts[Position.root()]
    )
    inner_attributes, inner_declared, inner_first = _columns(
        problem, parts[inner_position]
    )

    assert "nested_only" not in {item.name for item in outer_attributes}
    assert "outer_only" in {item.name for item in outer_attributes}
    assert outer_first["outer_only"] == Position.parse("strategy.extra")
    assert "outer_only" not in {item.name for item in inner_attributes}
    assert "nested_only" in {item.name for item in inner_attributes}
    assert inner_first["nested_only"] == Position.parse("strategy.inner.nested")
    assert set(outer_declared) == {
        Position.parse("strategy.extra"),
        Position.parse("strategy.conflict"),
    }
    assert set(inner_declared) == {
        Position.parse("strategy.inner.nested"),
        Position.parse("strategy.inner.conflict"),
    }
