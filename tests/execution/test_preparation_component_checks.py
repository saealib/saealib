"""Preparation checks for components, shapes, the evaluator and the handler."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.component_fakes import IndependentEvaluator
from _support.problems import (
    identical_objective_sphere_problem,
    optional_constraint_sphere_problem,
)
from _support.strategy_builders import (
    baseline_ga,
    diagnostics_for_code,
    diagnostics_root,
    individual_strategy,
    strategy_of_kind,
)

from saealib import Problem, max_gen
from saealib.acquisition import CompositeAcquisition, MeanPrediction
from saealib.comparators import (
    NSGA3Comparator,
    ParetoComparator,
    SingleObjectiveComparator,
)
from saealib.component.position import Position
from saealib.diagnostics import ContractPath, Severity
from saealib.evaluators import (
    Evaluator,
    SerialEvaluator,
)
from saealib.execution.driving import Optimizer
from saealib.execution.preparation import (
    validate_preparation,
)
from saealib.initializers import RandomInitializer as DrivenRandom
from saealib.strategies import OptimizationStrategy
from saealib.surrogate.manager import product_combine


class _PartialEvaluator(Evaluator):
    def evaluate_batch(self, x, problem):
        raise NotImplementedError

    def submit(self, request, problem):
        return super().submit(request, problem)


class _CompleteEvaluator(_PartialEvaluator):
    def collect(self, handle, *, wait: bool = True):
        return super().collect(handle, wait=wait)

    def acknowledge(self, handle, sequence: int) -> None:
        super().acknowledge(handle, sequence)


class _UnmeasurableDirection:
    def __len__(self) -> int:
        raise TypeError("length unavailable")


class _UnmeasurableComparator(SingleObjectiveComparator):
    def __init__(self) -> None:
        super().__init__(direction=-1.0)
        self.direction = _UnmeasurableDirection()


class _RaisingDirectionAcquisition(MeanPrediction):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    @property
    def direction(self):
        raise self.error

    @direction.setter
    def direction(self, value) -> None:
        pass


class _BadWeightsComparator(SingleObjectiveComparator):
    def __init__(self) -> None:
        super().__init__(direction=-1.0)
        self.weights = np.array([-1.0, -1.0])


def _root_with_comparator(
    strategy: Any, problem: Problem, comparator: Any
) -> Optimizer:
    root = Optimizer(
        strategy=strategy,
        initializer=DrivenRandom(8, 5),
        termination=max_gen(2),
        comparator=comparator,
    )
    from saealib.execution._bindings import _ensure_comparator

    _ensure_comparator(root, problem)
    return root


def _assert_valid(
    root: Optimizer,
    problem: Problem,
    code: str,
    *,
    evaluator: object | None = None,
) -> None:
    assert diagnostics_for_code(root, problem, code, evaluator=evaluator) == []
    assert validate_preparation(root, problem, evaluator=evaluator) == []


@pytest.mark.parametrize(
    ("kind", "name"),
    (
        ("direct", "algorithm"),
        ("direct", "evaluation_planner"),
        ("direct", "feedback_builder"),
        ("ib", "algorithm"),
        ("ib", "surrogate_manager"),
        ("ib", "acquisition"),
        ("ib", "evaluation_planner"),
        ("ib", "feedback_builder"),
        ("ps", "algorithm"),
        ("ps", "surrogate_manager"),
        ("ps", "acquisition"),
        ("ps", "evaluation_planner"),
        ("ps", "feedback_builder"),
        ("gb", "algorithm"),
        ("gb", "evaluation_planner"),
        ("gb", "feedback_builder"),
    ),
)
def test_missing_declared_strategy_child_is_reported(kind: str, name: str) -> None:
    problem = optional_constraint_sphere_problem()
    strategy = strategy_of_kind(kind, problem)
    root = diagnostics_root(strategy)
    _assert_valid(root, problem, "missing_required_component")

    setattr(strategy, name, None)
    missing = diagnostics_for_code(root, problem, "missing_required_component")
    assert len(missing) == 1
    diagnostic = missing[0]
    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == Position.parse(f"strategy.{name}")
    assert f"{name} is not set" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]


def test_missing_root_strategy_is_reported() -> None:
    problem = optional_constraint_sphere_problem()
    root = diagnostics_root(strategy_of_kind("direct", problem))
    root.strategy = None

    missing = diagnostics_for_code(root, problem, "missing_required_component")
    assert len(missing) == 1
    diagnostic = missing[0]
    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == Position.parse("strategy")
    assert "strategy is not set" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]


def test_custom_strategy_with_optional_initializer_and_termination_is_valid() -> None:
    problem = optional_constraint_sphere_problem()
    root = Optimizer(
        strategy=OptimizationStrategy(), initializer=None, termination=None
    )

    assert diagnostics_for_code(root, problem, "missing_required_component") == []
    assert diagnostics_for_code(root, problem, "component_protocol_mismatch") == []
    assert validate_preparation(root, problem) == []


def test_inconsistent_evaluator_lifecycle_is_reported() -> None:
    problem = optional_constraint_sphere_problem()
    root = diagnostics_root(strategy_of_kind("direct", problem))
    partial = _PartialEvaluator()

    lifecycle = diagnostics_for_code(
        root, problem, "inconsistent_evaluator_lifecycle", evaluator=partial
    )
    assert len(lifecycle) == 1
    diagnostic = lifecycle[0]
    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == ContractPath(components=("evaluator",))
    assert "submit(), collect(), and acknowledge()" in diagnostic.message
    assert validate_preparation(root, problem, evaluator=partial) == [str(diagnostic)]
    for evaluator in (
        None,
        SerialEvaluator(),
        _CompleteEvaluator(),
        IndependentEvaluator(),
    ):
        _assert_valid(
            root, problem, "inconsistent_evaluator_lifecycle", evaluator=evaluator
        )


@pytest.mark.parametrize(
    ("slot", "expected_role", "wrong_role"),
    (
        ("strategy", "strategy", "algorithm"),
        ("initializer", "initialization", "algorithm"),
        ("comparator", "comparator", "algorithm"),
        ("algorithm", "algorithm", "acquisition"),
        ("evaluation_planner", "evaluation_planner", "acquisition"),
        ("feedback_builder", "feedback", "acquisition"),
        ("surrogate_manager", "surrogate_manager", "acquisition"),
        ("acquisition", "acquisition", "algorithm"),
    ),
)
def test_component_protocol_mismatch_is_reported_for_wrong_role_slot(
    slot: str, expected_role: str, wrong_role: str
) -> None:
    problem = optional_constraint_sphere_problem()
    kind = "ib" if slot in ("surrogate_manager", "acquisition") else "direct"
    strategy = strategy_of_kind(kind, problem)
    root = diagnostics_root(strategy)
    _assert_valid(root, problem, "component_protocol_mismatch")

    if slot in ("strategy", "initializer", "comparator"):
        wrong = baseline_ga(problem) if wrong_role == "algorithm" else MeanPrediction()
        setattr(root, slot, wrong)
        path = Position.parse(slot)
    else:
        wrong = (
            MeanPrediction() if wrong_role == "acquisition" else baseline_ga(problem)
        )
        setattr(strategy, slot, wrong)
        path = Position.parse(f"strategy.{slot}")

    missing_protocol = diagnostics_for_code(
        root, problem, "component_protocol_mismatch"
    )
    assert len(missing_protocol) == 1
    diagnostic = missing_protocol[0]
    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == path
    assert (
        f"in the {slot} position does not carry the required {expected_role!r} role"
        in diagnostic.message
    )
    assert validate_preparation(root, problem) == [str(diagnostic)]


def test_direction_length_mismatch_is_reported_for_comparator() -> None:
    problem = optional_constraint_sphere_problem()
    root = _root_with_comparator(
        strategy_of_kind("direct", problem),
        problem,
        ParetoComparator(direction=np.array([-1.0, -1.0])),
    )

    mismatches = diagnostics_for_code(root, problem, "direction_length_mismatch")
    assert len(mismatches) == 1
    diagnostic = mismatches[0]
    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == Position.parse("comparator")
    assert "direction length (2)" in diagnostic.message
    assert "problem.n_obj (1)" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]
    valid_root = _root_with_comparator(
        strategy_of_kind("direct", problem),
        problem,
        ParetoComparator(direction=np.array([-1.0])),
    )
    _assert_valid(valid_root, problem, "direction_length_mismatch")


def test_direction_length_mismatch_is_reported_for_acquisition() -> None:
    problem = optional_constraint_sphere_problem()
    root = diagnostics_root(
        individual_strategy(
            problem, acquisition=MeanPrediction(direction=np.array([1.0, 1.0]))
        )
    )

    mismatches = diagnostics_for_code(root, problem, "direction_length_mismatch")
    assert len(mismatches) == 1
    diagnostic = mismatches[0]
    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == Position.parse("strategy.acquisition")
    assert "MeanPrediction direction length (2)" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]
    valid_problem = optional_constraint_sphere_problem()
    valid_root = diagnostics_root(
        individual_strategy(
            valid_problem, acquisition=MeanPrediction(direction=np.array([1.0]))
        )
    )
    _assert_valid(valid_root, valid_problem, "direction_length_mismatch")


def test_composite_acquisition_children_are_checked_at_their_positions() -> None:
    problem = optional_constraint_sphere_problem()
    composite = CompositeAcquisition(
        {
            "good": MeanPrediction(direction=np.array([-1.0])),
            "bad": MeanPrediction(direction=np.array([-1.0, -1.0])),
        },
        combine_fn=product_combine,
    )
    root = diagnostics_root(individual_strategy(problem, acquisition=composite))

    diagnostics = diagnostics_for_code(root, problem, "direction_length_mismatch")
    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == Position.parse('strategy.acquisition.acquisitions["bad"]')
    assert "direction length (2)" in diagnostic.message
    valid_problem = optional_constraint_sphere_problem()
    valid_composite = CompositeAcquisition(
        {
            "good": MeanPrediction(direction=np.array([-1.0])),
            "other": MeanPrediction(direction=np.array([-1.0])),
        },
        combine_fn=product_combine,
    )
    valid_root = diagnostics_root(
        individual_strategy(valid_problem, acquisition=valid_composite)
    )
    _assert_valid(valid_root, valid_problem, "direction_length_mismatch")


def test_cannot_verify_direction_length_is_a_warning() -> None:
    for direction in (_UnmeasurableDirection(), object()):
        problem = optional_constraint_sphere_problem()
        root = diagnostics_root(
            individual_strategy(
                problem, acquisition=MeanPrediction(direction=direction)
            )
        )

        diagnostics = diagnostics_for_code(
            root, problem, "cannot_verify_direction_length"
        )
        assert len(diagnostics) == 1
        diagnostic = diagnostics[0]
        assert diagnostic.severity is Severity.WARNING
        assert diagnostic.path == Position.parse("strategy.acquisition")
        assert "cannot be determined" in diagnostic.message
        assert validate_preparation(root, problem) == []

    problem = optional_constraint_sphere_problem()
    root = _root_with_comparator(
        strategy_of_kind("direct", problem),
        problem,
        _UnmeasurableComparator(),
    )
    diagnostics = diagnostics_for_code(root, problem, "cannot_verify_direction_length")
    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.path == Position.parse("comparator")
    assert "cannot be determined" in diagnostic.message
    assert validate_preparation(root, problem) == []
    valid_root = _root_with_comparator(
        strategy_of_kind("direct", problem),
        problem,
        SingleObjectiveComparator(direction=-1.0),
    )
    _assert_valid(valid_root, problem, "cannot_verify_direction_length")


@pytest.mark.parametrize(
    "error",
    (
        RuntimeError("direction lookup failed"),
        AttributeError("direction lookup failed"),
    ),
    ids=("runtime-error", "attribute-error"),
)
def test_cannot_verify_direction_length_when_direction_raises(
    error: Exception,
) -> None:
    problem = optional_constraint_sphere_problem()
    strategy = individual_strategy(problem)
    strategy.acquisition = _RaisingDirectionAcquisition(error)
    root = diagnostics_root(strategy)

    diagnostics = diagnostics_for_code(root, problem, "cannot_verify_direction_length")
    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.path == Position.parse("strategy.acquisition")
    assert "cannot be determined" in diagnostic.message
    assert validate_preparation(root, problem) == []


def test_objective_count_mismatch_is_reported_for_comparator_weights() -> None:
    problem = optional_constraint_sphere_problem()
    root = _root_with_comparator(
        strategy_of_kind("direct", problem),
        problem,
        _BadWeightsComparator(),
    )

    diagnostics = diagnostics_for_code(root, problem, "objective_count_mismatch")
    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == Position.parse("comparator")
    assert "weights (2)" in diagnostic.message
    assert "problem.n_obj (1)" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]
    valid_root = _root_with_comparator(
        strategy_of_kind("direct", problem),
        problem,
        SingleObjectiveComparator(direction=-1.0),
    )
    _assert_valid(valid_root, problem, "objective_count_mismatch")


def test_reference_points_dimension_mismatch_is_reported() -> None:
    problem = identical_objective_sphere_problem()
    root = _root_with_comparator(
        strategy_of_kind("direct", problem),
        problem,
        NSGA3Comparator(reference_points=np.full((4, 3), 1.0 / 3.0)),
    )

    diagnostics = diagnostics_for_code(
        root, problem, "reference_points_dimension_mismatch"
    )
    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == Position.parse("comparator")
    assert "reference point dimension (3)" in diagnostic.message
    assert "problem.n_obj (2)" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]
    valid_root = _root_with_comparator(
        strategy_of_kind("direct", problem),
        problem,
        NSGA3Comparator(reference_points=np.full((4, 2), 0.5)),
    )
    _assert_valid(valid_root, problem, "reference_points_dimension_mismatch")
