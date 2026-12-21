"""Preparation checks for components, shapes, the evaluator and the handler."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from test_generation_based_runtime import _gb
from test_individual_based_runtime import _ga, _ib, _problem
from test_pre_selection_runtime import _ps
from test_preparation_diagnostics import _root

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
    preparation_diagnostics,
    validate_preparation,
)
from saealib.initializers import RandomInitializer as DrivenRandom
from saealib.problem.constraint import ConstraintHandler, StaticToleranceHandler
from saealib.strategies import OptimizationStrategy
from saealib.strategies.direct import DirectStrategy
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


class _IndependentEvaluator:
    def submit(self, request, problem):
        raise NotImplementedError

    def collect(self, handle, *, wait: bool = True):
        raise NotImplementedError

    def acknowledge(self, handle, sequence: int) -> None:
        raise NotImplementedError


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


class _MovingHandler(ConstraintHandler):
    def compute_cv(self, constraints, x, g):
        return 0.0

    def on_generation_end(self, gen, population) -> None:
        return None


def _strategy(kind: str, problem: Problem) -> Any:
    if kind == "direct":
        return DirectStrategy(n_offspring=3, algorithm=_ga(problem))
    if kind == "ib":
        return _ib(problem)
    if kind == "ps":
        return _ps(problem, algorithm=_ga(problem))
    assert kind == "gb"
    return _gb(problem, gen_ctrl=0, manager=None, acquisition=None)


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


def _two_objective_problem() -> Problem:
    return Problem(
        func=lambda x: np.asarray(
            [
                float(np.sum(np.asarray(x, dtype=float) ** 2)),
                float(np.sum(np.asarray(x, dtype=float) ** 2)),
            ]
        ),
        dim=2,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )


def _handler_problem(handler: ConstraintHandler) -> Problem:
    return Problem(
        func=lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        handler=handler,
    )


def _diagnostics_for(
    root: Optimizer,
    problem: Problem,
    code: str,
    *,
    evaluator: object | None = None,
) -> list[Any]:
    _, diagnostics = preparation_diagnostics(root, problem, evaluator=evaluator)
    return [item for item in diagnostics if item.code == code]


def _assert_valid(
    root: Optimizer,
    problem: Problem,
    code: str,
    *,
    evaluator: object | None = None,
) -> None:
    assert _diagnostics_for(root, problem, code, evaluator=evaluator) == []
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
    problem = _problem()
    strategy = _strategy(kind, problem)
    root = _root(strategy)
    _assert_valid(root, problem, "missing_required_component")

    setattr(strategy, name, None)
    missing = _diagnostics_for(root, problem, "missing_required_component")
    assert len(missing) == 1
    diagnostic = missing[0]
    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == Position.parse(f"strategy.{name}")
    assert f"{name} is not set" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]


def test_missing_root_strategy_is_reported() -> None:
    problem = _problem()
    root = _root(_strategy("direct", problem))
    root.strategy = None

    missing = _diagnostics_for(root, problem, "missing_required_component")
    assert len(missing) == 1
    diagnostic = missing[0]
    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == Position.parse("strategy")
    assert "strategy is not set" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]


def test_custom_strategy_with_optional_initializer_and_termination_is_valid() -> None:
    problem = _problem()
    root = Optimizer(
        strategy=OptimizationStrategy(), initializer=None, termination=None
    )

    assert _diagnostics_for(root, problem, "missing_required_component") == []
    assert _diagnostics_for(root, problem, "component_protocol_mismatch") == []
    assert validate_preparation(root, problem) == []


def test_inconsistent_evaluator_lifecycle_is_reported() -> None:
    problem = _problem()
    root = _root(_strategy("direct", problem))
    partial = _PartialEvaluator()

    lifecycle = _diagnostics_for(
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
        _IndependentEvaluator(),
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
    problem = _problem()
    kind = "ib" if slot in ("surrogate_manager", "acquisition") else "direct"
    strategy = _strategy(kind, problem)
    root = _root(strategy)
    _assert_valid(root, problem, "component_protocol_mismatch")

    if slot in ("strategy", "initializer", "comparator"):
        wrong = _ga(problem) if wrong_role == "algorithm" else MeanPrediction()
        setattr(root, slot, wrong)
        path = Position.parse(slot)
    else:
        wrong = MeanPrediction() if wrong_role == "acquisition" else _ga(problem)
        setattr(strategy, slot, wrong)
        path = Position.parse(f"strategy.{slot}")

    missing_protocol = _diagnostics_for(root, problem, "component_protocol_mismatch")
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
    problem = _problem()
    root = _root_with_comparator(
        _strategy("direct", problem),
        problem,
        ParetoComparator(direction=np.array([-1.0, -1.0])),
    )

    mismatches = _diagnostics_for(root, problem, "direction_length_mismatch")
    assert len(mismatches) == 1
    diagnostic = mismatches[0]
    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == Position.parse("comparator")
    assert "direction length (2)" in diagnostic.message
    assert "problem.n_obj (1)" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]
    valid_root = _root_with_comparator(
        _strategy("direct", problem),
        problem,
        ParetoComparator(direction=np.array([-1.0])),
    )
    _assert_valid(valid_root, problem, "direction_length_mismatch")


def test_direction_length_mismatch_is_reported_for_acquisition() -> None:
    problem = _problem()
    root = _root(
        _ib(problem, acquisition=MeanPrediction(direction=np.array([1.0, 1.0])))
    )

    mismatches = _diagnostics_for(root, problem, "direction_length_mismatch")
    assert len(mismatches) == 1
    diagnostic = mismatches[0]
    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == Position.parse("strategy.acquisition")
    assert "MeanPrediction direction length (2)" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]
    valid_problem = _problem()
    valid_root = _root(
        _ib(valid_problem, acquisition=MeanPrediction(direction=np.array([1.0])))
    )
    _assert_valid(valid_root, valid_problem, "direction_length_mismatch")


def test_composite_acquisition_children_are_checked_at_their_positions() -> None:
    problem = _problem()
    composite = CompositeAcquisition(
        {
            "good": MeanPrediction(direction=np.array([-1.0])),
            "bad": MeanPrediction(direction=np.array([-1.0, -1.0])),
        },
        combine_fn=product_combine,
    )
    root = _root(_ib(problem, acquisition=composite))

    diagnostics = _diagnostics_for(root, problem, "direction_length_mismatch")
    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == Position.parse('strategy.acquisition.acquisitions["bad"]')
    assert "direction length (2)" in diagnostic.message
    valid_problem = _problem()
    valid_composite = CompositeAcquisition(
        {
            "good": MeanPrediction(direction=np.array([-1.0])),
            "other": MeanPrediction(direction=np.array([-1.0])),
        },
        combine_fn=product_combine,
    )
    valid_root = _root(_ib(valid_problem, acquisition=valid_composite))
    _assert_valid(valid_root, valid_problem, "direction_length_mismatch")


def test_cannot_verify_direction_length_is_a_warning() -> None:
    for direction in (_UnmeasurableDirection(), object()):
        problem = _problem()
        root = _root(_ib(problem, acquisition=MeanPrediction(direction=direction)))

        diagnostics = _diagnostics_for(root, problem, "cannot_verify_direction_length")
        assert len(diagnostics) == 1
        diagnostic = diagnostics[0]
        assert diagnostic.severity is Severity.WARNING
        assert diagnostic.path == Position.parse("strategy.acquisition")
        assert "cannot be determined" in diagnostic.message
        assert validate_preparation(root, problem) == []

    problem = _problem()
    root = _root_with_comparator(
        _strategy("direct", problem),
        problem,
        _UnmeasurableComparator(),
    )
    diagnostics = _diagnostics_for(root, problem, "cannot_verify_direction_length")
    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.path == Position.parse("comparator")
    assert "cannot be determined" in diagnostic.message
    assert validate_preparation(root, problem) == []
    valid_root = _root_with_comparator(
        _strategy("direct", problem),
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
    problem = _problem()
    strategy = _ib(problem)
    strategy.acquisition = _RaisingDirectionAcquisition(error)
    root = _root(strategy)

    diagnostics = _diagnostics_for(root, problem, "cannot_verify_direction_length")
    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.path == Position.parse("strategy.acquisition")
    assert "cannot be determined" in diagnostic.message
    assert validate_preparation(root, problem) == []


def test_objective_count_mismatch_is_reported_for_comparator_weights() -> None:
    problem = _problem()
    root = _root_with_comparator(
        _strategy("direct", problem),
        problem,
        _BadWeightsComparator(),
    )

    diagnostics = _diagnostics_for(root, problem, "objective_count_mismatch")
    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == Position.parse("comparator")
    assert "weights (2)" in diagnostic.message
    assert "problem.n_obj (1)" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]
    valid_root = _root_with_comparator(
        _strategy("direct", problem),
        problem,
        SingleObjectiveComparator(direction=-1.0),
    )
    _assert_valid(valid_root, problem, "objective_count_mismatch")


def test_reference_points_dimension_mismatch_is_reported() -> None:
    problem = _two_objective_problem()
    root = _root_with_comparator(
        _strategy("direct", problem),
        problem,
        NSGA3Comparator(reference_points=np.full((4, 3), 1.0 / 3.0)),
    )

    diagnostics = _diagnostics_for(root, problem, "reference_points_dimension_mismatch")
    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == Position.parse("comparator")
    assert "reference point dimension (3)" in diagnostic.message
    assert "problem.n_obj (2)" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]
    valid_root = _root_with_comparator(
        _strategy("direct", problem),
        problem,
        NSGA3Comparator(reference_points=np.full((4, 2), 0.5)),
    )
    _assert_valid(valid_root, problem, "reference_points_dimension_mismatch")


def test_constraint_handler_threshold_moves_is_a_warning() -> None:
    problem = _handler_problem(_MovingHandler())
    root = _root(_strategy("direct", problem))

    diagnostics = _diagnostics_for(root, problem, "constraint_handler_threshold_moves")
    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.path == ContractPath(components=("optimizer", "problem"))
    assert "_MovingHandler overrides on_generation_end" in diagnostic.message
    assert "eps_cv" in diagnostic.message
    assert "EpsilonSchedule" in diagnostic.message
    assert any("Runtime.add_controller()" in text for text in diagnostic.resolutions)
    assert any("cv_aggregator" in text for text in diagnostic.resolutions)
    assert all(
        "Optimizer.add_controller" not in text for text in diagnostic.resolutions
    )
    assert validate_preparation(root, problem) == []
    valid_problem = _handler_problem(StaticToleranceHandler())
    valid_root = _root(_strategy("direct", valid_problem))
    _assert_valid(valid_root, valid_problem, "constraint_handler_threshold_moves")
