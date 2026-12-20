"""Defaults filled for an optimizer before its components are converted."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from saealib import (
    PSO,
    DirectStrategy,
    GenerationBasedStrategy,
    IndividualBasedStrategy,
    NSGA3Comparator,
    PreSelectionStrategy,
    Problem,
    max_gen,
)
from saealib.diagnostics import Severity
from saealib.exceptions import ConfigurationError
from saealib.execution import driving
from saealib.execution.bindings import _fill_defaults
from saealib.execution.conversion import _convert_components
from saealib.execution.initializer import LHSInitializer, RandomInitializer
from saealib.execution.islands import Islands
from saealib.execution.preparation import preparation_diagnostics
from saealib.registry import to_spec
from saealib.strategies.ib import _IndividualBasedStrategyComponent
from saealib.termination import Termination
from saealib.variables import CategoricalVariable, ContinuousVariable, IntegerVariable


def _problem() -> Problem:
    return Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0] * 3,
        ub=[5.0] * 3,
    )


def _biobjective_problem() -> Problem:
    return Problem(
        func=lambda x: np.asarray(
            [
                float(np.sum(np.asarray(x, dtype=float) ** 2)),
                float(np.sum((np.asarray(x, dtype=float) - 1.0) ** 2)),
            ]
        ),
        dim=2,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )


def _mixed_problem() -> Problem:
    return Problem(
        func=lambda x: np.sum(x),
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[
            ContinuousVariable(0.0, 1.0),
            IntegerVariable(1, 5),
            CategoricalVariable(["a", "b", "c"]),
        ],
    )


def _kind(type_name: str) -> str:
    last = type_name.rsplit(".", 1)[-1]
    aliases = {
        "_StrategyRatioPlanner": "RatioEvaluation",
        "_StrategyTopKPlanner": "TopKEvaluation",
    }
    if last in aliases:
        return aliases[last]
    if last.startswith("_") and last.endswith("Component"):
        return last[1:-9]
    return last


def _normalized(spec: Any) -> Any:
    if isinstance(spec, dict):
        if "type" in spec:
            return {
                key: (_kind(value) if key == "type" else _normalized(value))
                for key, value in spec.items()
            }
        return {key: _normalized(value) for key, value in spec.items()}
    if isinstance(spec, list):
        return [_normalized(item) for item in spec]
    return spec


@pytest.mark.parametrize(
    ("problem_factory", "expected_sizes"),
    (
        (_problem, (12, 15, 600)),
        (_biobjective_problem, (8, 10, 400)),
        (_mixed_problem, (12, 15, 600)),
    ),
    ids=("single_objective", "multi_objective", "mixed_variables"),
)
def test_default_composition_and_sizes_are_explicit(problem_factory, expected_sizes):
    problem = problem_factory()
    optimizer = driving.Optimizer(problem)
    _fill_defaults(optimizer, problem)
    optimizer = _convert_components(optimizer)

    strategy = optimizer.strategy
    assert isinstance(strategy, _IndividualBasedStrategyComponent)
    assert type(strategy.algorithm).__name__ == "_GAComponent"
    assert (
        type(strategy.surrogate_manager).__name__ == "_LocalSurrogateManagerComponent"
    )
    assert type(strategy.acquisition).__name__ == "MeanPrediction"
    assert type(strategy.evaluation_planner).__name__ == "_RatioEvaluationComponent"
    assert type(optimizer.initializer).__name__ == "LHSInitializer"
    assert (
        optimizer.initializer.n_init_population,
        optimizer.initializer.n_init_archive,
        optimizer.termination.conditions[0].value,
    ) == expected_sizes


@pytest.mark.parametrize(
    ("strategy_factory", "algorithm_type", "filled_children"),
    (
        (
            lambda: IndividualBasedStrategy(0.1),
            "_GAComponent",
            {"algorithm", "surrogate_manager", "acquisition"},
        ),
        (
            lambda: GenerationBasedStrategy(5),
            "_GAComponent",
            {"algorithm", "surrogate_manager", "acquisition"},
        ),
        (DirectStrategy, "_GAComponent", {"algorithm"}),
        (
            lambda: PreSelectionStrategy(8, 2),
            "_GAComponent",
            {"algorithm", "surrogate_manager", "acquisition"},
        ),
        (
            lambda: IndividualBasedStrategy(0.1, algorithm=PSO()),
            "_PSOComponent",
            {"surrogate_manager", "acquisition"},
        ),
    ),
    ids=("individual_based", "generation_based", "direct", "pre_selection", "pso"),
)
def test_omitted_strategy_children_have_the_expected_defaults(
    strategy_factory, algorithm_type, filled_children
):
    problem = _problem()
    optimizer = driving.Optimizer(problem, strategy=strategy_factory())
    _fill_defaults(optimizer, problem)
    optimizer = _convert_components(optimizer)

    strategy = optimizer.strategy
    assert type(strategy.algorithm).__name__ == algorithm_type
    if "surrogate_manager" in filled_children:
        assert (
            type(strategy.surrogate_manager).__name__
            == "_LocalSurrogateManagerComponent"
        )
        assert type(strategy.acquisition).__name__ == "MeanPrediction"
    assert {
        record[0] for record in strategy._default_component_provenance
    } >= filled_children | {"evaluation_planner", "feedback_builder"}
    assert (
        optimizer.initializer.n_init_population,
        optimizer.initializer.n_init_archive,
    ) == (12, 15)


def test_omitted_and_explicit_none_have_distinct_meanings() -> None:
    problem = _problem()
    omitted = driving.Optimizer(problem)
    _fill_defaults(omitted, problem)
    omitted = _convert_components(omitted)
    assert isinstance(omitted.initializer, LHSInitializer)
    assert isinstance(omitted.termination, Termination)
    assert omitted._omitted_components == set()

    explicit = driving.Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.1),
        initializer=None,
        termination=None,
    )
    _fill_defaults(explicit, problem)
    explicit = _convert_components(explicit)
    assert explicit.initializer is None
    assert explicit.termination is None
    assert isinstance(explicit.strategy, _IndividualBasedStrategyComponent)


def test_inner_omitted_termination_is_refused_with_its_position() -> None:
    problem = _problem()
    inner = driving.Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.4),
        initializer=RandomInitializer(6, 4),
    )
    islands = Islands([inner])
    with pytest.raises(ConfigurationError) as refused:
        _fill_defaults(islands, problem)
    assert "islands[0]" in str(refused.value)
    assert "termination" in str(refused.value)

    container = Islands([])
    _fill_defaults(container, problem)
    assert container.strategy is None
    assert container.initializer is None
    assert container.termination is None

    explicit_inner = driving.Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.4),
        initializer=None,
        termination=None,
    )
    allowed = Islands([explicit_inner])
    allowed.termination = max_gen(1)
    _fill_defaults(allowed, problem)
    converted_allowed = _convert_components(allowed)
    converted_inner = converted_allowed.islands[0]
    assert converted_inner.termination is None
    assert isinstance(converted_inner.strategy, _IndividualBasedStrategyComponent)
    assert isinstance(explicit_inner.strategy, IndividualBasedStrategy)


def test_default_sizes_follow_the_placed_comparator_reference_points() -> None:
    class _ReferencePointComparator:
        direction = None
        reference_points = tuple(object() for _ in range(8))
        aligns_population_to_reference_points = True

    problem = _problem()
    optimizer = driving.Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.1),
        comparator=_ReferencePointComparator(),
    )
    _fill_defaults(optimizer, problem)
    assert optimizer.initializer.n_init_population == 8
    assert optimizer.initializer.n_init_archive == 15


def test_nsga3_defaults_align_population_and_archive_to_reference_points() -> None:
    problem = _biobjective_problem()
    points = np.asarray(
        [[1.0, 0.0], [0.8, 0.2], [0.6, 0.4], [0.4, 0.6], [0.2, 0.8], [0.0, 1.0]]
    )
    optimizer = driving.Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.1),
        comparator=NSGA3Comparator(points, direction=problem.direction),
    )

    _fill_defaults(optimizer, problem)

    assert optimizer.initializer.n_init_population == 8
    assert optimizer.initializer.n_init_archive == 10


def test_filled_defaults_are_reported_by_preparation_provenance() -> None:
    problem = _problem()
    optimizer = driving.Optimizer(problem)
    _fill_defaults(optimizer, problem)
    optimizer = _convert_components(optimizer)
    _, diagnostics = preparation_diagnostics(optimizer, problem)
    selected = {
        (str(item.path), item.severity)
        for item in diagnostics
        if item.code == "component_binding_selected"
    }
    expected = {
        "comparator",
        "initializer",
        "strategy",
        "strategy.algorithm",
        "strategy.surrogate_manager",
        "strategy.acquisition",
        "strategy.evaluation_planner",
        "strategy.feedback_builder",
        "termination",
    }
    assert {
        path for path, severity in selected if severity is Severity.INFO
    } == expected


def test_filling_does_not_change_a_reused_strategy() -> None:
    first_problem = _problem()
    second_problem = _biobjective_problem()
    shared = IndividualBasedStrategy(0.1)

    first = driving.Optimizer(first_problem, strategy=shared)
    _fill_defaults(first, first_problem)
    assert shared.children == {}
    assert first.strategy is not shared
    assert not hasattr(shared, "_default_component_provenance")

    second = driving.Optimizer(second_problem, strategy=shared)
    _fill_defaults(second, second_problem)
    assert shared.children == {}
    assert second.strategy is not shared
    assert second.strategy is not first.strategy
    first = _convert_components(first)
    second = _convert_components(second)
    first_acquisition = _normalized(to_spec(first.strategy.acquisition))
    second_acquisition = _normalized(to_spec(second.strategy.acquisition))
    assert first_acquisition != second_acquisition
    assert first_acquisition["params"]["direction"] == [-1.0]
    assert second_acquisition["params"]["direction"] == [-1.0, -1.0]

    fresh = driving.Optimizer(second_problem, strategy=IndividualBasedStrategy(0.1))
    _fill_defaults(fresh, second_problem)
    fresh = _convert_components(fresh)
    assert second_acquisition == _normalized(to_spec(fresh.strategy.acquisition))


def test_independent_optimizers_receive_independent_default_comparators() -> None:
    problem = _biobjective_problem()
    first = driving.Optimizer(problem)
    second = driving.Optimizer(problem)

    _fill_defaults(first, problem)
    _fill_defaults(second, problem)

    assert first.comparator is not second.comparator
    assert first.comparator.comparator is not second.comparator.comparator
