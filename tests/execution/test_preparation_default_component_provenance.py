"""Default component selections are reported with their provenance."""

from __future__ import annotations

from typing import Any

import pytest
from test_generation_based_runtime import _gb
from test_individual_based_runtime import _ga, _ib, _problem
from test_pre_selection_runtime import _ps
from test_preparation_component_checks import _strategy, _two_objective_problem
from test_preparation_diagnostics import _root
from test_preparation_side_effects import _tree_state

from saealib.comparators import default_comparator
from saealib.component._bindings import _binding_of
from saealib.component.config import capture_configuration
from saealib.component.position import Position
from saealib.component.tree import build_tree
from saealib.diagnostics import Severity
from saealib.execution.driving import Optimizer
from saealib.execution.preparation import (
    preparation_diagnostics,
    validate_preparation,
)
from saealib.feedback import (
    MixedFeedback,
    PredictedFeedback,
    TrueOnlyFeedback,
)
from saealib.planning import (
    EvaluateAll,
    RatioEvaluation,
    TopKEvaluation,
)
from saealib.strategies import OptimizationStrategy
from saealib.strategies.direct import DirectStrategy


def _binding_diagnostics(root: Optimizer, problem: Any) -> list[Any]:
    _, diagnostics = preparation_diagnostics(root, problem)
    return [item for item in diagnostics if item.code == "component_binding_selected"]


def _explicit_strategy(kind: str, problem: Any) -> Any:
    if kind == "direct":
        return DirectStrategy(
            n_offspring=3,
            algorithm=_ga(problem),
            evaluation_planner=EvaluateAll(),
            feedback_builder=TrueOnlyFeedback(),
        )
    if kind == "ib":
        return _ib(
            problem,
            evaluation_planner=RatioEvaluation(0.4),
            feedback_builder=MixedFeedback(),
        )
    if kind == "ps":
        return _ps(
            problem,
            algorithm=_ga(problem),
            evaluation_planner=TopKEvaluation(2),
            feedback_builder=TrueOnlyFeedback(),
        )
    assert kind == "gb"
    return _gb(
        problem,
        gen_ctrl=0,
        manager=None,
        acquisition=None,
        evaluation_planner=EvaluateAll(),
        feedback_builder=TrueOnlyFeedback(),
    )


@pytest.mark.parametrize(
    ("problem_factory", "n_obj", "comparator_name"),
    (
        (_problem, 1, "SingleObjectiveComparator"),
        (_two_objective_problem, 2, "NSGA2Comparator"),
    ),
)
def test_default_comparator_records_component_binding_selected(
    problem_factory: Any, n_obj: int, comparator_name: str
) -> None:
    problem = problem_factory()
    root = Optimizer(
        strategy=OptimizationStrategy(), initializer=None, termination=None
    )
    assert _binding_diagnostics(root, problem) == []

    from saealib.execution._bindings import _ensure_comparator

    _ensure_comparator(root, problem)
    _, diagnostics = preparation_diagnostics(root, problem)
    selected = [
        item for item in diagnostics if item.code == "component_binding_selected"
    ]
    assert len(selected) == 1
    diagnostic = selected[0]
    assert diagnostic.severity is Severity.INFO
    assert diagnostic.path == Position.parse("comparator")
    assert diagnostic.message == (
        f"comparator selected {comparator_name} from framework default: Selected "
        f"from the number of objectives: n_obj = {n_obj} uses {comparator_name}."
    )
    assert validate_preparation(root, problem) == []

    explicit = Optimizer(
        strategy=OptimizationStrategy(),
        initializer=None,
        termination=None,
        comparator=default_comparator(n_obj, problem.direction),
    )
    _ensure_comparator(explicit, problem)
    assert not hasattr(explicit, "_default_component_provenance")
    assert _binding_diagnostics(explicit, problem) == []


@pytest.mark.parametrize(
    ("kind", "strategy_name"),
    (
        ("direct", "DirectStrategy"),
        ("ib", "IndividualBasedStrategy"),
        ("ps", "PreSelectionStrategy"),
        ("gb", "GenerationBasedStrategy"),
    ),
)
def test_driven_strategies_record_default_planner_and_feedback(
    kind: str, strategy_name: str
) -> None:
    problem = _problem()
    strategy = _strategy(kind, problem)
    root = _root(strategy)

    tree, diagnostics = preparation_diagnostics(root, problem)
    selected = [
        item for item in diagnostics if item.code == "component_binding_selected"
    ]
    planner_path = Position.parse("strategy.evaluation_planner")
    feedback_path = Position.parse("strategy.feedback_builder")
    assert [(item.severity, item.path) for item in selected] == [
        (Severity.INFO, planner_path),
        (Severity.INFO, feedback_path),
    ]
    by_path = {item.path: item for item in selected}
    assert by_path[planner_path].message.startswith(
        f"evaluation_planner selected {type(tree[planner_path]).__name__} "
        "from framework default: "
    )
    assert by_path[planner_path].message.endswith(
        f"default evaluation planner for {strategy_name}."
    )
    assert by_path[feedback_path].message.startswith(
        f"feedback_builder selected {type(tree[feedback_path]).__name__} "
        "from framework default: "
    )
    assert by_path[feedback_path].message.endswith(
        f"default feedback builder for {strategy_name}."
    )

    explicit = _explicit_strategy(kind, problem)
    assert not hasattr(explicit, "_default_component_provenance")
    assert _binding_diagnostics(_root(explicit), problem) == []


def test_one_explicit_strategy_child_records_only_the_default_child() -> None:
    problem = _problem()
    strategy = _ib(
        problem,
        evaluation_planner=RatioEvaluation(0.4),
    )

    selected = _binding_diagnostics(_root(strategy), problem)

    assert [(item.severity, item.path) for item in selected] == [
        (Severity.INFO, Position.parse("strategy.feedback_builder"))
    ]
    assert selected[0].message.endswith(
        "default feedback builder for IndividualBasedStrategy."
    )


def test_preparation_with_default_provenance_has_no_side_effects() -> None:
    problem = _problem()
    strategy = _ib(problem)
    root = _root(strategy)
    from saealib.execution._bindings import _ensure_comparator

    _ensure_comparator(root, problem)
    before_tree = build_tree(root)
    before_fingerprint = capture_configuration(before_tree).fingerprint()
    before_state = _tree_state(before_tree)
    assert all(_binding_of(component) is None for component in before_tree.values())

    _, diagnostics = preparation_diagnostics(root, problem)

    assert sum(item.code == "component_binding_selected" for item in diagnostics) == 3
    assert any(item.code == "feature_encoder_default_selected" for item in diagnostics)
    after_tree = build_tree(root)
    assert capture_configuration(after_tree).fingerprint() == before_fingerprint
    assert _tree_state(after_tree) == before_state
    assert all(_binding_of(component) is None for component in after_tree.values())


@pytest.mark.parametrize(
    "replacement",
    (None, PredictedFeedback()),
    ids=("removed", "replaced"),
)
def test_removed_or_replaced_default_child_has_no_binding_diagnostic(
    replacement: Any,
) -> None:
    problem = _problem()
    strategy = DirectStrategy(n_offspring=3, algorithm=_ga(problem))
    root = _root(strategy)
    strategy.feedback_builder = replacement

    selected = _binding_diagnostics(root, problem)

    assert [item.path for item in selected] == [
        Position.parse("strategy.evaluation_planner")
    ]


def test_default_provenance_is_collected_with_feature_encoder_diagnostic() -> None:
    problem = _problem()
    root = _root(_ib(problem))

    _, diagnostics = preparation_diagnostics(root, problem)

    relevant = [
        (item.path, item.code)
        for item in diagnostics
        if item.code
        in {"component_binding_selected", "feature_encoder_default_selected"}
    ]
    assert relevant == [
        (
            Position.parse("strategy"),
            "feature_encoder_default_selected",
        ),
        (Position.parse("strategy.evaluation_planner"), "component_binding_selected"),
        (Position.parse("strategy.feedback_builder"), "component_binding_selected"),
    ]
