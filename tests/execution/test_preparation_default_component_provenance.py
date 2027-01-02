"""Default component selections are reported with their provenance."""

from __future__ import annotations

from typing import Any

import pytest
from _support.problems import (
    identical_objective_sphere_problem,
    optional_constraint_sphere_problem,
)
from _support.state_checks import tree_state
from _support.strategy_builders import (
    baseline_ga,
    diagnostics_root,
    generation_strategy,
    individual_strategy,
    preselection_strategy,
    strategy_of_kind,
)

from saealib.comparator import default_comparator
from saealib.component._bindings import _binding_of
from saealib.core import Position, build_tree, capture_configuration
from saealib.diagnostics import Severity
from saealib.evaluation_planner import (
    EvaluateAll,
    Ratio,
    TopK,
)
from saealib.execution.optimizer import Optimizer
from saealib.execution.preparation import (
    preparation_diagnostics,
    validate_preparation,
)
from saealib.feedback import (
    Mixed,
    Predicted,
    TrueOnly,
)
from saealib.strategy import Direct, OptimizationStrategy


def _binding_diagnostics(root: Optimizer, problem: Any) -> list[Any]:
    _, diagnostics = preparation_diagnostics(root, problem)
    return [item for item in diagnostics if item.code == "component_binding_selected"]


def _explicit_strategy(kind: str, problem: Any) -> Any:
    if kind == "direct":
        return Direct(
            n_offspring=3,
            algorithm=baseline_ga(problem),
            evaluation_planner=EvaluateAll(),
            feedback=TrueOnly(),
        )
    if kind == "ib":
        return individual_strategy(
            problem,
            evaluation_planner=Ratio(0.4),
            feedback=Mixed(),
        )
    if kind == "ps":
        return preselection_strategy(
            problem,
            algorithm=baseline_ga(problem),
            evaluation_planner=TopK(2),
            feedback=TrueOnly(),
        )
    assert kind == "gb"
    return generation_strategy(
        problem,
        gen_ctrl=0,
        manager=None,
        acquisition=None,
        evaluation_planner=EvaluateAll(),
        feedback=TrueOnly(),
    )


@pytest.mark.parametrize(
    ("problem_factory", "n_obj", "comparator_name"),
    (
        (optional_constraint_sphere_problem, 1, "comparator.SingleObjective"),
        (identical_objective_sphere_problem, 2, "comparator.NSGA2"),
    ),
    ids=(
        "_problem-1-SingleObjective",
        "_two_objective_problem-2-NSGA2",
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

    from saealib.execution._composition_defaults import _ensure_comparator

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
        comparator=default_comparator(n_obj),
    )
    _ensure_comparator(explicit, problem)
    assert not hasattr(explicit, "_default_component_provenance")
    assert _binding_diagnostics(explicit, problem) == []


@pytest.mark.parametrize(
    ("kind", "strategy_name"),
    (
        ("direct", "strategy.Direct"),
        ("ib", "strategy.IndividualBased"),
        ("ps", "strategy.PreSelection"),
        ("gb", "strategy.GenerationBased"),
    ),
)
def test_driven_strategies_record_default_planner_and_feedback(
    kind: str, strategy_name: str
) -> None:
    problem = optional_constraint_sphere_problem()
    strategy = strategy_of_kind(kind, problem)
    root = diagnostics_root(strategy)

    tree, diagnostics = preparation_diagnostics(root, problem)
    selected = [
        item for item in diagnostics if item.code == "component_binding_selected"
    ]
    planner_path = Position.parse("strategy.evaluation_planner")
    feedback_path = Position.parse("strategy.feedback")
    assert [(item.severity, item.path) for item in selected] == [
        (Severity.INFO, planner_path),
        (Severity.INFO, feedback_path),
    ]
    by_path = {item.path: item for item in selected}
    planner_name = type(tree[planner_path]).__name__
    planner_message = by_path[planner_path].message
    planner_label = planner_message.split(" selected ", 1)[1].split(
        " from framework default:", 1
    )[0]
    assert planner_message.startswith("evaluation_planner selected ")
    assert planner_label.endswith(planner_name)
    assert " from framework default: " in planner_message
    assert by_path[planner_path].message.endswith(
        f"default evaluation planner for {strategy_name}."
    )
    feedback_name = type(tree[feedback_path]).__name__
    feedback_message = by_path[feedback_path].message
    feedback_label = feedback_message.split(" selected ", 1)[1].split(
        " from framework default:", 1
    )[0]
    assert feedback_message.startswith("feedback selected ")
    assert feedback_label.endswith(feedback_name)
    assert " from framework default: " in feedback_message
    assert by_path[feedback_path].message.endswith(
        f"default feedback builder for {strategy_name}."
    )

    explicit = _explicit_strategy(kind, problem)
    assert not hasattr(explicit, "_default_component_provenance")
    assert _binding_diagnostics(diagnostics_root(explicit), problem) == []


def test_one_explicit_strategy_child_records_only_the_default_child() -> None:
    problem = optional_constraint_sphere_problem()
    strategy = individual_strategy(
        problem,
        evaluation_planner=Ratio(0.4),
    )

    selected = _binding_diagnostics(diagnostics_root(strategy), problem)

    assert [(item.severity, item.path) for item in selected] == [
        (Severity.INFO, Position.parse("strategy.feedback"))
    ]
    assert selected[0].message.endswith(
        "default feedback builder for strategy.IndividualBased."
    )


def test_preparation_with_default_provenance_has_no_side_effects() -> None:
    problem = optional_constraint_sphere_problem()
    strategy = individual_strategy(problem)
    root = diagnostics_root(strategy)
    from saealib.execution._composition_defaults import _ensure_comparator

    _ensure_comparator(root, problem)
    before_tree = build_tree(root)
    before_fingerprint = capture_configuration(before_tree).fingerprint()
    before_state = tree_state(before_tree)
    assert all(_binding_of(component) is None for component in before_tree.values())

    _, diagnostics = preparation_diagnostics(root, problem)

    assert sum(item.code == "component_binding_selected" for item in diagnostics) == 3
    assert any(item.code == "feature_encoder_default_selected" for item in diagnostics)
    after_tree = build_tree(root)
    assert capture_configuration(after_tree).fingerprint() == before_fingerprint
    assert tree_state(after_tree) == before_state
    assert all(_binding_of(component) is None for component in after_tree.values())


@pytest.mark.parametrize(
    "replacement",
    (None, Predicted()),
    ids=("removed", "replaced"),
)
def test_removed_or_replaced_default_child_has_no_binding_diagnostic(
    replacement: Any,
) -> None:
    problem = optional_constraint_sphere_problem()
    strategy = Direct(n_offspring=3, algorithm=baseline_ga(problem))
    root = diagnostics_root(strategy)
    strategy.feedback = replacement

    selected = _binding_diagnostics(root, problem)

    assert [item.path for item in selected] == [
        Position.parse("strategy.evaluation_planner")
    ]


def test_default_provenance_is_collected_with_feature_encoder_diagnostic() -> None:
    problem = optional_constraint_sphere_problem()
    root = diagnostics_root(individual_strategy(problem))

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
        (Position.parse("strategy.feedback"), "component_binding_selected"),
    ]
