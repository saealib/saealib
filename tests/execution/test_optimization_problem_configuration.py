"""Per-optimization problem configuration, binding, and position context."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.component_fixtures import InnerOptimizationStrategy
from _support.narrowing import require, root_strategy
from _support.problems import (
    bounded_sequence_problem,
    repeated_sphere_problem,
    sphere_problem_bounded_by_five,
)
from _support.run_copies import run_copy
from _support.runtime_control import settle_runtime
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_builders import baseline_ga, individual_strategy
from _support.strategy_nodes import ScriptedStrategy

from saealib import PSO, Problem, RandomInitializer, max_fe, max_gen
from saealib.callback import InitialEvaluationStartEvent
from saealib.component.config import capture_configuration
from saealib.component.position import Position
from saealib.component.tree import build_tree
from saealib.evaluators import SerialEvaluator
from saealib.exceptions import ConfigurationError, ReplacementRejectedError
from saealib.execution._optimization_parts import _explicit_problem
from saealib.execution.commit import ReplaceComponent
from saealib.execution.driving import (
    Optimizer,
    StepStatus,
)
from saealib.execution.observation import OptimizationState
from saealib.execution.preparation import preparation_diagnostics
from saealib.problem import ProblemView
from saealib.strategies.direct import DirectStrategy


def _with_inner(
    inner_problem: Any = None,
    *,
    root_problem: Any = None,
    inner_termination: Any = None,
    inner_strategy: Any = None,
) -> tuple[Optimizer, Optimizer, Problem]:
    root_problem = (
        sphere_problem_bounded_by_five() if root_problem is None else root_problem
    )
    strategy = ScriptedStrategy(n=1) if inner_strategy is None else inner_strategy
    inner = Optimizer(
        strategy=strategy,
        initializer=None,
        termination=max_gen(1) if inner_termination is None else inner_termination,
        problem=inner_problem,
    )
    outer = ScriptedStrategy(n=1)
    outer.inner = inner
    root = Optimizer(strategy=outer, initializer=None, termination=max_gen(1))
    return root, inner, root_problem


def test_observation_and_role_event_context_report_optimization_position() -> None:
    root = Optimizer(
        strategy=ScriptedStrategy(n=2),
        initializer=RandomInitializer(2, 2, seed=5),
        termination=max_gen(1),
    )
    runtime = _runtime_configured(
        root, sphere_problem_bounded_by_five(), ScriptedEvaluator(), seed=3
    )
    events: list[Any] = []
    try:
        runtime.callbacks.register(InitialEvaluationStartEvent, events.append)
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert runtime.optimization.observation.position == Position.root()
        assert events
        assert events[0].ctx.position == Position.root()
    finally:
        runtime.close()


def test_optimizer_problem_survives_copy_and_configuration_change() -> None:
    problem = sphere_problem_bounded_by_five()
    optimizer = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=None,
        termination=max_gen(2),
        problem=problem,
    )
    captured = capture_configuration(build_tree(optimizer))[Position.root()]
    assert "problem" in captured.parameters
    assert _explicit_problem(optimizer) is problem

    shallow = copy.copy(optimizer)
    deep = copy.deepcopy(optimizer)
    assert _explicit_problem(shallow) is problem
    deep_problem = _explicit_problem(deep)
    assert isinstance(deep_problem, Problem)
    assert deep_problem.dim == problem.dim
    np.testing.assert_allclose(
        deep_problem.evaluate(np.zeros(problem.dim)),
        problem.evaluate(np.zeros(problem.dim)),
    )

    optimizer.termination = max_gen(3)
    assert _explicit_problem(optimizer) is problem
    updated = capture_configuration(build_tree(optimizer))[Position.root()]
    assert "problem" in updated.parameters


def test_runtime_binds_each_optimization_to_its_own_problem() -> None:
    root_problem = sphere_problem_bounded_by_five()
    child_problem = sphere_problem_bounded_by_five()
    root, inner, _ = _with_inner(child_problem, root_problem=root_problem)
    runtime = _runtime_configured(root, root_problem, SerialEvaluator(), seed=5)
    try:
        root_view = root_strategy(runtime, ScriptedStrategy).problem
        inner_view = inner.problem
        assert isinstance(root_view, ProblemView)
        assert root_view is runtime.optimization.observation.problem
        assert root_view.space is root_problem.space
        assert root_strategy(runtime, ScriptedStrategy).generator.problem is root_view
        assert isinstance(inner_view, ProblemView)
        assert inner_view.space is child_problem.space
        assert require(inner.strategy).problem is inner_view
        assert require(inner.strategy).generator.problem is inner_view
    finally:
        runtime.close()


def test_runtime_binds_implicit_child_to_the_enclosing_problem() -> None:
    root_problem = sphere_problem_bounded_by_five()
    root, inner, _ = _with_inner(None, root_problem=root_problem)
    runtime = _runtime_configured(root, root_problem, SerialEvaluator(), seed=5)
    try:
        assert isinstance(require(inner.strategy).problem, ProblemView)
        assert require(inner.strategy).problem.space is root_problem.space
        assert (
            require(inner.strategy).generator.problem is require(inner.strategy).problem
        )
    finally:
        runtime.close()


def test_preparation_checks_an_explicit_child_problem() -> None:
    root_problem = sphere_problem_bounded_by_five()
    child_problem = bounded_sequence_problem(2)
    inner = Optimizer(
        strategy=individual_strategy(child_problem),
        initializer=None,
        termination=max_gen(2),
        problem=child_problem,
    )
    root = Optimizer(
        strategy=InnerOptimizationStrategy(inner=inner),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(2),
    )
    _, diagnostics = preparation_diagnostics(root, root_problem)
    selected = [
        str(item.path)
        for item in diagnostics
        if item.code == "feature_encoder_default_selected"
    ]
    assert "strategy.inner.strategy" in selected


def test_explicit_child_is_checked_against_its_problem_at_run_start() -> None:
    root_problem = repeated_sphere_problem(n_obj=2)
    child_problem = repeated_sphere_problem(n_obj=1)
    strategy = DirectStrategy(n_offspring=3, algorithm=PSO())
    inner = Optimizer(
        strategy=strategy,
        initializer=None,
        termination=max_gen(1),
        problem=child_problem,
    )
    root = Optimizer(
        strategy=InnerOptimizationStrategy(inner=inner),
        initializer=None,
        termination=max_gen(1),
    )

    runtime = _runtime_configured(root, root_problem, SerialEvaluator(), seed=5)
    runtime.close()

    bad_problem = repeated_sphere_problem(n_obj=2)
    bad_inner = Optimizer(
        strategy=DirectStrategy(n_offspring=3, algorithm=PSO()),
        initializer=None,
        termination=max_gen(1),
        problem=bad_problem,
    )
    bad_root = Optimizer(
        strategy=InnerOptimizationStrategy(inner=bad_inner),
        initializer=None,
        termination=max_gen(1),
    )
    with pytest.raises(ConfigurationError, match="one objective") as raised:
        _runtime_configured(
            bad_root, repeated_sphere_problem(n_obj=1), SerialEvaluator(), seed=5
        )
    assert raised.value.diagnostics
    assert all(
        str(diagnostic.path).startswith("strategy.inner")
        for diagnostic in raised.value.diagnostics
    )


def test_child_sharing_the_enclosing_problem_with_max_fe_is_refused() -> None:
    root_problem = sphere_problem_bounded_by_five()
    root, inner, _ = _with_inner(
        root_problem,
        root_problem=root_problem,
        inner_termination=max_fe(4),
    )
    with pytest.raises(ConfigurationError, match="derive") as raised:
        _runtime_configured(root, root_problem, SerialEvaluator(), seed=5)
    assert raised.value.diagnostics
    assert str(raised.value.diagnostics[0].path) == str(
        build_tree(root).position_of(inner)
    )

    allowed_root, _, _ = _with_inner(
        root_problem,
        root_problem=root_problem,
        inner_termination=max_gen(2),
    )
    runtime = _runtime_configured(allowed_root, root_problem, SerialEvaluator(), seed=5)
    runtime.close()


def test_unrelated_problem_with_the_same_function_is_refused() -> None:
    def score(x: Any) -> np.ndarray:
        return np.array([float(np.sum(np.asarray(x) ** 2))])

    def problem() -> Problem:
        return Problem(
            func=score,
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-5.0, -5.0],
            ub=[5.0, 5.0],
        )

    root_problem = problem()
    child_problem = problem()
    root, inner, _ = _with_inner(child_problem, root_problem=root_problem)
    with pytest.raises(ConfigurationError, match="derive") as raised:
        _runtime_configured(root, root_problem, SerialEvaluator(), seed=5)
    assert raised.value.diagnostics
    assert str(raised.value.diagnostics[0].path) == str(
        build_tree(root).position_of(inner)
    )

    derived_root, _, _ = _with_inner(root_problem.derive(), root_problem=root_problem)
    runtime = _runtime_configured(derived_root, root_problem, SerialEvaluator(), seed=5)
    runtime.close()


def test_entering_component_under_a_child_is_checked_and_bound_with_its_problem() -> (
    None
):
    root_problem = repeated_sphere_problem(n_obj=2)
    child_problem = repeated_sphere_problem(n_obj=1)
    algorithm = baseline_ga(child_problem)
    inner = Optimizer(
        strategy=DirectStrategy(n_offspring=2, algorithm=algorithm),
        initializer=None,
        termination=max_gen(2),
        problem=child_problem,
    )
    outer = ScriptedStrategy(n=1)
    outer.inner = inner
    root = Optimizer(
        strategy=outer, initializer=RandomInitializer(2, 2), termination=max_gen(2)
    )
    runtime = _runtime_configured(
        root, root_problem, ScriptedEvaluator(), seed=5, on_rejection="stop"
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        replacement = PSO()
        runtime.request(
            ReplaceComponent(runtime.tree.position_of(algorithm), replacement)
        )
        for _ in range(20):
            if runtime.step() is not StepStatus.WAITING:
                break
        replacement = run_copy(runtime, replacement)
        assert runtime.tree.position_of(replacement)
        assert isinstance(replacement.problem, ProblemView)
        assert replacement.problem.space is child_problem.space
    finally:
        runtime.close()


def test_entering_incompatible_child_component_is_refused_with_child_problem() -> None:
    root_problem = repeated_sphere_problem(n_obj=1)
    child_problem = repeated_sphere_problem(n_obj=2)
    algorithm = baseline_ga(child_problem)
    inner = Optimizer(
        strategy=DirectStrategy(n_offspring=2, algorithm=algorithm),
        initializer=None,
        termination=max_gen(2),
        problem=child_problem,
    )
    outer = ScriptedStrategy(n=1)
    outer.inner = inner
    root = Optimizer(
        strategy=outer, initializer=RandomInitializer(2, 2), termination=max_gen(2)
    )
    runtime = _runtime_configured(
        root, root_problem, ScriptedEvaluator(), seed=5, on_rejection="stop"
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        runtime.request(ReplaceComponent(runtime.tree.position_of(algorithm), PSO()))
        with pytest.raises(ReplacementRejectedError, match="one objective"):
            for _ in range(20):
                if runtime.step() is not StepStatus.WAITING:
                    break
    finally:
        runtime.close()


def test_entering_component_of_an_undecided_child_is_not_checked_early() -> None:
    root_problem = repeated_sphere_problem(n_obj=2)
    algorithm = baseline_ga(root_problem)
    inner = Optimizer(
        strategy=DirectStrategy(n_offspring=2, algorithm=algorithm),
        initializer=None,
        termination=max_gen(2),
    )
    outer = ScriptedStrategy(n=1)
    outer.inner = inner
    root = Optimizer(
        strategy=outer, initializer=RandomInitializer(2, 2), termination=max_gen(2)
    )
    runtime = _runtime_configured(
        root, root_problem, ScriptedEvaluator(), seed=5, on_rejection="stop"
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        replacement = PSO()
        runtime.request(
            ReplaceComponent(runtime.tree.position_of(algorithm), replacement)
        )
        runtime.step()
        replacement = run_copy(runtime, replacement)
        assert require(inner.strategy).algorithm is replacement
    finally:
        runtime.close()


def test_only_components_of_an_optimization_see_its_population_size() -> None:
    seen: dict[str, int | None] = {}

    class Recording(ScriptedStrategy):
        label: str
        note: Any

        def check_problem(
            self, problem: Any, population_size: int | None
        ) -> tuple[Any, ...]:
            seen[self.label] = population_size
            return ()

    def labelled(label: str) -> Recording:
        strategy = Recording(n=1)
        strategy.label = label
        return strategy

    problem = repeated_sphere_problem()
    child_problem = problem.derive()
    inner = Optimizer(
        strategy=labelled("first"),
        initializer=None,
        termination=max_gen(2),
        problem=child_problem,
    )
    outer = labelled("outer")
    outer.inner = inner
    outer.note = labelled("first")
    root = Optimizer(
        strategy=outer, initializer=RandomInitializer(3, 3), termination=max_gen(2)
    )
    runtime = _runtime_configured(
        root, problem, ScriptedEvaluator(), seed=5, on_rejection="stop"
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        for old, label in ((require(inner.strategy), "child"), (outer.note, "root")):
            runtime.request(
                ReplaceComponent(runtime.tree.position_of(old), labelled(label))
            )
        runtime.step()
        assert (seen["child"], seen["root"]) == (None, 3)
    finally:
        runtime.close()


def test_optimization_state_requires_position() -> None:
    problem = sphere_problem_bounded_by_five()
    with pytest.raises(TypeError):
        OptimizationState(  # ty: ignore[missing-argument]
            step=0,
            gen=0,
            fe=0,
            remaining_fe=None,
            decision_count=0,
            population=None,
            archive=None,
            pareto_archive=None,
            problem=problem,
            direction=problem.direction,
            n_obj=problem.n_obj,
            entropy=0,
            seed=0,
            data={},
        )


def test_root_optimizer_problem_must_match_the_run_problem() -> None:
    root_problem = sphere_problem_bounded_by_five()
    other_problem = sphere_problem_bounded_by_five()
    root = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=None,
        termination=max_gen(1),
        problem=other_problem,
    )
    with pytest.raises(ConfigurationError, match="root optimization") as raised:
        _runtime_configured(root, root_problem, SerialEvaluator(), seed=5)
    assert raised.value.diagnostics
    assert raised.value.diagnostics[0].path == Position.root()

    same = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=None,
        termination=max_gen(1),
        problem=root_problem,
    )
    runtime = _runtime_configured(same, root_problem, SerialEvaluator(), seed=5)
    runtime.close()


def test_child_problem_is_compared_with_every_enclosing_optimization() -> None:
    root_problem = sphere_problem_bounded_by_five()
    middle_problem = sphere_problem_bounded_by_five()

    grandchild = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=None,
        termination=max_fe(3),
        problem=root_problem,
    )
    middle_strategy = ScriptedStrategy(n=1)
    middle_strategy.inner = grandchild
    middle = Optimizer(
        strategy=middle_strategy,
        initializer=None,
        termination=max_gen(1),
        problem=middle_problem,
    )
    outer = ScriptedStrategy(n=1)
    outer.inner = middle
    root = Optimizer(strategy=outer, initializer=None, termination=max_gen(1))
    with pytest.raises(ConfigurationError, match="derive") as raised:
        _runtime_configured(root, root_problem, SerialEvaluator(), seed=5)
    assert raised.value.diagnostics
    assert str(raised.value.diagnostics[0].path) == str(
        build_tree(root).position_of(grandchild)
    )

    def score(x: Any) -> np.ndarray:
        return np.array([float(np.sum(np.asarray(x) ** 2))])

    root_score_problem = Problem(
        func=score,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )
    unrelated = Problem(
        func=score,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )

    def different(x: Any) -> np.ndarray:
        return np.array([float(np.sum(np.asarray(x) ** 2)) + 1.0])

    middle_other = Problem(
        func=different,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )
    grandchild = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=None,
        termination=max_gen(1),
        problem=unrelated,
    )
    middle_strategy = ScriptedStrategy(n=1)
    middle_strategy.inner = grandchild
    middle = Optimizer(
        strategy=middle_strategy,
        initializer=None,
        termination=max_gen(1),
        problem=middle_other,
    )
    outer = ScriptedStrategy(n=1)
    outer.inner = middle
    root = Optimizer(strategy=outer, initializer=None, termination=max_gen(1))
    with pytest.raises(ConfigurationError, match="derive") as raised:
        _runtime_configured(root, root_score_problem, SerialEvaluator(), seed=5)
    assert raised.value.diagnostics
    assert str(raised.value.diagnostics[0].path) == str(
        build_tree(root).position_of(grandchild)
    )
