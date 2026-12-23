"""The observation tree, problem view, and comparator at every optimization."""

from __future__ import annotations

import copy
from contextlib import closing
from typing import Any, ClassVar

import pytest
from _evaluator_limits import _runtime_configured
from _support.branch_templates import Caller
from _support.branch_templates import run_branch_template as _branch_run
from _support.composite_optimizers import island_optimizer
from _support.problems import branch_sphere_problem as _branch_problem
from _support.problems import islands_sphere_problem as _island_problem
from _support.problems import (
    shifted_maximise_sphere_problem,
    sphere_problem_bounded_by_five,
)
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_nodes import ScriptedStrategy

from saealib import (
    Optimizer,
    ProblemView,
    RandomInitializer,
    SerialEvaluator,
    max_gen,
)
from saealib.comparators import SingleObjectiveComparator
from saealib.component.position import Position
from saealib.component.tree import ComponentTree
from saealib.execution.driving import StepStatus
from saealib.execution.islands import Islands


class _Reporting(ScriptedStrategy):
    seen_problem: ClassVar[list[Any]] = []
    seen_comparator: ClassVar[list[Any]] = []
    seen_strategy: ClassVar[list[Any]] = []

    def propose(self, population, archive, *, progress, limit, comparator=None):
        type(self).seen_problem.append(self.problem)
        type(self).seen_comparator.append(comparator)
        type(self).seen_strategy.append(self)
        return super().propose(
            population,
            archive,
            progress=progress,
            limit=limit,
            comparator=comparator,
        )

    @classmethod
    def reset(cls) -> None:
        cls.seen_problem = []
        cls.seen_comparator = []
        cls.seen_strategy = []


def test_root_observation_tree_matches_the_run_tree_and_is_read_only() -> None:
    problem = sphere_problem_bounded_by_five()
    root = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        problem=problem,
    )
    with closing(root.create_runtime(seed=1)) as runtime:
        observation = runtime.run()
        assert isinstance(observation.tree, ComponentTree)
        assert observation.tree.describe() == runtime.optimizer.describe()
        position = observation.tree.position_of(runtime.optimizer.strategy)
        assert str(position) == "strategy"
        with pytest.raises(TypeError):
            observation.tree[Position.root()] = runtime.optimizer
        with pytest.raises(AttributeError):
            observation.tree = observation.tree  # type: ignore[misc]


def test_observation_tree_is_immutable_and_leaves_the_run_unchanged() -> None:
    def make_root() -> Optimizer:
        return Optimizer(
            strategy=ScriptedStrategy(n=2),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(2),
            problem=sphere_problem_bounded_by_five(),
        )

    def finish(mutate: bool) -> tuple[Any, ...]:
        with closing(make_root().create_runtime(seed=7)) as runtime:
            runtime.step()
            observation = runtime.optimizer.observation
            tree = observation.tree
            before = tree.describe()
            if mutate:
                with pytest.raises(AttributeError):
                    tree.root = None
                with pytest.raises(AttributeError):
                    tree.root_position = Position.parse("strategy")
                with pytest.raises(AttributeError):
                    tree.diagnostics = ()
                with pytest.raises(AttributeError):
                    tree._components = {}
                with pytest.raises(AttributeError):
                    tree._components.clear()
                with pytest.raises(TypeError):
                    tree._components[Position.root()] = tree.root
                with pytest.raises(AttributeError):
                    tree._parents.clear()
                with pytest.raises(AttributeError):
                    tree._children.clear()
                with pytest.raises(AttributeError):
                    tree._position_by_identity.clear()
                with pytest.raises(AttributeError):
                    del tree.root
                assert tree.describe() == before
            final = runtime.run()
            return (
                final.step,
                final.gen,
                final.fe,
                final.population.get_array("x").tolist(),
                final.population.get_array("f").tolist(),
                final.archive.get_array("x").tolist(),
                final.archive.get_array("f").tolist(),
            )

    assert finish(True) == finish(False)


def test_observation_tree_copies_like_a_plain_object() -> None:
    root = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        problem=sphere_problem_bounded_by_five(),
    )
    with closing(root.create_runtime(seed=1)) as runtime:
        tree = runtime.run().tree
        shallow = copy.copy(tree)
        assert shallow.root is tree.root
        assert shallow.describe() == tree.describe()
        deep = copy.deepcopy(tree)
        assert deep.root is not tree.root
        assert deep.describe() == tree.describe()
        assert deep.position_of(deep.root.strategy) == tree.position_of(
            tree.root.strategy
        )


def test_island_observation_reports_its_subtree_problem_and_comparator() -> None:
    base = _island_problem()
    explicit = SingleObjectiveComparator(direction=-1.0)
    island = island_optimizer(
        base.derive(), [[0.0, 0.0]], generations=1, comparator=explicit
    )
    other = island_optimizer(base.derive(), [[1.0, 1.0]], generations=1)
    root = Islands([island, other], migration_interval=0)
    runtime = _runtime_configured(root, base, ScriptedEvaluator(), seed=1)
    try:
        runtime.run()
        observation = island.observation
        assert observation.position == Position.parse("islands[0]")
        assert observation.problem is island.problem
        assert observation.problem is getattr(island, "strategy").problem
        assert observation.tree.root_position == observation.position
        assert observation.tree.position_of(
            getattr(island, "strategy")
        ) == Position.parse("islands[0].strategy")
        assert all(
            position.parts[: len(observation.position.parts)]
            == observation.position.parts
            for position in observation.tree
        )
        assert isinstance(observation.comparator, SingleObjectiveComparator)
        assert observation.comparator is island.comparator
        assert observation.comparator is not explicit
        assert observation.comparator.direction.tolist() == [-1.0]
    finally:
        runtime.close()


def test_branch_observation_reports_its_subtree_problem_and_comparator() -> None:
    _Reporting.reset()
    explicit = SingleObjectiveComparator(direction=-1.0)
    inner = Optimizer(
        strategy=_Reporting(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
        comparator=explicit,
    )
    outer = _branch_problem(2)
    seen: dict[str, Any] = {}

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            position = runtime.tree.position_of(getattr(strategy, "inner"))
            child = strategy.branch(
                getattr(strategy, "inner"),
                key="tree",
                problem=shifted_maximise_sphere_problem(),
                evaluator=SerialEvaluator(),
            )
            for _ in range(8):
                status = child.step_once()
                if child.strategy.seen_problem or status is StepStatus.FINISHED:
                    break
            seen["position"] = position
            seen["problem_same"] = child.observation.problem is child.problem
            seen["strategy_problem_same"] = (
                child.observation.problem is child.strategy.problem
            )
            seen["tree_root"] = child.observation.tree.root_position
            seen["tree_strategy"] = child.observation.tree.position_of(child.strategy)
            seen["comparator_type"] = type(child.observation.comparator)
            seen["comparator_inner"] = child.observation.comparator is child.comparator
            seen["comparator_direction"] = (
                child.observation.comparator.direction.tolist()
            )

    runtime, _root, _caller, _statuses = _branch_run(
        action, outer, attrs={"inner": inner}, generations=1
    )
    try:
        runtime.step()
        runtime.step()
        assert seen["problem_same"] is True
        assert seen["strategy_problem_same"] is True
        assert seen["tree_root"] == seen["position"]
        assert seen["tree_strategy"] == seen["position"].child_attribute("strategy")
        assert seen["comparator_type"] is SingleObjectiveComparator
        assert seen["comparator_inner"] is True
        assert seen["comparator_direction"] == [-1.0]
        assert seen["position"] == Position.parse("strategy.inner")
    finally:
        runtime.close()


def test_solve_observation_reports_its_subtree_problem_and_comparator() -> None:
    _Reporting.reset()
    explicit = SingleObjectiveComparator(direction=-1.0)
    inner = Optimizer(
        strategy=_Reporting(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
        comparator=explicit,
    )
    outer = _branch_problem(2)
    seen: dict[str, Any] = {}

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            seen["position"] = runtime.tree.position_of(getattr(strategy, "inner"))
            seen["result"] = strategy.solve(
                getattr(strategy, "inner"),
                key="tree",
                problem=shifted_maximise_sphere_problem(),
                evaluator=SerialEvaluator(),
            )

    runtime, _root, _caller, _statuses = _branch_run(
        action, outer, attrs={"inner": inner}, generations=1
    )
    try:
        runtime.step()
        runtime.step()
        result = seen["result"]
        strategy = _Reporting.seen_strategy[-1]
        assert result.position == seen["position"]
        assert isinstance(result.problem, ProblemView)
        assert result.problem is _Reporting.seen_problem[-1]
        assert result.tree.root_position == result.position
        assert result.tree.position_of(strategy) == result.position.child_attribute(
            "strategy"
        )
        assert isinstance(result.comparator, SingleObjectiveComparator)
        assert result.comparator is _Reporting.seen_comparator[-1]
        assert result.comparator is not explicit
        assert result.comparator.direction.tolist() == [-1.0]
    finally:
        runtime.close()
