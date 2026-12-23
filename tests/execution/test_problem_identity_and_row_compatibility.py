"""Problem identity, copies, function equality, and row compatibility."""

from __future__ import annotations

import copy
import pickle
import threading
from contextlib import closing
from typing import Any

import numpy as np
import pytest
from _support.branch_templates import (
    Caller,
    branch_template,
    counting_branch_problem,
    run_branch_template,
)
from _support.narrowing import require
from _support.problems import branch_sphere_problem
from _support.runtime_control import drive_to_finish
from _support.strategy_builders import genome_algorithm
from _support.strategy_nodes import ScriptedStrategy

from saealib import (
    EqualityConstraint,
    Problem,
    ProblemView,
    RandomInitializer,
    SerialEvaluator,
    max_gen,
)
from saealib.exceptions import ConfigurationError
from saealib.execution._driver import _Runtime
from saealib.execution.driving import (
    Optimizer,
    Proposal,
)
from saealib.execution.islands import Islands
from saealib.initializers import GenomeInitializer
from saealib.space import PermutationSpace
from saealib.strategies import OptimizationStrategy
from saealib.strategies.direct import DirectStrategy


def _sphere(x: Any) -> np.ndarray:
    values = np.asarray(x, dtype=float)
    return np.array([float(np.sum(values**2))])


def _tour(values: Any) -> np.ndarray:
    return np.asarray([sum((i + 1) * float(v) for i, v in enumerate(values))])


class _Counter:
    def __init__(self) -> None:
        self.calls = 0

    def evaluate(self, x: Any) -> np.ndarray:
        self.calls += 1
        return _sphere(x)


class _LockedFunc:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.calls = 0

    def __call__(self, x: Any) -> np.ndarray:
        self.calls += 1
        return _sphere(x)


class _EqualProblem(Problem):
    def __eq__(self, other: object) -> bool:
        return isinstance(other, _EqualProblem)

    def __hash__(self) -> int:
        return 0


class _UnhashableProblem(Problem):
    def __eq__(self, other: object) -> bool:
        return isinstance(other, _UnhashableProblem)


class _SlottedProblem(Problem):
    __slots__ = ("count", "tag")
    count: int
    tag: str


class _ArrayEqualityCallable:
    def __call__(self, x: Any) -> np.ndarray:
        return _sphere(x)

    def __eq__(self, other: object) -> Any:
        return np.array([True, True])


def test_equal_problems_do_not_share_evaluation_counts_or_budget() -> None:
    parent_counter = _Counter()
    child_counter = _Counter()
    parent = _EqualProblem(
        parent_counter.evaluate, 2, 1, np.array([-1.0]), [-5.0, -5.0], [5.0, 5.0]
    )
    child = _EqualProblem(
        child_counter.evaluate,
        2,
        1,
        np.array([-1.0]),
        [-5.0, -5.0],
        [5.0, 5.0],
        hard_max_fe=2,
    )
    seen: list[Any] = []
    inner = branch_template(1, 1)

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            seen.append(strategy.solve(strategy.inner, key="child", problem=child))

    runtime, _, _, _ = run_branch_template(
        action, parent, attrs={"inner": inner}, generations=1, seed=1
    )
    try:
        drive_to_finish(runtime)
        assert seen and seen[0].fe == 2
        assert runtime.ledger.charged_for(parent) == 1
        assert parent_counter.calls == 1
        assert child_counter.calls == 2
    finally:
        runtime.close()


def test_a_problem_with_only_equality_runs_through_the_runtime() -> None:
    problem = _UnhashableProblem(
        _sphere, 2, 1, np.array([-1.0]), [-5.0, -5.0], [5.0, 5.0]
    )
    runtime, _, _, _ = run_branch_template(
        lambda strategy, progress: None, problem, generations=1
    )
    with closing(runtime):
        drive_to_finish(runtime)
        assert runtime.optimization.observation.fe == 1


def test_a_shallow_copy_shares_identity_and_a_deep_copy_has_its_own() -> None:
    problem = Problem(_sphere, 2, 1, np.array([-1.0]), [-5.0, -5.0], [5.0, 5.0])
    view = ProblemView(problem)

    shallow = copy.copy(problem)
    deep = copy.deepcopy(problem)
    assert shallow is not problem
    assert shallow._identity is problem._identity
    assert shallow.func is problem.func
    assert shallow.constraints is problem.constraints
    assert shallow.space is problem.space
    assert deep is not problem
    assert deep._identity is not problem._identity
    assert deep.func is problem.func
    assert np.array_equal(deep.lb, problem.lb)
    assert np.array_equal(deep.ub, problem.ub)
    assert deep.space is not problem.space
    assert copy.copy(view) is view
    assert copy.deepcopy(view) is view
    assert view._identity is problem._identity
    restored = pickle.loads(pickle.dumps(problem))
    assert restored._identity is not problem._identity
    restored_copy = copy.deepcopy(restored)
    assert restored_copy is not restored
    assert restored_copy._identity is not restored._identity


def test_derive_creates_a_new_problem_with_the_original_as_source() -> None:
    problem = Problem(_sphere, 2, 1, np.array([-1.0]), [-5.0, -5.0], [5.0, 5.0])
    derived = problem.derive(hard_max_fe=3)

    assert derived is not problem
    assert derived.source is problem
    assert derived._identity is not problem._identity
    copied = copy.deepcopy(derived)
    assert copied is not derived
    assert copied._identity is not derived._identity
    assert np.array_equal(copied.lb, derived.lb)
    assert copied.hard_max_fe == derived.hard_max_fe == 3
    copied_source = copied.source
    assert copied_source is not None
    assert copied_source is not problem
    assert copied_source._identity is not problem._identity


def test_derive_copies_slots_of_a_problem_subclass() -> None:
    problem = _SlottedProblem(_sphere, 2, 1, np.array([-1.0]), [-5.0, -5.0], [5.0, 5.0])
    problem.tag = "keep"
    problem.count = 2
    derived = problem.derive(hard_max_fe=3)

    assert derived is not problem
    assert getattr(derived, "tag") == "keep"
    assert getattr(derived, "count") == 2


def test_copying_a_slotted_problem_subclass_copies_every_slot() -> None:
    problem = _SlottedProblem(_sphere, 2, 1, np.array([-1.0]), [-5.0, -5.0], [5.0, 5.0])
    problem.tag = "keep"
    problem.count = 2
    shallow = copy.copy(problem)
    deep = copy.deepcopy(problem)

    assert shallow is not problem
    assert deep is not problem
    assert shallow.tag == "keep"
    assert shallow.count == 2
    assert deep.tag == "keep"
    assert deep.count == 2
    assert shallow._identity is problem._identity
    assert deep._identity is not problem._identity


class _Log:
    def __init__(self) -> None:
        self.items: list[Any] = []

    def __deepcopy__(self, memo: dict[int, Any]) -> _Log:
        del memo
        return self


class _RegionStrategy(OptimizationStrategy):
    requires_surrogate = False

    def __init__(self, leaf: Optimizer, region: Problem, log: _Log) -> None:
        self.leaf = leaf
        self.region = region
        self.log = log

    def propose(
        self,
        population: Any,
        archive: Any,
        *,
        progress: Any,
        limit: Any,
        comparator: Any = None,
    ) -> Proposal:
        del progress, limit, comparator
        result = self.solve(self.leaf, key="region", problem=self.region)
        self.log.items.append(
            (self.region, result.fe, result.finish_reason, len(result.archive))
        )
        return Proposal(candidates=population.empty_like())

    def apply_results(
        self,
        results: Any,
        population: Any,
        archive: Any,
        *,
        progress: Any,
        comparator: Any = None,
    ) -> None:
        del results, population, archive, progress, comparator


def test_a_template_attribute_problem_is_shared_and_its_source_budget_holds() -> None:
    base, calls = counting_branch_problem(hard_max_fe=3)
    region = base.derive(hard_max_fe=2)
    log = _Log()
    template = Optimizer(
        strategy=_RegionStrategy(branch_template(1, 1), region, log),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )

    def outer(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            for key in range(2):
                strategy.solve(
                    strategy.inner,
                    key=key,
                    problem=branch_sphere_problem(2),
                )

    runtime, _, _, _ = run_branch_template(
        outer, base, attrs={"inner": template}, generations=1, seed=1
    )
    try:
        drive_to_finish(runtime)
        assert len(log.items) == 2
        first_region, second_region = log.items[0][0], log.items[1][0]
        assert first_region is region
        assert second_region is region
        assert first_region._identity is region._identity
        assert second_region._identity is region._identity
        assert first_region.source is base
        assert second_region.source is base
        assert first_region.hard_max_fe == region.hard_max_fe == 2
        assert second_region.hard_max_fe == region.hard_max_fe == 2
        assert log.items[0][1] == 2
        assert log.items[1][3] == 0
        assert log.items[1][2] == "hard_max_fe"
        assert calls["n"] == base.hard_max_fe == 3
    finally:
        runtime.close()


def test_a_tree_problem_with_an_uncopyable_function_is_shared_by_branches() -> None:
    func = _LockedFunc()
    problem = branch_sphere_problem(2, func=func, hard_max_fe=2)
    template = Optimizer(
        strategy=branch_template(1, 1).strategy,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        problem=problem,
    )
    seen: list[Any] = []

    def action(strategy: Any, progress: Any) -> None:
        if progress.step == 1:
            for key in range(2):
                result = strategy.solve(strategy.inner, key=key)
                seen.append((result.fe, result.finish_reason, len(result.archive)))

    runtime, _, _, _ = run_branch_template(
        action,
        branch_sphere_problem(2),
        attrs={"inner": template},
        generations=1,
        seed=1,
    )
    try:
        drive_to_finish(runtime)
        assert seen == [(2, "termination", 2), (2, "hard_max_fe", 0)]
        assert func.calls == 2
    finally:
        runtime.close()


def test_a_template_attribute_problem_with_an_uncopyable_function_is_shared() -> None:
    func = _LockedFunc()
    log = _Log()
    template = Optimizer(
        strategy=_RegionStrategy(
            branch_template(1, 1), branch_sphere_problem(2, func=func), log
        ),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )
    results: list[Any] = []

    def action(strategy: Any, progress: Any) -> None:
        if progress.step == 1:
            results.append(
                strategy.solve(
                    strategy.inner, key="locked", problem=branch_sphere_problem(2)
                )
            )

    runtime, _, _, _ = run_branch_template(
        action,
        branch_sphere_problem(2),
        attrs={"inner": template},
        generations=1,
        seed=1,
    )
    try:
        drive_to_finish(runtime)
        assert len(results) == 1
        assert results[0].finish_reason == "termination"
        assert len(log.items) == 1
        assert log.items[0][1] == func.calls > 0
    finally:
        runtime.close()


def test_a_bound_method_is_the_same_function_for_a_child_problem() -> None:
    counter = _Counter()
    outer = branch_sphere_problem(2, func=counter.evaluate)
    inner = branch_template(1, 1)
    errors: list[ConfigurationError] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            with pytest.raises(ConfigurationError) as info:
                strategy.solve(
                    strategy.inner,
                    key="bound",
                    problem=branch_sphere_problem(2, func=counter.evaluate),
                )
            errors.append(info.value)

    runtime, _, _, _ = run_branch_template(
        action, outer, attrs={"inner": inner}, generations=1, seed=1
    )
    try:
        drive_to_finish(runtime)
        assert len(errors) == 1
        assert errors[0].code == "unrelated_problem_shares_function"
        assert "strategy.inner" in str(errors[0])
        assert counter.calls == 1
    finally:
        runtime.close()


def test_a_bound_method_is_the_same_function_between_islands() -> None:
    counter = _Counter()

    def island() -> Optimizer:
        return Optimizer(
            strategy=ScriptedStrategy(n=1),
            initializer=RandomInitializer(1, 1),
            termination=max_gen(1),
            problem=Problem(
                func=counter.evaluate,
                dim=2,
                n_obj=1,
                direction=np.array([-1.0]),
                lb=[-5.0, -5.0],
                ub=[5.0, 5.0],
            ),
        )

    root = Islands([island(), island()], topology="ring", migration_interval=1)
    runtime = _Runtime(
        root,
        branch_sphere_problem(2, func=lambda x: np.array([0.0])),
        SerialEvaluator(),
        seed=1,
    )
    with closing(runtime):
        runtime.run()
        assert counter.calls > 0
        assert root.migration_events


def test_separately_built_problems_with_same_function_migrate_and_take_rows() -> None:
    def island() -> Optimizer:
        return Optimizer(
            strategy=ScriptedStrategy(n=1),
            initializer=RandomInitializer(1, 1),
            termination=max_gen(1),
            problem=Problem(
                _sphere,
                2,
                1,
                np.array([-1.0]),
                [-5.0, -5.0],
                [5.0, 5.0],
            ),
        )

    root = Islands([island(), island()], topology="ring", migration_interval=1)
    runtime = _Runtime(
        root,
        branch_sphere_problem(2, func=lambda x: np.array([0.0])),
        SerialEvaluator(),
        seed=1,
    )
    with closing(runtime):
        runtime.run()
        assert root.migration_events

    problem = Problem(_sphere, 2, 1, np.array([-1.0]), [-5.0, -5.0], [5.0, 5.0])
    other = problem.derive(hard_max_fe=1)
    inner = branch_template(1, 1)
    added: list[int] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            result = strategy.solve(strategy.inner, key="separate", problem=other)
            trial = require(runtime.optimization._trial)
            before = len(trial.archive)
            strategy.take(result)
            added.append(len(trial.archive) - before)

    runtime, _, _, _ = run_branch_template(
        action, problem, attrs={"inner": inner}, generations=1, seed=1
    )
    try:
        drive_to_finish(runtime)
        assert added == [1]
    finally:
        runtime.close()


def test_take_refuses_rows_with_different_constraint_tolerance() -> None:
    problem = Problem(
        _sphere,
        2,
        1,
        np.array([-1.0]),
        [-5.0, -5.0],
        [5.0, 5.0],
        constraints=[EqualityConstraint(lambda x: float(x[0]), tolerance=1e-4)],
    )
    other = problem.derive(hard_max_fe=1)
    other.constraints = [EqualityConstraint(lambda x: float(x[0]), tolerance=1e-1)]
    inner = branch_template(1, 1)
    errors: list[ConfigurationError] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            result = strategy.solve(strategy.inner, key="tolerance", problem=other)
            with pytest.raises(ConfigurationError) as info:
                strategy.take(result)
            errors.append(info.value)

    runtime, _, _, _ = run_branch_template(
        action, problem, attrs={"inner": inner}, generations=1, seed=1
    )
    try:
        drive_to_finish(runtime)
        assert len(errors) == 1
        assert errors[0].code == "take_problem"
    finally:
        runtime.close()


def test_take_refuses_rows_with_different_space_representation() -> None:
    problem = Problem(
        _tour, 3, 1, np.array([-1.0]), [-5.0, -5.0, -5.0], [5.0, 5.0, 5.0]
    )
    other = Problem(
        _tour,
        3,
        1,
        np.array([-1.0]),
        space=PermutationSpace(3),
        source=problem,
        hard_max_fe=1,
    )
    inner = Optimizer(
        strategy=DirectStrategy(n_offspring=1, algorithm=genome_algorithm(other)),
        initializer=GenomeInitializer(1, 1),
        termination=max_gen(1),
    )
    errors: list[ConfigurationError] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            result = strategy.solve(strategy.inner, key="space", problem=other)
            assert len(result.archive) == 1
            with pytest.raises(ConfigurationError) as info:
                strategy.take(result)
            errors.append(info.value)

    runtime, _, _, _ = run_branch_template(
        action, problem, attrs={"inner": inner}, generations=1, seed=1
    )
    try:
        drive_to_finish(runtime)
        assert len(errors) == 1
        assert errors[0].code == "take_problem"
    finally:
        runtime.close()


def test_equal_returning_an_array_counts_as_not_equal() -> None:
    left = _ArrayEqualityCallable()
    right = _ArrayEqualityCallable()
    problem = Problem(left, 2, 1, np.array([-1.0]), [-5.0, -5.0], [5.0, 5.0])
    other = Problem(
        right,
        2,
        1,
        np.array([-1.0]),
        [-5.0, -5.0],
        [5.0, 5.0],
        source=problem,
        hard_max_fe=1,
    )
    inner = branch_template(1, 1)
    errors: list[ConfigurationError] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            result = strategy.solve(strategy.inner, key="array", problem=other)
            with pytest.raises(ConfigurationError) as info:
                strategy.take(result)
            errors.append(info.value)

    runtime, _, _, _ = run_branch_template(
        action, problem, attrs={"inner": inner}, generations=1, seed=1
    )
    try:
        drive_to_finish(runtime)
        assert len(errors) == 1
        assert errors[0].code == "take_problem"
    finally:
        runtime.close()


def test_islands_with_different_violation_aggregators_migrate_raw_rows() -> None:
    from saealib import ViolationAggregator
    from saealib.problem.constraint import InequalityConstraint

    constraint = InequalityConstraint(lambda x: float(np.sum(x) - 0.5))
    problem = Problem(
        _sphere,
        2,
        1,
        np.array([-1.0]),
        [-5.0, -5.0],
        [5.0, 5.0],
        constraints=[constraint],
    )

    class Doubled(ViolationAggregator):
        def aggregate(self, violations, x, g):
            del x, g
            return 2.0 * np.sum(violations, axis=1)

    def island(explicit: Problem, aggregator: Any) -> Optimizer:
        return Optimizer(
            strategy=ScriptedStrategy(n=1),
            initializer=RandomInitializer(1, 1),
            termination=max_gen(1),
            problem=explicit,
            violation_aggregator=aggregator,
        )

    root = Islands(
        [island(problem.derive(), None), island(problem.derive(), Doubled())],
        topology="ring",
        migration_interval=1,
    )
    with closing(_Runtime(root, problem, SerialEvaluator(), seed=1)) as runtime:
        runtime.run()
        assert root.migration_events
