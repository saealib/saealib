"""Problem identity, copies, function equality, and row compatibility."""

from __future__ import annotations

import copy
import pickle
import threading
from contextlib import closing
from typing import Any, cast

import numpy as np
import pytest
from _support.narrowing import require
from test_branch_run_ledger import _counting_problem
from test_branch_solve import Caller, _drive, _problem, _run, _template
from test_driver import Strategy
from test_genome_ga_pso_runtime import _genome_algorithm

from saealib import (
    EqualityConstraint,
    InequalityConstraint,
    Problem,
    ProblemView,
    RandomInitializer,
    SerialEvaluator,
    StaticToleranceHandler,
    max_gen,
)
from saealib.component import runtime_parameters
from saealib.exceptions import ConfigurationError
from saealib.execution._driver import _Runtime
from saealib.execution.driving import (
    Optimizer,
    Proposal,
)
from saealib.execution.islands import Islands
from saealib.initializers import GenomeInitializer
from saealib.problem.constraint import ConstraintHandler, sum_violation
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


class _LambdaHandler(ConstraintHandler):
    def __init__(self, fn: Any) -> None:
        self.fn = fn

    def compute_cv(self, constraints: Any, x: Any, g: Any) -> float:
        del constraints, x, g
        return float(self.fn())


@runtime_parameters("scale")
class _WeightedHandler(ConstraintHandler):
    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale

    def compute_cv(self, constraints: Any, x: Any, g: Any) -> float:
        return self.scale * sum_violation(constraints, x, g)


class _DuckHandler:
    def __init__(self, scale: float) -> None:
        self.scale = scale

    def compute_cv(self, constraints: Any, x: Any, g: Any) -> float:
        del constraints, x, g
        return 0.0

    def augment_objective(self, f: Any, constraints: Any, x: Any, g: Any) -> Any:
        del constraints, x, g
        return f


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
    inner = _template(1, 1)

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            seen.append(strategy.solve(strategy.inner, key="child", problem=child))

    runtime, _, _, _ = _run(
        action, parent, attrs={"inner": inner}, generations=1, seed=1
    )
    try:
        _drive(runtime)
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
    runtime, _, _, _ = _run(lambda strategy, progress: None, problem, generations=1)
    with closing(runtime):
        _drive(runtime)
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


def test_a_template_attribute_problem_is_copied_and_its_source_budget_holds() -> None:
    base, calls = _counting_problem(hard_max_fe=3)
    region = base.derive(hard_max_fe=2)
    log = _Log()
    template = Optimizer(
        strategy=_RegionStrategy(_template(1, 1), region, log),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )

    def outer(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            for key in range(2):
                strategy.solve(
                    strategy.inner,
                    key=key,
                    problem=_problem(2),
                )

    runtime, _, _, _ = _run(
        outer, base, attrs={"inner": template}, generations=1, seed=1
    )
    try:
        _drive(runtime)
        assert len(log.items) == 2
        first_region, second_region = log.items[0][0], log.items[1][0]
        assert first_region is not region
        assert second_region is not region
        assert first_region is not second_region
        assert first_region._identity is not region._identity
        assert second_region._identity is not region._identity
        assert first_region._identity is not second_region._identity
        assert first_region.source is base
        assert second_region.source is base
        assert first_region.hard_max_fe == region.hard_max_fe == 2
        assert second_region.hard_max_fe == region.hard_max_fe == 2
        assert log.items[0][1] == 2
        assert log.items[1][1] == 0
        assert log.items[1][3] == 0
        assert log.items[1][2] == "hard_max_fe"
        assert calls["n"] == base.hard_max_fe == 3
    finally:
        runtime.close()


def test_a_tree_problem_with_an_uncopyable_function_is_shared_by_branches() -> None:
    func = _LockedFunc()
    problem = _problem(2, func=func, hard_max_fe=2)
    template = Optimizer(
        strategy=_template(1, 1).strategy,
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

    runtime, _, _, _ = _run(
        action, _problem(2), attrs={"inner": template}, generations=1, seed=1
    )
    try:
        _drive(runtime)
        assert seen == [(2, "termination", 2), (2, "hard_max_fe", 0)]
        assert func.calls == 2
    finally:
        runtime.close()


def test_a_template_attribute_problem_with_an_uncopyable_function_is_refused() -> None:
    template = Optimizer(
        strategy=_RegionStrategy(
            _template(1, 1), _problem(2, func=_LockedFunc()), _Log()
        ),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )
    errors: list[ConfigurationError] = []

    def action(strategy: Any, progress: Any) -> None:
        if progress.step == 1:
            with pytest.raises(ConfigurationError) as info:
                strategy.solve(strategy.inner, key="locked", problem=_problem(2))
            errors.append(info.value)

    runtime, _, _, _ = _run(
        action, _problem(2), attrs={"inner": template}, generations=1, seed=1
    )
    try:
        _drive(runtime)
        assert len(errors) == 1
        assert errors[0].code == "branch_template_copy_failed"
    finally:
        runtime.close()


def test_a_bound_method_is_the_same_function_for_a_child_problem() -> None:
    counter = _Counter()
    outer = _problem(2, func=counter.evaluate)
    inner = _template(1, 1)
    errors: list[ConfigurationError] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            with pytest.raises(ConfigurationError) as info:
                strategy.solve(
                    strategy.inner,
                    key="bound",
                    problem=_problem(2, func=counter.evaluate),
                )
            errors.append(info.value)

    runtime, _, _, _ = _run(
        action, outer, attrs={"inner": inner}, generations=1, seed=1
    )
    try:
        _drive(runtime)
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
            strategy=Strategy(n=1),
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
        _problem(2, func=lambda x: np.array([0.0])),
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
            strategy=Strategy(n=1),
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
        _problem(2, func=lambda x: np.array([0.0])),
        SerialEvaluator(),
        seed=1,
    )
    with closing(runtime):
        runtime.run()
        assert root.migration_events

    problem = Problem(_sphere, 2, 1, np.array([-1.0]), [-5.0, -5.0], [5.0, 5.0])
    other = problem.derive(hard_max_fe=1)
    other.handler = StaticToleranceHandler()
    inner = _template(1, 1)
    added: list[int] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            result = strategy.solve(strategy.inner, key="separate", problem=other)
            trial = require(runtime.optimization._trial)
            before = len(trial.archive)
            strategy.take(result)
            added.append(len(trial.archive) - before)

    runtime, _, _, _ = _run(
        action, problem, attrs={"inner": inner}, generations=1, seed=1
    )
    try:
        _drive(runtime)
        assert added == [1]
    finally:
        runtime.close()


def test_take_refuses_rows_with_another_cv_aggregator_with_position() -> None:
    constraint = InequalityConstraint(lambda x: 1.0)
    problem = Problem(
        _sphere,
        2,
        1,
        np.array([-1.0]),
        [-5.0, -5.0],
        [5.0, 5.0],
        constraints=[constraint],
    )
    other = problem.derive(hard_max_fe=1)
    other.cv_aggregator = lambda constraints, x, g: 0.0
    inner = _template(1, 1)
    errors: list[ConfigurationError] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            result = strategy.solve(strategy.inner, key="cv", problem=other)
            trial = require(runtime.optimization._trial)
            before = len(trial.archive)
            with pytest.raises(ConfigurationError) as info:
                strategy.take(result)
            errors.append(info.value)
            assert len(trial.archive) == before

    runtime, _, _, _ = _run(
        action, problem, attrs={"inner": inner}, generations=1, seed=1
    )
    try:
        _drive(runtime)
        assert len(errors) == 1
        assert errors[0].code == "take_problem"
        assert "strategy" in str(errors[0])
    finally:
        runtime.close()


@pytest.mark.parametrize("difference", ["handler", "constraint_tolerance"])
def test_take_refuses_rows_with_different_handler_or_constraint_tolerance(
    difference: str,
) -> None:
    constraints: list[InequalityConstraint] = (
        [EqualityConstraint(lambda x: float(x[0]), tolerance=1e-4)]
        if difference == "constraint_tolerance"
        else []
    )
    problem = Problem(
        _sphere,
        2,
        1,
        np.array([-1.0]),
        [-5.0, -5.0],
        [5.0, 5.0],
        constraints=constraints,
    )
    other = problem.derive(hard_max_fe=1)
    if difference == "handler":
        other.handler = StaticToleranceHandler(eps_cv=0.5)
    else:
        other.constraints = [EqualityConstraint(lambda x: float(x[0]), tolerance=1e-1)]
    inner = _template(1, 1)
    errors: list[ConfigurationError] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            result = strategy.solve(strategy.inner, key=difference, problem=other)
            with pytest.raises(ConfigurationError) as info:
                strategy.take(result)
            errors.append(info.value)

    runtime, _, _, _ = _run(
        action, problem, attrs={"inner": inner}, generations=1, seed=1
    )
    try:
        _drive(runtime)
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
        handler=problem.handler,
        hard_max_fe=1,
    )
    inner = Optimizer(
        strategy=DirectStrategy(n_offspring=1, algorithm=_genome_algorithm(other)),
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

    runtime, _, _, _ = _run(
        action, problem, attrs={"inner": inner}, generations=1, seed=1
    )
    try:
        _drive(runtime)
        assert len(errors) == 1
        assert errors[0].code == "take_problem"
    finally:
        runtime.close()


def _take_with_handler(
    parent: Problem,
    handler: Any,
    *,
    hard_max_fe: int = 1,
) -> tuple[list[ConfigurationError], list[int]]:
    other = parent.derive(hard_max_fe=hard_max_fe)
    other.handler = handler
    inner = _template(1, 1)
    errors: list[ConfigurationError] = []
    added: list[int] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            result = strategy.solve(strategy.inner, key="handler", problem=other)
            trial = require(runtime.optimization._trial)
            before = len(trial.archive)
            try:
                strategy.take(result)
            except ConfigurationError as error:
                errors.append(error)
            added.append(len(trial.archive) - before)

    runtime, _, _, _ = _run(
        action, parent, attrs={"inner": inner}, generations=1, seed=1
    )
    try:
        _drive(runtime)
    finally:
        runtime.close()
    return errors, added


def test_two_handlers_built_with_different_lambdas_are_refused() -> None:
    problem = Problem(
        _sphere,
        2,
        1,
        np.array([-1.0]),
        [-5.0, -5.0],
        [5.0, 5.0],
        handler=_LambdaHandler(lambda: 0.0),
    )
    errors, added = _take_with_handler(problem, _LambdaHandler(lambda: 99.0))
    assert len(errors) == 1
    assert errors[0].code == "take_problem"
    assert added == [0]


def test_a_handler_whose_declared_parameter_changed_is_refused() -> None:
    original = _WeightedHandler(1.0)
    same = _WeightedHandler(1.0)
    changed = _WeightedHandler(1.0)
    changed.set_params(scale=2.0)
    problem = Problem(
        _sphere,
        2,
        1,
        np.array([-1.0]),
        [-5.0, -5.0],
        [5.0, 5.0],
        handler=original,
    )

    errors_same, added_same = _take_with_handler(problem, same)
    errors_changed, added_changed = _take_with_handler(problem, changed)

    assert errors_same == []
    assert added_same == [1]
    assert len(errors_changed) == 1
    assert errors_changed[0].code == "take_problem"
    assert added_changed == [0]


def test_a_duck_typed_handler_is_compared_only_by_identity() -> None:
    first = _DuckHandler(1.0)
    second = _DuckHandler(1.0)
    problem = Problem(
        _sphere,
        2,
        1,
        np.array([-1.0]),
        [-5.0, -5.0],
        [5.0, 5.0],
        # Problem compares a duck-typed handler by identity; annotation is nominal.
        handler=cast(ConstraintHandler, first),
    )

    errors_same, added_same = _take_with_handler(problem, first)
    errors_other, added_other = _take_with_handler(problem, second)

    assert errors_same == []
    assert added_same == [1]
    assert len(errors_other) == 1
    assert errors_other[0].code == "take_problem"
    assert added_other == [0]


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
    inner = _template(1, 1)
    errors: list[ConfigurationError] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            result = strategy.solve(strategy.inner, key="array", problem=other)
            with pytest.raises(ConfigurationError) as info:
                strategy.take(result)
            errors.append(info.value)

    runtime, _, _, _ = _run(
        action, problem, attrs={"inner": inner}, generations=1, seed=1
    )
    try:
        _drive(runtime)
        assert len(errors) == 1
        assert errors[0].code == "take_problem"
    finally:
        runtime.close()


def test_islands_refuse_rows_when_cv_aggregators_differ() -> None:
    problem = Problem(_sphere, 2, 1, np.array([-1.0]), [-5.0, -5.0], [5.0, 5.0])
    left_problem = problem.derive()
    right_problem = problem.derive()
    right_problem.cv_aggregator = lambda constraints, x, g: 0.0

    def island(explicit: Problem) -> Optimizer:
        return Optimizer(
            strategy=Strategy(n=1),
            initializer=RandomInitializer(1, 1),
            termination=max_gen(1),
            problem=explicit,
        )

    root = Islands(
        [island(left_problem), island(right_problem)],
        topology="ring",
        migration_interval=1,
    )
    with pytest.raises(ConfigurationError) as info:
        _Runtime(root, problem, SerialEvaluator(), seed=1)
    assert info.value.diagnostics[0].code == "island_problem_mismatch"
    assert str(info.value.diagnostics[0].path) == "islands[1]"
