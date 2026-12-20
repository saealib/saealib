"""Public runtime state and aggregate observation regressions."""

from __future__ import annotations

import numpy as np
import pytest

from saealib import (
    GA,
    CrossoverBLXAlpha,
    DirectStrategy,
    EvaluateAll,
    Islands,
    LHSInitializer,
    MutationUniform,
    OptimizationState,
    Optimizer,
    Problem,
    SequentialSelection,
    TrueOnlyFeedback,
    TruncationSelection,
    max_gen,
)


def _problem(func=None):
    return Problem(
        func=func or (lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2))),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-4.0, -4.0],
        ub=[4.0, 4.0],
    )


def _optimizer(problem, *, crossover=None, mutation=None):
    selected_crossover = (
        CrossoverBLXAlpha(prob=0.9, alpha=0.4) if crossover is None else crossover
    )
    selected_mutation = MutationUniform(prob_var=0.1) if mutation is None else mutation
    algorithm = GA(
        crossover=selected_crossover,
        mutation=selected_mutation,
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
    )
    strategy = DirectStrategy(
        algorithm=algorithm,
        evaluation_planner=EvaluateAll(),
        feedback_builder=TrueOnlyFeedback(),
    )
    return Optimizer(
        problem=problem,
        strategy=strategy,
        initializer=LHSInitializer(10, 5),
        termination=max_gen(3),
    )


def _nested_tree(problem, derived):
    inner = Islands(
        [_optimizer(problem.derive() if derived else problem) for _ in range(2)],
        problem=problem,
        migration_interval=0,
    )
    return Islands([inner, _optimizer(problem)], problem=problem, migration_interval=0)


def test_public_optimization_state_isinstance_matches_emitted_state():
    with _optimizer(_problem()).create_runtime(seed=1) as runtime:
        assert isinstance(runtime.run(), OptimizationState)


@pytest.mark.parametrize("kind", ["shared", "distinct", "mixed"])
def test_islands_counts_problem_evaluations(kind):
    calls = []

    def objective(x):
        calls.append(1)
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    problem = _problem(objective)
    children = {
        "shared": [problem, problem],
        "distinct": [problem.derive(), problem.derive()],
        "mixed": [problem, problem.derive()],
    }[kind]
    root = Islands(
        [_optimizer(child) for child in children],
        problem=problem,
        migration_interval=0,
    )
    with root.create_runtime(seed=11) as runtime:
        last = runtime.run()
        result = runtime.result()
    assert len(calls) > 0
    assert result.fe == last.fe == len(calls)


@pytest.mark.parametrize("derived", [True, False])
def test_nested_islands_counts_follow_evaluation_ledger(derived):
    calls = []

    def objective(x):
        calls.append(1)
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    problem = _problem(objective)
    root = _nested_tree(problem, derived)
    root.islands[1].termination = max_gen(6)
    with root.create_runtime(seed=11) as runtime:
        last = runtime.run()
        result = runtime.result()
        inner = runtime.optimizer.islands[0]
        assert runtime.result(inner).fe == inner.observation.fe < last.fe
    assert len(calls) > 0
    assert last.fe == len(calls)
    assert result.fe == len(calls)


def test_ga_mutation_with_post_changes_offspring():
    calls = {"hook": 0}

    def post(rows, *args, **kwargs):
        calls["hook"] += 1
        return np.ones_like(np.asarray(rows, dtype=float))

    mutation = MutationUniform(prob_var=0.1).with_post(post)
    optimizer = _optimizer(_problem(), mutation=mutation)
    with optimizer.create_runtime(seed=1) as runtime:
        runtime.run()
        archive = runtime.result().ctx.archive
    assert calls["hook"] > 0
    assert np.any(np.all(archive.get_array("x") == 1.0, axis=1))


def test_ga_crossover_with_post_changes_offspring():
    calls = {"hook": 0}

    def post(offspring, parents, rng, ctx=None):
        calls["hook"] += 1
        return np.ones_like(np.asarray(offspring, dtype=float))

    crossover = CrossoverBLXAlpha(prob=0.9, alpha=0.4).with_post(post)
    mutation = MutationUniform(prob_var=0.0)
    optimizer = _optimizer(_problem(), crossover=crossover, mutation=mutation)
    with optimizer.create_runtime(seed=1) as runtime:
        runtime.run()
        archive = runtime.result().ctx.archive
    assert calls["hook"] > 0
    assert np.any(np.all(archive.get_array("x") == 1.0, axis=1))


def test_failed_evaluation_keeps_merged_count_until_retry():
    calls = 0

    def objective(x):
        nonlocal calls
        calls += 1
        if calls == 23:
            raise RuntimeError("evaluation stopped")
        return float(np.sum(x**2))

    problem = _problem(objective)
    root = Islands(
        [_optimizer(problem), _optimizer(problem)],
        problem=problem,
        migration_interval=0,
    )
    with root.create_runtime(seed=7) as runtime:
        runtime.step()
        published = runtime.result()
        with pytest.raises(RuntimeError, match="evaluation stopped"):
            runtime.step()
        assert runtime.result().fe == published.fe < calls
        runtime.step()
        assert runtime.result().fe == runtime.optimizer.observation.fe > calls
