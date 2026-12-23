"""Comparator runs directly as a Component without a wrapper."""

from __future__ import annotations

import numpy as np
import pytest

from saealib import (
    GA,
    Comparator,
    CrossoverBLXAlpha,
    DirectStrategy,
    MutationUniform,
    Optimizer,
    Problem,
    RandomInitializer,
    SequentialSelection,
    SingleObjectiveComparator,
    TruncationSelection,
    max_gen,
)
from saealib.comparators import NSGA3Comparator
from saealib.component.position import Position
from saealib.diagnostics import Severity
from saealib.evaluators import SerialEvaluator
from saealib.exceptions import ConfigurationError
from saealib.execution.commit import SetParameter
from saealib.execution.driving import StepStatus


def _sphere_problem() -> Problem:
    return Problem(
        func=lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )


def _ga() -> GA:
    return GA(
        crossover=CrossoverBLXAlpha(prob=1.0, alpha=0.4),
        mutation=MutationUniform(prob_var=0.2),
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
    )


def _run_to_end(runtime) -> None:
    try:
        status = StepStatus.ADVANCED
        for _ in range(50):
            status = runtime.step()
            if status is StepStatus.FINISHED:
                break
        assert status is StepStatus.FINISHED
    finally:
        runtime.close()


def test_user_comparator_subclass_overrides_run_in_optimizer() -> None:
    calls: list[str] = []

    class RecordingComparator(SingleObjectiveComparator):
        def sort_population(self, population):
            calls.append("sort_population")
            return super().sort_population(population)

        def compare_population(self, population, idx_a: int, idx_b: int) -> int:
            calls.append("compare_population")
            return super().compare_population(population, idx_a, idx_b)

    comparator = RecordingComparator(direction=-1.0)
    opt = Optimizer(
        problem=_sphere_problem(),
        strategy=DirectStrategy(n_offspring=2, algorithm=_ga()),
        initializer=RandomInitializer(6, 4),
        termination=max_gen(2),
        comparator=comparator,
    )
    runtime = opt.create_runtime(evaluator=SerialEvaluator(), seed=7)
    try:
        assert isinstance(runtime.optimizer.comparator, RecordingComparator)
        _run_to_end(runtime)
    except Exception:
        runtime.close()
        raise
    assert "sort_population" in calls


def test_shared_comparator_runs_in_two_optimizers() -> None:
    shared = SingleObjectiveComparator(direction=-1.0, eps_obj=1e-6)
    opt_a = Optimizer(
        problem=_sphere_problem(),
        strategy=DirectStrategy(n_offspring=2, algorithm=_ga()),
        initializer=RandomInitializer(6, 4),
        termination=max_gen(2),
        comparator=shared,
    )
    opt_b = Optimizer(
        problem=_sphere_problem(),
        strategy=DirectStrategy(n_offspring=2, algorithm=_ga()),
        initializer=RandomInitializer(6, 4),
        termination=max_gen(2),
        comparator=shared,
    )
    assert opt_a.comparator is shared
    assert opt_b.comparator is shared
    _run_to_end(opt_a.create_runtime(evaluator=SerialEvaluator(), seed=3))
    _run_to_end(opt_b.create_runtime(evaluator=SerialEvaluator(), seed=5))
    assert shared.constraint_rule.eps_cv == 0.0
    assert shared.eps_obj == 1e-6


def test_runtime_eps_write_does_not_leak_to_user_comparator() -> None:
    user_cmp = SingleObjectiveComparator(direction=-1.0, eps_obj=1e-6)
    opt = Optimizer(
        problem=_sphere_problem(),
        strategy=DirectStrategy(n_offspring=2, algorithm=_ga()),
        initializer=RandomInitializer(6, 4),
        termination=max_gen(3),
        comparator=user_cmp,
    )
    runtime = opt.create_runtime(evaluator=SerialEvaluator(), seed=7)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        runtime.request(
            SetParameter(Position.parse("comparator.constraint_rule"), "eps_cv", 2.5)
        )
        runtime.request(SetParameter(Position.parse("comparator"), "eps_obj", 0.25))
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimizer.comparator.constraint_rule.eps_cv == 2.5
        assert runtime.optimizer.comparator.eps_obj == 0.25
        assert user_cmp.constraint_rule.eps_cv == 0.0
        assert user_cmp.eps_obj == 1e-6
    finally:
        runtime.close()


def test_default_comparator_marking_and_single_storage() -> None:
    opt = Optimizer(
        problem=_sphere_problem(),
        strategy=DirectStrategy(n_offspring=2, algorithm=_ga()),
        initializer=RandomInitializer(6, 4),
        termination=max_gen(2),
    )
    assert not hasattr(opt, "_requested_comparator")
    assert not hasattr(opt, "_prepare_comparator")
    diagnostics = opt.diagnose()
    selected = [
        d
        for d in diagnostics
        if d.code == "component_binding_selected"
        and d.path == Position.parse("comparator")
    ]
    assert len(selected) == 1
    assert selected[0].severity is Severity.INFO
    assert "SingleObjectiveComparator" in selected[0].message


def test_comparator_is_component_and_nsga3_rng_is_reserved() -> None:
    assert issubclass(Comparator, object)
    cmp = NSGA3Comparator(np.array([[1.0, 0.0], [0.0, 1.0]]), seed=0)
    with pytest.raises(ConfigurationError):
        cmp.rng = np.random.default_rng(1)
