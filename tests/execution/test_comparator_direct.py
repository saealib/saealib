"""Comparator runs directly as a Component without a wrapper."""

from __future__ import annotations

import numpy as np
import pytest
from _support.runtime_control import run_runtime_to_end

from saealib import (
    Optimizer,
    Problem,
    max_gen,
)
from saealib.algorithm import GA
from saealib.comparator import NSGA3, Comparator, SingleObjective
from saealib.component.position import Position
from saealib.crossover import BLXAlpha
from saealib.diagnostics import Severity
from saealib.evaluator import Serial
from saealib.exceptions import ConfigurationError
from saealib.execution.commit import SetParameter
from saealib.execution.driving import StepStatus
from saealib.initializer import Random
from saealib.mutation import Uniform
from saealib.parent_selection import Sequential
from saealib.strategy import Direct
from saealib.survivor_selection import Truncation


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
        crossover=BLXAlpha(prob=1.0, alpha=0.4),
        mutation=Uniform(prob_var=0.2),
        parent_selection=Sequential(),
        survivor_selection=Truncation(),
    )


def test_user_comparator_subclass_overrides_run_in_optimizer() -> None:
    calls: list[str] = []

    class RecordingComparator(SingleObjective):
        def sort_population(self, population):  # ty: ignore[incompatible-method-override]
            calls.append("sort_population")
            return super().sort_population(population)

        def compare_population(self, population, idx_a: int, idx_b: int) -> int:  # ty: ignore[incompatible-method-override]
            calls.append("compare_population")
            return super().compare_population(population, idx_a, idx_b)

    comparator = RecordingComparator()
    opt = Optimizer(
        problem=_sphere_problem(),
        strategy=Direct(n_offspring=2, algorithm=_ga()),
        initializer=Random(6, 4),
        termination=max_gen(2),
        comparator=comparator,
    )
    runtime = opt.create_runtime(evaluator=Serial(), seed=7)
    try:
        assert isinstance(runtime.optimizer.comparator, RecordingComparator)
        run_runtime_to_end(runtime)
    except Exception:
        runtime.close()
        raise
    assert "sort_population" in calls


def test_shared_comparator_runs_in_two_optimizers() -> None:
    shared = SingleObjective(eps_obj=1e-6)
    opt_a = Optimizer(
        problem=_sphere_problem(),
        strategy=Direct(n_offspring=2, algorithm=_ga()),
        initializer=Random(6, 4),
        termination=max_gen(2),
        comparator=shared,
    )
    opt_b = Optimizer(
        problem=_sphere_problem(),
        strategy=Direct(n_offspring=2, algorithm=_ga()),
        initializer=Random(6, 4),
        termination=max_gen(2),
        comparator=shared,
    )
    assert opt_a.comparator is shared
    assert opt_b.comparator is shared
    run_runtime_to_end(opt_a.create_runtime(evaluator=Serial(), seed=3))
    run_runtime_to_end(opt_b.create_runtime(evaluator=Serial(), seed=5))
    assert shared.constraint_rule.eps_cv == 0.0
    assert shared.eps_obj == 1e-6


def test_runtime_eps_write_does_not_leak_to_user_comparator() -> None:
    user_cmp = SingleObjective(eps_obj=1e-6)
    opt = Optimizer(
        problem=_sphere_problem(),
        strategy=Direct(n_offspring=2, algorithm=_ga()),
        initializer=Random(6, 4),
        termination=max_gen(3),
        comparator=user_cmp,
    )
    runtime = opt.create_runtime(evaluator=Serial(), seed=7)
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
        strategy=Direct(n_offspring=2, algorithm=_ga()),
        initializer=Random(6, 4),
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
    assert "SingleObjective" in selected[0].message


def test_comparator_is_component_and_nsga3_rng_is_reserved() -> None:
    assert issubclass(Comparator, object)
    cmp = NSGA3(np.array([[1.0, 0.0], [0.0, 1.0]]), seed=0)
    with pytest.raises(ConfigurationError):
        cmp.rng = np.random.default_rng(1)
