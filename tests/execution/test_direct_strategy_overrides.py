"""Direct and SteadyState run directly as runtime components."""

from __future__ import annotations

import inspect
from typing import cast

import numpy as np
import pytest
from _support.runtime_control import run_runtime_to_end

import saealib.strategy._direct as direct_module
from saealib import (
    Optimizer,
    Problem,
    max_gen,
    minimize,
)
from saealib.algorithm import (
    GA,
    PSO,
)
from saealib.crossover import BLXAlpha
from saealib.evaluator import Serial
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.initializer import Random
from saealib.mutation import Uniform
from saealib.parent_selection import Sequential
from saealib.strategy import (
    Direct,
    OptimizationStrategy,
    SteadyState,
)
from saealib.strategy import OptimizationStrategy as DrivingOptimizationStrategy
from saealib.strategy.base import OptimizationStrategy as BaseOptimizationStrategy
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


def _ga(prob_var: float = 0.2) -> GA:
    return GA(
        crossover=BLXAlpha(prob=1.0, alpha=0.4),
        mutation=Uniform(prob_var=prob_var),
        parent_selection=Sequential(),
        survivor_selection=Truncation(),
    )


def test_root_and_runtime_optimization_strategy_are_the_same_class() -> None:
    assert OptimizationStrategy is BaseOptimizationStrategy
    assert OptimizationStrategy is DrivingOptimizationStrategy
    assert issubclass(Direct, OptimizationStrategy)
    assert issubclass(SteadyState, Direct)


def test_direct_strategy_subclass_overrides_run_in_optimizer() -> None:
    calls: list[str] = []

    class RecordingDirect(Direct):
        def propose(self, population, archive, *, limit, comparator=None):
            calls.append("propose")
            return super().propose(
                population,
                archive,
                limit=limit,
                comparator=comparator,
            )

        def apply_results(self, results, population, archive, *, comparator=None):
            calls.append("apply_results")
            return super().apply_results(
                results,
                population,
                archive,
                comparator=comparator,
            )

    strategy = RecordingDirect(n_offspring=2, algorithm=_ga())
    optimizer = Optimizer(
        problem=_sphere_problem(),
        strategy=strategy,
        initializer=Random(6, 4),
        termination=max_gen(2),
    )
    runtime = optimizer.create_runtime(evaluator=Serial(), seed=7)
    run_runtime_to_end(runtime)
    assert "propose" in calls
    assert "apply_results" in calls


def test_steady_state_strategy_subclass_overrides_run_in_optimizer() -> None:
    calls: list[str] = []

    class RecordingSteadyState(SteadyState):
        def propose(self, population, archive, *, limit, comparator=None):
            calls.append("propose")
            return super().propose(
                population,
                archive,
                limit=limit,
                comparator=comparator,
            )

        def apply_results(self, results, population, archive, *, comparator=None):
            calls.append("apply_results")
            return super().apply_results(
                results,
                population,
                archive,
                comparator=comparator,
            )

    strategy = RecordingSteadyState(algorithm=_ga())
    assert strategy.supports_async_refill is True
    optimizer = Optimizer(
        problem=_sphere_problem(),
        strategy=strategy,
        initializer=Random(6, 4),
        termination=max_gen(2),
    )
    runtime = optimizer.create_runtime(evaluator=Serial(), seed=7)
    run_runtime_to_end(runtime)
    assert "propose" in calls
    assert "apply_results" in calls


def test_pre_run_algorithm_assignment_affects_only_new_runtime() -> None:
    first_alg = _ga(prob_var=0.111)
    second_alg = _ga(prob_var=0.888)
    optimizer = Optimizer(
        problem=_sphere_problem(),
        strategy=Direct(n_offspring=2, algorithm=first_alg),
        initializer=Random(6, 4),
        termination=max_gen(2),
    )
    first_runtime = optimizer.create_runtime(evaluator=Serial(), seed=3)
    try:
        optimizer.strategy.algorithm = second_alg
        second_runtime = optimizer.create_runtime(evaluator=Serial(), seed=3)
        try:
            assert (
                first_runtime.optimizer.strategy.algorithm.mutation.prob_var
                == pytest.approx(0.111)
            )
            assert (
                second_runtime.optimizer.strategy.algorithm.mutation.prob_var
                == pytest.approx(0.888)
            )
        finally:
            second_runtime.close()
    finally:
        first_runtime.close()


def test_steady_state_refuses_full_population_algorithm_at_init_and_pre_run() -> None:
    with pytest.raises(ConfigurationError, match="updates every row"):
        SteadyState(algorithm=PSO())

    strategy = SteadyState(algorithm=_ga())
    strategy.algorithm = PSO()
    optimizer = Optimizer(
        problem=_sphere_problem(),
        strategy=strategy,
        initializer=Random(6, 4),
        termination=max_gen(2),
    )
    with pytest.raises(ConfigurationError, match="updates every row"):
        optimizer.create_runtime(evaluator=Serial(), seed=5)


def test_private_factory_and_refill_constructor_parameter_are_absent() -> None:
    assert not hasattr(direct_module, "_direct_component")
    assert not hasattr(direct_module, "_DirectStrategyComponent")
    assert "supports_async_refill" not in inspect.signature(Direct).parameters
    assert "supports_async_refill" not in inspect.signature(SteadyState).parameters


def test_user_strategy_with_direct_positions_runs_in_both_entries() -> None:
    class UserStrategy(OptimizationStrategy):
        _required_children = Direct._required_children
        supports_async_refill = False
        completion = Direct.completion

        def __init__(self) -> None:
            # Structural reuse: this supported composition pattern is not a subclass.
            Direct.__init__(cast(Direct, self))

        propose = Direct.propose
        apply_results = Direct.apply_results

    problem = _sphere_problem()
    user = UserStrategy()
    optimizer = Optimizer(
        problem,
        strategy=user,
        algorithm=_ga(prob_var=0.25),
        initializer=Random(6, 4),
        termination=max_gen(2),
    )
    assert user.algorithm is None
    assert optimizer.strategy is not user
    runtime = optimizer.create_runtime(evaluator=Serial(), seed=7)
    run_runtime_to_end(runtime)

    minimized = UserStrategy()
    result = minimize(
        problem,
        strategy=minimized,
        algorithm=_ga(prob_var=0.35),
        max_fe=12,
        seed=11,
        verbose=False,
    )
    assert minimized.algorithm is None
    assert result.fe > 0


def test_minimize_accepts_direct_strategy_with_algorithm() -> None:
    result = minimize(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        strategy=Direct(n_offspring=2),
        algorithm=_ga(prob_var=0.25),
        max_fe=12,
        pop_size=4,
        seed=11,
    )
    assert result.best is not None

    with pytest.raises(ValidationError, match="surrogate cannot be added"):
        minimize(
            lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
            dim=2,
            lb=[-5.0, -5.0],
            ub=[5.0, 5.0],
            strategy=Direct(n_offspring=2),
            surrogate="rbf",
            max_fe=12,
            pop_size=4,
            seed=11,
        )


def test_refill_refusals_name_the_strategy_and_the_working_alternative() -> None:
    message = ""
    with pytest.raises(ConfigurationError) as raised:
        SteadyState(algorithm=PSO())
    message = str(raised.value)
    assert "SteadyState" in message
    assert "Direct()" in message
    assert "Direct strategy" not in message
    assert "refilling strategy.SteadyState" in message

    strategy = SteadyState(algorithm=_ga())
    strategy.algorithm = PSO()
    optimizer = Optimizer(
        problem=_sphere_problem(),
        strategy=strategy,
        initializer=Random(6, 4),
        termination=max_gen(2),
    )
    with pytest.raises(ConfigurationError) as runtime_error:
        optimizer.create_runtime(evaluator=Serial(), seed=5)
    assert "SteadyState" in str(runtime_error.value)
    assert "Direct()" in str(runtime_error.value)

    steady = SteadyState()
    provenance = getattr(steady, "_default_component_provenance", ())
    messages = " ".join(reason for _, _, reason, _ in provenance)
    assert "SteadyState" in messages
    assert "Direct" not in messages
