"""DirectStrategy and SteadyStateStrategy run directly as runtime components."""

from __future__ import annotations

import inspect
from typing import cast

import numpy as np
import pytest
from _support.runtime_control import run_runtime_to_end

import saealib.strategies.direct as direct_module
from saealib import (
    GA,
    PSO,
    CrossoverBLXAlpha,
    DirectStrategy,
    MutationUniform,
    OptimizationStrategy,
    Optimizer,
    Problem,
    RandomInitializer,
    SequentialSelection,
    SteadyStateStrategy,
    TruncationSelection,
    max_gen,
    minimize,
)
from saealib.evaluators import SerialEvaluator
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.strategies import OptimizationStrategy as DrivingOptimizationStrategy
from saealib.strategies.base import OptimizationStrategy as BaseOptimizationStrategy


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
        crossover=CrossoverBLXAlpha(prob=1.0, alpha=0.4),
        mutation=MutationUniform(prob_var=prob_var),
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
    )


def test_root_and_runtime_optimization_strategy_are_the_same_class() -> None:
    assert OptimizationStrategy is BaseOptimizationStrategy
    assert OptimizationStrategy is DrivingOptimizationStrategy
    assert issubclass(DirectStrategy, OptimizationStrategy)
    assert issubclass(SteadyStateStrategy, DirectStrategy)


def test_direct_strategy_subclass_overrides_run_in_optimizer() -> None:
    calls: list[str] = []

    class RecordingDirect(DirectStrategy):
        def propose(self, population, archive, *, progress, limit, comparator=None):
            calls.append("propose")
            return super().propose(
                population,
                archive,
                progress=progress,
                limit=limit,
                comparator=comparator,
            )

        def apply_results(
            self, results, population, archive, *, progress, comparator=None
        ):
            calls.append("apply_results")
            return super().apply_results(
                results,
                population,
                archive,
                progress=progress,
                comparator=comparator,
            )

    strategy = RecordingDirect(n_offspring=2, algorithm=_ga())
    optimizer = Optimizer(
        problem=_sphere_problem(),
        strategy=strategy,
        initializer=RandomInitializer(6, 4),
        termination=max_gen(2),
    )
    runtime = optimizer.create_runtime(evaluator=SerialEvaluator(), seed=7)
    run_runtime_to_end(runtime)
    assert "propose" in calls
    assert "apply_results" in calls


def test_steady_state_strategy_subclass_overrides_run_in_optimizer() -> None:
    calls: list[str] = []

    class RecordingSteadyState(SteadyStateStrategy):
        def propose(self, population, archive, *, progress, limit, comparator=None):
            calls.append("propose")
            return super().propose(
                population,
                archive,
                progress=progress,
                limit=limit,
                comparator=comparator,
            )

        def apply_results(
            self, results, population, archive, *, progress, comparator=None
        ):
            calls.append("apply_results")
            return super().apply_results(
                results,
                population,
                archive,
                progress=progress,
                comparator=comparator,
            )

    strategy = RecordingSteadyState(algorithm=_ga())
    assert strategy.supports_async_refill is True
    optimizer = Optimizer(
        problem=_sphere_problem(),
        strategy=strategy,
        initializer=RandomInitializer(6, 4),
        termination=max_gen(2),
    )
    runtime = optimizer.create_runtime(evaluator=SerialEvaluator(), seed=7)
    run_runtime_to_end(runtime)
    assert "propose" in calls
    assert "apply_results" in calls


def test_pre_run_algorithm_assignment_affects_only_new_runtime() -> None:
    first_alg = _ga(prob_var=0.111)
    second_alg = _ga(prob_var=0.888)
    optimizer = Optimizer(
        problem=_sphere_problem(),
        strategy=DirectStrategy(n_offspring=2, algorithm=first_alg),
        initializer=RandomInitializer(6, 4),
        termination=max_gen(2),
    )
    first_runtime = optimizer.create_runtime(evaluator=SerialEvaluator(), seed=3)
    try:
        optimizer.strategy.algorithm = second_alg
        second_runtime = optimizer.create_runtime(evaluator=SerialEvaluator(), seed=3)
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
        SteadyStateStrategy(algorithm=PSO())

    strategy = SteadyStateStrategy(algorithm=_ga())
    strategy.algorithm = PSO()
    optimizer = Optimizer(
        problem=_sphere_problem(),
        strategy=strategy,
        initializer=RandomInitializer(6, 4),
        termination=max_gen(2),
    )
    with pytest.raises(ConfigurationError, match="updates every row"):
        optimizer.create_runtime(evaluator=SerialEvaluator(), seed=5)


def test_private_factory_and_refill_constructor_parameter_are_absent() -> None:
    assert not hasattr(direct_module, "_direct_component")
    assert not hasattr(direct_module, "_DirectStrategyComponent")
    assert "supports_async_refill" not in inspect.signature(DirectStrategy).parameters
    assert (
        "supports_async_refill" not in inspect.signature(SteadyStateStrategy).parameters
    )


def test_user_strategy_with_direct_positions_runs_in_both_entries() -> None:
    class UserStrategy(OptimizationStrategy):
        _required_children = DirectStrategy._required_children
        supports_async_refill = False
        completion = DirectStrategy.completion

        def __init__(self) -> None:
            # Structural reuse: this supported composition pattern is not a subclass.
            DirectStrategy.__init__(cast(DirectStrategy, self))

        propose = DirectStrategy.propose
        apply_results = DirectStrategy.apply_results

    problem = _sphere_problem()
    user = UserStrategy()
    optimizer = Optimizer(
        problem,
        strategy=user,
        algorithm=_ga(prob_var=0.25),
        initializer=RandomInitializer(6, 4),
        termination=max_gen(2),
    )
    assert user.algorithm is None
    assert optimizer.strategy is not user
    runtime = optimizer.create_runtime(evaluator=SerialEvaluator(), seed=7)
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
        strategy=DirectStrategy(n_offspring=2),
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
            strategy=DirectStrategy(n_offspring=2),
            surrogate="rbf",
            max_fe=12,
            pop_size=4,
            seed=11,
        )


def test_refill_refusals_name_the_strategy_and_the_working_alternative() -> None:
    message = ""
    with pytest.raises(ConfigurationError) as raised:
        SteadyStateStrategy(algorithm=PSO())
    message = str(raised.value)
    assert "SteadyStateStrategy" in message
    assert "DirectStrategy()" in message
    assert "Direct strategy" not in message
    assert "refilling SteadyStateStrategy" in message

    strategy = SteadyStateStrategy(algorithm=_ga())
    strategy.algorithm = PSO()
    optimizer = Optimizer(
        problem=_sphere_problem(),
        strategy=strategy,
        initializer=RandomInitializer(6, 4),
        termination=max_gen(2),
    )
    with pytest.raises(ConfigurationError) as runtime_error:
        optimizer.create_runtime(evaluator=SerialEvaluator(), seed=5)
    assert "SteadyStateStrategy" in str(runtime_error.value)
    assert "DirectStrategy()" in str(runtime_error.value)

    steady = SteadyStateStrategy()
    provenance = getattr(steady, "_default_component_provenance", ())
    messages = " ".join(reason for _, _, reason, _ in provenance)
    assert "SteadyStateStrategy" in messages
    assert "DirectStrategy" not in messages
