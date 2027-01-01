"""Scored strategies run directly and Optimizer accepts child arguments."""

from __future__ import annotations

import numpy as np
import pytest
from _support.runtime_control import run_runtime_to_end

from saealib import (
    Optimizer,
    Problem,
    max_gen,
)
from saealib.acquisition import MeanPrediction
from saealib.algorithm import GA
from saealib.crossover import BLXAlpha
from saealib.evaluator import Serial
from saealib.exceptions import ConfigurationError
from saealib.initializer import Random
from saealib.mutation import Uniform
from saealib.parent_selection import Sequential
from saealib.strategy import (
    Direct,
    GenerationBased,
    IndividualBased,
    OptimizationStrategy,
    PreSelection,
)
from saealib.surrogate import RBF
from saealib.surrogate.manager import (
    Global,
    Local,
)
from saealib.surrogate.rbf_kernel import Gaussian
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


def _rbf() -> RBF:
    return RBF(Gaussian())


def _manager(surrogate: RBF | None = None) -> Global:
    return Global(_rbf() if surrogate is None else surrogate)


def test_individual_based_subclass_overrides_run_in_optimizer() -> None:
    calls: list[str] = []

    class RecordingIB(IndividualBased):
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

    strategy = RecordingIB(
        0.5,
        algorithm=_ga(),
        surrogate_manager=_manager(),
        acquisition=MeanPrediction(),
    )
    opt = Optimizer(
        problem=_sphere_problem(),
        strategy=strategy,
        initializer=Random(6, 4),
        termination=max_gen(2),
    )
    run_runtime_to_end(opt.create_runtime(evaluator=Serial(), seed=7))
    assert "propose" in calls
    assert "apply_results" in calls


def test_generation_based_subclass_overrides_run_in_optimizer() -> None:
    calls: list[str] = []

    class RecordingGB(GenerationBased):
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

    strategy = RecordingGB(
        1,
        algorithm=_ga(),
        surrogate_manager=_manager(),
        acquisition=MeanPrediction(),
    )
    opt = Optimizer(
        problem=_sphere_problem(),
        strategy=strategy,
        initializer=Random(6, 4),
        termination=max_gen(2),
    )
    run_runtime_to_end(opt.create_runtime(evaluator=Serial(), seed=7))
    assert "propose" in calls
    assert "apply_results" in calls


def test_pre_selection_subclass_overrides_run_in_optimizer() -> None:
    calls: list[str] = []

    class RecordingPS(PreSelection):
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

    strategy = RecordingPS(
        6,
        2,
        algorithm=_ga(),
        surrogate_manager=_manager(),
        acquisition=MeanPrediction(),
    )
    opt = Optimizer(
        problem=_sphere_problem(),
        strategy=strategy,
        initializer=Random(6, 4),
        termination=max_gen(2),
    )
    run_runtime_to_end(opt.create_runtime(evaluator=Serial(), seed=7))
    assert "propose" in calls
    assert "apply_results" in calls


def test_pre_run_child_assignment_takes_effect_on_new_runtime() -> None:
    opt = Optimizer(
        problem=_sphere_problem(),
        strategy=IndividualBased(
            0.5,
            algorithm=_ga(prob_var=0.123),
            surrogate_manager=_manager(),
            acquisition=MeanPrediction(),
        ),
        initializer=Random(6, 4),
        termination=max_gen(2),
    )
    first_runtime = opt.create_runtime(evaluator=Serial(), seed=3)
    try:
        opt.strategy.algorithm = _ga(prob_var=0.789)
        second_runtime = opt.create_runtime(evaluator=Serial(), seed=3)
        try:
            assert (
                first_runtime.optimizer.strategy.algorithm.mutation.prob_var
                == pytest.approx(0.123)
            )
            assert (
                second_runtime.optimizer.strategy.algorithm.mutation.prob_var
                == pytest.approx(0.789)
            )
        finally:
            second_runtime.close()
    finally:
        first_runtime.close()


def test_optimizer_places_algorithm_surrogate_manager_and_acquisition() -> None:
    alg = _ga(prob_var=0.3)
    mgr = _manager()
    acq = MeanPrediction()
    base = IndividualBased(0.5)
    opt = Optimizer(
        problem=_sphere_problem(),
        strategy=base,
        algorithm=alg,
        surrogate=mgr,
        acquisition=acq,
        initializer=Random(6, 4),
        termination=max_gen(2),
    )
    assert opt.strategy is not base
    assert base.algorithm is None
    assert base.surrogate_manager is None
    assert base.acquisition is None
    assert opt.strategy.algorithm is alg
    assert opt.strategy.surrogate_manager is mgr
    assert opt.strategy.acquisition is acq
    run_runtime_to_end(opt.create_runtime(evaluator=Serial(), seed=5))


def test_optimizer_wraps_bare_surrogate_in_default_manager() -> None:
    surrogate = _rbf()
    opt = Optimizer(
        problem=_sphere_problem(),
        strategy=IndividualBased(0.5),
        algorithm=_ga(),
        surrogate=surrogate,
        acquisition=MeanPrediction(),
        initializer=Random(6, 4),
        termination=max_gen(2),
    )
    assert isinstance(opt.strategy.surrogate_manager, Local)
    assert opt.strategy.surrogate_manager.surrogate is surrogate
    run_runtime_to_end(opt.create_runtime(evaluator=Serial(), seed=5))


def test_optimizer_with_omitted_strategy_builds_default_and_places_children() -> None:
    alg = _ga(prob_var=0.42)
    surrogate = _rbf()
    acq = MeanPrediction()
    opt = Optimizer(
        problem=_sphere_problem(),
        algorithm=alg,
        surrogate=surrogate,
        acquisition=acq,
        initializer=Random(6, 4),
        termination=max_gen(2),
    )
    runtime = opt.create_runtime(evaluator=Serial(), seed=5)
    try:
        placed = runtime.optimizer.strategy
        assert isinstance(placed, IndividualBased)
        assert placed.algorithm.mutation.prob_var == pytest.approx(0.42)
        assert isinstance(placed.surrogate_manager, Local)
        assert isinstance(placed.acquisition, MeanPrediction)
    finally:
        runtime.close()


def test_optimizer_copies_strategy_before_a_surrogate_can_be_placed() -> None:
    shared = IndividualBased()
    opt = Optimizer(strategy=shared, surrogate=_rbf())

    opt.strategy.algorithm = _ga()
    assert shared.algorithm is None


def test_optimizer_copy_rule_keeps_shared_strategy_unchanged() -> None:
    shared = IndividualBased(0.5)
    opt_a = Optimizer(
        problem=_sphere_problem(),
        strategy=shared,
        algorithm=_ga(prob_var=0.15),
        surrogate=_manager(),
        acquisition=MeanPrediction(),
        initializer=Random(6, 4),
        termination=max_gen(2),
    )
    opt_b = Optimizer(
        problem=_sphere_problem(),
        strategy=shared,
        algorithm=_ga(prob_var=0.85),
        surrogate=_manager(),
        acquisition=MeanPrediction(),
        initializer=Random(6, 4),
        termination=max_gen(2),
    )
    assert shared.algorithm is None
    assert shared.surrogate_manager is None
    assert shared.acquisition is None
    assert opt_a.strategy is not shared
    assert opt_b.strategy is not shared
    assert opt_a.strategy is not opt_b.strategy
    assert opt_a.strategy.algorithm.mutation.prob_var == pytest.approx(0.15)
    assert opt_b.strategy.algorithm.mutation.prob_var == pytest.approx(0.85)
    run_runtime_to_end(opt_a.create_runtime(evaluator=Serial(), seed=9))
    run_runtime_to_end(opt_b.create_runtime(evaluator=Serial(), seed=9))

    plain_opt = Optimizer(
        problem=_sphere_problem(),
        strategy=shared,
        initializer=Random(6, 4),
        termination=max_gen(2),
    )
    assert plain_opt.strategy is shared


def test_optimizer_refuses_missing_and_occupied_positions() -> None:
    class BareStrategy(OptimizationStrategy):
        pass

    problem = _sphere_problem()
    with pytest.raises(ConfigurationError, match=r"BareStrategy.*algorithm"):
        Optimizer(problem, strategy=BareStrategy(), algorithm=_ga())

    with pytest.raises(ConfigurationError, match=r"Direct.*surrogate"):
        Optimizer(problem, strategy=Direct(), surrogate=_rbf())

    with pytest.raises(ConfigurationError, match=r"Direct.*acquisition"):
        Optimizer(problem, strategy=Direct(), acquisition=MeanPrediction())

    with pytest.raises(ConfigurationError, match=r"Direct.*algorithm"):
        Optimizer(problem, strategy=Direct(algorithm=_ga()), algorithm=_ga())

    with pytest.raises(ConfigurationError, match=r"IndividualBased.*surrogate"):
        Optimizer(
            problem,
            strategy=IndividualBased(surrogate_manager=_manager()),
            surrogate=_rbf(),
        )

    with pytest.raises(ConfigurationError, match=r"IndividualBased.*acquisition"):
        Optimizer(
            problem,
            strategy=IndividualBased(acquisition=MeanPrediction()),
            acquisition=MeanPrediction(),
        )

    with pytest.raises(ConfigurationError, match=r"surrogate.*IndividualBased"):
        Optimizer(
            problem,
            strategy=IndividualBased(),
            surrogate=object(),
        )
