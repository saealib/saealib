"""Runtime integration tests for response surrogates and parent selections."""

from __future__ import annotations

import numpy as np
import pytest

from saealib import Optimizer, Problem, max_fe, standalone
from saealib.algorithm import GA
from saealib.crossover import SBX
from saealib.initializer import LHS
from saealib.mutation import Polynomial
from saealib.parent_selection import Random, Roulette
from saealib.population import Archive, PopulationAttribute
from saealib.strategy import Direct, IndividualBased, PreSelection
from saealib.surrogate import Kriging, Quadratic
from saealib.surrogate.manager import Single
from saealib.surrogate.rows import AllRows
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


@pytest.mark.parametrize(
    "surrogate_factory",
    [pytest.param(Kriging, id="kriging"), pytest.param(Quadratic, id="quadratic")],
)
@pytest.mark.parametrize("strategy_name", ["individual", "preselection"])
def test_surrogate_strategies_run_through_checked_runtime(
    checked_runtime, surrogate_factory, strategy_name
) -> None:
    manager = Single(
        surrogate_factory(),
        targets=["f"],
        rows=AllRows(),
        fit_scope="shared",
    )
    if strategy_name == "individual":
        strategy = IndividualBased(0.5, surrogate_manager=manager)
    else:
        strategy = PreSelection(6, 2, surrogate_manager=manager)
    optimizer = Optimizer(
        _sphere_problem(),
        strategy=strategy,
        initializer=LHS(8, 8),
        termination=max_fe(16),
    )
    with checked_runtime(optimizer, seed=1) as runtime:
        runtime.run()
        result = runtime.result()
    assert 0 < result.fe <= 16
    assert result.f is not None and np.isfinite(result.f).all()
    archive_f = result.archive.get_array("f")
    assert len(archive_f) > 8
    assert np.isfinite(archive_f).all()


@pytest.mark.parametrize(
    "surrogate_factory",
    [pytest.param(Kriging, id="kriging"), pytest.param(Quadratic, id="quadratic")],
)
def test_multi_objective_surrogate_manager_prediction_shapes(
    surrogate_factory,
) -> None:
    def two_objectives(x):
        values = np.asarray(x, dtype=float)
        return np.array([float(np.sum(values**2)), float(np.sum((values - 1.0) ** 2))])

    problem = Problem(
        func=two_objectives,
        dim=2,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )
    attributes = [
        PopulationAttribute("x", np.float64, (2,)),
        PopulationAttribute("f", np.float64, (2,)),
    ]
    archive = Archive(attributes, init_capacity=6)
    rng = np.random.default_rng(0)
    for _ in range(5):
        point = rng.uniform(-1.0, 1.0, size=2)
        archive.add(x=point, f=two_objectives(point))
    manager = Single(
        surrogate_factory(),
        targets=["f"],
        rows=AllRows(),
        fit_scope="shared",
    )
    candidates = np.array([[0.0, 0.0], [1.0, 1.0]])
    with standalone(manager, problem=problem, rng=np.random.default_rng(1)):
        prediction = manager.predict(candidates, archive, refit=True)
    assert prediction.value.shape == (2, 2)
    if surrogate_factory is Kriging:
        assert prediction.std is not None
        assert prediction.std.shape == (2, 2)
        covariance = prediction.quantities["objective"].covariance
        assert covariance is not None
        assert covariance.shape == (2, 2, 2)
    else:
        assert prediction.std is None
        assert prediction.quantities["objective"].covariance is None


def _ga_optimizer(parent_selection):
    algorithm = GA(
        crossover=SBX(prob=0.9, eta=10.0),
        mutation=Polynomial(prob_var=0.5, eta=10.0),
        parent_selection=parent_selection,
        survivor_selection=Truncation(),
    )
    return Optimizer(
        _sphere_problem(),
        strategy=Direct(algorithm=algorithm),
        initializer=LHS(6, 6),
        termination=max_fe(18),
    )


def test_ga_with_roulette_parent_selection_runs_through_checked_runtime(
    checked_runtime,
) -> None:
    with checked_runtime(_ga_optimizer(Roulette()), seed=2) as runtime:
        runtime.run()
        result = runtime.result()
    assert 0 < result.fe <= 18
    assert result.f is not None and np.isfinite(result.f).all()
    assert len(result.population) == 6
    archive_f = result.archive.get_array("f")
    assert len(archive_f) > 6 and np.isfinite(archive_f).all()


def test_ga_with_random_parent_selection_runs_through_checked_runtime(
    checked_runtime,
) -> None:
    with checked_runtime(_ga_optimizer(Random()), seed=3) as runtime:
        runtime.run()
        result = runtime.result()
    assert 0 < result.fe <= 18
    assert result.f is not None and np.isfinite(result.f).all()
    assert len(result.population) == 6
    archive_f = result.archive.get_array("f")
    assert len(archive_f) > 6 and np.isfinite(archive_f).all()
