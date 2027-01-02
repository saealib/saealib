"""Runtime integration tests for response surrogates and parent selections."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from saealib import (
    ConfigurationError,
    InequalityConstraint,
    Optimizer,
    Problem,
    ValidationError,
    max_fe,
    standalone,
)
from saealib.algorithm import GA
from saealib.crossover import SBX
from saealib.initializer import LHS
from saealib.mutation import Polynomial
from saealib.parent_selection import Random, Roulette
from saealib.population import Archive, PopulationAttribute
from saealib.strategy import Direct, IndividualBased, PreSelection
from saealib.surrogate import Kriging, Quadratic
from saealib.surrogate.manager import Global, Local, Single
from saealib.surrogate.rows import AllRows
from saealib.survivor_selection import RVEA, Truncation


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
    model = surrogate_factory()
    manager = Single(
        model,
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
    else:
        assert prediction.std is None
    assert prediction.quantities["objective"].covariance is None


def _constrained_problem() -> Problem:
    return Problem(
        func=lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            InequalityConstraint(
                lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2) - 1.0)
            )
        ],
    )


def _multi_objective_problem() -> Problem:
    def two_objectives(x):
        values = np.asarray(x, dtype=float)
        return np.array([float(np.sum(values**2)), float(np.sum((values - 1.0) ** 2))])

    return Problem(
        func=two_objectives,
        dim=2,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )


def _kriging_manager_optimizer(problem: Problem, manager_kind: str, *, joint=False):
    if manager_kind == "bare":
        return Optimizer(
            problem,
            strategy=IndividualBased(0.5),
            surrogate=Kriging(joint_covariance=joint),
            initializer=LHS(6, 6),
            termination=max_fe(14),
        )
    targets = ["f", "g"] if len(problem.constraints) else ["f"]
    model = Kriging(length_scale=1.0, nugget=0.01, joint_covariance=joint)
    if manager_kind == "single":
        manager = Single(
            model,
            targets=targets,
            rows=AllRows(),
            fit_scope="shared",
        )
    elif manager_kind == "global":
        manager = Global(model, targets=targets)
    elif manager_kind == "local":
        manager = Local(model, targets=targets)
    else:
        raise AssertionError(manager_kind)
    return Optimizer(
        problem,
        strategy=IndividualBased(0.5, surrogate_manager=manager),
        initializer=LHS(6, 6),
        termination=max_fe(14),
    )


@pytest.mark.parametrize(
    "problem_factory",
    [
        pytest.param(_constrained_problem, id="constrained"),
        pytest.param(_multi_objective_problem, id="multi-objective"),
    ],
)
@pytest.mark.parametrize("manager_kind", ["bare", "single", "global", "local"])
def test_default_kriging_runs_with_manager_shapes_and_problem_kinds(
    checked_runtime, problem_factory, manager_kind
) -> None:
    optimizer = _kriging_manager_optimizer(problem_factory(), manager_kind)
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
        result = runtime.result()
    assert result.fe > 0
    assert result.f is not None and np.isfinite(result.f).all()


def test_kriging_joint_covariance_refuses_mixed_objective_and_constraint_fit() -> None:
    optimizer = _kriging_manager_optimizer(_constrained_problem(), "single", joint=True)
    with (
        pytest.raises(ValidationError, match="single-objective regression only"),
        optimizer.create_runtime(seed=0) as runtime,
    ):
        runtime.run()


def test_kriging_joint_covariance_works_with_objective_only_manager() -> None:
    manager = Single(
        Kriging(length_scale=1.0, nugget=0.01, joint_covariance=True),
        targets=["f"],
        rows=AllRows(),
        fit_scope="shared",
    )
    optimizer = Optimizer(
        _constrained_problem(),
        strategy=IndividualBased(0.5, surrogate_manager=manager),
        initializer=LHS(6, 6),
        termination=max_fe(14),
    )
    with pytest.warns(RuntimeWarning, match="constraints_not_learned"):
        runtime = optimizer.create_runtime(seed=0)
    with runtime:
        runtime.run()
        result = runtime.result()
    assert result.fe > 0
    assert result.f is not None and np.isfinite(result.f).all()


def test_kriging_joint_covariance_setting_does_not_change_unused_archive() -> None:
    archives = []
    for joint in (False, True):
        manager = Single(
            Kriging(length_scale=1.0, nugget=0.01, joint_covariance=joint),
            targets=["f"],
            rows=AllRows(),
            fit_scope="shared",
        )
        optimizer = Optimizer(
            _sphere_problem(),
            strategy=IndividualBased(0.5, surrogate_manager=manager),
            initializer=LHS(6, 6),
            termination=max_fe(12),
        )
        with optimizer.create_runtime(seed=0) as runtime:
            runtime.run()
            result = runtime.result()
        archives.append(result.archive)
    np.testing.assert_array_equal(
        archives[0].get_array("x"), archives[1].get_array("x")
    )
    np.testing.assert_array_equal(
        archives[0].get_array("f"), archives[1].get_array("f")
    )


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


def test_kriging_refuses_multi_objective_joint_covariance_before_evaluation() -> None:
    optimizer = Optimizer(
        _multi_objective_problem(),
        strategy=IndividualBased(0.5),
        surrogate=Kriging(length_scale=1.0, joint_covariance=True),
        initializer=LHS(6, 6),
        termination=max_fe(14),
    )
    with pytest.raises(ConfigurationError, match="single-objective regression only"):
        optimizer.create_runtime(seed=0)


def test_kriging_refuses_mismatched_length_scale_before_evaluation() -> None:
    optimizer = Optimizer(
        _sphere_problem(),
        strategy=IndividualBased(0.5),
        surrogate=Kriging(length_scale=(1.0, 2.0, 3.0)),
        initializer=LHS(6, 6),
        termination=max_fe(14),
    )
    with pytest.raises(ConfigurationError, match="length_scale"):
        optimizer.create_runtime(seed=0)


def _single_kriging_runtime(checked_runtime: Any):
    model = Kriging(length_scale=1.0, nugget=0.01)
    manager = Single(
        model,
        targets=["f"],
        rows=AllRows(),
        fit_scope="shared",
    )
    optimizer = Optimizer(
        _sphere_problem(),
        strategy=IndividualBased(0.5, surrogate_manager=manager),
        initializer=LHS(6, 6),
        termination=max_fe(14),
    )
    return optimizer


def test_kriging_refuses_mismatched_length_scale_set_parameter_live(
    checked_runtime,
) -> None:
    from saealib.execution.commit import SetParameter

    optimizer = _single_kriging_runtime(checked_runtime)
    with optimizer.create_runtime(seed=0, on_rejection="stop") as runtime:
        runtime.step()
        tree = runtime.optimizer.observation.tree
        position = next(
            str(candidate) for candidate in tree if isinstance(tree[candidate], Kriging)
        )
        runtime.request(SetParameter(position, "length_scale", (1.0, 2.0, 3.0)))
        with pytest.raises(ConfigurationError, match="length_scale"):
            runtime.step()


def test_kriging_refuses_mismatched_length_scale_replacement_live(
    checked_runtime,
) -> None:
    from saealib.execution.commit import ReplaceComponent

    optimizer = _single_kriging_runtime(checked_runtime)
    with optimizer.create_runtime(seed=0, on_rejection="stop") as runtime:
        runtime.step()
        tree = runtime.optimizer.observation.tree
        position = next(
            str(candidate) for candidate in tree if isinstance(tree[candidate], Kriging)
        )
        runtime.request(
            ReplaceComponent(
                position, Kriging(length_scale=(1.0, 2.0, 3.0), nugget=0.01)
            )
        )
        with pytest.raises(ConfigurationError, match="length_scale"):
            runtime.step()


def _rvea_optimizer(problem: Problem, reference_points: np.ndarray) -> Optimizer:
    algorithm = GA(
        crossover=SBX(prob=0.9, eta=10.0),
        mutation=Polynomial(prob_var=0.5, eta=10.0),
        parent_selection=Random(),
        survivor_selection=RVEA(reference_points),
        population_size=4,
    )
    return Optimizer(
        problem,
        strategy=Direct(algorithm=algorithm),
        initializer=LHS(4, 4),
        termination=max_fe(16),
    )


def test_rvea_refuses_reference_dimension_mismatch_before_evaluation() -> None:
    optimizer = _rvea_optimizer(_multi_objective_problem(), np.eye(3))
    with pytest.raises(ConfigurationError, match="reference_points"):
        optimizer.create_runtime(seed=0)


def test_rvea_refuses_reference_dimension_mismatch_replacement_live(
    checked_runtime,
) -> None:
    from saealib.execution.commit import ReplaceComponent

    optimizer = _rvea_optimizer(_multi_objective_problem(), np.eye(2))
    with optimizer.create_runtime(seed=0, on_rejection="stop") as runtime:
        runtime.step()
        tree = runtime.optimizer.observation.tree
        position = next(
            str(candidate) for candidate in tree if isinstance(tree[candidate], RVEA)
        )
        runtime.request(ReplaceComponent(position, RVEA(np.eye(3))))
        with pytest.raises(ConfigurationError, match="reference_points"):
            runtime.step()


def _ga_with_roulette(problem: Problem) -> Optimizer:
    algorithm = GA(
        crossover=SBX(prob=0.9, eta=10.0),
        mutation=Polynomial(prob_var=0.5, eta=10.0),
        parent_selection=Roulette(),
        survivor_selection=Truncation(),
        population_size=6,
    )
    return Optimizer(
        problem,
        strategy=Direct(algorithm=algorithm),
        initializer=LHS(6, 6),
        termination=max_fe(12),
    )


def test_roulette_refuses_multi_objective_problem_before_evaluation() -> None:
    with pytest.raises(ConfigurationError, match="single-objective"):
        _ga_with_roulette(_multi_objective_problem()).create_runtime(seed=0)


def test_roulette_refuses_constrained_problem_before_evaluation() -> None:
    with pytest.raises(ConfigurationError, match="unconstrained"):
        _ga_with_roulette(_constrained_problem()).create_runtime(seed=0)
