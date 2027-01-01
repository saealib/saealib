"""Infinite objective values as evaluated values on the driven runtime."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from _support.collection_helpers import evaluated_rows_request
from _support.component_fixtures import FixedRows
from _support.state_checks import mark_predicted_rows
from _support.strategy_builders import baseline_ga, preselection_strategy

from saealib import (
    GA,
    DirectStrategy,
    IndividualBasedStrategy,
    InequalityConstraint,
    MeanPrediction,
    Optimizer,
    Problem,
    ReplaceComponent,
    max_fe,
    max_gen,
)
from saealib.execution.driving import Proposal, StepStatus
from saealib.execution.transition import EvaluateRequest, Transition
from saealib.feedback import ComparatorWorstFallback
from saealib.initializer import Initializer
from saealib.population import Population
from saealib.surrogate import RBFSurrogate
from saealib.surrogate.manager import GlobalSurrogateManager
from saealib.surrogate.rbf_kernel import GaussianKernel
from saealib.surrogate.training_set import TopKBipartitionSet


def _best_side_infinity_problem() -> Problem:
    return Problem(
        lambda x: np.array([-np.inf]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0, 0.0],
        ub=[1.0, 1.0],
    )


def test_best_side_infinity_warns_once_and_stays_in_archive_and_result(
    checked_runtime,
) -> None:
    problem = _best_side_infinity_problem()
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(algorithm=baseline_ga(problem)),
        initializer=FixedRows([[0.1, 0.1], [0.8, 0.2], [0.2, 0.8], [0.9, 0.9]]),
        termination=max_gen(2),
    )
    with (
        pytest.warns(RuntimeWarning, match="infinite on its best side") as caught,
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        state = runtime.run()
        result = runtime.result()
        archive_values = np.asarray(state.archive.get_array("f"), dtype=float)
    warnings = [w for w in caught if "infinite on its best side" in str(w.message)]
    assert len(warnings) == 1
    message = str(warnings[0].message)
    assert (
        "ranks best and becomes the answer when it satisfies the constraints" in message
    )
    assert "error in the objective function" in message
    assert np.isneginf(result.f).all()
    assert np.isneginf(archive_values).all()
    assert result.fe == state.fe
    assert len(state.archive) > 0


def test_rows_excluded_from_learning_warn_once_with_count_and_advice(
    checked_runtime,
) -> None:
    def objective(x: np.ndarray) -> np.ndarray:
        if x[0] < 0.5 and x[1] < 0.5:
            return np.array([np.inf])
        return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

    problem = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0, 0.0],
        ub=[1.0, 1.0],
    )
    strategy = preselection_strategy(
        problem,
        n_candidates=4,
        n_select=2,
        manager=GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
    )
    optimizer = Optimizer(
        problem,
        strategy=strategy,
        initializer=FixedRows([[0.1, 0.1], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]),
        termination=max_gen(3),
    )
    with (
        pytest.warns(RuntimeWarning, match="left out of surrogate learning") as caught,
        checked_runtime(optimizer, seed=11) as runtime,
    ):
        runtime.run()
        result = runtime.result()
    warnings = [w for w in caught if "left out of surrogate learning" in str(w.message)]
    assert len(warnings) == 1
    message = str(warnings[0].message)
    assert "1 rows were left out" in message
    assert "raise an exception" in message
    assert "return NaN" in message
    assert 'on_failure="skip"' in message
    assert result.fe > 0


def test_ib_worst_fallback_tells_every_row_when_population_holds_infinity(
    checked_runtime,
) -> None:
    class NeedsAll(GA):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.told: list[int] = []

        def tell(self, population, offspring, feedback, *, comparator):
            self.told.append(len(offspring))
            if len(offspring) != 10:
                raise ValueError(f"needs 10 rows, got {len(offspring)}")
            population = super().tell(
                population, offspring, feedback, comparator=comparator
            )
            return population

    def objective(x: np.ndarray) -> np.ndarray:
        if x[0] < 0.1 and x[1] < 0.1:
            return np.array([np.inf])
        return np.array([float(np.sum((np.asarray(x) - 0.5) ** 2))])

    problem = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0, 0.0],
        ub=[1.0, 1.0],
    )
    rows = [[0.05, 0.05], *[[0.2 + i * 0.07, 0.5] for i in range(9)]]
    strategy = IndividualBasedStrategy(
        0.3,
        algorithm=baseline_ga(problem, cls=NeedsAll),
        surrogate_manager=GlobalSurrogateManager(
            RBFSurrogate(GaussianKernel()), TopKBipartitionSet()
        ),
        acquisition=MeanPrediction(),
        feedback_builder=ComparatorWorstFallback(),
    )
    optimizer = Optimizer(
        problem,
        strategy=strategy,
        initializer=FixedRows(rows),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=3) as runtime:
        runtime.run()
        algorithm = runtime.optimizer.strategy.algorithm
    assert algorithm.told
    assert set(algorithm.told) == {10}


@pytest.mark.parametrize(("value", "expected"), [(np.inf, 1), (-np.inf, 0)])
def test_best_side_warning_follows_the_maximized_direction(
    value: float, expected: int, checked_runtime
) -> None:
    problem = Problem(
        lambda x: np.array([value]),
        dim=1,
        n_obj=1,
        direction=np.array([1.0]),
        lb=[0.0],
        ub=[1.0],
    )
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(algorithm=baseline_ga(problem)),
        initializer=FixedRows([[0.2], [0.8]]),
        termination=max_gen(0),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with checked_runtime(optimizer, seed=0) as runtime:
            runtime.run()
            result = runtime.result()
    best_side = [
        warning
        for warning in caught
        if "infinite on its best side" in str(warning.message)
    ]
    assert len(best_side) == expected
    assert result.f[0] == value


class _RunAuxiliary(DirectStrategy):
    def __init__(self, algorithm, template, auxiliary) -> None:
        super().__init__(2, algorithm=algorithm)
        self.template = template
        self.auxiliary = auxiliary

    def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
        self.solve(self.template, key=0, problem=self.auxiliary)
        return super().propose(
            population,
            archive,
            limit=limit,
            comparator=comparator,
        )


def _auxiliary_setup():
    auxiliary = Problem(
        lambda x: np.array([-np.inf]),
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0],
        ub=[1.0],
    )
    template = Optimizer(
        strategy=DirectStrategy(2, algorithm=baseline_ga(auxiliary)),
        initializer=FixedRows([[0.1], [0.2]]),
        termination=max_gen(1),
    )
    return auxiliary, template


def test_auxiliary_best_side_infinity_does_not_use_the_outer_warning(
    checked_runtime,
) -> None:
    outer = Problem(
        lambda x: np.array([float(x[0])]),
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0],
        ub=[1.0],
    )
    auxiliary, template = _auxiliary_setup()
    optimizer = Optimizer(
        outer,
        strategy=_RunAuxiliary(baseline_ga(outer), template, auxiliary),
        initializer=FixedRows([[0.1], [0.2], [0.3]]),
        termination=max_fe(9),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with checked_runtime(optimizer, seed=0) as runtime:
            runtime.run()
            result = runtime.result()
    best_side = [
        warning
        for warning in caught
        if "infinite on its best side" in str(warning.message)
    ]
    assert best_side == []
    assert np.isfinite(result.f).all()


def test_outer_best_side_infinity_still_warns_after_an_auxiliary_solve(
    checked_runtime,
) -> None:
    calls = [0]

    def objective(x: np.ndarray) -> np.ndarray:
        calls[0] += 1
        return np.array([-np.inf if calls[0] > 5 else float(x[0])])

    outer = Problem(
        objective,
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0],
        ub=[1.0],
    )
    auxiliary, template = _auxiliary_setup()
    optimizer = Optimizer(
        outer,
        strategy=_RunAuxiliary(baseline_ga(outer), template, auxiliary),
        initializer=FixedRows([[0.1], [0.2], [0.3]]),
        termination=max_fe(9),
    )
    timeline: list[tuple[int, int]] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with checked_runtime(optimizer, seed=0) as runtime:
            while True:
                status = runtime.step()
                count = sum(
                    "infinite on its best side" in str(warning.message)
                    for warning in caught
                )
                timeline.append((calls[0], count))
                if status is StepStatus.FINISHED:
                    break
            result = runtime.result()
    best_side = [
        warning
        for warning in caught
        if "infinite on its best side" in str(warning.message)
    ]
    assert len(best_side) == 1
    assert all(count == 0 for called, count in timeline if called <= 5)
    assert any(count == 1 for called, count in timeline if called > 5)
    assert np.isneginf(result.f).all()


def test_infeasible_infinity_warns_with_the_constraint_phrase(checked_runtime) -> None:
    problem = Problem(
        lambda x: np.array([-np.inf if x[0] > 0.5 else float(x[0])]),
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0],
        ub=[1.0],
        constraints=[InequalityConstraint(lambda x: float(x[0] - 0.5))],
    )
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(algorithm=baseline_ga(problem)),
        initializer=FixedRows([[0.2], [0.8], [0.9]]),
        termination=max_gen(0),
    )
    with (
        pytest.warns(RuntimeWarning, match="infinite on its best side") as caught,
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.run()
        result = runtime.result()
    assert "ranks best and becomes the answer when it satisfies the constraints" in str(
        caught[0].message
    )
    assert result.f[0] == pytest.approx(0.2)


def test_archive_rows_written_by_an_initializer_warn_best_side(checked_runtime) -> None:
    class ArchiveWriter(Initializer):
        def initial_candidates(self, population, archive, *, limit):
            del limit
            archive._extend_internal(
                {
                    "x": np.array([[0.1], [0.2], [0.3]]),
                    "f": np.array([[1.0], [-np.inf], [2.0]]),
                    "g": np.zeros((3, 0)),
                    "cv": np.zeros(3),
                    "id": np.array([100, 101, 102], dtype=np.int64),
                },
                preserve_ids=True,
            )
            candidates = population.empty_like(capacity=3)
            candidates.extend({"x": np.array([[0.6], [0.7], [0.8]])})
            return candidates

    problem = Problem(
        lambda x: np.array([float(x[0])]),
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0],
        ub=[1.0],
    )
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(algorithm=baseline_ga(problem)),
        initializer=ArchiveWriter(),
        termination=max_gen(0),
    )
    with (
        pytest.warns(RuntimeWarning, match="infinite on its best side") as caught,
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.run()
        result = runtime.result()
    best_side = [
        warning
        for warning in caught
        if "infinite on its best side" in str(warning.message)
    ]
    assert len(best_side) == 1
    assert np.isneginf(result.f).all()


def test_stored_initial_candidates_warn_best_side(checked_runtime) -> None:
    class StoredCandidates(Initializer):
        def initial_candidates(self, population, archive, *, limit):
            del archive, limit
            candidates = population.empty_like(capacity=3)
            candidates.extend(
                {
                    "x": np.array([[0.1], [0.2], [0.3]]),
                    "f": np.array([[1.0], [-np.inf], [2.0]]),
                    "g": np.zeros((3, 0)),
                    "cv": np.zeros(3),
                }
            )
            return candidates

    problem = Problem(
        lambda x: np.array([float(x[0])]),
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0],
        ub=[1.0],
    )
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(algorithm=baseline_ga(problem)),
        initializer=StoredCandidates(),
        termination=max_gen(0),
    )
    with (
        pytest.warns(RuntimeWarning, match="infinite on its best side") as caught,
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.run()
        result = runtime.result()
    best_side = [
        warning
        for warning in caught
        if "infinite on its best side" in str(warning.message)
    ]
    assert len(best_side) == 1
    assert np.isneginf(result.f).all()


def test_take_rows_warn_best_side(checked_runtime) -> None:
    calls = [0]

    def objective(x: np.ndarray) -> np.ndarray:
        calls[0] += 1
        return np.array([-np.inf if calls[0] > 3 else float(x[0])])

    problem = Problem(
        objective,
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0],
        ub=[1.0],
    )
    template = Optimizer(
        strategy=DirectStrategy(2, algorithm=baseline_ga(problem)),
        initializer=FixedRows([[0.1], [0.2], [0.3]]),
        termination=max_gen(0),
    )

    holder: dict[str, Any] = {"runtime": None}

    class Taker(DirectStrategy):
        def __init__(self, algorithm, template) -> None:
            super().__init__(2, algorithm=algorithm)
            self.template = template

        def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
            result = self.solve(self.template, key=0)
            runtime = holder["runtime"]
            assert runtime is not None
            runtime._runtime.optimization._run._infinite_best_side_warned = False
            self.take(result)
            return Proposal(candidates=population.empty_like(capacity=0), generations=1)

        def apply_results(
            self, results, population, archive, *, comparator=None
        ) -> Population:
            pass
            return population

    optimizer = Optimizer(
        problem,
        strategy=Taker(baseline_ga(problem), template),
        initializer=FixedRows([[0.1], [0.2], [0.3]]),
        termination=max_fe(6),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with checked_runtime(optimizer, seed=0) as runtime:
            holder["runtime"] = runtime
            runtime.run()
    best_side = [
        warning
        for warning in caught
        if "infinite on its best side" in str(warning.message)
    ]
    assert len(best_side) == 2


def test_appended_evaluated_rows_warn_best_side(checked_runtime) -> None:
    problem = Problem(
        lambda x: np.array([float(np.sum(np.asarray(x) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0, 0.0],
        ub=[1.0, 1.0],
    )
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(1, algorithm=baseline_ga(problem)),
        initializer=FixedRows([[0.2, 0.2], [0.4, 0.4]]),
        termination=max_gen(2),
    )
    with (
        pytest.warns(RuntimeWarning, match="infinite on its best side") as caught,
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        assert runtime.step() is StepStatus.ADVANCED
        runtime.request(evaluated_rows_request(f=-np.inf))
        runtime.step()
    best_side = [
        warning
        for warning in caught
        if "infinite on its best side" in str(warning.message)
    ]
    assert len(best_side) == 1


class _EvaluateAllTransition(Transition):
    def apply(self, tctx):
        population = tctx.observation.population
        ids = np.asarray(population.get_array("id")[: len(population)], dtype=np.int64)
        yield EvaluateRequest(ids)


def test_transition_arrival_warns_best_side(checked_runtime) -> None:
    calls = [0]

    def objective(x: np.ndarray) -> np.ndarray:
        calls[0] += 1
        return np.array([-np.inf if calls[0] in (3, 4) else float(x[0])])

    problem = Problem(
        objective,
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0],
        ub=[1.0],
    )
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(1, algorithm=baseline_ga(problem)),
        initializer=FixedRows([[0.2], [0.8]]),
        termination=max_gen(1),
    )
    with (
        pytest.warns(RuntimeWarning, match="infinite on its best side") as caught,
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        assert runtime.step() is StepStatus.ADVANCED
        published = runtime._runtime.optimization.published
        published.archive.truncate(0)
        published.pareto_archive.truncate(0)
        mark_predicted_rows(runtime._runtime)
        runtime.request(
            ReplaceComponent(
                "strategy.algorithm",
                baseline_ga(problem),
                transition=_EvaluateAllTransition(),
            )
        )
        runtime.step()
    best_side = [
        warning
        for warning in caught
        if "infinite on its best side" in str(warning.message)
    ]
    assert len(best_side) == 1
