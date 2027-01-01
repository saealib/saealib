"""Examples: one optimization for each part, weight, or task of a problem."""

from __future__ import annotations

from typing import Any

import numpy as np
from _evaluator_limits import _runtime_configured

from saealib import (
    GA,
    CrossoverBLXAlpha,
    EvaluateAll,
    MutationUniform,
    Problem,
    RandomInitializer,
    SequentialSelection,
    SerialEvaluator,
    TruncationSelection,
    max_gen,
)
from saealib.decomposition import TchebycheffDecomposition
from saealib.execution.driving import (
    Optimizer,
    Proposal,
    StepStatus,
)
from saealib.population import Population
from saealib.strategy import (
    DirectStrategy,
    OptimizationStrategy,
)
from saealib.surrogate import RBFSurrogate
from saealib.surrogate.manager import GlobalSurrogateManager
from saealib.surrogate.rbf_kernel import GaussianKernel


def _search(size: int, generations: int, problem: Problem | None = None) -> Optimizer:
    algorithm = GA(
        CrossoverBLXAlpha(prob=0.9, alpha=0.4),
        MutationUniform(prob_var=0.3),
        SequentialSelection(),
        TruncationSelection(),
    )
    return Optimizer(
        strategy=DirectStrategy(algorithm=algorithm),
        initializer=RandomInitializer(size, size),
        termination=max_gen(generations),
        problem=problem,
    )


class _VariableGroup(Problem):
    """Some variables of a problem, the others held at a fixed point."""

    def __init__(self, whole: Problem, group: np.ndarray, point: np.ndarray) -> None:
        def part(x: Any) -> Any:
            full = point.copy()
            full[group] = x
            return whole.func(full)

        super().__init__(
            part,
            len(group),
            1,
            whole.direction,
            lb=whole.lb[group],
            ub=whole.ub[group],
            source=whole,
        )


class _CooperativeSearch(OptimizationStrategy):
    """Improve one group of variables after the other around the best point."""

    requires_surrogate = False

    def __init__(
        self, whole: Problem, groups: list[np.ndarray], search: Optimizer
    ) -> None:
        self.whole = whole
        self.groups = groups
        self.search = search
        self.evaluation_planner = EvaluateAll()

    def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
        point = population.get_array("x")[0].copy()
        value = population.get_array("f")[0, 0]
        for index, group in enumerate(self.groups):
            result = self.solve(
                self.search,
                key=index,
                problem=_VariableGroup(self.whole, group, point),
            )
            best = result.population
            if best.get_array("f")[0, 0] < value:
                value = best.get_array("f")[0, 0]
                point[group] = best.get_array("x")[0]
        candidates = population.empty_like()
        candidates.extend({"x": point[None]})
        return Proposal(
            candidates=candidates,
            plan=self.evaluation_planner.plan(candidates, None),
        )

    def apply_results(
        self, results, population, archive, *, comparator=None
    ) -> Population:
        rows = results.candidates
        if rows.get_array("f")[0, 0] <= population.get_array("f")[0, 0]:
            population.clear()
            population.extend({name: rows.get_array(name) for name in ("x", "f")})
        return population


def test_cooperative_search_counts_every_call_of_the_whole_problem() -> None:
    calls: list[np.ndarray] = []

    def objective(x: Any) -> np.ndarray:
        calls.append(np.array(x))
        return np.array([float(np.sum((np.asarray(x) - 0.25) ** 2))])

    problem = Problem(objective, 4, 1, np.array([-1.0]), lb=[-5.0] * 4, ub=[5.0] * 4)
    strategy = _CooperativeSearch(
        problem, [np.array([0, 2]), np.array([1, 3])], _search(6, 4)
    )
    root = Optimizer(
        strategy=strategy, initializer=RandomInitializer(1, 1), termination=max_gen(5)
    )
    runtime = _runtime_configured(root, problem, SerialEvaluator(), seed=3)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        first = float(runtime.optimization.observation.population.get_array("f")[0, 0])
        while runtime.step() is not StepStatus.FINISHED:
            pass
        observation = runtime.optimization.observation
        assert observation.fe == len(calls)
        assert len(calls) == 1 + 5 * (2 * 6 * 5 + 1)
        assert len(observation.archive) <= 6
        assert float(observation.population.get_array("f")[0, 0]) < first / 100
    finally:
        runtime.close()


class _WeightedPrediction(Problem):
    """Predicted objectives reduced to one value by a weight vector."""

    def __init__(self, whole: Problem, predict: Any, weight: Any, ideal: Any) -> None:
        super().__init__(
            lambda x: self._values(np.atleast_2d(x)),
            whole.dim,
            1,
            np.array([-1.0]),
            space=whole.space,
        )
        self._predict, self._weight, self._ideal = predict, weight, ideal

    def _values(self, x: np.ndarray) -> np.ndarray:
        return TchebycheffDecomposition().aggregate(
            self._predict(x), self._weight, self._ideal
        )


class _SearchPerWeight(OptimizationStrategy):
    """Evaluate the point each weight vector prefers on a model of the objectives."""

    requires_surrogate = True

    def __init__(
        self, weights: np.ndarray, ideal: np.ndarray, search: Optimizer
    ) -> None:
        self.weights = weights
        self.ideal = ideal
        self.search = search
        self.surrogate_manager = GlobalSurrogateManager(RBFSurrogate(GaussianKernel()))
        self.evaluation_planner = EvaluateAll()

    def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
        self.surrogate_manager.fit(
            archive, population=population, comparator=comparator
        )

        def predict(x: np.ndarray) -> np.ndarray:
            return self.surrogate_manager.predict(
                x,
                archive,
                refit=False,
                population=population,
                comparator=comparator,
            ).value

        points = [
            self.solve(
                self.search,
                key=index,
                problem=_WeightedPrediction(self.problem, predict, weight, self.ideal),
                evaluator=SerialEvaluator(),
            ).population.get_array("x")[0]
            for index, weight in enumerate(self.weights)
        ]
        candidates = population.empty_like()
        candidates.extend({"x": np.array(points)})
        return Proposal(
            candidates=candidates,
            plan=self.evaluation_planner.plan(candidates, None),
        )

    def apply_results(
        self, results, population, archive, *, comparator=None
    ) -> Population:
        pass
        return population


def test_one_search_for_each_weight_spreads_points_along_the_front() -> None:
    def objective(x: Any) -> np.ndarray:
        return np.array([float(np.sum(x**2)), float(np.sum((x - 1.0) ** 2))])

    problem = Problem(
        objective, 2, 2, np.array([-1.0, -1.0]), lb=[-2.0] * 2, ub=[2.0] * 2
    )
    weights = np.array([[0.9, 0.1], [0.5, 0.5], [0.1, 0.9]])
    root = Optimizer(
        strategy=_SearchPerWeight(weights, np.zeros(2), _search(12, 6)),
        initializer=RandomInitializer(12, 12),
        termination=max_gen(4),
    )
    runtime = _runtime_configured(root, problem, SerialEvaluator(), seed=5)
    try:
        while runtime.step() is not StepStatus.FINISHED:
            pass
        observation = runtime.optimization.observation
        assert observation.fe == 12 + 4 * 3
        ids = observation.archive.get_array("id")
        last = np.argsort(ids)[-3:]
        points = observation.archive.get_array("x")[last]
        np.testing.assert_allclose(points.mean(axis=1), [0.25, 0.5, 0.75], atol=0.1)
    finally:
        runtime.close()


class _TransferBetweenTasks(Optimizer):
    """Advance two related problems and hand each the best point of the other."""

    _required_children = ()

    def __init__(self, first: Optimizer, second: Optimizer, exchange: bool) -> None:
        super().__init__(strategy=None, initializer=None, termination=None)
        self.first = first
        self.second = second
        self.exchange = exchange

    def initialize(self, population, archive, pareto_archive, *, limit):
        return Proposal(candidates=population.empty_like())

    def propose(self, population, archive, pareto_archive, *, limit):
        tasks = (self.first, self.second)
        for task in tasks:
            task.step_once()
        if self.exchange:
            for giver, taker in (tasks, tasks[::-1]):
                if taker.observation.finish_reason is None:
                    best = giver.observation.population.get_array("x")[0]
                    taker.receive(best, target="population")
        return Proposal(candidates=population.empty_like())

    def apply_results(self, results, population, archive, pareto_archive):
        pass
        return population

    def should_stop(self, observation: Any) -> bool:
        return all(
            task.observation.finish_reason is not None
            for task in (self.first, self.second)
        )


def _shifted_task(shift: float, calls: list[np.ndarray]) -> Problem:
    def objective(x: Any) -> np.ndarray:
        calls.append(np.array(x))
        return np.array([float(np.sum((x - shift) ** 2))])

    return Problem(objective, 3, 1, np.array([-1.0]), lb=[-5.0] * 3, ub=[5.0] * 3)


def test_two_tasks_exchange_points_and_each_evaluates_them_itself() -> None:
    fe = {}
    for exchange in (False, True):
        calls: tuple[list[np.ndarray], list[np.ndarray]] = ([], [])
        tasks = [
            _search(6, 5, _shifted_task(shift, seen))
            for shift, seen in zip((1.0, 1.2), calls, strict=True)
        ]
        root = _TransferBetweenTasks(tasks[0], tasks[1], exchange)
        own = Problem(lambda x: np.zeros(1), 1, 1, np.array([-1.0]), lb=[0.0], ub=[1.0])
        runtime = _runtime_configured(root, own, SerialEvaluator(), seed=7)
        try:
            runtime.run()
            fe[exchange] = [task.observation.fe for task in tasks]
            assert fe[exchange] == [len(seen) for seen in calls]
            sizes = [len(task.observation.population) for task in tasks]
        finally:
            runtime.close()
    assert fe[False] == [36, 36]
    # A received row stays, so each generation also breeds one more offspring.
    assert sizes == [11, 11]
    assert fe[True] == [36 + 5 + (1 + 2 + 3 + 4 + 5)] * 2
