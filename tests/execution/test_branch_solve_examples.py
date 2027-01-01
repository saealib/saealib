"""User-style examples: acquisition maximization and trust-region branches."""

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
    max_fe,
    max_gen,
)
from saealib.acquisition import MeanPrediction
from saealib.execution.driving import (
    Optimizer,
    Proposal,
    StepStatus,
)
from saealib.population import Population
from saealib.strategy import OptimizationStrategy
from saealib.strategy.direct import DirectStrategy
from saealib.surrogate import RBFSurrogate
from saealib.surrogate.manager import GlobalSurrogateManager
from saealib.surrogate.rbf_kernel import GaussianKernel


def _problem(dim: int = 2) -> Problem:
    def objective(x: Any) -> np.ndarray:
        values = np.asarray(x, dtype=float)
        return np.array([float(np.sum((values - 0.25) ** 2))])

    return Problem(
        func=objective,
        dim=dim,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0] * dim,
        ub=[5.0] * dim,
    )


def _inner(
    *,
    n_offspring: int = 2,
    generations: int = 2,
) -> Optimizer:
    algorithm = GA(
        CrossoverBLXAlpha(prob=1.0, alpha=0.4),
        MutationUniform(prob_var=0.5),
        SequentialSelection(),
        TruncationSelection(),
    )
    return Optimizer(
        strategy=DirectStrategy(n_offspring=n_offspring, algorithm=algorithm),
        initializer=RandomInitializer(n_offspring, n_offspring),
        termination=max_gen(generations),
    )


class _AcquisitionMaximizer(OptimizationStrategy):
    requires_surrogate = True

    def __init__(
        self,
        surrogate_manager: Any,
        acquisition: Any,
        evaluation_planner: Any,
        inner: Optimizer,
        *,
        compare_common: Any = "pair",
    ) -> None:
        self.surrogate_manager = surrogate_manager
        self.acquisition = acquisition
        self.evaluation_planner = evaluation_planner
        self.inner = inner
        self.other = _inner()
        self.compare_common = compare_common
        self.compared: list[tuple[Any, Any]] = []

    def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
        self.surrogate_manager.fit(
            archive,
            population=population,
            comparator=comparator,
        )
        prepared = self.acquisition.prepare(archive)

        def score(x: Any) -> np.ndarray:
            batch = np.atleast_2d(x)
            prediction = self.surrogate_manager.predict(
                batch,
                archive,
                refit=False,
                population=population,
                comparator=comparator,
            )
            return self.acquisition.evaluate(
                batch,
                prediction,
                archive,
                prepared=prepared,
            ).scores

        problem = Problem(
            func=score,
            dim=self.problem.dim,
            n_obj=1,
            direction=np.array([1.0]),
            space=self.problem.space,
        )
        result = self.solve(
            self.inner,
            key="acquisition",
            problem=problem,
            evaluator=SerialEvaluator(),
        )
        if self.progress.step == 1:
            left = self.branch(
                self.inner,
                key="left",
                common=self.compare_common,
                problem=problem,
                evaluator=SerialEvaluator(),
            )
            right = self.branch(
                self.other,
                key="right",
                common=self.compare_common,
                problem=problem,
                evaluator=SerialEvaluator(),
            )
            while left.step_once() is not StepStatus.FINISHED:
                pass
            while right.step_once() is not StepStatus.FINISHED:
                pass
            left_obs, right_obs = left.observation, right.observation
            self.compared.append(
                (
                    left_obs.archive.get_array("x")[: len(left_obs.archive)],
                    right_obs.archive.get_array("x")[: len(right_obs.archive)],
                )
            )
        scores = result.archive.get_array("f")[: len(result.archive), 0]
        best = int(np.argmax(scores))
        candidates = population.empty_like()
        candidates.extend({"x": result.archive.get_array("x")[[best]]})
        plan = self.evaluation_planner.plan(candidates, None)
        return Proposal(candidates=candidates, plan=plan)

    def apply_results(
        self, results, population, archive, *, comparator=None
    ) -> Population:
        pass
        return population

    reads = ("progress.step", "progress.fe", "progress.gen", "progress.decision_count")


def test_bayesian_optimization_maximizes_acquisition_and_compares_with_common() -> None:
    manager = GlobalSurrogateManager(RBFSurrogate(GaussianKernel()))
    strategy = _AcquisitionMaximizer(manager, MeanPrediction(), EvaluateAll(), _inner())
    root = Optimizer(
        strategy=strategy, initializer=RandomInitializer(4, 4), termination=max_fe(8)
    )
    evaluator = SerialEvaluator()
    runtime = _runtime_configured(root, _problem(), evaluator, seed=3)
    try:
        while runtime.step() is not StepStatus.FINISHED:
            pass
        observation = runtime.optimization.observation
        assert observation.finish_reason == "termination"
        assert observation.fe == 8
        assert len(observation.archive) == 8
        assert runtime.ledger.charged == 8
        assert strategy.compared
        left, right = strategy.compared[0]
        np.testing.assert_array_equal(left, right)
        assert all(np.all(np.isfinite(left)) for left in (left, right))
    finally:
        runtime.close()


class _TrustRegionSearch(OptimizationStrategy):
    requires_surrogate = True

    def __init__(self, inner: Optimizer) -> None:
        self.inner = inner
        self.evaluation_planner = EvaluateAll()
        self.inner_bounds: list[tuple[np.ndarray, np.ndarray]] = []
        self.inner_archives: list[np.ndarray] = []

    @staticmethod
    def inner_objective(x: Any) -> np.ndarray:
        values = np.asarray(x, dtype=float)
        return np.array([float(np.sum((values - 0.25) ** 2))])

    def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
        if len(archive):
            x = archive.get_array("x")[: len(archive)]
            f = archive.get_array("f")[: len(archive), 0]
            center = np.asarray(x[int(np.argmin(f))], dtype=float)
        else:
            center = np.zeros(self.problem.dim)
        radius = 2.0 / (1 + self.progress.step)
        lb = center - radius
        ub = center + radius
        problem = Problem(
            func=self.inner_objective,
            dim=self.problem.dim,
            n_obj=1,
            direction=self.problem.direction,
            lb=lb,
            ub=ub,
        )
        result = self.solve(
            self.inner,
            key=f"trust-{self.progress.step}",
            problem=problem,
            evaluator=SerialEvaluator(),
        )
        xs = np.asarray(
            result.archive.get_array("x")[: len(result.archive)], dtype=float
        )
        assert np.all(xs >= lb - 1e-9) and np.all(xs <= ub + 1e-9)
        self.inner_bounds.append((lb, ub))
        self.inner_archives.append(xs)
        scores = result.archive.get_array("f")[: len(result.archive), 0]
        best = int(np.argmin(scores))
        candidates = population.empty_like()
        candidates.extend({"x": xs[[best]]})
        plan = self.evaluation_planner.plan(candidates, None)
        return Proposal(candidates=candidates, plan=plan)

    def apply_results(
        self, results, population, archive, *, comparator=None
    ) -> Population:
        pass
        return population

    reads = ("progress.step", "progress.fe", "progress.gen", "progress.decision_count")


def test_trust_region_branch_has_narrower_bounds_each_step() -> None:
    strategy = _TrustRegionSearch(_inner(n_offspring=2, generations=1))
    root = Optimizer(
        strategy=strategy, initializer=RandomInitializer(4, 4), termination=max_gen(2)
    )
    runtime = _runtime_configured(root, _problem(), SerialEvaluator(), seed=5)
    try:
        while runtime.step() is not StepStatus.FINISHED:
            pass
        assert len(strategy.inner_bounds) == 2
        widths = [np.max(ub - lb) for lb, ub in strategy.inner_bounds]
        assert widths[0] > widths[1]
        for (lb, ub), xs in zip(
            strategy.inner_bounds, strategy.inner_archives, strict=True
        ):
            assert np.all(xs >= lb - 1e-9) and np.all(xs <= ub + 1e-9)
        assert runtime.optimization.observation.fe < 100
    finally:
        runtime.close()


class _MemeticSurrogate(OptimizationStrategy):
    requires_surrogate = True

    def __init__(
        self,
        surrogate_manager: Any,
        acquisition: Any,
        evaluation_planner: Any,
        inner: Optimizer,
    ) -> None:
        self.surrogate_manager = surrogate_manager
        self.acquisition = acquisition
        self.evaluation_planner = evaluation_planner
        self.inner = inner
        self.fitted_ids: list[set[int]] = []
        self.taken_ids: list[int] = []
        self.archive_ids_after_take: set[int] = set()

    def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
        self.surrogate_manager.fit(
            archive,
            population=population,
            comparator=comparator,
        )
        self.fitted_ids.append(
            set(
                np.asarray(
                    archive.get_array("id")[: len(archive)], dtype=np.int64
                ).tolist()
            )
        )
        if self.progress.step == 1:
            result = self.solve(self.inner, key="local")
            self.taken_ids = np.asarray(
                result.archive.get_array("id")[: len(result.archive)], dtype=np.int64
            ).tolist()
            self.take(result)
            self.archive_ids_after_take = set(
                np.asarray(
                    archive.get_array("id")[: len(archive)], dtype=np.int64
                ).tolist()
            )
        count = len(archive)
        if count:
            xs = np.asarray(archive.get_array("x")[:count], dtype=float)
            fs = np.asarray(archive.get_array("f")[:count, 0], dtype=float)
            best = int(np.argmin(fs))
            candidates = population.empty_like()
            candidates.extend({"x": xs[[best]]})
            plan = self.evaluation_planner.plan(candidates, None)
            return Proposal(candidates=candidates, plan=plan)
        return Proposal(candidates=population.empty_like())

    def apply_results(
        self, results, population, archive, *, comparator=None
    ) -> Population:
        pass
        return population

    reads = ("progress.step", "progress.fe", "progress.gen", "progress.decision_count")


def test_surrogate_strategy_takes_local_search_rows_for_next_fit() -> None:
    manager = GlobalSurrogateManager(RBFSurrogate(GaussianKernel()))
    strategy = _MemeticSurrogate(
        manager,
        MeanPrediction(),
        EvaluateAll(),
        _inner(n_offspring=2, generations=1),
    )
    root = Optimizer(
        strategy=strategy,
        initializer=RandomInitializer(2, 2),
        termination=max_gen(2),
    )
    runtime = _runtime_configured(root, _problem(), SerialEvaluator(), seed=6)
    try:
        while runtime.step() is not StepStatus.FINISHED:
            pass
        assert len(strategy.fitted_ids) >= 2
        assert strategy.taken_ids
        assert set(strategy.taken_ids) <= strategy.archive_ids_after_take
        assert set(strategy.taken_ids) <= strategy.fitted_ids[1]
        assert len(strategy.fitted_ids[1]) > len(strategy.fitted_ids[0])
        observation = runtime.optimization.observation
        assert set(strategy.taken_ids) <= set(
            np.asarray(
                observation.archive.get_array("id")[: len(observation.archive)],
                dtype=np.int64,
            ).tolist()
        )
    finally:
        runtime.close()


class _DerivedTrustRegion(OptimizationStrategy):
    requires_surrogate = True

    def __init__(self, inner: Optimizer, region_budget: int = 2) -> None:
        self.inner = inner
        self.region_budget = region_budget
        self.evaluation_planner = EvaluateAll()
        self.regions: list[tuple[np.ndarray, np.ndarray, int]] = []
        self.results: list[Any] = []

    def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
        if len(archive):
            xs = np.asarray(archive.get_array("x")[: len(archive)], dtype=float)
            fs = np.asarray(archive.get_array("f")[: len(archive), 0], dtype=float)
            center = np.asarray(xs[int(np.argmin(fs))], dtype=float)
        else:
            center = np.zeros(self.problem.dim)
        radius = 2.0 / (1 + self.progress.step)
        lb = center - radius
        ub = center + radius
        region = self.problem.derive(lb=lb, ub=ub, hard_max_fe=self.region_budget)
        result = self.solve(
            self.inner, key=f"region-{self.progress.step}", problem=region
        )
        self.regions.append((lb, ub, self.region_budget))
        self.results.append(result)
        self.take(result)
        xs = np.asarray(
            result.archive.get_array("x")[: len(result.archive)], dtype=float
        )
        assert np.all(xs >= lb - 1e-9) and np.all(xs <= ub + 1e-9)
        count = len(archive)
        best_x = np.asarray(archive.get_array("x")[:count], dtype=float)
        best_f = np.asarray(archive.get_array("f")[:count, 0], dtype=float)
        best = int(np.argmin(best_f))
        candidates = population.empty_like()
        candidates.extend({"x": best_x[[best]]})
        plan = self.evaluation_planner.plan(candidates, None)
        return Proposal(candidates=candidates, plan=plan)

    def apply_results(
        self, results, population, archive, *, comparator=None
    ) -> Population:
        pass
        return population

    reads = ("progress.step", "progress.fe", "progress.gen", "progress.decision_count")


def test_trust_region_derives_run_problem_with_budget_per_region() -> None:
    strategy = _DerivedTrustRegion(
        _inner(n_offspring=2, generations=1), region_budget=2
    )
    root = Optimizer(
        strategy=strategy, initializer=RandomInitializer(2, 2), termination=max_gen(2)
    )
    runtime = _runtime_configured(root, _problem(), SerialEvaluator(), seed=7)
    try:
        while runtime.step() is not StepStatus.FINISHED:
            pass
        assert len(strategy.regions) == 2
        for result, (lb, ub, budget) in zip(
            strategy.results, strategy.regions, strict=True
        ):
            assert result.fe <= budget
            assert result.finish_reason == "hard_max_fe"
            xs = np.asarray(
                result.archive.get_array("x")[: len(result.archive)], dtype=float
            )
            assert np.all(xs >= lb - 1e-9) and np.all(xs <= ub + 1e-9)
        widths = [np.max(ub - lb) for lb, ub, _ in strategy.regions]
        assert widths[0] > widths[1]
        assert runtime.ledger.charged >= 2 + 2 * len(strategy.regions)
    finally:
        runtime.close()
