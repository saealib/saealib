"""User-defined role overrides execute during real optimizer runs."""

from __future__ import annotations

import numpy as np

from saealib import (
    Optimizer,
    Problem,
    max_fe,
)
from saealib.acquisition import MeanPrediction
from saealib.algorithm import (
    GA,
    PSO,
    GenomeGA,
)
from saealib.crossover import BLXAlpha, Order
from saealib.evaluation_planner import EvaluateAll
from saealib.evaluator import Serial
from saealib.initializer import (
    LHS,
    Genome,
)
from saealib.mutation import Swap, Uniform
from saealib.parent_selection import Sequential
from saealib.space import PermutationSpace
from saealib.strategy import (
    Direct,
    IndividualBased,
)
from saealib.surrogate import RBF
from saealib.surrogate.manager import Global
from saealib.surrogate.rbf_kernel import Gaussian
from saealib.surrogate.training_set import ArchiveObjective
from saealib.survivor_selection import Truncation


def _problem() -> Problem:
    return Problem(
        func=lambda x: np.array([np.sum(np.asarray(x) ** 2)]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )


def _algorithm() -> GA:
    return GA(
        crossover=BLXAlpha(prob=0.7, alpha=0.4),
        mutation=Uniform(prob_var=0.3),
        parent_selection=Sequential(),
        survivor_selection=Truncation(),
    )


class _RecordingPlanner(EvaluateAll):
    calls = 0

    def plan(self, candidates, acquisition):
        type(self).calls += 1
        return super().plan(candidates, acquisition)


class _RecordingGA(GA):
    calls = 0

    def ask(self, population, archive, *, n_offspring, comparator):
        type(self).calls += 1
        return super().ask(
            population, archive, n_offspring=n_offspring, comparator=comparator
        )


class _RecordingGenomeGA(GenomeGA):
    calls = 0

    def ask(self, population, archive, *, n_offspring, comparator):
        type(self).calls += 1
        return super().ask(
            population, archive, n_offspring=n_offspring, comparator=comparator
        )


class _RecordingPSO(PSO):
    calls = 0

    def ask(self, population, archive, *, n_offspring, comparator):
        type(self).calls += 1
        return super().ask(
            population, archive, n_offspring=n_offspring, comparator=comparator
        )


class _RecordingTrainingSet(ArchiveObjective):
    target_kind = "objective"
    calls = 0

    def build(
        self,
        archive,
        population=None,
        candidate_x=None,
        *,
        comparator=None,
        feature_encoder=None,
    ):
        type(self).calls += 1
        return super().build(
            archive,
            population,
            candidate_x,
            comparator=comparator,
            feature_encoder=feature_encoder,
        )


class _RecordingManager(Global):
    predicts = "training_set"
    provides_uncertainty = "unknown"
    calls = 0

    def predict(
        self,
        candidates_x,
        archive,
        *,
        refit=True,
        population=None,
        comparator=None,
        feature_encoder=None,
    ):
        type(self).calls += 1
        return super().predict(
            candidates_x,
            archive,
            refit=refit,
            population=population,
            comparator=comparator,
            feature_encoder=feature_encoder,
        )


def _run(strategy) -> None:
    optimizer = Optimizer(
        _problem(),
        strategy=strategy,
        initializer=LHS(8, 4),
        termination=max_fe(16),
    )
    with optimizer.create_runtime(seed=1, evaluator=Serial()) as runtime:
        list(runtime.iterate())


def test_planner_subclass_override_runs_in_optimizer() -> None:
    _RecordingPlanner.calls = 0
    _run(Direct(algorithm=_algorithm(), evaluation_planner=_RecordingPlanner()))
    assert _RecordingPlanner.calls > 0


def _run_with_surrogate() -> None:
    _RecordingManager.calls = 0
    _RecordingTrainingSet.calls = 0
    manager = _RecordingManager(RBF(Gaussian()), training_set=_RecordingTrainingSet())
    _run(
        IndividualBased(
            algorithm=_algorithm(),
            surrogate_manager=manager,
            acquisition=MeanPrediction(),
        )
    )


def test_manager_subclass_override_runs_in_optimizer() -> None:
    _run_with_surrogate()
    assert _RecordingManager.calls > 0


def test_training_set_subclass_override_runs_in_optimizer() -> None:
    _run_with_surrogate()
    assert _RecordingTrainingSet.calls > 0


def test_ga_subclass_override_runs_in_optimizer() -> None:
    _RecordingGA.calls = 0
    algorithm = _RecordingGA(
        BLXAlpha(prob=0.7, alpha=0.4),
        Uniform(prob_var=0.3),
        Sequential(),
        Truncation(),
    )
    _run(Direct(algorithm=algorithm))
    assert _RecordingGA.calls > 0


def test_genome_ga_subclass_override_runs_in_optimizer() -> None:
    _RecordingGenomeGA.calls = 0
    algorithm = _RecordingGenomeGA(Order(), Swap(), Sequential(), Truncation())
    problem = Problem(
        func=lambda x: np.array([np.dot(x, np.arange(5))]),
        dim=5,
        n_obj=1,
        direction=np.array([-1.0]),
        space=PermutationSpace(5),
    )
    optimizer = Optimizer(
        problem,
        strategy=Direct(algorithm=algorithm),
        initializer=Genome(n_init_archive=6, n_init_population=6),
        termination=max_fe(12),
    )
    with optimizer.create_runtime(seed=1, evaluator=Serial()) as runtime:
        list(runtime.iterate())
    assert _RecordingGenomeGA.calls > 0


def test_pso_subclass_override_runs_in_optimizer() -> None:
    _RecordingPSO.calls = 0
    _run(Direct(algorithm=_RecordingPSO()))
    assert _RecordingPSO.calls > 0
