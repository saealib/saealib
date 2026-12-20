"""User-defined role overrides execute during real optimizer runs."""

from __future__ import annotations

import numpy as np

from saealib import (
    GA,
    CrossoverBLXAlpha,
    DirectStrategy,
    IndividualBasedStrategy,
    LHSInitializer,
    MutationUniform,
    Optimizer,
    Problem,
    SequentialSelection,
    TruncationSelection,
    max_fe,
)
from saealib.acquisition import MeanPrediction
from saealib.execution.evaluator import SerialEvaluator
from saealib.policies.evaluation import EvaluateAll
from saealib.surrogate import ArchiveObjectiveSet, GlobalSurrogateManager, RBFSurrogate
from saealib.surrogate.rbf_kernels import GaussianKernel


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
        crossover=CrossoverBLXAlpha(prob=0.7, alpha=0.4),
        mutation=MutationUniform(prob_var=0.3),
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
    )


class _RecordingPlanner(EvaluateAll):
    calls = 0

    def plan(self, candidates, acquisition):
        type(self).calls += 1
        return super().plan(candidates, acquisition)


class _RecordingTrainingSet(ArchiveObjectiveSet):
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


class _RecordingManager(GlobalSurrogateManager):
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
        progress=None,
    ):
        type(self).calls += 1
        return super().predict(
            candidates_x,
            archive,
            refit=refit,
            population=population,
            comparator=comparator,
            feature_encoder=feature_encoder,
            progress=progress,
        )


def _run(strategy) -> None:
    optimizer = Optimizer(
        _problem(),
        strategy=strategy,
        initializer=LHSInitializer(8, 4),
        termination=max_fe(16),
    )
    with optimizer.create_runtime(seed=1, evaluator=SerialEvaluator()) as runtime:
        list(runtime.iterate())


def test_planner_subclass_override_runs_in_optimizer() -> None:
    _RecordingPlanner.calls = 0
    _run(DirectStrategy(algorithm=_algorithm(), evaluation_planner=_RecordingPlanner()))
    assert _RecordingPlanner.calls > 0


def _run_with_surrogate() -> None:
    _RecordingManager.calls = 0
    _RecordingTrainingSet.calls = 0
    manager = _RecordingManager(
        RBFSurrogate(GaussianKernel()), training_set=_RecordingTrainingSet()
    )
    _run(
        IndividualBasedStrategy(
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
