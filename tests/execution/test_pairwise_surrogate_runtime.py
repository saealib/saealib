"""Pairwise comparison components on the driven runtime."""

from __future__ import annotations

import numpy as np
from _evaluator_limits import _runtime_configured
from test_individual_based_runtime import _drive, _ib, _problem
from test_surrogate_manager_runtime import RecordingComparison

from saealib.acquisition import WinRateAcquisition
from saealib.comparators import SingleObjectiveComparator
from saealib.execution.driving import Optimizer, StepStatus
from saealib.execution.evaluator import SerialEvaluator
from saealib.execution.initializer import RandomInitializer
from saealib.policies.feedback import OBJECTIVE_SOURCE_CODES, TRUE
from saealib.surrogate import PairwiseComparisonSet, PairwiseSurrogateManager
from saealib.termination import max_gen


class _CountingComparator(SingleObjectiveComparator):
    def __init__(self, calls: list[int]) -> None:
        super().__init__(direction=-1.0)
        self.calls = calls

    def compare(self, fa, cv_a, fb, cv_b) -> int:
        self.calls.append(1)
        return super().compare(fa, cv_a, fb, cv_b)


def test_pairwise_comparator_training_set_and_surrogate_run_on_driven_runtime() -> None:
    problem = _problem()
    calls: list[int] = []
    comparator = _CountingComparator(calls)
    events: list[tuple] = []
    manager = PairwiseSurrogateManager(
        RecordingComparison(events),
        training_set=PairwiseComparisonSet(source="archive", n_pairs=3),
        n_ref=2,
    )._for_driver()
    strategy = _ib(problem, manager=manager, acquisition=WinRateAcquisition())
    root = Optimizer(
        strategy=strategy,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(2),
        comparator=comparator,
    )
    runtime = _runtime_configured(root, problem, SerialEvaluator(), seed=11)
    try:
        statuses = _drive(runtime)
        assert statuses[-1] is StepStatus.FINISHED
        archive = runtime.optimization.observation.archive
        np.testing.assert_array_equal(
            archive.get_array("objective_source"),
            np.full(len(archive), OBJECTIVE_SOURCE_CODES[TRUE]),
        )
    finally:
        runtime.close()
    fits = [event for event in events if event[0] == "fit"]
    assert fits
    for _, train_x, train_y in fits:
        assert train_x.shape == (3, 2 * problem.dim)
        assert set(np.unique(train_y)).issubset({0.0, 1.0})
    predicts = [event for event in events if event[0] == "predict_proba"]
    assert predicts
    for _, pairs in predicts:
        assert pairs.shape == (2, 2 * problem.dim)
    assert calls
