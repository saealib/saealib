"""Pairwise comparison components on the driven runtime."""

from __future__ import annotations

import numpy as np
from _evaluator_limits import _runtime_configured
from _support.component_fakes import RecordingComparison
from _support.problems import optional_constraint_sphere_problem
from _support.runtime_control import drive_limited
from _support.strategy_builders import baseline_ga, individual_strategy

from saealib.acquisition import (
    MeanPrediction,
    WinRate,
)
from saealib.comparator import SingleObjective
from saealib.evaluator import Serial
from saealib.execution._composition_defaults import _fill_defaults
from saealib.execution.optimizer import (
    Optimizer,
)
from saealib.execution.step_status import (
    StepStatus,
)
from saealib.feedback import (
    OBJECTIVE_SOURCE_CODES,
)
from saealib.initializer import Random
from saealib.strategy.ib import IndividualBased
from saealib.surrogate.manager import Pairwise
from saealib.surrogate.training_set import PairwiseComparison
from saealib.termination import max_gen


class _CountingComparator(SingleObjective):
    def __init__(self, calls: list[int]) -> None:
        super().__init__()
        self.calls = calls

    def compare(self, group, idx_a, idx_b) -> int:
        self.calls.append(1)
        return super().compare(group, idx_a, idx_b)


class _CustomPairwiseManager(Pairwise):
    """Unregistered subclass for default acquisition selection coverage."""


def _filled_optimizer(manager, *, acquisition=None):
    problem = optional_constraint_sphere_problem()
    children = {"algorithm": baseline_ga(problem), "surrogate_manager": manager}
    if acquisition is not None:
        children["acquisition"] = acquisition
    strategy = IndividualBased(0.5, **children)
    root = Optimizer(
        problem,
        strategy=strategy,
        initializer=Random(8, 5),
        termination=max_gen(2),
    )
    _fill_defaults(root, problem)
    return root


def test_pairwise_manager_automatically_selects_win_rate_acquisition() -> None:
    for manager_type in (Pairwise, _CustomPairwiseManager):
        manager = manager_type(RecordingComparison(), n_ref=2)
        root = _filled_optimizer(manager)
        assert isinstance(root.strategy.acquisition, WinRate)


def test_explicit_acquisition_precedes_pairwise_manager_default() -> None:
    manager = Pairwise(RecordingComparison(), n_ref=2)
    explicit = MeanPrediction()
    root = _filled_optimizer(manager, acquisition=explicit)
    acquisition = root.strategy.acquisition
    assert isinstance(acquisition, MeanPrediction)
    assert acquisition is explicit


def test_pairwise_comparator_training_set_and_surrogate_run_on_driven_runtime() -> None:
    problem = optional_constraint_sphere_problem()
    calls: list[int] = []
    comparator = _CountingComparator(calls)
    events: list[tuple] = []
    manager = Pairwise(
        RecordingComparison(events),
        training_set=PairwiseComparison(source="archive", n_pairs=3),
        n_ref=2,
    )
    strategy = individual_strategy(problem, manager=manager, acquisition=WinRate())
    root = Optimizer(
        strategy=strategy,
        initializer=Random(8, 5),
        termination=max_gen(2),
        comparator=comparator,
    )
    runtime = _runtime_configured(root, problem, Serial(), seed=11)
    try:
        statuses = drive_limited(runtime)
        assert statuses[-1] is StepStatus.FINISHED
        archive = runtime.optimization.observation.archive
        np.testing.assert_array_equal(
            archive.get_array("objective_source"),
            np.full(len(archive), OBJECTIVE_SOURCE_CODES["true"]),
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
