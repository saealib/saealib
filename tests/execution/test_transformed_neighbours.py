"""Neighbours are searched in the transformed variables."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.component_fakes import ScalingEncoder
from _support.transform_probes import (
    ProbeAcquisition,
    ProbeSurrogate,
    probe_optimizer,
    probe_problem,
    to_unit,
)

from saealib import (
    GenerationBasedStrategy,
    IndividualBasedStrategy,
    InequalityConstraint,
    Problem,
)
from saealib.surrogate import SurrogatePrediction
from saealib.surrogate.accuracy_evaluator import (
    KFoldAccuracyEvaluator,
    LOOAccuracyEvaluator,
)
from saealib.surrogate.manager import LocalSurrogateManager
from saealib.surrogate.training_set import (
    KNNConstraintObjectiveSet,
    KNNObjectiveSet,
    TrainingData,
    TrainingSet,
)
from saealib.transform import (
    BoundsScaling,
    LogTransform,
    StandardScaling,
)


def _optimizer(training_set: TrainingSet, **options: Any) -> Any:
    manager = LocalSurrogateManager(
        ProbeSurrogate().with_transform(x=None, f=None), training_set
    )
    acquisition = ProbeAcquisition().with_transform(x=None, f=None)
    return probe_optimizer(manager=manager, acquisition=acquisition, **options)


def _first_fits(checked_runtime: Any, optimizer: Any):
    """Return the rows of the first fits, the candidates, and the rows known then."""
    with checked_runtime(optimizer, seed=0) as run:
        run.run()
        strategy = run.optimizer.strategy
        candidates = strategy.acquisition.seen[0]["candidates"]
        known = np.array(run.optimizer.observation.archive.x)[:12]
        fits = strategy.surrogate_manager.surrogate.fitted[: len(candidates)]
    return [np.array(x) for x, _ in fits], candidates, known


def _nearest(known: np.ndarray, candidates: np.ndarray, scale: Any) -> list[np.ndarray]:
    distances = [np.linalg.norm(scale(known) - scale(c), axis=1) for c in candidates]
    return [known[np.argsort(d, kind="stable")[:4]] for d in distances]


@pytest.mark.parametrize("steps", [None, BoundsScaling()], ids=["off", "bounds"])
def test_neighbours_are_those_of_the_chosen_coordinates(
    steps: Any, checked_runtime: Any
) -> None:
    optimizer = _optimizer(KNNObjectiveSet(4).with_transform(x=steps))
    fits, candidates, known = _first_fits(checked_runtime, optimizer)
    scaled = _nearest(known, candidates, to_unit)
    raw = _nearest(known, candidates, lambda x: x)
    assert any(not np.array_equal(a, b) for a, b in zip(scaled, raw))
    for rows, expected in zip(fits, raw if steps is None else scaled):
        np.testing.assert_array_equal(rows, expected)


def test_a_logarithm_counts_for_the_distances(checked_runtime: Any) -> None:
    lower, upper = np.array([1.0, 1e-4]), np.array([1.1, 1.0])
    optimizer = _optimizer(
        KNNObjectiveSet(4).with_transform(x=LogTransform()),
        problem=probe_problem(lower=lower, upper=upper),
    )
    fits, candidates, known = _first_fits(checked_runtime, optimizer)
    for rows, expected in zip(fits, _nearest(known, candidates, np.log10)):
        np.testing.assert_array_equal(rows, expected)


def test_neighbours_for_constraints_use_the_same_rule(checked_runtime: Any) -> None:
    problem = Problem(
        func=lambda x: float(np.sum(x)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[10.0, -200.0],
        ub=[14.0, 200.0],
        constraints=[InequalityConstraint(lambda x: float(x[0] - 12.0))],
    )
    optimizer = _optimizer(
        KNNConstraintObjectiveSet(4).with_transform(x=BoundsScaling()), problem=problem
    )
    optimizer.strategy.acquisition = _ConstraintProbe().with_transform(x=None, f=None)
    fits, candidates, known = _first_fits(checked_runtime, optimizer)
    for rows, expected in zip(fits, _nearest(known, candidates, to_unit)):
        np.testing.assert_array_equal(rows, expected)


class _ConstraintProbe(ProbeAcquisition):
    accepts = ("constraint",)


def test_encoded_rows_are_measured_by_a_data_step(checked_runtime: Any) -> None:
    scale = np.array([500.0, 1.0])
    optimizer = _optimizer(
        KNNObjectiveSet(4).with_transform(x=StandardScaling()),
        feature_encoder=ScalingEncoder(scale),
    )
    fits, candidates, known = _first_fits(checked_runtime, optimizer)
    known = known * scale
    width = known.std(axis=0)
    for rows, expected in zip(fits, _nearest(known, candidates, lambda x: x / width)):
        np.testing.assert_allclose(rows, expected)


def _logged(checked_runtime: Any, training_set: TrainingSet, evaluator: Any):
    """Return every fit and question of the surrogate and of its copies."""
    calls: list[tuple[str, np.ndarray]] = []

    class _Logged(ProbeSurrogate):
        def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
            calls.append(("fit", np.array(train_x)))
            super().fit(train_x, train_y)

        def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
            calls.append(("predict", np.array(test_x)))
            return super().predict(test_x)

    manager = LocalSurrogateManager(
        _Logged().with_transform(x=None, f=None), training_set, evaluator
    )
    if training_set.target_kind == "score":
        strategy: Any = IndividualBasedStrategy(
            0.25,
            surrogate_manager=manager,
            acquisition=_LabelProbe().with_transform(x=None, f=None),
        )
    else:
        strategy = GenerationBasedStrategy(
            1,
            surrogate_manager=manager,
            acquisition=ProbeAcquisition().with_transform(x=None, f=None),
        )
    with checked_runtime(probe_optimizer(strategy=strategy), seed=0) as run:
        run.run()
        return calls, np.array(run.optimizer.observation.archive.x)[:12]


def test_a_left_out_row_finds_its_neighbours_in_the_same_coordinates(
    checked_runtime: Any,
) -> None:
    calls, known = _logged(
        checked_runtime,
        KNNObjectiveSet(4).with_transform(x=BoundsScaling()),
        LOOAccuracyEvaluator(),
    )
    for index in range(len(known)):
        (_, fitted), (_, asked) = calls[2 * index : 2 * index + 2]
        np.testing.assert_array_equal(asked[0], known[index])
        others = np.delete(known, index, axis=0)
        np.testing.assert_array_equal(fitted, _nearest(others, asked, to_unit)[0])


class _LabelProbe(ProbeAcquisition):
    accepts = ("score",)


class _AllLabelled(TrainingSet):
    """Return every row of the archive, labelled by its number."""

    target_kind = "score"

    def build(
        self,
        archive,
        population,
        candidate_x=None,
        *,
        comparator=None,
        feature_encoder=None,
    ) -> TrainingData:
        rows = np.array(archive.x)
        return TrainingData(train_x=rows, train_y=np.arange(len(rows), dtype=float))


def test_the_closest_labelled_row_is_left_out(checked_runtime: Any) -> None:
    calls, known = _logged(
        checked_runtime,
        _AllLabelled().with_transform(x=BoundsScaling()),
        KFoldAccuracyEvaluator(n_splits=2),
    )
    names = "".join(name[0] for name, _ in calls)
    starts = [
        i
        for i in range(len(names))
        if names.startswith("fpp", i) and len(calls[i][1]) == len(known) - 1
    ]
    assert starts
    for start in starts:
        candidate, left_out = calls[start + 1][1], calls[start + 2][1]
        np.testing.assert_array_equal(
            left_out[0], _nearest(known, candidate, to_unit)[0][0]
        )
