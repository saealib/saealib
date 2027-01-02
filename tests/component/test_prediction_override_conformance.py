"""Prediction override effects measured in real PreSelection runs."""

from __future__ import annotations

from typing import cast

import numpy as np

import saealib as sl
from saealib.acquisition import (
    AcquisitionFunction,
    AcquisitionResult,
    MeanPrediction,
    PointwiseAcquisition,
)
from saealib.algorithm import Algorithm
from saealib.evaluation_planner import EvaluationPlan, EvaluationPlanner
from saealib.evaluator import EvaluationResult, Serial
from saealib.initializer import Initializer
from saealib.result import Result
from saealib.surrogate import RBF, PredictedQuantity, SurrogatePrediction
from saealib.surrogate.manager import Global
from saealib.surrogate.rbf_kernel import Gaussian
from saealib.surrogate.training_set import ArchiveObjective, TrainingData, TrainingSet

INITIAL = np.array([[0.0], [0.25], [0.5], [0.75]])
PROPOSALS = np.array([[0.1], [0.2], [0.8], [0.9]])


class FixedInitializer(Initializer):
    def initial_candidates(self, population, archive, *, limit):
        del archive, limit
        rows = population.empty_like(capacity=len(INITIAL))
        rows.extend({"x": INITIAL.copy()})
        return rows


class FixedCandidates(Algorithm):
    def ask(self, population, archive, *, n_offspring, comparator):
        del archive, comparator
        rows = population.empty_like(capacity=len(PROPOSALS))
        rows.extend({"x": PROPOSALS.copy()})
        return rows

    def tell(self, population, offspring, feedback, *, comparator):
        del offspring, feedback, comparator
        return population


class RecordingEvaluator(Serial):
    def __init__(self, calls: list[tuple[np.ndarray, np.ndarray]]) -> None:
        self.calls = calls

    def evaluate_batch(self, x, problem):
        del problem
        rows = np.asarray(x, dtype=float).copy()
        self.calls.append((rows, rows[:, 0].copy()))
        return EvaluationResult(
            f=rows.copy(),
            g=np.empty((len(rows), 0)),
        )


def _optimizer(
    *,
    surrogate=None,
    training_set=None,
    manager=None,
    acquisition=None,
    planner=None,
):
    if manager is None:
        model = surrogate or RBF(kernel=Gaussian(length_scale=0.3))
        manager = Global(
            model,
            training_set=training_set or ArchiveObjective(),
        )
    strategy = sl.strategy.PreSelection(
        4,
        2,
        algorithm=FixedCandidates(),
        surrogate_manager=manager,
        acquisition=acquisition or MeanPrediction(),
        evaluation_planner=planner,
    )
    problem = sl.Problem(
        func=lambda x: float(np.asarray(x, dtype=float)[0]),
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0],
        ub=[1.0],
    )
    return sl.Optimizer(
        problem,
        strategy=strategy,
        initializer=FixedInitializer(),
        termination=sl.max_fe(6),
    )


def _run(
    checked_runtime, optimizer
) -> tuple[Result, list[tuple[np.ndarray, np.ndarray]]]:
    observed: list[tuple[np.ndarray, np.ndarray]] = []
    with checked_runtime(
        optimizer, seed=9, evaluator=RecordingEvaluator(observed)
    ) as runtime:
        runtime.run()
        result = cast(Result, runtime.result())
    return result, observed


def _post_initial_x(observed: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    evaluated = np.concatenate([x for x, _ in observed], axis=0)
    assert len(evaluated) > len(INITIAL)
    return evaluated[len(INITIAL) :, 0]


def test_surrogate_fit_and_predict_effect_reaches_evaluated_candidates(
    checked_runtime,
) -> None:
    calls: list[str] = []

    class MarkedSurrogate(RBF):
        def fit(self, train_x, train_y):
            calls.append(f"fit:{len(train_x)}")
            return super().fit(train_x, train_y)

        def predict(self, test_x):
            rows = np.asarray(test_x, dtype=float)
            calls.append(f"predict:{len(rows)}")
            return SurrogatePrediction({"objective": PredictedQuantity(-rows.copy())})

    result, observed = _run(
        checked_runtime,
        _optimizer(surrogate=MarkedSurrogate(Gaussian(length_scale=0.3))),
    )
    assert (
        calls
        and calls[0].startswith("fit:")
        and any(c.startswith("predict:") for c in calls)
    )
    np.testing.assert_array_equal(np.sort(_post_initial_x(observed)), [0.8, 0.9])
    np.testing.assert_array_equal(
        np.sort(result.archive.get_array("x")[-2:, 0]), [0.8, 0.9]
    )


def test_training_set_reversed_targets_change_rbf_selected_candidates(
    checked_runtime,
) -> None:
    calls: list[int] = []
    fit_targets: list[np.ndarray] = []
    predicted_values: list[np.ndarray] = []

    class RecordingRBF(RBF):
        def fit(self, train_x, train_y):
            fit_targets.append(np.asarray(train_y, dtype=float).copy())
            return super().fit(train_x, train_y)

        def predict(self, test_x):
            prediction = super().predict(test_x)
            predicted_values.append(np.asarray(prediction.value).copy())
            return prediction

    class ReverseTargets(TrainingSet):
        target_kind = "objective"

        def build(
            self,
            archive,
            population=None,
            candidate_x=None,
            *,
            comparator=None,
            feature_encoder=None,
        ):
            del population, candidate_x, comparator, feature_encoder
            calls.append(len(archive))
            return TrainingData(
                train_x=np.asarray(archive.get_array("x"), dtype=float).copy(),
                train_y=-np.asarray(archive.get_array("f"), dtype=float).copy(),
            )

    reversed_result, reversed_rows = _run(
        checked_runtime,
        _optimizer(
            surrogate=RecordingRBF(kernel=Gaussian(length_scale=0.3)),
            training_set=ReverseTargets(),
        ),
    )
    baseline_result, baseline_rows = _run(checked_runtime, _optimizer())
    reversed_x = _post_initial_x(reversed_rows)
    baseline_x = _post_initial_x(baseline_rows)
    assert calls
    assert fit_targets and np.all(fit_targets[0] <= 0.0)
    np.testing.assert_array_equal(
        np.sort(reversed_x), [0.8, 0.9], err_msg=str(predicted_values)
    )
    np.testing.assert_array_equal(np.sort(baseline_x), [0.1, 0.2])
    assert not np.array_equal(reversed_x, baseline_x)
    assert len(reversed_result.archive) == len(baseline_result.archive) == 6


def test_manager_fit_and_predict_override_reaches_evaluated_candidates(
    checked_runtime,
) -> None:
    calls: list[str] = []

    class MarkedManager(Global):
        predicts = "training_set"
        provides_uncertainty = "unknown"

        def fit(
            self, archive, *, population=None, comparator=None, feature_encoder=None
        ):
            calls.append(f"fit:{len(archive)}")
            return super().fit(
                archive,
                population=population,
                comparator=comparator,
                feature_encoder=feature_encoder,
            )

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
            rows = np.asarray(candidates_x, dtype=float)
            calls.append(f"predict:{len(rows)}")
            super().predict(
                candidates_x,
                archive,
                refit=refit,
                population=population,
                comparator=comparator,
                feature_encoder=feature_encoder,
            )
            return SurrogatePrediction({"objective": PredictedQuantity(-rows.copy())})

    manager = MarkedManager(RBF(kernel=Gaussian(length_scale=0.3)))
    result, observed = _run(checked_runtime, _optimizer(manager=manager))
    assert any(call.startswith("fit:") for call in calls), calls
    assert any(call.startswith("predict:") for call in calls)
    np.testing.assert_array_equal(np.sort(_post_initial_x(observed)), [0.8, 0.9])
    np.testing.assert_array_equal(
        np.sort(result.archive.get_array("x")[-2:, 0]), [0.8, 0.9]
    )


def _reference_acquisition(reference: float, calls: list[tuple[str, float]]):
    class MarkedPointwise(PointwiseAcquisition):
        accepts = ("objective",)
        requires_uncertainty = False

        def compute_reference(self, archive, rng=None):
            del rng
            calls.append(("reference", float(reference)))
            return reference

        def score(self, prediction, reference=None, rng=None):
            del rng
            assert isinstance(reference, float)
            calls.append(("score", float(reference)))
            assert reference is not None
            return float(reference) * np.asarray(prediction.value).reshape(-1)

    return MarkedPointwise()


def test_pointwise_acquisition_reference_and_score_change_evaluated_candidates(
    checked_runtime,
) -> None:
    choices: list[np.ndarray] = []
    for reference in (-1.0, 1.0):
        calls: list[tuple[str, float]] = []
        _, observed = _run(
            checked_runtime,
            _optimizer(
                acquisition=_reference_acquisition(reference, calls),
            ),
        )
        assert calls[0] == ("reference", reference)
        assert calls[1] == ("score", reference)
        choices.append(np.sort(_post_initial_x(observed)))
    np.testing.assert_array_equal(choices[0], [0.1, 0.2])
    np.testing.assert_array_equal(choices[1], [0.8, 0.9])
    assert not np.array_equal(choices[0], choices[1])


def _archive_acquisition(prepared_value: float, calls: list[tuple[str, float]]):
    class MarkedArchiveAcquisition(AcquisitionFunction):
        accepts = ("objective",)
        quantities = ("objective",)
        requires_uncertainty = False

        def prepare(self, archive, rng=None, *, direction=None):
            del rng, direction
            calls.append(("prepare", float(prepared_value)))
            return prepared_value

        def evaluate(
            self,
            candidates_x,
            prediction,
            archive,
            rng=None,
            *,
            prepared=None,
            direction=None,
        ):
            del archive, rng, direction
            assert isinstance(prepared, float)
            calls.append(("evaluate", float(prepared)))
            values = np.asarray(prediction.value).reshape(-1)
            return AcquisitionResult(scores=float(prepared) * values)

    return sl.acquisition.Composite(
        {"objective": MarkedArchiveAcquisition()},
        combine_fn=lambda scores: scores[0],
    )


def test_archive_acquisition_prepare_and_evaluate_change_evaluated_candidates(
    checked_runtime,
) -> None:
    choices: list[np.ndarray] = []
    for prepared in (-1.0, 1.0):
        calls: list[tuple[str, float]] = []
        _, observed = _run(
            checked_runtime,
            _optimizer(acquisition=_archive_acquisition(prepared, calls)),
        )
        assert calls[0] == ("prepare", prepared)
        assert calls[1] == ("evaluate", prepared)
        choices.append(np.sort(_post_initial_x(observed)))
    np.testing.assert_array_equal(choices[0], [0.1, 0.2])
    np.testing.assert_array_equal(choices[1], [0.8, 0.9])
    assert not np.array_equal(choices[0], choices[1])


def test_planner_last_candidate_ids_are_the_ones_evaluated(checked_runtime) -> None:
    calls: list[np.ndarray] = []

    class LastCandidates(EvaluationPlanner):
        def plan(self, candidates, acquisition):
            del acquisition
            x = np.asarray(candidates.get_array("x"), dtype=float).copy()
            calls.append(x)
            ids = np.asarray(candidates.get_array("id"), dtype=np.int64)
            return EvaluationPlan.of(ids[-2:])

    _, observed = _run(checked_runtime, _optimizer(planner=LastCandidates()))
    assert calls
    np.testing.assert_array_equal(calls[-1], PROPOSALS)
    np.testing.assert_array_equal(np.sort(_post_initial_x(observed)), [0.8, 0.9])
