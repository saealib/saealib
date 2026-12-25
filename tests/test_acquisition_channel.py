"""An acquisition function reads the prediction channel it declares."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pytest
from _support.component_fakes import TwoCandidatesAlgorithm, archive_from_rows
from _support.component_fixtures import FixedInitializer
from _support.surrogate_fixtures import acquisition_call_arguments

from saealib import (
    GenerationBasedStrategy,
    IndividualBasedStrategy,
    Optimizer,
    PreSelectionStrategy,
    Problem,
    max_fe,
)
from saealib.acquisition import (
    AcquisitionFunction,
    AcquisitionResult,
    BatchExpectedImprovement,
    CompositeAcquisition,
    CORSDistance,
    EHVIAcquisition,
    ExpectedImprovement,
    LowerConfidenceBound,
    MaxUncertainty,
    MeanPrediction,
    ParEGOAcquisition,
    ProbabilityOfFeasibility,
    SMSEGOAcquisition,
    WinRateAcquisition,
)
from saealib.acquisition import base as acquisition_base
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.planning import TopKEvaluation
from saealib.population import Archive, PopulationAttribute
from saealib.surrogate import (
    ArchiveObjectiveSet,
    GlobalSurrogateManager,
    PredictionChannel,
    Surrogate,
    SurrogatePrediction,
)

OBJECTIVE_VALUES = np.array([[1.0], [2.0], [3.0], [4.0]])
REVERSED_VALUES = np.array([[4.0], [3.0], [2.0], [1.0]])
STANDARD_DEVIATIONS = np.array([[0.5], [1.0], [1.5], [2.0]])
WEIGHT_TWO = np.array([2.0])


def _archive_with_objectives(*objective_rows):
    rows: list[list[float]] = list(objective_rows) if objective_rows else [[0.0]]
    if len(rows[0]) == 1:
        return archive_from_rows(
            np.zeros((len(rows), 1)), f=np.asarray(rows, dtype=float)
        )
    attributes = [
        PopulationAttribute("x", float, (1,)),
        PopulationAttribute("f", float, (len(rows[0]),)),
    ]
    archive = Archive(attributes, init_capacity=len(rows) + 2)
    for index, row in enumerate(rows):
        archive.add(x=np.array([float(index)]), f=np.asarray(row, dtype=float))
    return archive


def _prediction_channel(values, std=None, kind=None, covariance=None):
    array = np.asarray(values, dtype=float)
    if array.ndim != 2:
        array = array.reshape(-1, 1)
    error = None if std is None else np.asarray(std, dtype=float)
    if error is not None and error.ndim != 2:
        error = error.reshape(-1, 1)
    return PredictionChannel(array, error, covariance=covariance, kind=kind)


def _two_channel_prediction(
    objective,
    value,
    *,
    objective_kind=None,
    value_kind=None,
    objective_std=None,
    value_std=None,
    objective_covariance=None,
    value_covariance=None,
):
    return SurrogatePrediction(
        {
            "objective": _prediction_channel(
                objective, objective_std, objective_kind, objective_covariance
            ),
            "value": _prediction_channel(
                value, value_std, value_kind, value_covariance
            ),
        }
    )


def _scores(acquisition, prediction, archive=None, **options):
    archive = _archive_with_objectives() if archive is None else archive
    candidates = np.zeros((len(prediction.value), 1))
    return acquisition.evaluate(
        candidates, prediction, archive, **acquisition_call_arguments(), **options
    ).scores


class ValueMeanPrediction(MeanPrediction):
    channel = "value"


class ClippedValueMeanPrediction(MeanPrediction):
    channel = "value"
    reads = ("objective", "score")
    requires_uncertainty = False

    def score(self, prediction, reference=None, rng=None):
        clipped = SurrogatePrediction.objective(np.clip(prediction.value, 0.0, 3.0))
        return super().score(clipped, reference, rng)


class KindlessObjectiveMeanPrediction(MeanPrediction):
    channel = "objective"
    reads = ("objective", "score")
    requires_uncertainty = False

    def score(self, prediction, reference=None, rng=None):
        built = SurrogatePrediction.objective(np.minimum(prediction.value, 3.0))
        return super().score(built, reference, rng)


class KindlessPartMeanPrediction(MeanPrediction):
    channel = "objective"
    reads = ("objective", "score")
    requires_uncertainty = False

    def __init__(self):
        super().__init__()
        self.part = MeanPrediction()

    def score(self, prediction, reference=None, rng=None):
        built = SurrogatePrediction.objective(np.minimum(prediction.value, 3.0))
        return self.part.score(built, reference, rng)


class SelectObjectiveMeanPrediction(MeanPrediction):
    channel = "value"
    reads = ("objective", "score")
    requires_uncertainty = False

    def score(self, prediction, reference=None, rng=None):
        return super().score(prediction.select_channel("objective"), reference, rng)


class SelectValueMeanPrediction(MeanPrediction):
    channel = "value"
    reads = ("objective", "score")
    requires_uncertainty = False

    def score(self, prediction, reference=None, rng=None):
        return super().score(prediction.select_channel("value"), reference, rng)


class KeptPartMeanPrediction(MeanPrediction):
    channel = "value"
    reads = ("objective", "score")
    requires_uncertainty = False

    def __init__(self):
        super().__init__()
        self.part = MeanPrediction()

    def score(self, prediction, reference=None, rng=None):
        channel = PredictionChannel(
            prediction.channels["objective"].value, kind="objective"
        )
        return self.part.score(
            SurrogatePrediction({"objective": channel}), reference, rng
        )


class ChannelNameRecordingMeanPrediction(MeanPrediction):
    channel = "value"
    reads = ("objective", "score")
    requires_uncertainty = False

    def __init__(self):
        super().__init__()
        self.seen = []

    def score(self, prediction, reference=None, rng=None):
        self.seen.append(sorted(prediction.channels))
        return (
            prediction.value[:, 0] * 1000.0
            + prediction.channels["objective"].value[:, 0]
        )


class ReadingOtherPredictionMeanPrediction(MeanPrediction):
    channel = "value"
    reads = ("objective", "score")
    requires_uncertainty = False

    def __init__(self, other):
        super().__init__()
        self.other = other

    def score(self, prediction, reference=None, rng=None):
        return self.other.value[:, 0] + 0.0 * prediction.value[:, 0]


class ValueLowerConfidenceBound(LowerConfidenceBound):
    channel = "value"


class SelectObjectiveLowerConfidenceBound(LowerConfidenceBound):
    channel = "value"
    reads = ("objective", "score")
    requires_uncertainty = True

    def score(self, prediction, reference=None, rng=None):
        return super().score(prediction.select_channel("objective"), reference, rng)


class SelectValueLowerConfidenceBound(LowerConfidenceBound):
    channel = "value"
    reads = ("objective", "score")
    requires_uncertainty = True

    def score(self, prediction, reference=None, rng=None):
        return super().score(prediction.select_channel("value"), reference, rng)


class ValueExpectedImprovement(ExpectedImprovement):
    channel = "value"
    reads = ("objective", "score")


class ScoreExpectedImprovement(ExpectedImprovement):
    channel = "objective"
    reads = ("score",)
    requires_uncertainty = True

    def score(self, prediction, reference=None, rng=None):
        return prediction.value[:, 0] * self.direction[0]


class ValueMaxUncertainty(MaxUncertainty):
    channel = "value"
    reads = ("objective", "score")


class SelectValueMaxUncertainty(MaxUncertainty):
    channel = "value"
    reads = ("objective", "score")
    requires_uncertainty = True

    def score(self, prediction, reference=None, rng=None):
        return super().score(prediction.select_channel("value"), reference, rng)


class ValueBatchExpectedImprovement(BatchExpectedImprovement):
    channel = "value"
    reads = ("objective",)


class ForwardingValueMeanPrediction(MeanPrediction):
    channel = "value"
    reads = ("objective",)
    requires_uncertainty = False

    def evaluate(
        self,
        candidates_x,
        prediction,
        archive,
        rng=None,
        *,
        prepared=acquisition_base._UNSET,
        progress,
        direction=None,
    ):
        return super().evaluate(
            candidates_x,
            prediction,
            archive,
            rng,
            prepared=prepared,
            progress=progress,
            direction=direction,
        )


class ForwardingValueCORSDistance(CORSDistance):
    channel = "value"
    reads = ("objective",)
    requires_uncertainty = False

    def evaluate(
        self,
        candidates_x,
        prediction,
        archive,
        rng=None,
        *,
        prepared=acquisition_base._UNSET,
        progress,
        direction=None,
    ):
        return super().evaluate(
            candidates_x,
            prediction,
            archive,
            rng,
            prepared=prepared,
            progress=progress,
            direction=direction,
        )


class OwnEvaluateAcquisition(AcquisitionFunction):
    channel = "value"
    reads = ("objective",)
    requires_uncertainty = False

    def evaluate(
        self,
        candidates_x,
        prediction,
        archive,
        rng=None,
        *,
        prepared=None,
        progress,
        direction=None,
    ):
        return AcquisitionResult(scores=prediction.value[:, 0].copy())


class OuterScoreAcquisition(AcquisitionFunction):
    channel = "value"
    reads = ("score",)
    requires_uncertainty = True

    def __init__(self, part, how="evaluate"):
        self.part = part
        self.how = how

    def evaluate(
        self,
        candidates_x,
        prediction,
        archive,
        rng=None,
        *,
        prepared=None,
        progress,
        direction=None,
    ):
        if self.how == "evaluate":
            return self.part.evaluate(
                candidates_x, prediction, archive, rng, progress=progress
            )
        reference = self.part.prepare(archive, rng, progress=progress)
        return AcquisitionResult(
            scores=self.part.score(
                prediction.select_channel("objective"), reference, rng
            )
        )


class ValuePartWrapperAcquisition(AcquisitionFunction):
    channel = "value"
    reads = ("objective",)
    requires_uncertainty = True

    def __init__(self, part):
        self.part = part

    def evaluate(
        self,
        candidates_x,
        prediction,
        archive,
        rng=None,
        *,
        prepared=None,
        progress,
        direction=None,
    ):
        return self.part.evaluate(
            candidates_x, prediction, archive, rng, progress=progress
        )


class ObjectivePartWrapperAcquisition(ValuePartWrapperAcquisition):
    channel = "objective"


class ContinuousChannelSurrogate(Surrogate):
    default_transform: ClassVar = {"x": None}

    def fit(self, train_x, train_y):
        pass

    def predict(self, test_x):
        x = np.asarray(test_x, dtype=float)
        rows = len(x)
        std = np.full((rows, 1), 0.01)
        covariance = np.eye(rows) * 0.01**2
        return SurrogatePrediction(
            {
                "objective": PredictionChannel(
                    5.0 - x, std, covariance=covariance, kind="objective"
                ),
                "value": PredictionChannel(
                    1.0 + x, std, covariance=covariance, kind="objective"
                ),
            },
            x=x,
        )


class ContinuousChannelManager(GlobalSurrogateManager):
    predicts = {"objective": "objective", "value": "objective"}  # noqa: RUF012
    provides_uncertainty = {  # noqa: RUF012
        "objective": True,
        "value": True,
    }

    def __init__(self):
        super().__init__(ContinuousChannelSurrogate(), ArchiveObjectiveSet())


def _run_strategy_requests(
    checked_runtime, strategy, acquisition, manager, *, initial=None
):
    requested = []

    def objective(x):
        value = float(np.asarray(x, dtype=float)[0])
        requested.append(value)
        return value**2

    keywords = dict(
        algorithm=TwoCandidatesAlgorithm([[0.0], [1.0], [2.0], [3.0]]),
        surrogate_manager=manager,
        acquisition=acquisition,
    )
    if strategy == "ib":
        component = IndividualBasedStrategy(
            0.25, evaluation_planner=TopKEvaluation(1), **keywords
        )
    elif strategy == "ps":
        component = PreSelectionStrategy(4, 1, **keywords)
    else:
        component = GenerationBasedStrategy(
            1, evaluation_planner=TopKEvaluation(1), **keywords
        )
    root = Optimizer(
        Problem(
            objective,
            dim=1,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-5.0],
            ub=[5.0],
        ),
        strategy=component,
        initializer=FixedInitializer(initial or [[-4.0], [-3.0], [-2.0], [-1.0]]),
        termination=max_fe(5),
    )
    with checked_runtime(root, seed=0) as runtime:
        runtime.run()
    return requested[4:]


def test_declared_channel_objective_kind():
    prediction = _two_channel_prediction(
        REVERSED_VALUES * 9,
        OBJECTIVE_VALUES,
        objective_kind="score",
    )
    np.testing.assert_array_equal(
        _scores(ValueMeanPrediction(), prediction),
        [-1.0, -2.0, -3.0, -4.0],
    )


def test_declared_channel_score_kind():
    prediction = _two_channel_prediction(
        REVERSED_VALUES * 9,
        OBJECTIVE_VALUES,
        value_kind="score",
    )
    np.testing.assert_array_equal(
        _scores(ValueMeanPrediction(), prediction),
        [1.0, 2.0, 3.0, 4.0],
    )


def test_weights_do_not_apply_to_score_channel():
    prediction = _two_channel_prediction(
        REVERSED_VALUES * 9,
        OBJECTIVE_VALUES,
        value_kind="score",
    )
    np.testing.assert_array_equal(
        _scores(ValueMeanPrediction(weights=WEIGHT_TWO), prediction),
        [1.0, 2.0, 3.0, 4.0],
    )


def test_weights_apply_to_objective_channel():
    prediction = _two_channel_prediction(
        REVERSED_VALUES * 9,
        OBJECTIVE_VALUES,
        value_kind="objective",
    )
    np.testing.assert_array_equal(
        _scores(ValueMeanPrediction(weights=WEIGHT_TWO), prediction),
        [-2.0, -4.0, -6.0, -8.0],
    )


def test_clipped_labels_in_score_stay_larger_better():
    prediction = _two_channel_prediction(
        REVERSED_VALUES * 9,
        OBJECTIVE_VALUES,
        value_kind="score",
    )
    acquisition = ClippedValueMeanPrediction(weights=WEIGHT_TWO)
    np.testing.assert_array_equal(
        _scores(acquisition, prediction), [1.0, 2.0, 3.0, 3.0]
    )


def test_kindless_prediction_uses_evaluated_kind():
    prediction = _two_channel_prediction(
        OBJECTIVE_VALUES,
        REVERSED_VALUES,
        objective_kind="score",
    )
    np.testing.assert_array_equal(
        _scores(KindlessObjectiveMeanPrediction(), prediction),
        [1.0, 2.0, 3.0, 3.0],
    )
    np.testing.assert_array_equal(
        _scores(KindlessPartMeanPrediction(), prediction),
        [1.0, 2.0, 3.0, 3.0],
    )


def test_direct_score_follows_prediction_kind():
    prediction = _two_channel_prediction(
        OBJECTIVE_VALUES, OBJECTIVE_VALUES, objective_kind="score"
    )
    np.testing.assert_array_equal(
        MeanPrediction().score(prediction), [1.0, 2.0, 3.0, 4.0]
    )
    np.testing.assert_array_equal(
        MeanPrediction(weights=WEIGHT_TWO).score(prediction),
        [1.0, 2.0, 3.0, 4.0],
    )


def test_select_objective_in_labels_uses_problem_direction():
    prediction = _two_channel_prediction(
        OBJECTIVE_VALUES,
        REVERSED_VALUES,
        objective_kind="objective",
        value_kind="score",
    )
    np.testing.assert_array_equal(
        _scores(SelectObjectiveMeanPrediction(), prediction),
        [-1.0, -2.0, -3.0, -4.0],
    )
    weighted = SelectObjectiveMeanPrediction(weights=WEIGHT_TWO)
    np.testing.assert_array_equal(
        _scores(weighted, prediction), [-2.0, -4.0, -6.0, -8.0]
    )


def test_select_value_in_score_uses_score_direction():
    prediction = _two_channel_prediction(
        OBJECTIVE_VALUES,
        REVERSED_VALUES,
        objective_kind="objective",
        value_kind="score",
    )
    np.testing.assert_array_equal(
        _scores(SelectValueMeanPrediction(), prediction),
        [4.0, 3.0, 2.0, 1.0],
    )


def test_kept_part_objective_values_states_kind():
    prediction = _two_channel_prediction(
        OBJECTIVE_VALUES,
        REVERSED_VALUES,
        objective_kind="objective",
        value_kind="score",
    )
    np.testing.assert_array_equal(
        _scores(KeptPartMeanPrediction(), prediction),
        [-1.0, -2.0, -3.0, -4.0],
    )


def test_channel_names_and_original_prediction_unchanged():
    prediction = _two_channel_prediction(REVERSED_VALUES * 9, OBJECTIVE_VALUES)
    acquisition = ChannelNameRecordingMeanPrediction()
    np.testing.assert_array_equal(
        _scores(acquisition, prediction), [1036.0, 2027.0, 3018.0, 4009.0]
    )
    assert acquisition.seen == [["objective", "value"]]
    np.testing.assert_array_equal(prediction.value.ravel(), [36.0, 27.0, 18.0, 9.0])


def test_reading_another_prediction_uses_its_objective():
    other = _two_channel_prediction(REVERSED_VALUES * 100, OBJECTIVE_VALUES)
    prediction = _two_channel_prediction(REVERSED_VALUES * 9, OBJECTIVE_VALUES)
    acquisition = ReadingOtherPredictionMeanPrediction(other)
    np.testing.assert_array_equal(
        _scores(acquisition, prediction),
        [400.0, 300.0, 200.0, 100.0],
    )


def test_direct_score_reads_given_prediction():
    acquisition = ValueMeanPrediction()
    prediction = _two_channel_prediction(
        [100.0] * 4, REVERSED_VALUES, value_kind="score"
    )
    np.testing.assert_array_equal(acquisition.score(prediction), [-100.0] * 4)
    with pytest.raises(KeyError, match="objective"):
        acquisition.score(
            SurrogatePrediction(
                {"value": PredictionChannel(REVERSED_VALUES, kind="score")}
            )
        )


def test_direction_length_checks_declared_channel():
    prediction = _two_channel_prediction([[10.0], [20.0]], [[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValidationError, match="2 columns"):
        _scores(ValueMeanPrediction(), prediction, direction=[1.0])
    np.testing.assert_array_equal(
        _scores(ValueMeanPrediction(), prediction, direction=[1.0, -1.0]),
        [-1.0, -1.0],
    )


@pytest.mark.parametrize(
    "acquisition_class",
    [ForwardingValueMeanPrediction, ForwardingValueCORSDistance],
)
def test_direction_length_for_subclass_calling_super(acquisition_class):
    prediction = _two_channel_prediction([[10.0], [20.0]], [[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValidationError, match="2 columns"):
        _scores(acquisition_class(), prediction, direction=[1.0])
    np.testing.assert_array_equal(
        _scores(acquisition_class(), prediction, direction=[1.0, -1.0]),
        [-1.0, -1.0],
    )


def test_user_own_evaluate_not_checked_for_direction_length():
    prediction = _two_channel_prediction([[10.0], [20.0]], [[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_array_equal(
        _scores(OwnEvaluateAcquisition(), prediction, direction=[1.0]),
        [10.0, 20.0],
    )


def test_missing_declared_channel_refused():
    with pytest.raises(ConfigurationError) as refusal:
        _scores(ValueMeanPrediction(), SurrogatePrediction.objective(OBJECTIVE_VALUES))
    assert refusal.value.code == "missing_acquisition_channel"


def test_batch_missing_declared_channel_refused():
    acquisition = ValueBatchExpectedImprovement(n_draws=8)
    prediction = SurrogatePrediction(
        {"objective": PredictionChannel(OBJECTIVE_VALUES, STANDARD_DEVIATIONS)}
    )
    with pytest.raises(ConfigurationError) as refusal:
        _scores(acquisition, prediction)
    assert refusal.value.code == "missing_acquisition_channel"


def test_declared_lower_confidence_bound_channel():
    prediction = _two_channel_prediction(
        [100.0, 200.0, 300.0, 400.0],
        OBJECTIVE_VALUES,
        objective_std=[1.0] * 4,
        value_std=STANDARD_DEVIATIONS,
    )
    np.testing.assert_allclose(
        _scores(ValueLowerConfidenceBound(kappa=1.0), prediction),
        -np.asarray(OBJECTIVE_VALUES - STANDARD_DEVIATIONS).ravel(),
    )


def test_lower_confidence_bound_select_objective_and_value():
    prediction = _two_channel_prediction(
        OBJECTIVE_VALUES,
        REVERSED_VALUES,
        objective_kind="objective",
        value_kind="score",
        objective_std=STANDARD_DEVIATIONS,
        value_std=STANDARD_DEVIATIONS,
    )
    acquisition = SelectObjectiveLowerConfidenceBound(kappa=1.0)
    np.testing.assert_allclose(
        _scores(acquisition, prediction),
        -(OBJECTIVE_VALUES - STANDARD_DEVIATIONS).ravel(),
    )
    acquisition = SelectValueLowerConfidenceBound(kappa=1.0)
    np.testing.assert_allclose(
        _scores(acquisition, prediction),
        (REVERSED_VALUES + STANDARD_DEVIATIONS).ravel(),
    )


def test_declared_expected_improvement_channel():
    prediction = _two_channel_prediction(
        [10.0, 20.0, 30.0],
        [-1.0, 0.0, 1.0],
        objective_std=[1.0] * 3,
        value_std=[0.5, 1.0, 2.0],
    )
    base_prediction = SurrogatePrediction.objective(
        np.array([[-1.0], [0.0], [1.0]]),
        np.array([[0.5], [1.0], [2.0]]),
    )
    expected = (
        ExpectedImprovement(reference=0.0)
        .evaluate(
            np.zeros((3, 1)), base_prediction, None, **acquisition_call_arguments()
        )
        .scores
    )
    np.testing.assert_allclose(
        _scores(ValueExpectedImprovement(reference=0.0), prediction), expected
    )


def test_expected_improvement_refuses_score_channel():
    prediction = _two_channel_prediction(
        OBJECTIVE_VALUES,
        REVERSED_VALUES,
        objective_kind="score",
        value_kind="score",
        objective_std=STANDARD_DEVIATIONS,
        value_std=STANDARD_DEVIATIONS,
    )
    with pytest.raises(ConfigurationError) as refusal:
        _scores(ValueExpectedImprovement(reference=0.0), prediction)
    assert refusal.value.code == "prediction_kind_mismatch"


def test_user_expected_improvement_reading_score_gets_plus_one():
    prediction = _two_channel_prediction(
        OBJECTIVE_VALUES, OBJECTIVE_VALUES, objective_kind="score"
    )
    acquisition = ScoreExpectedImprovement(reference=0.0)
    np.testing.assert_array_equal(
        _scores(acquisition, prediction), [1.0, 2.0, 3.0, 4.0]
    )


def test_max_uncertainty_declared_channel():
    prediction = _two_channel_prediction(
        OBJECTIVE_VALUES,
        REVERSED_VALUES,
        objective_kind="score",
        value_kind="score",
        objective_std=STANDARD_DEVIATIONS,
        value_std=STANDARD_DEVIATIONS,
    )
    acquisition = SelectValueMaxUncertainty(weights=WEIGHT_TWO)
    np.testing.assert_array_equal(
        _scores(acquisition, prediction), STANDARD_DEVIATIONS.ravel()
    )


def test_uncertainty_weights_not_applied_to_score_channel():
    prediction = _two_channel_prediction(
        REVERSED_VALUES,
        OBJECTIVE_VALUES,
        objective_std=REVERSED_VALUES,
        value_std=OBJECTIVE_VALUES,
        value_kind="score",
    )
    acquisition = ValueMaxUncertainty(weights=np.array([10.0]))
    np.testing.assert_array_equal(
        _scores(acquisition, prediction), OBJECTIVE_VALUES.ravel()
    )


def test_batch_expected_improvement_declared_channel():
    prediction = _two_channel_prediction(
        5.0 - OBJECTIVE_VALUES,
        1.0 + OBJECTIVE_VALUES,
        objective_std=np.full((4, 1), 0.01),
        value_std=np.full((4, 1), 0.01),
        objective_covariance=np.eye(4) * 1e-4,
        value_covariance=np.eye(4) * 1e-4,
        value_kind="objective",
    )
    archive = _archive_with_objectives([9.0])
    acquisition = ValueBatchExpectedImprovement(n_draws=64)
    result = acquisition.evaluate(
        np.zeros((4, 1)),
        prediction,
        archive,
        **acquisition_call_arguments(),
    )
    expected = BatchExpectedImprovement(n_draws=64).evaluate(
        np.zeros((4, 1)),
        SurrogatePrediction({"objective": prediction.channels["value"]}),
        archive,
        **acquisition_call_arguments(),
    )
    np.testing.assert_array_equal(result.scores, expected.scores)
    np.testing.assert_array_equal(
        result.artifacts["order"], expected.artifacts["order"]
    )
    np.testing.assert_allclose(result.artifacts["qei"], expected.artifacts["qei"])


def test_batch_expected_improvement_accepts_duck():
    prediction_channels = {
        "objective": PredictionChannel(np.array([[1.0], [2.0]]), np.ones((2, 1)))
    }

    class CompatiblePrediction:
        x = None
        value = np.array([[1.0], [2.0]])
        std = np.ones((2, 1))
        channels = prediction_channels

    result = BatchExpectedImprovement(n_draws=8).evaluate(
        np.zeros((2, 1)),
        CompatiblePrediction(),
        _archive_with_objectives([3.0]),
        **acquisition_call_arguments(),
    )
    np.testing.assert_array_equal(result.scores, [2.0, 1.0])


def test_part_reading_objectives_evaluates_inside_labels():
    prediction = _two_channel_prediction(
        OBJECTIVE_VALUES,
        REVERSED_VALUES,
        objective_kind="objective",
        value_kind="score",
        objective_std=STANDARD_DEVIATIONS * 0.3,
        value_std=STANDARD_DEVIATIONS * 0.3,
    )
    outer = OuterScoreAcquisition(ExpectedImprovement(reference=5.0))
    view = acquisition_base._reading_channel(prediction, "value")
    with acquisition_base._reading(outer, view):
        actual = _scores(outer, view)
    expected = _scores(
        ExpectedImprovement(reference=5.0),
        prediction.select_channel("objective"),
    )
    np.testing.assert_array_equal(actual, expected)


def test_batch_part_reading_objectives_evaluates_inside_labels():
    prediction = _two_channel_prediction(
        OBJECTIVE_VALUES,
        REVERSED_VALUES,
        objective_kind="objective",
        value_kind="score",
        objective_std=STANDARD_DEVIATIONS * 0.3,
        value_std=STANDARD_DEVIATIONS * 0.3,
    )
    outer = OuterScoreAcquisition(BatchExpectedImprovement(n_draws=64))
    view = acquisition_base._reading_channel(prediction, "value")
    archive = _archive_with_objectives([9.0])
    with acquisition_base._reading(outer, view):
        actual = _scores(outer, view, archive)
    expected = _scores(
        BatchExpectedImprovement(n_draws=64),
        prediction.select_channel("objective"),
        archive,
    )
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "make_acquisition",
    [
        lambda: ExpectedImprovement(),
        lambda: EHVIAcquisition(reference_point=np.array([9.0, 9.0])),
        lambda: SMSEGOAcquisition(reference_point=np.array([9.0, 9.0])),
        lambda: ParEGOAcquisition(),
    ],
)
def test_archive_part_inside_labels_prepares_and_scores(make_acquisition):
    prediction = _two_channel_prediction(
        np.hstack([OBJECTIVE_VALUES, OBJECTIVE_VALUES]),
        REVERSED_VALUES,
        objective_kind="objective",
        value_kind="score",
        objective_std=np.full((4, 2), 0.3),
        value_std=np.full((4, 1), 0.3),
    )
    archive = _archive_with_objectives([5.0, 5.0], [6.0, 6.0])
    part = make_acquisition()
    rng = np.random.default_rng(0)
    progress = acquisition_call_arguments()["progress"]
    expected = part.score(
        prediction.select_channel("objective"),
        part.prepare(archive, rng, progress=progress),
        rng,
    )
    outer = OuterScoreAcquisition(part, how="score")
    view = acquisition_base._reading_channel(prediction, "value")
    with acquisition_base._reading(outer, view):
        actual = _scores(outer, view, archive)
    np.testing.assert_allclose(actual, expected)


def test_part_with_kind_score_prediction_refused():
    prediction = _two_channel_prediction(
        OBJECTIVE_VALUES,
        OBJECTIVE_VALUES,
        objective_kind="score",
        objective_std=STANDARD_DEVIATIONS,
    )
    with pytest.raises(ConfigurationError) as refusal:
        ExpectedImprovement(reference=5.0).score(prediction, None)
    assert refusal.value.code == "prediction_kind_mismatch"


def test_composite_parts_receive_channel_under_objective():
    result = CompositeAcquisition({"value": MeanPrediction()}, sum).evaluate(
        np.zeros((4, 1)),
        _two_channel_prediction(OBJECTIVE_VALUES, REVERSED_VALUES),
        _archive_with_objectives(),
        prepared={"value": None},
        **acquisition_call_arguments(),
    )
    np.testing.assert_array_equal(result.scores, [-4.0, -3.0, -2.0, -1.0])


def test_composite_part_declaring_other_channel_refused():
    with pytest.raises(ConfigurationError) as refusal:
        CompositeAcquisition({"value": OwnEvaluateAcquisition()}, sum).evaluate(
            np.zeros((4, 1)),
            _two_channel_prediction(OBJECTIVE_VALUES, REVERSED_VALUES),
            _archive_with_objectives(),
            prepared={"value": None},
            **acquisition_call_arguments(),
        )
    assert refusal.value.code == "missing_acquisition_channel"


def test_win_rate_acquisition_reads_win_rate_channel():
    prediction = _two_channel_prediction(OBJECTIVE_VALUES, REVERSED_VALUES)
    prediction.channels["win_rate"] = PredictionChannel(REVERSED_VALUES)
    result = WinRateAcquisition().evaluate(
        np.zeros((4, 1)),
        prediction,
        _archive_with_objectives(),
        **acquisition_call_arguments(),
    )
    np.testing.assert_array_equal(result.scores, REVERSED_VALUES.ravel())


@pytest.mark.parametrize(
    "kind, expected",
    [
        ("batch_objective", [3.0]),
        ("batch_value", [0.0]),
        ("mean", [3.0]),
        ("wrapped_objective", [0.0]),
    ],
)
def test_wrappers_keep_bundled_evaluate_channel(checked_runtime, kind, expected):
    initial = [[-4.0], [-3.8], [-3.5], [-3.0]]
    manager = ContinuousChannelManager()
    parts = {
        "batch_objective": BatchExpectedImprovement(n_draws=64),
        "batch_value": ValueBatchExpectedImprovement(n_draws=64),
        "mean": MeanPrediction(),
        "wrapped_objective": ValueBatchExpectedImprovement(n_draws=64),
    }
    if kind == "wrapped_objective":
        outer = ObjectivePartWrapperAcquisition(parts[kind])
    else:
        outer = ValuePartWrapperAcquisition(parts[kind])
    np.testing.assert_array_equal(
        _run_strategy_requests(checked_runtime, "ib", outer, manager, initial=initial),
        expected,
    )


@pytest.mark.parametrize("strategy", ("ib", "ps", "gb"))
def test_declared_channel_decides_evaluated_candidate(checked_runtime, strategy):
    manager = ContinuousChannelManager()
    np.testing.assert_array_equal(
        _run_strategy_requests(checked_runtime, strategy, MeanPrediction(), manager),
        [3.0],
    )
    np.testing.assert_array_equal(
        _run_strategy_requests(
            checked_runtime, strategy, ValueMeanPrediction(), manager
        ),
        [0.0],
    )


def test_select_channel_in_score_evaluates_objective_candidate(
    checked_runtime,
):
    acquisition = SelectObjectiveMeanPrediction()
    np.testing.assert_array_equal(
        _run_strategy_requests(
            checked_runtime,
            "ib",
            acquisition,
            ContinuousChannelManager(),
        ),
        [3.0],
    )


def test_direction_length_skips_insensitive_acquisitions():
    standard_deviations = np.full((4, 1), 0.3)
    constraint_channel = PredictionChannel(
        np.hstack([OBJECTIVE_VALUES, REVERSED_VALUES]) - 2.5,
        np.hstack([standard_deviations, standard_deviations]),
        kind="constraint",
    )
    prediction = SurrogatePrediction(
        {
            "objective": PredictionChannel(OBJECTIVE_VALUES, standard_deviations),
            "g": constraint_channel,
        }
    )
    composite = CompositeAcquisition(
        {
            "objective": ExpectedImprovement(reference=5.0),
            "g": ProbabilityOfFeasibility(),
        },
        lambda scores: scores[0] * scores[1],
    )
    actual = _scores(composite, prediction, direction=[-1.0])
    np.testing.assert_array_equal(np.round(actual, 3), [3.99, 2.847, 0.095, 0.0])
    unprediction = _two_channel_prediction(
        OBJECTIVE_VALUES,
        REVERSED_VALUES,
        objective_std=standard_deviations,
        value_std=standard_deviations,
    )
    np.testing.assert_array_equal(
        _scores(MaxUncertainty(), unprediction, direction=[1.0, -1.0]),
        [0.3] * 4,
    )
