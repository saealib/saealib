"""An acquisition function reads the prediction quantity it declares."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pytest
from _support.component_fakes import TwoCandidatesAlgorithm, archive_from_rows
from _support.component_fixtures import FixedInitializer
from _support.surrogate_fixtures import acquisition_call_arguments

from saealib import (
    Optimizer,
    Problem,
    max_fe,
    standalone,
)
from saealib.acquisition import (
    EHVI,
    SMSEGO,
    AcquisitionFunction,
    AcquisitionResult,
    BatchExpectedImprovement,
    Composite,
    CORSDistance,
    ExpectedImprovement,
    LowerConfidenceBound,
    MaxUncertainty,
    MeanPrediction,
    ParEGO,
    ProbabilityOfFeasibility,
    WinRate,
)
from saealib.acquisition import base as acquisition_base
from saealib.evaluation_planner import TopK
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.population import Archive, PopulationAttribute
from saealib.strategy import (
    GenerationBased,
    IndividualBased,
    PreSelection,
)
from saealib.surrogate import (
    PredictedQuantity,
    Surrogate,
    SurrogatePrediction,
)
from saealib.surrogate.manager import Global
from saealib.surrogate.training_set import ArchiveObjective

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


def _prediction_quantity(values, std=None, kind=None, covariance=None):
    array = np.asarray(values, dtype=float)
    if array.ndim != 2:
        array = array.reshape(-1, 1)
    error = None if std is None else np.asarray(std, dtype=float)
    if error is not None and error.ndim != 2:
        error = error.reshape(-1, 1)
    return PredictedQuantity(array, error, covariance=covariance, kind=kind)


def _two_quantity_prediction(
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
            "objective": _prediction_quantity(
                objective, objective_std, objective_kind, objective_covariance
            ),
            "value": _prediction_quantity(
                value, value_std, value_kind, value_covariance
            ),
        }
    )


def _scores(acquisition, prediction, archive=None, **options):
    archive = _archive_with_objectives() if archive is None else archive
    candidates = np.zeros((len(prediction.value), 1))
    with standalone(acquisition, decision_count=0):
        return acquisition.evaluate(
            candidates, prediction, archive, **acquisition_call_arguments(), **options
        ).scores


class ValueMeanPrediction(MeanPrediction):
    quantities = ("value",)


class ClippedValueMeanPrediction(MeanPrediction):
    quantities = ("value",)
    accepts = ("objective", "score")
    requires_uncertainty = False

    def score(self, prediction, reference=None, rng=None):
        clipped = SurrogatePrediction.objective(np.clip(prediction.value, 0.0, 3.0))
        return super().score(clipped, reference, rng)


class KindlessObjectiveMeanPrediction(MeanPrediction):
    quantities = ("objective",)
    accepts = ("objective", "score")
    requires_uncertainty = False

    def score(self, prediction, reference=None, rng=None):
        built = SurrogatePrediction.objective(np.minimum(prediction.value, 3.0))
        return super().score(built, reference, rng)


class KindlessPartMeanPrediction(MeanPrediction):
    quantities = ("objective",)
    accepts = ("objective", "score")
    requires_uncertainty = False

    def __init__(self):
        super().__init__()
        self.part = MeanPrediction()

    def score(self, prediction, reference=None, rng=None):
        built = SurrogatePrediction.objective(np.minimum(prediction.value, 3.0))
        return self.part.score(built, reference, rng)


class SelectObjectiveMeanPrediction(MeanPrediction):
    quantities = ("value",)
    accepts = ("objective", "score")
    requires_uncertainty = False

    def score(self, prediction, reference=None, rng=None):
        return super().score(prediction.select_quantity("objective"), reference, rng)


class SelectValueMeanPrediction(MeanPrediction):
    quantities = ("value",)
    accepts = ("objective", "score")
    requires_uncertainty = False

    def score(self, prediction, reference=None, rng=None):
        return super().score(prediction.select_quantity("value"), reference, rng)


class KeptPartMeanPrediction(MeanPrediction):
    quantities = ("value",)
    accepts = ("objective", "score")
    requires_uncertainty = False

    def __init__(self):
        super().__init__()
        self.part = MeanPrediction()

    def score(self, prediction, reference=None, rng=None):
        quantity = PredictedQuantity(
            prediction.quantities["objective"].value, kind="objective"
        )
        return self.part.score(
            SurrogatePrediction({"objective": quantity}), reference, rng
        )


class QuantityNameRecordingMeanPrediction(MeanPrediction):
    quantities = ("value",)
    accepts = ("objective", "score")
    requires_uncertainty = False

    def __init__(self):
        super().__init__()
        self.seen = []

    def score(self, prediction, reference=None, rng=None):
        self.seen.append(sorted(prediction.quantities))
        return (
            prediction.value[:, 0] * 1000.0
            + prediction.quantities["objective"].value[:, 0]
        )


class ReadingOtherPredictionMeanPrediction(MeanPrediction):
    quantities = ("value",)
    accepts = ("objective", "score")
    requires_uncertainty = False

    def __init__(self, other):
        super().__init__()
        self.other = other

    def score(self, prediction, reference=None, rng=None):
        return self.other.value[:, 0] + 0.0 * prediction.value[:, 0]


class ValueLowerConfidenceBound(LowerConfidenceBound):
    quantities = ("value",)


class SelectObjectiveLowerConfidenceBound(LowerConfidenceBound):
    quantities = ("value",)
    accepts = ("objective", "score")
    requires_uncertainty = True

    def score(self, prediction, reference=None, rng=None):
        return super().score(prediction.select_quantity("objective"), reference, rng)


class SelectValueLowerConfidenceBound(LowerConfidenceBound):
    quantities = ("value",)
    accepts = ("objective", "score")
    requires_uncertainty = True

    def score(self, prediction, reference=None, rng=None):
        return super().score(prediction.select_quantity("value"), reference, rng)


class ValueExpectedImprovement(ExpectedImprovement):
    quantities = ("value",)
    accepts = ("objective", "score")


class ScoreExpectedImprovement(ExpectedImprovement):
    quantities = ("objective",)
    accepts = ("score",)
    requires_uncertainty = True

    def score(self, prediction, reference=None, rng=None):
        return prediction.value[:, 0] * self.direction[0]


class ValueMaxUncertainty(MaxUncertainty):
    quantities = ("value",)
    accepts = ("objective", "score")


class SelectValueMaxUncertainty(MaxUncertainty):
    quantities = ("value",)
    accepts = ("objective", "score")
    requires_uncertainty = True

    def score(self, prediction, reference=None, rng=None):
        return super().score(prediction.select_quantity("value"), reference, rng)


class ValueBatchExpectedImprovement(BatchExpectedImprovement):
    quantities = ("value",)
    accepts = ("objective",)


class ForwardingValueMeanPrediction(MeanPrediction):
    quantities = ("value",)
    accepts = ("objective",)
    requires_uncertainty = False

    def evaluate(
        self,
        candidates_x,
        prediction,
        archive,
        rng=None,
        *,
        prepared=acquisition_base._UNSET,
        direction=None,
    ):
        return super().evaluate(
            candidates_x,
            prediction,
            archive,
            rng,
            prepared=prepared,
            direction=direction,
        )


class ForwardingValueCORSDistance(CORSDistance):
    quantities = ("value",)
    accepts = ("objective",)
    requires_uncertainty = False

    def evaluate(
        self,
        candidates_x,
        prediction,
        archive,
        rng=None,
        *,
        prepared=acquisition_base._UNSET,
        direction=None,
    ):
        return super().evaluate(
            candidates_x,
            prediction,
            archive,
            rng,
            prepared=prepared,
            direction=direction,
        )


class OwnEvaluateAcquisition(AcquisitionFunction):
    quantities = ("value",)
    accepts = ("objective",)
    requires_uncertainty = False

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
        return AcquisitionResult(scores=prediction.value[:, 0].copy())


class OuterScoreAcquisition(AcquisitionFunction):
    quantities = ("value",)
    accepts = ("score",)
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
        direction=None,
    ):
        if self.how == "evaluate":
            return self.part.evaluate(candidates_x, prediction, archive, rng)
        reference = self.part.prepare(archive, rng)
        return AcquisitionResult(
            scores=self.part.score(
                prediction.select_quantity("objective"), reference, rng
            )
        )


class ValuePartWrapperAcquisition(AcquisitionFunction):
    quantities = ("value",)
    accepts = ("objective",)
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
        direction=None,
    ):
        return self.part.evaluate(candidates_x, prediction, archive, rng)


class ObjectivePartWrapperAcquisition(ValuePartWrapperAcquisition):
    quantities = ("objective",)


class ContinuousQuantitySurrogate(Surrogate):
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
                "objective": PredictedQuantity(
                    5.0 - x, std, covariance=covariance, kind="objective"
                ),
                "value": PredictedQuantity(
                    1.0 + x, std, covariance=covariance, kind="objective"
                ),
            },
            x=x,
        )


class ContinuousQuantityManager(Global):
    predicts = {"objective": "objective", "value": "objective"}  # noqa: RUF012
    provides_uncertainty = {  # noqa: RUF012
        "objective": True,
        "value": True,
    }

    def __init__(self):
        super().__init__(ContinuousQuantitySurrogate(), ArchiveObjective())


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
        component = IndividualBased(0.25, evaluation_planner=TopK(1), **keywords)
    elif strategy == "ps":
        component = PreSelection(4, 1, **keywords)
    else:
        component = GenerationBased(1, evaluation_planner=TopK(1), **keywords)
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


def test_declared_quantity_objective_kind():
    prediction = _two_quantity_prediction(
        REVERSED_VALUES * 9,
        OBJECTIVE_VALUES,
        objective_kind="score",
    )
    np.testing.assert_array_equal(
        _scores(ValueMeanPrediction(), prediction),
        [-1.0, -2.0, -3.0, -4.0],
    )


def test_declared_quantity_score_kind():
    prediction = _two_quantity_prediction(
        REVERSED_VALUES * 9,
        OBJECTIVE_VALUES,
        value_kind="score",
    )
    np.testing.assert_array_equal(
        _scores(ValueMeanPrediction(), prediction),
        [1.0, 2.0, 3.0, 4.0],
    )


def test_weights_do_not_apply_to_score_quantity():
    prediction = _two_quantity_prediction(
        REVERSED_VALUES * 9,
        OBJECTIVE_VALUES,
        value_kind="score",
    )
    np.testing.assert_array_equal(
        _scores(ValueMeanPrediction(weights=WEIGHT_TWO), prediction),
        [1.0, 2.0, 3.0, 4.0],
    )


def test_weights_apply_to_objective_quantity():
    prediction = _two_quantity_prediction(
        REVERSED_VALUES * 9,
        OBJECTIVE_VALUES,
        value_kind="objective",
    )
    np.testing.assert_array_equal(
        _scores(ValueMeanPrediction(weights=WEIGHT_TWO), prediction),
        [-2.0, -4.0, -6.0, -8.0],
    )


def test_clipped_labels_in_score_stay_larger_better():
    prediction = _two_quantity_prediction(
        REVERSED_VALUES * 9,
        OBJECTIVE_VALUES,
        value_kind="score",
    )
    acquisition = ClippedValueMeanPrediction(weights=WEIGHT_TWO)
    np.testing.assert_array_equal(
        _scores(acquisition, prediction), [1.0, 2.0, 3.0, 3.0]
    )


def test_kindless_prediction_uses_evaluated_kind():
    prediction = _two_quantity_prediction(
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
    prediction = _two_quantity_prediction(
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
    prediction = _two_quantity_prediction(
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
    prediction = _two_quantity_prediction(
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
    prediction = _two_quantity_prediction(
        OBJECTIVE_VALUES,
        REVERSED_VALUES,
        objective_kind="objective",
        value_kind="score",
    )
    np.testing.assert_array_equal(
        _scores(KeptPartMeanPrediction(), prediction),
        [-1.0, -2.0, -3.0, -4.0],
    )


def test_quantity_names_and_original_prediction_unchanged():
    prediction = _two_quantity_prediction(REVERSED_VALUES * 9, OBJECTIVE_VALUES)
    acquisition = QuantityNameRecordingMeanPrediction()
    np.testing.assert_array_equal(
        _scores(acquisition, prediction), [1036.0, 2027.0, 3018.0, 4009.0]
    )
    assert acquisition.seen == [["objective", "value"]]
    np.testing.assert_array_equal(prediction.value.ravel(), [36.0, 27.0, 18.0, 9.0])


def test_reading_another_prediction_uses_its_objective():
    other = _two_quantity_prediction(REVERSED_VALUES * 100, OBJECTIVE_VALUES)
    prediction = _two_quantity_prediction(REVERSED_VALUES * 9, OBJECTIVE_VALUES)
    acquisition = ReadingOtherPredictionMeanPrediction(other)
    np.testing.assert_array_equal(
        _scores(acquisition, prediction),
        [400.0, 300.0, 200.0, 100.0],
    )


def test_direct_score_reads_given_prediction():
    acquisition = ValueMeanPrediction()
    prediction = _two_quantity_prediction(
        [100.0] * 4, REVERSED_VALUES, value_kind="score"
    )
    np.testing.assert_array_equal(acquisition.score(prediction), [-100.0] * 4)
    with pytest.raises(KeyError, match="objective"):
        acquisition.score(
            SurrogatePrediction(
                {"value": PredictedQuantity(REVERSED_VALUES, kind="score")}
            )
        )


def test_direction_length_checks_declared_quantity():
    prediction = _two_quantity_prediction([[10.0], [20.0]], [[1.0, 2.0], [3.0, 4.0]])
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
    prediction = _two_quantity_prediction([[10.0], [20.0]], [[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValidationError, match="2 columns"):
        _scores(acquisition_class(), prediction, direction=[1.0])
    np.testing.assert_array_equal(
        _scores(acquisition_class(), prediction, direction=[1.0, -1.0]),
        [-1.0, -1.0],
    )


def test_user_own_evaluate_not_checked_for_direction_length():
    prediction = _two_quantity_prediction([[10.0], [20.0]], [[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_array_equal(
        _scores(OwnEvaluateAcquisition(), prediction, direction=[1.0]),
        [10.0, 20.0],
    )


def test_missing_declared_quantity_refused():
    with pytest.raises(ConfigurationError) as refusal:
        _scores(ValueMeanPrediction(), SurrogatePrediction.objective(OBJECTIVE_VALUES))
    assert refusal.value.code == "missing_acquisition_quantity"


def test_batch_missing_declared_quantity_refused():
    acquisition = ValueBatchExpectedImprovement(n_draws=8)
    prediction = SurrogatePrediction(
        {"objective": PredictedQuantity(OBJECTIVE_VALUES, STANDARD_DEVIATIONS)}
    )
    with pytest.raises(ConfigurationError) as refusal:
        _scores(acquisition, prediction)
    assert refusal.value.code == "missing_acquisition_quantity"


def test_declared_lower_confidence_bound_quantity():
    prediction = _two_quantity_prediction(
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
    prediction = _two_quantity_prediction(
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


def test_declared_expected_improvement_quantity():
    prediction = _two_quantity_prediction(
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


def test_expected_improvement_refuses_score_quantity():
    prediction = _two_quantity_prediction(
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
    prediction = _two_quantity_prediction(
        OBJECTIVE_VALUES, OBJECTIVE_VALUES, objective_kind="score"
    )
    acquisition = ScoreExpectedImprovement(reference=0.0)
    np.testing.assert_array_equal(
        _scores(acquisition, prediction), [1.0, 2.0, 3.0, 4.0]
    )


def test_max_uncertainty_declared_quantity():
    prediction = _two_quantity_prediction(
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


def test_uncertainty_weights_not_applied_to_score_quantity():
    prediction = _two_quantity_prediction(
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


def test_batch_expected_improvement_declared_quantity():
    prediction = _two_quantity_prediction(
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
        SurrogatePrediction({"objective": prediction.quantities["value"]}),
        archive,
        **acquisition_call_arguments(),
    )
    np.testing.assert_array_equal(result.scores, expected.scores)
    np.testing.assert_array_equal(
        result.artifacts["order"], expected.artifacts["order"]
    )
    np.testing.assert_allclose(result.artifacts["qei"], expected.artifacts["qei"])


def test_batch_expected_improvement_accepts_duck():
    prediction_quantities = {
        "objective": PredictedQuantity(np.array([[1.0], [2.0]]), np.ones((2, 1)))
    }

    class CompatiblePrediction:
        x = None
        value = np.array([[1.0], [2.0]])
        std = np.ones((2, 1))
        quantities = prediction_quantities

    result = BatchExpectedImprovement(n_draws=8).evaluate(
        np.zeros((2, 1)),
        CompatiblePrediction(),
        _archive_with_objectives([3.0]),
        **acquisition_call_arguments(),
    )
    np.testing.assert_array_equal(result.scores, [2.0, 1.0])


def test_part_reading_objectives_evaluates_inside_labels():
    prediction = _two_quantity_prediction(
        OBJECTIVE_VALUES,
        REVERSED_VALUES,
        objective_kind="objective",
        value_kind="score",
        objective_std=STANDARD_DEVIATIONS * 0.3,
        value_std=STANDARD_DEVIATIONS * 0.3,
    )
    outer = OuterScoreAcquisition(ExpectedImprovement(reference=5.0))
    view = acquisition_base._reading_quantity(prediction, "value")
    with acquisition_base._reading(outer, view):
        actual = _scores(outer, view)
    expected = _scores(
        ExpectedImprovement(reference=5.0),
        prediction.select_quantity("objective"),
    )
    np.testing.assert_array_equal(actual, expected)


def test_batch_part_reading_objectives_evaluates_inside_labels():
    prediction = _two_quantity_prediction(
        OBJECTIVE_VALUES,
        REVERSED_VALUES,
        objective_kind="objective",
        value_kind="score",
        objective_std=STANDARD_DEVIATIONS * 0.3,
        value_std=STANDARD_DEVIATIONS * 0.3,
    )
    outer = OuterScoreAcquisition(BatchExpectedImprovement(n_draws=64))
    view = acquisition_base._reading_quantity(prediction, "value")
    archive = _archive_with_objectives([9.0])
    with acquisition_base._reading(outer, view):
        actual = _scores(outer, view, archive)
    expected = _scores(
        BatchExpectedImprovement(n_draws=64),
        prediction.select_quantity("objective"),
        archive,
    )
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "make_acquisition",
    [
        lambda: ExpectedImprovement(),
        lambda: EHVI(reference_point=np.array([9.0, 9.0])),
        lambda: SMSEGO(reference_point=np.array([9.0, 9.0])),
        lambda: ParEGO(),
    ],
)
def test_archive_part_inside_labels_prepares_and_scores(make_acquisition):
    prediction = _two_quantity_prediction(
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
    expected = part.score(
        prediction.select_quantity("objective"),
        part.prepare(archive, rng),
        rng,
    )
    outer = OuterScoreAcquisition(part, how="score")
    view = acquisition_base._reading_quantity(prediction, "value")
    with acquisition_base._reading(outer, view):
        actual = _scores(outer, view, archive)
    np.testing.assert_allclose(actual, expected)


def test_part_with_kind_score_prediction_refused():
    prediction = _two_quantity_prediction(
        OBJECTIVE_VALUES,
        OBJECTIVE_VALUES,
        objective_kind="score",
        objective_std=STANDARD_DEVIATIONS,
    )
    with pytest.raises(ConfigurationError) as refusal:
        ExpectedImprovement(reference=5.0).score(prediction, None)
    assert refusal.value.code == "prediction_kind_mismatch"


def test_composite_parts_receive_quantity_under_objective():
    result = Composite({"value": MeanPrediction()}, sum).evaluate(
        np.zeros((4, 1)),
        _two_quantity_prediction(OBJECTIVE_VALUES, REVERSED_VALUES),
        _archive_with_objectives(),
        prepared={"value": None},
        **acquisition_call_arguments(),
    )
    np.testing.assert_array_equal(result.scores, [-4.0, -3.0, -2.0, -1.0])


def test_composite_part_declaring_other_quantity_refused():
    with pytest.raises(ConfigurationError) as refusal:
        Composite({"value": OwnEvaluateAcquisition()}, sum).evaluate(
            np.zeros((4, 1)),
            _two_quantity_prediction(OBJECTIVE_VALUES, REVERSED_VALUES),
            _archive_with_objectives(),
            prepared={"value": None},
            **acquisition_call_arguments(),
        )
    assert refusal.value.code == "missing_acquisition_quantity"


def test_win_rate_acquisition_reads_win_rate_quantity():
    prediction = _two_quantity_prediction(OBJECTIVE_VALUES, REVERSED_VALUES)
    prediction.quantities["win_rate"] = PredictedQuantity(REVERSED_VALUES)
    result = WinRate().evaluate(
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
def test_wrappers_keep_bundled_evaluate_quantity(checked_runtime, kind, expected):
    initial = [[-4.0], [-3.8], [-3.5], [-3.0]]
    manager = ContinuousQuantityManager()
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
def test_declared_quantity_decides_evaluated_candidate(checked_runtime, strategy):
    manager = ContinuousQuantityManager()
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


def test_select_quantity_in_score_evaluates_objective_candidate(
    checked_runtime,
):
    acquisition = SelectObjectiveMeanPrediction()
    np.testing.assert_array_equal(
        _run_strategy_requests(
            checked_runtime,
            "ib",
            acquisition,
            ContinuousQuantityManager(),
        ),
        [3.0],
    )


def test_direction_length_skips_insensitive_acquisitions():
    standard_deviations = np.full((4, 1), 0.3)
    constraint_quantity = PredictedQuantity(
        np.hstack([OBJECTIVE_VALUES, REVERSED_VALUES]) - 2.5,
        np.hstack([standard_deviations, standard_deviations]),
        kind="constraint",
    )
    prediction = SurrogatePrediction(
        {
            "objective": PredictedQuantity(OBJECTIVE_VALUES, standard_deviations),
            "g": constraint_quantity,
        }
    )
    composite = Composite(
        {
            "objective": ExpectedImprovement(reference=5.0),
            "g": ProbabilityOfFeasibility(),
        },
        lambda scores: scores[0] * scores[1],
    )
    actual = _scores(composite, prediction, direction=[-1.0])
    np.testing.assert_array_equal(np.round(actual, 3), [3.99, 2.847, 0.095, 0.0])
    unprediction = _two_quantity_prediction(
        OBJECTIVE_VALUES,
        REVERSED_VALUES,
        objective_std=standard_deviations,
        value_std=standard_deviations,
    )
    np.testing.assert_array_equal(
        _scores(MaxUncertainty(), unprediction, direction=[1.0, -1.0]),
        [0.3] * 4,
    )
