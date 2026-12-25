"""An acquisition function reads the prediction channel it declares."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, ClassVar

import numpy as np
import pytest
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
    ExpectedImprovement,
    LowerConfidenceBound,
    MaxUncertainty,
    MeanPrediction,
    WinRateAcquisition,
)
from saealib.algorithms.base import Algorithm
from saealib.exceptions import ConfigurationError
from saealib.feedback import TrueOnlyFeedback
from saealib.planning import TopKEvaluation
from saealib.population import Archive, PopulationAttribute
from saealib.surrogate import (
    ArchiveObjectiveSet,
    GlobalSurrogateManager,
    PredictionChannel,
    Surrogate,
    SurrogatePrediction,
)

V = np.array([[1.0], [2.0], [3.0], [4.0]])
W = np.array([[4.0], [3.0], [2.0], [1.0]])
STD = np.array([[0.5], [1.0], [1.5], [2.0]])


def _archive(*input_rows: list[float]) -> Archive:
    rows = list(input_rows) if input_rows else [[0.0]]
    attributes = [
        PopulationAttribute("x", float, (1,)),
        PopulationAttribute("f", float, (len(rows[0]),)),
    ]
    archive = Archive(attributes, init_capacity=len(rows) + 2)
    for index, row in enumerate(rows):
        archive.add(x=np.array([float(index)]), f=np.asarray(row, dtype=float))
    return archive


def _math(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    return array if array.ndim == 2 else array.reshape(-1, 1)


def _prediction(
    objective: Any,
    value: Any,
    *,
    objective_kind: str | None = None,
    value_kind: str | None = None,
    objective_std: Any = None,
    value_std: Any = None,
    objective_covariance: Any = None,
    value_covariance: Any = None,
) -> SurrogatePrediction:
    return SurrogatePrediction(
        {
            "objective": PredictionChannel(
                _math(objective),
                None if objective_std is None else _math(objective_std),
                covariance=objective_covariance,
                kind=objective_kind,
            ),
            "value": PredictionChannel(
                _math(value),
                None if value_std is None else _math(value_std),
                covariance=value_covariance,
                kind=value_kind,
            ),
        }
    )


def _scores(
    acquisition: Any,
    prediction: Any,
    archive: Archive | None = None,
    **options: Any,
) -> np.ndarray:
    if archive is None:
        archive = _archive()
    count = next(iter(prediction.channels.values())).value.shape[0]
    return acquisition.evaluate(
        np.zeros((count, 1)),
        prediction,
        archive,
        **acquisition_call_arguments(),
        **options,
    ).scores


def _declared(base: type, channel: str = "value", **attributes: Any) -> type:
    return type(
        "Declared",
        (base,),
        {
            "channel": channel,
            "reads": ("objective", "score"),
            "requires_uncertainty": getattr(base, "requires_uncertainty", False),
            **attributes,
        },
    )


def test_inherited_scoring_reads_the_declared_channel() -> None:
    objective_only = _declared(MeanPrediction)()
    np.testing.assert_array_equal(
        _scores(objective_only, _prediction(W * 9, V, objective_kind="score")),
        [-1.0, -2.0, -3.0, -4.0],
    )
    score_channel = _declared(MeanPrediction)()
    np.testing.assert_array_equal(
        _scores(score_channel, _prediction(W * 9, V, value_kind="score")),
        [1.0, 2.0, 3.0, 4.0],
    )


def test_weights_do_not_apply_to_a_declared_score_channel() -> None:
    acquisition = _declared(MeanPrediction)(weights=np.array([2.0]))
    prediction = _prediction(W * 9, V, value_kind="score")
    np.testing.assert_array_equal(
        _scores(acquisition, prediction), [1.0, 2.0, 3.0, 4.0]
    )


def test_weights_apply_to_a_declared_objective_channel() -> None:
    acquisition = _declared(MeanPrediction)(weights=np.array([2.0]))
    prediction = _prediction(W * 9, V, value_kind="objective")
    np.testing.assert_array_equal(
        _scores(acquisition, prediction), [-2.0, -4.0, -6.0, -8.0]
    )


def test_a_passed_direction_counts_the_columns_of_the_read_channel() -> None:
    class Capture(MeanPrediction):
        channel = "value"
        reads = ("objective", "score")
        requires_uncertainty = False

        def __init__(self) -> None:
            super().__init__()
            self.view = None

        def score(self, prediction, reference=None, rng=None):
            self.view = prediction
            return super().score(prediction, reference, rng)

    prediction = _prediction(
        [[10.0], [20.0]],
        [[1.0, 2.0], [3.0, 4.0]],
    )
    capture = Capture()
    _scores(capture, prediction)
    assert capture.view is not None
    np.testing.assert_array_equal(
        _scores(capture, capture.view, direction=[1.0, -1.0]),
        [-1.0, -1.0],
    )


def test_uncertainty_weights_do_not_apply_to_a_declared_score_channel() -> None:
    acquisition = _declared(MaxUncertainty)(weights=np.array([10.0]))
    prediction = _prediction(W, V, objective_std=W, value_std=V, value_kind="score")
    np.testing.assert_array_equal(
        _scores(acquisition, prediction), [1.0, 2.0, 3.0, 4.0]
    )


@pytest.mark.parametrize("base", (MeanPrediction, MaxUncertainty))
def test_select_channel_inside_score_points_at_objective_as_before(base: Any) -> None:
    class Select(MeanPrediction):
        channel = "value"
        reads = ("objective", "score")
        requires_uncertainty = base is MaxUncertainty

        def __init__(self) -> None:
            if base is MaxUncertainty:
                MaxUncertainty.__init__(self, weights=np.array([2.0]))
            else:
                MeanPrediction.__init__(self, weights=np.array([2.0]))

        def score(self, prediction, reference=None, rng=None):
            return super().score(prediction.select_channel("value"), reference, rng)

    std = W if base is MaxUncertainty else None
    prediction = _prediction(
        V,
        V,
        objective_kind="score",
        value_kind="score",
        objective_std=std,
        value_std=std,
    )
    np.testing.assert_array_equal(_scores(Select(), prediction), [1.0, 2.0, 3.0, 4.0])


def test_a_built_objective_prediction_inside_score_points_at_objective() -> None:
    class Clipped(MeanPrediction):
        channel = "value"
        reads = ("objective", "score")
        requires_uncertainty = False

        def score(self, prediction, reference=None, rng=None):
            clipped = SurrogatePrediction.objective(np.clip(prediction.value, 0.0, 3.0))
            return super().score(clipped, reference, rng)

    prediction = _prediction(W * 9, V, value_kind="score")
    np.testing.assert_array_equal(_scores(Clipped(), prediction), [1.0, 2.0, 3.0, 3.0])
    weighted = _declared(Clipped, channel="value")(weights=np.array([2.0]))
    np.testing.assert_array_equal(_scores(weighted, prediction), [2.0, 4.0, 6.0, 6.0])


def test_a_declared_channel_leaves_the_channel_names_and_the_original_prediction() -> (
    None
):
    seen: list[list[str]] = []

    class Look(MeanPrediction):
        channel = "value"
        reads = ("objective", "score")
        requires_uncertainty = False

        def score(self, prediction, reference=None, rng=None):
            seen.append(sorted(prediction.channels))
            combined = (
                prediction.value[:, 0] * 1000.0
                + prediction.channels["objective"].value[:, 0]
            )
            return combined

    prediction = _prediction(W * 9, V)
    np.testing.assert_array_equal(
        _scores(Look(), prediction), [1036.0, 2027.0, 3018.0, 4009.0]
    )
    assert seen == [["objective", "value"]]
    np.testing.assert_array_equal(prediction.value.ravel(), [36.0, 27.0, 18.0, 9.0])


def test_reading_another_prediction_uses_its_own_objective_channel() -> None:
    other = _prediction(W * 100, V)

    class Other(MeanPrediction):
        channel = "value"
        reads = ("objective", "score")
        requires_uncertainty = False

        def score(self, prediction, reference=None, rng=None):
            return other.value[:, 0] + 0.0 * prediction.value[:, 0]

    np.testing.assert_array_equal(
        _scores(Other(), _prediction(W * 9, V)),
        [400.0, 300.0, 200.0, 100.0],
    )


def test_an_inner_evaluate_on_another_prediction_uses_its_own_channel() -> None:
    inner_prediction = _prediction(W * 9, W)
    archive = _archive()

    class Inner(MeanPrediction):
        channel = "value"
        reads = ("objective", "score")
        requires_uncertainty = False

        def __init__(self) -> None:
            super().__init__()
            self.nested = False

        def score(self, prediction, reference=None, rng=None):
            if not self.nested:
                self.nested = True
                try:
                    return self.evaluate(
                        np.zeros((4, 1)),
                        inner_prediction,
                        archive,
                        **acquisition_call_arguments(),
                    ).scores
                finally:
                    self.nested = False
            return super().score(prediction, reference, rng)

    np.testing.assert_array_equal(
        _scores(Inner(), _prediction(W * 9, V)), [-4.0, -3.0, -2.0, -1.0]
    )


def test_an_inner_evaluate_mixes_no_direction_or_columns_from_the_outer_call() -> None:
    inner = _prediction([8.0, 2.0], [3.0, 5.0])
    archive = _archive()

    class Inner(MeanPrediction):
        channel = "value"
        reads = ("objective", "score")
        requires_uncertainty = False

        def __init__(self) -> None:
            super().__init__()
            self.nested = False

        def score(self, prediction, reference=None, rng=None):
            if not self.nested:
                self.nested = True
                try:
                    return self.evaluate(
                        np.zeros((2, 1)),
                        inner,
                        archive,
                        **acquisition_call_arguments(),
                    ).scores
                finally:
                    self.nested = False
            return super().score(prediction, reference, rng)

    outer = _prediction(
        [7.0, 6.0], [5.0, 4.0], objective_kind="score", value_kind="score"
    )
    np.testing.assert_array_equal(_scores(Inner(), outer), [-3.0, -5.0])


def test_a_nested_evaluate_restores_the_outer_channel_and_direction() -> None:
    archive = _archive()
    helper_prediction = SurrogatePrediction.objective(W * 9)

    class Helper(MeanPrediction):
        reads = ("objective", "score")
        requires_uncertainty = False

    class Outer(MeanPrediction):
        channel = "value"
        reads = ("objective", "score")
        requires_uncertainty = False

        def __init__(self) -> None:
            super().__init__()
            self.helper = Helper()
            self.called = False

        def score(self, prediction, reference=None, rng=None):
            if not self.called:
                self.called = True
                try:
                    self.helper.evaluate(
                        np.zeros((4, 1)),
                        helper_prediction,
                        archive,
                        **acquisition_call_arguments(),
                    )
                finally:
                    self.called = False
            return super().score(prediction, reference, rng)

    prediction = _prediction(W * 9, V, value_kind="score")
    np.testing.assert_array_equal(_scores(Outer(), prediction), [1.0, 2.0, 3.0, 4.0])


def test_a_direct_score_reentry_reads_the_prediction_it_is_given() -> None:
    archive = _archive()
    holder: dict[str, Any] = {}

    class Inner(MeanPrediction):
        reads = ("objective", "score")
        requires_uncertainty = False

        def score(self, prediction, reference=None, rng=None):
            return holder["outer"].score(prediction, reference, rng)

    class Outer(MeanPrediction):
        channel = "value"
        reads = ("objective", "score")
        requires_uncertainty = False

        def __init__(self) -> None:
            super().__init__()
            self.inner = Inner()
            self.reentering = False

        def score(self, prediction, reference=None, rng=None):
            if not self.reentering:
                self.reentering = True
                try:
                    objective = SurrogatePrediction.objective(np.array([[3.0], [4.0]]))
                    return self.inner.evaluate(
                        np.zeros((2, 1)),
                        objective,
                        archive,
                        **acquisition_call_arguments(),
                    ).scores
                finally:
                    self.reentering = False
            return super().score(prediction, reference, rng)

    outer = Outer()
    holder["outer"] = outer
    np.testing.assert_array_equal(
        _scores(outer, _prediction([[7.0], [6.0]], [[5.0], [4.0]], value_kind="score")),
        [-3.0, -4.0],
    )


def test_a_thread_reads_the_declared_channel_of_its_prediction() -> None:
    class Threaded(MeanPrediction):
        channel = "value"
        reads = ("objective", "score")
        requires_uncertainty = False

        def score(self, prediction, reference=None, rng=None):
            with ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(super().score, prediction, reference, rng).result()

    prediction = _prediction(W * 9, V)
    np.testing.assert_array_equal(
        _scores(Threaded(), prediction), [-1.0, -2.0, -3.0, -4.0]
    )


def test_a_declared_uncertainty_channel_supplies_lcb_mean_and_std() -> None:
    acquisition = _declared(LowerConfidenceBound)(kappa=1.0)
    prediction = _prediction(
        [100.0, 200.0, 300.0, 400.0],
        V,
        objective_std=[1.0, 1.0, 1.0, 1.0],
        value_std=STD,
    )
    expected = -np.asarray(V - STD).ravel()
    np.testing.assert_allclose(_scores(acquisition, prediction), expected)


def test_an_expected_improvement_subclass_scores_its_declared_channel() -> None:
    acquisition = _declared(ExpectedImprovement)(reference=0.0)
    prediction = _prediction(
        [10.0, 20.0, 30.0],
        [-1.0, 0.0, 1.0],
        objective_std=[1.0, 1.0, 1.0],
        value_std=[0.5, 1.0, 2.0],
    )
    expected = (
        ExpectedImprovement(reference=0.0)
        .evaluate(
            np.zeros((3, 1)),
            SurrogatePrediction.objective(
                np.array([[-1.0], [0.0], [1.0]]),
                np.array([[0.5], [1.0], [2.0]]),
            ),
            None,
            **acquisition_call_arguments(),
        )
        .scores
    )
    np.testing.assert_allclose(_scores(acquisition, prediction), expected)


class _JointChannels(Surrogate):
    """Predict objective and value channels with their own covariances."""

    default_transform: ClassVar = {"x": None}

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        del train_x, train_y

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        x = np.asarray(test_x, dtype=float)
        rows = len(x)
        return SurrogatePrediction(
            {
                "objective": PredictionChannel(
                    2.0 - x,
                    np.full((rows, 1), 0.1),
                    covariance=np.eye(rows) * 0.01,
                    kind="objective",
                ),
                "value": PredictionChannel(
                    1.0 + x,
                    np.full((rows, 1), 0.1),
                    covariance=np.eye(rows) * 0.01,
                    kind="objective",
                ),
            },
            x=x,
        )


class _JointManager(GlobalSurrogateManager):
    predicts = {  # noqa: RUF012
        "objective": "objective",
        "value": "objective",
    }
    provides_uncertainty = {  # noqa: RUF012
        "objective": True,
        "value": True,
    }

    def __init__(self) -> None:
        super().__init__(_JointChannels(), ArchiveObjectiveSet())


class _DeclaredBatch(BatchExpectedImprovement):
    channel = "value"
    reads = ("objective",)
    requires_uncertainty = True

    def __init__(self) -> None:
        super().__init__(n_draws=64)
        self.seen: list[tuple[list[float], list[float]]] = []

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
        self.seen.append(
            (
                prediction.value[:, 0].tolist(),
                prediction.channels["objective"].value[:, 0].tolist(),
            )
        )
        return super().evaluate(
            candidates_x,
            prediction,
            archive,
            rng,
            prepared=prepared,
            progress=progress,
            direction=direction,
        )


def test_a_batch_expected_improvement_subclass_reads_the_declared_channel(
    checked_runtime: Any,
) -> None:
    requested: list[float] = []

    def func(x: Any) -> float:
        requested.append(float(np.asarray(x, dtype=float)[0]))
        return float(np.asarray(x, dtype=float)[0] ** 2)

    strategy = PreSelectionStrategy(
        2,
        1,
        algorithm=_FixedCandidates([[0.0], [1.0]]),
        surrogate_manager=_JointManager(),
        acquisition=_DeclaredBatch(),
    )
    root = Optimizer(
        Problem(func, dim=1, n_obj=1, direction=np.array([-1.0]), lb=[-5.0], ub=[5.0]),
        strategy=strategy,
        initializer=FixedInitializer([[-2.0], [-3.0]]),
        termination=max_fe(3),
    )
    with checked_runtime(root, seed=0) as runtime:
        runtime.run()
        seen = list(runtime.optimizer.strategy.acquisition.seen)
    assert seen == [([1.0, 2.0], [2.0, 1.0])]
    assert requested[2:] == [0.0]


def test_batch_expected_improvement_accepts_a_prediction_without_the_class() -> None:
    class Compatible:
        x = None
        value = np.array([[1.0], [2.0]])
        std = np.ones((2, 1))
        channels = {  # noqa: RUF012
            "objective": PredictionChannel(np.array([[1.0], [2.0]]), np.ones((2, 1)))
        }

    result = BatchExpectedImprovement(n_draws=8).evaluate(
        np.zeros((2, 1)),
        Compatible(),
        _archive([3.0]),
        progress=acquisition_call_arguments()["progress"],
        rng=np.random.default_rng(0),
    )
    np.testing.assert_array_equal(result.scores, [2.0, 1.0])


def test_a_missing_declared_channel_is_refused() -> None:
    acquisition = _declared(MeanPrediction)()
    prediction = SurrogatePrediction.objective(V)
    with pytest.raises(ConfigurationError) as refusal:
        _scores(acquisition, prediction)
    assert refusal.value.code == "missing_acquisition_channel"


def test_expected_improvement_on_a_score_channel_still_refuses_comparison() -> None:
    class Entered(ExpectedImprovement):
        channel = "value"
        reads = ("objective", "score")
        requires_uncertainty = True

        def score(self, prediction, reference=None, rng=None):
            return super().score(prediction.select_channel("value"), 0.0)

    prediction = _prediction(
        V,
        V,
        objective_kind="score",
        value_kind="score",
        objective_std=STD,
        value_std=STD,
    )
    with pytest.raises(ConfigurationError) as refusal:
        _scores(Entered(reference=0.0), prediction)
    assert refusal.value.code == "prediction_kind_mismatch"


def test_composite_parts_receive_their_channel_under_objective() -> None:
    prediction = _prediction(V, W)
    result = CompositeAcquisition({"value": MeanPrediction()}, sum).evaluate(
        np.zeros((4, 1)),
        prediction,
        _archive(),
        prepared={"value": None},
        **acquisition_call_arguments(),
    )
    np.testing.assert_array_equal(result.scores, [-4.0, -3.0, -2.0, -1.0])


def test_a_composite_part_declaring_another_channel_is_refused() -> None:
    class OwnValue(AcquisitionFunction):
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

    prediction = _prediction(V, W)
    with pytest.raises(ConfigurationError) as refusal:
        CompositeAcquisition({"value": OwnValue()}, sum).evaluate(
            np.zeros((4, 1)),
            prediction,
            _archive(),
            prepared={"value": None},
            **acquisition_call_arguments(),
        )
    assert refusal.value.code == "missing_acquisition_channel"


def test_win_rate_acquisition_still_reads_the_win_rate_channel() -> None:
    prediction = _prediction(V, W)
    prediction.channels["win_rate"] = PredictionChannel(W)
    result = WinRateAcquisition().evaluate(
        np.zeros((4, 1)),
        prediction,
        _archive(),
        **acquisition_call_arguments(),
    )
    np.testing.assert_array_equal(result.scores, W.ravel())


class _FixedCandidates(Algorithm):
    """Return two or more fixed rows for every ask."""

    def __init__(self, rows: list[list[float]]) -> None:
        self.rows = np.asarray(rows, dtype=float)

    def ask(self, population, archive, *, n_offspring, comparator):
        del archive, n_offspring, comparator
        candidates = population.empty_like(capacity=len(self.rows))
        candidates.extend({"x": self.rows})
        return candidates

    def tell(self, population, offspring, feedback, *, comparator):
        del population, offspring, feedback, comparator


class _TwoChannels(Surrogate):
    """Predict opposite rankings through objective and value."""

    default_transform: ClassVar = {"x": None}

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        del train_y

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        x = np.asarray(test_x, dtype=float)
        return SurrogatePrediction(
            {
                "objective": PredictionChannel(5.0 - x, kind="objective"),
                "value": PredictionChannel(x + 1.0, kind="objective"),
            },
            x=x,
        )


class _TwoChannelManager(GlobalSurrogateManager):
    predicts = {  # noqa: RUF012
        "objective": "objective",
        "value": "objective",
    }
    provides_uncertainty = False

    def __init__(self) -> None:
        super().__init__(_TwoChannels(), ArchiveObjectiveSet())


class _ValueMean(MeanPrediction):
    channel = "value"


def _opposite_ranking_run(
    checked_runtime: Any, strategy: str, acquisition: Any
) -> list[float]:
    requested: list[float] = []

    def func(x: Any) -> float:
        requested.append(float(np.asarray(x, dtype=float)[0]))
        return float(np.asarray(x, dtype=float)[0] ** 2)

    problem = Problem(
        func,
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0],
        ub=[5.0],
    )
    rows = [[0.0], [1.0], [2.0], [3.0]]
    initial = [[-4.0], [-3.0], [-2.0], [-1.0]]
    if strategy == "ib":
        component: Any = IndividualBasedStrategy(
            0.25,
            algorithm=_FixedCandidates(rows),
            surrogate_manager=_TwoChannelManager(),
            acquisition=acquisition,
            evaluation_planner=TopKEvaluation(1),
        )
    elif strategy == "ps":
        component = PreSelectionStrategy(
            4,
            1,
            algorithm=_FixedCandidates(rows),
            surrogate_manager=_TwoChannelManager(),
            acquisition=acquisition,
        )
    else:
        component = GenerationBasedStrategy(
            1,
            algorithm=_FixedCandidates(rows),
            surrogate_manager=_TwoChannelManager(),
            acquisition=acquisition,
            evaluation_planner=TopKEvaluation(1),
        )
    root = Optimizer(
        problem,
        strategy=component,
        initializer=FixedInitializer(initial),
        termination=max_fe(5),
    )
    with checked_runtime(root, seed=0) as runtime:
        runtime.run()
    return requested


@pytest.mark.parametrize("strategy", ("ib", "ps", "gb"))
def test_the_declared_channel_decides_which_candidate_is_evaluated(
    checked_runtime: Any, strategy: str
) -> None:
    objective = _opposite_ranking_run(checked_runtime, strategy, MeanPrediction())
    declared = _opposite_ranking_run(checked_runtime, strategy, _ValueMean())
    assert objective[4:] == [3.0]
    assert declared[4:] == [0.0]


class _VeryDifferent(Surrogate):
    """Predict objective 999 and a score channel 1..4 for every candidate."""

    default_transform: ClassVar = {"x": None}

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        del train_x, train_y

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        x = np.asarray(test_x, dtype=float)
        rows = len(x)
        return SurrogatePrediction(
            {
                "objective": PredictionChannel(
                    np.full((rows, 1), 999.0), kind="objective"
                ),
                "custom": PredictionChannel(
                    np.arange(1, rows + 1, dtype=float)[:, None], kind="score"
                ),
            },
            x=x,
        )


class _VeryDifferentManager(GlobalSurrogateManager):
    predicts = {  # noqa: RUF012
        "objective": "objective",
        "custom": "score",
    }
    provides_uncertainty = False

    def __init__(self) -> None:
        super().__init__(_VeryDifferent(), ArchiveObjectiveSet())


class _RecordingScore(AcquisitionFunction):
    channel = "custom"
    reads = ("objective", "score")
    requires_uncertainty = False

    def __init__(self) -> None:
        self.seen: list[tuple[list[float], list[float], list[float]]] = []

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
        values = np.asarray(prediction.value[:, 0], dtype=float).tolist()
        self.seen.append(
            (np.asarray(self.direction, dtype=float).tolist(), values, values)
        )
        return AcquisitionResult(scores=np.asarray(values, dtype=float))


def test_generation_inner_scoring_reads_the_declared_score_channel(
    checked_runtime: Any,
) -> None:
    requested: list[float] = []

    def func(x: Any) -> float:
        value = float(np.asarray(x, dtype=float)[0])
        requested.append(value)
        return value**2

    strategy = GenerationBasedStrategy(
        1,
        algorithm=_FixedCandidates([[0.0], [1.0], [2.0], [3.0]]),
        surrogate_manager=_VeryDifferentManager(),
        acquisition=_RecordingScore(),
        evaluation_planner=TopKEvaluation(1),
    )
    root = Optimizer(
        Problem(func, dim=1, n_obj=1, direction=np.array([-1.0]), lb=[-5.0], ub=[5.0]),
        strategy=strategy,
        initializer=FixedInitializer([[-4.0], [-3.0], [-2.0], [-1.0]]),
        termination=max_fe(5),
    )
    with checked_runtime(root, seed=0) as runtime:
        runtime.run()
        acquisition = runtime.optimizer.strategy.acquisition
        seen = list(acquisition.seen)
    assert len(seen) >= 2
    for direction, values, scores in seen:
        assert direction == [1.0]
        assert values == [1.0, 2.0, 3.0, 4.0]
        assert scores == [1.0, 2.0, 3.0, 4.0]


class _RecordingFeedback(TrueOnlyFeedback):
    def __init__(self) -> None:
        super().__init__()
        self.seen: list[list[float]] = []

    def build(
        self,
        candidates,
        prediction,
        evaluation,
        evaluated_indices,
        problem=None,
        *,
        population,
        comparator,
    ):
        self.seen.append(prediction.value[:, 0].tolist())
        return super().build(
            candidates,
            prediction,
            evaluation,
            evaluated_indices,
            problem,
            population=population,
            comparator=comparator,
        )


@pytest.mark.parametrize("strategy", ("ib", "ps", "gb"))
def test_proposals_feedback_and_history_keep_the_original_prediction(
    checked_runtime: Any, strategy: str
) -> None:
    def func(x: Any) -> float:
        return float(np.asarray(x, dtype=float)[0] ** 2)

    rows = [[0.0], [1.0], [2.0], [3.0]]
    initial = [[-4.0], [-3.0], [-2.0], [-1.0]]
    feedback = _RecordingFeedback()
    if strategy == "ib":
        component: Any = IndividualBasedStrategy(
            0.25,
            algorithm=_FixedCandidates(rows),
            surrogate_manager=_VeryDifferentManager(),
            acquisition=_RecordingScore(),
            evaluation_planner=TopKEvaluation(1),
            feedback_builder=feedback,
        )
    elif strategy == "ps":
        component = PreSelectionStrategy(
            4,
            1,
            algorithm=_FixedCandidates(rows),
            surrogate_manager=_VeryDifferentManager(),
            acquisition=_RecordingScore(),
            feedback_builder=feedback,
        )
    else:
        component = GenerationBasedStrategy(
            1,
            algorithm=_FixedCandidates(rows),
            surrogate_manager=_VeryDifferentManager(),
            acquisition=_RecordingScore(),
            evaluation_planner=TopKEvaluation(1),
            feedback_builder=feedback,
        )
    root = Optimizer(
        Problem(func, dim=1, n_obj=1, direction=np.array([-1.0]), lb=[-5.0], ub=[5.0]),
        strategy=component,
        initializer=FixedInitializer(initial),
        termination=max_fe(5),
    )
    with checked_runtime(
        root, seed=0, history_channels=["decision_candidates"]
    ) as runtime:
        runtime.run()
        acquisition = runtime.optimizer.strategy.acquisition
        seen_feedback = list(runtime.optimizer.strategy.feedback_builder.seen)
        history = runtime.result().history
    assert acquisition.seen
    assert all(values == [1.0, 2.0, 3.0, 4.0] for _, values, _ in acquisition.seen)
    assert seen_feedback and all(values == [999.0] * 4 for values in seen_feedback)
    assert history is not None
    blocks = history.blocks("decision_candidates", "prediction_mean")
    assert blocks and all(np.all(block == 999.0) for block in blocks)
