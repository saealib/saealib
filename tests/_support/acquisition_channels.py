"""An acquisition function reads the prediction channel it declares."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, ClassVar

import numpy as np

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
from saealib.feedback import TrueOnlyFeedback
from saealib.planning import TopKEvaluation
from saealib.population import Archive, PopulationAttribute
from saealib.surrogate import (
    ArchiveObjectiveSet,
    GlobalSurrogateManager,
    Surrogate,
)
from saealib.surrogate import PredictionChannel as PC  # noqa: N817
from saealib.surrogate import SurrogatePrediction as SP  # noqa: N817

Mean = MeanPrediction
LCB = LowerConfidenceBound
EI = ExpectedImprovement
MaxU = MaxUncertainty
BatchEI = BatchExpectedImprovement
Acq = AcquisitionFunction
Comp = CompositeAcquisition
WinRate = WinRateAcquisition


def _x(n):
    return np.zeros((n, 1))


V = np.array([[1.0], [2.0], [3.0], [4.0]])
W = np.array([[4.0], [3.0], [2.0], [1.0]])
STD = np.array([[0.5], [1.0], [1.5], [2.0]])


def _eq(actual, expected):
    np.testing.assert_array_equal(actual, expected)


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected)


def _arguments():
    return acquisition_call_arguments()


def _archive(*rows: list[float]) -> Archive:
    values: list[list[float]] = list(rows) if rows else [[0.0]]
    attrs = [
        PopulationAttribute("x", float, (1,)),
        PopulationAttribute("f", float, (len(values[0]),)),
    ]
    archive = Archive(attrs, init_capacity=len(values) + 2)
    for i, row in enumerate(values):
        archive.add(x=np.array([float(i)]), f=np.asarray(row, dtype=float))
    return archive


def _matrix(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    return array if array.ndim == 2 else array.reshape(-1, 1)


def _pc(values, std=None, kind=None, cov=None):
    return PC(
        _matrix(values),
        None if std is None else _matrix(std),
        covariance=cov,
        kind=kind,
    )


def _prediction(
    objective,
    value,
    *,
    objective_kind=None,
    value_kind=None,
    objective_std=None,
    value_std=None,
    objective_covariance=None,
    value_covariance=None,
) -> SP:
    return SP(
        {
            "objective": _pc(
                objective, objective_std, objective_kind, objective_covariance
            ),
            "value": _pc(value, value_std, value_kind, value_covariance),
        }
    )


def _scores(acquisition, prediction, archive=None, **options) -> np.ndarray:
    archive = _archive() if archive is None else archive
    n = next(iter(prediction.channels.values())).value.shape[0]
    return acquisition.evaluate(
        _x(n), prediction, archive, **_arguments(), **options
    ).scores


def _declared(base, channel="value", reads=("objective", "score"), **attrs):
    body = dict(
        channel=channel,
        reads=reads,
        requires_uncertainty=base.requires_uncertainty,
        **attrs,
    )
    return type("Declared", (base,), body)


def _select(name):
    def score(self, prediction, reference=None, rng=None):
        return super(type(self), self).score(
            prediction.select_channel(name), reference, rng
        )

    return score


def _clip_score(self, prediction, reference=None, rng=None):
    clipped = SP.objective(np.clip(prediction.value, 0.0, 3.0))
    return super(type(self), self).score(clipped, reference, rng)


def _threaded_score(self, prediction, reference=None, rng=None):
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(
            super(type(self), self).score, prediction, reference, rng
        ).result()


def _own_evaluate(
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


class _ReentryInner(Mean):
    reads = ("objective", "score")
    requires_uncertainty = False

    def score(self, prediction, reference=None, rng=None):
        return HOLDER["outer"].score(prediction, reference, rng)


class _ReentryOuter(Mean):
    channel = "value"
    reads = ("objective", "score")
    requires_uncertainty = False

    def __init__(self):
        super().__init__()
        self.inner, self.reentering = _ReentryInner(), False

    def score(self, prediction, reference=None, rng=None):
        if self.reentering:
            return super().score(prediction, reference, rng)
        self.reentering = True
        try:
            objective = SP.objective(np.array([[3.0], [4.0]]))
            return self.inner.evaluate(
                _x(2), objective, _archive(), **_arguments()
            ).scores
        finally:
            self.reentering = False


HOLDER: dict[str, Any] = {}


class _Nested(Mean):
    channel = "value"
    reads = ("objective", "score")
    requires_uncertainty = False

    def __init__(self, inner):
        super().__init__()
        self.inner, self.nested = inner, False

    def score(self, prediction, reference=None, rng=None):
        if self.nested:
            return super().score(prediction, reference, rng)
        self.nested = True
        try:
            return self.evaluate(
                _x(len(self.inner.value)),
                self.inner,
                _archive(),
                **_arguments(),
            ).scores
        finally:
            self.nested = False


class _HelperOuter(Mean):
    channel = "value"
    reads = ("objective", "score")
    requires_uncertainty = False

    def __init__(self):
        super().__init__()
        self.helper, self.called = Mean(), False

    def score(self, prediction, reference=None, rng=None):
        if not self.called:
            self.called = True
            try:
                self.helper.evaluate(
                    _x(4),
                    SP.objective(W * 9),
                    _archive(),
                    **_arguments(),
                )
            finally:
                self.called = False
        return super().score(prediction, reference, rng)


class _Channels(Surrogate):
    default_transform: ClassVar = {"x": None}

    def __init__(self, objective, value, *, name="value", kind="objective", std=0.01):
        self.objective, self.value = objective, value
        self.name, self.kind, self.std = name, kind, std

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        del train_x, train_y

    def predict(self, test_x: np.ndarray) -> SP:
        x = np.asarray(test_x, dtype=float)
        rows = len(x)
        std = None if self.std is None else np.full((rows, 1), self.std)
        cov = None if self.std is None else np.eye(rows) * self.std**2
        channels = {
            "objective": PC(
                self.objective(x, rows), std, covariance=cov, kind="objective"
            ),
            self.name: PC(self.value(x, rows), std, covariance=cov, kind=self.kind),
        }
        return SP(channels, x=x)


def _manager(surrogate, name="value", kind="objective"):
    predicts = {"objective": "objective", name: kind}
    uncertainty = (
        {channel: True for channel in predicts} if surrogate.std is not None else False
    )
    return type(
        "ChannelManager",
        (GlobalSurrogateManager,),
        {"predicts": predicts, "provides_uncertainty": uncertainty},
    )(surrogate, ArchiveObjectiveSet())


def _continuous():
    return _Channels(lambda x, rows: 5.0 - x, lambda x, rows: 1.0 + x)


def _different_manager():
    surrogate = _Channels(
        lambda x, rows: np.full((rows, 1), 999.0),
        lambda x, rows: np.arange(1, rows + 1, dtype=float)[:, None],
        name="custom",
        kind="score",
        std=None,
    )
    return _manager(surrogate, "custom", "score")


class _FixedCandidates(Algorithm):
    def __init__(self, rows):
        self.rows = np.asarray(rows, dtype=float)

    def ask(self, population, archive, *, n_offspring, comparator):
        del archive, n_offspring, comparator
        candidates = population.empty_like(capacity=len(self.rows))
        candidates.extend({"x": self.rows})
        return candidates

    def tell(self, population, offspring, feedback, *, comparator):
        del population, offspring, feedback, comparator


def _run(
    checked_runtime,
    strategy,
    acquisition,
    manager,
    *,
    initial=None,
    history=None,
    feedback=None,
):
    requested = []

    def func(x):
        value = float(np.asarray(x, dtype=float)[0])
        requested.append(value)
        return value**2

    algorithm = _FixedCandidates([[0.0], [1.0], [2.0], [3.0]])
    extra = {} if feedback is None else {"feedback_builder": feedback}
    builders = {
        "ib": lambda: IndividualBasedStrategy(
            0.25,
            algorithm=algorithm,
            evaluation_planner=TopKEvaluation(1),
            surrogate_manager=manager,
            acquisition=acquisition,
            **extra,
        ),
        "ps": lambda: PreSelectionStrategy(
            4,
            1,
            algorithm=algorithm,
            surrogate_manager=manager,
            acquisition=acquisition,
            **extra,
        ),
        "gb": lambda: GenerationBasedStrategy(
            1,
            algorithm=algorithm,
            evaluation_planner=TopKEvaluation(1),
            surrogate_manager=manager,
            acquisition=acquisition,
            **extra,
        ),
    }
    problem = Problem(
        func, dim=1, n_obj=1, direction=np.array([-1.0]), lb=[-5.0], ub=[5.0]
    )
    root = Optimizer(
        problem,
        strategy=builders[strategy](),
        initializer=FixedInitializer(initial or [[-4.0], [-3.0], [-2.0], [-1.0]]),
        termination=max_fe(5),
    )
    options = {"history_channels": history} if history else {}
    info = {}
    with checked_runtime(root, seed=0, **options) as runtime:
        runtime.run()
        info["acquisition"] = list(
            getattr(runtime.optimizer.strategy.acquisition, "seen", [])
        )
        info["feedback"] = list(
            getattr(runtime.optimizer.strategy.feedback_builder, "seen", [])
        )
        if history:
            info["blocks"] = runtime.result().history.blocks(
                "decision_candidates", "prediction_mean"
            )
    return requested[4:], info


class _Wrap(Acq):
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
            candidates_x,
            prediction,
            archive,
            rng,
            progress=progress,
            direction=direction,
        )


class _Wrap0(_Wrap):
    channel = "objective"
    reads = ("objective",)
    requires_uncertainty = True
    evaluate = _Wrap.evaluate


class _RecordingScore(Acq):
    channel = "custom"
    reads = ("objective", "score")
    requires_uncertainty = False

    def __init__(self):
        self.seen = []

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
        self.seen.append((np.asarray(self.direction, dtype=float).tolist(), values))
        return AcquisitionResult(scores=np.asarray(values))


class _RecordingFeedback(TrueOnlyFeedback):
    def __init__(self):
        super().__init__()
        self.seen = []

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
