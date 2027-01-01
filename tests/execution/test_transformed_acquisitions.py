"""An acquisition function reads transformed variables and objectives."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from _support.component_fakes import ScalingEncoder
from _support.component_fixtures import FixedInitializer
from _support.transform_probes import (
    ProbeAcquisition,
    ProbeSurrogate,
    probe_optimizer,
    probe_problem,
    to_unit,
)

from saealib import (
    AcquisitionFunction,
    AcquisitionResult,
    CORSDistance,
    IndividualBasedStrategy,
    LHSInitializer,
    NoveltyAcquisition,
    Optimizer,
    PreSelectionStrategy,
    Problem,
    RBFSurrogate,
    SklearnGPRSurrogate,
    max_fe,
    standalone,
)
from saealib.acquisition import CompositeAcquisition, CORSReference
from saealib.algorithm.base import Algorithm
from saealib.exceptions import ValidationError
from saealib.surrogate import (
    PredictionChannel,
    SurrogatePrediction,
)
from saealib.surrogate.manager import (
    GlobalSurrogateManager,
    product_combine,
)
from saealib.surrogate.rbf_kernel import GaussianKernel
from saealib.surrogate.training_set import ArchiveObjectiveSet
from saealib.transform import (
    BoundsScaling,
    RangeScaling,
)


def _first(checked_runtime: Any, optimizer: Any):
    """Return what the acquisition function first read and the raw archive rows."""
    with checked_runtime(optimizer, seed=0) as run:
        run.run()
        archive = run.optimizer.observation.archive
        seen = run.optimizer.strategy.acquisition.seen[0]
        rows = {i: n for n, i in enumerate(archive.get_array("id").tolist())}
        order = [rows[i] for i in seen["id"].tolist()]
        return seen, np.array(archive.x)[order], np.array(archive.f)[order]


def test_archive_candidates_and_neighbours_share_the_coordinates(
    checked_runtime: Any,
) -> None:
    acquisition = ProbeAcquisition().with_transform(x=BoundsScaling())
    seen, x, _ = _first(checked_runtime, probe_optimizer(acquisition=acquisition))
    np.testing.assert_allclose(seen["x"], to_unit(x))
    assert seen["candidates"].min() >= 0.0 and seen["candidates"].max() <= 1.0
    direct = np.linalg.norm(to_unit(x) - seen["candidates"][0], axis=1)
    np.testing.assert_array_equal(
        seen["nearest"], np.argsort(direct, kind="stable")[:3]
    )
    np.testing.assert_allclose(seen["distances"], np.sort(direct)[:3])


@pytest.mark.parametrize("n_obj", [1, 2])
def test_prediction_and_archive_share_the_scale_of_the_objectives(
    n_obj: int, checked_runtime: Any
) -> None:
    acquisition = ProbeAcquisition().with_transform(f=RangeScaling())
    seen, _, f = _first(
        checked_runtime,
        probe_optimizer(
            ProbeSurrogate().with_transform(f=None),
            acquisition=acquisition,
            problem=probe_problem(n_obj),
        ),
    )
    low, width = f.min(axis=0), np.ptp(f, axis=0)
    np.testing.assert_allclose(seen["f"], (f - low) / width)
    np.testing.assert_allclose(seen["column_f"], (f - low) / width)
    np.testing.assert_allclose(seen["value"][0], (0.5 - low) / width)
    np.testing.assert_allclose(seen["std"][0], 2.0 / width)


def test_nothing_is_replaced_when_both_are_switched_off(checked_runtime: Any) -> None:
    acquisition = ProbeAcquisition().with_transform(x=None, f=None)
    seen, x, f = _first(checked_runtime, probe_optimizer(acquisition=acquisition))
    assert str(seen["type"]) == "Archive"
    np.testing.assert_array_equal(seen["x"], x)
    np.testing.assert_array_equal(seen["f"], f)


def test_a_data_step_measures_encoded_variables(checked_runtime: Any) -> None:
    acquisition = ProbeAcquisition().with_transform(x=RangeScaling())
    seen, x, _ = _first(
        checked_runtime,
        probe_optimizer(
            acquisition=acquisition, feature_encoder=ScalingEncoder([7.0, 1.0])
        ),
    )
    np.testing.assert_allclose(seen["x"], (x - x.min(axis=0)) / np.ptp(x, axis=0))


class _Around(AcquisitionFunction):
    """Hand every argument to the acquisition function it holds."""

    accepts = ("objective",)
    requires_uncertainty = False

    def __init__(self, inner: AcquisitionFunction) -> None:
        self.inner = inner

    def evaluate(
        self, candidates_x, prediction, archive, rng=None, **options
    ) -> AcquisitionResult:
        return self.inner.evaluate(candidates_x, prediction, archive)


@pytest.mark.parametrize(
    "wrap, child",
    [
        (_Around, lambda held: held.inner),
        (
            lambda held: CompositeAcquisition({"objective": held}, product_combine),
            lambda held: held.acquisitions["objective"],
        ),
    ],
)
def test_a_container_passes_values_on_and_its_child_reads_them_once(
    wrap: Any, child: Any, checked_runtime: Any
) -> None:
    outer = wrap(ProbeAcquisition()).with_transform(x=BoundsScaling())
    with checked_runtime(probe_optimizer(acquisition=outer), seed=0) as run:
        run.run()
        x = np.array(run.optimizer.observation.archive.x)
        seen = child(run.optimizer.strategy.acquisition).seen[0]
    np.testing.assert_allclose(seen["x"], to_unit(x)[: len(seen["x"])])


@pytest.mark.parametrize("make", [NoveltyAcquisition, CORSDistance])
def test_the_points_do_not_depend_on_the_units_of_a_variable(
    make: Any, checked_runtime: Any
) -> None:
    def points(unit: float) -> np.ndarray:
        size = np.array([1.0, unit])
        optimizer = Optimizer(
            Problem(
                func=lambda x: float(np.sum((np.asarray(x) / size - 0.3) ** 2)),
                dim=2,
                n_obj=1,
                direction=np.array([-1.0]),
                lb=[0.0, 0.0],
                ub=list(size),
            ),
            strategy=IndividualBasedStrategy(
                0.2,
                surrogate_manager=GlobalSurrogateManager(
                    RBFSurrogate(GaussianKernel()).with_transform(x=BoundsScaling())
                ),
                acquisition=make().with_transform(x=BoundsScaling()),
            ),
            initializer=LHSInitializer(12, 12, 0),
            termination=max_fe(30),
        )
        with checked_runtime(optimizer, seed=0) as run:
            run.run()
            return np.array(run.optimizer.observation.archive.x) / size

    np.testing.assert_array_equal(points(1.0), points(1024.0))


class _GPRWithX(SklearnGPRSurrogate):
    """GPR that returns the query coordinates on its prediction."""

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        prediction = super().predict(test_x)
        result = copy.copy(prediction)
        result.x = np.array(test_x, dtype=float, copy=True)
        return result


def _cors_problem() -> Problem:
    def objective(x: Any) -> float:
        return float(np.sum((np.asarray(x, dtype=float) - [0.5, -8.0]) ** 2))

    return Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -20.0],
        ub=[2.0, 2.0],
    )


def _run_cors(checked_runtime: Any, surrogate: Any, **options: Any) -> tuple:
    strategy = PreSelectionStrategy(
        8,
        2,
        surrogate_manager=GlobalSurrogateManager(surrogate),
        acquisition=CORSDistance(),
        **options,
    )
    optimizer = Optimizer(
        _cors_problem(),
        strategy=strategy,
        initializer=LHSInitializer(8, 4),
        termination=max_fe(18),
    )
    with checked_runtime(optimizer, seed=4) as run:
        run.run()
        result = run.result()
    archive = result.archive
    return (
        np.array(archive.get_array("x")),
        np.array(archive.get_array("f")),
        result.fe,
    )


def test_cors_distance_with_gpr_runs_and_scores_like_a_prediction_with_x(
    checked_runtime: Any,
) -> None:
    fallback = _run_cors(checked_runtime, SklearnGPRSurrogate())
    explicit = _run_cors(checked_runtime, _GPRWithX())
    for left, right in zip(fallback, explicit, strict=True):
        np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("mode", ["feature_encoder", "bounds_scaling"])
def test_cors_distance_gpr_keeps_coordinates_in_the_same_frame(
    mode: str, checked_runtime: Any
) -> None:
    if mode == "feature_encoder":
        options = {"feature_encoder": ScalingEncoder([2.0, 0.5])}
        transform = None
    else:
        options = {}
        transform = BoundsScaling()

    def run(surrogate: Any) -> tuple:
        strategy = PreSelectionStrategy(
            8,
            2,
            surrogate_manager=GlobalSurrogateManager(surrogate),
            acquisition=CORSDistance(),
            **options,
        )
        optimizer = Optimizer(
            _cors_problem(),
            strategy=strategy,
            initializer=LHSInitializer(8, 4),
            termination=max_fe(18),
        )
        if transform is not None:
            optimizer.with_transform(x=transform)
        with checked_runtime(optimizer, seed=4) as runtime:
            runtime.run()
            result = runtime.result()
        archive = result.archive
        return (
            np.array(archive.get_array("x")),
            np.array(archive.get_array("f")),
            result.fe,
        )

    for left, right in zip(run(SklearnGPRSurrogate()), run(_GPRWithX()), strict=True):
        np.testing.assert_array_equal(left, right)


def test_cors_distance_direct_score_still_requires_prediction_x() -> None:
    acquisition = CORSDistance(delta=10.0, search_pattern=(1.0,))
    prediction = SurrogatePrediction.objective(value=np.array([[2.0], [3.0]]))
    reference = CORSReference(evaluated_x=np.array([[0.0], [10.0]]), beta=1.0)
    with pytest.raises(ValidationError, match=r"prediction\.x"):
        acquisition.score(prediction, reference)
    archive = SimpleNamespace(x=np.array([[0.0], [10.0]]))
    with standalone(acquisition, decision_count=0):
        evaluated = acquisition.evaluate(
            np.array([[1.0], [20.0]]),
            prediction,
            archive,
            rng=np.random.default_rng(0),
        )
    assert evaluated.scores.shape == (2,)
    np.testing.assert_array_equal(evaluated.scores, [-np.inf, -3.0])
    assert prediction.x is None


class _BothChannels(ProbeSurrogate):
    """Predict fixed objective and value channels with uncertainty."""

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        rows = len(test_x)
        return SurrogatePrediction(
            {
                "objective": PredictionChannel(
                    np.full((rows, 1), 0.5),
                    np.full((rows, 1), 2.0),
                    kind="objective",
                ),
                "value": PredictionChannel(
                    np.full((rows, 1), 1.5),
                    np.full((rows, 1), 4.0),
                    kind="objective",
                ),
            },
            x=np.asarray(test_x, dtype=float),
        )


class _BothChannelManager(GlobalSurrogateManager):
    predicts = {  # noqa: RUF012
        "objective": "objective",
        "value": "objective",
    }
    provides_uncertainty = {  # noqa: RUF012
        "objective": True,
        "value": True,
    }

    def __init__(self, surrogate: Any) -> None:
        super().__init__(surrogate, ArchiveObjectiveSet())


class _DeclaredProbe(ProbeAcquisition):
    channels = ("value",)
    accepts = ("objective",)
    requires_uncertainty = False

    def evaluate(
        self, candidates_x, prediction, archive, rng=None, **options
    ) -> AcquisitionResult:
        objective = np.array(prediction.channels["objective"].value)
        result = super().evaluate(candidates_x, prediction, archive, rng, **options)
        self.seen[-1]["objective_value"] = objective
        return result


class _FixedRows(Algorithm):
    def __init__(self, rows: list[list[float]]) -> None:
        self.rows = np.asarray(rows, dtype=float)

    def ask(self, population, archive, *, n_offspring, comparator):
        del archive, n_offspring, comparator
        candidates = population.empty_like(capacity=len(self.rows))
        candidates.extend({"x": self.rows})
        return candidates

    def tell(self, population, offspring, feedback, *, comparator):
        del offspring, feedback, comparator
        return population


def test_a_value_transform_keeps_the_declared_channel(checked_runtime: Any) -> None:
    def func(x: Any) -> float:
        return float(np.asarray(x, dtype=float)[0] ** 2)

    problem = Problem(
        func,
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0],
        ub=[3.0],
    )
    surrogate = _BothChannels().with_transform(f=None)
    acquisition = _DeclaredProbe().with_transform(f=RangeScaling())
    strategy = PreSelectionStrategy(
        2,
        1,
        algorithm=_FixedRows([[0.0], [1.0]]),
        surrogate_manager=_BothChannelManager(surrogate),
        acquisition=acquisition,
    )
    root = Optimizer(
        problem,
        strategy=strategy,
        initializer=FixedInitializer([[0.5], [1.0], [2.0], [3.0]]),
        termination=max_fe(5),
    )
    with checked_runtime(root, seed=0) as runtime:
        runtime.run()
        seen = runtime.optimizer.strategy.acquisition.seen[0]
    low, width = 0.25, 9.0 - 0.25
    assert seen["value"][0, 0] == pytest.approx((1.5 - low) / width)
    assert seen["objective_value"][0, 0] == pytest.approx((0.5 - low) / width)
    assert seen["std"][0, 0] == pytest.approx(4.0 / width)
