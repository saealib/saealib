"""The archive rows a step is measured on, once in each surrogate manager call."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.component_fakes import ScalingEncoder, archive_from_rows
from _support.transform_probes import (
    ProbeAcquisition,
    ProbeSurrogate,
    probe_optimizer,
    probe_problem,
)

from saealib import (
    ExpectedImprovement,
    IndividualBasedStrategy,
    KNNObjectiveSet,
    LHSInitializer,
    MeanPrediction,
    Optimizer,
    ParEGOAcquisition,
    Problem,
    RBFSurrogate,
    SklearnGPRSurrogate,
    max_fe,
)
from saealib.acquisition import WinRateAcquisition
from saealib.surrogate import (
    ComparisonSurrogate,
    SurrogatePrediction,
)
from saealib.surrogate.manager import (
    GlobalSurrogateManager,
    LocalSurrogateManager,
    PairwiseSurrogateManager,
    SurrogateManager,
)
from saealib.surrogate.rbf_kernel import GaussianKernel
from saealib.surrogate.training_set import (
    ArchiveObjectiveSet,
    PairwiseComparisonSet,
)
from saealib.transform import RangeScaling

SCALE = np.array([3.0, 1.0])
COUNTED: list[np.ndarray] = []


class Counted(RangeScaling):
    """Note the rows of each measurement."""

    def fit(self, values: np.ndarray, bounds: Any) -> tuple[np.ndarray, np.ndarray]:
        COUNTED.append(np.array(values))
        return super().fit(values, bounds)


def _run(checked_runtime: Any, manager: Any, **options: Any):
    """Return the strategy after the run and the first rows of the archive."""
    optimizer = probe_optimizer(manager=manager, **options)
    with checked_runtime(optimizer, seed=0) as run:
        COUNTED.clear()
        run.run()
        return run.optimizer.strategy, np.array(run.optimizer.observation.archive.x)


def _to_range(x: np.ndarray, rows: np.ndarray) -> np.ndarray:
    return (x - rows.min(axis=0)) / np.ptp(rows, axis=0)


def test_encoded_neighbours_are_measured_on_the_whole_archive(
    checked_runtime: Any,
) -> None:
    surrogate = ProbeSurrogate().with_transform(x=RangeScaling())
    strategy, x = _run(
        checked_runtime,
        LocalSurrogateManager(surrogate, KNNObjectiveSet(3)),
        feature_encoder=ScalingEncoder(SCALE),
    )
    everywhere = _to_range(x[:12], x[:12])
    for row in strategy.surrogate_manager.surrogate.fitted[0][0]:
        assert np.isclose(everywhere, row).all(axis=1).any()


class _Pairs(ProbeSurrogate, ComparisonSurrogate):
    def predict_proba(self, test_x: np.ndarray) -> SurrogatePrediction:
        self.asked.append(np.array(test_x))
        return SurrogatePrediction.objective(np.full((len(test_x), 1), 0.5))


def test_both_halves_of_an_encoded_pair_share_one_scale(checked_runtime: Any) -> None:
    strategy, x = _run(
        checked_runtime,
        PairwiseSurrogateManager(
            _Pairs().with_transform(x=RangeScaling()), PairwiseComparisonSet(n_pairs=5)
        ),
        acquisition=WinRateAcquisition(),
        feature_encoder=ScalingEncoder(SCALE),
    )
    surrogate = strategy.surrogate_manager.surrogate
    everywhere = _to_range(x[:12], x[:12])
    for row in surrogate.fitted[0][0].reshape(-1, 2):
        assert np.isclose(everywhere, row).all(axis=1).any()
    for reference in surrogate.asked[0][:, 2:]:
        assert np.isclose(everywhere, reference).all(axis=1).any()


class _LastRow(SurrogateManager):
    """Hand the archive on with other variables in its last row."""

    predicts = "unknown"
    provides_uncertainty = "unknown"
    _child_roles = {"inner": "surrogate_manager"}  # noqa: RUF012

    def __init__(self, inner: Any, value: float) -> None:
        self.inner = inner
        self.value = value

    def predict(self, candidates_x, archive, *, refit=True, **options):
        rows = archive.extract(np.arange(len(archive)))
        x, inside = np.array(rows.x), np.ones(len(rows), dtype=bool)
        x[-1], inside[-1] = self.value, not np.isfinite(self.value)
        rows.update_array("x", x)
        rows.update_array("in_bounds", inside)
        return self.inner.predict(candidates_x, rows, refit=refit, **options)


@pytest.mark.parametrize("value", [1e6, np.inf], ids=["outside", "not finite"])
def test_only_finite_rows_inside_the_bounds_set_the_scale(
    value: float, checked_runtime: Any
) -> None:
    surrogate = ProbeSurrogate().with_transform(x=RangeScaling(), f=RangeScaling())
    training_set = KNNObjectiveSet(3).with_transform(x=Counted())
    inner = LocalSurrogateManager(surrogate, training_set)
    strategy, x = _run(checked_runtime, _LastRow(inner, value))
    np.testing.assert_array_equal(COUNTED[0], x[:11])
    everywhere = _to_range(x[:11], x[:11])
    for row in strategy.surrogate_manager.inner.surrogate.fitted[0][0]:
        assert np.isclose(everywhere, row).all(axis=1).any()


def test_rows_are_measured_and_encoded_once_in_a_call(checked_runtime: Any) -> None:
    encoder = ScalingEncoder(SCALE)
    strategy, x = _run(
        checked_runtime,
        LocalSurrogateManager(
            ProbeSurrogate(), KNNObjectiveSet(3).with_transform(x=Counted())
        ),
        feature_encoder=encoder,
    )
    fits = len(strategy.surrogate_manager.surrogate.fitted)
    assert fits > 2 * len(COUNTED) > 0
    assert strategy.feature_encoder.calls < fits
    np.testing.assert_allclose(COUNTED[0], x[:12] * SCALE)


FAILED: list[int] = []


class _FailsOnce(ProbeSurrogate):
    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        super().fit(train_x, train_y)
        if not FAILED:
            FAILED.append(1)
            raise RuntimeError("once")


def test_nothing_measured_outlives_the_call(checked_runtime: Any) -> None:
    FAILED.clear()
    manager = GlobalSurrogateManager(_FailsOnce().with_transform(x=Counted()))
    optimizer = probe_optimizer(
        manager=manager, acquisition=ProbeAcquisition(), steps=3
    )
    with checked_runtime(optimizer, seed=0) as run:
        COUNTED.clear()
        run.step()
        with pytest.raises(RuntimeError, match="once"):
            run.step()
        run.run()
    sizes = [len(rows) for rows in COUNTED]
    assert sizes[0] == sizes[1] == 12
    assert sizes[-1] > 12


def _quarter_problem(
    n_obj: int = 1, *, x_unit: float = 1.0, f_unit: float = 1.0
) -> tuple[Problem, np.ndarray]:
    """Return a problem whose objectives are infinite in one quarter of the box."""
    size = np.array([1.0, x_unit])
    units = np.array([1.0, f_unit])[-n_obj:]

    def func(x: Any) -> np.ndarray:
        u = np.asarray(x, dtype=float) / size
        values = np.array([np.sum((u - 0.7) ** 2), np.sum((u - 0.3) ** 2)])[-n_obj:]
        values = values * units
        if u[0] < 0.5 and u[1] < 0.5:
            values = values.copy()
            values[0] = np.inf
        return values

    return (
        Problem(
            func=func,
            dim=2,
            n_obj=n_obj,
            direction=-np.ones(n_obj),
            lb=[0.0, 0.0],
            ub=list(size),
        ),
        size,
    )


@pytest.mark.parametrize("encoded", [False, True], ids=["plain", "encoded"])
def test_knn_uses_usable_rows_and_measures_the_whole_archive_scale(
    encoded: bool, checked_runtime: Any
) -> None:
    problem, _ = _quarter_problem()
    encoder = ScalingEncoder(SCALE) if encoded else None
    optimizer = probe_optimizer(
        manager=LocalSurrogateManager(
            ProbeSurrogate().with_transform(x=None, f=None),
            KNNObjectiveSet(3).with_transform(x=Counted()),
        ),
        problem=problem,
        acquisition=ProbeAcquisition().with_transform(x=None, f=None),
        feature_encoder=encoder,
    )
    with checked_runtime(optimizer, seed=0) as run:
        strategy = run.optimizer.strategy
        COUNTED.clear()
        runtime_encoder = strategy.feature_encoder
        if runtime_encoder is not None:
            runtime_encoder.calls = 0
            runtime_encoder.inputs.clear()
        with pytest.warns(RuntimeWarning, match="left out of surrogate learning"):
            run.run()
        archive = run.optimizer.observation.archive
        surrogate = strategy.surrogate_manager.surrogate
        seen = strategy.acquisition.seen

    assert len(COUNTED) == len(seen)
    if runtime_encoder is not None:
        assert runtime_encoder.calls == 3 * len(seen)
    offset = 0
    for index, called in enumerate(seen):
        length = len(COUNTED[index])
        raw_x = np.array(archive.x[:length])
        raw_f = np.array(archive.f[:length, 0])
        features = raw_x * SCALE if encoded else raw_x
        np.testing.assert_array_equal(COUNTED[index], features)
        assert np.isinf(raw_f).any()
        usable = np.flatnonzero(~np.isinf(raw_f))
        shift, width = RangeScaling().fit(features, None)
        everywhere = (features - shift) / width
        for candidate in called["candidates"]:
            point = (candidate - shift) / width
            distances = np.sum((everywhere[usable] - point) ** 2, axis=1)
            nearest = usable[np.argsort(distances, kind="stable")[:3]]
            train_x, train_y = surrogate.fitted[offset]
            np.testing.assert_array_equal(train_x, features[nearest])
            np.testing.assert_array_equal(train_y, raw_f[nearest][:, None])
            assert np.isfinite(train_y).all()
            offset += 1
    assert offset == len(surrogate.fitted)


def _gp_with_ei() -> dict[str, Any]:
    return {
        "strategy": IndividualBasedStrategy(
            0.2,
            surrogate_manager=GlobalSurrogateManager(SklearnGPRSurrogate()),
            acquisition=ExpectedImprovement(xi=0.0),
        )
    }


def _local_gp() -> dict[str, Any]:
    return {
        "strategy": IndividualBasedStrategy(
            0.2,
            surrogate_manager=LocalSurrogateManager(
                SklearnGPRSurrogate(), KNNObjectiveSet(6)
            ),
            acquisition=ExpectedImprovement(xi=0.0),
        )
    }


def _rbf() -> dict[str, Any]:
    return {
        "strategy": IndividualBasedStrategy(
            0.2,
            surrogate_manager=GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
            acquisition=MeanPrediction(),
        )
    }


def _parego() -> dict[str, Any]:
    return {
        "strategy": IndividualBasedStrategy(
            0.2,
            surrogate_manager=GlobalSurrogateManager(SklearnGPRSurrogate()),
            acquisition=ParEGOAcquisition(),
        )
    }


def _quarter_points(
    checked_runtime: Any,
    make: Any,
    n_obj: int,
    *,
    x_unit: float = 1.0,
    f_unit: float = 1.0,
) -> np.ndarray:
    problem, size = _quarter_problem(n_obj, x_unit=x_unit, f_unit=f_unit)
    optimizer = Optimizer(
        problem,
        initializer=LHSInitializer(10, 10, 0),
        termination=max_fe(24),
        **make(),
    )
    with checked_runtime(optimizer, seed=0) as run:
        with pytest.warns(RuntimeWarning, match="left out of surrogate learning"):
            run.run()
        return np.array(run.optimizer.observation.archive.x) / size


STRATEGIES = [
    (_gp_with_ei, 1),
    (_local_gp, 1),
    (_rbf, 1),
    (_parego, 2),
]


@pytest.mark.parametrize("make, n_obj", STRATEGIES)
def test_the_unit_of_a_variable_does_not_matter_with_infinite_objectives(
    make: Any, n_obj: int, checked_runtime: Any
) -> None:
    base = _quarter_points(checked_runtime, make, n_obj)
    other = _quarter_points(checked_runtime, make, n_obj, x_unit=1024.0)
    np.testing.assert_array_equal(base, other)


@pytest.mark.parametrize("make, n_obj", STRATEGIES)
def test_the_unit_of_an_objective_does_not_matter_with_infinite_objectives(
    make: Any, n_obj: int, checked_runtime: Any
) -> None:
    base = _quarter_points(checked_runtime, make, n_obj)
    other = _quarter_points(checked_runtime, make, n_obj, f_unit=1024.0)
    np.testing.assert_allclose(base, other, rtol=1e-6, atol=1e-6)


def test_no_valid_archive_row_leaves_data_steps_off(
    checked_runtime: Any,
) -> None:
    from saealib.population import Archive, PopulationAttribute
    from saealib.population.population import IN_BOUNDS_COLUMN

    attrs = [
        PopulationAttribute("x", float, (2,)),
        PopulationAttribute("f", float, (1,)),
        PopulationAttribute("g", float, (0,)),
        PopulationAttribute("cv", float, (), default=0.0),
        PopulationAttribute(IN_BOUNDS_COLUMN, bool, (), default=True),
    ]
    archive = Archive(attrs, init_capacity=8)
    rows = (
        ([6.0, 0.0], 0.0, False),
        ([7.0, 100.0], 10.0, False),
        ([20.0, 0.0], 20.0, False),
        ([12.0, 0.0], np.inf, True),
    )
    for x, value, _inside in rows:
        archive.add(
            x=np.array(x, dtype=float),
            f=np.array([value], dtype=float),
            g=np.empty(0),
            cv=0.0,
        )
    archive.update_array(
        IN_BOUNDS_COLUMN, np.array([inside for _, _, inside in rows], dtype=bool)
    )
    surrogate = ProbeSurrogate().with_transform(x=RangeScaling(), f=RangeScaling())
    manager = LocalSurrogateManager(
        surrogate, KNNObjectiveSet(2).with_transform(x=RangeScaling())
    )
    candidates = np.array([[10.0, 90.0], [14.0, 0.0]])
    optimizer = probe_optimizer(manager=manager, problem=probe_problem())
    with checked_runtime(optimizer, seed=0) as run:
        held = run.optimizer.strategy.surrogate_manager
        with pytest.warns(RuntimeWarning, match="left out of surrogate learning"):
            prediction = held.predict(candidates, archive)
        values = np.array(prediction.value)[:, 0]
    np.testing.assert_array_equal(values, [0.5, 0.5])


def test_a_full_row_objective_set_encodes_the_archive_once_per_fit(
    checked_runtime: Any,
) -> None:
    encoder = ScalingEncoder(SCALE)
    archive = archive_from_rows(
        np.array([[10.0, 0.0], [11.0, 100.0], [14.0, 0.0]]),
        f=np.array([[0.0], [10.0], [np.inf]]),
    )
    surrogate = ProbeSurrogate().with_transform(x=RangeScaling(), f=None)
    manager = GlobalSurrogateManager(surrogate, ArchiveObjectiveSet())
    optimizer = probe_optimizer(manager=manager, problem=probe_problem())
    with checked_runtime(optimizer, seed=0) as run:
        held = run.optimizer.strategy.surrogate_manager
        with pytest.warns(RuntimeWarning, match="left out of surrogate learning"):
            held.fit(archive, feature_encoder=encoder)
        fitted = held.surrogate.fitted
    assert encoder.calls == 1
    assert [len(rows) for rows in encoder.inputs] == [len(archive)]
    assert fitted[0][0].shape == (2, 2)


class _BuildsTwice(GlobalSurrogateManager):
    predicts = "objective"
    provides_uncertainty = True

    def predict(
        self,
        candidates_x,
        archive,
        *,
        refit=True,
        population=None,
        comparator=None,
        feature_encoder=None,
        **options,
    ):
        candidate = np.asarray(candidates_x, dtype=float)[0]
        first = self.training_set.build(
            archive,
            None,
            candidate_x=candidate,
            feature_encoder=feature_encoder,
        )
        before = (first.train_x.copy(), first.train_y.copy())
        shares = (
            np.shares_memory(first.train_x, archive.get_array("x")),
            np.shares_memory(first.train_y, archive.get_array("f")),
        )
        writes = []
        for values in (first.train_x, first.train_y):
            try:
                values[...] = -5.0
            except ValueError:
                writes.append(False)
            else:
                writes.append(True)
        second = self.training_set.build(
            archive,
            None,
            candidate_x=candidate,
            feature_encoder=feature_encoder,
        )
        self.builds = (
            before,
            (second.train_x.copy(), second.train_y.copy()),
            shares,
            tuple(writes),
        )
        if isinstance(self.training_set, KNNObjectiveSet):
            return SurrogatePrediction.objective(np.full((len(candidates_x), 1), 0.5))
        return super().predict(
            candidates_x,
            archive,
            refit=refit,
            population=population,
            comparator=comparator,
            feature_encoder=feature_encoder,
            **options,
        )


@pytest.mark.parametrize("encoded", [False, True], ids=["plain", "encoded"])
@pytest.mark.parametrize(
    "training_set",
    [ArchiveObjectiveSet(), KNNObjectiveSet(2)],
    ids=["full", "nearest"],
)
def test_two_builds_in_one_manager_call_do_not_share_writable_rows(
    training_set: Any, encoded: bool, checked_runtime: Any
) -> None:
    encoder = ScalingEncoder(SCALE) if encoded else None
    raw_x = np.array([[10.0, 0.0], [14.0, 0.0], [18.0, 0.0]])
    raw_f = np.array([[0.0], [1.0], [2.0]])
    archive = archive_from_rows(raw_x, f=raw_f)
    manager = _BuildsTwice(ProbeSurrogate(), training_set)
    optimizer = probe_optimizer(manager=manager)
    optimizer.with_transform(x=None, f=None)
    with checked_runtime(optimizer, seed=0) as run:
        held = run.optimizer.strategy.surrogate_manager
        held.predict(np.array([[13.0, 0.0]]), archive, feature_encoder=encoder)
        before, second, shares, writes = held.builds
        fitted = (
            held.surrogate.fitted[-1]
            if isinstance(training_set, ArchiveObjectiveSet)
            else None
        )
    np.testing.assert_array_equal(second[0], before[0])
    np.testing.assert_array_equal(second[1], before[1])
    np.testing.assert_array_equal(archive.x, raw_x)
    np.testing.assert_array_equal(archive.f, raw_f)
    assert not shares[0]
    if isinstance(training_set, ArchiveObjectiveSet):
        assert fitted is not None
        assert writes[0] is True and writes[1] is False
        np.testing.assert_array_equal(fitted[0], before[0])
    else:
        assert not shares[1]
        assert writes == ((True, True) if encoded else (False, False))
