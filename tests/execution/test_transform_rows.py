"""The archive rows a step is measured on, once in each surrogate manager call."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.component_fakes import ScalingEncoder
from _support.transform_probes import (
    ProbeAcquisition,
    ProbeSurrogate,
    probe_optimizer,
)

from saealib import KNNObjectiveSet
from saealib.acquisition import WinRateAcquisition
from saealib.surrogate import (
    ComparisonSurrogate,
    GlobalSurrogateManager,
    LocalSurrogateManager,
    PairwiseComparisonSet,
    PairwiseSurrogateManager,
    SurrogateManager,
    SurrogatePrediction,
)
from saealib.transforms import RangeScaling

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
