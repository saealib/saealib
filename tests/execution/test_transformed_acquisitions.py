"""An acquisition function reads transformed variables and objectives."""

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
    AcquisitionFunction,
    AcquisitionResult,
    CORSDistance,
    IndividualBasedStrategy,
    LHSInitializer,
    NoveltyAcquisition,
    Optimizer,
    Problem,
    RBFSurrogate,
    max_fe,
)
from saealib.acquisition import CompositeAcquisition
from saealib.surrogate import GaussianKernel, GlobalSurrogateManager, product_combine
from saealib.transforms import (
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

    reads = ("objective",)
    requires_uncertainty = False

    def __init__(self, inner: AcquisitionFunction) -> None:
        self.inner = inner

    def evaluate(
        self, candidates_x, prediction, archive, rng=None, *, progress, **options
    ) -> AcquisitionResult:
        return self.inner.evaluate(candidates_x, prediction, archive, progress=progress)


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
