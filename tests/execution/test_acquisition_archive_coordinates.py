"""An acquisition function reads candidates and archive in the same coordinates."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.component_fakes import ScalingEncoder

from saealib import (
    AcquisitionResult,
    Optimizer,
    Problem,
    max_gen,
)
from saealib.acquisition import AcquisitionFunction
from saealib.initializer import LHS
from saealib.strategy import (
    GenerationBased,
    IndividualBased,
    PreSelection,
)
from saealib.surrogate import RBF
from saealib.surrogate.manager import Global
from saealib.surrogate.rbf_kernel import Gaussian

SCALE = np.array([100.0, 1.0])


class _Reader(AcquisitionFunction):
    """Record the archive it reads, then run ``also`` on it."""

    accepts = ()
    requires_uncertainty = False

    def __init__(self, also: Any = None) -> None:
        self.also = also
        self.seen: list[tuple[Any, ...]] = []

    def evaluate(
        self, candidates_x, prediction, archive, rng=None, **options
    ) -> AcquisitionResult:
        if self.also is not None:
            self.also(archive)
        point = np.asarray(candidates_x[0])
        rows, distances = archive.get_knn(point, 3)
        everywhere = [archive.x, archive.get_array("x"), archive.get("x")]
        self.seen.append(
            (
                np.array(archive.get_array("id")),
                [np.array(values) for values in everywhere],
                np.array(archive.f),
                point,
                rows,
                distances,
            )
        )
        return AcquisitionResult(scores=np.zeros(len(candidates_x)))


def _optimizer(strategy: type, encoder: Any, also: Any = None) -> Optimizer:
    options: dict[str, Any] = {
        "surrogate_manager": Global(RBF(Gaussian())),
        "acquisition": _Reader(also).with_transform(x=None),
        "feature_encoder": encoder,
    }
    built: dict[type, Any] = {
        IndividualBased: lambda: IndividualBased(0.25, **options),
        PreSelection: lambda: PreSelection(12, 3, **options),
        GenerationBased: lambda: GenerationBased(1, **options),
    }
    return Optimizer(
        Problem(
            func=lambda x: float(np.sum(np.asarray(x) ** 2)),
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-1.0, -1.0],
            ub=[1.0, 1.0],
        ),
        strategy=built[strategy](),
        initializer=LHS(12, 12, 0),
        termination=max_gen(3),
    )


STRATEGIES = (IndividualBased, PreSelection, GenerationBased)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_the_archive_is_encoded_like_the_candidates(
    strategy: type, checked_runtime: Any
) -> None:
    with checked_runtime(_optimizer(strategy, ScalingEncoder(SCALE)), seed=0) as run:
        run.run()
        archive = run.optimizer.observation.archive
        raw = dict(zip(archive.get_array("id").tolist(), np.array(archive.x)))
        objectives = dict(zip(archive.get_array("id").tolist(), np.array(archive.f)))
        seen = run.optimizer.strategy.acquisition.seen
    assert seen
    for ids, everywhere, f, point, rows, distances in seen:
        expected = np.array([raw[i] for i in ids.tolist()]) * SCALE
        for values in everywhere:
            np.testing.assert_allclose(values, expected)
        np.testing.assert_array_equal(f, [objectives[i] for i in ids.tolist()])
        direct = np.linalg.norm(expected - point, axis=1)
        np.testing.assert_array_equal(rows, np.argsort(direct, kind="stable")[:3])
        np.testing.assert_allclose(distances, np.sort(direct)[:3])


def test_an_encoded_archive_refuses_what_would_hand_out_the_variables(
    checked_runtime: Any,
) -> None:
    refused: list[str] = []

    def read(archive: Any) -> None:
        for name in ("genomes", "extract"):
            with pytest.raises(AttributeError, match=r"are encoded\. Read archive\.x"):
                getattr(archive, name)
            refused.append(name)
        with pytest.raises(ValueError, match="read-only"):
            archive.x[0, 0] = 1.0

    optimizer = _optimizer(IndividualBased, ScalingEncoder(SCALE), read)
    with checked_runtime(optimizer, seed=0) as run:
        run.step()
        run.step()
    assert refused[:2] == ["genomes", "extract"]


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_the_archive_itself_is_read_without_an_encoder(
    strategy: type, checked_runtime: Any
) -> None:
    kinds: list[bool] = []

    def read(archive: Any) -> None:
        kinds.append(len(archive.genomes) == len(archive))

    with checked_runtime(_optimizer(strategy, None, read), seed=0) as run:
        run.run()
    assert kinds and all(kinds)


def test_an_encoded_archive_keeps_the_columns_it_does_not_encode(
    checked_runtime: Any,
) -> None:
    seen: list[int] = []
    missing = object()

    def read(archive: Any) -> None:
        columns = archive.columns
        with pytest.raises(TypeError):
            columns["f"] = np.zeros_like(columns["f"])
        squares = np.sum((np.array(archive.x) / SCALE) ** 2, axis=1)
        for f in (columns["f"], archive.f, archive.get("f"), archive.get_array("f")):
            np.testing.assert_allclose(np.asarray(f)[:, 0], squares)
        assert archive.get("missing", missing) is missing
        seen.append(len(archive))

    optimizer = _optimizer(IndividualBased, ScalingEncoder(SCALE), read)
    with checked_runtime(optimizer, seed=0) as run:
        run.step()
        run.step()
    assert seen
