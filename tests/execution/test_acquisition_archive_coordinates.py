"""An acquisition function reads candidates and archive in the same coordinates."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.component_fakes import ScalingEncoder

from saealib import (
    AcquisitionFunction,
    AcquisitionResult,
    GenerationBasedStrategy,
    IndividualBasedStrategy,
    LHSInitializer,
    Optimizer,
    PreSelectionStrategy,
    Problem,
    RBFSurrogate,
    max_gen,
)
from saealib.surrogate import GaussianKernel, GlobalSurrogateManager

SCALE = np.array([100.0, 1.0])


class _Reader(AcquisitionFunction):
    """Record the archive it reads, then run ``also`` on it."""

    reads = ()
    requires_uncertainty = False

    def __init__(self, also: Any = None) -> None:
        self.also = also
        self.seen: list[tuple[Any, ...]] = []

    def evaluate(
        self, candidates_x, prediction, archive, rng=None, *, progress, **options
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
        "surrogate_manager": GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
        "acquisition": _Reader(also),
        "feature_encoder": encoder,
    }
    built: dict[type, Any] = {
        IndividualBasedStrategy: lambda: IndividualBasedStrategy(0.25, **options),
        PreSelectionStrategy: lambda: PreSelectionStrategy(12, 3, **options),
        GenerationBasedStrategy: lambda: GenerationBasedStrategy(1, **options),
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
        initializer=LHSInitializer(12, 12, 0),
        termination=max_gen(3),
    )


STRATEGIES = (IndividualBasedStrategy, PreSelectionStrategy, GenerationBasedStrategy)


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
            with pytest.raises(AttributeError, match=r"Read the columns.*archive\.x"):
                getattr(archive, name)
            refused.append(name)
        with pytest.raises(ValueError, match="read-only"):
            archive.x[0, 0] = 1.0

    optimizer = _optimizer(IndividualBasedStrategy, ScalingEncoder(SCALE), read)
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


def test_an_encoded_archive_keeps_the_other_columns_and_row_count(
    checked_runtime: Any,
) -> None:
    seen: list[tuple[Any, ...]] = []
    missing = object()

    def read(archive: Any) -> None:
        columns = archive.columns
        with pytest.raises(TypeError):
            columns["f"] = np.zeros_like(columns["f"])
        seen.append(
            (
                np.array(columns["f"]),
                np.array(archive.f),
                np.array(archive.get("f")),
                np.array(archive.get_array("f")),
                archive.get("missing", missing) is missing,
                len(archive),
                len(archive.x),
                len(archive.get_array("id")),
            )
        )

    optimizer = _optimizer(IndividualBasedStrategy, ScalingEncoder(SCALE), read)
    with checked_runtime(optimizer, seed=0) as run:
        run.step()
        run.step()
    assert seen
    for columns_f, f, got, array, unknown, length, x_length, id_length in seen:
        np.testing.assert_array_equal(columns_f, f)
        np.testing.assert_array_equal(got, f)
        np.testing.assert_array_equal(array, f)
        assert unknown
        assert length == x_length == id_length > 0


def test_an_encoded_archive_answers_nearest_neighbours_at_the_boundaries(
    checked_runtime: Any,
) -> None:
    seen: list[tuple[Any, ...]] = []

    def read(archive: Any) -> None:
        x = np.array(archive.x)
        point = x[0] + 0.25
        empty_rows, empty_distances = archive.get_knn(point, 0)
        rows, distances = archive.get_knn(point, len(archive) + 5)
        seen.append(
            (x, point, empty_rows, empty_distances, rows, distances, len(archive))
        )

    optimizer = _optimizer(IndividualBasedStrategy, ScalingEncoder(SCALE), read)
    with checked_runtime(optimizer, seed=0) as run:
        run.step()
        run.step()
    assert seen
    for x, point, empty_rows, empty_distances, rows, distances, count in seen:
        assert isinstance(empty_rows, np.ndarray) and empty_rows.shape == (0,)
        assert isinstance(empty_distances, np.ndarray) and empty_distances.shape == (0,)
        direct = np.linalg.norm(x - point, axis=1)
        np.testing.assert_array_equal(rows, np.argsort(direct, kind="stable"))
        np.testing.assert_allclose(distances, np.sort(direct))
        assert len(rows) == len(distances) == count > 0
