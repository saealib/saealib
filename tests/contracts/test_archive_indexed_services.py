"""Contracts for indexed service query forms and hot-loop behavior."""

from __future__ import annotations

import cProfile
import importlib
import pstats
from typing import Any, cast

import numpy as np
import pytest
from _support.problems import single_symbol_object_space

from saealib.core import (
    DistanceService,
    EquivalenceService,
    FingerprintService,
)
from saealib.population import Archive, PopulationAttribute
from saealib.population.genome import DenseVectorBatch, ObjectBatch
from saealib.space import VectorSpace


def _attrs() -> list[PopulationAttribute]:
    return [
        PopulationAttribute("x", np.float64, (2,), default=np.nan),
        PopulationAttribute("f", np.float64, (1,), default=np.nan),
    ]


def test_exact_index_uses_numpy_canonicalization_and_no_archive_tree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive_module = importlib.import_module("saealib.population._archive")

    def fail_tree(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("exact identity must not construct Archive cKDTree")

    monkeypatch.setattr(archive_module, "cKDTree", fail_tree)
    space = VectorSpace(2, [-10.0, -10.0], [10.0, 10.0], atol=0.0, rtol=0.0)
    fingerprint = cast(FingerprintService, space.services.require("FingerprintService"))
    batch = DenseVectorBatch(np.random.default_rng(4).random((10_000, 10)))
    profile = cProfile.Profile()
    profile.runcall(fingerprint.fingerprint, batch)
    stats = pstats.Stats(profile)
    # One row generator and one ``tobytes`` call per row are intentional; a
    # Python canonicalization helper per element would exceed this budget.
    assert getattr(stats, "total_calls") < len(batch) * 3

    archive = Archive(_attrs(), space=space)
    archive.add(x=np.array([0.0, -0.0]), f=np.array([1.0]))
    archive.add(x=np.array([-0.0, 0.0]), f=np.array([2.0]))
    assert len(archive) == 1


def test_canonical_fingerprint_preserves_zero_and_nan_identity() -> None:
    """The -0.0 and NaN canonicalization properties remain unchanged."""
    space = VectorSpace(2, [-10.0, -10.0], [10.0, 10.0])
    service = cast(FingerprintService, space.services.require("FingerprintService"))
    zeros = service.fingerprint(DenseVectorBatch([[0.0, -0.0], [-0.0, 0.0]]))
    nans = service.fingerprint(DenseVectorBatch([[np.nan, 1.0], [np.nan, 1.0]]))
    assert zeros[0] == zeros[1]
    assert hash(zeros[0]) == hash(zeros[1])
    assert nans[0] == nans[1]
    assert hash(nans[0]) == hash(nans[1])


def test_equivalence_collection_query_is_one_pass_not_three_dimensional(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vector_module = importlib.import_module("saealib.space._vector")
    original_isclose = vector_module.np.isclose
    shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def record_isclose(left: Any, right: Any, **kwargs: Any) -> np.ndarray:
        shapes.append((np.shape(left), np.shape(right)))
        return original_isclose(left, right, **kwargs)

    monkeypatch.setattr(vector_module.np, "isclose", record_isclose)
    space = VectorSpace(2, [-10.0, -10.0], [10.0, 10.0], atol=1e-3)
    service = cast(EquivalenceService, space.services.require("EquivalenceService"))
    collection = DenseVectorBatch([[1.0, 1.0], [3.0, 3.0]])
    queries = DenseVectorBatch([[1.0001, 1.0001], [3.1, 3.1]])
    matches = service.find_matches(collection, queries)
    assert matches.tolist() == [0, -1]
    assert shapes
    assert all(len(left) <= 2 and len(right) <= 2 for left, right in shapes)
    assert all(left == collection.array.shape for left, _right in shapes)


def test_equivalence_bulk_query_compares_only_nearby_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vector_module = importlib.import_module("saealib.space._vector")
    original_isclose = vector_module.np.isclose
    shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def record_isclose(left: Any, right: Any, **kwargs: Any) -> np.ndarray:
        shapes.append((np.shape(left), np.shape(right)))
        return original_isclose(left, right, **kwargs)

    space = VectorSpace(2, [-10.0, -10.0], [10.0, 10.0], atol=1e-3)
    service = cast(EquivalenceService, space.services.require("EquivalenceService"))
    collection = DenseVectorBatch(
        np.arange(100, dtype=np.float64)[:, None] * np.array([0.1, 0.2])
    )
    queries = collection.take(np.arange(40, dtype=np.intp))
    expected = list(range(40))
    monkeypatch.setattr(vector_module.np, "isclose", record_isclose)
    matches = service.find_matches(collection, queries)
    assert matches.tolist() == expected
    assert shapes
    for left, right in shapes:
        assert left[0] < len(collection)
        assert left[1:] == (2,)
        assert right == left


def test_equivalence_bulk_query_keeps_first_match_tolerance_and_nonfinite_rules() -> (
    None
):
    space = VectorSpace(2, [-10.0, -10.0], [10.0, 10.0], atol=1e-3, rtol=1e-2)
    service = cast(EquivalenceService, space.services.require("EquivalenceService"))
    stored = np.array(
        [
            [0.0, 0.0],
            [-0.0, 0.0],
            [1.0005, 1.0],
            [1.0, 1.0],
            [np.nan, 2.0],
            [np.inf, 3.0],
            [5.0, -5.0],
        ],
        dtype=np.float64,
    )
    collection = DenseVectorBatch(stored)
    queries = np.array(
        [
            [0.0, 0.0],
            [-0.0, 0.0],
            [1.0004, 1.0],
            [1.0005, 1.0],
            [np.nan, 2.0],
            [np.inf, 3.0],
            [9.0, 9.0],
            [5.0, -5.0],
        ]
        * 5,
        dtype=np.float64,
    )
    queries_batch = DenseVectorBatch(queries)
    expected = []
    for row in queries_batch.array:
        matches = np.all(
            np.isclose(collection.array, row, atol=1e-3, rtol=1e-2), axis=1
        )
        expected.append(int(np.flatnonzero(matches)[0]) if matches.any() else -1)
    assert service.find_matches(collection, queries_batch).tolist() == expected


@pytest.mark.parametrize(
    ("atol", "rtol", "query", "stored_value"),
    [
        (1e-3, 0.0, -0.00022645551402256103, 0.0007735444859774391),
        (1e-3, 1e-2, -0.0006613939616705204, 0.0003452199779461848),
    ],
    ids=["atol-only", "atol-and-rtol"],
)
def test_equivalence_bulk_query_widens_rounded_tolerance_endpoints(
    atol: float, rtol: float, query: float, stored_value: float
) -> None:
    space = VectorSpace(1, [-10.0], [10.0], atol=atol, rtol=rtol)
    service = cast(EquivalenceService, space.services.require("EquivalenceService"))
    bound = atol + rtol * abs(query)
    assert np.isclose(stored_value, query, atol=atol, rtol=rtol)
    assert stored_value > query + bound
    stored = DenseVectorBatch(np.array([[stored_value]], dtype=np.float64))
    for count in (2, 31, 32, 64):
        queries = DenseVectorBatch(np.full((count, 1), query, dtype=np.float64))
        assert service.find_matches(stored, queries).tolist() == [0] * count
    multi = DenseVectorBatch(np.array([[stored_value], [query]], dtype=np.float64))
    queries = DenseVectorBatch(np.full((32, 1), query, dtype=np.float64))
    assert service.find_matches(multi, queries).tolist() == [0] * 32


@pytest.mark.parametrize("query_length", [31, 32, 64])
def test_equivalence_bulk_query_keeps_nonfinite_matches_in_nonfinite_collection(
    query_length: int,
) -> None:
    space = VectorSpace(1, [-10.0], [10.0])
    service = cast(EquivalenceService, space.services.require("EquivalenceService"))
    stored = DenseVectorBatch(
        np.array([[np.inf], [-np.inf], [np.nan]], dtype=np.float64)
    )
    for value, expected in ((np.inf, 0), (-np.inf, 1), (np.nan, -1)):
        queries = DenseVectorBatch(np.full((query_length, 1), value, dtype=np.float64))
        assert (
            service.find_matches(stored, queries).tolist() == [expected] * query_length
        )


def test_equivalence_bulk_query_returns_no_match_for_all_nonfinite_collection() -> None:
    space = VectorSpace(1, [-10.0], [10.0])
    service = cast(EquivalenceService, space.services.require("EquivalenceService"))
    stored = DenseVectorBatch(
        np.array([[np.inf], [-np.inf], [np.nan]], dtype=np.float64)
    )
    for count in (32, 64):
        queries = DenseVectorBatch(np.zeros((count, 1), dtype=np.float64))
        assert service.find_matches(stored, queries).tolist() == [-1] * count


def test_equivalence_bulk_query_keeps_indices_after_infinite_stored_row() -> None:
    space = VectorSpace(2, [0.0, 0.0], [1.0, 1.0])
    service = cast(EquivalenceService, space.services.require("EquivalenceService"))
    stored = DenseVectorBatch(
        [
            [np.inf, 0.0],
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
        ]
    )
    queries = DenseVectorBatch([[0.0, 0.0], [1.0, 1.0]] * 16)
    assert service.find_matches(stored, queries).tolist() == [1, 4] * 16


def test_equivalence_bulk_query_rejects_multiple_first_coordinate_candidates() -> None:
    space = VectorSpace(2, [-10.0, -10.0], [10.0, 10.0], atol=0.05)
    service = cast(EquivalenceService, space.services.require("EquivalenceService"))
    stored = DenseVectorBatch(np.array([[0.0, 0.9], [0.0, 1.1]], dtype=np.float64))
    query = np.array([[0.0, 1.0]], dtype=np.float64)
    queries = DenseVectorBatch(np.repeat(query, 32, axis=0))
    assert service.find_matches(stored, queries).tolist() == [-1] * 32


@pytest.mark.parametrize(
    ("stored_value", "query"),
    [
        (-1e-33, 1e-16),
        (1e-33, -1e-16),
    ],
    ids=["negative-stored", "positive-stored"],
)
def test_equivalence_bulk_query_covers_rounded_subtraction_cancellation(
    stored_value: float, query: float
) -> None:
    space = VectorSpace(1, [-10.0], [10.0])
    service = cast(EquivalenceService, space.services.require("EquivalenceService"))
    stored = DenseVectorBatch(np.array([[stored_value]], dtype=np.float64))
    for count in (31, 32, 64):
        queries = DenseVectorBatch(np.full((count, 1), query, dtype=np.float64))
        assert service.find_matches(stored, queries).tolist() == [0] * count


def _full_equivalence_matches(
    stored: np.ndarray,
    queries: np.ndarray,
    *,
    atol: float,
    rtol: float,
) -> list[int]:
    expected: list[int] = []
    for row in queries:
        matches = np.all(np.isclose(stored, row, atol=atol, rtol=rtol), axis=1)
        first = int(matches.argmax())
        expected.append(first if matches[first] else -1)
    return expected


def test_equivalence_bulk_query_uses_another_coordinate_when_first_is_shared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vector_module = importlib.import_module("saealib.space._vector")
    original_isclose = vector_module.np.isclose
    compared_sizes: list[int] = []

    def record_isclose(left: Any, right: Any, **kwargs: Any) -> np.ndarray:
        compared_sizes.append(int(np.shape(left)[0]))
        return original_isclose(left, right, **kwargs)

    space = VectorSpace(2, [-10.0, -10.0], [10.0, 10.0], atol=1e-3)
    service = cast(EquivalenceService, space.services.require("EquivalenceService"))
    stored = np.column_stack(
        [
            np.zeros(100, dtype=np.float64),
            np.arange(100, dtype=np.float64) * 0.1,
        ]
    )
    collection = DenseVectorBatch(stored)
    queries = DenseVectorBatch(
        np.tile(np.array([[0.0, 5.0]], dtype=np.float64), (32, 1))
    )
    monkeypatch.setattr(vector_module.np, "isclose", record_isclose)
    assert service.find_matches(collection, queries).tolist() == [50] * 32
    assert compared_sizes
    assert max(compared_sizes) < len(collection)


def test_equivalence_bulk_query_narrows_shared_coordinate_and_keeps_lowest_index() -> (
    None
):
    space = VectorSpace(2, [-10.0, -10.0], [10.0, 10.0], atol=1e-3)
    service = cast(EquivalenceService, space.services.require("EquivalenceService"))
    near_only = DenseVectorBatch(
        np.array([[0.0, 0.0015], [0.0, 0.0009], [0.0, 0.0]], dtype=np.float64)
    )
    query = DenseVectorBatch(np.zeros((32, 2), dtype=np.float64))
    assert service.find_matches(near_only, query).tolist() == [1] * 32

    unsorted = DenseVectorBatch(
        np.array([[0.0, 10.0], [0.0, 9.9], [0.0, 20.0]], dtype=np.float64)
    )
    query = DenseVectorBatch(
        np.tile(np.array([[0.0, 10.0]], dtype=np.float64), (32, 1))
    )
    assert service.find_matches(unsorted, query).tolist() == [0] * 32

    space = VectorSpace(2, [-10.0, -10.0], [10.0, 10.0], atol=0.4)
    service = cast(EquivalenceService, space.services.require("EquivalenceService"))
    corners = DenseVectorBatch(
        np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    )
    query = DenseVectorBatch(np.tile(np.array([[0.5, 0.5]], dtype=np.float64), (32, 1)))
    assert service.find_matches(corners, query).tolist() == [-1] * 32


@pytest.mark.parametrize(
    ("atol", "rtol"),
    [
        (0.0, 0.0),
        (1e-16, 0.0),
        (1e-3, 0.0),
        (1e-3, 1e-2),
        (1e6, 1e-9),
        (1e308, 0.0),
    ],
    ids=[
        "exact",
        "default-tolerance",
        "absolute",
        "mixed",
        "wide",
        "near-overflow",
    ],
)
def test_equivalence_bulk_query_matches_full_comparison_on_random_and_adversarial_rows(
    atol: float, rtol: float
) -> None:
    special = np.array(
        [
            0.0,
            -0.0,
            1.0,
            -1.0,
            1e-16,
            -1e-16,
            1e-3,
            -1e-3,
            1e-33,
            -1e-33,
            1e308,
            -1e308,
            np.finfo(np.float64).max,
            -np.finfo(np.float64).max,
            np.finfo(np.float64).tiny,
            -np.finfo(np.float64).tiny,
            np.nextafter(0.0, np.inf),
            np.nextafter(0.0, -np.inf),
            np.inf,
            -np.inf,
            np.nan,
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(20270101)
    for dimension in (1, 2, 3, 4):
        space = VectorSpace(
            dimension,
            [-10.0] * dimension,
            [10.0] * dimension,
            atol=atol,
            rtol=rtol,
        )
        service = cast(EquivalenceService, space.services.require("EquivalenceService"))
        stored = rng.choice(special, size=(40, dimension))
        stored[:10, 0] = 0.0
        stored[10:18, 0] = 1.0
        stored[18:22, 0] = -0.0
        stored[22:24] = stored[0]
        queries = rng.choice(special, size=(36, dimension))
        extra: list[np.ndarray] = []
        for index in range(8):
            query = queries[index].copy()
            if not np.all(np.isfinite(query)):
                query = np.zeros(dimension, dtype=np.float64)
                queries[index] = query
            bound = atol + rtol * np.abs(query)
            if not np.all(np.isfinite(bound)):
                continue
            for direction in (-1.0, 1.0):
                candidate = query.copy()
                with np.errstate(over="ignore", invalid="ignore"):
                    endpoint = query[0] + direction * bound[0]
                    candidate[0] = np.nextafter(
                        endpoint,
                        -np.inf if direction < 0.0 else np.inf,
                    )
                extra.append(candidate)
        if extra:
            stored = np.vstack([stored, np.asarray(extra, dtype=np.float64)])
        collection = DenseVectorBatch(stored)
        with np.errstate(over="ignore", invalid="ignore"):
            expected = _full_equivalence_matches(stored, queries, atol=atol, rtol=rtol)
        for length in (31, 36):
            batch = DenseVectorBatch(queries[:length])
            assert service.find_matches(collection, batch).tolist() == expected[:length]


def test_equivalence_single_query_preserves_first_match_and_nan_behavior() -> None:
    """Single-query lookup keeps first-match, tolerance, and NaN semantics."""
    space = VectorSpace(2, [-10.0, -10.0], [10.0, 10.0], atol=1e-3)
    service = cast(EquivalenceService, space.services.require("EquivalenceService"))
    collection = DenseVectorBatch(
        [[1.0, 1.0], [1.0005, 1.0005], [np.nan, 2.0], [3.0, 3.0]]
    )

    assert service.find_matches(
        collection, DenseVectorBatch([[1.0004, 1.0004]])
    ).tolist() == [0]
    assert service.find_matches(
        collection, DenseVectorBatch([[np.nan, 2.0]])
    ).tolist() == [-1]
    assert service.find_matches(
        collection, DenseVectorBatch([[9.0, 9.0]])
    ).tolist() == [-1]


def test_distance_knn_uses_lazy_service_tree_without_pairwise_distance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    space = VectorSpace(2, [-10.0, -10.0], [10.0, 10.0])
    service = cast(DistanceService, space.services.require("DistanceService"))
    collection = DenseVectorBatch([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    index = service.create_index(collection)
    assert getattr(index, "tree") is None

    def fail_pairwise(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("kNN must not materialize pairwise distances")

    monkeypatch.setattr(service, "pairwise_distance", fail_pairwise)
    indices, distances = service.query_knn(index, DenseVectorBatch([[0.0, 0.0]]), k=2)
    assert indices.tolist() == [0, 1]
    assert distances[0] == pytest.approx(0.0)
    assert getattr(index, "tree") is not None


def test_archive_knn_uses_builtin_service_index() -> None:
    """The built-in DistanceService owns the archive's lazy kNN index."""
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [3.0, 3.0]])
    space = VectorSpace(2, [-10.0, -10.0], [10.0, 10.0], atol=0.0, rtol=0.0)

    archive = Archive(_attrs(), space=space)
    for point in points:
        archive.add(x=point, f=np.array([0.0]))
    routed_indices, routed_distances = archive.get_knn(np.array([0.2, 0.1]), k=3)
    assert archive._kdtree is None
    assert archive._distance_index is not None
    service = cast(Any, space.services.require("DistanceService"))
    expected_index = service.create_index(archive.genomes)
    expected_indices, expected_distances = service.query_knn(
        expected_index, np.array([0.2, 0.1]), k=3
    )
    np.testing.assert_array_equal(expected_indices, routed_indices)
    np.testing.assert_allclose(expected_distances, routed_distances)


def test_archive_knn_keeps_unmarked_custom_distance_service() -> None:
    """A custom indexed service remains the owner of its kNN result."""
    calls: list[str] = []

    class CustomDistanceService:
        def create_index(self, genomes: DenseVectorBatch) -> object:
            calls.append("create")
            return genomes

        def query_knn(
            self, index: object, genomes: np.ndarray, k: int
        ) -> tuple[np.ndarray, np.ndarray]:
            calls.append("query")
            return np.array([2], dtype=np.intp), np.array([42.0])

    space = VectorSpace(2, [-10.0, -10.0], [10.0, 10.0], atol=0.0, rtol=0.0)
    archive = Archive(
        _attrs(), space=space, distance_service=cast(Any, CustomDistanceService())
    )
    archive.add(x=np.array([0.0, 0.0]), f=np.array([0.0]))
    archive.add(x=np.array([1.0, 0.0]), f=np.array([1.0]))
    archive.add(x=np.array([0.0, 1.0]), f=np.array([2.0]))

    indices, distances = archive.get_knn(np.array([0.0, 0.0]), k=1)
    assert calls == ["create", "query"]
    np.testing.assert_array_equal(indices, [2])
    np.testing.assert_array_equal(distances, [42.0])
    assert archive._kdtree is None


def test_archive_knn_falls_back_for_nonfinite_builtin_archive_rows() -> None:
    """Built-in service filtering of non-finite rows survives the fast path."""
    space = VectorSpace(2, [-10.0, -10.0], [10.0, 10.0], atol=0.0, rtol=0.0)
    archive = Archive(_attrs(), space=space)
    archive.add(x=np.array([np.nan, 0.0]), f=np.array([0.0]))
    archive.add(x=np.array([1.0, 0.0]), f=np.array([1.0]))
    archive.add(x=np.array([0.0, 2.0]), f=np.array([2.0]))

    indices, distances = archive.get_knn(np.array([0.0, 0.0]), k=3)

    np.testing.assert_array_equal(indices, [1, 2])
    np.testing.assert_allclose(distances, [1.0, 2.0])
    assert archive._kdtree is None
    assert archive._distance_index is not None


def test_append_archive_requires_no_identity_or_distance_service() -> None:
    attrs = [
        PopulationAttribute("f", np.float64, (1,), default=np.nan),
        PopulationAttribute("id", np.int64, (), default=-1),
        PopulationAttribute("request_id", np.int64, (), default=-1),
    ]
    archive = Archive(
        attrs,
        genomes=ObjectBatch(),
        duplicate_policy="append",
        space=single_symbol_object_space(),
    )
    assert archive._identity_mode == "none"
    assert archive._fingerprint_service is None
    assert archive._equivalence_service is None
    assert archive._distance_service is None
    archive.add(
        genome=ObjectBatch(["a"]),
        id=np.int64(1),
        request_id=np.int64(10),
        f=np.array([1.0]),
    )


def test_service_indexes_are_invalidated_after_value_structure_change() -> None:
    space = VectorSpace(2, [-100.0, -100.0], [100.0, 100.0], atol=0.0, rtol=0.0)
    archive = Archive(_attrs(), space=space)
    archive.add(x=np.array([0.0, 0.0]), f=np.array([0.0]))
    archive.add(x=np.array([1.0, 1.0]), f=np.array([1.0]))
    archive.get_knn(np.array([0.0, 0.0]), k=1)
    assert archive._fingerprint_index is not None
    assert archive._distance_index is not None

    archive.update_rows(np.array([0]), {"x": np.array([[100.0, 100.0]])})
    assert archive._fingerprint_index is None
    assert archive._distance_index is None
    indices, _distances = archive.get_knn(np.array([0.0, 0.0]), k=1)
    assert indices[0] == 1


def test_service_and_legacy_duplicate_results_are_identical() -> None:
    points = [
        np.array([0.0, 0.0]),
        np.array([1e-12, 0.0]),
        np.array([1.0, 1.0]),
        np.array([1.0, 1.0]),
        np.array([1.0005, 1.0]),
    ]

    def run(archive: Archive) -> tuple[list[int], int]:
        indices = [
            archive.add(x=point, f=np.array([float(i)]))
            for i, point in enumerate(points)
        ]
        return indices, len(archive)

    legacy_exact = run(Archive(_attrs()))
    service_exact = run(
        Archive(
            _attrs(),
            space=VectorSpace(2, [-10.0, -10.0], [10.0, 10.0], atol=0.0),
        )
    )
    assert service_exact == legacy_exact

    legacy_approx = run(Archive(_attrs(), atol=1e-3))
    service_approx = run(
        Archive(
            _attrs(),
            space=VectorSpace(2, [-10.0, -10.0], [10.0, 10.0], atol=1e-3),
        )
    )
    assert service_approx == legacy_approx
