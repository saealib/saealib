"""Contracts for indexed service query forms and hot-loop behavior."""

from __future__ import annotations

import cProfile
import importlib
import pstats
from typing import Any, cast

import numpy as np
import pytest

from saealib.population import Archive, PopulationAttribute
from saealib.population.genome import DenseVectorBatch, ObjectBatch
from saealib.space import (
    DistanceService,
    EquivalenceService,
    FingerprintService,
    ObjectSpace,
    VectorSpace,
)
from saealib.space.representation import Fixed, ParameterSpec, RepresentationSpec


def _attrs() -> list[PopulationAttribute]:
    return [
        PopulationAttribute("x", np.float64, (2,), default=np.nan),
        PopulationAttribute("f", np.float64, (1,), default=np.nan),
    ]


def _object_space() -> ObjectSpace:
    return ObjectSpace(
        RepresentationSpec(
            kind="sequence",
            parameters=(
                ParameterSpec(name="alphabet", value=Fixed(value=frozenset({"a"}))),
                ParameterSpec(name="min_length", value=Fixed(value=1)),
                ParameterSpec(name="max_length", value=Fixed(value=10)),
            ),
        )
    )


def test_exact_index_uses_numpy_canonicalization_and_no_archive_tree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive_module = importlib.import_module("saealib.population.archive")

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
    vector_module = importlib.import_module("saealib.space.vector")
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
        space=_object_space(),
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
