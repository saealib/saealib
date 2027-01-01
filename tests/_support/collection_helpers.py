"""Snapshot and comparison helpers for populations and archives."""

from __future__ import annotations

from typing import Any

import numpy as np

from saealib import IMPUTED, SURROGATE, TRUE
from saealib.execution.commit import _AppendEvaluatedRows, _AppendUnevaluatedRows
from saealib.feedback import OBJECTIVE_SOURCE_CODES
from saealib.population import Population, PopulationAttribute
from saealib.population.genome import DenseVectorBatch
from saealib.population.population import (
    CONSTRAINT_SOURCE_COLUMN,
    OBJECTIVE_SOURCE_COLUMN,
)
from saealib.population.population import UNKNOWN_SOURCE_CODE as UNKNOWN_SOURCE_CODE


def collection_rows(collection: Any) -> dict[str, Any]:
    size = len(collection)
    return {
        "id": np.asarray(collection.get_array("id")[:size]).tolist(),
        "x": np.asarray(collection.get_array("x")[:size]).round(12).tolist(),
        "f": np.asarray(collection.get_array("f")[:size]).round(12).tolist(),
        "cv": np.asarray(collection.get_array("cv")[:size]).round(12).tolist(),
    }


def published_snapshot(runtime: Any) -> dict[str, Any]:
    return {
        "population": collection_rows(runtime.optimization.published.population),
        "archive": collection_rows(runtime.optimization.published.archive),
        "pareto_archive": collection_rows(
            runtime.optimization.published.pareto_archive
        ),
        "decision_count": runtime.optimization.decision_count,
        "step": runtime.optimization.step_index,
    }


def population_with_ids(ids: tuple[int, ...], *, default_id: int = -1) -> Population:
    """Return a population carrying explicit IDs that may repeat."""
    attrs = [
        PopulationAttribute("id", np.int64, (), default=default_id),
        PopulationAttribute("x", np.float64, (2,)),
        PopulationAttribute("vel", np.float64, (), default=1.5),
        PopulationAttribute("tag", object, (), default="a"),
    ]
    population = Population(attrs, init_capacity=max(len(ids), 1))
    values = np.arange(len(ids), dtype=float)
    population._extend_internal(
        {
            "x": np.zeros((len(ids), 2)),
            "vel": values + 1.5,
            "tag": np.array(
                [chr(ord("a") + index) for index in range(len(ids))], dtype=object
            ),
            "id": np.asarray(ids, dtype=np.int64),
        },
        preserve_ids=True,
        allow_duplicate_ids=True,
    )
    return population


def keep_evaluated_rows(population: Any, source: Any, rows: Any) -> None:
    """Append evaluated candidate rows to ``population`` with their IDs."""
    for row in rows:
        population._append_internal(
            {
                "genome": source.genomes.take([int(row)]),
                "f": np.asarray(source.get_array("f")[int(row)], dtype=float),
                "g": np.asarray(source.get_array("g")[int(row)], dtype=float),
                "cv": float(source.get_array("cv")[int(row)]),
                "id": int(source.get_array("id")[int(row)]),
                "objective_source": int(source.get_array("objective_source")[int(row)]),
            },
            preserve_ids=True,
        )


SAMPLE_GENOMES = np.array(
    [
        [-2.0, 1.0],
        [0.5, 2.5],
        [1.0, -1.0],
        [2.0, 0.0],
        [3.0, 3.0],
        [-1.0, 4.0],
        [4.0, -4.0],
        [-3.0, -2.0],
    ]
)
TRUE_SOURCE_CODE = int(OBJECTIVE_SOURCE_CODES[TRUE])
SURROGATE_SOURCE_CODE = int(OBJECTIVE_SOURCE_CODES[SURROGATE])
IMPUTED_SOURCE_CODE = int(OBJECTIVE_SOURCE_CODES[IMPUTED])


def collection_ids(collection: Any) -> list[int]:
    return np.asarray(collection.get_array("id"), dtype=np.int64).tolist()


def objective_source_codes(collection: Any) -> list[int]:
    return np.asarray(
        collection.get_array(OBJECTIVE_SOURCE_COLUMN), dtype=np.uint8
    ).tolist()


def constraint_source_codes(collection: Any) -> list[int]:
    return np.asarray(
        collection.get_array(CONSTRAINT_SOURCE_COLUMN), dtype=np.uint8
    ).tolist()


def assert_same_collections(left: Any, right: Any, names: tuple[str, ...]) -> None:
    assert collection_ids(left) == collection_ids(right)
    for name in names:
        a = np.asarray(left.get_array(name))
        b = np.asarray(right.get_array(name))
        if a.dtype.kind == "f":
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
        else:
            np.testing.assert_array_equal(a, b)


def assert_same_collection_rows(left: Any, right: Any, names: tuple[str, ...]) -> None:
    """Compare collections by candidate ID, ignoring row receipt order."""
    left_ids = np.asarray(collection_ids(left), dtype=np.int64)
    right_ids = np.asarray(collection_ids(right), dtype=np.int64)
    assert sorted(left_ids.tolist()) == sorted(right_ids.tolist())
    left_order = np.argsort(left_ids, kind="stable")
    right_order = np.argsort(right_ids, kind="stable")
    for name in names:
        a = np.asarray(left.get_array(name))[left_order]
        b = np.asarray(right.get_array(name))[right_order]
        if a.dtype.kind == "f":
            np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9)
        else:
            np.testing.assert_array_equal(a, b)


FOUR_POINT_GENOMES = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
FOUR_POINT_VALUES = np.array([[0.0], [3.0], [1.0], [2.0]])


def visible_collection_ids(collection: Any) -> list[int]:
    size = len(collection)
    return np.asarray(collection.get_array("id")[:size]).tolist()


def role_call_methods(runtime: Any, role: str) -> list[str]:
    """Return the method names the run recorded for one role, in call order."""
    return [
        record.method for record in runtime.hooks.trace or () if record.role == role
    ]


def dense_genomes(*rows: list[float]) -> DenseVectorBatch:
    return DenseVectorBatch(np.array(rows, dtype=float))


def column_values(collection: Any, name: str) -> list[Any]:
    return np.asarray(collection.get_array(name)).tolist()


def x_row_values(collection: Any) -> list[list[float]]:
    return np.asarray(collection.get_array("x")[: len(collection)]).tolist()


def evaluated_rows_request(f: float = -999.0, target: str = "archive") -> Any:
    return _AppendEvaluatedRows(
        dense_genomes([1.0, 1.0]), np.array([[f]]), target=target
    )


def unevaluated_rows_request(*rows: list[float], target: str = "archive") -> Any:
    return _AppendUnevaluatedRows(dense_genomes(*rows), target=target)


def assert_portable_values(value: Any) -> None:
    if isinstance(value, np.ndarray):
        assert value.dtype != object
        return
    if isinstance(value, dict):
        for key, item in value.items():
            assert isinstance(key, (str, int))
            assert_portable_values(item)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            assert_portable_values(item)
        return
    assert value is None or isinstance(value, (bool, int, float, str))
