"""Derived constraint-violation values computed from raw constraint values."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from saealib.exceptions import ValidationError
from saealib.problem.constraint import (
    ViolationAggregator,
    _constraint_matrix,
    _FunctionViolationAggregator,
    violation_amounts,
)


def _aggregator_name(aggregator: Any) -> str:
    function = getattr(aggregator, "function", None)
    if function is not None:
        return getattr(function, "__name__", type(aggregator).__name__)
    if aggregator is None:
        return "ViolationAggregator"
    return type(aggregator).__name__


def _readonly_array(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        view = value.view()
        view.flags.writeable = False
        return view
    return value


def _call_aggregator(
    aggregator: Any, violations: np.ndarray, x: Any, g: Any
) -> np.ndarray:
    if aggregator is None:
        return np.sum(violations, axis=1)
    return aggregator.aggregate(
        _readonly_array(violations), _readonly_array(x), _readonly_array(g)
    )


def aggregate_violations(
    aggregator: Any,
    constraints: Sequence[Any],
    g: Any,
    x: Any,
) -> np.ndarray:
    """Return one validated aggregate violation per row."""
    if aggregator is not None and not isinstance(aggregator, ViolationAggregator):
        if callable(aggregator):
            aggregator = _FunctionViolationAggregator(aggregator)
        else:
            raise ValidationError(
                "violation_aggregator must be a ViolationAggregator or callable, "
                f"not {type(aggregator).__name__}"
            )
    g_values = _constraint_matrix(g, len(constraints))
    violations = violation_amounts(constraints, g_values)
    name = _aggregator_name(aggregator)
    try:
        raw = _call_aggregator(aggregator, violations, x, g_values)
    except ValidationError:
        raise
    except Exception as error:
        raise ValidationError(
            f"{name} failed to aggregate violations: {error}"
        ) from error
    try:
        result = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValidationError(
            f"{name} must return one non-negative value per row"
        ) from error
    expected = (violations.shape[0],)
    if result.shape != expected:
        raise ValidationError(
            f"{name} must return one non-negative value per row with shape "
            f"{expected}, got shape {result.shape}"
        )
    if np.isnan(result).any() or (result < 0.0).any():
        raise ValidationError(
            f"{name} must return one non-negative value per row; got {result!r}"
        )
    return result


def collection_x(collection: Any, rows: Any = None) -> Any:
    """Return the x values of rows as the collection stores them.

    Vector populations and archives expose them in their ``x`` column.  Other
    representations have no ``x`` column, so their stored genome batch is what
    x is.
    """
    if "x" in collection.schema:
        values = collection.get_array("x")
        return values if rows is None else values[rows]
    genomes = collection.genomes
    if rows is None:
        return genomes
    return genomes.take(rows)


def _true_rows(collection: Any, n_rows: int, column: str | None = None) -> np.ndarray:
    from saealib.feedback import OBJECTIVE_SOURCE_CODES, TRUE
    from saealib.population.population import OBJECTIVE_SOURCE_COLUMN

    if column is None:
        column = OBJECTIVE_SOURCE_COLUMN
    if column not in collection.schema:
        return np.ones(n_rows, dtype=bool)
    source = np.asarray(collection.get_array(column))[:n_rows]
    return source == OBJECTIVE_SOURCE_CODES[TRUE]


def _update_column(collection: Any, name: str, values: np.ndarray) -> None:
    dtype = collection.schema[name].dtype
    collection.update_array(name, values.astype(dtype))


def rederive_collection_cv(
    collection: Any,
    *,
    constraints: Sequence[Any],
    aggregator: Any,
    derived_columns: Mapping[str, tuple[str, str, str, str]] | None = None,
    true_only: bool = True,
) -> None:
    """Re-derive ``cv`` and declared derived columns of one collection.

    A derived declaration is ``(g, x, valid, origin)``: the origin column, when
    present, keeps rows whose origin is not a true evaluation untouched.
    """
    n_rows = len(collection)
    if "g" in collection.schema and "cv" in collection.schema and n_rows:
        g = np.asarray(collection.get_array("g"), dtype=float)[:n_rows]
        if g.ndim == 2 and g.shape[1]:
            mask = (
                _true_rows(collection, n_rows)
                if true_only
                else np.ones(n_rows, dtype=bool)
            )
            mask &= ~np.isnan(g).any(axis=1)
            if mask.any():
                indices = np.flatnonzero(mask)
                x = collection_x(collection, indices)
                derived = aggregate_violations(aggregator, constraints, g[indices], x)
                values = np.array(
                    collection.get_array("cv")[:n_rows], dtype=float, copy=True
                )
                values[indices] = derived
                _update_column(collection, "cv", values)
    for target, (g_name, x_name, valid_name, source_name) in (
        derived_columns or {}
    ).items():
        if (
            target not in collection.schema
            or g_name not in collection.schema
            or x_name not in collection.schema
            or not n_rows
        ):
            continue
        g = np.asarray(collection.get_array(g_name), dtype=float)[:n_rows]
        mask = ~np.isnan(g).reshape(n_rows, -1).any(axis=1)
        if valid_name in collection.schema:
            valid = np.asarray(collection.get_array(valid_name))[:n_rows]
            mask &= ~np.isnan(valid.reshape(n_rows, -1)).any(axis=1)
        mask &= _true_rows(collection, n_rows, source_name)
        if not mask.any():
            continue
        indices = np.flatnonzero(mask)
        x = np.asarray(collection.get_array(x_name))[indices]
        derived = aggregate_violations(aggregator, constraints, g[indices], x)
        values = np.array(collection.get_array(target)[:n_rows], dtype=float, copy=True)
        values[indices] = derived
        _update_column(collection, target, values)


def rebuild_pareto_archive(archive: Any, pareto_archive: Any) -> Any:
    """Return a Pareto archive rebuilt from ``archive`` by its insertion rule."""
    from saealib.execution._archive_rows import add_owner_rows
    from saealib.execution._driver import _copy_collection

    rebuilt = _copy_collection(pareto_archive)
    rebuilt.clear()
    if len(archive):
        add_owner_rows(rebuilt, archive, range(len(archive)))
    return rebuilt
