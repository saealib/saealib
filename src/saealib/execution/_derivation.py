"""Derived constraint-violation values computed from raw constraint values."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from saealib.exceptions import ValidationError


def _aggregator_name(aggregator: Any) -> str:
    function = getattr(aggregator, "function", None)
    if function is not None:
        return getattr(function, "__name__", type(aggregator).__name__)
    if aggregator is None:
        return "ViolationAggregator"
    if isinstance(aggregator, type) or callable(aggregator) and not hasattr(
        aggregator, "aggregate"
    ):
        return getattr(aggregator, "__name__", type(aggregator).__name__)
    return type(aggregator).__name__


def violation_amounts(constraints: Sequence[Any], g: Any) -> np.ndarray:
    """Return the per-constraint violation amount for every row of ``g``."""
    from saealib.problem.constraint import EqualityConstraint, InequalityConstraint

    values = np.asarray(g, dtype=float)
    if values.ndim == 1:
        values = values[np.newaxis, :]
    if values.ndim != 2:
        raise ValidationError("constraint values must have shape (rows, constraints)")
    n_rows = values.shape[0]
    width = len(constraints)
    out = np.zeros((n_rows, width), dtype=float)
    usable = min(width, values.shape[1])
    for column in range(usable):
        constraint = constraints[column]
        column_values = values[:, column]
        violation = type(constraint).violation_from_value
        if violation is EqualityConstraint.violation_from_value:
            out[:, column] = np.maximum(
                0.0, np.abs(column_values) - float(constraint.tolerance)
            )
        elif violation is InequalityConstraint.violation_from_value:
            out[:, column] = np.maximum(
                0.0, column_values - float(constraint.threshold)
            )
        else:
            for row in range(n_rows):
                out[row, column] = float(
                    constraint.violation_from_value(float(column_values[row]))
                )
    return out


def _call_aggregator(
    aggregator: Any, violations: np.ndarray, x: Any, g: Any
) -> np.ndarray:
    if aggregator is None:
        return np.sum(violations, axis=1)
    if callable(getattr(type(aggregator), "aggregate", None)) and hasattr(
        aggregator, "aggregate"
    ):
        return aggregator.aggregate(violations, x, g)
    if callable(aggregator):
        return aggregator(violations, x, g)
    raise ValidationError(
        f"violation_aggregator must be a ViolationAggregator or callable, not "
        f"{type(aggregator).__name__}"
    )


def aggregate_violations(
    aggregator: Any,
    constraints: Sequence[Any],
    g: Any,
    x: Any,
) -> np.ndarray:
    """Return one validated aggregate violation per row."""
    violations = violation_amounts(constraints, g)
    name = _aggregator_name(aggregator)
    try:
        raw = _call_aggregator(aggregator, violations, x, g)
    except ValidationError:
        raise
    except Exception as error:
        raise ValidationError(f"{name} failed to aggregate violations: {error}") from error
    try:
        result = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValidationError(
            f"{name} must return one finite non-negative value per row"
        ) from error
    expected = (violations.shape[0],)
    if result.shape != expected:
        raise ValidationError(
            f"{name} must return one finite non-negative value per row with shape "
            f"{expected}, got shape {result.shape}"
        )
    if not np.isfinite(result).all() or (result < 0.0).any():
        raise ValidationError(
            f"{name} must return one finite non-negative value per row; got "
            f"{result!r}"
        )
    return result


def aggregate_rows(
    aggregator: Any,
    constraints: Sequence[Any],
    g: Any,
    x: Any,
) -> np.ndarray:
    """Alias for the single derivation entry point used by the runtime."""
    return aggregate_violations(aggregator, constraints, g, x)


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
