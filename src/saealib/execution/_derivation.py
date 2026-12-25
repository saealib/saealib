"""Derived constraint-violation values computed from raw constraint values."""

from __future__ import annotations

from collections.abc import Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import numpy as np

from saealib.exceptions import ValidationError
from saealib.problem.constraint import (
    ViolationAggregator,
    _constraint_matrix,
    _FunctionViolationAggregator,
    violation_amounts,
)

_AGGREGATION_SCOPE: ContextVar[str] = ContextVar(
    "saealib_aggregation_scope", default="trial"
)


@contextmanager
def _aggregation_scope(scope: str) -> Generator[None, None, None]:
    """Tag aggregator calls made inside the block with their reuse scope."""
    token = _AGGREGATION_SCOPE.set(scope)
    try:
        yield
    finally:
        _AGGREGATION_SCOPE.reset(token)


def _current_aggregation_scope() -> str:
    """Return the scope tag of the aggregator call now running."""
    return _AGGREGATION_SCOPE.get()


def _readonly(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        view = value.view()
        view.flags.writeable = False
        return view
    return value


def aggregate_violations(
    aggregator: Any, constraints: Sequence[Any], g: Any, x: Any
) -> np.ndarray:
    """Return one validated aggregate violation per row."""
    if aggregator is not None and not isinstance(aggregator, ViolationAggregator):
        if not callable(aggregator):
            raise ValidationError(
                "violation_aggregator must be a ViolationAggregator or callable, "
                f"not {type(aggregator).__name__}"
            )
        aggregator = _FunctionViolationAggregator(aggregator)
    g_values = _constraint_matrix(g, len(constraints))
    violations = violation_amounts(constraints, g_values)
    function = getattr(aggregator, "function", None)
    name = (
        "ViolationAggregator"
        if aggregator is None
        else getattr(function, "__name__", type(aggregator).__name__)
    )
    try:
        if aggregator is None:
            raw = np.sum(violations, axis=1)
        else:
            raw = aggregator.aggregate(
                _readonly(violations), _readonly(x), _readonly(g_values)
            )
    except ValidationError:
        raise
    except Exception as error:
        raise ValidationError(
            f"{name} failed to aggregate violations: {error}"
        ) from error
    invalid = f"{name} must return one non-negative value per row"
    try:
        result = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValidationError(invalid) from error
    expected = (violations.shape[0],)
    if result.shape != expected:
        raise ValidationError(
            f"{invalid} with shape {expected}, got shape {result.shape}"
        )
    if np.isnan(result).any() or (result < 0.0).any():
        raise ValidationError(f"{invalid}; got {result!r}")
    return result


def collection_x(collection: Any, rows: Any = None) -> Any:
    """Return the x values of rows as the collection stores them."""
    if "x" in collection.schema:
        values = collection.get_array("x")
        return values if rows is None else values[rows]
    genomes = collection.genomes
    return genomes if rows is None else genomes.take(rows)


def _true_rows(collection: Any, n_rows: int, column: str) -> np.ndarray:
    from saealib.feedback import OBJECTIVE_SOURCE_CODES, TRUE

    if column not in collection.schema:
        return np.ones(n_rows, dtype=bool)
    source = np.asarray(collection.get_array(column))[:n_rows]
    return source == OBJECTIVE_SOURCE_CODES[TRUE]


def derived_cv_columns(
    components: Iterable[Any],
) -> dict[str, tuple[str, str, str, str]]:
    """Collect the derived cv column declarations of ``components``."""
    derived: dict[str, tuple[str, str, str, str]] = {}
    for component in components:
        mapping = getattr(component, "_derived_cv_columns", None)
        if mapping:
            derived.update(mapping)
    return derived


_PERSONAL_BEST_COLUMNS = {
    "x": "pbest_x",
    "f": "pbest_f",
    "g": "pbest_g",
    "cv": "pbest_cv",
    "objective_source": "pbest_source",
}


def handover_columns(schema: Any) -> dict[str, str]:
    """Return which columns of ``schema`` hold a row's personal best, if any do."""
    if all(name in schema for name in _PERSONAL_BEST_COLUMNS.values()):
        return dict(_PERSONAL_BEST_COLUMNS)
    return {}


def _rows_to_hand_over(population: Any, columns: Mapping[str, str]) -> np.ndarray:
    """Return the rows without a value whose personal best has one."""
    from saealib.population.population import _rows_with_value

    if not columns:
        return np.empty(0, dtype=np.intp)
    best = np.asarray(population.get_array(columns["f"]), dtype=float)
    known = ~np.isnan(best).any(axis=1)
    return np.flatnonzero(~_rows_with_value(population) & known)


def hand_over_personal_bests(population: Any, columns: Mapping[str, str]) -> bool:
    """Give rows without a value their personal best; return whether any changed."""
    rows = _rows_to_hand_over(population, columns)
    if not len(rows):
        return False
    population.update_rows(
        rows,
        {
            name: population.get_array(source)[rows].copy()
            for name, source in columns.items()
            if name in population.schema
        },
    )
    return True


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
    from saealib.population.population import OBJECTIVE_SOURCE_COLUMN

    n_rows = len(collection)
    if not n_rows:
        return
    targets = [
        ("cv", ("g", None, None, OBJECTIVE_SOURCE_COLUMN)),
        *(derived_columns or {}).items(),
    ]
    for target, (g_name, x_name, valid_name, source_name) in targets:
        schema = collection.schema
        if target not in schema or g_name not in schema:
            continue
        if x_name is not None and x_name not in schema:
            continue
        get = collection.get_array
        g = np.asarray(get(g_name), dtype=float)[:n_rows]
        if target == "cv" and (g.ndim != 2 or not g.shape[1]):
            continue
        mask = ~np.isnan(g).reshape(n_rows, -1).any(axis=1)
        if valid_name is not None and valid_name in schema:
            valid = np.asarray(get(valid_name))[:n_rows]
            mask &= ~np.isnan(valid.reshape(n_rows, -1)).any(axis=1)
        if source_name is not None and (target != "cv" or true_only):
            mask &= _true_rows(collection, n_rows, source_name)
        if not mask.any():
            continue
        indices = np.flatnonzero(mask)
        x = (
            collection_x(collection, indices)
            if x_name is None
            else np.asarray(get(x_name))[indices]
        )
        derived = aggregate_violations(aggregator, constraints, g[indices], x)
        values = np.array(get(target)[:n_rows], dtype=float, copy=True)
        values[indices] = derived
        collection.update_array(target, values.astype(schema[target].dtype))


def rebuild_pareto_archive(archive: Any, pareto_archive: Any) -> Any:
    """Return a Pareto archive rebuilt from ``archive`` by its insertion rule."""
    from saealib.execution._archive_rows import add_owner_rows
    from saealib.execution._driver import _copy_collection

    rebuilt = _copy_collection(pareto_archive)
    rebuilt.clear()
    if len(archive):
        add_owner_rows(rebuilt, archive, range(len(archive)))
    return rebuilt
