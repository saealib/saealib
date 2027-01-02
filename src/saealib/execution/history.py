"""Execution history containers and generation summary recording."""

from __future__ import annotations

import inspect
from collections.abc import Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import Any, cast

import numpy as np

from saealib._annotations import signature
from saealib._migration import (
    _install_retired_member_descriptors,
    _missing_history_table_error,
    _visible_instance_dir,
    _wrap_keyword_member_check,
)
from saealib.evaluator import EvaluationStatus
from saealib.exceptions import ValidationError
from saealib.feedback import (
    OBJECTIVE_SOURCE_CODES,
)
from saealib.population._population import (
    OBJECTIVE_SOURCE_COLUMN,
    _in_bounds_rows,
    _rows_with_value,
)
from saealib.problem.constraint import _best_feasible_row, _feasible_rows
from saealib.space._services import DenseNumericView
from saealib.surrogate._prediction import _objective_values_only

_MISSING_TABLE = object()

SUPPORTED_HISTORY_TABLES = frozenset(
    {
        "summary",
        "front",
        "population",
        "surrogate_accuracy",
        "decision_candidates",
        "evaluation",
    }
)
_INTEGER_COLUMNS = frozenset(
    {
        "gen",
        "fe",
        "fe_before",
        "fe_after",
        "decision_count",
        "front_size",
        "size",
        "request_id",
        "sequence",
        "status_code",
        "attempt",
        "origin_decision_count",
        "origin_gen",
        "origin_kind",
        "charged",
        "confirmed",
    }
)


def _read_only_view(array: np.ndarray) -> np.ndarray:
    """Return a read-only view sharing memory when the dtype has a buffer format.

    A readonly memoryview base keeps NumPy from re-enabling writes through the
    view. Types without a buffer format, such as datetimes and timedeltas, get
    an independent read-only copy instead.
    """
    try:
        return np.asarray(memoryview(cast(Any, array)).toreadonly())
    except (TypeError, ValueError):
        copied = np.array(array, copy=True)
        copied.setflags(write=False)
        return copied


class History:
    """Store rows for a selected set of named execution tables."""

    def __init__(self, tables: Sequence[str] = ("summary",)) -> None:
        names = tuple(tables)
        unknown = sorted(set(names) - SUPPORTED_HISTORY_TABLES)
        if unknown:
            accepted = ", ".join(sorted(SUPPORTED_HISTORY_TABLES))
            raise ValidationError(
                f"Unknown history table(s): {', '.join(unknown)}. "
                f"Accepted history tables: {accepted}."
            )
        self._enabled = frozenset(names)
        self._region_ids: tuple[str, ...] = ()
        self._rows: dict[str, int] = {name: 0 for name in self._enabled}
        self._capacity: dict[str, int] = {name: 0 for name in self._enabled}
        self._columns: dict[str, dict[str, np.ndarray]] = {
            name: {} for name in self._enabled
        }
        self._record_modes: dict[str, str | None] = {
            name: None for name in self._enabled
        }
        self._block_columns: dict[str, dict[str, np.ndarray]] = {
            name: {} for name in self._enabled
        }
        self._block_offsets: dict[str, dict[str, np.ndarray]] = {
            name: {} for name in self._enabled
        }
        self._block_capacities: dict[str, dict[str, int]] = {
            name: {} for name in self._enabled
        }
        self._block_record_capacities: dict[str, dict[str, int]] = {
            name: {} for name in self._enabled
        }
        self._evaluation_keys: set[tuple[int, ...]] = set()
        self._surrogate_accuracy_keys: set[tuple[int, ...]] = set()

    def __dir__(self) -> list[str]:
        return _visible_instance_dir(self)

    def __setstate__(self, state: Mapping[str, Any]) -> None:
        """Restore a pickled recorder and add a missing ``origin_kind`` column.

        A recorder pickled before the ``origin_kind`` column existed reads those
        rows as flow evaluations (``0``).
        """
        self.__dict__.update(state)
        self._ensure_evaluation_origin_kind()

    def _ensure_evaluation_origin_kind(self) -> None:
        """Add the ``origin_kind`` column filled with ``0`` when it is missing."""
        if "evaluation" not in self._enabled:
            return
        stored = self._columns.get("evaluation")
        if not isinstance(stored, dict) or "origin_kind" in stored:
            return
        capacity = max(
            int(self._capacity.get("evaluation", 0)),
            int(self._rows.get("evaluation", 0)),
        )
        stored["origin_kind"] = np.zeros(capacity, dtype=np.int64)
        if self._capacity.get("evaluation", 0) < capacity:
            self._capacity["evaluation"] = capacity

    @property
    def enabled(self) -> frozenset[str]:
        """Return the enabled table names."""
        return self._enabled

    def is_enabled(self, name: str) -> bool:
        """Return whether a table is enabled."""
        return name in self._enabled

    def append(
        self, table: str = cast(str, _MISSING_TABLE), **columns: float | int
    ) -> None:
        """Append one row to an enabled table."""
        if table is _MISSING_TABLE:
            _missing_history_table_error(columns)
        if not self.is_enabled(table):
            return

        if self._record_modes[table] == "block":
            raise ValidationError(f"History table {table!r} requires append_block()")

        stored = self._columns[table]
        names = tuple(columns)
        if self._record_modes[table] == "scalar" and set(names) != set(stored):
            raise ValidationError(
                f"History table {table!r} columns changed from "
                f"{sorted(stored)!r} to {sorted(names)!r}"
            )
        if self._record_modes[table] is None:
            self._record_modes[table] = "scalar"
            stored.update(
                {name: np.empty(0, dtype=self._dtype_for(name)) for name in names}
            )
        elif not stored:
            stored.update(
                {name: np.empty(0, dtype=self._dtype_for(name)) for name in names}
            )

        values: dict[str, Any] = {}
        for name, value in columns.items():
            converted = np.asarray(value, dtype=self._dtype_for(name))
            if converted.ndim != 0:
                raise ValidationError(
                    f"History column {name!r} must receive one scalar value"
                )
            values[name] = converted.item()

        row = self._rows[table]
        capacity = self._capacity[table]
        if row == capacity:
            new_capacity = 1 if capacity == 0 else capacity * 2
            for name, array in stored.items():
                resized = np.empty(new_capacity, dtype=array.dtype)
                if row:
                    resized[:row] = array[:row]
                stored[name] = resized
            self._capacity[table] = new_capacity

        for name, value in values.items():
            stored[name][row] = value
        self._rows[table] = row + 1

    def append_block(
        self,
        table: str,
        blocks: Mapping[str, np.ndarray],
        **columns: float | int,
    ) -> None:
        """Append one row containing scalar and variable-length block columns."""
        if not self.is_enabled(table):
            return

        if self._record_modes[table] == "scalar":
            raise ValidationError(f"History table {table!r} requires append()")

        if not isinstance(blocks, Mapping):
            raise ValidationError("History blocks must be a mapping")
        block_names = tuple(blocks)
        if any(not isinstance(name, str) for name in block_names):
            raise ValidationError("History block column names must be strings")

        stored = self._columns[table]
        names = tuple(columns)
        if self._record_modes[table] == "block":
            if set(names) != set(stored):
                raise ValidationError(
                    f"History table {table!r} columns changed from "
                    f"{sorted(stored)!r} to {sorted(names)!r}"
                )
            if set(block_names) != set(self._block_columns[table]):
                raise ValidationError(
                    f"History table {table!r} block columns changed from "
                    f"{sorted(self._block_columns[table])!r} to "
                    f"{sorted(block_names)!r}"
                )

        scalar_values: dict[str, Any] = {}
        for name, value in columns.items():
            try:
                converted = np.asarray(value, dtype=self._dtype_for(name))
            except (TypeError, ValueError) as exc:
                raise ValidationError(
                    f"History column {name!r} cannot receive one scalar value"
                ) from exc
            if converted.ndim != 0:
                raise ValidationError(
                    f"History column {name!r} must receive one scalar value"
                )
            scalar_values[name] = converted.item()

        block_values: dict[str, np.ndarray] = {}
        for name in block_names:
            try:
                value_array = np.asarray(blocks[name])
            except (TypeError, ValueError) as exc:
                raise ValidationError(
                    f"History block column {name!r} must be a 2-D float64, "
                    "int64, or bool array"
                ) from exc
            if value_array.ndim != 2:
                raise ValidationError(
                    f"History block column {name!r} must be a 2-D float64, "
                    "int64, or bool array"
                )
            existing = self._block_columns[table].get(name)
            dtype = self._block_dtype(value_array)
            if dtype is None:
                raise ValidationError(
                    f"History block column {name!r} must be a 2-D float64, "
                    "int64, or bool array"
                )
            if existing is not None and dtype != existing.dtype:
                raise ValidationError(
                    f"History block column {name!r} changed its dtype category"
                )
            if existing is not None and value_array.shape[1] != existing.shape[1]:
                raise ValidationError(
                    f"History block column {name!r} changed its column count"
                )
            try:
                converted = np.asarray(value_array, dtype=dtype)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValidationError(
                    f"History block column {name!r} must be a 2-D float64, "
                    "int64, or bool array"
                ) from exc
            block_values[name] = converted

        if self._record_modes[table] is None:
            self._record_modes[table] = "block"
            stored.update(
                {name: np.empty(0, dtype=self._dtype_for(name)) for name in names}
            )
            for name, values in block_values.items():
                width = values.shape[1]
                self._block_columns[table][name] = np.empty(
                    (0, width), dtype=values.dtype
                )
                self._block_offsets[table][name] = np.empty(0, dtype=np.int64)
                self._block_capacities[table][name] = 0
                self._block_record_capacities[table][name] = 0

        row = self._rows[table]
        capacity = self._capacity[table]
        if row == capacity:
            new_capacity = 1 if capacity == 0 else capacity * 2
            for name, array in stored.items():
                resized = np.empty(new_capacity, dtype=array.dtype)
                if row:
                    resized[:row] = array[:row]
                stored[name] = resized
            self._capacity[table] = new_capacity

        for name, values in block_values.items():
            value_buffer = self._block_columns[table][name]
            offset_buffer = self._block_offsets[table][name]
            value_capacity = self._block_capacities[table][name]
            record_capacity = self._block_record_capacities[table][name]
            start = 0 if row == 0 else int(offset_buffer[row])
            end = start + len(values)

            if end > value_capacity:
                new_value_capacity = 1 if value_capacity == 0 else value_capacity
                while new_value_capacity < end:
                    new_value_capacity *= 2
                resized_values = np.empty(
                    (new_value_capacity, value_buffer.shape[1]),
                    dtype=value_buffer.dtype,
                )
                if start:
                    resized_values[:start] = value_buffer[:start]
                value_buffer = resized_values
                self._block_columns[table][name] = value_buffer
                self._block_capacities[table][name] = new_value_capacity

            if row + 1 > record_capacity:
                new_record_capacity = 1 if record_capacity == 0 else record_capacity
                while new_record_capacity < row + 1:
                    new_record_capacity *= 2
                resized_offsets = np.empty(new_record_capacity + 1, dtype=np.int64)
                if row:
                    resized_offsets[: row + 1] = offset_buffer[: row + 1]
                else:
                    resized_offsets[0] = 0
                offset_buffer = resized_offsets
                self._block_offsets[table][name] = offset_buffer
                self._block_record_capacities[table][name] = new_record_capacity

            if len(values):
                value_buffer[start:end] = values
            offset_buffer[row + 1] = end

        for name, value in scalar_values.items():
            stored[name][row] = value
        self._rows[table] = row + 1

    def table(self, name: str) -> Mapping[str, np.ndarray]:
        """Return active scalar-column rows as read-only views.

        The views share recorded memory and cannot be made writable. Block
        columns are not included; use :meth:`blocks` to read them.
        """
        if not self.is_enabled(name):
            raise ValidationError(f"History table {name!r} is not enabled")
        row = self._rows[name]
        result: dict[str, np.ndarray] = {}
        for column, array in self._columns[name].items():
            result[column] = _read_only_view(array[:row])
        return MappingProxyType(result)

    def blocks(self, table: str, column: str) -> tuple[np.ndarray, ...]:
        """Return each record's read-only two-dimensional block view.

        Views of a dtype with a buffer format share recorded memory and cannot
        be made writable; datetimes and timedeltas are independent read-only
        copies.
        """
        if not self.is_enabled(table):
            raise ValidationError(f"History table {table!r} is not enabled")
        if column not in self._block_columns[table]:
            raise ValidationError(
                f"History block column {table!r}/{column!r} is not available"
            )

        values = self._block_columns[table][column]
        offsets = self._block_offsets[table][column]
        result: list[np.ndarray] = []
        for index in range(self._rows[table]):
            start = int(offsets[index])
            end = int(offsets[index + 1])
            result.append(_read_only_view(values[start:end]))
        return tuple(result)

    def get(self, table: str, column: str) -> np.ndarray | tuple[np.ndarray, ...]:
        """Return a scalar or block column using its read-only views."""
        if not self.is_enabled(table):
            raise ValidationError(f"History table {table!r} is not enabled")

        if column in self._columns[table]:
            return self.table(table)[column]
        if column in self._block_columns[table]:
            return self.blocks(table, column)

        scalar_names = sorted(self._columns[table])
        block_names = sorted(self._block_columns[table])
        raise ValidationError(
            f"History column {table!r}/{column!r} is not available; "
            f"available scalar columns: {scalar_names!r}; "
            f"available block columns: {block_names!r}"
        )

    def records(self, table: str) -> Iterator[Mapping[str, Any]]:
        """Iterate over read-only, row-aligned records without copying row data.

        Block arrays use the same read-only views as :meth:`blocks`, including
        independent copies for dtypes without a buffer format.
        """
        if not self.is_enabled(table):
            raise ValidationError(f"History table {table!r} is not enabled")

        scalar_columns = self.table(table)
        block_columns = {
            column: self.blocks(table, column) for column in self._block_columns[table]
        }
        row_count = self._rows[table]

        def iter_records() -> Iterator[Mapping[str, Any]]:
            for row in range(row_count):
                record: dict[str, Any] = {
                    column: values[row].item()
                    for column, values in scalar_columns.items()
                }
                for column, blocks in block_columns.items():
                    record.setdefault(column, blocks[row])
                yield MappingProxyType(record)

        return iter_records()

    @staticmethod
    def _dtype_for(name: str) -> np.dtype:
        is_region_count = name.startswith("region_") and name.endswith("_iterations")
        return np.dtype(
            np.int64 if name in _INTEGER_COLUMNS or is_region_count else np.float64
        )

    @staticmethod
    def _block_dtype(array: np.ndarray) -> np.dtype | None:
        if array.dtype.kind == "b":
            return np.dtype(np.bool_)
        if array.dtype.kind in "iu":
            return np.dtype(np.int64)
        if array.dtype.kind == "f":
            return np.dtype(np.float64)
        return None


def _decision_blocks(
    problem: Any,
    candidates: Any,
    plan: Any,
    scores: Any,
    predictions: Any,
) -> dict[str, np.ndarray]:
    size = len(candidates)
    n_obj = int(problem.n_obj)
    candidate_ids = np.array(candidates.get_array("id"), copy=True).reshape((size, 1))
    selected = np.zeros((size, 1), dtype=bool)
    candidate_rows = {
        int(candidate_id): row
        for row, candidate_id in enumerate(candidates.get_array("id"))
    }
    for request in plan.requests:
        for candidate_id in request.candidate_ids:
            row = candidate_rows.get(int(candidate_id))
            if row is not None:
                selected[row, 0] = True
    acquisition_scores = np.full((size, 1), np.nan, dtype=np.float64)
    if scores is not None:
        try:
            score_values = np.array(scores, dtype=np.float64, copy=True)
        except (TypeError, ValueError):
            score_values = None
        if score_values is not None and score_values.shape == (size,):
            acquisition_scores[:, 0] = score_values
    prediction_mean = np.full((size, n_obj), np.nan, dtype=np.float64)
    prediction_std = np.full((size, n_obj), np.nan, dtype=np.float64)
    predictions = _objective_values_only(predictions)
    if predictions is not None:
        objective_quantity = predictions.quantities.get("objective")
        if objective_quantity is not None:
            try:
                mean_values = np.array(
                    objective_quantity.value, dtype=np.float64, copy=True
                )
            except (TypeError, ValueError):
                mean_values = None
            if mean_values is not None and mean_values.shape == (size, n_obj):
                prediction_mean = mean_values
            if objective_quantity.std is not None:
                try:
                    std_values = np.array(
                        objective_quantity.std, dtype=np.float64, copy=True
                    )
                except (TypeError, ValueError):
                    std_values = None
                if std_values is not None and std_values.shape == (size, n_obj):
                    prediction_std = std_values
    blocks: dict[str, np.ndarray] = {
        "candidate_ids": candidate_ids,
        "selected": selected,
        "acquisition_scores": acquisition_scores,
        "prediction_mean": prediction_mean,
        "prediction_std": prediction_std,
    }
    dense_view = cast(
        DenseNumericView | None,
        problem.space.services.get("DenseNumericView"),
    )
    if dense_view is not None:
        blocks["candidates"] = np.array(
            dense_view.get_view(candidates.genomes), dtype=np.float64, copy=True
        )
    return blocks


_EVALUATION_STATUS_CODES = {
    EvaluationStatus.PENDING: 0,
    EvaluationStatus.RUNNING: 1,
    EvaluationStatus.PARTIAL: 2,
    EvaluationStatus.COMPLETED: 3,
    EvaluationStatus.FAILED: 4,
    EvaluationStatus.CANCELLED: 5,
}


def _evaluation_status_code(status: object) -> int:
    try:
        return _EVALUATION_STATUS_CODES.get(EvaluationStatus(status), -1)
    except (TypeError, ValueError):
        return -1


def _arrival_record_key(arrival: Any) -> tuple[int, int, int, int, int]:
    """Return the history de-duplication key of one delivered delivered result."""
    return (
        int(arrival.request_id),
        int(arrival.sequence),
        _evaluation_status_code(arrival.block_status),
        int(arrival.attempt),
        int(arrival.serial),
    )


def _arrival_record_recorded(keys: set[tuple[int, ...]], key: tuple[int, ...]) -> bool:
    """Return whether a delivered result key is present, including restored rows."""
    return key in keys or key[:4] in keys


def _restore_evaluation_keys(history: History) -> None:
    """Rebuild the in-memory evaluation de-duplication keys from its rows."""
    if history._evaluation_keys:
        return
    try:
        columns = history.table("evaluation")
        request_ids = columns.get("request_id")
        sequences = columns.get("sequence")
        status_codes = columns.get("status_code")
        attempts = columns.get("attempt")
        if request_ids is None or sequences is None or status_codes is None:
            return
        if attempts is None:
            attempts = np.zeros(len(request_ids), dtype=np.int64)
        if (
            len(request_ids) != len(sequences)
            or len(request_ids) != len(status_codes)
            or len(request_ids) != len(attempts)
        ):
            return
        for request_id, sequence, status_code, attempt in zip(
            request_ids, sequences, status_codes, attempts, strict=True
        ):
            try:
                history._evaluation_keys.add(
                    (int(request_id), int(sequence), int(status_code), int(attempt))
                )
            except (TypeError, ValueError, OverflowError):
                continue
    except (AttributeError, TypeError, ValueError, OverflowError, ValidationError):
        return


def _restore_surrogate_accuracy_keys(history: History) -> None:
    """Rebuild surrogate de-duplication keys from restored table rows."""
    if history._surrogate_accuracy_keys:
        return
    try:
        columns = history.table("surrogate_accuracy")
        request_ids = columns.get("request_id")
        sequences = columns.get("sequence")
        if (
            request_ids is None
            or sequences is None
            or len(request_ids) != len(sequences)
        ):
            return
        status_codes = columns.get("status_code")
        if status_codes is None:
            status_codes = np.full(len(request_ids), -1, dtype=np.int64)
        attempts = columns.get("attempt")
        if attempts is None:
            attempts = np.zeros(len(request_ids), dtype=np.int64)
        for request_id, sequence, status_code, attempt in zip(
            request_ids, sequences, status_codes, attempts, strict=True
        ):
            try:
                history._surrogate_accuracy_keys.add(
                    (int(request_id), int(sequence), int(status_code), int(attempt))
                )
            except (TypeError, ValueError, OverflowError):
                continue
    except (AttributeError, TypeError, ValueError, OverflowError, ValidationError):
        return


def _empty_surrogate_accuracy_blocks(n_obj: int) -> dict[str, np.ndarray]:
    """Return empty float64 blocks with the objective width preserved."""
    empty = np.empty((0, n_obj), dtype=np.float64)
    return {"predicted": empty, "true": empty.copy()}


def _truly_evaluated_rows(population: Any) -> np.ndarray:
    """Mark the rows whose objectives come from a true evaluation.

    A population without an ``objective_source`` column marks every row that
    holds a value as truly evaluated.
    """
    if OBJECTIVE_SOURCE_COLUMN not in population.schema:
        return _rows_with_value(population)
    codes = np.asarray(population.get_array(OBJECTIVE_SOURCE_COLUMN))
    return codes == OBJECTIVE_SOURCE_CODES["true"]


def _generation_summary(
    problem: Any,
    population: Any,
    archive: Any,
    pareto_archive: Any,
) -> dict[str, float | int]:
    """Return the generation summary columns shared by both recorders."""
    n_obj = int(problem.n_obj)
    front_size = len(pareto_archive)
    summary: dict[str, float | int] = {"front_size": front_size}
    inside = np.flatnonzero(_in_bounds_rows(archive))
    if n_obj == 1 and len(inside):
        archive_f = archive.get_array("f")
        best = _best_feasible_row(archive, problem.constraints, problem.direction)
        if best is None:
            cv = np.asarray(archive.get_array("cv"), dtype=float)
            best = int(inside[int(np.argmin(cv[inside]))])
        summary["best_f"] = float(archive_f[best, 0])
    else:
        summary["best_f"] = np.nan
    if front_size:
        objective_values = pareto_archive.get_array("f")
        f_min = np.min(objective_values, axis=0)
        f_max = np.max(objective_values, axis=0)
        for index in range(n_obj):
            summary[f"f_min_{index}"] = float(f_min[index])
            summary[f"f_max_{index}"] = float(f_max[index])
    else:
        for index in range(n_obj):
            summary[f"f_min_{index}"] = np.nan
            summary[f"f_max_{index}"] = np.nan
    evaluated = _truly_evaluated_rows(population)
    if np.any(evaluated):
        feasible = _feasible_rows(population, problem.constraints, evaluated)
        summary["feasible_ratio"] = float(
            cast(int, np.count_nonzero(feasible))
            / cast(int, np.count_nonzero(evaluated))
        )
        summary["min_cv"] = float(
            np.min(np.asarray(population.get_array("cv"), dtype=float)[evaluated])
        )
    else:
        summary["feasible_ratio"] = np.nan
        summary["min_cv"] = np.nan
    return summary


def _front_blocks(pareto_archive: Any) -> dict[str, np.ndarray]:
    """Return the front table blocks for one Pareto archive."""
    return {"f": np.array(pareto_archive.get_array("f"), dtype=np.float64, copy=True)}


def _population_blocks(problem: Any, population: Any) -> dict[str, np.ndarray]:
    """Return the population table blocks for one population."""
    blocks: dict[str, np.ndarray] = {
        "f": np.array(population.get_array("f"), dtype=np.float64, copy=True)
    }
    dense_view = cast(
        DenseNumericView | None,
        problem.space.services.get("DenseNumericView"),
    )
    if dense_view is not None:
        blocks["x"] = np.array(
            population.get_array("x"),
            dtype=np.float64,
            copy=True,
        )
    return blocks


History.__init__ = _wrap_keyword_member_check(
    History.__init__, scope="history", owner="History"
)
History.append_block = _wrap_keyword_member_check(
    History.append_block, scope="history", owner="History.append_block"
)
History.blocks = _wrap_keyword_member_check(
    History.blocks, scope="history", owner="History.blocks"
)
History.get = _wrap_keyword_member_check(
    History.get, scope="history", owner="History.get"
)
History.records = _wrap_keyword_member_check(
    History.records, scope="history", owner="History.records"
)
# Keep the required-table signature while the sentinel catches missing-table calls.
_append_signature = signature(History.append)
cast(Any, History.append).__signature__ = _append_signature.replace(
    parameters=[
        parameter.replace(default=inspect.Parameter.empty)
        if parameter.name == "table"
        else parameter
        for parameter in _append_signature.parameters.values()
    ]
)
_install_retired_member_descriptors(History, "history")
