"""Execution history containers and generation summary recording."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import Any, cast

import numpy as np

from saealib.evaluators import EvaluationStatus
from saealib.exceptions import ValidationError
from saealib.feedback import (
    OBJECTIVE_SOURCE_CODES,
    TRUE,
)
from saealib.population.population import OBJECTIVE_SOURCE_COLUMN
from saealib.problem.constraint import _feasible_rows
from saealib.space import DenseNumericView

SUPPORTED_HISTORY_CHANNELS = frozenset(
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
    """Store rows for a selected set of named execution channels."""

    def __init__(self, channels: Sequence[str] = ("summary",)) -> None:
        names = tuple(channels)
        unknown = sorted(set(names) - SUPPORTED_HISTORY_CHANNELS)
        if unknown:
            raise ValidationError(f"Unknown history channel(s): {', '.join(unknown)}")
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
        self._evaluation_keys: set[tuple[int, int, int, int]] = set()
        self._surrogate_accuracy_keys: set[tuple[int, int, int, int]] = set()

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
        """Return the enabled channel names."""
        return self._enabled

    def is_enabled(self, name: str) -> bool:
        """Return whether a channel is enabled."""
        return name in self._enabled

    def append(self, channel: str, **columns: float | int) -> None:
        """Append one row to an enabled channel."""
        if not self.is_enabled(channel):
            return

        if self._record_modes[channel] == "block":
            raise ValidationError(
                f"History channel {channel!r} requires append_block()"
            )

        stored = self._columns[channel]
        names = tuple(columns)
        if self._record_modes[channel] == "scalar" and set(names) != set(stored):
            raise ValidationError(
                f"History channel {channel!r} columns changed from "
                f"{sorted(stored)!r} to {sorted(names)!r}"
            )
        if self._record_modes[channel] is None:
            self._record_modes[channel] = "scalar"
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

        row = self._rows[channel]
        capacity = self._capacity[channel]
        if row == capacity:
            new_capacity = 1 if capacity == 0 else capacity * 2
            for name, array in stored.items():
                resized = np.empty(new_capacity, dtype=array.dtype)
                if row:
                    resized[:row] = array[:row]
                stored[name] = resized
            self._capacity[channel] = new_capacity

        for name, value in values.items():
            stored[name][row] = value
        self._rows[channel] = row + 1

    def append_block(
        self,
        channel: str,
        blocks: Mapping[str, np.ndarray],
        **columns: float | int,
    ) -> None:
        """Append one row containing scalar and variable-length block columns."""
        if not self.is_enabled(channel):
            return

        if self._record_modes[channel] == "scalar":
            raise ValidationError(f"History channel {channel!r} requires append()")

        if not isinstance(blocks, Mapping):
            raise ValidationError("History blocks must be a mapping")
        block_names = tuple(blocks)
        if any(not isinstance(name, str) for name in block_names):
            raise ValidationError("History block column names must be strings")

        stored = self._columns[channel]
        names = tuple(columns)
        if self._record_modes[channel] == "block":
            if set(names) != set(stored):
                raise ValidationError(
                    f"History channel {channel!r} columns changed from "
                    f"{sorted(stored)!r} to {sorted(names)!r}"
                )
            if set(block_names) != set(self._block_columns[channel]):
                raise ValidationError(
                    f"History channel {channel!r} block columns changed from "
                    f"{sorted(self._block_columns[channel])!r} to "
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
            existing = self._block_columns[channel].get(name)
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

        if self._record_modes[channel] is None:
            self._record_modes[channel] = "block"
            stored.update(
                {name: np.empty(0, dtype=self._dtype_for(name)) for name in names}
            )
            for name, values in block_values.items():
                width = values.shape[1]
                self._block_columns[channel][name] = np.empty(
                    (0, width), dtype=values.dtype
                )
                self._block_offsets[channel][name] = np.empty(0, dtype=np.int64)
                self._block_capacities[channel][name] = 0
                self._block_record_capacities[channel][name] = 0

        row = self._rows[channel]
        capacity = self._capacity[channel]
        if row == capacity:
            new_capacity = 1 if capacity == 0 else capacity * 2
            for name, array in stored.items():
                resized = np.empty(new_capacity, dtype=array.dtype)
                if row:
                    resized[:row] = array[:row]
                stored[name] = resized
            self._capacity[channel] = new_capacity

        for name, values in block_values.items():
            value_buffer = self._block_columns[channel][name]
            offset_buffer = self._block_offsets[channel][name]
            value_capacity = self._block_capacities[channel][name]
            record_capacity = self._block_record_capacities[channel][name]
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
                self._block_columns[channel][name] = value_buffer
                self._block_capacities[channel][name] = new_value_capacity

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
                self._block_offsets[channel][name] = offset_buffer
                self._block_record_capacities[channel][name] = new_record_capacity

            if len(values):
                value_buffer[start:end] = values
            offset_buffer[row + 1] = end

        for name, value in scalar_values.items():
            stored[name][row] = value
        self._rows[channel] = row + 1

    def channel(self, name: str) -> Mapping[str, np.ndarray]:
        """Return active scalar-column rows as read-only views.

        The views share recorded memory and cannot be made writable. Block
        columns are not included; use :meth:`blocks` to read them.
        """
        if not self.is_enabled(name):
            raise ValidationError(f"History channel {name!r} is not enabled")
        row = self._rows[name]
        result: dict[str, np.ndarray] = {}
        for column, array in self._columns[name].items():
            result[column] = _read_only_view(array[:row])
        return MappingProxyType(result)

    def blocks(self, channel: str, column: str) -> tuple[np.ndarray, ...]:
        """Return each record's read-only two-dimensional block view.

        Views of a dtype with a buffer format share recorded memory and cannot
        be made writable; datetimes and timedeltas are independent read-only
        copies.
        """
        if not self.is_enabled(channel):
            raise ValidationError(f"History channel {channel!r} is not enabled")
        if column not in self._block_columns[channel]:
            raise ValidationError(
                f"History block column {channel!r}/{column!r} is not available"
            )

        values = self._block_columns[channel][column]
        offsets = self._block_offsets[channel][column]
        result: list[np.ndarray] = []
        for index in range(self._rows[channel]):
            start = int(offsets[index])
            end = int(offsets[index + 1])
            result.append(_read_only_view(values[start:end]))
        return tuple(result)

    def get(self, channel: str, column: str) -> np.ndarray | tuple[np.ndarray, ...]:
        """Return a scalar or block column using its read-only views."""
        if not self.is_enabled(channel):
            raise ValidationError(f"History channel {channel!r} is not enabled")

        if column in self._columns[channel]:
            return self.channel(channel)[column]
        if column in self._block_columns[channel]:
            return self.blocks(channel, column)

        scalar_names = sorted(self._columns[channel])
        block_names = sorted(self._block_columns[channel])
        raise ValidationError(
            f"History column {channel!r}/{column!r} is not available; "
            f"available scalar columns: {scalar_names!r}; "
            f"available block columns: {block_names!r}"
        )

    def records(self, channel: str) -> Iterator[Mapping[str, Any]]:
        """Iterate over read-only, row-aligned records without copying row data.

        Block arrays use the same read-only views as :meth:`blocks`, including
        independent copies for dtypes without a buffer format.
        """
        if not self.is_enabled(channel):
            raise ValidationError(f"History channel {channel!r} is not enabled")

        scalar_columns = self.channel(channel)
        block_columns = {
            column: self.blocks(channel, column)
            for column in self._block_columns[channel]
        }
        row_count = self._rows[channel]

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

    def _restore_channel(self, name: str, columns: Mapping[str, np.ndarray]) -> None:
        """Restore a channel's columns without appending rows one at a time."""
        if not self.is_enabled(name):
            raise ValidationError(f"History channel {name!r} is not enabled")

        restored: dict[str, np.ndarray] = {}
        row_count: int | None = None
        for column, values in columns.items():
            if not isinstance(column, str):
                raise ValidationError("History column names must be strings")
            try:
                array = np.asarray(values)
                if array.ndim != 1:
                    raise ValidationError(
                        f"History column {column!r} must be one-dimensional"
                    )
                if row_count is None:
                    row_count = len(array)
                elif len(array) != row_count:
                    raise ValidationError(
                        f"History channel {name!r} columns have different lengths"
                    )
                restored[column] = np.asarray(
                    array, dtype=self._dtype_for(column)
                ).copy()
            except (TypeError, ValueError) as exc:
                raise ValidationError(
                    f"History column {column!r} cannot be restored"
                ) from exc

        rows = 0 if row_count is None else row_count
        self._columns[name] = restored
        self._rows[name] = rows
        self._capacity[name] = rows
        self._record_modes[name] = "scalar" if restored else None

    def _ensure_scalar_columns(self, name: str, columns: Mapping[str, int]) -> None:
        """Add integer columns and fill earlier rows with their defaults."""
        if not self.is_enabled(name):
            return
        if self._record_modes[name] == "block":
            raise ValidationError(f"History channel {name!r} requires append_block()")
        stored = self._columns[name]
        capacity = self._capacity[name]
        for column, default in columns.items():
            if column in stored:
                continue
            values = np.full(
                capacity,
                default,
                dtype=self._dtype_for(column),
            )
            stored[column] = values

    def _restore_blocks(
        self,
        name: str,
        columns: Mapping[str, tuple[np.ndarray, np.ndarray]],
    ) -> None:
        """Restore block columns without appending rows one at a time."""
        if not self.is_enabled(name):
            raise ValidationError(f"History channel {name!r} is not enabled")

        restored_values: dict[str, np.ndarray] = {}
        restored_offsets: dict[str, np.ndarray] = {}
        record_count: int | None = None
        for column, pair in columns.items():
            if not isinstance(column, str):
                raise ValidationError("History block column names must be strings")
            try:
                values, offsets = pair
                value_array = np.asarray(values)
                offset_array = np.asarray(offsets)
            except (TypeError, ValueError) as exc:
                raise ValidationError(
                    f"History block column {column!r} cannot be restored"
                ) from exc
            if value_array.ndim != 2 or value_array.dtype not in {
                np.dtype(np.float64),
                np.dtype(np.int64),
                np.dtype(np.bool_),
            }:
                raise ValidationError(
                    f"History block column {column!r} must be a 2-D float64, "
                    "int64, or bool array"
                )
            if offset_array.ndim != 1 or offset_array.dtype != np.int64:
                raise ValidationError(
                    f"History block column {column!r} offsets must be int64"
                )
            if len(offset_array) == 0:
                raise ValidationError(
                    f"History block column {column!r} offsets are empty"
                )
            if offset_array[0] != 0:
                raise ValidationError(
                    f"History block column {column!r} offsets must start at zero"
                )
            if np.any(np.diff(offset_array) < 0):
                raise ValidationError(
                    f"History block column {column!r} offsets are not monotonic"
                )
            if int(offset_array[-1]) != len(value_array):
                raise ValidationError(
                    f"History block column {column!r} offsets do not match values"
                )
            current_records = len(offset_array) - 1
            if record_count is None:
                record_count = current_records
            elif current_records != record_count:
                raise ValidationError(
                    "History block columns have different record counts"
                )
            restored_values[column] = value_array.copy()
            restored_offsets[column] = offset_array.copy()

        if not restored_values:
            return

        expected_records = self._rows[name]
        if self._columns[name]:
            if record_count != expected_records:
                raise ValidationError(
                    "History block columns have a different number of records"
                )
        else:
            self._rows[name] = 0 if record_count is None else record_count
            self._capacity[name] = self._rows[name]

        self._block_columns[name] = restored_values
        self._block_offsets[name] = restored_offsets
        self._block_capacities[name] = {
            column: len(values) for column, values in restored_values.items()
        }
        self._block_record_capacities[name] = {
            column: len(offsets) - 1 for column, offsets in restored_offsets.items()
        }
        self._record_modes[name] = "block"

    def _block_storage(self, name: str) -> Mapping[str, tuple[np.ndarray, np.ndarray]]:
        """Return active block storage for checkpoint serialization."""
        if not self.is_enabled(name):
            raise ValidationError(f"History channel {name!r} is not enabled")
        row = self._rows[name]
        return MappingProxyType(
            {
                column: (
                    values[: int(offsets[row])],
                    offsets[: row + 1],
                )
                for column, values in self._block_columns[name].items()
                for offsets in (self._block_offsets[name][column],)
            }
        )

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
    if predictions is not None:
        objective_channel = predictions.channels.get("objective")
        if objective_channel is not None:
            try:
                mean_values = np.array(
                    objective_channel.value, dtype=np.float64, copy=True
                )
            except (TypeError, ValueError):
                mean_values = None
            if mean_values is not None and mean_values.shape == (size, n_obj):
                prediction_mean = mean_values
            if objective_channel.std is not None:
                try:
                    std_values = np.array(
                        objective_channel.std, dtype=np.float64, copy=True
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


def _restore_evaluation_keys(history: History) -> None:
    """Rebuild the in-memory evaluation de-duplication keys from its rows."""
    if history._evaluation_keys:
        return
    try:
        columns = history.channel("evaluation")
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
    """Rebuild surrogate de-duplication keys from restored channel rows."""
    if history._surrogate_accuracy_keys:
        return
    try:
        columns = history.channel("surrogate_accuracy")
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

    A population without an ``objective_source`` column marks every row as
    truly evaluated.
    """
    if OBJECTIVE_SOURCE_COLUMN not in population.schema:
        return np.ones(len(population), dtype=bool)
    codes = np.asarray(population.get_array(OBJECTIVE_SOURCE_COLUMN))
    return codes == OBJECTIVE_SOURCE_CODES[TRUE]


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
    if n_obj == 1 and len(archive):
        archive_f = archive.get_array("f")
        cv = archive.get_array("cv")
        feasible = np.flatnonzero(_feasible_rows(archive, problem.constraints))
        pool = feasible if len(feasible) else np.array([int(np.argmin(cv))])
        best = pool[
            np.argmax(archive_f[pool] @ np.asarray(problem.direction, dtype=float))
        ]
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
            np.count_nonzero(feasible) / np.count_nonzero(evaluated)
        )
        summary["min_cv"] = float(
            np.min(np.asarray(population.get_array("cv"), dtype=float)[evaluated])
        )
    else:
        summary["feasible_ratio"] = np.nan
        summary["min_cv"] = np.nan
    return summary


def _front_blocks(pareto_archive: Any) -> dict[str, np.ndarray]:
    """Return the front channel blocks for one Pareto archive."""
    return {"f": np.array(pareto_archive.get_array("f"), dtype=np.float64, copy=True)}


def _population_blocks(problem: Any, population: Any) -> dict[str, np.ndarray]:
    """Return the population channel blocks for one population."""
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
