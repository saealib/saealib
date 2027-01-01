from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache
from typing import TYPE_CHECKING, Any

import numpy as np

from saealib._observations import (
    OBSERVATION_SOURCES,
    OBSERVATION_STATUSES,
    ObservationBatch,
    ObservationRecords,
    ObservationSchema,
)
from saealib._public_module import _publish_public_module
from saealib.component.base import Component
from saealib.component.roles import (
    ParameterKind,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.evaluator import EvaluationResult
from saealib.exceptions import ValidationError
from saealib.population._population import (
    _CONSTRAINT_SOURCE_CODES,
    CONSTRAINT_SOURCE_COLUMN,
    OBJECTIVE_SOURCE_COLUMN,
    UNKNOWN_SOURCE_CODE,
)
from saealib.registry import register

if TYPE_CHECKING:
    from saealib.comparator import Comparator
    from saealib.population import Population
    from saealib.problem import Problem

_NO_DECLARATION = object()
_FILLED_ROWS_KEY = "_filled_rows"


@dataclass(frozen=True)
class FeedbackResult:
    """Validated values supplied to an algorithm tell operation."""

    candidate_ids: np.ndarray
    f: np.ndarray
    g: np.ndarray | None
    cv: np.ndarray | None
    evaluated_mask: np.ndarray
    source: np.ndarray
    artifacts: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Normalize owned arrays."""
        ids = _array(self.candidate_ids, np.int64, "candidate_ids")
        f = _array(self.f, np.float64, "f")
        mask = _array(self.evaluated_mask, bool, "evaluated_mask")
        source = _array(self.source, np.uint8, "source")
        if ids.ndim != 1 or f.ndim != 2 or len(ids) != len(f):
            raise ValidationError("feedback candidate_ids and f are misaligned")
        if mask.shape != ids.shape or source.shape != ids.shape:
            raise ValidationError("feedback masks must align with candidate_ids")
        if len(np.unique(ids)) != len(ids):
            raise ValidationError("feedback candidate_ids must be unique")
        if self.g is not None:
            g = _array(self.g, np.float64, "g")
            if g.ndim != 2 or g.shape[0] != len(ids):
                raise ValidationError("feedback g has an invalid shape")
            object.__setattr__(self, "g", _readonly(g))
        if self.cv is not None:
            cv = _array(self.cv, np.float64, "cv")
            if cv.shape != (len(ids),):
                raise ValidationError("feedback cv has an invalid shape")
            object.__setattr__(self, "cv", _readonly(cv))
        for name, arr in (
            ("candidate_ids", ids),
            ("f", f),
            ("evaluated_mask", mask),
            ("source", source),
        ):
            object.__setattr__(self, name, _readonly(arr))
        artifacts = {}
        for name, value in self.artifacts.items():
            arr = np.array(value, copy=True)
            if arr.dtype == object or arr.ndim == 0 or arr.shape[0] != len(ids):
                raise ValidationError(
                    "feedback artifacts must have the candidate row count"
                )
            if not arr.flags.c_contiguous:
                arr = np.ascontiguousarray(arr)
            artifacts[name] = _readonly(arr)
        object.__setattr__(self, "artifacts", artifacts)


def _readonly(arr: np.ndarray) -> np.ndarray:
    arr.flags.writeable = False
    return arr


def _array(value, dtype, name: str) -> np.ndarray:
    arr = np.asarray(value)
    expected = np.dtype(dtype)
    if arr.dtype == object or arr.dtype != expected:
        raise ValidationError(f"feedback {name} must have dtype {expected}")
    return np.array(arr, dtype=expected, order="C", copy=True)


@dataclass(frozen=True)
class SelectionPolicy:
    """Named total ordering for records competing for one value."""

    name: str = "source-fidelity-sequence-status-batch-index"
    # Measured evidence precedes model output; human and simulator sources are
    # ordered before surrogate output.
    source_priority: tuple[str, ...] = (
        "true",
        "human",
        "simulator",
        "surrogate",
        "imputed",
    )
    status_priority: tuple[str, ...] = ("ok", "failed", "timeout", "cancelled")
    _source_rank_table: np.ndarray = field(init=False, repr=False, compare=False)
    _status_rank_table: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Cache the tiny vocabulary rank tables for repeated hot-path calls."""
        object.__setattr__(
            self,
            "_source_rank_table",
            self._rank_table(OBSERVATION_SOURCES.names(), self.source_priority),
        )
        object.__setattr__(
            self,
            "_status_rank_table",
            self._rank_table(OBSERVATION_STATUSES.names(), self.status_priority),
        )

    @staticmethod
    def _rank_table(
        vocabulary_names: tuple[str, ...], priority: tuple[str, ...]
    ) -> np.ndarray:
        table = np.zeros(len(vocabulary_names), dtype=np.int64)
        for rank, name in enumerate(reversed(priority), start=1):
            if name in vocabulary_names:
                table[vocabulary_names.index(name)] = rank
        return table

    def source_rank(self, values: np.ndarray) -> np.ndarray:
        """Return descending priority ranks for source vocabulary values."""
        array = np.asarray(values)
        if array.dtype.kind in "iu":
            return self._source_rank_table[array.astype(np.intp, copy=False)]
        ranks = {
            name: len(self.source_priority) - i
            for i, name in enumerate(self.source_priority)
        }
        return np.fromiter(
            (ranks.get(str(value), 0) for value in array), dtype=np.int64
        )

    def status_rank(self, values: np.ndarray) -> np.ndarray:
        """Return descending priority ranks for status vocabulary values."""
        array = np.asarray(values)
        if array.dtype.kind in "iu":
            return self._status_rank_table[array.astype(np.intp, copy=False)]
        ranks = {
            name: len(self.status_priority) - i
            for i, name in enumerate(self.status_priority)
        }
        return np.fromiter(
            (ranks.get(str(value), 0) for value in array), dtype=np.int64
        )

    def select(
        self,
        candidate_positions: np.ndarray,
        source: np.ndarray,
        fidelity: np.ndarray,
        sequence: np.ndarray,
        status: np.ndarray,
        batch_index: np.ndarray,
    ) -> np.ndarray:
        """Return local rows selected by the declared lexicographic order."""
        source_rank = self.source_rank(source)
        status_rank = self.status_rank(status)
        order = np.lexsort(
            (
                batch_index,
                -status_rank,
                -sequence,
                -fidelity,
                -source_rank,
                candidate_positions,
            )
        )
        ordered_positions = candidate_positions[order]
        first = np.r_[
            True,
            ordered_positions[1:] != ordered_positions[:-1],
        ]
        return order[first]


@dataclass(frozen=True)
class FallbackPolicy:
    """Named policy for values which have no usable observation record."""

    name: str = "missing-value-mark-unusable"
    source: str = "imputed"

    def initialize(
        self, n: int, n_obj: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Create materialized missing values, source labels, and masks."""
        return (
            np.full((n, n_obj), np.nan, dtype=np.float64),
            np.full(n, OBJECTIVE_SOURCE_CODES.get(self.source, 2), dtype=np.uint8),
            np.zeros(n, dtype=bool),
        )


DEFAULT_SELECTION_POLICY = SelectionPolicy()
MISSING_VALUE_FALLBACK_POLICY = FallbackPolicy()


def _legacy_batch(evaluation: EvaluationResult) -> ObservationBatch:
    if evaluation.candidate_ids is None:
        raise ValidationError("evaluation candidate IDs are required")
    schema = ObservationSchema(
        objective_count=evaluation.f.shape[1],
        constraint_count=evaluation.g.shape[1],
    )
    return ObservationBatch.from_dense(
        schema,
        evaluation.candidate_ids,
        evaluation.f,
        evaluation.g,
        source="true",
        status="ok",
    )


def _candidate_ids_and_positions(candidates) -> tuple[np.ndarray, np.ndarray]:
    ids = _ids(candidates)
    order = np.argsort(ids, kind="stable")
    return ids, order


def _record_candidate_ids(records: ObservationRecords) -> np.ndarray:
    """Read single-candidate subjects without materializing record objects."""
    payload = records.column("subject_payload")
    array = np.asarray(payload)
    if array.ndim == 1:
        return np.asarray(array, dtype=np.int64)
    return np.asarray(array.reshape(len(records), -1)[:, 0], dtype=np.int64)


def _optional_column(records: ObservationRecords, name: str, default) -> np.ndarray:
    """Read an optional column while keeping dense batches compatible."""
    try:
        return records.column(name)
    except KeyError:
        result = np.empty(len(records), dtype=object)
        result[:] = default
    return result


def _metadata_numbers(
    values: np.ndarray, key: str | None, default: float
) -> np.ndarray:
    """Normalize optional numeric metadata without a hot-path object loop."""
    if len(values) == 0:
        return np.empty(0, dtype=np.float64)
    if values.dtype != object:
        return np.asarray(values, dtype=np.float64)
    if np.all(values == None):  # noqa: E711  # intentional object-column check
        return np.full(len(values), default, dtype=np.float64)
    try:
        return np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError):
        if key is None:
            return np.full(len(values), default, dtype=np.float64)
        return np.fromiter(
            (
                float(
                    item.get(key, default)
                    if isinstance(item, Mapping)
                    else getattr(item, key, default)
                )
                if item is not None
                else default
                for item in values
            ),
            dtype=np.float64,
            count=len(values),
        )


OBJECTIVE_SOURCE_CODES = {
    "true": 0,
    "surrogate": 1,
    "imputed": 2,
    "unknown": UNKNOWN_SOURCE_CODE,
}


def _set_objective_source(
    population: Population,
    values: dict[str, Any],
    codes: np.ndarray | int,
    n_rows: int,
) -> None:
    """Add per-row objective source codes to an ``update_rows`` value mapping.

    Does nothing when the population schema has no objective source column.
    """
    if OBJECTIVE_SOURCE_COLUMN in population.schema:
        values[OBJECTIVE_SOURCE_COLUMN] = np.array(
            np.broadcast_to(np.asarray(codes, dtype=np.uint8), (n_rows,))
        )


def _set_objectives_true(
    population: Population, values: dict[str, Any], n_rows: int
) -> None:
    """Mark the rows of an ``update_rows`` mapping as truly evaluated."""
    _set_objective_source(population, values, OBJECTIVE_SOURCE_CODES["true"], n_rows)


def _set_constraint_source(
    population: Population,
    values: dict[str, Any],
    codes: np.ndarray | int,
    n_rows: int,
) -> None:
    """Add per-row constraint source codes to an ``update_rows`` mapping."""
    if CONSTRAINT_SOURCE_COLUMN in population.schema:
        values[CONSTRAINT_SOURCE_COLUMN] = np.array(
            np.broadcast_to(np.asarray(codes, dtype=np.uint8), (n_rows,))
        )


def _set_constraints_true(
    population: Population, values: dict[str, Any], n_rows: int
) -> None:
    """Mark the constraint values of an ``update_rows`` mapping as evaluated."""
    _set_constraint_source(population, values, _CONSTRAINT_SOURCE_CODES["true"], n_rows)


@cache
def _objective_schema(n_obj: int) -> ObservationSchema:
    return ObservationSchema(objective_count=n_obj)


def _select_objective_records(
    records: ObservationRecords,
    record_positions: np.ndarray,
    valid_ids: np.ndarray,
    n_obj: int,
    selection_policy: SelectionPolicy,
) -> np.ndarray:
    """Select all objective indices with one columnar quantity filter."""
    objective_records = records.select(quantity_kind="objective")
    objective_indices = np.flatnonzero(records.column("quantity_kind") == "objective")
    objective_valid = valid_ids[objective_indices]
    if not np.all(objective_valid):
        objective_records = objective_records.take(np.flatnonzero(objective_valid))
        objective_indices = objective_indices[objective_valid]
    if len(objective_records) == 0:
        return np.empty(0, dtype=np.intp)
    quantity_index = np.asarray(
        objective_records.column("quantity_index"), dtype=np.intp
    )
    group = record_positions[objective_indices] * n_obj + quantity_index
    chosen = selection_policy.select(
        group,
        objective_records.columns["source"],
        np.zeros(len(objective_records), dtype=np.float64),
        np.zeros(len(objective_records), dtype=np.int64),
        objective_records.columns["status"],
        objective_indices.astype(np.int64),
    )
    return objective_indices[chosen]


def _materialize_legacy_mixed(
    candidates,
    prediction,
    evaluation: EvaluationResult | None,
    selection_policy: SelectionPolicy,
    fallback_policy: FallbackPolicy,
    n_obj: int,
) -> FeedbackResult:
    """Materialize the legacy dense path without building a merged record set."""
    ids, id_order = _candidate_ids_and_positions(candidates)
    n = len(ids)
    if prediction is not None and "objective" in prediction.quantities:
        predicted_values = prediction.quantities["objective"].value
        if predicted_values.shape != (n, n_obj):
            raise ValidationError(
                "prediction objective shape does not match candidates"
            )
    else:
        predicted_values = np.full((n, n_obj), np.nan, dtype=np.float64)
    if evaluation is not None and evaluation.candidate_ids is None:
        evaluation = None
    if evaluation is not None and evaluation.f.shape[1] != n_obj:
        raise ValidationError("evaluation objective shape does not match candidates")

    candidate_positions = np.repeat(np.arange(n, dtype=np.intp), n_obj)
    quantity_indices = np.tile(np.arange(n_obj, dtype=np.intp), n)
    values = predicted_values.reshape(-1)
    sources = np.full(len(values), 1, dtype=np.int8)
    statuses = np.zeros(len(values), dtype=np.int8)
    batch_index = np.arange(len(values), dtype=np.int64)

    if evaluation is not None:
        # This is the legacy-to-observation adapter.  The select/column calls
        # are the same boundary used by the general ObservationBatch path.
        assert evaluation.candidate_ids is not None
        true_batch = ObservationBatch.from_dense(
            _objective_schema(n_obj),
            evaluation.candidate_ids,
            evaluation.f,
            np.empty((len(evaluation.f), 0), dtype=np.float64),
            source="true",
            status="ok",
        )
        true_records = true_batch.records.select(quantity_kind="objective")
        true_ids = _record_candidate_ids(true_records)
        true_values = np.asarray(true_records.column("value"), dtype=np.float64)
        true_indices = np.asarray(true_records.column("quantity_index"), dtype=np.intp)
        true_sorted = np.searchsorted(ids[id_order], true_ids)
        if len(ids):
            true_valid = (true_sorted < len(ids)) & (
                ids[id_order[np.minimum(true_sorted, len(ids) - 1)]] == true_ids
            )
        else:
            true_valid = np.zeros(len(true_ids), dtype=bool)
        true_sorted = true_sorted[true_valid]
        true_indices = true_indices[true_valid]
        true_values = true_values[true_valid]
        true_positions = id_order[true_sorted]
        true_count = len(true_values)
        if true_count:
            candidate_positions = np.concatenate((candidate_positions, true_positions))
            quantity_indices = np.concatenate((quantity_indices, true_indices))
            values = np.concatenate((values, true_values))
            sources = np.concatenate((sources, np.zeros(true_count, dtype=np.int8)))
            statuses = np.concatenate((statuses, np.zeros(true_count, dtype=np.int8)))
            batch_index = np.concatenate(
                (batch_index, np.arange(true_count, dtype=np.int64) + len(batch_index))
            )

    group = candidate_positions * n_obj + quantity_indices
    selected = selection_policy.select(
        group,
        sources,
        np.zeros(len(values), dtype=np.float64),
        np.zeros(len(values), dtype=np.int64),
        statuses,
        batch_index,
    )
    f, selected_source, evaluated = fallback_policy.initialize(n, n_obj)
    selected_values = values[selected]
    selected_is_true = sources[selected] == 0
    usable = ~np.isnan(selected_values) & (
        selected_is_true | np.isfinite(selected_values)
    )
    selected_positions = candidate_positions[selected]
    selected_indices = quantity_indices[selected]
    f[selected_positions[usable], selected_indices[usable]] = selected_values[usable]
    selected_source[selected_positions[usable]] = np.where(
        sources[selected][usable] == 0,
        OBJECTIVE_SOURCE_CODES["true"],
        OBJECTIVE_SOURCE_CODES["surrogate"],
    ).astype(np.uint8)
    evaluated[selected_positions[usable]] = sources[selected][usable] == 0
    return FeedbackResult(ids, f, None, None, evaluated, selected_source)


def _materialize_feedback(
    candidates,
    prediction,
    evaluation,
    selection_policy: SelectionPolicy,
    fallback_policy: FallbackPolicy,
    n_obj: int,
    constraint_count: int = 0,
    include_constraints: bool = False,
) -> FeedbackResult:
    """Select and materialize dense feedback using columnar operations."""
    ids, id_order = _candidate_ids_and_positions(candidates)
    if not include_constraints and (
        evaluation is None or isinstance(evaluation, EvaluationResult)
    ):
        return _materialize_legacy_mixed(
            candidates,
            prediction,
            evaluation,
            selection_policy,
            fallback_policy,
            n_obj,
        )
    batches: list[ObservationBatch] = []
    if evaluation is not None:
        batches.append(
            evaluation
            if isinstance(evaluation, ObservationBatch)
            else _legacy_batch(evaluation)
        )
    if prediction is not None and "objective" in prediction.quantities:
        values = prediction.quantities["objective"].value
        if values.shape[0] != len(ids):
            raise ValidationError("prediction rows do not match candidates")
        batches.append(
            ObservationBatch.from_dense(
                ObservationSchema(objective_count=values.shape[1]),
                ids,
                values,
                np.empty((len(ids), 0), dtype=np.float64),
                source="surrogate",
                status="ok",
            )
        )
    if not batches:
        f, source, evaluated = fallback_policy.initialize(len(ids), n_obj)
        return FeedbackResult(ids, f, None, None, evaluated, source)

    records = ObservationRecords.concat([batch.records for batch in batches])
    if len(records) == 0:
        f, source, evaluated = fallback_policy.initialize(len(ids), n_obj)
        return FeedbackResult(ids, f, None, None, evaluated, source)
    record_ids = _record_candidate_ids(batches[0].records)
    if len(batches) > 1:
        record_ids = np.concatenate(
            [_record_candidate_ids(batch.records) for batch in batches]
        )
    sorted_positions = np.searchsorted(ids[id_order], record_ids)
    if len(ids):
        valid_ids = (sorted_positions < len(ids)) & (
            ids[id_order[np.minimum(sorted_positions, len(ids) - 1)]] == record_ids
        )
    else:
        valid_ids = np.zeros(len(record_ids), dtype=bool)
    positions = np.full(len(record_ids), -1, dtype=np.intp)
    positions[valid_ids] = id_order[sorted_positions[valid_ids]]
    all_kind = records.column("quantity_kind")
    all_index = records.column("quantity_index")
    all_values = np.asarray(records.column("value"), dtype=np.float64)
    all_source = records.column("source")
    all_status = records.column("status")
    if not include_constraints:
        selected = _select_objective_records(
            records, positions, valid_ids, n_obj, selection_policy
        )
    else:
        quantity_keys = np.empty(
            len(records), dtype=[("kind", "U32"), ("index", "U64")]
        )
        quantity_keys["kind"] = all_kind
        quantity_keys["index"] = np.asarray(all_index, dtype=str)
        unique_keys = np.unique(quantity_keys)
        selected_parts: list[np.ndarray] = []
        for key in unique_keys:
            kind = str(key["kind"])
            index_token = str(key["index"])
            try:
                index = int(index_token)
            except ValueError:
                index = index_token
            mask = (all_kind == kind) & (
                np.asarray(all_index, dtype=str) == index_token
            )
            mask &= valid_ids
            full_indices = np.flatnonzero(mask)
            if len(full_indices) == 0:
                continue
            # select() is the columnar filtering boundary; no ObservationRecord
            # is materialized while selecting a quantity.
            subset = records.select(quantity_kind=kind, quantity_index=index)
            subset_indices = np.flatnonzero(
                (all_kind == kind) & (np.asarray(all_index, dtype=str) == index_token)
            )
            subset_valid = valid_ids[subset_indices]
            if not np.all(subset_valid):
                subset = subset.take(np.flatnonzero(subset_valid))
                subset_indices = subset_indices[subset_valid]
            if len(subset) == 0:
                continue
            subset_ids = positions[subset_indices]
            fidelity = _metadata_numbers(
                _optional_column(subset, "fidelity", 0.0), None, 0.0
            )
            sequence = _metadata_numbers(
                _optional_column(subset, "provenance", None), "sequence", 0.0
            ).astype(np.int64)
            chosen = selection_policy.select(
                subset_ids,
                subset.columns["source"],
                fidelity,
                sequence,
                subset.columns["status"],
                subset_indices.astype(np.int64),
            )
            selected_parts.append(subset_indices[chosen])
        selected = (
            np.concatenate(selected_parts)
            if selected_parts
            else np.empty(0, dtype=np.intp)
        )
    f, selected_source, evaluated = fallback_policy.initialize(len(ids), n_obj)
    g = (
        np.full((len(ids), constraint_count), np.nan, dtype=np.float64)
        if include_constraints and constraint_count
        else None
    )
    cv = (
        np.full(len(ids), np.nan, dtype=np.float64)
        if include_constraints and np.any(all_kind[selected] == "cv")
        else None
    )
    if len(selected):
        selected_positions = positions[selected]
        selected_kind = all_kind[selected]
        selected_index = np.asarray(all_index[selected], dtype=np.intp)
        selected_value = all_values[selected]
        selected_ok = all_status[selected] == "ok"
        selected_is_true = all_source[selected] == "true"
        usable = (
            selected_ok
            & ~np.isnan(selected_value)
            & (selected_is_true | np.isfinite(selected_value))
        )
        objective = usable & (selected_kind == "objective")
        if np.any(selected_index[objective] >= n_obj):
            raise ValidationError("feedback objective index exceeds n_obj")
        f[selected_positions[objective], selected_index[objective]] = selected_value[
            objective
        ]
        source_names = all_source[selected]
        objective_source = source_names[objective]
        fallback_code = OBJECTIVE_SOURCE_CODES.get(fallback_policy.source, 2)
        selected_codes = np.full(len(objective_source), fallback_code, dtype=np.uint8)
        selected_codes = np.where(
            objective_source == "true",
            OBJECTIVE_SOURCE_CODES["true"],
            selected_codes,
        )
        selected_codes = np.where(
            objective_source == "surrogate",
            OBJECTIVE_SOURCE_CODES["surrogate"],
            selected_codes,
        )
        selected_codes = np.where(
            objective_source == "unknown",
            OBJECTIVE_SOURCE_CODES["unknown"],
            selected_codes,
        )
        selected_source[selected_positions[objective]] = selected_codes
        evaluated[selected_positions[objective]] = objective_source == "true"
        if g is not None:
            constraint = usable & (selected_kind == "constraint")
            if np.any(selected_index[constraint] >= constraint_count):
                raise ValidationError(
                    "feedback constraint index exceeds constraint_count"
                )
            g[selected_positions[constraint], selected_index[constraint]] = (
                selected_value[constraint]
            )
        if cv is not None:
            cv_mask = usable & (selected_kind == "cv")
            cv[selected_positions[cv_mask]] = selected_value[cv_mask]
    return FeedbackResult(ids, f, g, cv, evaluated, selected_source)


def _ids(candidates: Population) -> np.ndarray:
    if "id" not in candidates.schema:
        return np.arange(len(candidates), dtype=np.int64)
    return np.array(candidates.get_array("id"), dtype=np.int64, copy=True)


def _true_rows(
    candidates: Population, evaluation: EvaluationResult | None
) -> tuple[np.ndarray, np.ndarray]:
    ids = _ids(candidates)
    if evaluation is None or evaluation.candidate_ids is None:
        return ids, np.zeros(len(ids), dtype=bool)
    lookup = {int(value): i for i, value in enumerate(evaluation.candidate_ids)}
    mask = np.array([int(value) in lookup for value in ids], dtype=bool)
    return ids, mask


def _empty(n_obj: int) -> FeedbackResult:
    return FeedbackResult(
        np.empty(0, dtype=np.int64),
        np.empty((0, n_obj), dtype=np.float64),
        None,
        None,
        np.empty(0, dtype=bool),
        np.empty(0, dtype=np.uint8),
    )


class FeedbackBuilder(Component):
    """Build algorithm feedback from true and predicted values."""

    selection_policy = DEFAULT_SELECTION_POLICY
    fallback_policy = MISSING_VALUE_FALLBACK_POLICY

    @abstractmethod
    def build(
        self,
        candidates,
        prediction,
        evaluation,
        evaluated_indices,
        problem: Problem | None = None,
        *,
        population: Population,
        comparator: Comparator,
    ):
        """Return feedback aligned to candidate IDs."""


register_role(
    FeedbackBuilder,
    Role(
        name="feedback",
        methods=(
            RoleMethod(
                name="build",
                parameters=(
                    ParameterSpec("candidates"),
                    ParameterSpec("prediction"),
                    ParameterSpec("evaluation"),
                    ParameterSpec("evaluated_indices"),
                    ParameterSpec("problem", default=None),
                    ParameterSpec("population", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("comparator", kind=ParameterKind.KEYWORD_ONLY),
                ),
                returns="feedback aligned to the candidate IDs",
            ),
        ),
    ),
)


def _builder_problem(builder: FeedbackBuilder, problem: Problem | None) -> Problem:
    """Return the problem a builder call reads its objective count from.

    Parameters
    ----------
    builder : FeedbackBuilder
        Builder whose bound ``problem`` a run supplies.
    problem : Problem or None
        Problem the caller passed, or ``None`` to read the problem the run
        bound to the builder.

    Returns
    -------
    Problem
        The problem to read ``n_obj`` from.

    Raises
    ------
    ConfigurationError
        If no problem is passed and no run bound the builder; the code is
        ``component_unbound``.
    """
    return builder.problem if problem is None else problem


@register("feedback.TrueOnly")
class TrueOnly(FeedbackBuilder):
    """Return completed true objective rows."""

    _requires_predictions: bool = False

    def __init__(self) -> None:
        pass

    def build(
        self,
        candidates,
        prediction,
        evaluation,
        evaluated_indices,
        problem: Problem | None = None,
        *,
        population: Population,
        comparator: Comparator,
    ):
        """Build true-only feedback."""
        n_obj = _builder_problem(self, problem).n_obj
        if evaluation is None or evaluation.candidate_ids is None:
            return _empty(n_obj)
        if isinstance(evaluation, ObservationBatch):
            evaluation = ObservationBatch(
                schema=evaluation.schema,
                records=evaluation.records.select(source="true"),
            )
        result = _materialize_feedback(
            candidates,
            None,
            evaluation,
            self.selection_policy,
            self.fallback_policy,
            n_obj,
            constraint_count=(
                evaluation.g.shape[1]
                if isinstance(evaluation, EvaluationResult)
                else len(evaluation.schema.indices("constraint"))
            ),
            include_constraints=True,
        )
        cv = result.cv
        if cv is None and "cv" in candidates.schema:
            candidate_ids = _ids(candidates)
            candidate_cv = np.asarray(candidates.get_array("cv"), dtype=np.float64)
            lookup = {
                int(candidate_id): float(candidate_cv[row])
                for row, candidate_id in enumerate(candidate_ids)
            }
            cv = np.asarray(
                [lookup.get(int(value), 0.0) for value in result.candidate_ids],
                dtype=np.float64,
            )
        rows = result.evaluated_mask
        return FeedbackResult(
            result.candidate_ids[rows],
            result.f[rows],
            None if result.g is None else result.g[rows],
            None if cv is None else cv[rows],
            result.evaluated_mask[rows],
            result.source[rows],
        )


@register("feedback.Predicted")
class Predicted(FeedbackBuilder):
    """Return the objective prediction quantity with ``evaluated_mask`` false."""

    _requires_predictions: bool = True

    def __init__(self) -> None:
        pass

    def build(
        self,
        candidates,
        prediction,
        evaluation,
        evaluated_indices,
        problem: Problem | None = None,
        *,
        population: Population,
        comparator: Comparator,
    ):
        """Build predicted feedback."""
        if prediction is None or "objective" not in prediction.quantities:
            raise ValidationError("feedback.Predicted requires an objective quantity")
        ids = _ids(candidates)
        n = len(ids)
        values = prediction.value
        if values.shape[0] != n:
            raise ValidationError("prediction rows do not match candidates")
        mask = np.zeros(n, dtype=bool)
        return FeedbackResult(
            ids,
            np.array(values, dtype=np.float64, copy=True),
            None,
            None,
            mask,
            np.ones(n, dtype=np.uint8),
        )


@register("feedback.Mixed")
class Mixed(FeedbackBuilder):
    """Prefer true rows and fill the remainder from objective predictions."""

    _requires_predictions: bool = False

    def __init__(self) -> None:
        pass

    def build(
        self,
        candidates,
        prediction,
        evaluation,
        evaluated_indices,
        problem: Problem | None = None,
        *,
        population: Population,
        comparator: Comparator,
    ):
        """Build mixed feedback."""
        if (
            isinstance(evaluation, EvaluationResult)
            and evaluation.candidate_ids is None
        ):
            evaluation = None
        ids = _ids(candidates)
        n = len(ids)
        predicted = (
            None if prediction is None else prediction.quantities.get("objective")
        )
        if predicted is None:
            if isinstance(evaluation, ObservationBatch):
                n_obj = len(evaluation.schema.indices("objective"))
            else:
                n_obj = (
                    evaluation.f.shape[1]
                    if evaluation is not None
                    else _builder_problem(self, problem).n_obj
                )
        else:
            n_obj = predicted.value.shape[1]
        if (
            predicted is not None
            and evaluation is None
            and predicted.value.shape[1] != _builder_problem(self, problem).n_obj
        ):
            raise ValidationError(
                "prediction objective shape does not match candidates"
            )
        if predicted is not None and predicted.value.shape[1] != n_obj:
            raise ValidationError(
                "prediction objective shape does not match candidates"
            )
        result = _materialize_feedback(
            candidates,
            prediction,
            evaluation,
            self.selection_policy,
            self.fallback_policy,
            n_obj,
            constraint_count=(
                evaluation.g.shape[1]
                if isinstance(evaluation, EvaluationResult)
                else len(evaluation.schema.indices("constraint"))
                if isinstance(evaluation, ObservationBatch)
                else 0
            ),
            include_constraints=isinstance(evaluation, ObservationBatch),
        )
        # A prediction-only batch has no fallback values, preserving the legacy
        # source=1/NaN behavior until an explicit fallback wrapper is applied.
        if predicted is None and len(result.f) == n and result.g is None:
            result = FeedbackResult(
                result.candidate_ids,
                result.f,
                result.g,
                result.cv,
                result.evaluated_mask,
                np.where(~np.isnan(result.f).all(axis=1), result.source, 1),
            )
        return result


@register("feedback.NoFeedback")
class NoFeedback(FeedbackBuilder):
    """Return an empty feedback batch."""

    _requires_predictions: bool = False

    def __init__(self) -> None:
        pass

    def build(
        self,
        candidates,
        prediction,
        evaluation,
        evaluated_indices,
        problem: Problem | None = None,
        *,
        population: Population,
        comparator: Comparator,
    ):
        """Build empty feedback."""
        return _empty(_builder_problem(self, problem).n_obj)


@register("feedback.ComparatorWorstFallback")
class ComparatorWorstFallback(FeedbackBuilder):
    """Fill missing rows with the comparator's worst finite population objective."""

    def __init__(self, inner: FeedbackBuilder | None = None) -> None:
        self.inner = inner or Mixed()
        declaration = getattr(self.inner, "_requires_predictions", _NO_DECLARATION)
        if declaration is not _NO_DECLARATION:
            self._requires_predictions = declaration

    def build(
        self,
        candidates,
        prediction,
        evaluation,
        evaluated_indices,
        problem: Problem | None = None,
        *,
        population: Population,
        comparator: Comparator,
    ):
        """Build feedback and replace missing rows."""
        result = self.inner.build(
            candidates,
            prediction,
            evaluation,
            evaluated_indices,
            problem,
            population=population,
            comparator=comparator,
        )
        if len(result.candidate_ids) == 0:
            return result
        missing = np.flatnonzero(
            (result.source != 0) & np.any(~np.isfinite(result.f), axis=1)
        )
        if len(missing) == 0:
            return result
        order = np.asarray(comparator.sort_population(population))
        finite = np.asarray(
            np.isfinite(population.get_array("f")).all(axis=1), dtype=bool
        )
        order = order[finite[order]]
        if not len(order):
            return result
        fallback = np.array(
            population.get_array("f")[order[-1]], dtype=np.float64, copy=True
        )
        f = np.array(result.f, copy=True)
        f[missing] = fallback
        source = np.array(result.source, copy=True)
        source[missing] = np.uint8(
            OBJECTIVE_SOURCE_CODES["unknown"]
            if self.inner.fallback_policy.source == "unknown"
            else 2
        )
        artifacts = dict(result.artifacts)
        if result.g is None and result.cv is None:
            filled = (
                np.zeros(len(result.candidate_ids), dtype=bool)
                if _FILLED_ROWS_KEY not in artifacts
                else np.array(artifacts[_FILLED_ROWS_KEY], dtype=bool, copy=True)
            )
            fulfilled = np.zeros(len(result.candidate_ids), dtype=bool)
            fulfilled[missing] = True
            filled |= fulfilled
            artifacts[_FILLED_ROWS_KEY] = filled
        return FeedbackResult(
            result.candidate_ids,
            f,
            result.g,
            result.cv,
            result.evaluated_mask,
            source,
            artifacts,
        )


def _result_from_evaluation(evaluation, positions, mask, source):
    g = None if evaluation.g is None else evaluation.g[positions]
    return FeedbackResult(
        evaluation.candidate_ids[positions],
        evaluation.f[positions],
        g,
        None,
        np.array(mask, dtype=bool, copy=True),
        np.full(len(positions), source, dtype=np.uint8),
    )


__all__ = [
    "ComparatorWorstFallback",
    "FallbackPolicy",
    "FeedbackBuilder",
    "FeedbackResult",
    "Mixed",
    "NoFeedback",
    "Predicted",
    "SelectionPolicy",
    "TrueOnly",
]


def __getattr__(name: str) -> object:
    from saealib._migration import _missing_attribute

    raise _missing_attribute(__name__, name)


_publish_public_module("saealib", [FeedbackResult])
