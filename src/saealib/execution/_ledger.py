"""The ledger through which every true evaluation of a run is issued.

A component returns an :class:`EvaluationPlan`; the ledger assigns the request
IDs, takes an independent genome snapshot of every request, submits within the
configured capacity and budget, applies the evaluator's updates, and records
what was charged and what came back.  It owns no optimization state and makes
no policy decisions: splitting, replicate aggregation, reuse, and publication
belong to the runtime.

The module is independent of the driven runtime components and the
evaluation scheduler.
"""

from __future__ import annotations

import enum
import hashlib
import pickle
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from math import fsum
from typing import Any, NoReturn

import numpy as np

from saealib._observations import PortableValue
from saealib.component.position import Position
from saealib.evaluators import (
    _STOP_AT_FIRST_ROW_FAILURE,
    EvaluationErrorInfo,
    EvaluationHandle,
    EvaluationRequest,
    EvaluationStatus,
    EvaluationUpdate,
    Evaluator,
    PendingEvaluation,
    _row_nan_error,
)
from saealib.exceptions import (
    BudgetExhaustedError,
    CheckpointError,
    EvaluationFatalError,
    EvaluationProtocolError,
    ValidationError,
)
from saealib.population.genome import GenomeBatch
from saealib.problem.problem import _problem_identity, _ProblemIdentity

_EXTERNAL_ID_METADATA = "external_id"
_ATTEMPT_METADATA = "attempt"
_FIDELITY_METADATA = "fidelity"


def _reject_fidelity_metadata(metadata: Mapping[str, Any]) -> None:
    """Refuse a request that gives its fidelity in metadata."""
    if _FIDELITY_METADATA in metadata:
        raise ValidationError(
            "a request's fidelity belongs in the dedicated fidelity field, "
            "not in metadata"
        )


_COST_METADATA = "estimated_cost"

_STATE_VERSION = 5

_TERMINAL_STATUSES = frozenset(
    {
        EvaluationStatus.COMPLETED,
        EvaluationStatus.FAILED,
        EvaluationStatus.CANCELLED,
    }
)

_ACCEPTED_STATUSES = _TERMINAL_STATUSES | frozenset(
    {EvaluationStatus.RUNNING, EvaluationStatus.PARTIAL}
)


class _RequestState(enum.Enum):
    """State of one physical submission."""

    WAITING = "waiting"
    LIVE = "live"
    SETTLED_OPEN = "settled-open"
    CLOSED = "closed"
    UNKNOWN = "unknown"


class _TicketState(enum.Enum):
    """Submission state of one plan ticket."""

    OPEN = "open"
    SUSPENDED = "suspended"
    RELEASED = "released"
    CANCELLED = "cancelled"


class _ClosingReason(enum.Enum):
    """Reason a record receives a generated final arrival."""

    CANCELLED_SUBMITTED = "cancelled-submitted"
    CANCELLED_WAITING = "cancelled-waiting"
    BUDGET_EXHAUSTED = "budget-exhausted"
    EMPTY_REQUEST = "empty-request"
    SUBMISSION_ABORTED_WAVE = "submission-aborted-wave"
    SUBMISSION_ABORTED_PLAN = "submission-aborted-plan"
    SUBMISSION_FAILED = "submission-failed"
    TIMEOUT = "timeout"


class _FailureOutcome(enum.Enum):
    """What happens to one failed attempt."""

    RETRIED = "retried"
    GIVEN_BACK = "given-back"
    FINAL = "final"


_SUBMITTED_REASONS = frozenset(
    {
        _ClosingReason.CANCELLED_SUBMITTED,
        _ClosingReason.SUBMISSION_ABORTED_WAVE,
        _ClosingReason.SUBMISSION_FAILED,
        _ClosingReason.TIMEOUT,
    }
)


def _read_only(values: Any, *, dtype: np.dtype, ndim: int, name: str) -> np.ndarray:
    """Return an owned, read-only copy of *values* with the given dtype."""
    array = np.asarray(values)
    if array.dtype != dtype or array.ndim != ndim:
        raise ValidationError(f"{name} must have dtype {dtype} and ndim {ndim}")
    owned = np.array(array, dtype=dtype, order="C", copy=True)
    owned.flags.writeable = False
    return owned


def _wrap(tag: bytes, payload: bytes) -> bytes:
    """Return *payload* tagged and length-delimited."""
    return tag + b":" + str(len(payload)).encode() + b":" + payload


def _encode(value: Any, *, where: str, error: type[Exception]) -> bytes:
    """Encode one value with a type tag and an explicit length."""
    if isinstance(value, Position):
        return _wrap(b"P", str(value).encode())
    if isinstance(value, bool):
        return _wrap(b"B", b"1" if value else b"0")
    if type(value) is int:
        return _wrap(b"I", str(value).encode())
    if type(value) is float:
        if not np.isfinite(value):
            raise error(f"{where} must be finite")
        return _wrap(b"F", float.hex(value).encode())
    if isinstance(value, str):
        return _wrap(b"S", value.encode())
    if value is None:
        return _wrap(b"N", b"")
    if isinstance(value, np.generic):
        return _encode(value.item(), where=where, error=error)
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            raise error(f"{where} must not use object dtype")
        array = np.ascontiguousarray(value)
        shape = _encode(
            tuple(int(size) for size in array.shape), where=where, error=error
        )
        return _wrap(b"A", array.dtype.str.encode() + shape + array.tobytes())
    if isinstance(value, Mapping):
        entries = []
        for key, item in value.items():
            if not isinstance(key, str):
                raise error(f"{where} keys must be strings")
            entries.append(
                (
                    _encode(key, where=where, error=error),
                    _encode(item, where=f"{where}[{key!r}]", error=error),
                )
            )
        entries.sort(key=lambda entry: entry[0])
        count = _encode(len(entries), where=where, error=error)
        return _wrap(b"D", count + b"".join(key + item for key, item in entries))
    if isinstance(value, tuple):
        count = _encode(len(value), where=where, error=error)
        return _wrap(
            b"T",
            count
            + b"".join(
                _encode(item, where=f"{where}[{index}]", error=error)
                for index, item in enumerate(value)
            ),
        )
    if isinstance(value, list):
        count = _encode(len(value), where=where, error=error)
        return _wrap(
            b"L",
            count
            + b"".join(
                _encode(item, where=f"{where}[{index}]", error=error)
                for index, item in enumerate(value)
            ),
        )
    raise error(
        f"{where} must be a primitive, a Position, a NumPy array, a mapping, "
        "or a sequence"
    )


def _digest(*parts: bytes) -> str:
    """Return the SHA-256 hex digest of the length-delimited *parts*."""
    digest = hashlib.sha256()
    for part in parts:
        digest.update(_wrap(b"C", part))
    return digest.hexdigest()


def _checkpoint_error(message: str, cause: BaseException | None = None) -> NoReturn:
    """Raise one checkpoint failure with an optional cause."""
    error = CheckpointError(message)
    if cause is None:
        raise error
    raise error from cause


def _require_fields(
    mapping: Mapping[str, Any], names: tuple[str, ...], where: str
) -> None:
    """Refuse a state that omitted a required field."""
    for name in names:
        if name not in mapping:
            _checkpoint_error(f"{where} is missing {name}")


def _portable_copy(value: Any, *, where: str, error: type[Exception]) -> Any:
    """Return a portable copy of *value* keeping its sequence shapes."""
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, np.generic):
        return _portable_copy(value.item(), where=where, error=error)
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            raise error(f"{where} must not use object dtype")
        array = np.array(value, copy=True)
        array.flags.writeable = False
        return array
    if isinstance(value, Mapping):
        copied: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise error(f"{where} keys must be strings")
            copied[key] = _portable_copy(item, where=f"{where}[{key!r}]", error=error)
        return copied
    if isinstance(value, tuple):
        return tuple(
            _portable_copy(item, where=f"{where}[{index}]", error=error)
            for index, item in enumerate(value)
        )
    if isinstance(value, list):
        return [
            _portable_copy(item, where=f"{where}[{index}]", error=error)
            for index, item in enumerate(value)
        ]
    raise error(f"{where} must be a primitive, a NumPy array, a mapping, or a sequence")


def _genome_codec(problem: Any) -> Any:
    """Return the problem's GenomeCodec service when it has one."""
    space = getattr(problem, "space", None)
    services = getattr(space, "services", None)
    getter = getattr(services, "get", None)
    if not callable(getter):
        return None
    codec = getter("GenomeCodec")
    return codec if callable(getattr(codec, "encode", None)) else None


def _genome_digest(genomes: GenomeBatch, codec: Any) -> str | None:
    """Return the digest of the codec's encoded genomes, or None.

    ``None`` means the codec does not know these genomes, so the batch has no
    logical identity to deduplicate on.
    """
    if codec is None:
        return None
    try:
        payload = codec.encode(genomes)
        encoded = _encode(payload, where="genome payload", error=ValidationError)
    except ValidationError:
        return None
    return _digest(encoded)


def _encode_genomes(genomes: GenomeBatch, codec: Any) -> Any:
    """Return the codec's output for *genomes*, unchanged in shape."""
    if codec is None:
        _checkpoint_error(
            "missing_genome_codec: the problem search space offers no GenomeCodec"
        )
    try:
        payload = codec.encode(genomes)
    except ValidationError as exc:
        _checkpoint_error(f"the genome codec cannot encode the batch: {exc}", exc)
    return _portable_copy(payload, where="genome payload", error=CheckpointError)


def _rows_for(candidates: Any, candidate_ids: np.ndarray) -> np.ndarray:
    """Return the candidate rows that hold *candidate_ids*, in that order."""
    source = None
    getter = getattr(candidates, "get_array", None)
    if callable(getter):
        try:
            source = getter("id")
        except (KeyError, ValueError):
            source = None
    for attribute in ("ids", "candidate_ids"):
        if source is None:
            source = getattr(candidates, attribute, None)
    if source is None:
        raise EvaluationProtocolError("the candidate population has no candidate IDs")
    source = np.asarray(source, dtype=np.int64)
    index: dict[int, int] = {}
    duplicate: set[int] = set()
    for row, value in enumerate(source.tolist()):
        value = int(value)
        if value in index:
            duplicate.add(value)
        else:
            index[value] = row
    try:
        rows = [index[int(candidate_id)] for candidate_id in candidate_ids]
    except KeyError:
        raise EvaluationProtocolError(
            "an evaluated candidate is not in the candidate population"
        ) from None
    if any(int(candidate_id) in duplicate for candidate_id in candidate_ids):
        raise EvaluationProtocolError(
            "an evaluated candidate is not in the candidate population"
        )
    return np.asarray(rows, dtype=np.intp)


def _request_x_rows(request: _Request, candidate_ids: list[int]) -> Any:
    """Return the request solutions for ``candidate_ids`` as stored."""
    from saealib.population.genome import DenseVectorBatch, GenomeBatch

    source_ids = np.asarray(request.candidate_ids, dtype=np.int64)
    index = {int(value): row for row, value in enumerate(source_ids.tolist())}
    positions = [index[int(value)] for value in candidate_ids]
    payload = request.payload
    if payload is None:
        payload = request.payload_rows
    if payload is None:
        return np.empty((len(candidate_ids), 0), dtype=float)
    if isinstance(payload, DenseVectorBatch):
        return payload.array[positions]
    if isinstance(payload, GenomeBatch):
        return payload.take(positions)
    try:
        return np.asarray(payload, dtype=float)[positions]
    except (TypeError, ValueError):
        return payload


def _valid_rows(
    update: EvaluationUpdate,
) -> tuple[
    list[int],
    list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    EvaluationErrorInfo | None,
]:
    """Return result rows without NaN channels and the first row failure."""
    result = update.result
    if result is None or len(update.candidate_ids) == 0:
        return [], [], None
    ids = [int(candidate_id) for candidate_id in update.candidate_ids]
    f = np.asarray(result.f, dtype=np.float64)
    g = np.asarray(result.g, dtype=np.float64)
    cost = (
        np.full(len(ids), np.nan, dtype=np.float64)
        if result.cost is None
        else np.asarray(result.cost, dtype=np.float64)
    )
    noise = (
        np.full(f.shape, np.nan, dtype=np.float64)
        if result.noise is None
        else np.asarray(result.noise, dtype=np.float64)
    )
    valid_ids: list[int] = []
    values: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    first_error: EvaluationErrorInfo | None = None
    for index, candidate_id in enumerate(ids):
        error = _row_nan_error(candidate_id, f[index], g[index])
        if error is not None:
            if first_error is None:
                first_error = EvaluationErrorInfo(
                    type(error).__name__,
                    str(error),
                    _live_exception=error,
                )
            continue
        valid_ids.append(candidate_id)
        values.append((f[index], g[index], cost[index], noise[index]))
    return valid_ids, values, first_error


def _is_protected_failure(error: EvaluationErrorInfo | None) -> bool:
    """Return whether a failure is an interrupt or timeout NaN must not mask."""
    if error is None:
        return False
    if error.error_type in {
        "KeyboardInterrupt",
        "SystemExit",
        "Timeout",
        "TimeoutError",
    }:
        return True
    live = error._live_exception
    if live is None:
        return False
    return isinstance(live, TimeoutError) or not isinstance(live, Exception)


def _update_digest(update: EvaluationUpdate) -> str:
    """Return a digest over the content of one update."""
    result = update.result
    parts = [
        _wrap(b"S", update.status.value.encode()),
        _wrap(b"A", np.asarray(update.candidate_ids, dtype=np.int64).tobytes()),
    ]
    if result is None:
        parts.append(_wrap(b"N", b""))
    else:
        for channel in (result.f, result.g):
            array = np.ascontiguousarray(np.asarray(channel, dtype=np.float64))
            parts.append(_wrap(b"A", array.tobytes()))
        ids = result.candidate_ids
        parts.append(
            _wrap(b"N", b"")
            if ids is None
            else _wrap(b"A", np.ascontiguousarray(ids, dtype=np.int64).tobytes())
        )
        parts.append(
            _wrap(
                b"D",
                _wrap(b"K", b"")
                if not result.outputs
                else b"".join(
                    _wrap(b"S", name.encode())
                    + _wrap(
                        b"A",
                        np.ascontiguousarray(array, dtype=np.float64).tobytes(),
                    )
                    for name, array in sorted(result.outputs.items())
                ),
            )
        )
        cost = result.cost
        parts.append(
            _wrap(b"N", b"")
            if cost is None
            else _wrap(b"A", np.ascontiguousarray(cost, dtype=np.float64).tobytes())
        )
        noise = result.noise
        parts.append(
            _wrap(b"N", b"")
            if noise is None
            else _wrap(b"A", np.ascontiguousarray(noise, dtype=np.float64).tobytes())
        )
    error = update.error
    parts.append(
        _wrap(b"N", b"")
        if error is None
        else _wrap(b"S", f"{error.error_type}:{error.message}".encode())
    )
    return _digest(*parts)


@dataclass(frozen=True, kw_only=True)
class PlannedEvaluation:
    """One request of an evaluation plan.

    Attributes
    ----------
    candidate_ids : numpy.ndarray
        Candidate rows the request evaluates, int64, 1-D, and unique; owned as
        a read-only copy.  An empty array is a request with nothing to
        evaluate: it is never submitted and settles at once with an empty
        final arrival.
    replicates : int, optional
        Independent re-evaluations of the same rows.  Each replicate is its
        own physical request and is charged on its own.
    fidelity : int, float, str or None, optional
        Fidelity level of the request.  It is the only place a request carries
        its fidelity; the evaluator receives it as ``metadata["fidelity"]``
        only when the request is submitted or reattached.
    metadata : Mapping[str, PortableValue], optional
        Values the ledger returns with the request's arrivals and uses in the
        logical identity.  They must be portable and picklable; sequence
        shapes are kept.  The key ``"fidelity"`` is refused, because fidelity
        belongs in the dedicated field.
    """

    candidate_ids: np.ndarray
    replicates: int = 1
    fidelity: int | float | str | None = None
    metadata: Mapping[str, PortableValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate and own the candidate IDs and metadata."""
        ids = _read_only(
            self.candidate_ids,
            dtype=np.dtype(np.int64),
            ndim=1,
            name="candidate_ids",
        )
        if len(np.unique(ids)) != len(ids):
            raise ValidationError("planned evaluation candidate_ids must be unique")
        object.__setattr__(self, "candidate_ids", ids)
        if (
            isinstance(self.replicates, bool)
            or not isinstance(self.replicates, (int, np.integer))
            or int(self.replicates) < 1
        ):
            raise ValidationError("replicates must be a positive integer")
        object.__setattr__(self, "replicates", int(self.replicates))
        if self.fidelity is not None and (
            isinstance(self.fidelity, bool)
            or not isinstance(self.fidelity, (int, float, str))
        ):
            raise ValidationError("fidelity must be an int, a float, a str, or None")
        if isinstance(self.fidelity, float) and not np.isfinite(self.fidelity):
            raise ValidationError("fidelity must be finite")
        metadata = _portable_copy(
            dict(self.metadata), where="metadata", error=ValidationError
        )
        _reject_fidelity_metadata(metadata)
        try:
            pickle.dumps(metadata)
        except (TypeError, pickle.PickleError) as exc:
            raise ValidationError(
                "planned evaluation metadata must be picklable"
            ) from exc
        object.__setattr__(self, "metadata", metadata)


@dataclass(frozen=True, kw_only=True)
class EvaluationPlan:
    """The work one component asks the runtime to issue.

    Attributes
    ----------
    requests : tuple of PlannedEvaluation
        Requests in the order the component produced them.  The tuple may be
        empty when there is nothing to evaluate.
    completion_rule : str, optional
        Planner vocabulary the component uses to continue the plan once all
        requests settled, ``"all_requests_completed"`` or
        ``"fidelity_promotion"``.  The ledger carries the rule without acting
        on it.
    """

    requests: tuple[PlannedEvaluation, ...] = ()
    completion_rule: str = "all_requests_completed"

    def __post_init__(self) -> None:
        """Validate the requests and the completion rule."""
        requests = tuple(self.requests)
        seen: set[int] = set()
        for request in requests:
            if not isinstance(request, PlannedEvaluation):
                raise ValidationError("a plan contains a non-PlannedEvaluation")
            candidate_ids = set(map(int, request.candidate_ids))
            if seen.intersection(candidate_ids):
                raise ValidationError(
                    "a candidate appears in more than one request of a plan"
                )
            seen.update(candidate_ids)
        if not isinstance(self.completion_rule, str) or not self.completion_rule:
            raise ValidationError("completion_rule must be a non-empty string")
        object.__setattr__(self, "requests", requests)

    @classmethod
    def of(
        cls,
        candidate_ids: Any,
        *,
        completion_rule: str = "all_requests_completed",
        **request: Any,
    ) -> EvaluationPlan:
        """Return a plan with one request for *candidate_ids*.

        Parameters
        ----------
        candidate_ids : array-like
            Rows of the single request.
        completion_rule : str, optional
            Planner vocabulary carried with the plan.
        **request
            Further :class:`PlannedEvaluation` fields, such as ``replicates``,
            ``fidelity``, and ``metadata``.

        Returns
        -------
        EvaluationPlan
            The single-request plan.
        """
        return cls(
            requests=(PlannedEvaluation(candidate_ids=candidate_ids, **request),),
            completion_rule=completion_rule,
        )


_COUNT_RUN = "run"
_COUNT_GIVEN = "given"


class _ProblemCount:
    """One mutable count of a problem, shared by ledgers that evaluate it."""

    __slots__ = ("owner", "value")

    def __init__(self, value: int = 0, owner: str | None = None) -> None:
        self.value = value
        self.owner = owner


class _ProblemRecord:
    """Ledger state that belongs to one problem identity."""

    __slots__ = ("branch", "codec", "count", "key", "problem", "source_record")

    def __init__(
        self,
        problem: Any,
        key: tuple[str, int],
        charged: int = 0,
        codec: Any = None,
        *,
        count: _ProblemCount | None = None,
        branch: bool = False,
        source_record: _ProblemRecord | None = None,
    ) -> None:
        self.problem = problem
        self.key = key
        self.count = _ProblemCount(charged) if count is None else count
        self.codec = codec
        self.branch = branch
        self.source_record = source_record

    @property
    def charged(self) -> int:
        """Return the submitted rows charged to this problem."""
        return self.count.value

    @charged.setter
    def charged(self, value: int) -> None:
        self.count.value = value


def _source_chain_budget(problem: Any) -> int | None:
    """Return the smallest hard evaluation budget along *problem*'s source chain."""
    limits: list[int] = []
    seen: set[_ProblemIdentity] = set()
    node = problem
    while node is not None:
        identity = _problem_identity(node)
        if identity in seen:
            break
        seen.add(identity)
        limit = getattr(node, "hard_max_fe", None)
        if limit is not None:
            limits.append(int(limit))
        node = getattr(node, "source", None)
    return min(limits) if limits else None


class _BudgetHold:
    """Rows of the hard evaluation budget held for one plan."""

    __slots__ = ("hold_id", "limits", "problem_record", "released", "rows")

    def __init__(
        self, hold_id: int, rows: int, *, limits: bool, problem_record: _ProblemRecord
    ) -> None:
        self.hold_id = hold_id
        self.rows = rows
        self.limits = limits
        self.problem_record = problem_record
        self.released = False

    def __repr__(self) -> str:
        return f"_BudgetHold({self.hold_id}, rows={self.rows})"


@dataclass(frozen=True, kw_only=True)
class _RetryFailure:
    """The values of a failed attempt whose physical retry has not run."""

    attempt: int
    status: EvaluationStatus
    error: EvaluationErrorInfo | None
    suspended: bool = True


@dataclass(frozen=True, kw_only=True)
class _Arrival:
    """One applied block of an evaluation request.

    Attributes
    ----------
    size : int
        Confirmed rows of the block.  Rows the block left without a value
        stay in ``candidate_ids`` with ``valid`` false.
    serial : int
        Delivery-log serial, ``-1`` until the arrival is returned by ``poll``.
    cost : numpy.ndarray
        Evaluation cost of each row, float64, 1-D, aligned with
        ``candidate_ids``; NaN where a row carries no value.
    noise : numpy.ndarray
        Evaluation noise of each row, float64, shape ``(rows, n_obj)``, aligned
        with ``f``; NaN where a row carries no value.
    retry_failure : _RetryFailure or None
        Failed-attempt state the arrival was built for when it is given back
        to the step.
    reports_failure : bool
        Whether this arrival reports a failure the step handles.
    """

    ticket: _PlanTicket | None
    request_index: int
    replicate: int
    request_id: np.int64
    external_id: str
    attempt: int
    identity: str | None
    metadata: Mapping[str, PortableValue]
    candidate_ids: np.ndarray
    block_ids: np.ndarray
    block_status: EvaluationStatus
    f: np.ndarray
    g: np.ndarray
    cv: np.ndarray
    cost: np.ndarray
    noise: np.ndarray
    status: tuple[EvaluationStatus, ...]
    valid: tuple[bool, ...]
    size: int
    final: bool
    budget_exhausted: bool
    sequence: int
    poll_index: int
    serial: int
    charged: int
    charged_before: int
    charged_after: int
    rows_charged: bool
    error: EvaluationErrorInfo | None
    problem_record: _ProblemRecord
    record: _Request | None = field(default=None, repr=False, compare=False)
    retry_failure: _RetryFailure | None = None
    reports_failure: bool = False

    def __post_init__(self) -> None:
        """Validate the block shape and own its arrays."""
        ids = _read_only(
            self.candidate_ids,
            dtype=np.dtype(np.int64),
            ndim=1,
            name="candidate_ids",
        )
        f = _read_only(self.f, dtype=np.dtype(np.float64), ndim=2, name="f")
        g = _read_only(self.g, dtype=np.dtype(np.float64), ndim=2, name="g")
        cv = _read_only(self.cv, dtype=np.dtype(np.float64), ndim=1, name="cv")
        cost = _read_only(self.cost, dtype=np.dtype(np.float64), ndim=1, name="cost")
        noise = _read_only(self.noise, dtype=np.dtype(np.float64), ndim=2, name="noise")
        block_ids = _read_only(
            self.block_ids,
            dtype=np.dtype(np.int64),
            ndim=1,
            name="block_ids",
        )
        count = len(ids)
        if (
            len(f) != count
            or len(g) != count
            or len(cv) != count
            or len(cost) != count
            or len(self.status) != count
            or len(self.valid) != count
        ):
            raise ValidationError("arrival channel lengths must match candidate_ids")
        if noise.shape != f.shape:
            raise ValidationError("arrival noise must have shape (rows, n_obj)")
        if self.size != sum(1 for flag in self.valid if flag):
            raise ValidationError("arrival size must count the confirmed rows")
        if self.sequence < 0 or self.poll_index < 0 or self.serial < -1:
            raise ValidationError("arrival counters are invalid")
        object.__setattr__(self, "candidate_ids", ids)
        object.__setattr__(self, "block_ids", block_ids)
        object.__setattr__(self, "f", f)
        object.__setattr__(self, "g", g)
        object.__setattr__(self, "cv", cv)
        object.__setattr__(self, "cost", cost)
        object.__setattr__(self, "noise", noise)
        object.__setattr__(self, "status", tuple(self.status))
        object.__setattr__(self, "valid", tuple(self.valid))
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass
class _Request:
    """The ledger's record of one logical request."""

    ticket: _PlanTicket
    request_index: int
    replicate: int
    step: int
    owner: Position
    problem_record: _ProblemRecord
    plan_serial: int
    candidate_ids: np.ndarray
    payload: GenomeBatch | None
    fidelity: int | float | str | None
    metadata: dict[str, PortableValue]
    identity: str | None
    input_digest: str
    request_id: np.int64
    estimated_cost: float
    unit_cost: float
    external_id: str
    attempt: int
    state: _RequestState
    rows: np.ndarray
    row_indices: np.ndarray
    payload_rows: GenomeBatch | None
    reserved_cost: float
    charged_before: int
    charged_after: int
    charged_rows: int = 0
    applied_sequence: int = -1
    acknowledged_sequence: int = -1
    applied_ids: set[int] = field(default_factory=set)
    result_rows: list[int] = field(default_factory=list)
    applied_digests: dict[int, str] = field(default_factory=dict)
    handle: EvaluationHandle | None = None
    last_status: EvaluationStatus = EvaluationStatus.PENDING
    final_produced: bool = False
    final_delivered: bool = False
    next_sequence: int = 0
    arrivals: list[_Arrival] = field(default_factory=list)
    hold: _BudgetHold | None = None
    drawn_rows: int = 0
    budget_exhausted: bool = False
    dropped: bool = False
    closing_reason: _ClosingReason | None = None
    retry_failure: _RetryFailure | None = None
    handle_pending: bool = False
    aggregate: Any = None


class _PlanTicket:
    """The handle the runtime keeps for one issued plan."""

    def __init__(
        self,
        *,
        ticket_id: int,
        step: int,
        owner: Position,
        plan_serial: int,
        terminal_on_failure: bool = False,
    ) -> None:
        self.ticket_id = ticket_id
        self.step = step
        self.owner = owner
        self.plan_serial = plan_serial
        self.key = (step, str(owner), plan_serial)
        self.requests: list[_Request] = []
        self.arrivals: list[_Arrival] = []
        self.state = _TicketState.OPEN
        self.terminal_on_failure = terminal_on_failure
        self.left_behind = False

    @property
    def may_submit(self) -> bool:
        """Return whether the ticket may submit a waiting request."""
        return self.state is _TicketState.OPEN

    @property
    def closed(self) -> bool:
        """Return whether the ticket accepts no new physical work."""
        return self.state in {_TicketState.RELEASED, _TicketState.CANCELLED}

    @property
    def settled(self) -> bool:
        """Return whether every request produced a final arrival."""
        return all(request.final_produced for request in self.requests)

    @property
    def complete(self) -> bool:
        """Return whether every request's final arrival was returned by poll."""
        return all(request.final_delivered for request in self.requests)

    @property
    def request_ids(self) -> tuple[int, ...]:
        """Return the request ID of every request, in plan order."""
        return tuple(int(request.request_id) for request in self.requests)

    @property
    def external_ids(self) -> tuple[str, ...]:
        """Return the external ID of every request, in plan order."""
        return tuple(request.external_id for request in self.requests)


class _HandleWalk:
    """Give back the handles of one ledger operation, each of them once.

    The walk stops calling the evaluator after the first ``BaseException`` that
    is not an ``Exception``: the operation cannot recover from that interrupt,
    so it keeps the handles it still holds and finishes the bookkeeping that
    calls no evaluator.  The operation that created the walk raises that
    interrupt once, at its end.  The cleanup of a closing run keeps going
    instead, so that one handle the evaluator never answers does not keep the
    others.
    """

    def __init__(self, *, keep_going: bool = False) -> None:
        self.failure: BaseException | None = None
        self._keep_going = keep_going
        self._attempted: set[int] = set()

    def attempt(self, ledger: _EvaluationLedger, request: _Request) -> bool | None:
        """Return one handle; ``None`` when this walk makes no evaluator call."""
        key = int(request.request_id)
        if key in self._attempted:
            return None
        if self.failure is not None and not self._keep_going:
            return None
        self._attempted.add(key)
        returned, error = ledger._return_handle(request)
        if error is not None:
            if self.failure is None:
                self.failure = error
            return None
        return returned


class _EvaluationLedger:
    """Issue every true evaluation of a run and record what happened.

    Parameters
    ----------
    evaluator : Evaluator
        Backend the ledger submits to and collects from.
    problem : Problem
        Problem whose search space provides the genome codec and whose
        objective and constraint counts validate the evaluator's results.
    namespace : str
        External-ID namespace of the run instance, so two runs never produce
        the same external IDs.
    max_pending : int or None, optional
        Largest number of submitted requests.
    max_reserved_fe : int or None, optional
        Largest number of rows submitted requests may reserve.
    max_reserved_cost : float or None, optional
        Largest estimated cost submitted requests may reserve.
    timeout : float or None, optional
        Seconds after which a submitted request is cancelled or detached.
    retry_limit : int, optional
        Physical retries a failed request may receive.
    on_failure : str, optional
        ``"raise"`` to return exhausted row failures to their step, or
        ``"skip"`` to deliver them as final skipped rows.
    """

    def __init__(
        self,
        evaluator: Evaluator,
        problem: Any,
        *,
        namespace: str,
        max_pending: int | None = None,
        max_reserved_fe: int | None = None,
        max_reserved_cost: float | None = None,
        timeout: float | None = None,
        retry_limit: int = 0,
        on_failure: str = "raise",
        counts: Any = None,
    ) -> None:
        if not isinstance(namespace, str) or not namespace:
            raise ValidationError("namespace must be a non-empty string")
        if max_pending is not None and (
            isinstance(max_pending, bool)
            or not isinstance(max_pending, (int, np.integer))
            or int(max_pending) < 1
        ):
            raise ValidationError("max_pending must be a positive integer or None")
        if max_reserved_fe is not None and (
            isinstance(max_reserved_fe, bool)
            or not isinstance(max_reserved_fe, (int, np.integer))
            or int(max_reserved_fe) < 0
        ):
            raise ValidationError(
                "max_reserved_fe must be a non-negative integer or None"
            )
        if max_reserved_cost is not None and (
            not np.isfinite(max_reserved_cost) or float(max_reserved_cost) < 0.0
        ):
            raise ValidationError(
                "max_reserved_cost must be finite and non-negative, or None"
            )
        if timeout is not None and (not np.isfinite(timeout) or float(timeout) < 0.0):
            raise ValidationError("timeout must be finite and non-negative, or None")
        if (
            isinstance(retry_limit, bool)
            or not isinstance(retry_limit, (int, np.integer))
            or int(retry_limit) < 0
        ):
            raise ValidationError("retry_limit must be a non-negative integer")
        if type(on_failure) is not str or on_failure not in {"raise", "skip"}:
            raise ValidationError("on_failure must be 'raise' or 'skip'")
        if timeout is not None and (
            type(evaluator).cancel is Evaluator.cancel
            and type(evaluator).detach is Evaluator.detach
        ):
            raise ValidationError(
                "timeout requires an evaluator with cancellation or detach support"
            )
        self.evaluator = evaluator
        self.problem = problem
        self.namespace = namespace
        self.max_pending = None if max_pending is None else int(max_pending)
        self.max_reserved_fe = None if max_reserved_fe is None else int(max_reserved_fe)
        self.max_reserved_cost = (
            None if max_reserved_cost is None else float(max_reserved_cost)
        )
        self.timeout = None if timeout is None else float(timeout)
        self.retry_limit = int(retry_limit)
        self.on_failure = on_failure
        self._counts: Any = {} if counts is None else counts
        self._problem_records: dict[_ProblemIdentity, _ProblemRecord] = {}
        self._key_records: dict[tuple[str, int], _ProblemRecord] = {}
        self._next_request_id = 1
        self._next_ticket_id = 0
        self._next_hold_id = 0
        self._poll_index = 0
        self._delivered_serial = 0
        self._published_serial = 0
        self._plan_serials: dict[tuple[int, str], int] = {}
        self._published_mark = -1
        self._records: list[_Request] = []
        self._by_identity: dict[str, list[_Request]] = {}
        self._waiting: list[_Request] = []
        self._live: list[_Request] = []
        self._tickets: list[_PlanTicket] = []
        self._tickets_by_key: dict[tuple[int, str, int], _PlanTicket] = {}
        self._holds: dict[int, _BudgetHold] = {}
        self._pending_delivery: list[_Arrival] = []
        self._log: list[_Arrival] = []
        self._events: list[dict[str, Any]] = []
        self._fatal: EvaluationErrorInfo | None = None
        self._fatal_cause: BaseException | None = None
        self._evaluator_identity = (
            f"{type(evaluator).__module__}.{type(evaluator).__qualname__}"
        )

    # ------------------------------------------------------------------ API

    def register_problem(
        self,
        position: Position,
        problem: Any,
        *,
        branch: bool = False,
        journal: Any = None,
        scope: str | None = None,
    ) -> None:
        """Register *problem* and its source chain under *position*.

        *scope* names the branch whose table set registers it.  Each problem
        without an active record receives the first free or compatible
        vacated key ``(position, number)`` under that position, in the order
        of registration along the source chain.  A branch record is vacated
        by its undo without losing its key, and a retry takes it over only
        when evaluation, budget, count, and the source record are the same.
        """
        if not isinstance(position, Position):
            raise ValidationError("position must be a Position")
        position_text = str(position) if scope is None else f"{scope}/{position}"
        undo: list[Any] = []
        self._claim(position_text, problem, 0, branch, undo)
        if journal is not None and undo:

            def restore() -> None:
                for action in reversed(undo):
                    action()

            journal.record_restore(restore)

    def _claim(
        self,
        position_text: str,
        problem: Any,
        depth: int,
        branch: bool,
        undo: list[Any],
    ) -> _ProblemRecord:
        """Return the record of *problem*, claiming its sources first."""
        identity = _problem_identity(problem)
        record = self._problem_records.get(identity)
        if record is not None:
            if not branch and record.branch:
                record.branch = False
                if problem.source is not None:
                    self._claim(position_text, problem.source, depth + 1, branch, undo)
            return record
        source_record = None
        if problem.source is not None:
            source_record = self._claim(
                position_text, problem.source, depth + 1, branch, undo
            )
        number = depth
        while True:
            key = (position_text, number)
            record = self._key_records.get(key)
            if record is None:
                record = self._add_problem_record(
                    problem,
                    key,
                    branch=branch,
                    source_record=source_record,
                )
                break
            if branch and self._can_take_over(record, problem, source_record):
                record.problem = problem
                record.codec = _genome_codec(problem)
                self._problem_records[identity] = record
                self._counts.setdefault(identity, record.count)
                break
            number += 1
        if branch:

            def vacate(record: _ProblemRecord = record, problem: Any = problem) -> None:
                if not record.branch:
                    return
                identity = _problem_identity(problem)
                if self._problem_records.get(identity) is record:
                    del self._problem_records[identity]

            undo.append(vacate)
        return record

    def _can_take_over(
        self,
        record: _ProblemRecord,
        problem: Any,
        source_record: _ProblemRecord | None,
    ) -> bool:
        """Return whether a vacated branch record can take *problem* over."""
        from saealib.execution.commit import _same_evaluation_problem

        identity = _problem_identity(problem)
        return (
            record.branch
            and self._problem_records.get(_problem_identity(record.problem))
            is not record
            and record.source_record is source_record
            and getattr(record.problem, "hard_max_fe", None)
            == getattr(problem, "hard_max_fe", None)
            and _same_evaluation_problem(record.problem, problem)
            and self._counts.get(identity) in (None, record.count)
        )

    def _add_problem_record(
        self,
        problem: Any,
        key: tuple[str, int],
        *,
        charged: int = 0,
        branch: bool = False,
        source_record: _ProblemRecord | None = None,
    ) -> _ProblemRecord:
        """Create and index one problem record."""
        identity = _problem_identity(problem)
        count = self._counts.setdefault(identity, _ProblemCount(charged))
        record = _ProblemRecord(
            problem=problem,
            key=key,
            count=count,
            codec=_genome_codec(problem),
            branch=branch,
            source_record=source_record,
        )
        self._problem_records[identity] = record
        self._key_records[key] = record
        return record

    def _record_for(self, problem: Any) -> _ProblemRecord:
        """Return the record of *problem*, refusing an unregistered problem."""
        record = self._problem_records.get(_problem_identity(problem))
        if record is None:
            raise ValidationError("the problem is not registered in this ledger")
        return record

    def _knows_problem(self, problem: Any) -> bool:
        """Return whether the ledger holds *problem*."""
        return _problem_identity(problem) in self._problem_records

    def _record_for_exported_key(self, raw_key: Any) -> _ProblemRecord:
        """Return the record named by an exported problem key."""
        key = _problem_key(raw_key)
        record = self._key_records.get(key)
        if record is None:
            _checkpoint_error(f"unknown problem key {key!r}")
        return record

    def _chain(self, record: _ProblemRecord) -> Iterable[_ProblemRecord]:
        """Yield *record* and every source record along its chain."""
        yield record
        while record.source_record is not None:
            record = record.source_record
            yield record

    @property
    def charged(self) -> int:
        """Return the cumulative count of the run's problem."""
        return self._record_for(self.problem).charged

    def charged_for(self, problem: Any) -> int:
        """Return the cumulative submitted rows charged to *problem*."""
        return self._record_for(problem).charged

    def published_charges(self, holder: Any, children: Iterable[Any]) -> int:
        """Count published charges once per independent evaluation ledger."""
        parent = self._record_for(holder.problem)
        counts: dict[_ProblemRecord, int] = {}
        for child in children:
            record = self._record_for(child.problem)
            counts[record] = max(counts.get(record, 0), int(child.fe))
        if all(parent in self._chain(record) for record in counts):
            return int(holder.fe)
        return sum(
            count
            for record, count in counts.items()
            if not any(
                ancestor in counts
                for ancestor in self._chain(record)
                if ancestor is not record
            )
        )

    @property
    def fatal(self) -> bool:
        """Return whether the ledger reached a fatal state."""
        return self._fatal is not None

    @property
    def holds(self) -> tuple[_BudgetHold, ...]:
        """Return the budget holds that are still open."""
        return tuple(self._holds.values())

    @property
    def events(self) -> tuple[dict[str, Any], ...]:
        """Return the ledger's audit events, such as reattachments."""
        return tuple(dict(event) for event in self._events)

    def outstanding(self) -> int:
        """Return how many logical requests have no final arrival yet."""
        return sum(1 for request in self._records if not request.final_produced)

    def pending_arrivals(self, ticket: _PlanTicket | None = None) -> int:
        """Return how many applied arrivals wait for the next poll.

        Parameters
        ----------
        ticket : _PlanTicket, optional
            Only count the arrivals of this ticket when given.

        Returns
        -------
        int
            Number of arrivals the next `poll` returns before any new one.
        """
        if ticket is None:
            return len(self._pending_delivery)
        return sum(
            1
            for arrival in self._pending_delivery
            if arrival.ticket is ticket
            or (arrival.record is not None and arrival.record.ticket is ticket)
        )

    def capacity_for_rows(self) -> int | None:
        """Return how many more rows could be submitted now."""
        if self._free_slots() < 1:
            return 0
        limits: list[int] = []
        if self.max_reserved_fe is not None:
            limits.append(max(0, self.max_reserved_fe - self._reserved_rows()))
        remaining = self.remaining_fe(self.problem)
        if remaining is not None:
            limits.append(remaining)
        return min(limits) if limits else None

    def remaining_fe(self, problem: Any) -> int | None:
        """Return the smallest remaining budget along the chain of *problem*."""
        return self._remaining_for_record(self._record_for(problem))

    @property
    def ticket_mark(self) -> int:
        """Return the next ticket identifier, the mark of tickets not yet issued."""
        return self._next_ticket_id

    def mark_left_behind(self, mark: int) -> None:
        """Mark every ticket issued at or after *mark* as left behind."""
        for ticket in self._tickets:
            if ticket.ticket_id >= mark:
                ticket.left_behind = True

    def _left_behind_rows(self, record: _ProblemRecord) -> int:
        """Return the rows charged to *record* by left-behind requests."""
        return sum(
            request.charged_rows
            for ticket in self._tickets
            if ticket.left_behind
            for request in ticket.requests
            if any(node is record for node in self._chain(request.problem_record))
        )

    def attempt_charged(self, problem: Any) -> int:
        """Return the charged rows an attempt sees for *problem*."""
        record = self._record_for(problem)
        return record.charged - self._left_behind_rows(record)

    def attempt_remaining_fe(self, problem: Any) -> int | None:
        """Return the remaining budget an attempt sees for *problem*."""
        return self._remaining_for_record(self._record_for(problem), attempt=True)

    def _remaining_for_record(
        self,
        record: _ProblemRecord,
        planned: Mapping[_ProblemRecord, int] | None = None,
        *,
        attempt: bool = False,
    ) -> int | None:
        remainders: list[int] = []
        for node in self._chain(record):
            limit = node.problem.hard_max_fe
            if limit is None:
                continue
            used = node.charged + self._held_rows(node)
            if planned is not None:
                used += planned.get(node, 0)
            if attempt:
                used -= self._left_behind_rows(node)
            remainders.append(max(0, int(limit) - used))
        return min(remainders) if remainders else None

    def hold_budget(self, rows: int, *, problem: Any) -> _BudgetHold:
        """Reserve *rows* of *problem*'s hard evaluation budget for one plan.

        Parameters
        ----------
        rows : int
            First-attempt rows the plan will submit.
        problem : Problem
            Registered problem whose chain the hold reserves.

        Returns
        -------
        _BudgetHold
            Hold to pass to :meth:`issue`; release it with :meth:`release`.

        Raises
        ------
        BudgetExhaustedError
            If the hard budget cannot cover *rows*.
        """
        self._ensure_not_fatal()
        record = self._record_for(problem)
        if (
            isinstance(rows, bool)
            or not isinstance(rows, (int, np.integer))
            or int(rows) < 0
        ):
            raise ValidationError("hold rows must be a non-negative integer")
        rows = int(rows)
        remaining = self._remaining_for_record(record)
        if remaining is not None and rows > remaining:
            raise BudgetExhaustedError(
                "the hard evaluation budget cannot cover the hold"
            )
        hold = _BudgetHold(
            self._next_hold_id,
            rows,
            limits=remaining is not None,
            problem_record=record,
        )
        self._next_hold_id += 1
        self._holds[hold.hold_id] = hold
        return hold

    def release(self, hold: _BudgetHold) -> None:
        """Release the rows of *hold* that no request has drawn."""
        self._ensure_not_fatal()
        if not isinstance(hold, _BudgetHold) or hold.hold_id not in self._holds:
            raise ValidationError("hold was not created by this ledger")
        if hold.released:
            raise ValidationError("hold was already released")
        hold.rows = 0
        hold.released = True
        del self._holds[hold.hold_id]
        for request in self._records:
            if request.hold is hold:
                request.drawn_rows = 0

    def resume_retries(self, ticket: _PlanTicket) -> None:
        """Reopen a suspended ticket whose retries wait for the next step."""
        self._ensure_not_fatal()
        if not isinstance(ticket, _PlanTicket):
            raise ValidationError("resume_retries requires a ticket")
        if ticket.state is not _TicketState.SUSPENDED:
            return
        held = [
            request
            for request in ticket.requests
            if request.retry_failure is not None
            and request.state is _RequestState.WAITING
        ]
        if not held:
            return
        ticket.state = _TicketState.OPEN
        for request in held:
            request.retry_failure = None
            self._retire_failure_arrivals(request)
            self._bind_waiting(request)

    def suspend_ticket(self, ticket: _PlanTicket) -> None:
        """Stop submitting the waiting requests of *ticket*.

        The flag belongs to the ticket, lasts across steps, and is only
        cleared when the ticket closes or a record moves to another ticket.
        Budget holds are left untouched, and a ticket that already closed is
        unchanged.

        Parameters
        ----------
        ticket : _PlanTicket
            Ticket whose waiting requests must not be submitted.
        """
        self._ensure_not_fatal()
        if ticket.state is _TicketState.OPEN:
            ticket.state = _TicketState.SUSPENDED

    def issue(
        self,
        plan: EvaluationPlan,
        candidates: Any,
        *,
        owner: Position,
        step: int,
        problem: Any,
        hold: _BudgetHold | None = None,
        adopt: _Request | Iterable[_Request] | None = None,
        terminal_on_failure: bool = False,
        aggregate: Any = None,
    ) -> _PlanTicket:
        """Issue *plan* and return its ticket.

        The whole plan is validated before anything is registered.  Only the
        ticket's own requests at the head of the waiting queue that fit are
        submitted; ``issue`` never collects or acknowledges.

        Parameters
        ----------
        plan : EvaluationPlan
            Requests the component produced.
        candidates : object
            Candidate population holding the rows: anything with candidate IDs
            (``get_array("id")``, ``ids``, or ``candidate_ids``) and a
            ``genomes`` batch the rows are taken from.
        owner : Position
            Issuing position in the component tree.
        step : int
            Step the plan belongs to, a non-negative integer.
        problem : Problem
            Registered problem the plan evaluates.
        hold : _BudgetHold or None, optional
            Rows of the hard budget reserved for this plan.
        adopt : _Request or iterable of _Request or None, optional
            Existing records to move to the new ticket without submitting or
            charging them.
        terminal_on_failure : bool, optional
            Turn a ``submit`` exception of this ticket's requests, whether at
            this issue or when a queued request is submitted by `poll`, into a
            terminal failed arrival instead of an exception.  A
            ``BudgetExhaustedError`` raised by the evaluator's ``submit`` is
            such an exception, so it becomes a terminal failed arrival as well;
            the ledger's own budget refusal is separate and does not depend on
            this flag.  ``EvaluationFatalError`` and a non-``Exception``
            ``BaseException`` are never turned into an arrival.

        Returns
        -------
        _PlanTicket
            Ticket of the plan; its physical results are collected by
            :meth:`poll`.

        Raises
        ------
        ValidationError, EvaluationProtocolError, BudgetExhaustedError
            When the plan, the hold, or an adopted record is invalid; nothing
            is registered.
        """
        self._ensure_not_fatal()
        if not isinstance(plan, EvaluationPlan):
            raise ValidationError("issue requires an EvaluationPlan")
        if not isinstance(owner, Position):
            raise ValidationError("owner must be a Position")
        if isinstance(step, bool) or not isinstance(step, (int, np.integer)):
            raise ValidationError("step must be a non-negative integer")
        step = int(step)
        if step < 0:
            raise ValidationError("step must be a non-negative integer")
        if step <= self._published_mark:
            raise ValidationError("the step is already published")
        problem_record = self._record_for(problem)
        if hold is not None:
            if not isinstance(hold, _BudgetHold) or hold.hold_id not in self._holds:
                raise ValidationError("hold was not created by this ledger")
            if hold.released:
                raise ValidationError("hold was already released")
            if hold.problem_record is not problem_record:
                raise ValidationError("the hold belongs to another problem")
        adopted = self._adopted_records(adopt, step=step, owner=owner)
        entries = self._resolve_requests(
            plan, candidates, step, owner, adopted, problem_record
        )
        new_rows = sum(
            len(candidate_ids)
            for _, _, _, candidate_ids, _, _, _, record in entries
            if record is None and len(candidate_ids)
        )
        if hold is not None and hold.limits and new_rows > hold.rows:
            raise BudgetExhaustedError("the hold cannot cover the plan's rows")
        owner_key = str(owner)
        plan_serial = self._plan_serials.get((step, owner_key), 0)
        ticket = _PlanTicket(
            ticket_id=self._next_ticket_id,
            step=step,
            owner=owner,
            plan_serial=plan_serial,
            terminal_on_failure=bool(terminal_on_failure),
        )
        self._next_ticket_id += 1
        self._tickets.append(ticket)
        self._tickets_by_key[ticket.key] = ticket
        for (
            request_index,
            replicate,
            request,
            candidate_ids,
            payload,
            identity,
            input_digest,
            record,
        ) in entries:
            if record is not None:
                record.aggregate = aggregate
                self._adopt(record, ticket)
                continue
            record = self._new_record(
                ticket=ticket,
                request_index=request_index,
                replicate=replicate,
                request=request,
                candidate_ids=candidate_ids,
                payload=payload,
                identity=identity,
                input_digest=input_digest,
                hold=hold,
                problem_record=problem_record,
                aggregate=aggregate,
            )
            ticket.requests.append(record)
        if hold is not None and hold.limits:
            hold.rows -= new_rows
        self._plan_serials[(step, owner_key)] = plan_serial + 1
        try:
            self._submit_waiting(only_ticket=ticket)
        except BaseException as exc:
            setattr(exc, "ticket", ticket)
            raise
        return ticket

    def identities(
        self,
        plan: EvaluationPlan,
        candidates: Any,
        *,
        owner: Position,
        step: int,
        problem: Any,
    ) -> tuple[str | None, ...]:
        """Return the logical identity of every request of *plan*.

        The identities depend on the plan's content only: the step, owner,
        request and replicate indices, the evaluator type, the ordered
        candidate IDs, fidelity, metadata, and the genome digest.  They can be
        looked up with :meth:`lookup` before :meth:`issue` is called.

        Parameters
        ----------
        plan : EvaluationPlan
            Plan whose requests are identified.
        candidates : object
            Candidate population holding the rows.
        owner : Position
            Issuing position the plan will use.
        step : int
            Step the plan will use.
        problem : Problem
            Registered problem the plan evaluates.

        Returns
        -------
        tuple of (str or None)
            One identity per request and replicate; ``None`` for a batch whose
            genomes cannot be encoded.
        """
        if not isinstance(plan, EvaluationPlan):
            raise ValidationError("identities requires an EvaluationPlan")
        if not isinstance(owner, Position):
            raise ValidationError("owner must be a Position")
        if isinstance(step, bool) or not isinstance(step, (int, np.integer)):
            raise ValidationError("step must be a non-negative integer")
        step = int(step)
        if step < 0:
            raise ValidationError("step must be a non-negative integer")
        problem_record = self._record_for(problem)
        identities: list[str | None] = []
        for request_index, request in enumerate(plan.requests):
            for replicate in range(request.replicates):
                _, identity, _ = self._request_inputs(
                    request,
                    candidates,
                    step=step,
                    owner=owner,
                    request_index=request_index,
                    replicate=replicate,
                    problem_record=problem_record,
                )
                identities.append(identity)
        return tuple(identities)

    def poll(self, *, wait: bool = False) -> list[_Arrival]:
        """Collect, submit what fits, and return the arrivals in order.

        Arrivals applied before or during a failing poll stay pending and are
        returned by the next poll, in their original order, before any new
        arrival.
        """
        self._ensure_not_fatal()
        self._poll_index += 1
        if self._pending_delivery:
            return self._deliver()
        while True:
            error: BaseException | None = None
            try:
                self._drain(stamp=self._poll_index)
            except BaseException as exc:
                error = exc
            if error is not None:
                raise error
            arrivals = self._deliver()
            if arrivals or not wait or not self.outstanding():
                return arrivals
            time.sleep(0.001)

    def deliver_pending(self) -> list[_Arrival]:
        """Return the queued arrivals without collecting or submitting.

        The arrival order and the poll index are the same as a `poll` that
        found pending arrivals; the evaluator is not called.

        Returns
        -------
        list of _Arrival
            The arrivals queued before this call, in their original order.
        """
        self._ensure_not_fatal()
        self._poll_index += 1
        return self._deliver()

    def _return_handle(self, request: _Request) -> tuple[bool, BaseException | None]:
        """Return a handle; report whether it was returned and any interrupt."""
        handle = request.handle
        if handle is None:
            return True, None
        try:
            if self._cancel_handle(handle):
                self._drop_handle(request)
                return True, None
        except BaseException as error:
            return False, error
        try:
            if self._detach_handle(handle):
                self._drop_handle(request)
                return True, None
        except BaseException as error:
            return False, error
        return False, None

    def cancel(self, ticket: _PlanTicket, *, walk: _HandleWalk | None = None) -> None:
        """Cancel a ticket, closing each record in request order."""
        self._ensure_not_fatal()
        if not isinstance(ticket, _PlanTicket):
            raise ValidationError("cancel requires a ticket")
        owner = walk is None
        if owner:
            walk = _HandleWalk()
        ticket.state = _TicketState.CANCELLED
        for request in list(ticket.requests):
            if request.dropped:
                continue
            if request.state is _RequestState.WAITING:
                self._close_waiting(request)
                continue
            if request.state is _RequestState.SETTLED_OPEN:
                retry = not request.final_produced
                if retry:
                    self._close_record(request, _ClosingReason.CANCELLED_SUBMITTED)
                if walk.attempt(self, request):
                    if not retry:
                        request.state = _RequestState.CLOSED
                    self._release_request(request)
                continue
            if request.state is not _RequestState.LIVE:
                continue
            if walk.attempt(self, request):
                self._close_record(request, _ClosingReason.CANCELLED_SUBMITTED)
        if owner and walk.failure is not None:
            raise walk.failure

    def _close_release_record(self, request: _Request) -> None:
        """Close one record of a released ticket."""
        if request.dropped:
            return
        if request.state is _RequestState.WAITING:
            self._close_waiting(request)
        elif request.state is _RequestState.SETTLED_OPEN and not request.final_produced:
            self._close_record(request, _ClosingReason.CANCELLED_SUBMITTED)

    def release_ticket(self, ticket: _PlanTicket) -> None:
        """Release a ticket, closing and returning each record in order."""
        self._ensure_not_fatal()
        if not isinstance(ticket, _PlanTicket):
            raise ValidationError("release_ticket requires a ticket")
        walk = _HandleWalk()
        if ticket.state is not _TicketState.CANCELLED:
            ticket.state = _TicketState.RELEASED
        for request in list(ticket.requests):
            self._close_release_record(request)
            if request.handle is None or request.state not in {
                _RequestState.CLOSED,
                _RequestState.UNKNOWN,
            }:
                continue
            if walk.attempt(self, request):
                self._release_request(request)
        if walk.failure is not None:
            raise walk.failure

    def release_handles(self, *, walk: _HandleWalk | None = None) -> None:
        """Return every physical handle this ledger still holds."""
        owner = walk is None
        if owner:
            walk = _HandleWalk(keep_going=True)
        for ticket in self._tickets:
            if self._fatal is None and ticket.state is not _TicketState.CANCELLED:
                ticket.state = _TicketState.RELEASED
            for request in list(ticket.requests):
                if self._fatal is None:
                    self._close_release_record(request)
                if request.handle is None:
                    continue
                if walk.attempt(self, request):
                    self._release_request(request)
        if owner and walk.failure is not None:
            raise walk.failure

    @property
    def delivered_serial(self) -> int:
        """Return the serial of the last arrival the ledger delivered."""
        return self._delivered_serial

    def _close_record(
        self,
        request: _Request,
        reason: _ClosingReason,
        *,
        error: EvaluationErrorInfo | None = None,
    ) -> None:
        """Close one record with the values its stored failure holds.

        A record the ledger closes has no further physical attempt: it stops
        waiting or reserving, keeps the rows it already applied, and receives
        the final arrival *reason* produces.  A closing reason of an attempt
        that reached the evaluator leaves the record ``UNKNOWN``, because the
        evaluator's state is unknown; any other closes it.
        """
        self._return_drawn(request)
        self._discard_waiting(request)
        self._release_request(request)
        request.state = (
            _RequestState.UNKNOWN
            if reason in _SUBMITTED_REASONS
            else _RequestState.CLOSED
        )
        self._apply_arrival(
            request, self._closing_arrival(request, reason, error=error)
        )
        had_failure = request.retry_failure is not None
        request.retry_failure = None
        if had_failure:
            self._retire_failure_arrivals(request)

    def _close_waiting(self, request: _Request) -> None:
        """Close one waiting record, keeping a stored failure when it has one."""
        self._close_record(
            request,
            _ClosingReason.CANCELLED_SUBMITTED
            if request.retry_failure is not None and request.retry_failure.suspended
            else _ClosingReason.CANCELLED_WAITING,
        )

    def _remaining_rows(self, request: _Request) -> np.ndarray:
        """Return the rows of *request* without an applied value."""
        return np.asarray(
            [
                int(candidate_id)
                for candidate_id in request.rows
                if int(candidate_id) not in request.applied_ids
            ],
            dtype=np.int64,
        )

    def publish(self, serial: int, *, step: int) -> None:
        """Publish every step up to *step* and every arrival up to *serial*."""
        self._ensure_not_fatal()
        if (
            isinstance(serial, bool)
            or not isinstance(serial, (int, np.integer))
            or int(serial) < 0
        ):
            raise ValidationError("serial must be a non-negative integer")
        if isinstance(step, bool) or not isinstance(step, (int, np.integer)):
            raise ValidationError("step must be a non-negative integer")
        serial = int(serial)
        step = int(step)
        if serial > self._delivered_serial:
            raise ValidationError("serial must not exceed the delivered serial")
        self._published_serial = max(self._published_serial, serial)
        self._published_mark = max(self._published_mark, step)
        self._log = [
            arrival for arrival in self._log if arrival.serial > self._published_serial
        ]
        for key in list(self._plan_serials):
            if key[0] <= step:
                del self._plan_serials[key]
        for ticket in self._tickets:
            if ticket.step <= step:
                ticket.left_behind = False
        self._sweep()
        retained = {
            record
            for user in (*self._records, *self._holds.values())
            for record in self._chain(user.problem_record)
        }
        for record in list(self._key_records.values()):
            if not record.branch or record in retained:
                continue
            identity = _problem_identity(record.problem)
            if self._problem_records.get(identity) is record:
                del self._problem_records[identity]
            if self._key_records.get(record.key) is record:
                del self._key_records[record.key]

    def rewind(self) -> list[_Arrival]:
        """Return the delivered arrivals after the last published mark."""
        return [arrival for arrival in self._log]

    def logged_arrivals(
        self,
        tickets: Iterable[_PlanTicket],
        *,
        include_published: bool = False,
    ) -> list[_Arrival]:
        """Return the delivered arrivals of *tickets*, in delivery order.

        By default only the unpublished arrivals are returned; pass
        ``include_published=True`` to include earlier delivered arrivals.
        """
        floor = -1 if include_published else self._published_serial
        arrivals: list[_Arrival] = []
        checked: set[int] = set()
        for ticket in tickets:
            if id(ticket) in checked:
                continue
            checked.add(id(ticket))
            arrivals.extend(
                arrival for arrival in ticket.arrivals if arrival.serial > floor
            )
        arrivals.sort(key=lambda arrival: arrival.serial)
        return arrivals

    def lookup(self, identity: str | None) -> list[_Request]:
        """Return every unpublished retained record with *identity*, in issue order.

        A record whose ticket was cancelled is not returned: it delivers no
        new values, so a retry submits its request again.
        """
        if identity is None:
            return []
        records = self._by_identity.get(identity, [])
        return [
            request
            for request in records
            if not request.dropped
            and request.step > self._published_mark
            and not (request.ticket is not None and request.ticket.closed)
        ]

    def _holds_handle(self, request: _Request) -> bool:
        """Return whether the ledger still owns a physical handle for *request*."""
        return request.handle is not None or request.handle_pending

    def export_state(self) -> dict[str, Any]:
        """Return the ledger state as primitives and NumPy arrays."""
        if self._fatal is None and self._pending_delivery:
            _checkpoint_error(
                "evaluation ledger has arrivals collected but not yet returned by poll"
            )
        if self._fatal is None:
            for request in self._records:
                if not self._holds_handle(request):
                    continue
                pending = self._pending_record(request)
                if not self.evaluator.can_reattach(pending):
                    _checkpoint_error(
                        f"evaluator cannot reattach request {int(request.request_id)}"
                    )
        return {
            "version": _STATE_VERSION,
            "namespace": self.namespace,
            "counters": {
                "next_request_id": int(self._next_request_id),
                "next_ticket_id": int(self._next_ticket_id),
                "next_hold_id": int(self._next_hold_id),
                "poll_index": int(self._poll_index),
                "delivered_serial": int(self._delivered_serial),
                "published_serial": int(self._published_serial),
                "published_mark": int(self._published_mark),
            },
            "limits": {
                "max_pending": self.max_pending,
                "max_reserved_fe": self.max_reserved_fe,
                "max_reserved_cost": self.max_reserved_cost,
                "timeout": self.timeout,
                "retry_limit": self.retry_limit,
                "on_failure": self.on_failure,
            },
            "problems": [
                {
                    "key": _problem_key_image(record.key),
                    "fe": int(record.charged),
                    "hard_max_fe": record.problem.hard_max_fe,
                }
                for record in sorted(
                    self._problem_records.values(), key=lambda item: item.key
                )
            ],
            "plan_serials": [
                {"step": step, "owner": owner, "next": next_serial}
                for (step, owner), next_serial in self._plan_serials.items()
            ],
            "holds": [
                {
                    "id": int(hold.hold_id),
                    "rows": int(hold.rows),
                    "limits": bool(hold.limits),
                    "problem": _problem_key_image(hold.problem_record.key),
                }
                for hold in self._holds.values()
            ],
            "tickets": [
                {
                    "key": [ticket.step, str(ticket.owner), ticket.plan_serial],
                    "state": ticket.state.value,
                    "terminal_on_failure": bool(ticket.terminal_on_failure),
                    "left_behind": bool(ticket.left_behind),
                }
                for ticket in self._tickets
            ],
            "records": [self._export_record(request) for request in self._records],
            "waiting": [int(request.request_id) for request in self._waiting],
            "log": [_export_arrival(arrival) for arrival in self._log],
            "events": [dict(event) for event in self._events],
            "fatal": None
            if self._fatal is None
            else {
                "error_type": self._fatal.error_type,
                "message": self._fatal.message,
                "details": dict(self._fatal.details),
            },
        }

    @classmethod
    def from_state(
        cls,
        state: Mapping[str, Any],
        evaluator: Evaluator,
        problems: Mapping[tuple[str, int], Any],
    ) -> _EvaluationLedger:
        """Rebuild a ledger from :meth:`export_state` and reattach its work.

        Parameters
        ----------
        state : mapping
            Portable state returned by :meth:`export_state`.
        evaluator : Evaluator
            Backend the ledger submits to and collects from.
        problems : mapping of (str, int) to Problem
            Problems of the restored configuration keyed by the key stored in
            the state.

        Raises
        ------
        CheckpointError
            When the state or the problem mapping cannot be interpreted.
        EvaluationFatalError
            When the state records a fatal ledger.
        """
        if not isinstance(state, Mapping):
            _checkpoint_error("evaluation ledger state is malformed")
        if not isinstance(problems, Mapping):
            _checkpoint_error("evaluation ledger problems must be a mapping")
        try:
            ledger, payloads = cls._restored(state, evaluator, problems)
        except (CheckpointError, EvaluationFatalError):
            raise
        except (KeyError, TypeError, ValueError) as exc:
            _checkpoint_error("evaluation ledger state is malformed", exc)
        batches: list[tuple[_Request, GenomeBatch]] = []
        for request, stored in payloads:
            batch = ledger._decode_genomes(stored, request.problem_record.problem)
            request.payload = batch
            batches.append((request, batch))
        try:
            for request, batch in batches:
                request.payload_rows = batch.take(request.row_indices)
            reattaching = [
                (request, ledger._pending_record(request))
                for request in ledger._records
                if request.handle_pending
            ]
        except (KeyError, TypeError, ValueError) as exc:
            _checkpoint_error("evaluation ledger state is malformed", exc)
        for request, pending in reattaching:
            if not evaluator.can_reattach(pending):
                _checkpoint_error(
                    f"evaluator cannot reattach request {int(request.request_id)}"
                )
            request.handle = evaluator.reattach(pending, request.problem_record.problem)
            request.handle_pending = False
            ledger._record_event(
                "reattach",
                request_id=int(request.request_id),
                external_id=request.external_id,
                applied_sequence=int(request.applied_sequence),
                acknowledged_sequence=int(request.acknowledged_sequence),
            )
        return ledger

    @classmethod
    def _restored(
        cls,
        state: Mapping[str, Any],
        evaluator: Evaluator,
        problems: Mapping[tuple[str, int], Any],
    ) -> tuple[_EvaluationLedger, list[tuple[_Request, Any]]]:
        """Return the ledger an exported state describes and its genome payloads."""
        version = state.get("version")
        if type(version) is not int or version != _STATE_VERSION:
            _checkpoint_error("evaluation ledger state is malformed")
        limits = state.get("limits")
        counters = state.get("counters")
        if not isinstance(limits, Mapping) or not isinstance(counters, Mapping):
            _checkpoint_error("evaluation ledger state is malformed")
        _require_fields(state, ("waiting", "problems"), "evaluation ledger state")
        if "published_steps" in state:
            _checkpoint_error("an evaluation ledger state carries no published_steps")
        for item in state.get("tickets", ()):
            _require_fields(
                item,
                ("state", "terminal_on_failure"),
                "evaluation ledger ticket",
            )
        for item in state.get("log", ()):
            _require_fields(
                item,
                ("block_ids", "block_status", "cost", "noise", "problem"),
                "evaluation ledger arrival",
            )
        stored_problems = state["problems"]
        if not isinstance(stored_problems, (list, tuple)):
            _checkpoint_error("evaluation ledger problems are malformed")
        entries: list[tuple[tuple[str, int], Any, int]] = []
        seen_keys: set[tuple[str, int]] = set()
        for item in stored_problems:
            if not isinstance(item, Mapping):
                _checkpoint_error("evaluation ledger problems are malformed")
            _require_fields(
                item, ("key", "fe", "hard_max_fe"), "evaluation ledger problem"
            )
            key = _problem_key(item["key"])
            if key in seen_keys:
                _checkpoint_error(f"duplicate problem key {key!r}")
            seen_keys.add(key)
            if key not in problems:
                _checkpoint_error(f"missing problem for key {key!r}")
            problem = problems[key]
            charged = item["fe"]
            if isinstance(charged, bool) or not isinstance(charged, (int, np.integer)):
                _checkpoint_error("a problem count must be a non-negative integer")
            if int(charged) < 0:
                _checkpoint_error("a problem count must be a non-negative integer")
            if item["hard_max_fe"] != problem.hard_max_fe:
                _checkpoint_error(
                    f"the budget of problem key {key!r} does not match the state"
                )
            entries.append((key, problem, int(charged)))
        root_entry = next((entry for entry in entries if entry[0] == ("", 0)), None)
        if root_entry is None:
            _checkpoint_error("evaluation ledger state has no root problem")
        ledger = cls(
            evaluator,
            root_entry[1],
            namespace=state["namespace"],
            max_pending=limits.get("max_pending"),
            max_reserved_fe=limits.get("max_reserved_fe"),
            max_reserved_cost=limits.get("max_reserved_cost"),
            timeout=limits.get("timeout"),
            retry_limit=limits.get("retry_limit", 0),
            on_failure=limits.get("on_failure", "raise"),
        )
        ledger._next_request_id = int(counters["next_request_id"])
        ledger._next_ticket_id = int(counters["next_ticket_id"])
        ledger._next_hold_id = int(counters.get("next_hold_id", 0))
        ledger._poll_index = int(counters["poll_index"])
        ledger._delivered_serial = int(counters["delivered_serial"])
        ledger._published_serial = int(counters["published_serial"])
        ledger._published_mark = int(counters["published_mark"])
        ledger._plan_serials = {
            (int(item["step"]), str(item["owner"])): int(item["next"])
            for item in state.get("plan_serials", [])
        }
        for key, problem, charged in entries:
            if _problem_identity(problem) in ledger._problem_records:
                _checkpoint_error(
                    f"the same problem object is named by more than one key near "
                    f"{key!r}"
                )
            ledger._add_problem_record(problem, key, charged=charged)
        for record in ledger._key_records.values():
            source = record.problem.source
            if (
                source is not None
                and _problem_identity(source) not in ledger._problem_records
            ):
                _checkpoint_error(
                    f"the source problem of key {record.key!r} is missing "
                    "from the state"
                )
            record.source_record = (
                None
                if source is None
                else ledger._problem_records[_problem_identity(source)]
            )
        for item in state.get("holds", []):
            _require_fields(
                item,
                ("id", "rows", "limits", "problem"),
                "evaluation ledger hold",
            )
            hold = _BudgetHold(
                int(item["id"]),
                int(item["rows"]),
                limits=bool(item["limits"]),
                problem_record=ledger._record_for_exported_key(item["problem"]),
            )
            ledger._holds[hold.hold_id] = hold
        ledger._events = [dict(event) for event in state.get("events", [])]
        fatal = state.get("fatal")
        if fatal is not None:
            ledger._fatal = EvaluationErrorInfo(
                str(fatal["error_type"]), str(fatal["message"]), dict(fatal["details"])
            )
            raise EvaluationFatalError(ledger._fatal.message, ledger)
        for item in state.get("tickets", []):
            step, owner, plan_serial = _ticket_key(item)
            ticket = ledger._ticket_for(step, owner, plan_serial)
            ticket.state = _TicketState(item["state"])
            ticket.terminal_on_failure = bool(item.get("terminal_on_failure", False))
            ticket.left_behind = bool(item["left_behind"])
        payloads: list[tuple[_Request, Any]] = []
        for item in state["records"]:
            request = ledger._import_record(_record_image(item))
            ledger._records.append(request)
            ledger._tickets_by_key[request.ticket.key] = request.ticket
            if request.identity is not None:
                ledger._by_identity.setdefault(request.identity, []).append(request)
            if item["payload"] is not None:
                payloads.append((request, item["payload"]))
        records_by_id = {
            int(request.request_id): request for request in ledger._records
        }
        for item in state["log"]:
            arrival = _import_arrival(ledger, item, records_by_id)
            ledger._log.append(arrival)
            owner_ticket = (
                arrival.ticket if arrival.record is None else arrival.record.ticket
            )
            if owner_ticket is not None:
                owner_ticket.arrivals.append(arrival)
        for ticket in ledger._tickets:
            ticket.requests.sort(
                key=lambda request: (request.request_index, request.replicate)
            )
        ledger._rebuild_membership()
        ledger._restore_waiting_order(state.get("waiting", []))
        for request in ledger._records:
            if request.final_produced != request.final_delivered:
                _checkpoint_error(
                    "a record's final arrival does not match its production"
                )
        for arrival in ledger._log:
            record = records_by_id.get(int(arrival.request_id))
            if arrival.final and (record is None or not record.final_delivered):
                _checkpoint_error("a logged final arrival has no delivered record")
        return ledger, payloads

    # ----------------------------------------------------------- validation

    def _ensure_not_fatal(self) -> None:
        """Raise the fatal state when the ledger is fatally broken."""
        if self._fatal is None:
            return
        raise EvaluationFatalError(self._fatal.message, self) from self._fatal_cause

    def _mark_fatal(self, cause: BaseException) -> None:
        """Record a fatal state once."""
        if self._fatal is None:
            self._fatal = EvaluationErrorInfo(type(cause).__name__, str(cause), {})
            self._fatal_cause = cause

    def _malformed(self, message: str) -> None:
        """Mark the ledger fatal and raise the protocol error."""
        error = EvaluationProtocolError(message)
        self._mark_fatal(error)
        raise error

    def _adopted_records(
        self,
        adopt: _Request | Iterable[_Request] | None,
        *,
        step: int,
        owner: Position,
    ) -> dict[tuple[int, int], _Request]:
        """Return the adopted records keyed by request index and replicate."""
        if adopt is None:
            return {}
        records = [adopt] if isinstance(adopt, _Request) else list(adopt)
        adopted: dict[tuple[int, int], _Request] = {}
        for record in records:
            if not isinstance(record, _Request):
                raise ValidationError("adopt requires ledger request records")
            if record.dropped or record not in self._records:
                raise ValidationError("the adopted record is no longer retained")
            if record.step != step or record.owner != owner:
                raise ValidationError("the adopted record belongs to another step")
            if not record.ticket.left_behind:
                raise ValidationError("the adopted record was not left behind")
            key = (record.request_index, record.replicate)
            if key in adopted:
                raise ValidationError("a record is adopted twice")
            adopted[key] = record
        return adopted

    def _request_inputs(
        self,
        request: PlannedEvaluation,
        candidates: Any,
        *,
        step: int,
        owner: Position,
        request_index: int,
        replicate: int,
        problem_record: _ProblemRecord,
    ) -> tuple[GenomeBatch | None, str | None, str]:
        """Return the payload, identity and input digest of one request."""
        _reject_fidelity_metadata(request.metadata)
        candidate_ids = request.candidate_ids
        payload: GenomeBatch | None = None
        genome_digest: str | None = None
        if len(candidate_ids):
            genomes = getattr(candidates, "genomes", None)
            if not isinstance(genomes, GenomeBatch):
                raise EvaluationProtocolError(
                    "the candidate population has no genome batch"
                )
            rows = _rows_for(candidates, candidate_ids)
            payload = genomes.take(rows)
            genome_digest = _genome_digest(payload, problem_record.codec)
        input_digest = self._request_input_digest(
            step=step,
            owner=owner,
            request_index=request_index,
            replicate=replicate,
            candidate_ids=candidate_ids,
            fidelity=request.fidelity,
            metadata=request.metadata,
            genome_digest=genome_digest,
            problem_key=problem_record.key,
        )
        identity = (
            None if genome_digest is None and len(candidate_ids) else input_digest
        )
        return payload, identity, input_digest

    def _resolve_requests(
        self,
        plan: EvaluationPlan,
        candidates: Any,
        step: int,
        owner: Position,
        adopted: Mapping[tuple[int, int], _Request],
        problem_record: _ProblemRecord,
    ) -> list[
        tuple[
            int,
            int,
            PlannedEvaluation,
            np.ndarray,
            GenomeBatch | None,
            str | None,
            str,
            _Request | None,
        ]
    ]:
        """Validate the plan and resolve payloads, identities, and adoptions."""
        entries: list[
            tuple[
                int,
                int,
                PlannedEvaluation,
                np.ndarray,
                GenomeBatch | None,
                str | None,
                str,
                _Request | None,
            ]
        ] = []
        for request_index, request in enumerate(plan.requests):
            estimated = self._estimated_cost(request)
            for replicate in range(request.replicates):
                record = adopted.get((request_index, replicate))
                candidate_ids = request.candidate_ids
                payload, identity, input_digest = self._request_inputs(
                    request,
                    candidates,
                    step=step,
                    owner=owner,
                    request_index=request_index,
                    replicate=replicate,
                    problem_record=problem_record,
                )
                if record is not None:
                    if record.input_digest != input_digest:
                        raise ValidationError(
                            "the adopted record describes different request inputs"
                        )
                    if record.identity is None or identity is None:
                        raise ValidationError(
                            "a request without a logical identity cannot be adopted"
                        )
                elif len(candidate_ids):
                    if (
                        self.max_reserved_fe is not None
                        and len(candidate_ids) > self.max_reserved_fe
                    ):
                        raise EvaluationProtocolError(
                            "a request is larger than the reserved row capacity"
                        )
                    if (
                        self.max_reserved_cost is not None
                        and estimated > self.max_reserved_cost
                    ):
                        raise EvaluationProtocolError(
                            "a request is larger than the reserved cost capacity"
                        )
                entries.append(
                    (
                        request_index,
                        replicate,
                        request,
                        candidate_ids,
                        payload,
                        identity,
                        input_digest,
                        record,
                    )
                )
        return entries

    # ------------------------------------------------------------- issuing

    def _request_input_digest(
        self,
        *,
        step: int,
        owner: Position,
        request_index: int,
        replicate: int,
        candidate_ids: np.ndarray,
        fidelity: int | float | str | None,
        metadata: Mapping[str, PortableValue],
        genome_digest: str | None,
        problem_key: tuple[str, int],
    ) -> str:
        """Return the digest of the identity inputs of one request."""
        return _digest(
            _encode(step, where="step", error=ValidationError),
            _encode(owner, where="owner", error=ValidationError),
            _encode(problem_key, where="problem key", error=ValidationError),
            _encode(
                self._evaluator_identity,
                where="evaluator",
                error=ValidationError,
            ),
            _encode(request_index, where="request index", error=ValidationError),
            _encode(replicate, where="replicate", error=ValidationError),
            _encode(
                np.asarray(candidate_ids, dtype=np.int64),
                where="candidate ids",
                error=ValidationError,
            ),
            _encode(fidelity, where="fidelity", error=ValidationError),
            _encode(dict(metadata), where="metadata", error=ValidationError),
            _encode(genome_digest, where="genome digest", error=ValidationError),
        )

    def _new_record(
        self,
        *,
        ticket: _PlanTicket,
        request_index: int,
        replicate: int,
        request: PlannedEvaluation,
        candidate_ids: np.ndarray,
        payload: GenomeBatch | None,
        identity: str | None,
        input_digest: str,
        hold: _BudgetHold | None,
        problem_record: _ProblemRecord,
        aggregate: Any = None,
    ) -> _Request:
        """Create one waiting request record."""
        request_id = np.int64(self._next_request_id)
        self._next_request_id += 1
        estimated_cost = self._estimated_cost(request)
        rows = np.arange(len(candidate_ids), dtype=np.intp)
        request_record = _Request(
            ticket=ticket,
            request_index=request_index,
            replicate=replicate,
            step=ticket.step,
            owner=ticket.owner,
            problem_record=problem_record,
            plan_serial=ticket.plan_serial,
            candidate_ids=candidate_ids,
            payload=payload,
            fidelity=request.fidelity,
            metadata=dict(request.metadata),
            identity=input_digest,
            input_digest=input_digest,
            request_id=request_id,
            estimated_cost=estimated_cost,
            unit_cost=estimated_cost / max(1, len(candidate_ids)),
            external_id=self._external_id(identity, request_id, 0),
            attempt=0,
            state=_RequestState.WAITING,
            rows=candidate_ids,
            row_indices=rows,
            payload_rows=payload,
            reserved_cost=estimated_cost,
            charged_before=0,
            charged_after=0,
            hold=hold,
            drawn_rows=len(candidate_ids) if hold is not None else 0,
            aggregate=aggregate,
        )
        self._records.append(request_record)
        if identity is not None:
            self._by_identity.setdefault(identity, []).append(request_record)
        if len(candidate_ids) == 0:
            self._close_record(request_record, _ClosingReason.EMPTY_REQUEST)
        else:
            self._waiting.append(request_record)
        return request_record

    def _adopt(self, record: _Request, ticket: _PlanTicket) -> None:
        """Move an existing record to *ticket* without submitting or charging."""
        former = record.ticket
        if record in former.requests:
            former.requests.remove(record)
        moved = [arrival for arrival in former.arrivals if arrival.record is record]
        if moved:
            former.arrivals = [
                arrival for arrival in former.arrivals if arrival.record is not record
            ]
            ticket.arrivals.extend(moved)
            ticket.arrivals.sort(key=lambda arrival: arrival.serial)
        record.ticket = ticket
        record.step = ticket.step
        record.owner = ticket.owner
        record.plan_serial = ticket.plan_serial
        had_failure = record.retry_failure is not None
        record.retry_failure = None
        if had_failure:
            self._retire_failure_arrivals(record)
        ticket.requests.append(record)
        if former.terminal_on_failure:
            ticket.terminal_on_failure = True
        if record.state is _RequestState.WAITING:
            self._bind_waiting(record)

    def _bind_waiting(self, record: _Request) -> None:
        """Keep a waiting adopted record in the waiting queue once."""
        if record not in self._waiting:
            self._waiting.append(record)
        if record in self._live:
            self._live.remove(record)

    def _retire_failure_arrivals(self, request: _Request) -> None:
        """Clear the step-failure mark of a record's earlier non-final arrivals."""

        def clear(arrival: _Arrival) -> _Arrival:
            if (
                arrival.record is request
                and not arrival.final
                and arrival.reports_failure
            ):
                return _replace_arrival(arrival, reports_failure=False)
            return arrival

        request.arrivals = [clear(arrival) for arrival in request.arrivals]
        self._pending_delivery = [clear(arrival) for arrival in self._pending_delivery]
        self._log = [clear(arrival) for arrival in self._log]
        for ticket in self._tickets:
            ticket.arrivals = [clear(arrival) for arrival in ticket.arrivals]

    def _estimated_cost(self, request: PlannedEvaluation) -> float:
        """Return the reserved cost estimate of *request*."""
        raw = request.metadata.get(_COST_METADATA, len(request.candidate_ids))
        if isinstance(raw, bool) or not isinstance(
            raw, (int, float, np.integer, np.floating)
        ):
            raise ValidationError("estimated_cost metadata must be a number")
        cost = float(raw)
        if cost < 0.0 or not np.isfinite(cost):
            raise ValidationError(
                "estimated_cost metadata must be finite and non-negative"
            )
        return cost

    def _external_id(
        self, identity: str | None, request_id: np.int64, attempt: int
    ) -> str:
        """Return the external ID of one physical attempt."""
        discriminator = (
            identity[:32] if identity is not None else f"id{int(request_id)}"
        )
        return f"{self.namespace}:{discriminator}:{attempt}"

    # ------------------------------------------------------------- draining

    def _drain(self, *, stamp: int) -> None:
        """Submit waiting requests and collect updates until neither moves."""
        while True:
            started = self._submit_waiting()
            applied = self._collect(stamp=stamp)
            if not started and not applied:
                return

    def _submit_waiting(self, *, only_ticket: _PlanTicket | None = None) -> int:
        """Submit the waiting requests that fit and return how many started."""
        rollback = self.evaluator.supports_batch_rollback()
        started = 0
        while True:
            wave = self._plan_wave(
                only_ticket=only_ticket,
                limit=None if rollback else 1,
            )
            if not wave:
                return started
            started += self._submit_wave(wave)
            if rollback:
                return started

    def _submit_wave(self, wave: list[_Request]) -> int:
        """Submit one wave and reconcile a submit exception."""
        walk = _HandleWalk()
        started: list[_Request] = []
        try:
            for request in wave:
                if self._start(request):
                    started.append(request)
        except BaseException as exc:
            if not isinstance(exc, Exception):
                walk.failure = exc
            failed = wave[len(started)] if len(started) < len(wave) else None
            recorded = self._handle_submit_failure(exc, started, failed, walk)
            if walk.failure is not None:
                raise walk.failure
            if recorded:
                return len(started)
            raise
        return len(started)

    def _plan_wave(
        self,
        *,
        only_ticket: _PlanTicket | None = None,
        limit: int | None = None,
    ) -> list[_Request]:
        """Return the waiting requests that fit one wave right now (FIFO)."""
        wave: list[_Request] = []
        planned_slots = 0
        planned_rows = 0
        planned_cost = 0.0
        planned_budget: dict[_ProblemRecord, int] = {}
        for request in tuple(self._waiting):
            if request.state is not _RequestState.WAITING:
                self._discard_waiting(request)
                continue
            if request.final_produced or request.dropped:
                self._discard_waiting(request)
                continue
            if request.ticket.closed:
                self._close_waiting(request)
                continue
            if not request.ticket.may_submit:
                continue
            if only_ticket is not None and request.ticket is not only_ticket:
                break
            if wave and request.ticket is not wave[0].ticket:
                break
            if self._budget_refused(request, planned_budget=planned_budget):
                self._refuse_budget(request)
                continue
            if not self._fits(
                request,
                planned_slots=planned_slots,
                planned_rows=planned_rows,
                planned_cost=planned_cost,
            ):
                break
            wave.append(request)
            planned_slots += 1
            planned_rows += len(request.rows)
            planned_cost += request.reserved_cost
            if not self._draws_hold(request):
                for node in self._chain(request.problem_record):
                    planned_budget[node] = planned_budget.get(node, 0) + len(
                        request.rows
                    )
            if limit is not None and len(wave) >= limit:
                break
        return wave

    def _fits(
        self,
        request: _Request,
        *,
        planned_slots: int = 0,
        planned_rows: int = 0,
        planned_cost: float = 0.0,
    ) -> bool:
        """Return whether *request* fits the capacity limits."""
        if self._free_slots() - planned_slots < 1:
            return False
        rows = len(request.rows)
        rows_fit = self.max_reserved_fe is None or (
            self._reserved_rows() + planned_rows + rows <= self.max_reserved_fe
        )
        cost_fit = self.max_reserved_cost is None or (
            fsum((self._reserved_cost(), planned_cost, request.reserved_cost))
            <= self.max_reserved_cost
        )
        return rows_fit and cost_fit

    def _draws_hold(self, request: _Request) -> bool:
        """Return whether *request* still draws on an unreleased hold."""
        return (
            request.drawn_rows >= len(request.rows)
            and request.drawn_rows > 0
            and request.hold is not None
            and request.hold.limits
            and not request.hold.released
        )

    def _budget_refused(
        self,
        request: _Request,
        *,
        planned_budget: Mapping[_ProblemRecord, int] | None = None,
    ) -> bool:
        """Return whether the hard budget refuses *request* outright."""
        if self._draws_hold(request):
            return False
        remaining = self._remaining_for_record(request.problem_record, planned_budget)
        return remaining is not None and len(request.rows) > remaining

    def _refuse_budget(self, request: _Request) -> None:
        """Record a request the hard budget will not let run."""
        request.budget_exhausted = True
        self._close_record(request, _ClosingReason.BUDGET_EXHAUSTED)

    def _start(self, request: _Request) -> bool:
        """Submit one physical attempt of *request*; return whether it ran."""
        if request.state is not _RequestState.WAITING:
            return False
        if request.ticket.closed:
            self._close_waiting(request)
            return False
        if not request.ticket.may_submit:
            return False
        if not self._fits(request):
            return False
        if self._budget_refused(request):
            self._refuse_budget(request)
            return False
        had_failure = request.retry_failure is not None
        request.retry_failure = None
        if had_failure:
            self._retire_failure_arrivals(request)
        rows = request.rows
        payload = request.payload_rows
        attempt = request.attempt
        external_id = self._external_id(request.identity, request.request_id, attempt)
        metadata: dict[str, Any] = dict(request.metadata)
        metadata[_EXTERNAL_ID_METADATA] = external_id
        metadata[_ATTEMPT_METADATA] = int(attempt)
        metadata[_COST_METADATA] = float(request.reserved_cost)
        if request.fidelity is not None:
            metadata[_FIDELITY_METADATA] = request.fidelity
        if payload is None:
            payload = request.payload
        if payload is None:
            raise EvaluationProtocolError("a submitted request has no payload")
        definition = EvaluationRequest(
            np.int64(request.request_id), rows, payload, metadata=metadata
        )
        stop_on_failure = (
            self._failure_outcome(request, has_remaining=bool(len(rows)))
            is _FailureOutcome.GIVEN_BACK
        )
        object.__setattr__(definition, _STOP_AT_FIRST_ROW_FAILURE, stop_on_failure)
        problem_record = request.problem_record
        charged_before = problem_record.charged
        for node in self._chain(problem_record):
            node.charged += len(rows)
        request.external_id = external_id
        request.charged_before = charged_before
        request.charged_after = problem_record.charged
        request.charged_rows += len(rows)
        request.applied_sequence = -1
        request.acknowledged_sequence = -1
        request.applied_ids = set()
        request.applied_digests = {}
        if request.drawn_rows:
            request.drawn_rows -= len(rows)
        handle = self.evaluator.submit(definition, problem_record.problem)
        request.handle = handle
        request.state = _RequestState.LIVE
        self._discard_waiting(request)
        if request not in self._live:
            self._live.append(request)
        return True

    def _handle_submit_failure(
        self,
        exc: BaseException,
        started: list[_Request],
        failed: _Request | None,
        walk: _HandleWalk,
    ) -> bool:
        """Reconcile a submit exception and report whether it was recorded."""
        for request in started:
            if request.handle is None:
                continue
            outcome = walk.attempt(self, request)
            if outcome:
                self._close_record(request, _ClosingReason.SUBMISSION_ABORTED_WAVE)
            elif outcome is False:
                self._mark_fatal(exc)
        recorded = False
        if failed is not None:
            ticket = failed.ticket
            is_exception = isinstance(exc, Exception)
            error = EvaluationErrorInfo(
                type(exc).__name__, str(exc), _live_exception=exc
            )
            if is_exception:
                setattr(exc, "ticket", ticket)
            take_failure_path = (
                is_exception
                and not isinstance(exc, EvaluationFatalError)
                and ticket is not None
                and not ticket.terminal_on_failure
            )
            if take_failure_path:
                outcome = self._decide_failure(failed, EvaluationStatus.FAILED, error)
                if outcome is not _FailureOutcome.FINAL:
                    self._deliver_failed_attempt(
                        failed,
                        status=EvaluationStatus.FAILED,
                        error=error,
                        outcome=outcome,
                    )
                    recorded = True
                    return recorded
            self._close_record(
                failed,
                _ClosingReason.SUBMISSION_FAILED,
                error=error,
            )
            if ticket is not None:
                for request in tuple(self._waiting):
                    if request.state is not _RequestState.WAITING:
                        continue
                    if request.ticket is not ticket:
                        continue
                    self._close_record(request, _ClosingReason.SUBMISSION_ABORTED_PLAN)
            recorded = (
                self._fatal is None
                and is_exception
                and not isinstance(exc, EvaluationFatalError)
                and ticket is not None
                and ticket.terminal_on_failure
            )
        return recorded

    # --------------------------------------------------------- collecting

    def _collect(self, *, stamp: int) -> int:
        """Collect and apply every available update, in scheduler order."""
        collect_errors: list[BaseException] = []
        ready: list[tuple[float, int, int, _Request, EvaluationUpdate]] = []
        for request in tuple(self._live):
            if request.state not in {
                _RequestState.LIVE,
                _RequestState.SETTLED_OPEN,
            }:
                continue
            handle = request.handle
            if handle is None:
                continue
            try:
                updates = self.evaluator.collect(handle, wait=False)
            except Exception as exc:
                collect_errors.append(exc)
                continue
            completed_at = getattr(handle, "_completed_at", None)
            for update in updates:
                if (
                    update.status in _TERMINAL_STATUSES
                    and self.timeout is not None
                    and completed_at is not None
                    and handle.started_at is not None
                    and completed_at - handle.started_at >= self.timeout
                ):
                    continue
                ready.append(
                    (
                        time.monotonic() if completed_at is None else completed_at,
                        int(update.request_id),
                        int(update.sequence),
                        request,
                        update,
                    )
                )
        collected_at = time.monotonic()
        applied = 0
        apply_errors: list[BaseException] = []
        stopped: set[int] = set()
        fatal_error: BaseException | None = None
        for _, _, _, request, update in sorted(ready, key=lambda item: item[:3]):
            if fatal_error is not None:
                break
            if id(request) in stopped:
                continue
            if request.state in {_RequestState.UNKNOWN, _RequestState.CLOSED}:
                continue
            try:
                if self._receive(request, update, stamp=stamp):
                    applied += 1
            except BaseException as exc:
                if self._fatal is not None:
                    fatal_error = exc
                    break
                apply_errors.append(exc)
                stopped.add(id(request))
        if fatal_error is not None:
            raise fatal_error
        if self.timeout is not None:
            for request in tuple(self._live):
                handle = request.handle
                if handle is None or handle.started_at is None:
                    continue
                completed_at = getattr(handle, "_completed_at", None)
                reference = collected_at if completed_at is None else completed_at
                if reference - handle.started_at >= self.timeout:
                    self._time_out(request)
        errors = [*collect_errors, *apply_errors]
        if errors:
            raise errors[0]
        return applied

    def _receive(
        self, request: _Request, update: EvaluationUpdate, *, stamp: int
    ) -> bool:
        """Record one update of *request* and report whether it applied."""
        if request.handle is None:
            return False
        if int(update.request_id) != int(request.request_id):
            self._malformed("update request_id does not match the request")
        sequence = int(update.sequence)
        digest = _update_digest(update)
        if sequence <= request.applied_sequence:
            recorded = request.applied_digests.get(sequence)
            if recorded is None or recorded != digest:
                self._malformed("a redelivered update payload differs")
            progressed = sequence > request.acknowledged_sequence
            self._acknowledge(request, sequence)
            if request.state is _RequestState.SETTLED_OPEN:
                self._close_after_ack(request)
            return progressed
        if sequence != request.applied_sequence + 1:
            self._malformed("evaluation update sequence is not contiguous")
        self._validate_update(request, update)
        request.applied_sequence = sequence
        request.applied_digests[sequence] = digest
        valid_ids, valid_values, nan_failure = _valid_rows(update)
        new_rows = [
            int(candidate_id)
            for candidate_id in valid_ids
            if int(candidate_id) not in request.applied_ids
        ]
        request.applied_ids.update(map(int, valid_ids))
        request.result_rows.extend(new_rows)
        terminal = update.status in _TERMINAL_STATUSES
        outcome: _FailureOutcome | None = None
        status = update.status
        error = update.error
        protected = _is_protected_failure(error)
        if nan_failure is not None and not protected:
            error = nan_failure
        if terminal:
            remaining = self._remaining_rows(request)
            request.state = _RequestState.SETTLED_OPEN
            if status is EvaluationStatus.COMPLETED and len(remaining):
                status = EvaluationStatus.FAILED
            if status is EvaluationStatus.COMPLETED:
                outcome = _FailureOutcome.FINAL
            else:
                if not protected:
                    prior_nan = self._current_invalid_error(request, remaining)
                    if prior_nan is not None:
                        error = prior_nan
                outcome = self._decide_failure(request, status, error)
        else:
            request.state = _RequestState.LIVE
        invalid_ids = [
            int(candidate_id)
            for candidate_id in update.candidate_ids
            if int(candidate_id) not in set(map(int, valid_ids))
        ]
        if terminal:
            seen = set(invalid_ids)
            for candidate_id in remaining:
                value = int(candidate_id)
                if value not in seen:
                    seen.add(value)
                    invalid_ids.append(value)
        final = terminal and outcome is _FailureOutcome.FINAL
        arrival = self._build_arrival(
            request,
            valid_ids=valid_ids,
            valid_values=valid_values,
            invalid_ids=invalid_ids,
            block_ids=np.asarray(request.result_rows, dtype=np.int64),
            status=status,
            final=final,
            charged_before=request.charged_before,
            charged_after=request.charged_after,
            rows_charged=True,
            budget_exhausted=False,
            error=error,
            sequence=sequence,
            retry_failure=(
                request.retry_failure if outcome is _FailureOutcome.GIVEN_BACK else None
            ),
            reports_failure=(
                terminal
                and status is not EvaluationStatus.COMPLETED
                and outcome is not _FailureOutcome.RETRIED
            ),
        )
        self._apply_arrival(request, arrival)
        request.last_status = status
        self._acknowledge(request, sequence)
        if terminal:
            self._close_after_ack(
                request, fresh_attempt=outcome is _FailureOutcome.GIVEN_BACK
            )
        return True

    def _validate_update(self, request: _Request, update: EvaluationUpdate) -> None:
        """Reject an update that violates the evaluator contract."""
        requested = set(map(int, request.rows))
        incoming = set(map(int, update.candidate_ids))
        applied = set(request.applied_ids)
        invalid = self._current_invalid_rows(request)
        if not incoming.issubset(requested) or incoming.intersection(applied):
            self._malformed("update candidate IDs are invalid for the request")
        if incoming.intersection(invalid):
            self._malformed(
                "update candidate IDs repeat a failed row in the same attempt"
            )
        if update.result is not None:
            if update.result.candidate_ids is None or not np.array_equal(
                update.result.candidate_ids, update.candidate_ids
            ):
                self._malformed("result candidate IDs do not match the update")
            n_rows = len(update.candidate_ids)
            problem = request.problem_record.problem
            n_obj = int(problem.n_obj)
            n_constraints = int(problem.n_constraints)
            if update.result.f.shape != (n_rows, n_obj) or update.result.g.shape != (
                n_rows,
                n_constraints,
            ):
                self._malformed("result channels do not match the problem dimensions")
        if update.status in {
            EvaluationStatus.PENDING,
            EvaluationStatus.RUNNING,
        } and (update.result is not None or len(update.candidate_ids)):
            self._malformed("non-terminal running updates cannot carry results")
        if update.status is EvaluationStatus.PARTIAL and (
            not len(update.candidate_ids) or update.result is None
        ):
            self._malformed("partial updates require result rows")
        if (
            update.status is EvaluationStatus.COMPLETED
            and len(update.candidate_ids) > 0
            and update.result is None
        ):
            self._malformed("completed result rows require a result")
        if (
            update.status in {EvaluationStatus.FAILED, EvaluationStatus.CANCELLED}
            and update.error is None
        ):
            self._malformed("terminal failure requires error details")
        if (
            update.status is EvaluationStatus.COMPLETED
            and incoming | applied | invalid != requested
        ):
            self._malformed(
                "completed update does not account for all requested candidates"
            )
        if request.state is not _RequestState.LIVE:
            self._malformed("a terminal evaluation cannot transition")
        if update.status not in _ACCEPTED_STATUSES:
            self._malformed("invalid evaluation status transition")

    def _acknowledge(self, request: _Request, sequence: int) -> None:
        """Acknowledge one sequence the evaluator delivered."""
        if sequence <= request.acknowledged_sequence:
            return
        if request.handle is None:
            raise EvaluationProtocolError("a request has no handle to acknowledge")
        self.evaluator.acknowledge(request.handle, sequence)
        request.acknowledged_sequence = sequence

    def _current_attempt_arrivals(self, request: _Request) -> list[_Arrival]:
        """Return arrivals delivered in the request's active physical attempt."""
        return [
            arrival
            for arrival in request.arrivals
            if arrival.charged_before == request.charged_before
            and arrival.charged_after == request.charged_after
        ]

    def _current_invalid_rows(self, request: _Request) -> set[int]:
        """Return rows delivered without values in the current physical attempt."""
        return {
            int(candidate_id)
            for arrival in self._current_attempt_arrivals(request)
            for candidate_id, valid in zip(
                arrival.candidate_ids, arrival.valid, strict=True
            )
            if not valid
        }

    def _current_invalid_error(
        self, request: _Request, remaining: np.ndarray
    ) -> EvaluationErrorInfo | None:
        """Return the current attempt's error for unresolved invalid rows."""
        unresolved = {int(candidate_id) for candidate_id in remaining}
        if not unresolved:
            return None
        for arrival in self._current_attempt_arrivals(request):
            invalid = {
                int(candidate_id)
                for candidate_id, valid in zip(
                    arrival.candidate_ids, arrival.valid, strict=True
                )
                if not valid
            }
            if invalid & unresolved:
                return arrival.error
        return None

    def _reset_waiting(
        self, request: _Request, rows: np.ndarray, *, fresh: bool = False
    ) -> None:
        """Queue *rows* of *request* as its next physical attempt."""
        request.attempt = 0 if fresh else request.attempt + 1
        request.rows = rows
        indices = np.asarray(
            [
                int(np.flatnonzero(request.candidate_ids == candidate_id)[0])
                for candidate_id in rows
            ],
            dtype=np.intp,
        )
        request.row_indices = indices
        if request.payload is not None:
            request.payload_rows = request.payload.take(indices)
        if len(rows) == len(request.candidate_ids):
            request.reserved_cost = request.estimated_cost
        else:
            request.reserved_cost = min(
                request.estimated_cost, request.unit_cost * len(rows)
            )
        request.state = _RequestState.WAITING
        self._bind_waiting(request)

    def _failure_outcome(
        self,
        request: _Request,
        *,
        has_remaining: bool,
        force_raise: bool = False,
    ) -> _FailureOutcome:
        """Return whether a failure of this attempt retries, raises, or ends."""
        ticket = request.ticket
        if has_remaining and request.attempt < self.retry_limit and not ticket.closed:
            return _FailureOutcome.RETRIED
        if (
            (self.on_failure == "raise" or force_raise)
            and not ticket.closed
            and not ticket.terminal_on_failure
        ):
            return _FailureOutcome.GIVEN_BACK
        return _FailureOutcome.FINAL

    def _decide_failure(
        self,
        request: _Request,
        status: EvaluationStatus,
        error: EvaluationErrorInfo | None,
    ) -> _FailureOutcome:
        """Return whether one failed attempt is retried, given back, or final."""
        live = None if error is None else error._live_exception
        force_raise = live is not None and not isinstance(live, Exception)
        outcome = self._failure_outcome(
            request,
            has_remaining=bool(len(self._remaining_rows(request))),
            force_raise=force_raise,
        )
        if outcome is _FailureOutcome.RETRIED:
            request.retry_failure = _RetryFailure(
                attempt=int(request.attempt),
                status=status,
                error=error,
                suspended=not request.ticket.may_submit,
            )
        elif outcome is _FailureOutcome.GIVEN_BACK:
            self.suspend_ticket(request.ticket)
            request.retry_failure = _RetryFailure(
                attempt=int(request.attempt),
                status=status,
                error=error,
                suspended=True,
            )
        return outcome

    def _deliver_failed_attempt(
        self,
        request: _Request,
        *,
        status: EvaluationStatus,
        error: EvaluationErrorInfo | None,
        outcome: _FailureOutcome,
    ) -> None:
        """Apply a failed attempt without an evaluator update and return it."""
        remaining = self._remaining_rows(request)
        arrival = self._build_arrival(
            request,
            valid_ids=[],
            valid_values=[],
            invalid_ids=[int(candidate_id) for candidate_id in remaining],
            block_ids=np.asarray(request.result_rows, dtype=np.int64),
            status=status,
            final=False,
            charged_before=request.charged_before,
            charged_after=request.charged_after,
            rows_charged=True,
            budget_exhausted=False,
            error=error,
            sequence=request.next_sequence,
            retry_failure=(
                request.retry_failure if outcome is _FailureOutcome.GIVEN_BACK else None
            ),
            reports_failure=outcome is _FailureOutcome.GIVEN_BACK,
        )
        self._apply_arrival(request, arrival)
        request.last_status = status
        if outcome is _FailureOutcome.GIVEN_BACK:
            self._close_after_ack(request, fresh_attempt=True)
        else:
            self._release_request(request)
            self._discard_waiting(request)
            self._reset_waiting(request, remaining)

    def _close_after_ack(
        self, request: _Request, *, fresh_attempt: bool = False
    ) -> None:
        """Finish a request whose terminal block was acknowledged."""
        request.state = _RequestState.CLOSED
        self._release_request(request)
        self._drop_handle(request)
        if request.final_produced:
            return
        if request.ticket.closed:
            self._close_record(request, _ClosingReason.CANCELLED_SUBMITTED)
            return
        rows = self._remaining_rows(request)
        self._reset_waiting(request, rows, fresh=fresh_attempt)

    def _time_out(self, request: _Request) -> None:
        """Recover one timed-out request."""
        if request.handle is None:
            return
        returned, error = self._return_handle(request)
        if not returned and error is None:
            error = EvaluationErrorInfo(
                "Timeout", "evaluation timed out and backend cannot terminate"
            )
            self._mark_fatal(EvaluationProtocolError(error.message))
            raise EvaluationFatalError(error.message, self) from self._fatal_cause
        if error is not None:
            raise error
        if request.state is _RequestState.SETTLED_OPEN and request.final_produced:
            request.state = _RequestState.CLOSED
            self._release_request(request)
            return
        if request.state is _RequestState.SETTLED_OPEN:
            self._close_record(request, _ClosingReason.TIMEOUT)
            return
        timeout_error = EvaluationErrorInfo(
            "Timeout",
            "evaluation timed out",
            _live_exception=TimeoutError("evaluation timed out"),
        )
        outcome = self._decide_failure(
            request, EvaluationStatus.CANCELLED, timeout_error
        )
        if outcome is _FailureOutcome.FINAL:
            self._close_record(request, _ClosingReason.TIMEOUT)
            return
        self._deliver_failed_attempt(
            request,
            status=EvaluationStatus.CANCELLED,
            error=timeout_error,
            outcome=outcome,
        )

    def _cancel_handle(self, handle: EvaluationHandle) -> bool:
        """Cancel a handle, treating an exception as refusal."""
        try:
            return bool(self.evaluator.cancel(handle))
        except Exception:
            return False

    def _detach_handle(self, handle: EvaluationHandle) -> bool:
        """Detach a handle, treating an exception as refusal."""
        try:
            return bool(self.evaluator.detach(handle))
        except Exception:
            return False

    # ------------------------------------------------------------ arrivals

    def _build_arrival(
        self,
        request: _Request,
        *,
        valid_ids: list[int],
        valid_values: list[Any],
        invalid_ids: list[int],
        block_ids: np.ndarray | None = None,
        status: EvaluationStatus,
        final: bool,
        charged_before: int,
        charged_after: int,
        rows_charged: bool,
        budget_exhausted: bool,
        error: EvaluationErrorInfo | None,
        sequence: int,
        attempt: int | None = None,
        retry_failure: _RetryFailure | None = None,
        reports_failure: bool = False,
    ) -> _Arrival:
        """Return the arrival of one applied block."""
        block = [int(candidate_id) for candidate_id in valid_ids]
        block.extend(int(candidate_id) for candidate_id in invalid_ids)
        result_ids = (
            np.asarray(block, dtype=np.int64)
            if block_ids is None
            else np.asarray(block_ids, dtype=np.int64)
        )
        count = len(block)
        problem = request.problem_record.problem
        f = np.full((count, int(problem.n_obj)), np.nan, dtype=np.float64)
        g = np.full((count, int(problem.n_constraints)), np.nan, dtype=np.float64)
        cv = np.full(count, np.nan, dtype=np.float64)
        cost = np.full(count, np.nan, dtype=np.float64)
        noise = np.full(f.shape, np.nan, dtype=np.float64)
        valid = [False] * count
        if valid_values:
            from saealib.execution._derivation import aggregate_violations

            g_rows = np.stack([item[1] for item in valid_values])
            cv[0 : len(valid_values)] = aggregate_violations(
                request.aggregate,
                problem.constraints,
                g_rows,
                _request_x_rows(request, valid_ids),
            )
        for row, (f_row, g_row, cost_row, noise_row) in enumerate(valid_values):
            f[row] = f_row
            g[row] = g_row
            cost[row] = cost_row
            noise[row] = noise_row
            valid[row] = True
        return _Arrival(
            ticket=request.ticket,
            request_index=request.request_index,
            replicate=request.replicate,
            request_id=np.int64(request.request_id),
            external_id=request.external_id,
            attempt=int(request.attempt if attempt is None else attempt),
            identity=request.identity,
            metadata=dict(request.metadata),
            candidate_ids=np.asarray(block, dtype=np.int64),
            block_ids=result_ids,
            block_status=status,
            f=f,
            g=g,
            cv=cv,
            cost=cost,
            noise=noise,
            status=(status,) * count,
            valid=tuple(valid),
            size=sum(1 for flag in valid if flag),
            final=final,
            budget_exhausted=budget_exhausted,
            sequence=int(sequence),
            poll_index=0,
            serial=-1,
            charged=request.problem_record.charged,
            charged_before=int(charged_before),
            charged_after=int(charged_after),
            rows_charged=rows_charged,
            error=error,
            problem_record=request.problem_record,
            record=request,
            retry_failure=retry_failure,
            reports_failure=reports_failure,
        )

    def _closing_arrival(
        self,
        request: _Request,
        reason: _ClosingReason,
        *,
        error: EvaluationErrorInfo | None = None,
    ) -> _Arrival:
        """Return the generated final arrival one closing reason produces."""
        request.closing_reason = reason
        failure = request.retry_failure
        submitted_failure = (
            failure if failure is not None and failure.suspended else None
        )
        attempt: int | None = None
        budget_exhausted = reason is _ClosingReason.BUDGET_EXHAUSTED
        if submitted_failure is not None:
            status = submitted_failure.status
            error = submitted_failure.error
            attempt = submitted_failure.attempt
        elif reason is _ClosingReason.SUBMISSION_FAILED:
            status = EvaluationStatus.FAILED
        elif reason is _ClosingReason.BUDGET_EXHAUSTED:
            status = EvaluationStatus.CANCELLED
            error = EvaluationErrorInfo(
                "BudgetExhausted", "the hard evaluation budget is exhausted"
            )
        elif reason is _ClosingReason.EMPTY_REQUEST:
            status = EvaluationStatus.COMPLETED
        elif reason is _ClosingReason.SUBMISSION_ABORTED_WAVE:
            status = EvaluationStatus.CANCELLED
            error = EvaluationErrorInfo(
                "SubmissionAborted", "submission of the wave was aborted"
            )
        elif reason is _ClosingReason.SUBMISSION_ABORTED_PLAN:
            status = EvaluationStatus.CANCELLED
            error = EvaluationErrorInfo(
                "SubmissionAborted",
                "the plan was aborted after a submission failed",
            )
        elif reason is _ClosingReason.TIMEOUT:
            status = EvaluationStatus.CANCELLED
            error = EvaluationErrorInfo(
                "Timeout",
                "evaluation timed out",
                _live_exception=TimeoutError("evaluation timed out"),
            )
        else:
            status = EvaluationStatus.CANCELLED
            error = EvaluationErrorInfo("Cancelled", "evaluation cancelled")
        charged = submitted_failure is not None or reason in _SUBMITTED_REASONS
        current = request.problem_record.charged
        charged_before = request.charged_before if charged else current
        charged_after = request.charged_after if charged else current
        if not charged:
            attempt = request.attempt
        return self._build_arrival(
            request,
            valid_ids=[],
            valid_values=[],
            invalid_ids=[
                int(candidate_id) for candidate_id in self._remaining_rows(request)
            ],
            block_ids=np.asarray(request.result_rows, dtype=np.int64),
            status=status,
            final=True,
            charged_before=charged_before,
            charged_after=charged_after,
            rows_charged=charged,
            budget_exhausted=budget_exhausted,
            error=error,
            sequence=request.next_sequence,
            attempt=attempt,
            reports_failure=(
                reason in {_ClosingReason.SUBMISSION_FAILED, _ClosingReason.TIMEOUT}
                or (
                    reason is _ClosingReason.BUDGET_EXHAUSTED
                    and (failure is not None or request.attempt > 0)
                )
            ),
        )

    def _apply_arrival(self, request: _Request, arrival: _Arrival) -> None:
        """Record an arrival and queue it for delivery."""
        request.arrivals.append(arrival)
        request.next_sequence = max(request.next_sequence, arrival.sequence + 1)
        self._pending_delivery.append(arrival)
        if arrival.final:
            request.final_produced = True

    def _deliver(self) -> list[_Arrival]:
        """Return the queued arrivals, assigning delivery serials."""
        if not self._pending_delivery:
            return []
        applied = self._pending_delivery
        self._pending_delivery = []
        delivered: list[_Arrival] = []
        for arrival in applied:
            self._delivered_serial += 1
            copy = _replace_arrival(
                arrival,
                serial=self._delivered_serial,
                poll_index=self._poll_index,
            )
            self._log.append(copy)
            owner_ticket = copy.ticket if copy.record is None else copy.record.ticket
            if owner_ticket is not None:
                owner_ticket.arrivals.append(copy)
            if copy.final and copy.record is not None:
                copy.record.final_delivered = True
            delivered.append(copy)
        return delivered

    # -------------------------------------------------------------- helpers

    def _release_request(self, request: _Request) -> None:
        """Release the slot and reservation of a finished request."""
        if request in self._live:
            self._live.remove(request)

    def _drop_handle(self, request: _Request) -> None:
        """Forget the evaluator handle of a finished request."""
        request.handle = None

    def _return_drawn(self, request: _Request) -> None:
        """Return the drawn rows of *request* to its hold."""
        if (
            request.drawn_rows
            and request.hold is not None
            and not request.hold.released
        ):
            request.hold.rows += request.drawn_rows
        request.drawn_rows = 0

    def _discard_waiting(self, request: _Request) -> None:
        """Remove *request* from the waiting queue."""
        if request in self._waiting:
            self._waiting.remove(request)

    def _free_slots(self) -> float:
        """Return how many submitted requests fit in the pending limit."""
        if self.max_pending is None:
            return float("inf")
        return float(self.max_pending - len(self._live))

    def _reserved_rows(self) -> int:
        """Return the rows the submitted requests reserve."""
        return sum(len(request.rows) for request in self._live)

    def _reserved_cost(self) -> float:
        """Return the cost the submitted requests reserve."""
        return fsum(request.reserved_cost for request in self._live)

    def _held_rows(self, record: _ProblemRecord) -> int:
        """Return the rows reserved for *record* and not yet charged."""
        total = 0
        for hold in self._holds.values():
            if (
                hold.limits
                and not hold.released
                and any(node is record for node in self._chain(hold.problem_record))
            ):
                total += hold.rows
        for request in self._records:
            if (
                request.drawn_rows
                and request.hold is not None
                and not request.hold.released
                and any(node is record for node in self._chain(request.problem_record))
            ):
                total += request.drawn_rows
        return int(total)

    def _pending_record(self, request: _Request) -> PendingEvaluation:
        """Return the reattachment record of one request."""
        payload = request.payload_rows
        if payload is None:
            payload = request.payload
        if payload is None:
            raise EvaluationProtocolError("a live request has no payload")
        metadata: dict[str, Any] = dict(request.metadata)
        metadata[_EXTERNAL_ID_METADATA] = request.external_id
        metadata[_ATTEMPT_METADATA] = int(request.attempt)
        metadata[_COST_METADATA] = float(request.reserved_cost)
        if request.fidelity is not None:
            metadata[_FIDELITY_METADATA] = request.fidelity
        evaluation_request = EvaluationRequest(
            np.int64(request.request_id), request.rows, payload, metadata=metadata
        )
        return PendingEvaluation(
            evaluation_request,
            request.last_status,
            np.asarray(sorted(request.applied_ids), dtype=np.int64),
            request.applied_sequence,
            request.acknowledged_sequence,
            reserved_cost=request.reserved_cost,
            retry_count=request.attempt,
            checkpointable=True,
            original_candidate_ids=request.rows,
        )

    # ------------------------------------------------------------ retention

    def _sweep(self) -> None:
        """Drop records and tickets that are no longer needed."""
        for request in list(self._records):
            if request.handle is not None:
                continue
            if request.state not in {
                _RequestState.CLOSED,
                _RequestState.UNKNOWN,
            }:
                continue
            if not request.final_delivered:
                continue
            if request.step > self._published_mark:
                continue
            if any(
                arrival.record is request and arrival.serial > self._published_serial
                for arrival in self._log
            ):
                continue
            self._drop(request)
        for ticket in list(self._tickets):
            if any(not request.dropped for request in ticket.requests):
                continue
            if any(arrival.ticket is ticket for arrival in self._log):
                continue
            self._tickets.remove(ticket)
            self._tickets_by_key.pop(ticket.key, None)

    def _drop(self, request: _Request) -> None:
        """Drop one retained record and its reuse entries."""
        request.dropped = True
        if request in self._records:
            self._records.remove(request)
        if request.identity is not None:
            records = self._by_identity.get(request.identity)
            if records is not None:
                if request in records:
                    records.remove(request)
                if not records:
                    del self._by_identity[request.identity]
        self._discard_waiting(request)
        if request in self._live:
            self._live.remove(request)

    # --------------------------------------------------------------- export

    def _export_record(self, request: _Request) -> dict[str, Any]:
        """Return one request of the exported state."""
        return {
            "key": [
                request.ticket.step,
                str(request.ticket.owner),
                request.ticket.plan_serial,
            ],
            "request_index": int(request.request_index),
            "replicate": int(request.replicate),
            "identity": request.identity,
            "input_digest": request.input_digest,
            "request_id": int(request.request_id),
            "problem": _problem_key_image(request.problem_record.key),
            "external_id": request.external_id,
            "attempt": int(request.attempt),
            "state": request.state.value,
            "last_status": request.last_status.value,
            "candidate_ids": np.array(request.candidate_ids, copy=True),
            "payload": None
            if request.payload is None
            else _encode_genomes(request.payload, request.problem_record.codec),
            "fidelity": request.fidelity,
            "metadata": dict(request.metadata),
            "estimated_cost": float(request.estimated_cost),
            "unit_cost": float(request.unit_cost),
            "rows": np.array(request.rows, copy=True),
            "row_indices": np.array(request.row_indices, copy=True),
            "reserved_cost": float(request.reserved_cost),
            "charged_before": int(request.charged_before),
            "charged_after": int(request.charged_after),
            "charged_rows": int(request.charged_rows),
            "applied_sequence": int(request.applied_sequence),
            "acknowledged_sequence": int(request.acknowledged_sequence),
            "applied_ids": np.asarray(sorted(request.applied_ids), dtype=np.int64),
            "result_rows": np.asarray(request.result_rows, dtype=np.int64),
            "applied_digests": [
                [int(sequence), digest]
                for sequence, digest in sorted(request.applied_digests.items())
            ],
            "retry_failure": _export_retry_failure(request.retry_failure),
            "final_produced": bool(request.final_produced),
            "final_delivered": bool(request.final_delivered),
            "next_sequence": int(request.next_sequence),
            "budget_exhausted": bool(request.budget_exhausted),
            "drawn_rows": int(request.drawn_rows),
            "hold": None if request.hold is None else int(request.hold.hold_id),
            "closing_reason": None
            if request.closing_reason is None
            else request.closing_reason.value,
            "has_handle": request.handle is not None,
        }

    def _import_record(self, raw: Mapping[str, Any]) -> _Request:
        """Rebuild one request from the exported state."""
        step, owner, plan_serial = _ticket_key(raw)
        ticket = self._ticket_for(step, owner, plan_serial)
        stored = raw["payload"]
        if stored is not None and not isinstance(stored, Mapping):
            _checkpoint_error("the genome payload must be a mapping")
        hold_id = raw["hold"]
        hold = None if hold_id is None else self._holds.get(int(hold_id))
        problem_record = self._record_for_exported_key(raw["problem"])
        request = _Request(
            ticket=ticket,
            request_index=int(raw["request_index"]),
            replicate=int(raw["replicate"]),
            step=step,
            owner=owner,
            problem_record=problem_record,
            plan_serial=plan_serial,
            candidate_ids=_read_only(
                raw["candidate_ids"],
                dtype=np.dtype(np.int64),
                ndim=1,
                name="candidate_ids",
            ),
            payload=None,
            fidelity=raw["fidelity"],
            metadata=dict(raw["metadata"]),
            identity=raw["identity"],
            input_digest=str(raw["input_digest"]),
            request_id=np.int64(raw["request_id"]),
            estimated_cost=float(raw["estimated_cost"]),
            unit_cost=float(raw["unit_cost"]),
            external_id=str(raw["external_id"]),
            attempt=int(raw["attempt"]),
            state=_RequestState(raw["state"]),
            last_status=EvaluationStatus(raw.get("last_status", "pending")),
            rows=_read_only(
                raw["rows"],
                dtype=np.dtype(np.int64),
                ndim=1,
                name="rows",
            ),
            row_indices=_read_only(
                raw["row_indices"],
                dtype=np.dtype(np.intp),
                ndim=1,
                name="row_indices",
            ),
            payload_rows=None,
            reserved_cost=float(raw["reserved_cost"]),
            charged_before=int(raw["charged_before"]),
            charged_after=int(raw["charged_after"]),
            charged_rows=int(raw["charged_rows"]),
            applied_sequence=int(raw["applied_sequence"]),
            acknowledged_sequence=int(raw["acknowledged_sequence"]),
            applied_ids={int(value) for value in raw["applied_ids"]},
            result_rows=[int(value) for value in raw.get("result_rows", [])],
            applied_digests={
                int(sequence): str(digest)
                for sequence, digest in raw["applied_digests"]
            },
            retry_failure=_import_retry_failure(raw["retry_failure"]),
            final_produced=bool(raw["final_produced"]),
            final_delivered=bool(raw["final_delivered"]),
            next_sequence=int(raw.get("next_sequence", 0)),
            budget_exhausted=bool(raw["budget_exhausted"]),
            drawn_rows=int(raw["drawn_rows"]),
            hold=hold,
            closing_reason=None
            if raw.get("closing_reason") is None
            else _ClosingReason(raw["closing_reason"]),
            handle_pending=bool(raw.get("has_handle", False)),
        )
        remaining = (
            self._remaining_rows(request).tolist()
            if request.state is _RequestState.SETTLED_OPEN
            and not request.final_produced
            else None
        )
        if request.retry_failure is not None and (
            request.final_produced or request.ticket.closed
        ):
            _checkpoint_error(
                "a record with a stored failure cannot be final or on a closed ticket"
            )
        if remaining is not None and not remaining:
            _checkpoint_error("a settled record owes a retry with no rows left")
        ticket.requests.append(request)
        return request

    def _ticket_for(self, step: int, owner: Position, plan_serial: int) -> _PlanTicket:
        """Return the imported ticket for a portable key, creating it if needed."""
        key = (step, str(owner), plan_serial)
        ticket = self._tickets_by_key.get(key)
        if ticket is None:
            ticket = _PlanTicket(
                ticket_id=self._next_ticket_id,
                step=step,
                owner=owner,
                plan_serial=plan_serial,
            )
            self._next_ticket_id += 1
            self._tickets.append(ticket)
            self._tickets_by_key[key] = ticket
        return ticket

    def _decode_genomes(self, payload: Any, problem: Any) -> GenomeBatch:
        """Decode one exported genome payload with *problem*'s codec.

        Whatever the codec raises while reading this payload is what makes the
        payload malformed, so it is reported as one.
        """
        codec = self._record_for(problem).codec
        if codec is None:
            _checkpoint_error(
                "missing_genome_codec: the problem search space offers no GenomeCodec"
            )
        try:
            return codec.decode(payload)
        except ValidationError as exc:
            _checkpoint_error(f"genome payload is malformed: {exc}", exc)

    def _rebuild_membership(self) -> None:
        """Restore queue and live membership from the imported records."""
        for request in self._records:
            if request.state is _RequestState.WAITING:
                self._waiting.append(request)
            elif self._holds_handle(request) and request.state in {
                _RequestState.LIVE,
                _RequestState.SETTLED_OPEN,
            }:
                self._live.append(request)

    def _restore_waiting_order(self, request_ids: Iterable[int]) -> None:
        """Reorder the imported waiting queue by its exported request IDs."""
        waiting = {
            int(request.request_id): request
            for request in self._records
            if request.state is _RequestState.WAITING
        }
        ordered: list[_Request] = []
        for request_id in request_ids:
            request = waiting.pop(int(request_id), None)
            if request is not None:
                ordered.append(request)
        ordered.extend(waiting.values())
        self._waiting = ordered

    def _record_event(self, kind: str, **details: Any) -> None:
        """Append one portable audit event."""
        event: dict[str, Any] = {"type": kind}
        event.update(
            {
                key: _portable_copy(value, where=kind, error=ValidationError)
                for key, value in details.items()
            }
        )
        self._events.append(event)


def _ticket_key(raw: Mapping[str, Any]) -> tuple[int, Position, int]:
    """Return the step, owner, and plan serial a portable key names."""
    step, owner, plan_serial = raw["key"]
    return int(step), Position.parse(str(owner)), int(plan_serial)


def _problem_key_image(key: tuple[str, int]) -> list[Any]:
    """Return one problem key as portable primitives."""
    return [key[0], int(key[1])]


def _problem_key(raw: Any) -> tuple[str, int]:
    """Return one exported problem key as ``(position text, number)``."""
    if (
        not isinstance(raw, (list, tuple))
        or len(raw) != 2
        or not isinstance(raw[0], str)
        or isinstance(raw[1], bool)
        or not isinstance(raw[1], (int, np.integer))
        or int(raw[1]) < 0
    ):
        _checkpoint_error("a problem key must be [position, number]")
    return str(raw[0]), int(raw[1])


def _record_image(raw: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return one exported record after checking its fields."""
    _require_fields(
        raw,
        ("closing_reason", "retry_failure", "result_rows", "has_handle", "problem"),
        "evaluation ledger record",
    )
    if "pending_retry_rows" in raw:
        _checkpoint_error("an evaluation ledger record carries no pending_retry_rows")
    return raw


def _replace_arrival(arrival: _Arrival, **changes: Any) -> _Arrival:
    """Return *arrival* with the given fields replaced."""
    values = {
        field_name: getattr(arrival, field_name)
        for field_name in _Arrival.__dataclass_fields__
    }
    values.update(changes)
    return _Arrival(**values)


def _export_arrival(arrival: _Arrival) -> dict[str, Any]:
    """Return one delivery-log entry of the exported state."""
    ticket = arrival.ticket
    if ticket is None:
        raise ValidationError("a delivered arrival has no ticket")
    return {
        "key": [ticket.step, str(ticket.owner), ticket.plan_serial],
        "request_index": int(arrival.request_index),
        "replicate": int(arrival.replicate),
        "request_id": int(arrival.request_id),
        "problem": _problem_key_image(arrival.problem_record.key),
        "external_id": arrival.external_id,
        "attempt": int(arrival.attempt),
        "identity": arrival.identity,
        "metadata": dict(arrival.metadata),
        "candidate_ids": np.array(arrival.candidate_ids, copy=True),
        "block_ids": np.array(arrival.block_ids, copy=True),
        "block_status": arrival.block_status.value,
        "f": np.array(arrival.f, copy=True),
        "g": np.array(arrival.g, copy=True),
        "cv": np.array(arrival.cv, copy=True),
        "cost": np.array(arrival.cost, copy=True),
        "noise": np.array(arrival.noise, copy=True),
        "status": [status.value for status in arrival.status],
        "valid": list(arrival.valid),
        "size": int(arrival.size),
        "final": bool(arrival.final),
        "budget_exhausted": bool(arrival.budget_exhausted),
        "sequence": int(arrival.sequence),
        "poll_index": int(arrival.poll_index),
        "serial": int(arrival.serial),
        "charged": int(arrival.charged),
        "charged_before": int(arrival.charged_before),
        "charged_after": int(arrival.charged_after),
        "rows_charged": bool(arrival.rows_charged),
        "error": _export_error_info(arrival.error),
        "step_failure": bool(
            arrival.retry_failure is not None
            and arrival.record is not None
            and arrival.record.retry_failure is arrival.retry_failure
        ),
        "reports_failure": bool(arrival.reports_failure),
    }


def _export_error_info(error: EvaluationErrorInfo | None) -> Any:
    """Return the portable form of one evaluation error."""
    if error is None:
        return None
    return {
        "error_type": error.error_type,
        "message": error.message,
        "details": dict(error.details),
    }


def _import_error_info(raw: Any) -> EvaluationErrorInfo | None:
    """Rebuild one evaluation error from its portable form."""
    if raw is None:
        return None
    return EvaluationErrorInfo(
        str(raw["error_type"]), str(raw["message"]), dict(raw["details"])
    )


def _export_retry_failure(failure: _RetryFailure | None) -> Any:
    """Return the portable form of a suspended record's failed attempt."""
    if failure is None:
        return None
    return {
        "attempt": int(failure.attempt),
        "status": failure.status.value,
        "error": _export_error_info(failure.error),
        "suspended": bool(failure.suspended),
    }


def _import_retry_failure(raw: Any) -> _RetryFailure | None:
    """Rebuild a suspended record's failed attempt from the exported state."""
    if raw is None:
        return None
    return _RetryFailure(
        attempt=int(raw["attempt"]),
        status=EvaluationStatus(raw["status"]),
        error=_import_error_info(raw["error"]),
        suspended=bool(raw.get("suspended", True)),
    )


def _import_arrival_payload(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Return the keyword fields of one imported arrival."""
    error = raw["error"]
    return {
        "request_index": int(raw["request_index"]),
        "replicate": int(raw["replicate"]),
        "request_id": np.int64(raw["request_id"]),
        "external_id": str(raw["external_id"]),
        "attempt": int(raw["attempt"]),
        "identity": raw["identity"],
        "metadata": dict(raw["metadata"]),
        "candidate_ids": np.asarray(raw["candidate_ids"], dtype=np.int64),
        "block_ids": np.asarray(
            raw.get("block_ids", raw["candidate_ids"]), dtype=np.int64
        ),
        "block_status": EvaluationStatus(
            raw.get(
                "block_status",
                (
                    raw["status"][0]
                    if raw["status"]
                    else EvaluationStatus.COMPLETED.value
                ),
            )
        ),
        "f": np.asarray(raw["f"], dtype=np.float64),
        "g": np.asarray(raw["g"], dtype=np.float64),
        "cv": np.asarray(raw["cv"], dtype=np.float64),
        "cost": np.asarray(raw["cost"], dtype=np.float64),
        "noise": np.asarray(raw["noise"], dtype=np.float64),
        "status": tuple(EvaluationStatus(value) for value in raw["status"]),
        "valid": tuple(bool(value) for value in raw["valid"]),
        "size": int(raw["size"]),
        "final": bool(raw["final"]),
        "budget_exhausted": bool(raw["budget_exhausted"]),
        "sequence": int(raw["sequence"]),
        "poll_index": int(raw["poll_index"]),
        "serial": int(raw["serial"]),
        "charged": int(raw["charged"]),
        "charged_before": int(raw["charged_before"]),
        "charged_after": int(raw["charged_after"]),
        "rows_charged": bool(raw["rows_charged"]),
        "error": _import_error_info(error),
        "reports_failure": bool(raw.get("reports_failure", False)),
    }


def _import_arrival(
    ledger: _EvaluationLedger,
    raw: Mapping[str, Any],
    records: Mapping[int, _Request],
) -> _Arrival:
    """Rebuild one delivery-log entry and attach the record it names.

    An arrival names its record by request ID, which adoption leaves unchanged;
    it keeps the ticket it was delivered under even when that record has moved
    to another ticket.
    """
    step, owner, plan_serial = _ticket_key(raw)
    ticket = ledger._ticket_for(step, owner, plan_serial)
    payload = _import_arrival_payload(raw)
    payload["problem_record"] = ledger._record_for_exported_key(raw["problem"])
    record = records.get(int(payload["request_id"]))
    retry_failure = (
        record.retry_failure if raw.get("step_failure") and record is not None else None
    )
    return _Arrival(
        ticket=ticket,
        record=record,
        retry_failure=retry_failure,
        **payload,
    )
