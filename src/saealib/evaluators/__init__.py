"""
Evaluator abstraction.

An ``Evaluator`` is the single entry point through which the driven runtime
turns a batch of candidates into raw objective values and raw constraint
values. Centralizing evaluation here enables
pluggable execution backends (serial, parallel, asynchronous, ...) without
changing strategy or algorithm code.
"""

from __future__ import annotations

import pickle
import threading
import time
import traceback
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np

from saealib.exceptions import (
    EvaluationError,
    EvaluationProtocolError,
    ValidationError,
)
from saealib.population.genome import DenseVectorBatch, GenomeBatch, genome_value

if TYPE_CHECKING:
    from saealib.problem import Problem


__all__ = [
    "AsyncEvaluator",
    "EvaluationAdapter",
    "EvaluationErrorInfo",
    "EvaluationHandle",
    "EvaluationLimits",
    "EvaluationQuery",
    "EvaluationRequest",
    "EvaluationResult",
    "EvaluationStatus",
    "EvaluationUpdate",
    "Evaluator",
    "JoblibEvaluator",
    "PendingEvaluation",
    "SerialEvaluator",
]


#: Metadata key marking a request whose results must not reach the algorithm.
NO_TELL_METADATA = "no_tell"

#: Metadata key carrying who requested an evaluation.
ORIGIN_KIND_METADATA = "origin_kind"

#: Evaluation requested by the flow.
ORIGIN_KIND_FLOW = 0

#: Evaluation requested by a transition at a commit point.
ORIGIN_KIND_TRANSITION = 1

#: Evaluation requested for the rows of a row request that carry no values yet.
ORIGIN_KIND_APPENDED_ROWS = 2

#: Private request attribute carrying whether a row failure stops this submission.
_STOP_AT_FIRST_ROW_FAILURE = "_stop_at_first_row_failure"


def request_origin_kind(request: EvaluationRequest) -> int:
    """Return who requested the evaluation of *request*.

    Parameters
    ----------
    request : EvaluationRequest
        Request whose metadata carries the origin; an arrival of the ledger's
        delivery log carries the same metadata under the same attribute.

    Returns
    -------
    int
        ``0`` for a request of the flow, ``1`` for a request of a transition,
        and ``2`` for a request that evaluates the rows a row request added
        without values.
    """
    value = request.metadata.get(ORIGIN_KIND_METADATA, ORIGIN_KIND_FLOW)
    if isinstance(value, bool):
        return ORIGIN_KIND_FLOW
    try:
        return int(value)
    except (TypeError, ValueError):
        return ORIGIN_KIND_FLOW


class EvaluationStatus(str, Enum):
    """State of a submitted evaluation."""

    PENDING = "pending"
    RUNNING = "running"
    PARTIAL = "partial"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class EvaluationQuery:
    """Request context supplied to an :class:`EvaluationAdapter`."""

    request_id: np.int64
    candidate_ids: np.ndarray
    metadata: Mapping[str, Any] = field(default_factory=dict)


class EvaluationAdapter(Protocol):
    """Transform genomes into the payload consumed by a problem evaluation."""

    def transform(self, genomes: GenomeBatch, request: EvaluationQuery) -> Any:
        """Return an evaluation payload batch for *genomes*."""
        ...


def _owned_array(value: Any, *, dtype: np.dtype, ndim: int, name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype != dtype or arr.ndim != ndim:
        raise ValidationError(f"{name} must have dtype {dtype} and ndim {ndim}")
    result = np.array(arr, dtype=dtype, order="C", copy=True)
    result.flags.writeable = False
    return result


def _payload_value(payload: Any, index: int) -> object:
    if isinstance(payload, GenomeBatch):
        return genome_value(payload, index)
    return payload[index]


def _row_nan_error(
    candidate_id: int,
    f: Any,
    g: Any,
) -> ValueError | None:
    """Return the failure a row with a NaN channel reports, or None."""
    for label, values in (("constraint", g), ("objective", f)):
        for index, value in enumerate(
            np.atleast_1d(np.asarray(values, dtype=np.float64))
        ):
            if np.isnan(value):
                return ValueError(
                    f"NaN in {label} {index} of candidate {int(candidate_id)}"
                )
    return None


@dataclass
class EvaluationResult:
    """Validated numeric result for a batch of candidates."""

    f: np.ndarray
    g: np.ndarray
    candidate_ids: np.ndarray | None = field(default=None, kw_only=True)
    cost: np.ndarray | None = field(default=None, kw_only=True)
    noise: np.ndarray | None = field(default=None, kw_only=True)
    outputs: dict[str, np.ndarray] = field(default_factory=dict, kw_only=True)

    def __post_init__(self) -> None:
        self.f = _owned_array(self.f, dtype=np.dtype(np.float64), ndim=2, name="f")
        self.g = _owned_array(self.g, dtype=np.dtype(np.float64), ndim=2, name="g")
        n = len(self.f)
        if len(self.g) != n:
            raise ValidationError("EvaluationResult channel lengths must match")
        if self.candidate_ids is not None:
            self.candidate_ids = _owned_array(
                self.candidate_ids,
                dtype=np.dtype(np.int64),
                ndim=1,
                name="candidate_ids",
            )
            if len(self.candidate_ids) != n:
                raise ValidationError("candidate_ids length must match result rows")
            if len(np.unique(self.candidate_ids)) != n:
                raise ValidationError("candidate_ids must be unique")
        if self.cost is not None:
            self.cost = _owned_array(
                self.cost, dtype=np.dtype(np.float64), ndim=1, name="cost"
            )
            if len(self.cost) != n:
                raise ValidationError("cost length must match result rows")
            if not np.all(np.isfinite(self.cost)) or np.any(self.cost < 0.0):
                raise ValidationError(
                    f"cost must hold finite non-negative values, got {self.cost!r}"
                )
        if self.noise is not None:
            self.noise = _owned_array(
                self.noise, dtype=np.dtype(np.float64), ndim=2, name="noise"
            )
            if self.noise.shape[0] != n or self.noise.shape[1] != self.f.shape[1]:
                raise ValidationError("noise must have shape (n, n_obj)")
        normalized: dict[str, np.ndarray] = {}
        for name, value in self.outputs.items():
            arr = np.asarray(value)
            if arr.dtype != np.float64 or arr.ndim == 0 or arr.shape[0] != n:
                raise ValidationError(
                    f"outputs[{name!r}] must be float64 with leading size {n}"
                )
            arr = np.array(arr, dtype=np.float64, order="C", copy=True)
            arr.flags.writeable = False
            normalized[name] = arr
        pickle.dumps(normalized)
        self.outputs = normalized


class _PartialEvaluationError(Exception):
    """Carry successful rows and the first cause of one failed submission."""

    def __init__(self, result: EvaluationResult, error: BaseException) -> None:
        super().__init__(str(error))
        self.result = result
        self.error = error


def _checked_values(values: Any, expected: int, name: str) -> np.ndarray:
    """Return the values of one row, refusing a wrong number of them."""
    array = np.asarray(values, dtype=float)
    if array.size != expected:
        raise ValueError(
            f"a row has {array.size} {name} value(s), but the problem defines "
            f"{expected}"
        )
    return array.reshape(expected)


def _evaluated_rows(
    f: np.ndarray,
    g: np.ndarray,
    candidate_ids: np.ndarray,
    successes: list[int],
    failure: BaseException | None,
) -> tuple[EvaluationResult | None, BaseException | None]:
    """Return the successful rows of a batch with its first failure."""
    if failure is None:
        return EvaluationResult(f=f, g=g), None
    if not successes:
        return None, failure
    rows = np.asarray(successes, dtype=np.intp)
    return (
        EvaluationResult(f=f[rows], g=g[rows], candidate_ids=candidate_ids[rows]),
        failure,
    )


def _request_query(request: EvaluationRequest) -> EvaluationQuery:
    """Return what an evaluation adapter may read of a request."""
    return EvaluationQuery(
        request_id=request.request_id,
        candidate_ids=request.candidate_ids,
        metadata=request.metadata,
    )


def _request_result(
    request: EvaluationRequest,
    result: EvaluationResult | None,
    failure: BaseException | None,
) -> EvaluationResult:
    """Return a request's result, or raise its failure with the rows it kept.

    Only a request submitted by the runtime has a reader for the kept rows.
    """
    if failure is not None:
        if result is not None and hasattr(request, _STOP_AT_FIRST_ROW_FAILURE):
            raise _PartialEvaluationError(result, failure)
        raise failure
    assert result is not None
    return result


class _RemoteTracebackError(Exception):
    """Show the traceback of an exception raised in another process."""

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.text = text

    def __str__(self) -> str:
        return f"\n{self.text}"


class _RowFailure:
    """Carry the exception of one row, also to another process."""

    def __init__(self, error: BaseException) -> None:
        self.error = error

    def __reduce__(self) -> tuple[Any, ...]:
        # An exception that cannot be restored would break the whole batch.
        error = self.error
        try:
            from joblib.externals.cloudpickle import dumps

            payload = dumps(error)
        except Exception:
            payload = None
        try:
            message = str(error)
        except Exception:
            message = "the exception has no readable message"
        text = "".join(
            traceback.format_exception(type(error), error, error.__traceback__)
        )
        return _restored_row_failure, (payload, type(error).__name__, message, text)


def _restored_row_failure(
    payload: bytes | None, error_type: str, message: str, text: str
) -> _RowFailure:
    """Rebuild a row failure, naming the exception when it cannot be restored."""
    error: Any = None
    if payload is not None:
        try:
            error = pickle.loads(payload)
        except Exception:
            error = None
    if not isinstance(error, Exception):
        error = EvaluationError(error_type, message)
    error.__cause__ = _RemoteTracebackError(text)
    return _RowFailure(error)


def _refuse_unpicklable_problem(problem: Problem) -> None:
    """Explain a failure of a process pool that cannot receive the problem."""
    try:
        pickle.dumps(problem)
    except Exception as exc:
        raise ValidationError(
            "backend='multiprocessing' needs a problem that pickle can serialize; "
            "define its functions at module level or use backend='loky' "
            f"({type(exc).__name__}: {exc})"
        ) from exc


def _evaluate_row(problem: Problem, row: int, x: np.ndarray) -> tuple[int, Any]:
    """Evaluate one row in a joblib worker and return it with its number.

    A process pool that uses plain pickle finds only module-level functions.
    """
    from saealib.problem.problem import _raw_evaluation_payload

    try:
        with _raw_evaluation_payload():
            g = _checked_values(
                problem.evaluate_constraints(x), problem.n_constraints, "constraint"
            )
            f = _checked_values(problem.evaluate(x), problem.n_obj, "objective")
    except Exception as exc:
        return row, _RowFailure(exc)
    return row, (f, g)


@dataclass(frozen=True, init=False)
class EvaluationLimits:
    """Limits one evaluator asks the driven runtime to apply.

    A failure covers its own row: rows the request already computed are kept
    with their candidate IDs, and only the remaining rows are retried and
    charged again. With ``on_failure="raise"`` and ``retry_limit=0`` evaluation
    stops at the first failing row, except that :class:`JoblibEvaluator`
    evaluates the whole request first; with ``on_failure="skip"`` or retries the
    later rows of the submission still run. A NaN objective or raw constraint
    value fails its row; positive and negative infinity stay valid values.

    Attributes
    ----------
    max_pending : int or None
        Largest number of submitted requests; ``None`` sets no limit.
    timeout : float or None
        Seconds a computation may run before it is treated as failed.
    max_reserved_fe : int or None
        Largest number of rows submitted requests may reserve.
    max_reserved_cost : float or None
        Largest estimated cost submitted requests may reserve.
    retry_limit : int
        Retries a failed row receives before the run raises or skips it.
    on_failure : str
        ``"raise"`` stops the run on a failed row; ``"skip"`` continues
        without its failed rows.
    """

    max_pending: int | None
    timeout: float | None
    max_reserved_fe: int | None
    max_reserved_cost: float | None
    retry_limit: int
    on_failure: str

    def __init__(
        self,
        *,
        max_pending: int | None = None,
        timeout: float | None = None,
        max_reserved_fe: int | None = None,
        max_reserved_cost: float | None = None,
        retry_limit: int = 0,
        on_failure: str = "raise",
    ) -> None:
        if max_pending is not None and (
            isinstance(max_pending, bool)
            or not isinstance(max_pending, (int, np.integer))
            or int(max_pending) < 1
        ):
            raise ValidationError("max_pending must be a positive integer or None")
        if timeout is not None and (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float, np.integer, np.floating))
            or not np.isfinite(timeout)
            or float(timeout) < 0.0
        ):
            raise ValidationError("timeout must be finite and non-negative, or None")
        if max_reserved_fe is not None and (
            isinstance(max_reserved_fe, bool)
            or not isinstance(max_reserved_fe, (int, np.integer))
            or int(max_reserved_fe) < 0
        ):
            raise ValidationError(
                "max_reserved_fe must be a non-negative integer or None"
            )
        if max_reserved_cost is not None and (
            isinstance(max_reserved_cost, bool)
            or not isinstance(max_reserved_cost, (int, float, np.integer, np.floating))
            or not np.isfinite(max_reserved_cost)
            or float(max_reserved_cost) < 0.0
        ):
            raise ValidationError(
                "max_reserved_cost must be finite and non-negative, or None"
            )
        if (
            isinstance(retry_limit, bool)
            or not isinstance(retry_limit, (int, np.integer))
            or int(retry_limit) < 0
        ):
            raise ValidationError("retry_limit must be a non-negative integer")
        if not isinstance(on_failure, str) or on_failure not in {"raise", "skip"}:
            raise ValidationError(
                f"on_failure must be 'raise' or 'skip', not {on_failure!r}"
            )
        object.__setattr__(
            self, "max_pending", None if max_pending is None else int(max_pending)
        )
        object.__setattr__(self, "timeout", None if timeout is None else float(timeout))
        object.__setattr__(
            self,
            "max_reserved_fe",
            None if max_reserved_fe is None else int(max_reserved_fe),
        )
        object.__setattr__(
            self,
            "max_reserved_cost",
            None if max_reserved_cost is None else float(max_reserved_cost),
        )
        object.__setattr__(self, "retry_limit", int(retry_limit))
        object.__setattr__(self, "on_failure", on_failure)


@dataclass(frozen=True)
class EvaluationErrorInfo:
    """Serializable error information for a failed evaluation."""

    error_type: str
    message: str
    details: Mapping[str, Any] = field(default_factory=dict)
    _live_exception: BaseException | None = field(
        default=None, compare=False, repr=False
    )

    def __post_init__(self) -> None:
        pickle.dumps(dict(self.details))

    def __getstate__(self) -> dict[str, Any]:
        return {
            "error_type": self.error_type,
            "message": self.message,
            "details": dict(self.details),
        }

    def __setstate__(self, state: Mapping[str, Any]) -> None:
        object.__setattr__(self, "error_type", state["error_type"])
        object.__setattr__(self, "message", state["message"])
        object.__setattr__(self, "details", dict(state["details"]))
        object.__setattr__(self, "_live_exception", None)


@dataclass(frozen=True, init=False)
class EvaluationRequest:
    """Input payload whose snapshot semantics depend on how it was built.

    Passing an existing ``GenomeBatch`` directly, such as ``pop.genomes``,
    does not guarantee that the request owns an immutable snapshot of the
    input: a Population-backed batch may remain a view of live storage.  The
    normal planner path instead calls ``genomes.take(indices)`` to construct
    an independent batch value, which can be treated as the request's input
    snapshot.
    """

    request_id: np.int64
    candidate_ids: np.ndarray
    payload: GenomeBatch
    outputs: tuple[str, ...] = ("f", "g")
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        request_id: np.int64,
        candidate_ids: np.ndarray,
        payload: GenomeBatch | np.ndarray | None = None,
        outputs: tuple[str, ...] = ("f", "g"),
        metadata: Mapping[str, Any] | None = None,
        *,
        x: np.ndarray | None = None,
    ) -> None:
        if np.asarray(request_id).shape != ():
            raise ValidationError("request_id must be scalar")
        if x is not None:
            if payload is not None:
                raise ValidationError("EvaluationRequest accepts either payload or x")
            payload = x
        if payload is None:
            raise ValidationError("EvaluationRequest requires a payload")
        if isinstance(payload, np.ndarray):
            payload = DenseVectorBatch(
                _owned_array(
                    payload,
                    dtype=np.dtype(np.float64),
                    ndim=2,
                    name="x",
                )
            )
        if not isinstance(payload, GenomeBatch):
            raise ValidationError(
                "EvaluationRequest payload must implement the GenomeBatch protocol"
            )
        object.__setattr__(self, "request_id", np.int64(request_id))
        ids = _owned_array(
            candidate_ids, dtype=np.dtype(np.int64), ndim=1, name="candidate_ids"
        )
        if len(ids) != len(payload) or len(ids) != len(np.unique(ids)):
            raise ValidationError(
                "request candidate_ids must be unique and match payload"
            )
        object.__setattr__(self, "candidate_ids", ids)
        object.__setattr__(self, "payload", payload)
        object.__setattr__(self, "outputs", tuple(outputs))
        metadata = {} if metadata is None else dict(metadata)
        pickle.dumps(metadata)
        object.__setattr__(self, "metadata", metadata)

    @property
    def x(self) -> np.ndarray:
        """Return the dense compatibility view when the payload is numeric."""
        if isinstance(self.payload, DenseVectorBatch):
            return self.payload.array
        raise ValidationError(
            "EvaluationRequest.x requires a DenseNumericView-compatible "
            "DenseVectorBatch payload; this request carries a non-dense "
            f"{type(self.payload).__name__} payload"
        )


@dataclass
class EvaluationHandle:
    """Runtime reference to submitted evaluation work."""

    request_id: np.int64
    status: EvaluationStatus
    backend_token: Any = None
    _sync_result: EvaluationResult | None = None
    _sync_error: EvaluationErrorInfo | None = None
    _delivered_sequence: int = -1
    _acknowledged_sequence: int = -1
    started_at: float | None = field(default_factory=time.monotonic)
    _candidate_ids: np.ndarray | None = field(default=None, repr=False)
    _detached: bool = field(default=False, repr=False)
    _completed_at: float | None = field(default=None, repr=False)
    _completion_key: int | None = field(default=None, repr=False)


@dataclass(frozen=True)
class EvaluationUpdate:
    """One delivered evaluation update."""

    request_id: np.int64
    status: EvaluationStatus
    candidate_ids: np.ndarray
    result: EvaluationResult | None = None
    error: EvaluationErrorInfo | None = None
    sequence: int = 0

    def __post_init__(self) -> None:
        if self.sequence < 0:
            raise EvaluationProtocolError("update sequence must be non-negative")
        ids = _owned_array(
            self.candidate_ids, dtype=np.dtype(np.int64), ndim=1, name="candidate_ids"
        )
        if len(ids) != len(np.unique(ids)):
            raise EvaluationProtocolError("update candidate_ids must be unique")
        object.__setattr__(self, "candidate_ids", ids)
        if self.result is not None and self.result.candidate_ids is None:
            raise EvaluationProtocolError("lifecycle result requires candidate_ids")


@dataclass(frozen=True)
class PendingEvaluation:
    """Serializable record for submitted work."""

    request: EvaluationRequest
    status: EvaluationStatus
    applied_candidate_ids: np.ndarray
    last_delivered_sequence: int = -1
    last_acknowledged_sequence: int = -1
    processing: Mapping[int, str] = field(default_factory=dict)
    buffered_updates: tuple[EvaluationUpdate, ...] = ()
    reserved_cost: float = 0.0
    retry_count: int = 0
    checkpointable: bool = False
    original_candidate_ids: np.ndarray | None = None
    feedback_result: Any = None
    fatal_error: EvaluationErrorInfo | None = None
    prediction: Any = None

    def __post_init__(self) -> None:
        ids = _owned_array(
            self.applied_candidate_ids,
            dtype=np.dtype(np.int64),
            ndim=1,
            name="applied_candidate_ids",
        )
        object.__setattr__(self, "applied_candidate_ids", ids)
        object.__setattr__(self, "processing", dict(self.processing))
        original = (
            self.request.candidate_ids
            if self.original_candidate_ids is None
            else self.original_candidate_ids
        )
        original = _owned_array(
            original,
            dtype=np.dtype(np.int64),
            ndim=1,
            name="original_candidate_ids",
        )
        if len(original) != len(np.unique(original)):
            raise ValidationError("original_candidate_ids must be unique")
        object.__setattr__(self, "original_candidate_ids", original)
        if self.reserved_cost < 0 or not np.isfinite(self.reserved_cost):
            raise ValidationError("reserved_cost must be finite and non-negative")
        if self.retry_count < 0:
            raise ValidationError("retry_count must be non-negative")


# Each thread sees only the request it evaluates itself.
_RUNNING_REQUEST: ContextVar[EvaluationRequest | None] = ContextVar(
    "running_request", default=None
)


@contextmanager
def _running(request: EvaluationRequest) -> Generator[None]:
    """Name the request whose evaluation calls ``evaluate_batch``."""
    token = _RUNNING_REQUEST.set(request)
    try:
        yield
    finally:
        _RUNNING_REQUEST.reset(token)


def _evaluate_request_outcome(
    evaluator: Evaluator, request: EvaluationRequest, problem: Problem
) -> tuple[EvaluationResult | None, BaseException | None]:
    """Return the result and failure of one evaluator request call."""
    try:
        with _running(request):
            return evaluator.evaluate_request(request, problem), None
    except _PartialEvaluationError as exc:
        return exc.result, exc.error
    except BaseException as exc:
        return None, exc


def _handle_updates(handle: EvaluationHandle) -> list[EvaluationUpdate]:
    """Return the single delivered update of a synchronous outcome handle."""
    if handle._acknowledged_sequence >= 0:
        return []
    result = handle._sync_result
    error = handle._sync_error
    if result is None and error is None:
        return []
    ids = (
        result.candidate_ids
        if result is not None and result.candidate_ids is not None
        else np.empty(0, dtype=np.int64)
    )
    handle._delivered_sequence = 0
    return [
        EvaluationUpdate(
            request_id=handle.request_id,
            status=handle.status,
            candidate_ids=ids,
            result=result,
            error=error,
            sequence=0,
        )
    ]


class Evaluator(ABC):
    """Base class for batch evaluators."""

    @property
    def evaluation_limits(self) -> EvaluationLimits:
        """Return the limits this evaluator asks the driven runtime to apply."""
        return EvaluationLimits()

    @abstractmethod
    def evaluate_batch(
        self, x: GenomeBatch | np.ndarray, problem: Problem
    ) -> EvaluationResult:
        """
        Evaluate a batch of design vectors.

        Parameters
        ----------
        x : np.ndarray
            Design vectors to evaluate. shape = (n, dim)
        problem : Problem
            The optimization problem providing the objective and constraints.

        Returns
        -------
        EvaluationResult
            Batched raw objective values and raw constraint values.
        """
        ...

    def submit(self, request: EvaluationRequest, problem: Problem) -> EvaluationHandle:
        """Submit a request through the synchronous adapter."""
        result, failure = _evaluate_request_outcome(self, request, problem)
        if failure is not None:
            if result is not None and result.candidate_ids is None:
                raise EvaluationProtocolError(
                    "a failed evaluation result requires candidate_ids"
                )
            error = EvaluationErrorInfo(
                type(failure).__name__, str(failure), _live_exception=failure
            )
            return EvaluationHandle(
                request.request_id,
                EvaluationStatus.FAILED,
                _sync_result=result,
                _sync_error=error,
            )
        assert result is not None
        if result.candidate_ids is None:
            result.candidate_ids = request.candidate_ids
            result.__post_init__()
        elif not np.array_equal(result.candidate_ids, request.candidate_ids):
            raise EvaluationProtocolError("result candidate_ids do not match request")
        return EvaluationHandle(
            request.request_id, EvaluationStatus.COMPLETED, _sync_result=result
        )

    def evaluate_request(
        self, request: EvaluationRequest, problem: Problem
    ) -> EvaluationResult:
        """Evaluate a request, including its public metadata boundary.

        The runtime always calls this method, which passes the payload to
        :meth:`evaluate_batch`.  Override it to read the candidate IDs or the
        metadata of a request; otherwise override :meth:`evaluate_batch`.

        :class:`SerialEvaluator` and :class:`JoblibEvaluator` keep the finished
        rows of a request here, unless :meth:`evaluate_batch` is overridden on
        the class or on the instance.  They then call the override, also through
        ``super().evaluate_request(request, problem)``, and an exception it
        raises fails every row of the request, because the override may change
        the values of the finished rows.

        Wrappers should pass the submitted request through unchanged. A request
        rebuilt by a wrapper loses the runtime's private failure policy, so
        :class:`SerialEvaluator` stops at the first failing row.
        """
        with _running(request):
            return self.evaluate_batch(request.payload, problem)

    @classmethod
    def has_partial_lifecycle_override(cls) -> bool:
        """Return whether lifecycle adapter methods are only partly overridden."""
        methods = ("submit", "collect", "acknowledge")
        overridden = [
            getattr(cls, name) is not getattr(Evaluator, name) for name in methods
        ]
        return any(overridden) and not all(overridden)

    def supports_batch_rollback(self) -> bool:
        """Return whether failed batch submission can be rolled back."""
        return False

    def collect(
        self, handle: EvaluationHandle, *, wait: bool = True
    ) -> list[EvaluationUpdate]:
        """Return unacknowledged updates for a handle."""
        if handle._detached:
            return []
        return _handle_updates(handle)

    def acknowledge(self, handle: EvaluationHandle, sequence: int) -> None:
        """Acknowledge one contiguous update sequence."""
        if (
            sequence != handle._acknowledged_sequence + 1
            or sequence > handle._delivered_sequence
        ):
            raise EvaluationProtocolError("evaluation sequences must be contiguous")
        handle._acknowledged_sequence = sequence

    def cancel(self, handle: EvaluationHandle) -> bool:
        """Cancel submitted work when the backend supports cancellation."""
        return False

    def detach(self, handle: EvaluationHandle) -> bool:
        """Detach work whose result must no longer be delivered."""
        return False

    def can_reattach(self, pending: PendingEvaluation) -> bool:
        """Return whether pending work can be restored after checkpoint load."""
        return False

    def reattach(
        self, pending: PendingEvaluation, problem: Problem
    ) -> EvaluationHandle:
        """Restore a pending request or raise when unsupported."""
        raise EvaluationProtocolError(
            f"evaluator cannot reattach request {int(pending.request.request_id)}"
        )


class _BundledEvaluator(Evaluator):
    """Bundled evaluator whose class default limits can be overridden per instance."""

    evaluation_limits = EvaluationLimits()

    def _overrides_batch(self, bundled: type[Evaluator]) -> bool:
        """Return whether ``evaluate_batch`` is not the one of ``bundled``."""
        method = getattr(self.evaluate_batch, "__func__", None)
        return method is not bundled.evaluate_batch


@dataclass
class _AsyncJob:
    """One request queued or running on the daemon thread workers."""

    request: EvaluationRequest
    problem: Problem
    handle: EvaluationHandle
    done: bool = False
    result: EvaluationResult | None = None
    exception: BaseException | None = None
    cancelled: bool = False
    thread: threading.Thread | None = None


class AsyncEvaluator(_BundledEvaluator):
    """Evaluator backed by daemon worker threads with a pending queue."""

    def __init__(
        self,
        evaluator: Evaluator | None = None,
        *,
        max_workers: int = 1,
        max_pending: int | None = None,
        timeout: float | None = None,
        max_reserved_fe: int | None = None,
        max_reserved_cost: float | None = None,
        retry_limit: int = 0,
        on_failure: str = "raise",
    ) -> None:
        if (
            isinstance(max_workers, bool)
            or not isinstance(max_workers, (int, np.integer))
            or int(max_workers) < 1
        ):
            raise ValidationError("max_workers must be positive")
        self._evaluator = evaluator
        if evaluator is not None:
            inner_limits = evaluator.evaluation_limits
            if not isinstance(inner_limits, EvaluationLimits):
                raise ValidationError(
                    "an evaluator's evaluation_limits must be an EvaluationLimits, "
                    f"not {type(inner_limits).__name__}"
                )
            if inner_limits != EvaluationLimits():
                raise ValidationError(
                    "AsyncEvaluator cannot wrap an evaluator that sets evaluation "
                    "limits itself"
                )
        self._max_workers = int(max_workers)
        self.evaluation_limits = EvaluationLimits(
            max_pending=self._max_workers if max_pending is None else max_pending,
            timeout=timeout,
            max_reserved_fe=max_reserved_fe,
            max_reserved_cost=max_reserved_cost,
            retry_limit=retry_limit,
            on_failure=on_failure,
        )
        self._condition = threading.Condition()
        self._queue: deque[_AsyncJob] = deque()
        self._active: dict[int, _AsyncJob] = {}
        self._closed = False

    def evaluate_batch(
        self, x: GenomeBatch | np.ndarray, problem: Problem
    ) -> EvaluationResult:
        """Evaluate one batch on the wrapped evaluator."""
        if self._evaluator is None:
            raise EvaluationProtocolError("AsyncEvaluator requires a batch evaluator")
        return self._evaluator.evaluate_batch(x, problem)

    def supports_batch_rollback(self) -> bool:
        """Return whether submitted work can be detached."""
        return True

    def submit(self, request: EvaluationRequest, problem: Problem) -> EvaluationHandle:
        """Submit work without blocking the caller."""
        handle = EvaluationHandle(
            request.request_id,
            EvaluationStatus.PENDING,
            _candidate_ids=request.candidate_ids,
            started_at=None,
        )
        job = _AsyncJob(request=request, problem=problem, handle=handle)
        handle.backend_token = job
        with self._condition:
            if self._closed:
                raise EvaluationProtocolError("AsyncEvaluator is closed")
            self._queue.append(job)
            self._dispatch_locked()
        return handle

    def _dispatch_locked(self) -> None:
        while (
            not self._closed and len(self._active) < self._max_workers and self._queue
        ):
            job = self._queue.popleft()
            if job.cancelled:
                continue
            job.handle.started_at = time.monotonic()
            self._active[id(job.handle)] = job
            thread = threading.Thread(
                target=self._run_job,
                args=(job,),
                daemon=True,
                name=f"saealib-evaluator-{int(job.request.request_id)}",
            )
            job.thread = thread
            thread.start()

    def _run_job(self, job: _AsyncJob) -> None:
        target = self._evaluator if self._evaluator is not None else self
        result, failure = _evaluate_request_outcome(target, job.request, job.problem)
        with self._condition:
            job.result = result
            job.exception = failure
            job.handle._completed_at = time.monotonic()
            job.done = True
            self._active.pop(id(job.handle), None)
            self._dispatch_locked()
            self._condition.notify_all()

    def _stalled_locked(self) -> bool:
        return (
            len(self._active) >= self._max_workers
            and bool(self._queue)
            and all(job.handle._detached for job in self._active.values())
        )

    def _queued_locked(self, job: _AsyncJob) -> bool:
        return any(item is job for item in self._queue)

    def collect(
        self, handle: EvaluationHandle, *, wait: bool = True
    ) -> list[EvaluationUpdate]:
        """Collect one completed update, optionally without waiting."""
        job = handle.backend_token
        if not isinstance(job, _AsyncJob):
            raise EvaluationProtocolError("async handle has no job backend token")
        with self._condition:
            while not job.done:
                if self._queued_locked(job) and self._stalled_locked():
                    raise RuntimeError(
                        "every evaluator worker slot is held by a timed-out "
                        "evaluation and work is waiting"
                    )
                if not wait:
                    return []
                self._condition.wait()
            if job.cancelled:
                return []
            if handle._detached:
                return []
            if handle._sync_result is None and handle._sync_error is None:
                error: BaseException | None = job.exception
                result = job.result
                if error is None:
                    if result is None:
                        return []
                    try:
                        if result.candidate_ids is None:
                            result.candidate_ids = handle._candidate_ids
                            result.__post_init__()
                        elif handle._candidate_ids is not None and not np.array_equal(
                            result.candidate_ids, handle._candidate_ids
                        ):
                            raise EvaluationProtocolError(
                                "async result candidate_ids mismatch"
                            )
                    except Exception as exc:
                        error = exc
                        result = None
                elif result is not None and result.candidate_ids is None:
                    error = EvaluationProtocolError(
                        "a failed evaluation result requires candidate_ids"
                    )
                    result = None
                if error is not None:
                    handle._sync_result = result
                    handle._sync_error = EvaluationErrorInfo(
                        type(error).__name__, str(error), _live_exception=error
                    )
                    handle.status = EvaluationStatus.FAILED
                else:
                    handle._sync_result = result
                    handle.status = EvaluationStatus.COMPLETED
                if handle._completed_at is None:
                    handle._completed_at = time.monotonic()
        return _handle_updates(handle)

    def cancel(self, handle: EvaluationHandle) -> bool:
        """Cancel work that has not started."""
        job = handle.backend_token
        if not isinstance(job, _AsyncJob):
            return False
        with self._condition:
            if job.done:
                return False
            if job in self._queue:
                self._queue.remove(job)
                job.cancelled = True
                job.done = True
                handle.status = EvaluationStatus.CANCELLED
                self._condition.notify_all()
                return True
            return False

    def detach(self, handle: EvaluationHandle) -> bool:
        """Detach a running computation, which keeps its worker slot until done.

        A computation that has completed holds no slot, so its handle keeps its
        state and its result can still be collected.
        """
        job = handle.backend_token
        if not isinstance(job, _AsyncJob):
            return False
        with self._condition:
            if job.done and not job.cancelled:
                return True
            if job in self._queue:
                self._queue.remove(job)
                job.cancelled = True
                job.done = True
            handle._detached = True
            handle.status = EvaluationStatus.CANCELLED
            self._condition.notify_all()
        return True

    def acknowledge(self, handle: EvaluationHandle, sequence: int) -> None:
        """Acknowledge one asynchronous update."""
        super().acknowledge(handle, sequence)

    def close(self) -> None:
        """Release worker resources without waiting for detached work."""
        with self._condition:
            self._closed = True
            while self._queue:
                job = self._queue.popleft()
                job.cancelled = True
                job.done = True
                job.handle.status = EvaluationStatus.CANCELLED
            threads = [
                job.thread
                for job in self._active.values()
                if job.thread is not None and not job.handle._detached
            ]
            self._condition.notify_all()
        for thread in threads:
            thread.join()


class SerialEvaluator(_BundledEvaluator):
    """Default evaluator: evaluates each candidate sequentially.

    A failure covers its own row: computed rows stay with their candidate IDs
    and only the remaining rows are retried. Later rows still run under
    ``on_failure="skip"`` or while retries remain; with ``on_failure="raise"``
    and no retry left, evaluation stops at the first failing row. A NaN
    objective, raw constraint value or constraint violation fails its row;
    positive and negative infinity stay valid values.
    """

    def __init__(self, *, retry_limit: int = 0, on_failure: str = "raise") -> None:
        self.evaluation_limits = EvaluationLimits(
            retry_limit=retry_limit, on_failure=on_failure
        )

    def evaluate_batch(
        self, x: GenomeBatch | np.ndarray, problem: Problem
    ) -> EvaluationResult:
        """Evaluate a batch, using the problem's optional evaluation adapter.

        The adapter receives the running request when ``x`` is its payload, as
        in an override that calls ``super().evaluate_batch(x, problem)``.  For
        any other array it receives request 0 and row numbers as candidate IDs.
        """
        genomes = (
            x
            if isinstance(x, GenomeBatch)
            else DenseVectorBatch(np.atleast_2d(np.asarray(x, dtype=float)))
        )
        running = _RUNNING_REQUEST.get()
        if running is not None and x is running.payload:
            query = _request_query(running)
        else:
            query = EvaluationQuery(
                request_id=np.int64(0),
                candidate_ids=np.arange(len(genomes), dtype=np.int64),
            )
        result, failure = self._run_rows(
            genomes, problem, query, detect_nan=False, stop_first=True
        )
        if failure is not None:
            raise failure
        assert result is not None
        return result

    def evaluate_request(
        self, request: EvaluationRequest, problem: Problem
    ) -> EvaluationResult:
        """Evaluate a request while exposing its context to the adapter.

        A request submitted by the runtime carries its failure policy. A
        request rebuilt by a wrapper loses that mark and stops at the first
        failing row; pass the submitted request through unchanged to keep the
        runtime's policy. An overridden ``evaluate_batch`` is used instead of
        the row handling, and an exception it raises fails every row.
        """
        if self._overrides_batch(SerialEvaluator):
            return Evaluator.evaluate_request(self, request, problem)
        query = _request_query(request)
        stop_first = getattr(request, _STOP_AT_FIRST_ROW_FAILURE, True)
        result, failure = self._run_rows(
            request.payload,
            problem,
            query,
            detect_nan=True,
            stop_first=bool(stop_first),
        )
        return _request_result(request, result, failure)

    def _run_rows(
        self,
        x: GenomeBatch,
        problem: Problem,
        request: EvaluationQuery,
        *,
        detect_nan: bool,
        stop_first: bool,
    ) -> tuple[EvaluationResult | None, BaseException | None]:
        from saealib.problem.problem import (
            _function_x,
            _raw_evaluation_payload,
        )

        genomes = x
        payload: Any = genomes
        convert_original = problem.evaluation_adapter is None
        if problem.evaluation_adapter is not None:
            payload = problem.evaluation_adapter.transform(genomes, request)
        elif isinstance(genomes, DenseVectorBatch):
            payload = genomes.array
        if convert_original and isinstance(payload, np.ndarray):
            payload = _function_x(problem, payload)
        n = len(genomes)
        n_constraints = problem.n_constraints

        f = np.empty((n, problem.n_obj), dtype=float)
        g = np.empty((n, n_constraints), dtype=float)

        with _raw_evaluation_payload():
            raw = problem.evaluate_batch(payload)
        successes: list[int] = []
        first_failure: BaseException | None = None
        candidate_ids = np.asarray(request.candidate_ids, dtype=np.int64)
        for i in range(n):
            xi = cast(np.ndarray, _payload_value(payload, i))
            candidate_id = int(candidate_ids[i])
            try:
                if raw is None:
                    with _raw_evaluation_payload():
                        g_i = problem.evaluate_constraints(xi)
                        f_i = problem.evaluate(xi)
                else:
                    f_raw, g_raw = raw
                    g_i = g_raw[i]
                    f_i = f_raw[i]
                g_i = _checked_values(g_i, n_constraints, "constraint")
                f_i = _checked_values(f_i, problem.n_obj, "objective")
                if detect_nan:
                    nan_failure = _row_nan_error(candidate_id, f_i, g_i)
                    if nan_failure is not None:
                        raise nan_failure
            except Exception as exc:
                if first_failure is None:
                    first_failure = exc
                if stop_first:
                    break
                continue
            f[i] = f_i
            g[i] = g_i
            successes.append(i)

        return _evaluated_rows(f, g, candidate_ids, successes, first_failure)


class JoblibEvaluator(_BundledEvaluator):
    """
    Parallel evaluator backed by `joblib <https://joblib.readthedocs.io>`_.

    Candidates in each batch are evaluated in parallel using joblib's
    ``Parallel`` / ``delayed`` interface.  The default backend ``"loky"``
    uses cloudpickle, so problem functions defined as lambdas or closures
    are handled without extra serialisation work.

    A failure covers its own row: every row of a request is evaluated, the
    computed rows are kept and only the failed rows are retried.  With
    ``on_failure="raise"`` and no retry left, the first failure in row order is
    raised after the whole request.  An exception that cannot be sent back from
    a worker process is reported as :class:`~saealib.exceptions.EvaluationError`
    with its type name and message.  With ``"loky"``, a worker process that dies
    fails every row of its request, because the row that killed it is unknown.
    ``"multiprocessing"`` does not notice a dead worker, and the request never
    ends.

    The name of another registered joblib backend is passed on to joblib::

        JoblibEvaluator(n_jobs=-1, backend="dask")   # Dask cluster
        JoblibEvaluator(n_jobs=-1, backend="ray")    # Ray cluster

    Parameters
    ----------
    n_jobs : int
        Number of parallel workers.  ``-1`` uses all available CPU cores
        (joblib convention).  ``1`` disables parallelism.
    backend : str
        joblib backend name.  ``"loky"`` (default) launches fresh worker
        processes with cloudpickle serialisation.  Other built-in options:
        ``"threading"``, ``"multiprocessing"``.  With more than one worker,
        ``"multiprocessing"`` needs a problem that ``pickle`` can serialize, so
        its functions must be defined at module level; any other problem is
        refused.  Third-party backends
        ``"dask"`` and ``"ray"`` require the corresponding packages and a
        running cluster; saealib is not tested with them.
    **joblib_kwargs
        Additional keyword arguments forwarded verbatim to
        ``joblib.Parallel``.  Useful for ``verbose``, ``prefer``,
        ``require``, ``timeout``, etc.

    Raises
    ------
    ImportError
        If joblib is not installed.

    Notes
    -----
    **Island-model nested parallelism**: when multiple islands each own a
    ``JoblibEvaluator``, CPU cores may be over-subscribed.  Choose
    ``n_jobs`` so that the sum over the evaluators fits the available cores.
    A surrounding ``joblib.parallel_backend`` does not change the number of
    workers, because the evaluator passes its own ``n_jobs``.

    Wrap the evaluator in :class:`AsyncEvaluator` for asynchronous evaluation.

    This evaluator does not use ``Problem.evaluate_batch`` even when a
    ``Problem`` overrides it; combining per-row parallel dispatch (this
    class) with a single vectorized batch call is tracked separately.  When
    the problem has an ``evaluation_adapter``, the adapter transforms the
    request once in the calling process and workers evaluate its rows.
    """

    def __init__(
        self,
        n_jobs: int = -1,
        backend: str = "loky",
        *,
        retry_limit: int = 0,
        on_failure: str = "raise",
        **joblib_kwargs: object,
    ) -> None:
        try:
            import joblib as _joblib
        except ImportError as exc:
            raise ImportError(
                "JoblibEvaluator requires joblib. "
                "Install it with: pip install saealib[parallel]"
            ) from exc
        self._n_jobs = n_jobs
        self._backend = backend
        self.evaluation_limits = EvaluationLimits(
            retry_limit=retry_limit, on_failure=on_failure
        )
        self._joblib_kwargs = joblib_kwargs

    @property
    def n_jobs(self) -> int:
        """Number of parallel workers (joblib convention; ``-1`` = all cores)."""
        return self._n_jobs

    @property
    def backend(self) -> str:
        """Joblib backend name."""
        return self._backend

    def evaluate_batch(
        self, x: GenomeBatch | np.ndarray, problem: Problem
    ) -> EvaluationResult:
        """
        Evaluate candidates in parallel using joblib.

        With a problem evaluation adapter, the adapter transforms the batch
        once in this process as in :class:`SerialEvaluator`; workers evaluate
        the transformed rows.

        Parameters
        ----------
        x : GenomeBatch or np.ndarray
            Genomes or design vectors to evaluate.  shape = (n, dim)
        problem : Problem
            The optimization problem providing the objective and constraints.

        Returns
        -------
        EvaluationResult
            Batched raw objective values and raw constraint values.
        """
        if problem.evaluation_adapter is None:
            from saealib.problem.problem import _function_x

            x = _function_x(problem, np.atleast_2d(np.asarray(x, dtype=float)))
            ids = np.arange(len(x), dtype=np.int64)
            result, failure = self._run_rows(x, problem, ids, detect_nan=False)
        else:
            genomes = (
                x
                if isinstance(x, GenomeBatch)
                else DenseVectorBatch(np.atleast_2d(np.asarray(x, dtype=float)))
            )
            running = _RUNNING_REQUEST.get()
            if running is not None and x is running.payload:
                query = _request_query(running)
            else:
                query = EvaluationQuery(
                    request_id=np.int64(0),
                    candidate_ids=np.arange(len(genomes), dtype=np.int64),
                )
            payload = problem.evaluation_adapter.transform(genomes, query)
            rows = [_payload_value(payload, i) for i in range(len(genomes))]
            ids = np.asarray(query.candidate_ids, dtype=np.int64)
            result, failure = self._run_rows(rows, problem, ids, detect_nan=False)
        if failure is not None:
            raise failure
        assert result is not None
        return result

    def evaluate_request(
        self, request: EvaluationRequest, problem: Problem
    ) -> EvaluationResult:
        """Evaluate every row of a request and keep the rows that succeed.

        An overridden ``evaluate_batch`` is used instead, and an exception it
        raises fails every row.  With a problem evaluation adapter, the
        adapter transforms the request once in the calling process and workers
        evaluate the transformed rows.
        """
        if self._overrides_batch(JoblibEvaluator):
            return Evaluator.evaluate_request(self, request, problem)
        ids = np.asarray(request.candidate_ids, dtype=np.int64)
        if problem.evaluation_adapter is None:
            from saealib.problem.problem import _function_x

            x = _function_x(
                problem, np.atleast_2d(np.asarray(request.payload, dtype=float))
            )
            result, failure = self._run_rows(x, problem, ids, detect_nan=True)
        else:
            query = _request_query(request)
            payload = problem.evaluation_adapter.transform(request.payload, query)
            rows = [_payload_value(payload, i) for i in range(len(request.payload))]
            result, failure = self._run_rows(rows, problem, ids, detect_nan=True)
        return _request_result(request, result, failure)

    def _run_rows(
        self,
        x: Any,
        problem: Problem,
        candidate_ids: np.ndarray,
        *,
        detect_nan: bool,
    ) -> tuple[EvaluationResult | None, BaseException | None]:
        from joblib import Parallel, delayed

        n = len(x)

        # Options such as return_as may deliver the rows in another order.
        try:
            outcomes = sorted(
                Parallel(
                    n_jobs=self._n_jobs,
                    backend=self._backend,
                    **self._joblib_kwargs,
                )(delayed(_evaluate_row)(problem, i, x[i]) for i in range(n)),
                key=lambda item: item[0],
            )
        except Exception:
            if self._backend == "multiprocessing":
                _refuse_unpicklable_problem(problem)
            raise

        f = np.empty((n, problem.n_obj), dtype=float)
        g = np.empty((n, problem.n_constraints), dtype=float)
        successes: list[int] = []
        first_failure: BaseException | None = None
        for i, outcome in outcomes:
            if isinstance(outcome, _RowFailure):
                error: BaseException | None = outcome.error
            else:
                f[i], g[i] = outcome
                error = (
                    _row_nan_error(int(candidate_ids[i]), f[i], g[i])
                    if detect_nan
                    else None
                )
            if error is None:
                successes.append(i)
            elif first_failure is None:
                first_failure = error
        return _evaluated_rows(f, g, candidate_ids, successes, first_failure)


def _read_evaluation_limits(evaluator: Any) -> EvaluationLimits:
    """Read and validate the single limits value an evaluator exposes."""
    limits = evaluator.evaluation_limits
    if not isinstance(limits, EvaluationLimits):
        raise ValidationError(
            "evaluator.evaluation_limits must be an EvaluationLimits, not "
            f"{type(limits).__name__}"
        )
    if (
        limits.timeout is not None
        and type(evaluator).cancel is Evaluator.cancel
        and type(evaluator).detach is Evaluator.detach
    ):
        raise ValidationError(
            "timeout requires an evaluator with cancellation or detach support"
        )
    return limits
