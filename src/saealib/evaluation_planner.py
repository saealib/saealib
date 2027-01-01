from __future__ import annotations

import numbers
import pickle
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from saealib._argument_checks import _integer_count, _non_negative_int, _positive_int
from saealib._component_names import _component_name
from saealib._observations import PortableValue
from saealib.acquisition.base import AcquisitionResult
from saealib.component.base import Component
from saealib.component.parameters import updates
from saealib.component.roles import (
    ParameterKind,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.evaluator import (
    EvaluationResult,
    EvaluationStatus,
    EvaluationUpdate,
)
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.registry import register

if TYPE_CHECKING:
    from saealib.execution._true_evaluations import (
        _PlanTicket,
        _Request,
    )
    from saealib.population import Population


_FIDELITY_METADATA = "fidelity"


def _reject_fidelity_metadata(metadata: Mapping[str, Any]) -> None:
    """Refuse a request that gives its fidelity in metadata."""
    if _FIDELITY_METADATA in metadata:
        raise ValidationError(
            "a request's fidelity belongs in the dedicated fidelity field, "
            "not in metadata"
        )


def _read_only(values: Any, *, dtype: np.dtype, ndim: int, name: str) -> np.ndarray:
    """Return an owned, read-only copy of *values* with the given dtype."""
    array = np.asarray(values)
    if array.dtype != dtype or array.ndim != ndim:
        raise ValidationError(f"{name} must have dtype {dtype} and ndim {ndim}")
    owned = np.array(array, dtype=dtype, order="C", copy=True)
    owned.flags.writeable = False
    return owned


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


@dataclass(frozen=True, kw_only=True)
class PlannedEvaluation:
    """One request of an evaluation plan.

    Attributes
    ----------
    candidate_ids : numpy.ndarray
        Candidate rows the request evaluates, int64, 1-D, and unique; owned as
        a read-only copy.  An empty array is a request with nothing to
        evaluate: it is never submitted and settles at once with an empty
        final delivered result.
    replicates : int, optional
        Independent re-evaluations of the same rows.  Each replicate is its
        own physical request and is charged on its own.
    fidelity : int, float, str or None, optional
        Fidelity level of the request.  It is the only place a request carries
        its fidelity; the evaluator receives it as ``metadata["fidelity"]``
        only when the request is submitted or reattached.
    metadata : Mapping[str, PortableValue], optional
        Values the evaluation record returns with the request's delivered results and
        uses in the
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
        ``"fidelity_promotion"``.  The evaluation record carries the rule without acting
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
        if "fidelity" in request:
            raise ValidationError(
                "fidelity= is not accepted; "
                "evaluation_planner.EvaluationPlan.of does not carry a fidelity "
                "level"
            )
        return cls(
            requests=(PlannedEvaluation(candidate_ids=candidate_ids, **request),),
            completion_rule=completion_rule,
        )


class EvaluationPlanner(Component):
    """The evaluation plan of one step of a run.

    Returns the evaluation record's plan for one proposal: the candidate IDs with their
    replicate and fidelity settings, in the order the run issues them.
    """

    def plan(
        self,
        candidates: Population,
        acquisition: AcquisitionResult | None,
    ) -> EvaluationPlan:
        """Return the plan of ``candidates``, which carry assigned IDs.

        ``acquisition`` is ``None`` when the run scores no candidate.
        """
        raise NotImplementedError


register_role(
    EvaluationPlanner,
    Role(
        name="evaluation_planner",
        methods=(
            RoleMethod(
                name="plan",
                parameters=(
                    ParameterSpec("candidates"),
                    ParameterSpec("acquisition"),
                    ParameterSpec(
                        "ratio",
                        kind=ParameterKind.KEYWORD_ONLY,
                        default=None,
                    ),
                    ParameterSpec(
                        "k",
                        kind=ParameterKind.KEYWORD_ONLY,
                        default=None,
                    ),
                ),
                returns="the evaluation plan of one step",
            ),
        ),
    ),
)


def _all_plan(candidates: Population, **request: Any) -> EvaluationPlan:
    """Return one request holding every candidate ID, or an empty plan."""
    ids = np.asarray(candidates.get_array("id"), dtype=np.int64)
    if not len(ids):
        return EvaluationPlan()
    completion_rule = request.pop("completion_rule", "all_requests_completed")
    return EvaluationPlan(
        requests=(PlannedEvaluation(candidate_ids=ids, **request),),
        completion_rule=completion_rule,
    )


@register("evaluation_planner.EvaluateAll")
class EvaluateAll(EvaluationPlanner):
    """Request one true evaluation of every candidate."""

    _requires_acquisition_scores: bool = False

    def plan(
        self,
        candidates: Population,
        acquisition: AcquisitionResult | None,
    ) -> EvaluationPlan:
        """Return one request holding every candidate ID in candidate order."""
        del acquisition
        ids = np.asarray(candidates.get_array("id"), dtype=np.int64)
        if not len(ids):
            return EvaluationPlan()
        return EvaluationPlan.of(ids)


def _scores(
    acquisition: AcquisitionResult | None, n: int, *, sanitize_nonfinite: bool = False
) -> np.ndarray:
    if acquisition is None or acquisition.scores is None:
        raise ValidationError("an acquisition score array is required")
    scores = np.asarray(acquisition.scores)
    if scores.shape != (n,) or scores.dtype != np.float64:
        raise ValidationError("acquisition scores must be float64 with shape (n,)")
    if not np.all(np.isfinite(scores)) and sanitize_nonfinite:
        scores = np.array(scores, copy=True)
        scores[~np.isfinite(scores)] = np.finfo(np.float64).min
    return scores


def select_top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Return stable descending top-k indices."""
    scores = np.asarray(scores)
    if scores.ndim != 1 or scores.dtype != np.float64:
        raise ValidationError("scores must be a float64 vector")
    if not np.all(np.isfinite(scores)):
        raise ValidationError("acquisition scores must be finite")
    count = _integer_count("k", k, None)
    if count < 0 or count > len(scores):
        raise ValidationError(
            f"k must be within the score vector [0, {len(scores)}], got {k!r}"
        )
    return np.array(
        np.argsort(-scores, kind="stable")[:count], dtype=np.intp, copy=True
    )


def select_ratio(scores: np.ndarray, ratio: float) -> np.ndarray:
    """Return stable descending indices for the ratio-selected prefix."""
    scores = np.asarray(scores)
    if scores.ndim != 1 or scores.dtype != np.float64:
        raise ValidationError("scores must be a float64 vector")
    if not np.isfinite(ratio) or ratio < 0.0 or ratio > 1.0:
        raise ValidationError(f"ratio must be in [0, 1], got {ratio!r}")
    n = max(1, int(ratio * len(scores))) if len(scores) else 0
    return select_top_k(scores, n)


def _validate_ratio(value: Any) -> float:
    """Return ``value`` as a finite real ratio in ``[0, 1]``."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValidationError("ratio must be a finite real number in [0, 1]")
    ratio = float(value)
    if not np.isfinite(ratio) or ratio < 0.0 or ratio > 1.0:
        raise ValidationError(f"ratio must be in [0, 1], got {ratio!r}")
    return ratio


def _validate_promotion_fraction(value: Any) -> float:
    """Return ``value`` as a finite promotion fraction in ``(0, 1]``."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValidationError(f"promotion_fraction must be in (0, 1], got {value!r}")
    fraction = float(value)
    if not np.isfinite(fraction) or not 0.0 < fraction <= 1.0:
        raise ValidationError(f"promotion_fraction must be in (0, 1], got {value!r}")
    return fraction


@register("evaluation_planner.Repeated")
class Repeated(EvaluationPlanner):
    """Request every candidate with an explicit replicate count on a run."""

    _requires_acquisition_scores: bool = False

    def __init__(self, replicates: int = 2) -> None:
        self.replicates = _positive_int("replicates", replicates)

    @updates("replicates")
    def _change_replicates(self, replicates: int) -> None:
        self.replicates = _positive_int("replicates", replicates)

    def plan(
        self,
        candidates: Population,
        acquisition: AcquisitionResult | None,
    ) -> EvaluationPlan:
        """Return one replicated request holding every candidate ID."""
        del acquisition
        return _all_plan(candidates, replicates=self.replicates)


@register("evaluation_planner.Fidelity")
class Fidelity(EvaluationPlanner):
    """Attach an explicit fidelity level to every candidate on a run.

    This planner is exported so the refusal is reachable, but any configuration
    that contains it is refused before a run in this beta: a lower fidelity
    level could be returned as the answer.  A new way to name evaluation
    functions will replace it.  The level is the first argument (default 0).
    """

    _requires_acquisition_scores: bool = False

    def __init__(self, fidelity: int = 0) -> None:
        self.fidelity = _non_negative_int("fidelity", fidelity)

    def plan(
        self,
        candidates: Population,
        acquisition: AcquisitionResult | None,
    ) -> EvaluationPlan:
        """Return one fidelity-carrying request holding every candidate ID."""
        del acquisition
        return _all_plan(candidates, fidelity=self.fidelity)


@register("evaluation_planner.FidelityPromotion")
class FidelityPromotion(Fidelity):
    """Request every candidate at one fidelity and mark a promotion continuation.

    This planner is exported so the refusal is reachable, but any configuration
    that contains it is refused before a run in this beta: a lower fidelity
    level could be returned as the answer.  A new way to name evaluation
    functions will replace it.  The low-fidelity level and next level are the
    first two arguments.
    """

    def __init__(
        self,
        fidelity: int = 0,
        next_fidelity: int | None = None,
        *,
        promotion_count: int | None = None,
        promotion_fraction: float = 0.5,
    ) -> None:
        super().__init__(fidelity)
        self.next_fidelity = (
            None
            if next_fidelity is None
            else _integer_count("next_fidelity", next_fidelity, self.fidelity + 1)
        )
        self.promotion_count = (
            None
            if promotion_count is None
            else _positive_int("promotion_count", promotion_count)
        )
        self.promotion_fraction = _validate_promotion_fraction(promotion_fraction)

    def plan(
        self,
        candidates: Population,
        acquisition: AcquisitionResult | None,
    ) -> EvaluationPlan:
        """Return the low-fidelity request and its continuation metadata."""
        if self.next_fidelity is None:
            return super().plan(candidates, acquisition)
        del acquisition
        return _all_plan(
            candidates,
            completion_rule="fidelity_promotion",
            fidelity=self.fidelity,
            metadata={
                "next_fidelity": self.next_fidelity,
                "promotion_count": self.promotion_count,
                "promotion_fraction": self.promotion_fraction,
            },
        )


def _fidelity_planner_name(value: object) -> str | None:
    """Return the refused fidelity planner name of ``value``, if any."""
    if isinstance(value, FidelityPromotion):
        return "FidelityPromotion"
    if isinstance(value, Fidelity):
        return "Fidelity"
    return None


def _fidelity_planner_message(name: str) -> str:
    """Return the refusal message for one unavailable fidelity planner."""
    return (
        f"{name} cannot be used in this beta: a lower fidelity level could be "
        "returned as the answer. A new way to name evaluation functions will "
        "replace it; use a custom evaluation_planner.EvaluationPlanner instead."
    )


def _find_fidelity_planner(root: object) -> object | None:
    """Return a reachable fidelity planner in ``root``, or ``None``."""
    from saealib.component.position import Position
    from saealib.execution.preparation._fidelity import _iter_configured

    for value, _ in _iter_configured(root, Position.root(), set()):
        return value
    return None


def _fidelity_planner_error(value: object) -> ConfigurationError | None:
    """Return the refusal for a reachable fidelity planner, or ``None``."""
    found = _find_fidelity_planner(value)
    if found is None:
        return None
    name = _fidelity_planner_name(found) or _component_name(found)
    return ConfigurationError(
        _fidelity_planner_message(name), code="fidelity_planner_unavailable"
    )


@register("evaluation_planner.Ratio")
class Ratio(EvaluationPlanner):
    """Evaluate the stable prefix selected by a ratio on a run."""

    _requires_acquisition_scores: bool = True

    def __init__(self, ratio: float, sanitize_nonfinite: bool = False) -> None:
        self.ratio = _validate_ratio(ratio)
        self.sanitize_nonfinite = bool(sanitize_nonfinite)

    def plan(
        self,
        candidates: Population,
        acquisition: AcquisitionResult | None,
        *,
        ratio: float | None = None,
    ) -> EvaluationPlan:
        """Return the ratio-selected prefix of the proposal's candidates."""
        ids = np.asarray(candidates.get_array("id"), dtype=np.int64)
        if not len(ids):
            return EvaluationPlan()
        scores = _scores(
            acquisition,
            len(ids),
            sanitize_nonfinite=self.sanitize_nonfinite,
        )
        effective = self.ratio if ratio is None else _validate_ratio(ratio)
        indices = select_ratio(scores, effective)
        return EvaluationPlan.of(ids[indices])


class _StrategyRatioPlanner(Ratio):
    """Ratio planner an individual-based strategy builds by default."""

    _parameter_replacement_advice: ClassVar[Mapping[str, str]] = {
        "ratio": (
            "the strategy sets this planner's ratio every step; change the "
            "strategy's evaluation_ratio instead"
        )
    }


@register("evaluation_planner.TopK")
class TopK(EvaluationPlanner):
    """Evaluate the stable top-k acquisition scores on a run."""

    _requires_acquisition_scores: bool = True

    def __init__(self, k: int, sanitize_nonfinite: bool = False) -> None:
        self.k = _non_negative_int("k", k)
        self.sanitize_nonfinite = bool(sanitize_nonfinite)

    def plan(
        self,
        candidates: Population,
        acquisition: AcquisitionResult | None,
        *,
        k: int | None = None,
    ) -> EvaluationPlan:
        """Return the top-k candidate IDs in stable descending score order."""
        ids = np.asarray(candidates.get_array("id"), dtype=np.int64)
        if not len(ids):
            return EvaluationPlan()
        scores = _scores(
            acquisition,
            len(ids),
            sanitize_nonfinite=self.sanitize_nonfinite,
        )
        effective = self.k if k is None else _non_negative_int("k", k)
        indices = select_top_k(scores, effective)
        if not len(indices):
            return EvaluationPlan()
        return EvaluationPlan.of(ids[indices])


class _StrategyTopKPlanner(TopK):
    """Top-k planner a pre-selection strategy builds by default."""

    _parameter_replacement_advice: ClassVar[Mapping[str, str]] = {
        "k": (
            "the strategy sets this planner's k every step; change the "
            "strategy's n_select instead"
        )
    }


@dataclass(frozen=True)
class ReplicateSummary:
    """Aggregated observations for one candidate batch."""

    candidate_ids: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    count: np.ndarray

    def __post_init__(self):
        """Own arrays and validate aggregate shapes."""
        ids = np.array(self.candidate_ids, dtype=np.int64, copy=True)
        mean = np.array(self.mean, dtype=np.float64, copy=True)
        std = np.array(self.std, dtype=np.float64, copy=True)
        count = np.array(self.count, dtype=np.int64, copy=True)
        if mean.ndim != 2 or std.shape != mean.shape or count.shape != (len(ids),):
            raise ValidationError("replicate summary shapes are inconsistent")
        object.__setattr__(self, "candidate_ids", ids)
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "std", std)
        object.__setattr__(self, "count", count)


def aggregate_replicates(candidate_ids, observations) -> ReplicateSummary:
    """Aggregate repeated objective observations by stable candidate ID."""
    ids = np.asarray(candidate_ids, dtype=np.int64)
    values = np.asarray(observations, dtype=np.float64)
    if values.ndim != 3 or values.shape[1] != len(ids):
        raise ValidationError(
            "observations must have shape (replicate, candidate, objective)"
        )
    return ReplicateSummary(
        ids,
        values.mean(axis=0),
        values.std(axis=0),
        np.full(len(ids), values.shape[0], dtype=np.int64),
    )


def _aggregate_repeated_updates(
    ticket: _PlanTicket,
    updates_by_request: Mapping[int, Iterable[EvaluationUpdate]],
    final_update: EvaluationUpdate,
) -> EvaluationUpdate:
    """Aggregate the replicates of the request ``final_update`` belongs to."""
    if final_update.status is not EvaluationStatus.COMPLETED:
        return final_update
    index = next(
        request.request_index
        for request in ticket.requests
        if int(request.request_id) == int(final_update.request_id)
    )
    requests = [item for item in ticket.requests if item.request_index == index]
    observations: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    for request in requests:
        for update in updates_by_request.get(int(request.request_id), ()):
            if update.result is None:
                continue
            for row, candidate_id in enumerate(update.candidate_ids):
                observations.setdefault(int(candidate_id), []).append(
                    (
                        np.asarray(update.result.f[row], dtype=np.float64),
                        np.asarray(update.result.g[row], dtype=np.float64),
                    )
                )
    candidate_ids = np.asarray(
        [value for value in requests[0].candidate_ids if int(value) in observations],
        dtype=np.int64,
    )
    if not len(candidate_ids):
        return final_update
    f = np.asarray(
        [
            np.mean([item[0] for item in observations[int(candidate_id)]], axis=0)
            for candidate_id in candidate_ids
        ],
        dtype=np.float64,
    )
    g = np.asarray(
        [
            np.mean([item[1] for item in observations[int(candidate_id)]], axis=0)
            for candidate_id in candidate_ids
        ],
        dtype=np.float64,
    )
    return EvaluationUpdate(
        final_update.request_id,
        final_update.status,
        candidate_ids,
        EvaluationResult(f, g, candidate_ids=candidate_ids),
        final_update.error,
        final_update.sequence,
    )


def _combine_plan_updates(
    requests: tuple[_Request, ...],
    updates_by_request: Mapping[int, Iterable[EvaluationUpdate]],
    final_update: EvaluationUpdate,
) -> EvaluationUpdate:
    """Combine the latest result for each candidate in a multi-request plan."""
    values: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    ordered_requests = sorted(
        enumerate(requests),
        key=lambda item: (
            float(item[1].fidelity if item[1].fidelity is not None else -np.inf),
            item[0],
        ),
    )
    for _, request in ordered_requests:
        for update in updates_by_request.get(int(request.request_id), ()):
            if update.result is None:
                continue
            for row, candidate_id in enumerate(update.candidate_ids):
                values[int(candidate_id)] = (
                    np.asarray(update.result.f[row], dtype=np.float64),
                    np.asarray(update.result.g[row], dtype=np.float64),
                )
    candidate_order: list[int] = []
    seen: set[int] = set()
    for request in requests:
        for candidate_id in request.candidate_ids:
            candidate_id = int(candidate_id)
            if candidate_id in values and candidate_id not in seen:
                candidate_order.append(candidate_id)
                seen.add(candidate_id)
    candidate_ids = np.asarray(candidate_order, dtype=np.int64)
    if len(candidate_ids) == 0:
        return final_update
    f = np.asarray([values[int(candidate_id)][0] for candidate_id in candidate_ids])
    g = np.asarray([values[int(candidate_id)][1] for candidate_id in candidate_ids])
    return EvaluationUpdate(
        final_update.request_id,
        final_update.status,
        candidate_ids,
        EvaluationResult(f, g, candidate_ids=candidate_ids),
        final_update.error,
        final_update.sequence,
    )


__all__ = [
    "EvaluateAll",
    "EvaluationPlan",
    "EvaluationPlanner",
    "Fidelity",
    "FidelityPromotion",
    "Ratio",
    "Repeated",
    "ReplicateSummary",
    "TopK",
    "aggregate_replicates",
    "select_ratio",
    "select_top_k",
]
