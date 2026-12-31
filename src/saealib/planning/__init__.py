from __future__ import annotations

import numbers
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from saealib._argument_checks import _integer_count, _non_negative_int, _positive_int
from saealib.acquisition.base import AcquisitionResult
from saealib.component.base import Component
from saealib.component.parameters import updates
from saealib.component.roles import (
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.evaluators import (
    EvaluationResult,
    EvaluationStatus,
    EvaluationUpdate,
)
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution._ledger import EvaluationPlan
from saealib.registry import register

if TYPE_CHECKING:
    from saealib.execution._ledger import (
        _PlanTicket,
        _Request,
    )
    from saealib.population import Population


class EvaluationPlanner(Component):
    """The evaluation plan of one step of a driven run.

    Returns the ledger's plan for one proposal: the candidate IDs with their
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
    from saealib.execution._ledger import PlannedEvaluation

    completion_rule = request.pop("completion_rule", "all_requests_completed")
    return EvaluationPlan(
        requests=(PlannedEvaluation(candidate_ids=ids, **request),),
        completion_rule=completion_rule,
    )


@register()
class EvaluateAll(EvaluationPlanner):
    """Request one true evaluation of every candidate."""

    _requires_acquisition_scores: bool = False

    def plan(
        self,
        candidates: Population,
        acquisition: AcquisitionResult | None,
        *,
        limit: int | None = None,
    ) -> EvaluationPlan:
        """Return one request holding the selected rows in candidate order."""
        ids = np.asarray(candidates.get_array("id"), dtype=np.int64)
        if not len(ids):
            return EvaluationPlan()
        if limit is None:
            return EvaluationPlan.of(ids)
        bounded = _non_negative_int("limit", limit)
        if bounded >= len(ids):
            return EvaluationPlan.of(ids)
        if not bounded:
            return EvaluationPlan()
        if acquisition is not None and acquisition.scores is not None:
            scores = _scores(acquisition, len(ids), sanitize_nonfinite=True)
            selected = np.sort(select_top_k(scores, bounded))
            return EvaluationPlan.of(ids[selected])
        return EvaluationPlan.of(ids[:bounded])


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


@register()
class RepeatedEvaluation(EvaluationPlanner):
    """Request every candidate with an explicit replicate count on a driven run."""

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


@register()
class FidelityEvaluation(EvaluationPlanner):
    """Attach an explicit fidelity level to every candidate on a driven run.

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


@register()
class FidelityPromotion(FidelityEvaluation):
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
    if isinstance(value, FidelityEvaluation):
        return "FidelityEvaluation"
    return None


def _fidelity_planner_message(name: str) -> str:
    """Return the refusal message for one unavailable fidelity planner."""
    return (
        f"{name} cannot be used in this beta: a lower fidelity level could be "
        "returned as the answer. A new way to name evaluation functions will "
        "replace it; use a custom EvaluationPlanner instead."
    )


def _find_fidelity_planner(root: object) -> object | None:
    """Return a reachable fidelity planner in ``root``, or ``None``."""
    import types
    from collections.abc import Mapping as _Mapping

    from saealib.component.tree import _instance_dictionary, _slot_values

    leaves = (
        str,
        bytes,
        bytearray,
        int,
        float,
        complex,
        bool,
        range,
        slice,
        type,
        types.ModuleType,
        types.FunctionType,
        types.BuiltinFunctionType,
        np.ndarray,
        np.generic,
    )
    stack: list[object] = [root]
    seen: set[int] = set()
    while stack:
        value = stack.pop()
        if value is None or isinstance(value, leaves):
            continue
        if _fidelity_planner_name(value) is not None:
            return value
        identity = id(value)
        if identity in seen:
            continue
        seen.add(identity)
        if type(value).__module__.startswith("saealib.problem"):
            continue
        if isinstance(value, _Mapping):
            stack.extend(list(value.values()))
            continue
        if isinstance(value, (list, tuple, set, frozenset)):
            stack.extend(value)
            continue
        for klass in type(value).__mro__:
            if klass is object:
                continue
            for attribute in vars(klass).values():
                if _fidelity_planner_name(attribute) is not None:
                    return attribute
        attributes, _ = _instance_dictionary(value)
        if attributes:
            stack.extend(attributes.values())
        stack.extend(_slot_values(value).values())
    return None


def _fidelity_planner_error(value: object) -> ConfigurationError | None:
    """Return the refusal for a reachable fidelity planner, or ``None``."""
    found = _find_fidelity_planner(value)
    if found is None:
        return None
    name = _fidelity_planner_name(found) or type(found).__name__
    return ConfigurationError(
        _fidelity_planner_message(name), code="fidelity_planner_unavailable"
    )


@register()
class RatioEvaluation(EvaluationPlanner):
    """Evaluate the stable prefix selected by a ratio on a driven run."""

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
        limit: int | None = None,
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
        if limit is not None:
            indices = indices[: _non_negative_int("limit", limit)]
        return EvaluationPlan.of(ids[indices])


class _StrategyRatioPlanner(RatioEvaluation):
    """Ratio planner a driven individual-based strategy builds by default."""

    _parameter_replacement_advice: ClassVar[Mapping[str, str]] = {
        "ratio": (
            "the strategy sets this planner's ratio every step; change the "
            "strategy's evaluation_ratio instead"
        )
    }


@register()
class TopKEvaluation(EvaluationPlanner):
    """Evaluate the stable top-k acquisition scores on a driven run."""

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
        limit: int | None = None,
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
        if limit is not None:
            effective = min(effective, _non_negative_int("limit", limit))
        indices = select_top_k(scores, effective)
        if not len(indices):
            return EvaluationPlan()
        return EvaluationPlan.of(ids[indices])


class _StrategyTopKPlanner(TopKEvaluation):
    """Top-k planner a driven pre-selection strategy builds by default."""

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
    "FidelityEvaluation",
    "FidelityPromotion",
    "RatioEvaluation",
    "RepeatedEvaluation",
    "ReplicateSummary",
    "TopKEvaluation",
    "aggregate_replicates",
    "select_ratio",
    "select_top_k",
]
