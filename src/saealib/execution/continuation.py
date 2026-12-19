"""Continuing a fidelity promotion plan with a high-fidelity request.

A plan asks for a promotion with ``completion_rule="fidelity_promotion"`` and
one request whose metadata carries ``next_fidelity`` together with the optional
``promotion_count`` or ``promotion_fraction`` of the promoted rows.  Once that
request's final arrival has been delivered, the plan is continued with one
request at the next fidelity level over the best rows the arrival carried.

The selection of the rows, their order, and their count come from the same
function the scheduler uses for a promotion plan, so a continued plan asks for
the same high-fidelity work on both execution paths.  The module is internal to
the runtime.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple, cast

import numpy as np

from saealib.execution.evaluator import EvaluationUpdate
from saealib.execution.ledger import EvaluationPlan, PlannedEvaluation
from saealib.execution.transition_evaluation import rows_for
from saealib.policies.evaluation import _continue_fidelity_plan

_PROMOTION = "fidelity_promotion"


class Continuation(NamedTuple):
    """The high-fidelity request of a promotion plan and its completion marker."""

    request: PlannedEvaluation
    marker: Any


def fidelity_continuation(
    plan: EvaluationPlan,
    candidates: Any,
    updates: Mapping[int, Iterable[EvaluationUpdate]],
    low_request_id: int,
    problem: Any,
) -> Continuation | None:
    """Return the high-fidelity request of a promotion plan.

    Parameters
    ----------
    plan : EvaluationPlan
        Plan the trial issued; it must hold the promotion rule and one request.
    candidates : Population
        Candidates of the plan, holding the rows the request evaluates.
    updates : mapping of int to iterable of EvaluationUpdate
        Updates the plan's arrivals carried, keyed by their request ID.
    low_request_id : int
        Request ID the ledger gave the plan's low-fidelity request.
    problem : Problem
        Problem whose objective direction selects the promoted rows.

    Returns
    -------
    Continuation or None
        The high-fidelity request with the completion marker the policy
        produced, or ``None`` when the plan asks for no continuation or the
        low-fidelity request returned no usable value.
    """
    if plan.completion_rule != _PROMOTION or len(plan.requests) != 1:
        return None
    low = plan.requests[0]
    metadata = dict(low.metadata)
    next_fidelity = metadata.get("next_fidelity")
    if next_fidelity is None:
        return None
    marker = {
        "kind": _PROMOTION,
        "next_fidelity": next_fidelity,
        "promotion_count": metadata.get("promotion_count"),
        "promotion_fraction": metadata.get("promotion_fraction", 0.5),
    }
    candidate_ids = np.asarray(low.candidate_ids, dtype=np.int64)
    request = _RequestView(
        int(low_request_id),
        candidate_ids,
        candidates.genomes.take(rows_for(candidates, candidate_ids)),
        metadata,
    )
    continued = _continue_fidelity_plan(
        cast("Any", _PlanView((request,), marker)),
        updates,
        cast("Any", _PromotionContext(problem)),
    )
    if continued is None:
        return None
    high = continued.requests[1]
    metadata = dict(high.metadata)
    fidelity = metadata.pop("fidelity", None)
    request = PlannedEvaluation(
        candidate_ids=np.asarray(high.candidate_ids, dtype=np.int64),
        replicates=1,
        fidelity=fidelity,
        metadata=metadata,
    )
    return Continuation(request, continued.continuation)


class _RequestView:
    """The request fields the promotion selection reads."""

    __slots__ = ("candidate_ids", "metadata", "outputs", "payload", "request_id")

    def __init__(
        self,
        request_id: int,
        candidate_ids: np.ndarray,
        payload: Any,
        metadata: Mapping[str, Any],
    ) -> None:
        self.request_id = np.int64(request_id)
        self.candidate_ids = candidate_ids
        self.payload = payload
        self.outputs = ("f", "g", "cv")
        self.metadata = metadata


class _PlanView:
    """The plan fields the promotion selection reads."""

    __slots__ = ("artifacts", "completion_rule", "continuation", "requests")

    def __init__(
        self, requests: tuple[_RequestView, ...], continuation: Mapping[str, Any]
    ) -> None:
        self.requests = requests
        self.continuation = continuation
        self.completion_rule = _PROMOTION
        self.artifacts = {}


class _PromotionContext:
    """The run values the promotion selection reads."""

    __slots__ = ("problem", "request_id_allocator")

    def __init__(self, problem: Any) -> None:
        self.problem = problem
        self.request_id_allocator = _DiscardedRequestIDs()


class _DiscardedRequestIDs:
    """Allocate placeholder request IDs; the ledger issues the real one."""

    def allocate(self, count: int) -> np.ndarray:
        """Return ``count`` placeholder request IDs."""
        return np.zeros(count, dtype=np.int64)
