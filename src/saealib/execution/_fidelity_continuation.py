"""Continuing a fidelity promotion plan with a high-fidelity request.

A plan asks for a promotion with ``completion_rule="fidelity_promotion"`` and
one request whose metadata carries ``next_fidelity`` together with the optional
``promotion_count`` or ``promotion_fraction`` of the promoted rows.  Once that
request's final delivered result is available, the plan is continued with one
request at the next fidelity level over the best rows the delivered result carried.

"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

import numpy as np

from saealib.evaluation_planner import EvaluationPlan, PlannedEvaluation
from saealib.evaluator import EvaluationUpdate

_PROMOTION = "fidelity_promotion"


class Continuation(NamedTuple):
    """The high-fidelity request of a promotion plan and its completion marker."""

    request: PlannedEvaluation
    marker: Any


def fidelity_continuation(
    plan: EvaluationPlan,
    updates: Mapping[int, Iterable[EvaluationUpdate]],
    low_request_id: int,
    problem: Any,
) -> Continuation | None:
    """Return the high-fidelity request of a promotion plan.

    Parameters
    ----------
    plan : EvaluationPlan
        Plan the trial issued; it must hold the promotion rule and one request.
    updates : mapping of int to iterable of EvaluationUpdate
        Updates the plan's delivered results carried, keyed by their request ID.
    low_request_id : int
        Request ID the evaluation record gave the plan's low-fidelity request.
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
    metadata: dict[str, Any] = dict(low.metadata)
    next_fidelity = metadata.get("next_fidelity")
    if next_fidelity is None:
        return None
    low_update = None
    for update in updates.get(low_request_id, ()):
        if update.result is not None:
            low_update = update
    if low_update is None or low_update.result is None:
        return None
    count = metadata.get("promotion_count")
    if count is None:
        fraction = float(metadata.get("promotion_fraction", 0.5))
        count = max(1, int(np.ceil(len(low_update.candidate_ids) * fraction)))
    count = min(int(count), len(low_update.candidate_ids))
    if count < 1:
        return None
    direction = np.asarray(problem.direction, dtype=np.float64)
    order = np.argsort(
        -direction[0] * np.asarray(low_update.result.f[:, 0], dtype=np.float64),
        kind="stable",
    )[:count]
    selected_ids = np.asarray(low_update.candidate_ids[order], dtype=np.int64)
    request = PlannedEvaluation(
        candidate_ids=selected_ids,
        fidelity=int(next_fidelity),
        metadata={**metadata, "promotion_of": int(low_request_id)},
    )
    return Continuation(request, {"kind": "fidelity_promotion_complete"})
