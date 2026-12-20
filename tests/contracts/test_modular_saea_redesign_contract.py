from types import SimpleNamespace

import numpy as np
import pytest

from saealib import (
    EvaluateAll,
    EvaluationPlan,
    FidelityPromotion,
    RepeatedEvaluation,
    TopKEvaluation,
)
from saealib.exceptions import ValidationError


class _Candidates:
    def get_array(self, name):
        assert name == "id"
        return np.arange(3, dtype=np.int64)


def test_builtin_planners_return_plans_and_repeated_requests():
    candidates = _Candidates()
    all_plan = EvaluateAll().plan(candidates, None)
    assert isinstance(all_plan, EvaluationPlan)
    assert len(all_plan.requests) == 1
    top_plan = TopKEvaluation(2).plan(
        candidates, SimpleNamespace(scores=np.array([1.0, 3.0, 2.0]))
    )
    assert len(top_plan.requests[0].candidate_ids) == 2
    repeated = RepeatedEvaluation(3).plan(candidates, None)
    assert isinstance(repeated, EvaluationPlan)
    assert len(repeated.requests) == 1
    assert repeated.requests[0].replicates == 3
    assert all(np.array_equal(r.candidate_ids, [0, 1, 2]) for r in repeated.requests)


def test_evaluation_policy_is_removed():
    with pytest.raises(ImportError):
        exec("from saealib import EvaluationPolicy", {})


def test_evaluation_plan_rejects_overlapping_candidates():
    request = EvaluationPlan.of(np.array([0])).requests[0]
    with pytest.raises(ValidationError, match="more than one request"):
        EvaluationPlan(requests=(request, request))


def test_fidelity_promotion_plan_declares_standard_continuation():
    planner = FidelityPromotion(fidelity=0, next_fidelity=1)
    plan = planner.plan(_Candidates(), None)

    assert len(plan.requests) == 1
    assert plan.completion_rule == "fidelity_promotion"
    assert plan.requests[0].metadata["next_fidelity"] == 1
