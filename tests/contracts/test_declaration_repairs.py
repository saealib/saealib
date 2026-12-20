from __future__ import annotations

from saealib.policies.evaluation import (
    EvaluateAll,
    EvaluationPlanner,
    FidelityEvaluation,
    FidelityPromotion,
    RatioEvaluation,
    RepeatedEvaluation,
    TopKEvaluation,
)
from saealib.policies.feedback import ComparatorWorstFallback, MixedFeedback


def test_concrete_planners_inherit_the_request_planner_contract() -> None:
    assert "contract" not in vars(EvaluateAll)
    assert "contract" not in vars(TopKEvaluation)
    assert "contract" not in vars(RatioEvaluation)
    assert "contract" not in vars(RepeatedEvaluation)
    assert "contract" not in vars(FidelityEvaluation)
    assert "contract" not in vars(FidelityPromotion)
    assert isinstance(EvaluateAll(), EvaluationPlanner)


def test_comparator_worst_fallback_declares_no_write() -> None:
    builder = ComparatorWorstFallback(MixedFeedback())
    assert set(builder.contract().state.writes) == set()
