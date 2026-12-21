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


def test_concrete_planners_inherit_the_request_planner_base() -> None:
    for planner in (
        EvaluateAll(),
        TopKEvaluation(1),
        RatioEvaluation(0.5),
        RepeatedEvaluation(2),
        FidelityEvaluation(1),
        FidelityPromotion(0, 1),
    ):
        assert isinstance(planner, EvaluationPlanner)
