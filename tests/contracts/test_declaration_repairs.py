from __future__ import annotations

from saealib.evaluation_planner import (
    EvaluateAll,
    EvaluationPlanner,
    Fidelity,
    FidelityPromotion,
    Ratio,
    Repeated,
    TopK,
)


def test_concrete_planners_inherit_the_request_planner_base() -> None:
    for planner in (
        EvaluateAll(),
        TopK(1),
        Ratio(0.5),
        Repeated(2),
        Fidelity(1),
        FidelityPromotion(0, 1),
    ):
        assert isinstance(planner, EvaluationPlanner)
