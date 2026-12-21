from __future__ import annotations

from saealib.planning import (
    EvaluateAll,
    RatioEvaluation,
)


def test_evaluation_planner_defaults_are_constructible() -> None:
    assert isinstance(EvaluateAll(), EvaluateAll)
    assert RatioEvaluation(0.5).ratio == 0.5
