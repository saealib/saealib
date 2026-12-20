from __future__ import annotations

from saealib.pipeline import Pipeline
from saealib.policies import EvaluateAll, RatioEvaluation
from saealib.stages import EvaluationPlanStage


def test_stage_local_component_does_not_replace_a_shared_binding() -> None:
    from saealib.strategies._declaration import resolve_declaration

    local = EvaluateAll()
    shared = RatioEvaluation(0.5)
    resolved = resolve_declaration(
        Pipeline([EvaluationPlanStage(local)]),
        {"evaluation_planner": shared},
    )

    assert isinstance(resolved, Pipeline)
    assert isinstance(resolved.steps[0], EvaluationPlanStage)
    assert resolved.steps[0]._planner is local
    assert shared is not local
