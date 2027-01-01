"""A driven request carries its fidelity only in the dedicated field."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
from _support.problems import branch_sphere_problem
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_nodes import ScriptedStrategy

from saealib import max_gen
from saealib.evaluation_planner import EvaluationPlan as LedgerEvaluationPlan
from saealib.evaluation_planner import PlannedEvaluation
from saealib.exceptions import ValidationError
from saealib.execution._step_execution import _Runtime
from saealib.execution.optimizer import (
    Optimizer,
)
from saealib.execution.step_status import (
    StepStatus,
)
from saealib.initializer import Random


def test_a_planned_evaluation_refuses_fidelity_in_metadata() -> None:
    ids = np.array([1, 2], dtype=np.int64)
    with pytest.raises(ValidationError, match="dedicated fidelity field"):
        PlannedEvaluation(candidate_ids=ids, metadata={"fidelity": 0})
    with pytest.raises(ValidationError, match="dedicated fidelity field"):
        LedgerEvaluationPlan.of(ids, metadata={"fidelity": 0})


def test_a_planner_request_with_fidelity_in_metadata_is_refused_before_booking() -> (
    None
):
    def plan_factory(strategy: Any, offspring: Any) -> Any:
        del strategy
        ids = np.asarray(offspring.get_array("id")[: len(offspring)], dtype=np.int64)
        plan = LedgerEvaluationPlan.of(ids)
        cast(Any, plan.requests[0].metadata)["fidelity"] = 0
        return plan

    root = Optimizer(
        strategy=ScriptedStrategy(n=1, plan_factory=plan_factory),
        initializer=Random(2, 2),
        termination=max_gen(3),
    )
    evaluator = ScriptedEvaluator()
    runtime = _Runtime(root, branch_sphere_problem(2), evaluator, seed=1)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        charged = runtime.ledger.charged
        submitted = len(evaluator.submitted)
        with pytest.raises(ValidationError, match="dedicated fidelity field"):
            runtime.step()
        assert runtime.ledger.charged == charged
        assert len(evaluator.submitted) == submitted
    finally:
        runtime.close()
