"""Bundled planners select the rows that fit the remaining hard budget."""

from __future__ import annotations

from typing import Any

import pytest
from _support.problems import sphere_problem_bounded_by_five
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_builders import baseline_ga, rbf_surrogate_manager

from saealib import (
    GenerationBasedStrategy,
    IndividualBasedStrategy,
    LHSInitializer,
    MeanPrediction,
    Optimizer,
    PreSelectionStrategy,
    max_fe,
)
from saealib.exceptions import ValidationError
from saealib.execution.driving import StepStatus
from saealib.planning import EvaluateAll, RatioEvaluation, TopKEvaluation


@pytest.mark.parametrize(
    "kind", ["ib", "ps", "gb"], ids=["individual", "pre-selection", "generation"]
)
@pytest.mark.parametrize(
    "planner",
    [
        pytest.param(lambda: TopKEvaluation(3), id="top-k"),
        pytest.param(lambda: RatioEvaluation(0.5), id="ratio"),
        pytest.param(EvaluateAll, id="all"),
    ],
)
def test_remaining_budget_limits_every_bundled_planner(
    kind: str, planner: Any, checked_runtime: Any
) -> None:
    problem = sphere_problem_bounded_by_five()
    algorithm = baseline_ga(problem)
    parts = {
        "algorithm": algorithm,
        "surrogate_manager": rbf_surrogate_manager(),
        "acquisition": MeanPrediction(),
        "evaluation_planner": planner(),
    }
    strategy = {
        "ib": lambda: IndividualBasedStrategy(0.5, **parts),
        "ps": lambda: PreSelectionStrategy(8, 3, **parts),
        "gb": lambda: GenerationBasedStrategy(1, **parts),
    }[kind]()
    evaluator = ScriptedEvaluator()
    with checked_runtime(
        _optimizer(problem, strategy), seed=7, evaluator=evaluator
    ) as runtime:
        state = runtime.run()
    assert state.fe == 9
    assert state.finish_reason == "hard_max_fe"
    assert [len(request.candidate_ids) for request in evaluator.submitted] == [8, 1]


@pytest.mark.parametrize(
    "planner",
    [lambda: TopKEvaluation(3), lambda: RatioEvaluation(0.5), EvaluateAll],
)
def test_generation_strategy_caps_k_when_budget_reduces_candidates(
    planner: Any, checked_runtime: Any
) -> None:
    problem = sphere_problem_bounded_by_five()
    strategy = GenerationBasedStrategy(
        1,
        algorithm=baseline_ga(problem),
        surrogate_manager=rbf_surrogate_manager(),
        acquisition=MeanPrediction(),
        evaluation_planner=planner(),
    )
    evaluator = ScriptedEvaluator()
    with checked_runtime(
        _optimizer(problem, strategy), seed=7, evaluator=evaluator
    ) as runtime:
        state = runtime.run()
    assert state.fe == 9
    assert state.finish_reason == "hard_max_fe"
    assert [len(request.candidate_ids) for request in evaluator.submitted] == [8, 1]


def test_k_larger_than_candidates_with_an_unused_budget_is_still_refused(
    checked_runtime: Any,
) -> None:
    problem = sphere_problem_bounded_by_five()
    strategy = PreSelectionStrategy(
        2,
        2,
        algorithm=baseline_ga(problem),
        surrogate_manager=rbf_surrogate_manager(),
        acquisition=MeanPrediction(),
        evaluation_planner=TopKEvaluation(5),
    )
    optimizer = Optimizer(
        problem.derive(hard_max_fe=100),
        strategy=strategy,
        initializer=LHSInitializer(4, 4),
        termination=max_fe(100),
    )
    with checked_runtime(optimizer, seed=7, evaluator=ScriptedEvaluator()) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match="within the score vector"):
            runtime.step()


def _optimizer(problem: Any, strategy: Any) -> Any:
    return Optimizer(
        problem.derive(hard_max_fe=9),
        strategy=strategy,
        initializer=LHSInitializer(8, 8),
        termination=max_fe(100),
    )


class _OverridingTopK(TopKEvaluation):
    def plan(self, candidates, acquisition, *, k=None, limit=None):
        del limit
        return super().plan(candidates, acquisition, k=k)


def test_a_subclass_that_overrides_plan_is_still_refused_over_budget(
    checked_runtime: Any,
) -> None:
    problem = sphere_problem_bounded_by_five()
    strategy = PreSelectionStrategy(
        8,
        3,
        algorithm=baseline_ga(problem),
        surrogate_manager=rbf_surrogate_manager(),
        acquisition=MeanPrediction(),
        evaluation_planner=_OverridingTopK(3),
    )
    evaluator = ScriptedEvaluator()
    with checked_runtime(
        _optimizer(problem, strategy), seed=7, evaluator=evaluator
    ) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(Exception, match="may evaluate 1"):
            runtime.step()
    assert len(evaluator.submitted) == 1
