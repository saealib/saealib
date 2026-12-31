"""Bundled planners select the rows that fit the remaining hard budget."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pytest
from _support.problems import sphere_problem_bounded_by_five
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_builders import baseline_ga, rbf_surrogate_manager

from saealib import (
    GA,
    AcquisitionResult,
    GenerationBasedStrategy,
    IndividualBasedStrategy,
    LHSInitializer,
    MeanPrediction,
    Optimizer,
    PreSelectionStrategy,
    SerialEvaluator,
    max_fe,
)
from saealib.exceptions import ValidationError
from saealib.execution.driving import StepStatus
from saealib.planning import EvaluateAll, RatioEvaluation, TopKEvaluation
from saealib.population import Population, PopulationAttribute
from saealib.surrogate import SurrogateManager
from saealib.surrogate.prediction import SurrogatePrediction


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
    assert state.fe == 8
    assert state.finish_reason == "hard_max_fe"
    assert [len(request.candidate_ids) for request in evaluator.submitted] == [8]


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
    assert state.fe == 8
    assert state.finish_reason == "hard_max_fe"
    assert [len(request.candidate_ids) for request in evaluator.submitted] == [8]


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
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimizer.observation.finish_reason == "hard_max_fe"
    assert len(evaluator.submitted) == 1


class _ScoreByX(SurrogateManager):
    predicts = {"objective": "objective"}  # noqa: RUF012
    provides_uncertainty = False

    def fit(self, archive, **options):
        del archive, options

    def predict(self, candidates_x, archive, **options):
        del archive, options
        x = np.asarray(candidates_x, dtype=float)
        return SurrogatePrediction.objective(value=-x[:, :1], x=x)


class _ProposalRecordingGA(GA):
    proposed_x: ClassVar[list[list[float]]] = []

    def ask(self, population, archive, *, n_offspring, comparator):
        candidates = super().ask(
            population, archive, n_offspring=n_offspring, comparator=comparator
        )
        values = np.asarray(candidates.get_array("x"), dtype=float)
        type(self).proposed_x.append(values[:, 0].tolist())
        return candidates


class _RecordingSerial(SerialEvaluator):
    def __init__(self) -> None:
        self.inputs: list[list[float]] = []

    def evaluate_batch(self, x, problem):
        values = np.asarray(getattr(x, "array", x), dtype=float)
        self.inputs.append(np.atleast_2d(values)[:, 0].tolist())
        return super().evaluate_batch(x, problem)


def test_evaluate_all_keeps_candidate_order_when_rows_fit_or_are_selected() -> None:
    candidates = Population(
        [
            PopulationAttribute("x", np.float64, (1,)),
            PopulationAttribute("id", np.int64, (), -1),
        ],
        init_capacity=4,
    )
    candidates._extend_internal(
        {"x": np.zeros((4, 1)), "id": np.arange(4, dtype=np.int64)},
        preserve_ids=True,
    )
    scores = AcquisitionResult(scores=np.array([0.5, 2.0, 3.0, 1.0]))
    for limit in (None, 4, 5):
        plan = EvaluateAll().plan(candidates, scores, limit=limit)
        assert plan.requests[0].candidate_ids.tolist() == [0, 1, 2, 3]
    cut = EvaluateAll().plan(candidates, scores, limit=2)
    assert cut.requests[0].candidate_ids.tolist() == [1, 2]


def test_evaluate_all_uses_scores_when_given_and_candidate_order_otherwise() -> None:
    candidates = Population(
        [
            PopulationAttribute("x", np.float64, (1,)),
            PopulationAttribute("id", np.int64, (), -1),
        ],
        init_capacity=4,
    )
    candidates._extend_internal(
        {"x": np.zeros((4, 1)), "id": np.arange(4, dtype=np.int64)},
        preserve_ids=True,
    )
    scores = AcquisitionResult(scores=np.array([0.5, 3.0, 1.0, 2.0]))
    scored = EvaluateAll().plan(candidates, scores, limit=2).requests[0]
    assert scored.candidate_ids.tolist() == [1, 3]
    plain = EvaluateAll().plan(candidates, None, limit=2).requests[0]
    assert plain.candidate_ids.tolist() == [0, 1]
    empty = AcquisitionResult(
        scores=np.array([0.5, np.nan, 1.0, 2.0], dtype=np.float64)
    )
    assert EvaluateAll().plan(candidates, empty, limit=2).requests[
        0
    ].candidate_ids.tolist() == [2, 3]


@pytest.mark.parametrize(
    ("planner", "expected"),
    [
        pytest.param(TopKEvaluation(2), [11, 13], id="top-k"),
        pytest.param(RatioEvaluation(0.5), [11, 13], id="ratio"),
        pytest.param(EvaluateAll(), [10, 11, 12, 13], id="all"),
    ],
)
def test_planners_select_the_best_scoring_rows(
    planner: Any, expected: list[int]
) -> None:
    candidates = Population(
        [
            PopulationAttribute("x", np.float64, (1,)),
            PopulationAttribute("id", np.int64, (), -1),
        ],
        init_capacity=4,
    )
    candidates._extend_internal(
        {"x": np.zeros((4, 1)), "id": np.array([10, 11, 12, 13], dtype=np.int64)},
        preserve_ids=True,
    )
    scores = AcquisitionResult(scores=np.array([0.5, 3.0, 1.0, 2.0]))
    plan = planner.plan(candidates, scores)
    assert plan.requests[0].candidate_ids.tolist() == expected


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
def test_planners_stop_when_their_plan_exceeds_the_budget(
    kind: str, planner: Any, checked_runtime: Any
) -> None:
    problem = sphere_problem_bounded_by_five()
    parts = {
        "algorithm": baseline_ga(problem, cls=_ProposalRecordingGA),
        "surrogate_manager": _ScoreByX(),
        "acquisition": MeanPrediction(),
        "evaluation_planner": planner(),
    }
    strategy = {
        "ib": lambda: IndividualBasedStrategy(0.5, **parts),
        "ps": lambda: PreSelectionStrategy(8, 3, **parts),
        "gb": lambda: GenerationBasedStrategy(1, **parts),
    }[kind]()
    evaluator = _RecordingSerial()
    _ProposalRecordingGA.proposed_x.clear()
    with checked_runtime(
        _optimizer(problem, strategy), seed=7, evaluator=evaluator
    ) as runtime:
        state = runtime.run()
    assert state.fe == 8
    assert state.finish_reason == "hard_max_fe"
    assert [len(values) for values in evaluator.inputs] == [8]
