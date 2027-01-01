"""Configurations with the unavailable fidelity planners are refused."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.component_fixtures import FixedRows
from _support.driven_runtimes import ScriptedOptimizer
from _support.evaluation_plans import (
    ContractPlanner,
    FidelityPlanPlanner,
    PromotionHolder,
)
from _support.problems import (
    optional_constraint_sphere_problem,
    sphere_problem_bounded_by_five,
)
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_builders import baseline_ga
from _support.strategy_nodes import ScriptedStrategy

from saealib import (
    Optimizer,
    load_preset,
    max_gen,
    minimize,
)
from saealib.core import Position
from saealib.evaluation_planner import (
    EvaluationPlan,
    EvaluationPlanner,
    Fidelity,
    FidelityPromotion,
)
from saealib.evaluation_planner import Fidelity as PlanningFidelityEvaluation
from saealib.evaluation_planner import FidelityPromotion as PlanningFidelityPromotion
from saealib.exceptions import (
    ConfigurationError,
    ReplacementRejectedError,
    ValidationError,
)
from saealib.execution._ledger import EvaluationPlan as LedgerEvaluationPlan
from saealib.execution._ledger import PlannedEvaluation
from saealib.execution.commit import ReplaceComponent
from saealib.execution.step_status import StepStatus
from saealib.registry import build, to_spec
from saealib.strategy import Direct

_MESSAGE_PARTS = (
    "lower fidelity level could be returned as the answer",
    "new way to name evaluation functions will replace",
)


class _ClassLevelHolder(EvaluationPlanner):
    """Hold a planner on the class rather than in the instance dictionary."""

    planner = FidelityPromotion(0, 1)

    def plan(self, candidates: Any, acquisition: Any) -> EvaluationPlan:
        del candidates, acquisition
        return EvaluationPlan()


class _NestedPlanner(EvaluationPlanner):
    """Store another planner in an attribute outside the component tree."""

    def __init__(self, planner: EvaluationPlanner) -> None:
        self.planner = planner

    def plan(self, candidates: Any, acquisition: Any) -> EvaluationPlan:
        return self.planner.plan(candidates, acquisition)


def _optimizer(planner: Any) -> Optimizer:
    problem = optional_constraint_sphere_problem()
    return Optimizer(
        problem,
        strategy=Direct(
            2,
            algorithm=baseline_ga(problem),
            evaluation_planner=planner,
        ),
        initializer=FixedRows([[0.2, 0.2], [0.8, 0.8]]),
        termination=max_gen(1),
    )


def _direct_refusal(planner: Any) -> ConfigurationError:
    optimizer = _optimizer(planner)
    diagnostics = optimizer.validate()
    assert len(diagnostics) == 1
    assert "fidelity_planner_unavailable" in diagnostics[0]
    with pytest.raises(ConfigurationError) as raised:
        optimizer.create_runtime(evaluator=ScriptedEvaluator())
    return raised.value


def test_fidelity_planners_remain_exported_in_both_namespaces() -> None:
    assert Fidelity is PlanningFidelityEvaluation
    assert FidelityPromotion is PlanningFidelityPromotion


@pytest.mark.parametrize(
    "planner",
    (
        Fidelity(),
        Fidelity(2),
        Fidelity(fidelity=2),
        FidelityPromotion(0, 1, promotion_count=1),
        FidelityPromotion(fidelity=0, next_fidelity=1, promotion_count=1),
        FidelityPromotion(next_fidelity=1),
    ),
    ids=[
        "evaluation-default",
        "evaluation-positional",
        "evaluation-keyword",
        "promotion-positional",
        "promotion-keyword",
        "promotion-next-keyword",
    ],
)
def test_fidelity_planner_configurations_are_refused_before_a_run(
    planner: Any,
) -> None:
    refusal = _direct_refusal(planner)
    assert refusal.code == "fidelity_planner_unavailable"
    for part in (type(planner).__name__, *_MESSAGE_PARTS):
        assert part in str(refusal)
    assert refusal.diagnostics[0].path is not None
    assert str(refusal.diagnostics[0].path) == "strategy.evaluation_planner"


@pytest.mark.parametrize(
    ("planner", "path"),
    (
        (
            PromotionHolder(FidelityPromotion(0, 1)),
            "strategy.evaluation_planner.planner",
        ),
        (_NestedPlanner(Fidelity(0)), "strategy.evaluation_planner.planner"),
        (_ClassLevelHolder(), "strategy.evaluation_planner.planner"),
    ),
    ids=["attribute-holder", "nested-attribute", "class-attribute"],
)
def test_nested_fidelity_planners_are_refused_with_their_position(
    planner: Any, path: str
) -> None:
    refusal = _direct_refusal(planner)
    assert refusal.code == "fidelity_planner_unavailable"
    assert str(refusal.diagnostics[0].path) == path


@pytest.mark.parametrize(
    ("planner_spec", "name"),
    (
        (
            {"type": "evaluation_planner.Fidelity", "params": {"fidelity": 2}},
            "Fidelity",
        ),
        ({"type": "evaluation_planner.Fidelity", "params": [2]}, "Fidelity"),
        (
            {
                "type": "evaluation_planner.FidelityPromotion",
                "params": {
                    "fidelity": 0,
                    "next_fidelity": 1,
                    "promotion_count": 1,
                },
            },
            "FidelityPromotion",
        ),
        (
            {"type": "evaluation_planner.FidelityPromotion", "params": [0, 1]},
            "FidelityPromotion",
        ),
    ),
    ids=[
        "evaluation-keyword-preset",
        "evaluation-positional-preset",
        "promotion-keyword-preset",
        "promotion-positional-preset",
    ],
)
def test_old_presets_with_fidelity_planners_give_the_same_error(
    planner_spec: dict[str, Any], name: str
) -> None:
    preset = {
        "schema_version": 2,
        "strategy": {
            "type": "strategy.Direct",
            "params": {
                "n_offspring": 2,
                "algorithm": to_spec(baseline_ga(optional_constraint_sphere_problem())),
                "evaluation_planner": planner_spec,
            },
        },
        "termination": {"type": "termination.max_gen", "params": {"value": 1}},
    }
    planner = (
        Fidelity(2)
        if name == "Fidelity"
        else FidelityPromotion(0, 1, promotion_count=1)
    )
    direct = _direct_refusal(planner)
    with pytest.raises(ConfigurationError) as raised:
        load_preset(preset)
    assert raised.value.code == direct.code
    assert str(raised.value) == str(direct)
    with pytest.raises(ConfigurationError) as minimized:
        minimize(
            lambda x: float(x[0] ** 2),
            dim=1,
            lb=[0.0],
            ub=[1.0],
            preset=preset,
            verbose=False,
        )
    assert minimized.value.code == direct.code
    assert str(minimized.value) == str(direct)


def test_flat_preset_with_fidelity_planner_is_refused() -> None:
    preset = {
        "schema_version": 1,
        "strategy": {
            "type": "strategy.Direct",
            "params": {"n_offspring": 2},
        },
        "evaluation_planner": {
            "type": "evaluation_planner.Fidelity",
            "params": {"fidelity": 2},
        },
        "termination": {"type": "termination.max_gen", "params": {"value": 1}},
    }
    with pytest.raises(
        ConfigurationError, match="Fidelity cannot be used in this beta"
    ) as raised:
        load_preset(preset)
    assert raised.value.code == "fidelity_planner_unavailable"


def test_optimizer_form_preset_with_fidelity_planner_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preset = {
        "schema_version": 2,
        "optimizer": {
            "type": "execution.optimizer.Optimizer",
            "params": {
                "strategy": {
                    "type": "strategy.Direct",
                    "params": {
                        "n_offspring": 2,
                        "evaluation_planner": {
                            "type": "evaluation_planner.FidelityPromotion",
                            "params": {"fidelity": 0, "next_fidelity": 1},
                        },
                    },
                },
                "termination": {"type": "termination.max_gen", "params": {"value": 1}},
            },
        },
    }
    with pytest.raises(
        ConfigurationError, match="FidelityPromotion cannot be used in this beta"
    ) as loaded:
        load_preset(preset)
    assert loaded.value.code == "fidelity_planner_unavailable"

    def fail_runtime_creation(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a refused optimizer-form preset created a runtime")

    monkeypatch.setattr(Optimizer, "create_runtime", fail_runtime_creation)
    with pytest.raises(
        ConfigurationError, match="FidelityPromotion cannot be used in this beta"
    ) as minimized:
        minimize(
            lambda x: float(x[0] ** 2),
            dim=1,
            lb=[0.0],
            ub=[1.0],
            preset=preset,
            verbose=False,
        )
    assert minimized.value.code == "fidelity_planner_unavailable"
    assert str(minimized.value) == str(loaded.value)


def test_from_problem_file_with_optimizer_form_fidelity_preset_is_refused(
    tmp_path: Any,
) -> None:
    problem_file = tmp_path / "problem.py"
    problem_file.write_text(
        "from saealib import Problem\n"
        "problem = Problem(lambda x: float(x[0]), dim=1, n_obj=1, "
        "direction=[-1.0], lb=[0.0], ub=[1.0])\n",
        encoding="utf-8",
    )
    preset = {
        "schema_version": 2,
        "optimizer": {
            "type": "execution.optimizer.Optimizer",
            "params": {
                "strategy": {
                    "type": "strategy.Direct",
                    "params": {
                        "n_offspring": 2,
                        "evaluation_planner": {
                            "type": "evaluation_planner.Fidelity",
                            "params": {"fidelity": 2},
                        },
                    },
                },
                "termination": {"type": "termination.max_gen", "params": {"value": 1}},
            },
        },
    }
    with pytest.raises(
        ConfigurationError, match="Fidelity cannot be used in this beta"
    ) as raised:
        Optimizer.from_problem_file(problem_file, preset=preset)
    assert raised.value.code == "fidelity_planner_unavailable"


def test_fidelity_planner_serialization_keeps_keyword_params() -> None:
    planner = FidelityPromotion(0, 1, promotion_count=2)
    spec = to_spec(planner)
    assert spec == {
        "type": "evaluation_planner.FidelityPromotion",
        "params": {
            "fidelity": 0,
            "next_fidelity": 1,
            "promotion_count": 2,
            "promotion_fraction": 0.5,
        },
    }
    rebuilt = build(spec)
    assert (rebuilt.fidelity, rebuilt.next_fidelity, rebuilt.promotion_count) == (
        0,
        1,
        2,
    )


def test_commit_point_refuses_replacing_the_planner_with_a_fidelity_planner(
    checked_runtime: Any,
) -> None:
    problem = optional_constraint_sphere_problem()
    optimizer = Optimizer(
        problem,
        strategy=Direct(
            2,
            algorithm=baseline_ga(problem),
            evaluation_planner=FidelityPlanPlanner(0),
        ),
        initializer=FixedRows([[0.2, 0.2], [0.8, 0.8]]),
        termination=max_gen(2),
    )
    with checked_runtime(
        optimizer,
        seed=7,
        evaluator=ScriptedEvaluator(),
        on_rejection="stop",
    ) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        original = runtime.optimizer.strategy.evaluation_planner
        runtime.request(
            ReplaceComponent(
                Position.parse("strategy.evaluation_planner"),
                FidelityPromotion(0, 1),
            )
        )
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is True
        assert raised.value.diagnostics[0].code == "fidelity_planner_unavailable"
        assert runtime.optimizer.strategy.evaluation_planner is original


@pytest.mark.parametrize(
    "build",
    (
        lambda ids: LedgerEvaluationPlan(
            requests=(PlannedEvaluation(candidate_ids=ids, fidelity=2),)
        ),
        lambda ids: LedgerEvaluationPlan(
            requests=(
                PlannedEvaluation(
                    candidate_ids=ids,
                    fidelity=0,
                    metadata={"next_fidelity": 1, "promotion_count": 1},
                ),
            ),
            completion_rule="fidelity_promotion",
        ),
    ),
    ids=("fidelity-request", "promotion-request"),
)
def test_a_planned_request_with_fidelity_is_refused_before_evaluation(
    build: Any, checked_runtime: Any
) -> None:
    evaluator = ScriptedEvaluator()
    optimizer = _optimizer(ContractPlanner(build))
    with checked_runtime(optimizer, seed=7, evaluator=evaluator) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        charged = runtime._runtime.ledger.charged
        submitted = len(evaluator.submitted)
        with pytest.raises(ValidationError, match="fidelity"):
            runtime.step()
        assert runtime._runtime.ledger.charged == charged == 2
        assert len(evaluator.submitted) == submitted == 1
        assert runtime.optimizer.observation.step == 0


def test_a_later_planned_request_with_fidelity_is_refused_before_evaluation(
    checked_runtime: Any,
) -> None:
    evaluator = ScriptedEvaluator()

    def build(ids: np.ndarray) -> LedgerEvaluationPlan:
        return LedgerEvaluationPlan(
            requests=(
                PlannedEvaluation(candidate_ids=ids[:1]),
                PlannedEvaluation(candidate_ids=ids[1:], fidelity=2),
            )
        )

    optimizer = _optimizer(ContractPlanner(build))
    with checked_runtime(optimizer, seed=7, evaluator=evaluator) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        charged = runtime._runtime.ledger.charged
        submitted = len(evaluator.submitted)
        with pytest.raises(ValidationError, match="fidelity"):
            runtime.step()
        assert runtime._runtime.ledger.charged == charged == 2
        assert len(evaluator.submitted) == submitted == 1
        assert runtime.optimizer.observation.step == 0


def test_a_continuation_request_with_fidelity_is_refused_before_evaluation(
    checked_runtime: Any,
) -> None:
    evaluator = ScriptedEvaluator()

    def plan_factory(strategy: Any, offspring: Any) -> LedgerEvaluationPlan:
        ids = np.asarray(offspring.get_array("id")[: len(offspring)], dtype=np.int64)
        if strategy.progress.step == 0:
            return LedgerEvaluationPlan.of(ids)
        return LedgerEvaluationPlan(
            requests=(
                PlannedEvaluation(
                    candidate_ids=ids,
                    metadata={"next_fidelity": 1, "promotion_count": 1},
                ),
            ),
            completion_rule="fidelity_promotion",
        )

    optimizer = ScriptedOptimizer(
        sphere_problem_bounded_by_five(),
        strategy=ScriptedStrategy(n=2, plan_factory=plan_factory),
        initializer=FixedRows([[0.0, 0.0]]),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=11, evaluator=evaluator) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match="fidelity"):
            runtime.step()
        assert runtime._runtime.ledger.charged == 4
        assert len(evaluator.submitted) == 2
        assert all(
            "fidelity" not in request.metadata for request in evaluator.submitted
        )
        assert runtime.optimizer.observation.step == 0
