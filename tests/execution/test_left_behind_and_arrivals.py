"""Left-behind tickets, attempt counts, and arrival pickup in the driven runtime."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.driven_runtimes import scripted_runtime
from _support.evaluation_plans import grouped_plan
from _support.ledger_helpers import CandidateRows, ledger_owner, restore_ledger
from _support.narrowing import event_context
from _support.problems import sphere_problem_bounded_by_five
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_nodes import ScriptedStrategy

from saealib import max_gen
from saealib.callback import InitialEvaluationStartEvent
from saealib.core import Position
from saealib.evaluation_planner import EvaluationPlan
from saealib.evaluator import ORIGIN_KIND_APPENDED_ROWS
from saealib.exceptions import ValidationError
from saealib.execution._step_execution import _StepMemory
from saealib.execution._true_evaluations import _EvaluationLedger
from saealib.execution.commit import _AppendUnevaluatedRows
from saealib.execution.optimizer import (
    Optimizer,
)
from saealib.execution.step_status import (
    StepStatus,
)
from saealib.initializer import Random
from saealib.population.genome import DenseVectorBatch
from saealib.problem import Problem


def _vector_problem(hard_max_fe: int | None = None) -> Problem:
    return Problem(
        func=lambda x: np.array([float(np.sum(np.asarray(x) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        hard_max_fe=hard_max_fe,
    )


def _ledger(evaluator: Any, problem: Problem) -> _EvaluationLedger:
    ledger = _EvaluationLedger(evaluator, problem, namespace="left-behind")
    ledger.register_problem(Position.root(), problem)
    return ledger


def test_left_behind_rows_are_hidden_per_problem_and_its_sources() -> None:
    base = _vector_problem(hard_max_fe=10)
    derived = base.derive(hard_max_fe=8)
    evaluator = ScriptedEvaluator()
    ledger = _ledger(evaluator, derived)

    mark = ledger.ticket_mark
    plan = grouped_plan([1, 2])
    candidates = CandidateRows([1, 2])
    ticket = ledger.issue(
        plan, candidates, owner=ledger_owner(), step=0, problem=derived
    )
    assert ledger.charged_for(derived) == 2
    assert ledger.charged_for(base) == 2
    assert ledger.attempt_charged(derived) == 2
    assert ledger.attempt_charged(base) == 2

    ledger.mark_left_behind(mark)
    assert ticket.left_behind
    assert ledger.charged_for(derived) == 2
    assert ledger.charged_for(base) == 2
    assert ledger.attempt_charged(derived) == 0
    assert ledger.attempt_charged(base) == 0
    assert ledger.attempt_remaining_fe(derived) == 8
    assert ledger.attempt_remaining_fe(base) == 10

    record = ticket.requests[0]
    next_mark = ledger.ticket_mark
    adopted = ledger.issue(
        plan,
        candidates,
        owner=ledger_owner(),
        step=0,
        problem=derived,
        adopt=record,
    )
    assert record.ticket is adopted
    assert not adopted.left_behind
    assert ledger.attempt_charged(derived) == 2
    assert ledger.attempt_charged(base) == 2
    assert ledger.attempt_remaining_fe(derived) == 6

    ledger.mark_left_behind(next_mark)
    assert adopted.left_behind
    assert ledger.attempt_charged(derived) == 0
    assert ledger.attempt_charged(base) == 0


def test_a_second_request_in_one_attempt_is_not_answered_by_the_first_record() -> None:
    evaluator = ScriptedEvaluator()
    problem = _vector_problem()
    ledger = _ledger(evaluator, problem)
    plan = grouped_plan([1, 2])
    candidates = CandidateRows([1, 2])

    first = ledger.issue(
        plan, candidates, owner=ledger_owner(), step=0, problem=problem
    )
    second = ledger.issue(
        plan, candidates, owner=ledger_owner(), step=0, problem=problem
    )

    assert first.requests[0] is not second.requests[0]
    assert first.requests[0].request_id != second.requests[0].request_id
    assert len(evaluator.submitted) == 2
    assert ledger.charged == 4
    with pytest.raises(ValidationError, match="left behind"):
        ledger.issue(
            plan,
            candidates,
            owner=ledger_owner(),
            step=0,
            problem=problem,
            adopt=first.requests[0],
        )
    assert ledger.charged == 4


def test_adoption_takes_left_behind_records_only_earliest_first() -> None:
    evaluator = ScriptedEvaluator()
    runtime = scripted_runtime(ScriptedStrategy(n=2), evaluator, seed=179)
    try:
        trial = runtime.optimization._begin(0, None, None)
        candidates = trial.population.empty_like(capacity=2)
        for _ in range(2):
            candidates.append({})
        from saealib.component.boundary import _assign_ids

        _assign_ids(
            runtime.hooks,
            (runtime.optimization.position, "optimization", "propose"),
            [candidates],
            False,
        )
        ids = np.asarray(candidates.get_array("id")[:2], dtype=np.int64)
        plan = EvaluationPlan.of(ids)
        first = runtime.ledger.issue(
            plan,
            candidates,
            owner=runtime.optimization.position,
            step=0,
            problem=runtime.optimization.problem,
        )
        second = runtime.ledger.issue(
            plan,
            candidates,
            owner=runtime.optimization.position,
            step=0,
            problem=runtime.optimization.problem,
        )
        assert runtime.optimization._adoptable(plan, candidates, 0) == []
        runtime.ledger.mark_left_behind(0)
        records = runtime.optimization._adoptable(plan, candidates, 0)
        assert len(records) == 1
        assert records[0] is first.requests[0]
        assert second.requests[0] is not records[0]
    finally:
        runtime.close()


def test_retry_sees_first_attempt_counts_at_initializer_and_role_event() -> None:
    problem = sphere_problem_bounded_by_five().derive(hard_max_fe=4)
    attempts: list[tuple[int, int, int | None]] = []
    events: list[tuple[int, int, int | None]] = []
    state = {"fail": True}

    class RecordingInitializer(Random):
        def initial_candidates(self, population, archive, *, limit):
            attempts.append((self.progress.step, self.progress.fe, limit))
            return super().initial_candidates(population, archive, limit=limit)

        reads = (
            "progress.fe",
            "progress.step",
            "progress.gen",
            "progress.decision_count",
        )

    class FailingApply(Optimizer):
        def apply_results(self, results, population, archive, pareto_archive):
            population = super().apply_results(
                results, population, archive, pareto_archive
            )
            if state["fail"]:
                state["fail"] = False
                raise RuntimeError("the application failed")
            return population

    root = FailingApply(
        strategy=ScriptedStrategy(n=2),
        initializer=RecordingInitializer(2, 2),
        termination=max_gen(2),
    )
    runtime = _runtime_configured(root, problem, ScriptedEvaluator(), seed=1)
    try:
        runtime.callbacks.register(
            InitialEvaluationStartEvent,
            lambda event: events.append(
                (
                    event_context(event).step,
                    event_context(event).fe,
                    event_context(event).remaining_fe,
                )
            ),
        )
        with pytest.raises(RuntimeError, match="application failed"):
            runtime.step()
        assert runtime.step() is StepStatus.ADVANCED
        assert attempts == [(0, 0, 4), (0, 0, 4)]
        assert events == [(0, 0, 4), (0, 0, 4)]
        assert runtime.optimization.observation.fe == 2
        assert runtime.optimization.observation.remaining_fe == 2
        assert runtime.ledger.charged == 2
    finally:
        runtime.close()
    assert "progress" not in _StepMemory.__dataclass_fields__
    assert "limit" not in _StepMemory.__dataclass_fields__


def test_retry_that_proposes_other_rows_still_sees_the_first_attempt_limit() -> None:
    calls: list[tuple[int, int | None]] = []

    def plan_factory(strategy: Any, offspring: Any) -> EvaluationPlan:
        ids = np.asarray(offspring.get_array("id")[: len(offspring)], dtype=np.int64)
        if len(strategy.proposals) == 0:
            return EvaluationPlan.of(ids)
        return EvaluationPlan.of(ids[:1])

    class RecordingStrategy(ScriptedStrategy):
        def _propose(self, population, limit):
            calls.append((self.progress.fe, limit))
            return super()._propose(population, limit)

        reads = (
            "progress.fe",
            "progress.step",
            "progress.gen",
            "progress.decision_count",
        )

    evaluator = ScriptedEvaluator()
    node = RecordingStrategy(n=2, plan_factory=plan_factory)
    node.fail_apply_on[1] = RuntimeError("the application failed")
    runtime = scripted_runtime(node, evaluator, hard_max_fe=5, seed=31)
    try:
        with pytest.raises(RuntimeError, match="application failed"):
            runtime.step()
        assert runtime.step() is StepStatus.ADVANCED
        assert calls == [(0, 5), (0, 5)]
        assert runtime.ledger.charged == 3
        assert len(evaluator.submitted) == 2
        assert runtime.optimization.observation.fe == 3
    finally:
        runtime.close()


def test_retry_that_fails_again_keeps_the_records_adoptable_and_unpaid() -> None:
    attempts: list[tuple[int, int, int | None]] = []
    state = {"fails": 2}

    class RecordingInitializer(Random):
        def initial_candidates(self, population, archive, *, limit):
            attempts.append((self.progress.step, self.progress.fe, limit))
            return super().initial_candidates(population, archive, limit=limit)

        reads = (
            "progress.fe",
            "progress.step",
            "progress.gen",
            "progress.decision_count",
        )

    class FailingApply(Optimizer):
        def apply_results(self, results, population, archive, pareto_archive):
            population = super().apply_results(
                results, population, archive, pareto_archive
            )
            if state["fails"]:
                state["fails"] -= 1
                raise RuntimeError("the application failed")
            return population

    evaluator = ScriptedEvaluator()
    problem = sphere_problem_bounded_by_five().derive(hard_max_fe=4)
    root = FailingApply(
        strategy=ScriptedStrategy(n=2),
        initializer=RecordingInitializer(2, 2),
        termination=max_gen(2),
    )
    runtime = _runtime_configured(root, problem, evaluator, seed=7)
    try:
        for _ in range(2):
            with pytest.raises(RuntimeError, match="application failed"):
                runtime.step()
            assert runtime.ledger.charged == 2
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.ledger.charged == 2
        assert len(evaluator.submitted) == 1
        assert attempts == [(0, 0, 4), (0, 0, 4), (0, 0, 4)]
        assert runtime.optimization.observation.fe == 2
    finally:
        runtime.close()


def test_commit_point_rows_are_not_left_behind_by_a_trial_rollback() -> None:
    node = ScriptedStrategy(n=2)
    node.fail_apply_on[1] = RuntimeError("the application failed")
    runtime = scripted_runtime(node, hard_max_fe=10, seed=41)
    try:
        runtime.request(
            _AppendUnevaluatedRows(
                DenseVectorBatch(np.array([[1.0, 2.0]], dtype=float)),
                target="archive",
            )
        )
        with pytest.raises(RuntimeError, match="application failed"):
            runtime.step()
        row_tickets = [
            ticket
            for ticket in runtime.ledger._tickets
            if any(
                request.metadata.get("origin_kind") == ORIGIN_KIND_APPENDED_ROWS
                for request in ticket.requests
            )
        ]
        assert row_tickets
        assert not row_tickets[0].left_behind
        assert any(ticket.left_behind for ticket in runtime.ledger._tickets)
        assert runtime.ledger.attempt_charged(runtime.optimization.problem) == 1
        assert runtime.step() is StepStatus.ADVANCED
        assert node.calls[0][1].fe == node.calls[1][1].fe == 1
        assert runtime.ledger.charged == 3
        assert runtime.optimization.observation.fe == 3
    finally:
        runtime.close()


def test_arrivals_are_picked_in_poll_groups_and_replayed_after_rollback() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [
        ("partial", 1),
        ("silent", 0),
        ("partial", 1),
        ("silent", 0),
        ("complete", 0),
    ]
    node = ScriptedStrategy(n=3, completion="partial_allowed")
    node.fail_apply_on[3] = RuntimeError("the node refused")
    runtime = scripted_runtime(node, evaluator, seed=71)
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert [record["arrived"] for record in node.applied] == [
            [True, False, False],
            [False, True, False],
            [False, False, True],
        ]
        assert runtime.optimization._next_arrivals()
        assert runtime.step() is StepStatus.ADVANCED
        assert node.applied[3:6] == node.applied[0:3]
        assert node.applied[5]["final"] is True
        assert len(evaluator.submitted) == 1
        assert not runtime.optimization._next_arrivals()
    finally:
        runtime.close()


def test_exported_state_keeps_left_behind_and_restores_adoption() -> None:
    evaluator = ScriptedEvaluator()
    problem = _vector_problem()
    ledger = _ledger(evaluator, problem)
    plan = grouped_plan([1, 2])
    candidates = CandidateRows([1, 2])
    mark = ledger.ticket_mark
    ledger.issue(plan, candidates, owner=ledger_owner(), step=0, problem=problem)
    ledger.mark_left_behind(mark)
    ledger.poll()
    state = ledger.export_state()
    assert state["version"] == 5
    assert state["tickets"][0]["left_behind"] is True
    assert state["records"][0]["charged_rows"] == 2

    restored = restore_ledger(state, evaluator, problem)
    restored_ticket = restored._tickets[0]
    assert restored_ticket.left_behind
    assert restored.attempt_charged(problem) == 0
    record = restored_ticket.requests[0]
    adopted = restored.issue(
        plan,
        candidates,
        owner=ledger_owner(),
        step=0,
        problem=problem,
        adopt=record,
    )
    assert not adopted.left_behind
    assert restored.attempt_charged(problem) == 2
    assert restored.charged_for(problem) == 2
