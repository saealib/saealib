"""A stop test reads the evaluation count the ledger holds at decision time."""

from __future__ import annotations

from typing import Any

from _evaluator_limits import _runtime_configured
from _support.problems import sphere_problem_bounded_by_five as _problem
from _support.strategy_nodes import ScriptedStrategy

from saealib import RandomInitializer, RoleCallEvent, SerialEvaluator, max_fe
from saealib.execution.driving import (
    Optimizer,
    Proposal,
    StepStatus,
)
from saealib.execution.islands import Islands


def test_two_islands_on_one_problem_share_their_stop_count() -> None:
    base = _problem()
    shared = base.derive()
    islands = [
        Optimizer(
            strategy=ScriptedStrategy(n=1),
            initializer=RandomInitializer(2, 2),
            termination=max_fe(6),
            problem=shared,
        )
        for _ in range(2)
    ]
    runtime = _runtime_configured(
        Islands(islands, migration_interval=0),
        base,
        SerialEvaluator(),
        seed=1,
    )
    try:
        while runtime.step() is not StepStatus.FINISHED:
            pass
        assert runtime.ledger.charged_for(shared) <= 6
        assert all(
            island.observation.finish_reason == "termination" for island in islands
        )
    finally:
        runtime.close()


def test_a_shared_problem_stop_condition_sees_a_siblings_charges() -> None:
    base = _problem()
    shared = base.derive()
    seen: list[list[int]] = [[], []]

    def condition(index: int):
        def holds(observation: Any) -> bool:
            seen[index].append(observation.fe)
            return observation.fe >= 6

        return holds

    islands = [
        Optimizer(
            strategy=ScriptedStrategy(n=1),
            initializer=RandomInitializer(2, 2),
            termination=condition(index),
            problem=shared,
        )
        for index in range(2)
    ]
    runtime = _runtime_configured(
        Islands(islands, migration_interval=0),
        base,
        SerialEvaluator(),
        seed=1,
    )
    try:
        while runtime.step() is not StepStatus.FINISHED:
            pass
        assert runtime.ledger.charged_for(shared) <= 6
        assert all(
            island.observation.finish_reason == "termination" for island in islands
        )
        assert max(max(values) for values in seen) >= 6
    finally:
        runtime.close()


class _SiblingHolder(Optimizer):
    """Hold a first child for step 0 and advance a second child at step 1."""

    _required_children = ()

    def __init__(self, first: Optimizer, second: Optimizer) -> None:
        super().__init__(strategy=None, initializer=None, termination=None)
        self.first = first
        self.second = second

    def initialize(
        self,
        population: Any,
        archive: Any,
        pareto_archive: Any,
        *,
        progress: Any,
        limit: Any,
    ) -> Proposal:
        del archive, pareto_archive, progress, limit
        self.first.step_once()
        return Proposal(candidates=population.empty_like())

    def propose(
        self,
        population: Any,
        archive: Any,
        pareto_archive: Any,
        *,
        progress: Any,
        limit: Any,
    ) -> Proposal:
        del archive, pareto_archive, progress, limit
        self.second.step_once()
        return Proposal(candidates=population.empty_like())

    def apply_results(
        self,
        results: Any,
        population: Any,
        archive: Any,
        pareto_archive: Any,
        *,
        progress: Any,
    ) -> None:
        del results, population, archive, pareto_archive, progress


def test_a_stop_decision_is_reused_only_while_observation_and_count_are_unchanged() -> (
    None
):
    calls: list[tuple[int, int]] = []

    def condition(observation: Any) -> bool:
        calls.append((observation.step, observation.fe))
        return False

    base = _problem()
    shared = base.derive()
    first = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(2, 2),
        termination=condition,
        problem=shared,
    )
    second = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(2, 2),
        termination=max_fe(100),
        problem=shared,
    )
    runtime = _runtime_configured(
        _SiblingHolder(first, second),
        base,
        SerialEvaluator(),
        seed=2,
    )
    runtime.callbacks.register(RoleCallEvent, lambda event: None)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        state = runtime._optimizations[first.observation.position]
        observation = first.observation
        assert state._stop_holds() is False
        queued = list(runtime._role_events)
        assert queued
        assert state._stop_holds() is False
        assert runtime._role_events == queued
        assert calls == [(0, first.observation.fe)]
        assert runtime.step() is StepStatus.ADVANCED
        assert first.observation is observation
        assert state._stop_holds() is False
        assert state._stop_holds() is False
        assert len(calls) == 2
        assert calls[0][0] == calls[1][0] == 0
        assert calls[1][1] > calls[0][1]
    finally:
        runtime.close()
