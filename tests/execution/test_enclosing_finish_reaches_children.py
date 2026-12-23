"""An enclosing finish reaches unfinished descendant optimizations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.strategy_nodes import ScriptedStrategy

from saealib import RandomInitializer, SerialEvaluator, max_gen
from saealib.component.position import Position
from saealib.execution.driving import (
    Optimizer,
    Proposal,
    StepStatus,
)
from saealib.execution.islands import Islands
from saealib.problem import Problem


def _problem(*, hard_max_fe: int | None = None) -> Problem:
    return Problem(
        func=lambda x: np.array([float(np.sum(np.asarray(x) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        hard_max_fe=hard_max_fe,
    )


def _drive(runtime: Any, cap: int = 50) -> StepStatus:
    status = StepStatus.ADVANCED
    for _ in range(cap):
        status = runtime.step()
        if status is StepStatus.FINISHED:
            return status
    raise AssertionError("the run did not finish")


@pytest.mark.parametrize("reason", ["hard_max_fe", "termination"])
def test_a_root_finish_marks_unfinished_islands_enclosing_finished(
    reason: str,
) -> None:
    base = _problem(hard_max_fe=8 if reason == "hard_max_fe" else None)
    islands = [
        Optimizer(
            strategy=ScriptedStrategy(n=1),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(5 if reason == "hard_max_fe" else 100),
            problem=base.derive(),
        ),
        Optimizer(
            strategy=ScriptedStrategy(n=1),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(100),
            problem=base.derive(),
        ),
    ]
    root = Islands(islands, migration_interval=0)
    if reason == "termination":
        root.termination = max_gen(1)
    runtime = _runtime_configured(root, base, SerialEvaluator(), seed=1)
    try:
        _drive(runtime)
        assert runtime.optimization.finish_reason == reason
        assert [island.observation.finish_reason for island in islands] == [
            "enclosing_finished",
            "enclosing_finished",
        ]
    finally:
        runtime.close()


def test_a_nested_islands_finish_reaches_every_descendant() -> None:
    base = _problem()
    leaf = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(5),
        problem=base.derive(),
    )
    inner = Islands([leaf], migration_interval=0)
    root = Islands([inner], migration_interval=0)
    root.termination = max_gen(1)
    runtime = _runtime_configured(root, base, SerialEvaluator(), seed=2)
    try:
        _drive(runtime, cap=20)
        assert runtime.optimization.finish_reason == "termination"
        assert inner.observation.finish_reason == "enclosing_finished"
        assert leaf.observation.finish_reason == "enclosing_finished"
    finally:
        runtime.close()


def test_an_enclosing_budget_finish_keeps_a_finished_island_reason() -> None:
    base = _problem(hard_max_fe=8)
    islands = [
        Optimizer(
            strategy=ScriptedStrategy(n=1),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(1),
            problem=base.derive(),
        ),
        Optimizer(
            strategy=ScriptedStrategy(n=1),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(100),
            problem=base.derive(),
        ),
    ]
    runtime = _runtime_configured(
        Islands(islands, migration_interval=0),
        base,
        SerialEvaluator(),
        seed=1,
    )
    try:
        _drive(runtime)
        assert runtime.optimization.finish_reason == "hard_max_fe"
        assert islands[0].observation.finish_reason == "termination"
        assert islands[1].observation.finish_reason == "enclosing_finished"
        assert islands[1].observation.step > 0
    finally:
        runtime.close()


class _Holder(Optimizer):
    """Hold one child optimizer and let a strategy or a script propose."""

    _required_children = ()

    def __init__(
        self,
        child: Optimizer,
        strategy: Any = None,
        initializer: Any = None,
    ) -> None:
        super().__init__(strategy=strategy, initializer=initializer, termination=None)
        self.child = child

    def initialize(
        self,
        population: Any,
        archive: Any,
        pareto_archive: Any,
        *,
        progress: Any,
        limit: Any,
    ) -> Proposal:
        self.child.step_once()
        if self.strategy is None:
            del archive, pareto_archive, progress, limit
            return Proposal(candidates=population.empty_like())
        return super().initialize(
            population,
            archive,
            pareto_archive,
            progress=progress,
            limit=limit,
        )

    def propose(
        self,
        population: Any,
        archive: Any,
        pareto_archive: Any,
        *,
        progress: Any,
        limit: Any,
    ) -> Proposal:
        if self.strategy is None:
            del archive, pareto_archive, progress, limit
            return Proposal(candidates=population.empty_like())
        return super().propose(
            population,
            archive,
            pareto_archive,
            progress=progress,
            limit=limit,
        )


@pytest.mark.parametrize("reason", ["termination", "hard_max_fe", "empty_proposal"])
def test_a_held_child_of_a_root_finish_gets_enclosing_finished(reason: str) -> None:
    base = _problem(hard_max_fe=1 if reason == "hard_max_fe" else None)
    child = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(5),
        problem=base.derive(),
    )
    if reason == "termination":
        root = _Holder(child)
        root.termination = lambda observation: observation.step >= 0
    elif reason == "hard_max_fe":
        root = _Holder(child, ScriptedStrategy(n=1), RandomInitializer(1, 1))
    else:
        root = _Holder(child)
    runtime = _runtime_configured(root, base, SerialEvaluator(), seed=2)
    try:
        _drive(runtime)
        assert runtime.optimization.finish_reason == reason
        assert child.observation.finish_reason == "enclosing_finished"
        assert runtime._optimizations[child.observation.position].finished
    finally:
        runtime.close()


class _CollectionHolder(Optimizer):
    """Hold one child in a list and one in a dictionary."""

    _required_children = ()

    def __init__(self, first: Optimizer, second: Optimizer) -> None:
        super().__init__(strategy=None, initializer=None, termination=None)
        self.children = [first]
        self.named = {"second": second}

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
        self.children[0].step_once()
        self.named["second"].step_once()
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


def test_children_in_lists_and_dicts_finish_and_keep_their_last_observation() -> None:
    base = _problem()
    first = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(5),
        problem=base.derive(),
    )
    second = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(5),
        problem=base.derive(),
    )
    root = _CollectionHolder(first, second)
    runtime = _runtime_configured(root, base, SerialEvaluator(), seed=3)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.tree.position_of(first) == Position.parse("children[0]")
        assert runtime.tree.position_of(second) == Position.parse('named["second"]')
        before = [
            (item.observation.step, item.observation.gen, item.observation.fe)
            for item in (first, second)
        ]
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "empty_proposal"
        for item, previous in zip((first, second), before, strict=True):
            observation = item.observation
            assert observation.finish_reason == "enclosing_finished"
            assert (observation.step, observation.gen, observation.fe) == previous
    finally:
        runtime.close()
