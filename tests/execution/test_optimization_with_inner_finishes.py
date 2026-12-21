"""How an optimization that holds other optimizations finishes."""

from __future__ import annotations

from typing import Any

import numpy as np
from _evaluator_limits import _runtime_configured
from test_driver import Strategy

from saealib import RandomInitializer, SerialEvaluator, max_gen
from saealib.execution.driving import (
    Optimizer,
    Proposal,
    StepStatus,
)
from saealib.execution.islands import Islands
from saealib.problem import Problem


def _problem() -> Problem:
    return Problem(
        func=lambda x: np.array([float(np.sum(np.asarray(x) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )


def _run(runtime: Any, cap: int = 50) -> StepStatus:
    status = StepStatus.ADVANCED
    for _ in range(cap):
        status = runtime.step()
        if status is StepStatus.FINISHED:
            return status
    raise AssertionError("the run did not finish")


def test_islands_with_its_own_max_gen_stops_before_its_islands() -> None:
    base = _problem()
    islands = [
        Optimizer(
            strategy=Strategy(n=1),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(5),
            problem=base.derive(),
        )
    ]
    root = Islands(islands, migration_interval=0)
    root.termination = max_gen(1)
    runtime = _runtime_configured(root, base, SerialEvaluator(), seed=1)
    try:
        assert _run(runtime, cap=8) is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "termination"
        assert runtime.optimization.step_index == 2
        assert islands[0].observation.finish_reason == "enclosing_finished"
    finally:
        runtime.close()


def test_islands_without_its_own_condition_finishes_children_finished() -> None:
    base = _problem()
    islands = [
        Optimizer(
            strategy=Strategy(n=1),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(1),
            problem=base.derive(),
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
        assert _run(runtime) is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "children_finished"
        assert all(
            island.observation.finish_reason == "termination" for island in islands
        )
    finally:
        runtime.close()


class _Holder(Optimizer):
    """Hold one child optimization and advance it every step."""

    _required_children = ()

    def __init__(self, child: Optimizer) -> None:
        super().__init__(strategy=None, initializer=None, termination=None)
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
        del archive, pareto_archive, progress, limit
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
        self.child.step_once()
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


class _StrategyHolder(Optimizer):
    """Hold a strategy and a child optimization advanced every step."""

    def __init__(self, child: Optimizer) -> None:
        super().__init__(
            strategy=Strategy(n=1),
            initializer=RandomInitializer(1, 1),
            termination=max_gen(3),
        )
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
        self.child.step_once()
        return super().propose(
            population,
            archive,
            pareto_archive,
            progress=progress,
            limit=limit,
        )


def test_an_optimization_with_a_strategy_keeps_running_after_children_finish() -> None:
    base = _problem()
    child = Optimizer(
        strategy=Strategy(n=1),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(1),
        problem=base.derive(),
    )
    runtime = _runtime_configured(
        _StrategyHolder(child), base, SerialEvaluator(), seed=2
    )
    try:
        assert _run(runtime, cap=80) is StepStatus.FINISHED
        assert child.observation.finish_reason == "termination"
        assert runtime.optimization.finish_reason == "termination"
        assert runtime.optimization.observation.gen >= 3
    finally:
        runtime.close()


def test_a_generic_holder_finishes_children_finished_without_islands() -> None:
    base = _problem()
    child = Optimizer(
        strategy=Strategy(n=1),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(1),
        problem=base.derive(),
    )
    runtime = _runtime_configured(_Holder(child), base, SerialEvaluator(), seed=1)
    try:
        assert _run(runtime) is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "children_finished"
        assert child.observation.finish_reason == "termination"
    finally:
        runtime.close()
