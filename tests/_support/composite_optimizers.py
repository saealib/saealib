"""Composite optimizers and child-optimizer fixtures for runtime tests."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from _support.component_fixtures import FixedDrawer, FixedInitializer
from _support.strategy_nodes import FixedStrategy, ScriptedStrategy
from saealib import (
    ReplaceInPopulation,
    max_fe,
    max_gen,
)
from saealib.execution.optimizer import Optimizer
from saealib.initializer import Random
from saealib.problem import Problem
from saealib.strategy import Proposal


class ParentOptimizer(Optimizer):
    _required_children = ()

    def __init__(
        self,
        first: Optimizer,
        second: Optimizer,
        state: dict[str, Any] | None = None,
        problem: Problem | None = None,
    ) -> None:
        super().__init__(problem, strategy=None, initializer=None, termination=None)
        self.first = first
        self.second = second
        self.state = {} if state is None else state

    def initialize(self, population, archive, pareto_archive, *, limit):
        return Proposal(candidates=population.empty_like())

    def propose(self, population, archive, pareto_archive, *, limit):
        self.first.step_once()
        if self.state.get("after_first"):
            self.state["after_first"] = False
            raise RuntimeError("failed after the first child")
        self.second.step_once()
        if self.state.get("after_both"):
            self.state["after_both"] = False
            raise RuntimeError("failed after both children")
        return Proposal(candidates=population.empty_like())

    def apply_results(self, results, population, archive, pareto_archive):
        pass
        return population

    def should_stop(self, observation: Any) -> bool:
        return (
            self.first.observation.finish_reason is not None
            and self.second.observation.finish_reason is not None
        )


class RelayOptimizer(Optimizer):
    _required_children = ()

    def __init__(
        self,
        child: Optimizer,
        *,
        action: Callable[[Optimizer, int], None] | None = None,
        after_step: Callable[[int], None] | None = None,
        problem: Problem | None = None,
    ) -> None:
        super().__init__(problem, strategy=None, initializer=None, termination=None)
        self.child = child
        self.action = action
        self.after_step = after_step
        self.step_child = True

    def initialize(self, population, archive, pareto_archive, *, limit):
        return Proposal(candidates=population.empty_like())

    def propose(self, population, archive, pareto_archive, *, limit):
        if self.action is not None:
            self.action(self.child, self.progress.step)
        if self.step_child:
            self.child.step_once()
        if self.after_step is not None:
            self.after_step(self.progress.step)
        return Proposal(candidates=population.empty_like())

    def apply_results(self, results, population, archive, pareto_archive):
        pass
        return population

    def should_stop(self, observation: Any) -> bool:
        return self.child.observation.finish_reason is not None

    reads = ("progress.step", "progress.fe", "progress.gen", "progress.decision_count")


def replace_observed_row(
    target: Optimizer,
    *,
    target_index: int = 1,
    source_index: int = 0,
    x: Any,
    f: Any,
) -> None:
    """Replace one row of a child optimization with a row from outside."""
    population = target.observation.population
    row = population.extract([source_index])
    row.update_array("x", np.asarray(x, dtype=float).reshape(1, -1))
    row.update_array("f", np.asarray(f, dtype=float).reshape(1, -1))
    source = type(row)(row.attrs, init_capacity=1)
    source.extend(
        {
            name: np.array(row.get_array(name)[:1], copy=True)
            for name in row.schema
            if name != "id"
        }
    )
    target.request(
        ReplaceInPopulation(
            ids=[int(population.get_array("id")[target_index])], rows=source
        )
    )


def child_optimizer_and_strategy(
    problem: Problem,
    *,
    n: int = 2,
    termination: Any = None,
) -> tuple[Optimizer, ScriptedStrategy]:
    strategy = ScriptedStrategy(n=n)
    child = Optimizer(
        strategy=strategy,
        initializer=Random(n, n),
        termination=max_gen(5) if termination is None else termination,
        problem=problem,
    )
    return child, strategy


def island_optimizer(
    problem: Problem,
    rows: Any,
    *,
    generations: int = 2,
    max_evaluations: int | None = None,
    comparator: Any | None = None,
    strategy: ScriptedStrategy | None = None,
    draw: Any | None = None,
) -> Optimizer:
    selected = FixedStrategy(n=1) if strategy is None else strategy
    if draw is not None:
        selected.generator = FixedDrawer(draw)
    termination = (
        max_fe(max_evaluations) if max_evaluations is not None else max_gen(generations)
    )
    return Optimizer(
        strategy=selected,
        initializer=FixedInitializer(rows),
        termination=termination,
        problem=problem,
        comparator=comparator,
    )
