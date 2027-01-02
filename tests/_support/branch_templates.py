"""Branch callbacks and the inner optimization templates they drive."""

from __future__ import annotations

from typing import Any

import numpy as np
from _evaluator_limits import _runtime_configured

from _support.problems import branch_sphere_problem
from _support.strategy_nodes import ScriptedStrategy
from saealib import max_gen
from saealib.component import Component
from saealib.evaluator import Serial
from saealib.execution.optimizer import Optimizer
from saealib.initializer import Random
from saealib.population import Population
from saealib.problem import Problem
from saealib.strategy import OptimizationStrategy, Proposal


class Caller(OptimizationStrategy):
    """A parent strategy that runs one test callback in propose."""

    requires_surrogate = False
    inner: Optimizer
    left: Optimizer
    right: Optimizer
    child: Optimizer
    outer: Optimizer
    tmpl: Optimizer
    other: Optimizer
    slot: Component
    start: Population
    template: Optimizer
    middle: Optimizer

    def __init__(self, action: Any) -> None:
        self.action = action

    def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
        self.action(self, self.progress)
        return Proposal(candidates=population.empty_like())

    def apply_results(
        self, results, population, archive, *, comparator=None
    ) -> Population:
        pass
        return population

    reads = ("progress.step", "progress.fe", "progress.gen", "progress.decision_count")


def branch_template(
    generations: int = 2, n: int = 2, *, vary: bool = True
) -> Optimizer:
    return Optimizer(
        strategy=ScriptedStrategy(n=n, vary=vary),
        initializer=Random(n, n),
        termination=max_gen(generations),
    )


def run_branch_template(
    action: Any,
    outer: Problem,
    *,
    attrs: dict[str, Any] | None = None,
    generations: int = 3,
    seed: int = 1,
    callbacks: Any = None,
):
    caller = Caller(action)
    for name, value in ({} if attrs is None else attrs).items():
        setattr(caller, name, value)
    root = Optimizer(
        strategy=caller,
        initializer=Random(1, 1),
        termination=max_gen(generations),
    )
    runtime = _runtime_configured(root, outer, Serial(), seed=seed)
    if callbacks is not None:
        callbacks(runtime)
    return runtime, root, caller, []


def counting_branch_problem(**kwargs: Any) -> tuple[Problem, dict[str, int]]:
    calls = {"n": 0}

    def func(x: Any) -> np.ndarray:
        calls["n"] += 1
        return np.array([float(np.sum((np.asarray(x, dtype=float) - 0.25) ** 2))])

    return branch_sphere_problem(2, func=func, **kwargs), calls
