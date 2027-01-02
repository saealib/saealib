"""One problem view is shared by a driven component and its state."""

from __future__ import annotations

import copy
from contextlib import closing
from typing import Any

import numpy as np
import pytest
from _support.branch_templates import Caller, branch_template, run_branch_template
from _support.problems import branch_sphere_problem
from _support.runtime_control import drive_to_finish
from _support.scripted_evaluators import ScriptedEvaluator
from _support.sticky import StickyDict
from _support.strategy_nodes import ScriptedStrategy

from saealib import max_gen
from saealib.core import ProblemView
from saealib.execution._step_execution import _Runtime
from saealib.execution.optimizer import (
    Optimizer,
)
from saealib.execution.step_status import (
    StepStatus,
)
from saealib.initializer import Random
from saealib.problem import Problem


def test_component_and_state_share_one_read_only_problem_view() -> None:
    seen: list[Any] = []
    inner = branch_template(1, 1)

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            view = strategy.problem
            seen.append((view, type(view), view.dim, view.n_obj, view.space))
            derived = view.derive(lb=[-1.0, -1.0], ub=[1.0, 1.0], hard_max_fe=2)
            result = strategy.solve(strategy.inner, key="derived", problem=derived)
            seen.append((result, result.problem.dim, result.problem.n_obj))
            direct = strategy.solve(
                strategy.inner, key="direct", problem=strategy.problem
            )
            seen.append((direct, direct.problem.dim, direct.problem.n_obj))

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=2
    )
    with closing(runtime):
        statuses = drive_to_finish(runtime)
        assert statuses[-1] is StepStatus.FINISHED
        observation = runtime.optimization.observation
        view, view_type, dim, n_obj, space = seen[0]
        assert view_type is ProblemView
        assert isinstance(observation.problem, ProblemView)
        assert view is observation.problem
        assert dim == observation.problem.dim == 2
        assert n_obj == observation.problem.n_obj == 1
        assert space is observation.problem.space
        with pytest.raises(AttributeError):
            observation.problem.n_obj = 2
        with pytest.raises(ValueError):
            observation.problem.direction[0] = 1.0
        with pytest.raises(AttributeError):
            observation.problem.dim = 9
        assert np.shares_memory(observation.problem.lb, observation.problem.lb)
        result, result_dim, result_n_obj = seen[1]
        assert isinstance(result.problem, ProblemView)
        assert result.problem is not observation.problem
        assert (result_dim, result_n_obj) == (2, 1)
        direct, direct_dim, direct_n_obj = seen[2]
        assert isinstance(direct.problem, ProblemView)
        assert (direct_dim, direct_n_obj) == (2, 1)


def test_a_component_solves_a_problem_derived_from_its_view() -> None:
    seen: list[Any] = []
    inner = branch_template(2, 2)

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            region = strategy.problem.derive(
                lb=[-1.0, -1.0], ub=[1.0, 1.0], hard_max_fe=2
            )
            result = strategy.solve(strategy.inner, key="region", problem=region)
            seen.append((region, result))

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=1
    )
    with closing(runtime):
        drive_to_finish(runtime)
        assert len(seen) == 1
        region, result = seen[0]
        assert isinstance(region, Problem)
        assert region.source is runtime.optimization.problem
        assert result.fe == 2
        assert isinstance(result.problem, ProblemView)
        assert result.problem.dim == 2


class _SavingStrategy(ScriptedStrategy):
    def __init__(self) -> None:
        super().__init__(n=1)
        self.held: ProblemView | None = None

    def _propose(self, population, limit):
        self.held = self.problem
        return super()._propose(population, limit)


def test_a_component_holding_its_view_survives_copies_and_a_branch_template() -> None:
    inner = Optimizer(
        strategy=_SavingStrategy(),
        initializer=Random(1, 1),
        termination=max_gen(1),
    )
    seen: list[tuple[Any, Any, Any]] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step != 1:
            return
        run = strategy.branch(strategy.inner, key="branch", problem=strategy.problem)
        for _ in range(10):
            if run.step_once() is StepStatus.FINISHED:
                break
        copied = copy.copy(run.strategy)
        deep = copy.deepcopy(run.strategy)
        seen.append((run.strategy.held, copied.held, deep.held))

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=1
    )
    with closing(runtime):
        drive_to_finish(runtime)
    assert len(seen) == 1
    held, copied_held, deep_held = seen[0]
    for value in (held, copied_held, deep_held):
        assert isinstance(value, ProblemView)
        assert value.dim == 2
        assert value is held


class _RetryStrategy(ScriptedStrategy):
    def __init__(self, state: dict[str, bool]) -> None:
        super().__init__(n=1)
        self.held: ProblemView | None = None
        self.state = state

    def _propose(self, population, limit):
        self.held = self.problem
        if self.progress.step == 1 and not self.state["failed"]:
            self.state["failed"] = True
            raise RuntimeError("retry")
        return super()._propose(population, limit)

    reads = ("progress.step", "progress.fe", "progress.gen", "progress.decision_count")


def test_a_component_holding_its_view_survives_a_retry() -> None:
    state = StickyDict({"failed": False})
    strategy = _RetryStrategy(state)
    problem = Problem(
        func=lambda x: np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )
    root = Optimizer(
        strategy=strategy, initializer=Random(1, 1), termination=max_gen(2)
    )
    runtime = _Runtime(root, problem, ScriptedEvaluator(), seed=7)
    with closing(runtime):
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(RuntimeError, match="retry"):
            runtime.step()
        assert strategy.held is None or isinstance(strategy.held, ProblemView)
        assert runtime.step() is StepStatus.ADVANCED
        assert isinstance(strategy.held, ProblemView)
        assert strategy.held.dim == 2
        assert strategy.held.space is problem.space


def test_a_bound_component_gets_the_objective_refusal_message() -> None:
    class DirectEvaluating(ScriptedStrategy):
        def _propose(self, population, limit):
            self.problem.evaluate(np.zeros(2))
            return super()._propose(population, limit)

    problem = Problem(
        func=lambda x: np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )
    root = Optimizer(
        strategy=DirectEvaluating(n=1),
        initializer=Random(1, 1),
        termination=max_gen(1),
    )
    runtime = _Runtime(root, problem, ScriptedEvaluator(), seed=1)
    with closing(runtime):
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(AttributeError) as raised:
            runtime.step()
        message = str(raised.value)
        assert "self.solve" in message
        assert "problem=self.problem" in message
        assert "default evaluator" in message
