"""The public check_problem hook and the problem view it receives."""

from __future__ import annotations

from contextlib import closing
from typing import Any, ClassVar

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.branch_templates import run_branch_template as _branch_run
from _support.component_fixtures import SlotComponent as Slot
from _support.composite_optimizers import island_optimizer
from _support.problems import branch_sphere_problem as _branch_problem
from _support.problems import islands_sphere_problem as _island_problem
from _support.problems import shifted_maximise_sphere_problem
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_nodes import ScriptedStrategy

from saealib import (
    Diagnostic,
    Optimizer,
    Problem,
    ProblemView,
    RandomInitializer,
    ReplaceComponent,
    ReplacementRejectedError,
    SerialEvaluator,
    Severity,
    max_gen,
)
from saealib.component import Component, Position
from saealib.exceptions import ConfigurationError
from saealib.execution.islands import Islands


def _problem() -> Problem:
    return Problem(
        func=lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )


class Refusing(Component):
    def __init__(self) -> None:
        self.asked: list[tuple[ProblemView, int | None]] = []

    def check_problem(
        self, problem: ProblemView, population_size: int | None
    ) -> tuple[Diagnostic, ...]:
        assert isinstance(problem, ProblemView)
        self.asked.append((problem, population_size))
        return (
            Diagnostic(
                severity=Severity.ERROR,
                code="problem_refused",
                message="the problem is refused",
                path=Position.root(),
            ),
        )


class Recording(Component):
    def __init__(self) -> None:
        self.seen: list[ProblemView] = []

    def check_problem(
        self, problem: ProblemView, population_size: int | None
    ) -> tuple[Diagnostic, ...]:
        del population_size
        assert isinstance(problem, ProblemView)
        self.seen.append(problem)
        return ()


def _root_with(component: Component) -> Optimizer:
    root = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
        problem=_problem(),
    )
    root.strategy.extra = component  # type: ignore[attr-defined]
    return root


def test_the_base_check_problem_returns_no_diagnostics() -> None:
    assert Component().check_problem(ProblemView(_problem()), None) == ()


def test_third_party_check_problem_refuses_in_create_runtime() -> None:
    with pytest.raises(ConfigurationError) as raised:
        _root_with(Refusing()).create_runtime(seed=1)
    assert raised.value.code == "problem_refused"
    assert raised.value.diagnostics[0].code == "problem_refused"
    assert raised.value.diagnostics[0].path == Position.parse("strategy.extra")


def test_third_party_check_problem_refusal_is_reported_by_validate_and_diagnose() -> (
    None
):
    root = _root_with(Refusing())
    errors = root.validate()
    assert any("the problem is refused" in error for error in errors)
    diagnostics = root.diagnose()
    found = [item for item in diagnostics if item.code == "problem_refused"]
    assert len(found) == 1
    assert found[0].severity is Severity.ERROR
    assert found[0].path == Position.parse("strategy.extra")


def test_third_party_check_problem_refuses_a_component_entering_mid_run() -> None:
    root = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
        problem=_problem(),
    )
    root.strategy.extra = Slot()  # type: ignore[attr-defined]
    replacement = Refusing()
    with closing(root.create_runtime(seed=1, on_rejection="stop")) as runtime:
        runtime.step()
        runtime.request(ReplaceComponent("strategy.extra", replacement))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
    assert raised.value.diagnostics[0].code == "problem_refused"
    assert raised.value.diagnostics[0].path == Position.parse("strategy.extra")


def test_check_problem_receives_the_component_problem_view() -> None:
    root = _root_with(Recording())
    with closing(root.create_runtime(seed=1)) as runtime:
        observation = runtime.run()
        component = getattr(runtime.optimizer.strategy, "extra")
        assert component.seen
        assert all(view is component.problem for view in component.seen)
        assert observation.problem is component.problem


def test_check_problem_view_matches_self_problem_at_an_island_first_step() -> None:
    base = _island_problem()
    recorder = Recording()
    strategy = ScriptedStrategy(n=1)
    strategy.extra = recorder  # type: ignore[attr-defined]
    island = island_optimizer(
        base.derive(),
        [[0.0, 0.0]],
        generations=1,
        strategy=strategy,
    )
    root = Islands([island], migration_interval=0)
    runtime = _runtime_configured(root, base, ScriptedEvaluator(), seed=1)
    try:
        before = len(recorder.seen)
        runtime.step()
        assert len(recorder.seen) > before
        assert recorder.seen
        assert all(view is recorder.problem for view in recorder.seen)
        assert island.observation.problem is recorder.problem
    finally:
        runtime.close()


def test_branch_copy_check_problem_receives_the_copy_problem_view() -> None:
    recorder = Recording()
    strategy = ScriptedStrategy(n=1)
    strategy.extra = recorder  # type: ignore[attr-defined]
    inner = Optimizer(
        strategy=strategy,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
    )
    outer = _branch_problem(2)
    checked: dict[str, Any] = {}

    def action(caller: Any, progress: Any) -> None:
        if progress.step == 1:
            child = caller.branch(
                getattr(caller, "inner"),
                key="view",
                problem=shifted_maximise_sphere_problem(),
                evaluator=SerialEvaluator(),
            )
            component = getattr(child.strategy, "extra")
            checked["before"] = len(component.seen)
            child.step_once()
            checked["seen"] = list(component.seen)
            checked["problem"] = component.problem
            checked["observation"] = child.observation.problem

    runtime, _root, _caller, _statuses = _branch_run(
        action, outer, attrs={"inner": inner}, generations=1
    )
    try:
        runtime.step()
        runtime.step()
        assert checked["seen"]
        assert all(view is checked["problem"] for view in checked["seen"])
        assert checked["observation"] is checked["problem"]
    finally:
        runtime.close()


def test_solve_copy_check_problem_receives_the_copy_problem_view() -> None:
    class CopyRecorder(Recording):
        views: ClassVar[list[ProblemView]] = []

        def check_problem(
            self, problem: ProblemView, population_size: int | None
        ) -> tuple[Diagnostic, ...]:
            type(self).views.append(problem)
            return super().check_problem(problem, population_size)

    CopyRecorder.views = []
    strategy = ScriptedStrategy(n=1)
    strategy.extra = CopyRecorder()  # type: ignore[attr-defined]
    inner = Optimizer(
        strategy=strategy,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
    )
    outer = _branch_problem(2)
    seen: dict[str, Any] = {}

    def action(caller: Any, progress: Any) -> None:
        if progress.step == 1:
            seen["result"] = caller.solve(
                getattr(caller, "inner"),
                key="view",
                problem=shifted_maximise_sphere_problem(),
                evaluator=SerialEvaluator(),
            )

    runtime, _root, _caller, _statuses = _branch_run(
        action, outer, attrs={"inner": inner}, generations=1
    )
    try:
        runtime.step()
        runtime.step()
        assert CopyRecorder.views
        assert seen["result"].problem is CopyRecorder.views[-1]
    finally:
        runtime.close()
