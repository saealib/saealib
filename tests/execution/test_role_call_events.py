"""Role-call callback events and their delivery timing."""

from __future__ import annotations

from typing import Any

import pytest
from _evaluator_limits import _runtime_configured
from _support.branch_templates import Caller, branch_template
from _support.branch_templates import run_branch_template as _branch_run
from _support.composite_optimizers import island_optimizer
from _support.problems import branch_sphere_problem as _branch_problem
from _support.problems import islands_sphere_problem as _island_problem
from _support.problems import (
    shifted_maximise_sphere_problem,
    sphere_problem_bounded_by_five,
)
from _support.run_components import (
    InjectedError,
    ScopedEvaluator,
    Script,
    scripted_optimizer,
    scripted_problem,
)
from _support.scripted_evaluators import ScriptedEvaluator
from _support.sticky import StickyDict, StickyList
from _support.strategy_nodes import ScriptedStrategy

from saealib import RandomInitializer, RoleCallEvent, SerialEvaluator, max_gen
from saealib.component import Component, boundary, register_role, roles_of
from saealib.component.position import Position
from saealib.exceptions import ConfigurationError
from saealib.execution._driver import _Runtime
from saealib.execution.driving import (
    Optimizer,
    Progress,
    Proposal,
    StepStatus,
)
from saealib.execution.islands import Islands
from saealib.population import Population
from saealib.strategies import OptimizationStrategy


def test_role_call_events_reach_the_root_with_positions() -> None:
    problem = sphere_problem_bounded_by_five()
    root = Optimizer(
        strategy=ScriptedStrategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(2),
        problem=problem,
    )
    runtime = _Runtime(root, problem, ScriptedEvaluator(), seed=1)
    events: list[RoleCallEvent] = []
    runtime.callbacks.register(RoleCallEvent, events.append)
    try:
        for _ in range(6):
            if runtime.step() is StepStatus.FINISHED:
                break
        assert events
        assert any(event.position == Position.root() for event in events)
        assert any(
            str(event.position) == "strategy" and event.role == "strategy"
            for event in events
        )
        assert {event.phase for event in events} == {"before", "after"}
        assert all(isinstance(event.position, Position) for event in events)
    finally:
        runtime.close()


def test_role_call_events_reach_islands_with_positions() -> None:
    base = _island_problem()
    islands = [
        island_optimizer(base.derive(), [[0.0, 0.0]], generations=1),
        island_optimizer(base.derive(), [[1.0, 1.0]], generations=1),
    ]
    root = Islands(islands, migration_interval=0)
    runtime = _runtime_configured(root, base, ScriptedEvaluator(), seed=1)
    events: list[RoleCallEvent] = []
    runtime.callbacks.register(RoleCallEvent, events.append)
    try:
        runtime.run()
        positions = {str(event.position) for event in events}
        assert any(
            position == "islands[0]" or position.startswith("islands[0].")
            for position in positions
        )
        assert any(
            position == "islands[1]" or position.startswith("islands[1].")
            for position in positions
        )
        assert all(
            position == ""
            or position == "termination"
            or position == "islands[0]"
            or position.startswith("islands[0].")
            or position == "islands[1]"
            or position.startswith("islands[1].")
            for position in positions
        )
    finally:
        runtime.close()


def test_role_call_events_reach_a_solve_copy_after_the_outer_step_commits() -> None:
    inner = branch_template(1, 1)
    outer = _branch_problem(2)
    events: list[RoleCallEvent] = []
    seen: dict[str, Any] = {}

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            position = runtime.tree.position_of(getattr(strategy, "inner"))
            baseline = len(events)
            seen["result"] = strategy.solve(
                getattr(strategy, "inner"),
                key="events",
                problem=shifted_maximise_sphere_problem(),
                evaluator=SerialEvaluator(),
            )
            seen["position"] = position
            seen["during"] = list(events[baseline:])

    runtime, _root, _caller, _statuses = _branch_run(
        action, outer, attrs={"inner": inner}, generations=1
    )
    runtime.callbacks.register(RoleCallEvent, events.append)
    try:
        runtime.step()
        before = len(events)
        runtime.step()
        position = seen["position"]
        assert seen["position"].parts
        assert not any(
            event.position is not None
            and event.position.parts[: len(position.parts)] == position.parts
            for event in seen["during"]
        )
        delivered = [
            event
            for event in events[before:]
            if event.position is not None
            and event.position.parts[: len(position.parts)] == position.parts
        ]
        assert delivered
        assert {event.phase for event in delivered} == {"before", "after"}
        assert seen["result"].position == position
    finally:
        runtime.close()


def test_role_call_event_progress_is_kept_from_the_call_until_delivery(
    checked_runtime: Any,
) -> None:
    seen: list[tuple[str, Progress]] = []

    class RecordingStrategy(ScriptedStrategy):
        def propose(self, population, archive, *, limit, comparator=None):
            seen.append(("propose", self.progress))
            return super().propose(
                population, archive, limit=limit, comparator=comparator
            )

        def apply_results(self, results, population, archive, *, comparator=None):
            seen.append(("apply_results", self.progress))
            return super().apply_results(
                results, population, archive, comparator=comparator
            )

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    optimizer = Optimizer(
        sphere_problem_bounded_by_five(),
        strategy=RecordingStrategy(n=1),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(2),
    )
    events: list[RoleCallEvent] = []
    with checked_runtime(optimizer, seed=1) as runtime:
        runtime.callbacks.register(RoleCallEvent, events.append)
        runtime.run()
    strategy_events = [
        (event.method, event.progress)
        for event in events
        if event.role == "strategy"
        and event.method in ("propose", "apply_results")
        and event.phase == "after"
    ]
    assert strategy_events == seen


def test_role_call_event_progress_of_a_solve_copy_is_the_copy_counters() -> None:
    seen: list[Progress] = []

    class RecordingStrategy(ScriptedStrategy):
        def apply_results(self, results, population, archive, *, comparator=None):
            seen.append(self.progress)
            return super().apply_results(
                results, population, archive, comparator=comparator
            )

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    inner = Optimizer(
        strategy=RecordingStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )
    events: list[RoleCallEvent] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            strategy.solve(
                getattr(strategy, "inner"),
                key="progress",
                problem=shifted_maximise_sphere_problem(),
                evaluator=SerialEvaluator(),
            )

    runtime, _root, _caller, _statuses = _branch_run(
        action, _branch_problem(2), attrs={"inner": inner}, generations=1
    )
    runtime.callbacks.register(RoleCallEvent, events.append)
    try:
        runtime.step()
        runtime.step()
    finally:
        runtime.close()
    child_events = [
        event
        for event in events
        if event.position is not None
        and str(event.position).startswith("strategy.inner")
    ]
    assert child_events
    assert all(event.progress is not None for event in child_events)
    applied = [
        event.progress
        for event in child_events
        if event.role == "strategy"
        and event.method == "apply_results"
        and event.phase == "after"
    ]
    assert applied == seen


def test_role_call_events_of_a_failed_solve_copy_are_not_delivered() -> None:
    class Failing(ScriptedStrategy):
        def propose(self, population, archive, *, limit, comparator=None):
            raise RuntimeError("the copy failed")

    inner = Optimizer(
        strategy=Failing(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
    )
    outer = _branch_problem(2)
    events: list[RoleCallEvent] = []
    seen: dict[str, Any] = {}

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            seen["position"] = runtime.tree.position_of(getattr(strategy, "inner"))
            strategy.solve(
                getattr(strategy, "inner"),
                key="failed",
                problem=shifted_maximise_sphere_problem(),
                evaluator=SerialEvaluator(),
            )

    runtime, _root, _caller, _statuses = _branch_run(
        action, outer, attrs={"inner": inner}, generations=1
    )
    runtime.callbacks.register(RoleCallEvent, events.append)
    try:
        runtime.step()
        with pytest.raises(RuntimeError, match="the copy failed"):
            runtime.step()
        position = seen["position"]
        assert not any(
            event.position is not None
            and event.position.parts[: len(position.parts)] == position.parts
            for event in events
        )
    finally:
        runtime.close()


def test_role_call_events_are_built_only_with_a_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RoleOnly(Component):
        def initialize(self, population, archive, pareto_archive, *, limit):
            return Proposal(candidates=population.empty_like())

        def propose(self, population, archive, pareto_archive, *, limit):
            return Proposal(candidates=population.empty_like())

        def apply_results(self, results, population, archive, pareto_archive) -> None:
            pass
            return population

        def should_stop(self, observation: Any) -> bool:
            return False

    register_role(RoleOnly, roles_of(Optimizer)[0])
    problem = _branch_problem(2)
    original = boundary.RoleCallEvent
    built: list[tuple[Any, ...]] = []

    def counting(*args: Any, **kwargs: Any) -> Any:
        built.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(boundary, "RoleCallEvent", counting)
    without = _Runtime(RoleOnly(), problem, SerialEvaluator(), seed=1)
    try:
        with pytest.raises(ConfigurationError, match="RoleOnly"):
            without.run()
    finally:
        without.close()
    assert built == []

    received: list[RoleCallEvent] = []
    with_handler = _Runtime(RoleOnly(), problem, SerialEvaluator(), seed=1)
    try:
        with_handler.callbacks.register(RoleCallEvent, received.append)
        with pytest.raises(ConfigurationError, match="RoleOnly"):
            with_handler.run()
    finally:
        with_handler.close()
    assert built
    assert received
    assert {event.phase for event in received} == {"before", "after"}


class _FailOnce(ScriptedStrategy):
    def __init__(self, n: int = 2, state: dict[str, bool] | None = None) -> None:
        super().__init__(n=n)
        self.fail_state = StickyDict({"fail": True} if state is None else state)

    def propose(self, population, archive, *, limit, comparator=None):
        if self.fail_state["fail"] and self.progress.step >= 1:
            self.fail_state["fail"] = False
            raise RuntimeError("the root failed")
        return super().propose(
            population,
            archive,
            limit=limit,
            comparator=comparator,
        )

    reads = ("progress.step", "progress.fe", "progress.gen", "progress.decision_count")


def _event_trace(runtime: Any, events: list[RoleCallEvent]) -> list[tuple[Any, ...]]:
    return [
        (str(event.position), event.role, event.method, event.phase) for event in events
    ]


def test_a_role_call_handler_failure_delivers_the_remaining_notifications() -> None:
    problem = sphere_problem_bounded_by_five()
    root = Optimizer(
        strategy=ScriptedStrategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(2),
        problem=problem,
    )
    runtime = _Runtime(root, problem, ScriptedEvaluator(), seed=5)
    events: list[RoleCallEvent] = []
    error = RuntimeError("the role notification refused")
    state = {"raised": False}

    def record(event: RoleCallEvent) -> None:
        events.append(event)

    def fail_once(event: RoleCallEvent) -> None:
        if not state["raised"]:
            state["raised"] = True
            raise error

    runtime.callbacks.register(RoleCallEvent, record)
    runtime.callbacks.register(RoleCallEvent, fail_once)
    try:
        with pytest.raises(RuntimeError) as info:
            runtime.step()
        assert info.value is error
        assert len(events) > 1
        assert not runtime.fatal
        assert runtime.step() is not StepStatus.FINISHED
    finally:
        runtime.close()


def test_a_failed_root_step_delivers_no_role_call_events() -> None:
    problem = sphere_problem_bounded_by_five()
    root = Optimizer(
        strategy=_FailOnce(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(2),
        problem=problem,
    )
    runtime = _Runtime(root, problem, ScriptedEvaluator(), seed=5)
    events: list[RoleCallEvent] = []
    runtime.callbacks.register(RoleCallEvent, events.append)
    try:
        runtime.step()
        before = list(events)
        with pytest.raises(RuntimeError, match="the root failed"):
            runtime.step()
        assert events == before
    finally:
        runtime.close()


def test_a_retried_root_step_delivers_each_role_call_once() -> None:
    problem = sphere_problem_bounded_by_five()
    root = Optimizer(
        strategy=_FailOnce(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(2),
        problem=problem,
    )
    runtime = _Runtime(root, problem, ScriptedEvaluator(), seed=5)
    events: list[RoleCallEvent] = StickyList([])
    runtime.callbacks.register(RoleCallEvent, events.append)
    try:
        runtime.step()
        with pytest.raises(RuntimeError, match="the root failed"):
            runtime.step()
        before_retry = list(events)
        for _ in range(20):
            if runtime.step() is not StepStatus.WAITING:
                break
        delivered = _event_trace(runtime, events[len(before_retry) :])
        assert delivered.count(("", "optimization", "propose", "before")) == 1
        assert delivered.count(("", "optimization", "propose", "after")) == 1
        assert delivered.count(("strategy", "strategy", "propose", "before")) == 1
        assert delivered.count(("strategy", "strategy", "propose", "after")) == 1
        assert delivered.count(("", "optimization", "should_stop", "before")) <= 1
        assert delivered.count(("", "optimization", "should_stop", "after")) <= 1
    finally:
        runtime.close()


def test_role_call_events_follow_call_order_around_an_inner_solve() -> None:
    inner = branch_template(1, 1)
    outer = _branch_problem(2)
    events: list[RoleCallEvent] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            strategy.solve(
                getattr(strategy, "inner"),
                key="ordered",
                problem=shifted_maximise_sphere_problem(),
                evaluator=SerialEvaluator(),
            )

    runtime, _root, _caller, _statuses = _branch_run(
        action, outer, attrs={"inner": inner}, generations=1
    )
    runtime.callbacks.register(RoleCallEvent, events.append)
    try:
        runtime.step()
        before = len(events)
        runtime.step()
        delivered = events[before:]
        outer_before = next(
            index
            for index, event in enumerate(delivered)
            if str(event.position) == "strategy"
            and event.role == "strategy"
            and event.method == "propose"
            and event.phase == "before"
        )
        outer_after = next(
            index
            for index, event in enumerate(delivered)
            if str(event.position) == "strategy"
            and event.role == "strategy"
            and event.method == "propose"
            and event.phase == "after"
        )
        inner_indices = [
            index
            for index, event in enumerate(delivered)
            if event.position is not None
            and str(event.position).startswith("strategy.inner")
        ]
        assert inner_indices
        assert outer_before < min(inner_indices)
        assert max(inner_indices) < outer_after
    finally:
        runtime.close()


def test_role_call_events_reach_a_nested_copy_with_position_and_key() -> None:
    child = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )
    seen_child: list[tuple[str, Any]] = []

    class Holder(OptimizationStrategy):
        requires_surrogate = False

        def __init__(self, nested: Optimizer) -> None:
            self.child = nested

        def propose(self, population, archive, *, limit, comparator=None):
            del archive, limit, comparator
            self.child.step_once()
            seen_child.append(
                (str(self.child.observation.position), self.child.observation.key)
            )
            return Proposal(candidates=population.empty_like())

        def apply_results(
            self, results, population, archive, *, comparator=None
        ) -> Population:
            pass
            return population

    template = Optimizer(
        strategy=Holder(child),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
    )
    events: list[RoleCallEvent] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            strategy.solve(
                getattr(strategy, "inner"),
                key="nested",
                problem=shifted_maximise_sphere_problem(),
                evaluator=SerialEvaluator(),
            )

    runtime, _root, _caller, _statuses = _branch_run(
        action, _branch_problem(2), attrs={"inner": template}, generations=1
    )
    runtime.callbacks.register(RoleCallEvent, events.append)
    try:
        runtime.step()
        runtime.step()
        positions = {str(event.position) for event in events}
        assert any(
            position == "strategy.inner.strategy.child"
            or position.startswith("strategy.inner.strategy.child.")
            for position in positions
        )
        assert seen_child
        child_position, child_key = seen_child[-1]
        assert child_position == "strategy.inner.strategy.child"
        assert child_key == "nested"
    finally:
        runtime.close()


@pytest.mark.parametrize("place", ["propose", "evaluate", "apply"])
@pytest.mark.parametrize("islands", [False, True])
def test_a_retried_step_delivers_its_stop_decision_once(
    place: str, islands: bool
) -> None:
    def stop_decisions(failing: int | None) -> tuple[list[Any], int]:
        script, events, failures = Script(), [], 0
        if failing is not None:
            errors = [InjectedError("first"), InjectedError("again")]
            script.failures[place] = [None] * failing + errors
        problem = scripted_problem(script)
        if islands:
            children = [scripted_optimizer(script, None) for _ in range(2)]
            root: Any = Islands(children, migration_interval=0, problem=problem)
        else:
            root = scripted_optimizer(script, problem)
        evaluator = ScopedEvaluator(script)
        with root.create_runtime(seed=1, evaluator=evaluator) as runtime:
            runtime.callbacks.register(RoleCallEvent, events.append)
            while True:
                try:
                    if runtime.step() is StepStatus.FINISHED:
                        break
                except InjectedError:
                    failures += 1
        decisions = [
            (str(event.position), event.method, event.phase, event.output)
            for event in events
            if event.method in ("should_stop", "is_terminated")
        ]
        return decisions, failures

    clean, _ = stop_decisions(None)
    assert clean
    for failing in (1, 2) if place != "evaluate" else (3, 6):
        assert stop_decisions(failing) == (clean, 2)
