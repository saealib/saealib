"""Parent-driven child optimizations: state, refusal, publication and retries."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.run_copies import run_copy
from _support.scripted_evaluators import ScriptedEvaluator
from _support.sticky import StickyDict
from _support.strategy_nodes import ScriptedStrategy

import saealib.execution._driver as driver_module
from saealib import Problem, RandomInitializer, RoleCallEvent, max_gen
from saealib.callback import PostEvaluationEvent, PostEvaluationRequestEvent
from saealib.component.position import Position
from saealib.exceptions import ConfigurationError
from saealib.execution.driving import (
    Optimizer,
    Proposal,
    StepStatus,
)
from saealib.strategies import OptimizationStrategy


class _NoOp(OptimizationStrategy):
    requires_surrogate = False


def _problem(dim: int, func: Any | None = None) -> Problem:
    def default(x: Any) -> np.ndarray:
        return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

    return Problem(
        func=default if func is None else func,
        dim=dim,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0] * dim,
        ub=[5.0] * dim,
    )


class _Parent(Optimizer):
    _required_children = ()

    def __init__(
        self, first: Optimizer, second: Optimizer, state: dict[str, Any] | None = None
    ) -> None:
        super().__init__(strategy=None, initializer=None, termination=None)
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
        if self.state.get("catch_first"):
            self.state["catch_first"] = False
            try:
                self.second.step_once()
            except BaseException as caught:
                self.state["caught"] = caught
            return Proposal(candidates=population.empty_like())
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


def test_unbound_and_refused_step_once_and_observation() -> None:
    child = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=None,
        termination=max_gen(1),
        problem=_problem(2),
    )
    with pytest.raises(ConfigurationError, match="not bound"):
        child.observation
    with pytest.raises(ConfigurationError, match="not bound"):
        child.step_once()

    parent = _Parent(
        child,
        Optimizer(
            strategy=ScriptedStrategy(n=1),
            initializer=None,
            termination=max_gen(1),
            problem=_problem(2),
        ),
    )
    runtime = _runtime_configured(parent, _problem(1), ScriptedEvaluator(), seed=1)
    try:
        assert parent.observation is runtime.optimization.observation
        with pytest.raises(ConfigurationError, match="root optimization"):
            parent.step_once()
        with pytest.raises(
            ConfigurationError,
            match="itself, not from a callback or another thread",
        ):
            child.step_once()
    finally:
        runtime.close()
    assert child.observation.step == 0
    assert child.observation.fe == 0
    assert child.observation.finish_reason is None


def test_direct_delegation_to_a_child_optimizer_guides_to_solve_or_branch() -> None:
    class Delegating(Optimizer):
        def __init__(self, inner: Optimizer) -> None:
            super().__init__(
                strategy=ScriptedStrategy(n=1),
                initializer=RandomInitializer(1, 1),
                termination=max_gen(1),
            )
            self.inner = inner

        def apply_results(self, results, population, archive, pareto_archive):
            return self.inner.apply_results(
                results, population, archive, pareto_archive
            )

    inner = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        problem=_problem(2),
    )
    runtime = _runtime_configured(
        Delegating(inner), _problem(1), ScriptedEvaluator(), seed=1
    )
    try:
        with pytest.raises(ConfigurationError) as refused:
            runtime.run()
    finally:
        runtime.close()
    assert refused.value.code == "component_unbound"
    message = str(refused.value)
    assert "has not started" in message
    assert "solve()" in message
    assert "branch()" in message


def test_child_finished_step_once_does_nothing_inside_parent() -> None:
    state: dict[str, Any] = {}

    class Parent(_Parent):
        def propose(self, population, archive, pareto_archive, *, limit):
            first = self.first.step_once()
            second = self.second.step_once()
            again = self.first.step_once()
            state.setdefault("calls", []).append((first, second, again))
            return Proposal(candidates=population.empty_like())

    first = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        problem=_problem(2),
    )
    second = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        problem=_problem(2),
    )
    root = Parent(first, second, state)
    runtime = _runtime_configured(root, _problem(1), ScriptedEvaluator(), seed=2)
    try:
        runtime.run()
        assert first.observation.finish_reason == "termination"
        assert second.observation.finish_reason == "termination"
        assert state["calls"][-1] == (
            StepStatus.FINISHED,
            StepStatus.FINISHED,
            StepStatus.FINISHED,
        )
    finally:
        runtime.close()


def test_child_failure_caught_by_parent_fails_step_and_refuses_second_child() -> None:
    fail = StickyDict({"once": True})
    calls = StickyDict({"second": 0})

    class Failing(ScriptedStrategy):
        def _propose(self, population, limit):
            if fail["once"]:
                fail["once"] = False
                raise RuntimeError("child failed")
            return super()._propose(population, limit)

    class Second(ScriptedStrategy):
        def _propose(self, population, limit):
            calls["second"] += 1
            return super()._propose(population, limit)

    class Catching(_Parent):
        def propose(self, population, archive, pareto_archive, *, limit):
            try:
                self.first.step_once()
            except BaseException as error:
                self.state["error"] = error
                try:
                    self.second.step_once()
                except BaseException as refused:
                    self.state["refused"] = refused
                self.state["caught_second_calls"] = calls["second"]
                return Proposal(candidates=population.empty_like())
            self.second.step_once()
            return Proposal(candidates=population.empty_like())

    first = Optimizer(
        strategy=Failing(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
        problem=_problem(2),
    )
    second = Optimizer(
        strategy=Second(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
        problem=_problem(2),
    )
    state: dict[str, Any] = StickyDict({})
    root = Catching(first, second, state)
    runtime = _runtime_configured(root, _problem(1), ScriptedEvaluator(), seed=3)
    try:
        runtime.step()  # root step 0, empty
        runtime.step()  # root step 1 advances both children
        assert calls["second"] == 0
        with pytest.raises(RuntimeError, match="child failed"):
            runtime.step()  # root step 2: the first child fails
        assert isinstance(state.get("refused"), ConfigurationError)
        assert calls["second"] == 0
        assert state["caught_second_calls"] == 0
        assert runtime.optimization.open_step is None
        status = runtime.step()
        assert status is StepStatus.ADVANCED
        assert calls["second"] == 1
        assert first.observation.finish_reason is None
    finally:
        runtime.close()


def test_events_of_children_are_published_after_root_publication() -> None:
    first = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        problem=_problem(2),
    )
    second = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        problem=_problem(2),
    )
    root = _Parent(first, second)
    runtime = _runtime_configured(root, _problem(1), ScriptedEvaluator(), seed=4)
    events: list[Any] = []
    try:
        runtime.callbacks.register(PostEvaluationRequestEvent, events.append)
        runtime.callbacks.register(PostEvaluationEvent, events.append)
        runtime.run()
        assert events
        assert all(isinstance(event.ctx.position, Position) for event in events)
        child_positions = {
            event.ctx.position
            for event in events
            if event.ctx.position != Position.root()
        }
        assert child_positions == {
            first.observation.position,
            second.observation.position,
        }
    finally:
        runtime.close()


def test_a_child_publication_failure_delivers_parent_and_role_events() -> None:
    first = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        problem=_problem(2),
    )
    second = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        problem=_problem(2),
    )
    root = _Parent(first, second)
    runtime = _runtime_configured(root, _problem(1), ScriptedEvaluator(), seed=4)
    events: list[Any] = []
    error = RuntimeError("the child publication refused")
    state: dict[str, Any] = {"raised": False, "failed": None}

    def record(event: Any) -> None:
        events.append(event)

    def fail_on_child(event: Any) -> None:
        position = getattr(event.ctx, "position", None)
        if state["raised"] or position is None or position == Position.root():
            return
        state["raised"] = True
        state["failed"] = position
        raise error

    runtime.callbacks.register(PostEvaluationRequestEvent, record)
    runtime.callbacks.register(PostEvaluationRequestEvent, fail_on_child)
    runtime.callbacks.register(PostEvaluationEvent, record)
    runtime.callbacks.register(RoleCallEvent, record)
    try:
        for _ in range(20):
            before = len(events)
            try:
                status = runtime.step()
            except RuntimeError as raised:
                assert raised is error
                after = events[before:]
                break
            assert status is not StepStatus.FINISHED
        else:
            raise AssertionError("the child publication never failed")
        assert after
        assert any(isinstance(event, RoleCallEvent) for event in after)
        positions = {
            getattr(getattr(event, "ctx", None), "position", None)
            for event in after
            if not isinstance(event, RoleCallEvent)
        }
        assert {first.observation.position, second.observation.position} <= positions
        assert not runtime.fatal
        runtime.step()
    finally:
        runtime.close()


class _RetryParent(Optimizer):
    _required_children = ()

    def __init__(
        self, first: Optimizer, second: Optimizer, fail: dict[str, Any], point: str
    ) -> None:
        super().__init__(strategy=None, initializer=None, termination=None)
        self.block_values = np.zeros(4)
        self.first = first
        self.second = second
        self.fail = fail
        self.point = point

    def initialize(self, population, archive, pareto_archive, *, limit):
        return Proposal(candidates=population.empty_like())

    def propose(self, population, archive, pareto_archive, *, limit):
        self.first.step_once()
        self.block_values = self._with_block(
            self.block_values, 0, self.first.observation.archive
        )
        if self.point == "after_first" and self.fail.pop("armed", False):
            raise RuntimeError("failed after first")
        self.second.step_once()
        self.block_values = self._with_block(
            self.block_values, 2, self.second.observation.archive
        )
        if self.point == "after_both" and self.fail.pop("armed", False):
            raise RuntimeError("failed after both")
        return Proposal(candidates=population.empty_like())

    def apply_results(self, results, population, archive, pareto_archive):
        pass
        return population

    def should_stop(self, observation: Any) -> bool:
        return (
            self.first.observation.finish_reason is not None
            and self.second.observation.finish_reason is not None
        )

    @staticmethod
    def _with_block(shared: np.ndarray, start: int, archive: Any) -> np.ndarray:
        if not len(archive):
            return shared
        best = int(np.argmin(archive.get_array("f")[:, 0]))
        values = np.asarray(shared, dtype=float).copy()
        values[start : start + 2] = archive.get_array("x")[best]
        return values


def _retry_run(point: str | None, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, ...]:
    fail: dict[str, Any] = StickyDict(
        {"armed": True, "ask": True, "update": True, "eval": True}
    )

    class FailStrategy(ScriptedStrategy):
        def _propose(self, population, limit):
            if point == "ask" and fail["ask"]:
                fail["ask"] = False
                raise RuntimeError("ask failed")
            return super()._propose(population, limit)

        def apply_results(self, results, population, archive, *, comparator=None):
            if point == "update" and fail["update"]:
                fail["update"] = False
                raise RuntimeError("update failed")
            return super().apply_results(
                results, population, archive, comparator=comparator
            )

    fail["point"] = point
    fail["fail"] = fail

    class FailParent(_RetryParent):
        def apply_results(self, results, population, archive, pareto_archive):
            pass
            return population

    def objective(x: Any) -> np.ndarray:
        values = np.asarray(parent.block_values, dtype=float).copy()
        values[:2] = np.asarray(x, dtype=float)
        return np.array([float(np.sum(values**2))])

    def objective2(x: Any) -> np.ndarray:
        values = np.asarray(parent.block_values, dtype=float).copy()
        values[2:] = np.asarray(x, dtype=float)
        return np.array([float(np.sum(values**2))])

    parent = FailParent(None, None, fail, point)  # type: ignore[arg-type]
    first = Optimizer(
        strategy=FailStrategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(1),
        problem=_problem(2, objective),
    )
    second = Optimizer(
        strategy=ScriptedStrategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(1),
        problem=_problem(2, objective2),
    )
    parent.first = first
    parent.second = second
    if point == "publication":
        real = driver_module.OptimizationState

        def building(**kwargs: Any) -> Any:
            if (
                kwargs.get("position") == Position.root()
                and kwargs.get("step") == 1
                and fail.pop("armed", False)
            ):
                raise RuntimeError("publication failed")
            return real(**kwargs)

        monkeypatch.setattr(driver_module, "OptimizationState", building)

    class FailingEvaluator(ScriptedEvaluator):
        def collect(self, handle, *, wait=True):
            if point == "evaluation" and fail["eval"]:
                fail["eval"] = False
                raise RuntimeError("evaluation failed")
            return super().collect(handle, wait=wait)

    evaluator = FailingEvaluator()
    runtime = _runtime_configured(parent, _problem(1), evaluator, seed=9)
    try:
        failed = False
        while True:
            try:
                status = runtime.step()
            except RuntimeError:
                failed = True
                if point not in {"after_first", "after_both", "publication"}:
                    fail["armed"] = False
                continue
            if status is StepStatus.FINISHED:
                break
        assert failed is (point is not None)
        return (
            parent.block_values.tolist(),
            first.observation.fe,
            second.observation.fe,
            first.observation.archive.get_array("id")[
                : len(first.observation.archive)
            ].tolist(),
            second.observation.archive.get_array("id")[
                : len(second.observation.archive)
            ].tolist(),
            first.observation.archive.get_array("f")[
                : len(first.observation.archive)
            ].tolist(),
            second.observation.archive.get_array("f")[
                : len(second.observation.archive)
            ].tolist(),
            runtime.ledger.charged,
            len(evaluator.submitted),
        )
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "point",
    ["ask", "evaluation", "update", "after_first", "after_both", "publication"],
)
def test_each_failure_point_retries_to_the_uninterrupted_result(
    point: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = _retry_run(None, monkeypatch)
    assert _retry_run(point, monkeypatch) == expected


class _ChildHolder(Optimizer):
    _required_children = ()

    def __init__(self, grandchild: Optimizer, termination: Any) -> None:
        super().__init__(strategy=None, initializer=None, termination=termination)
        self.grandchild = grandchild

    def initialize(self, population, archive, pareto_archive, *, limit):
        return Proposal(candidates=population.empty_like())

    def propose(self, population, archive, pareto_archive, *, limit):
        self.grandchild.step_once()
        return Proposal(candidates=population.empty_like())

    def apply_results(self, results, population, archive, pareto_archive):
        pass
        return population

    def should_stop(self, observation: Any) -> bool:
        return self.grandchild.observation.finish_reason is not None


def test_nested_child_and_derived_problem_counts() -> None:
    base = _problem(2)
    child_problem = base.derive()
    grand_problem = child_problem.derive()
    grandchild = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        problem=grand_problem,
    )
    middle = _ChildHolder(grandchild, max_gen(4))
    middle._requested_problem = child_problem
    other_problem = _problem(2)
    other = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        problem=other_problem,
    )
    parent = _Parent(middle, other)
    runtime = _runtime_configured(parent, base, ScriptedEvaluator(), seed=11)
    try:
        runtime.run()
        assert grandchild.observation.finish_reason == "termination"
        assert middle.observation.finish_reason == "termination"
        assert other.observation.finish_reason == "termination"
        assert grandchild.observation.position != middle.observation.position
        assert grandchild.observation.fe == middle.observation.fe
        assert grandchild.observation.fe > 0
        assert grandchild.observation.archive.get_array("x").shape[1] == 2
        assert other.observation.archive.get_array("x").shape[1] == 2
        assert runtime.optimization.observation.fe == grandchild.observation.fe
        assert runtime._optimizations[grandchild.observation.position].history is None
        assert runtime._optimizations[middle.observation.position].history is None
    finally:
        runtime.close()


def test_implicit_child_with_max_fe_is_checked_on_its_first_step() -> None:
    from saealib import max_fe

    parent_problem = _problem(2)
    child = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=None,
        termination=max_fe(2),
        problem=None,
    )
    root = _Parent(
        child,
        Optimizer(
            strategy=ScriptedStrategy(n=1),
            initializer=None,
            termination=max_gen(1),
            problem=_problem(2),
        ),
    )
    runtime = _runtime_configured(root, parent_problem, ScriptedEvaluator(), seed=12)
    try:
        assert child.observation.step == 0
        runtime.step()
        with pytest.raises(ConfigurationError, match="derive"):
            runtime.step()
    finally:
        runtime.close()


def test_entering_component_in_used_child_gets_child_problem_and_population_size() -> (
    None
):
    from saealib.component.base import Component
    from saealib.execution.commit import ReplaceComponent

    class HookRecorder(Component):
        def __init__(self) -> None:
            self.asked: list[tuple[Any, Any]] = []

        def check_problem(self, problem: Any, population_size: Any) -> Any:
            self.asked.append((problem, population_size))
            return ()

    child_problem = _problem(2)
    first = Optimizer(
        strategy=ScriptedStrategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(2),
        problem=child_problem,
    )
    second = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
        problem=_problem(2),
    )
    root = _Parent(first, second)
    runtime = _runtime_configured(root, _problem(1), ScriptedEvaluator(), seed=13)
    recorder = HookRecorder()
    try:
        runtime.step()  # step 0 empty
        runtime.step()  # step 1: children advance one step
        expected_size = len(first.observation.population)
        position = runtime.tree.position_of(first.strategy.target)
        runtime.request(ReplaceComponent(position, recorder))
        runtime.step()  # step 2 commit point accepts the recorder
        assert recorder.asked == []
        recorder = run_copy(runtime, recorder)
        assert recorder.asked == [(first.observation.problem, expected_size)]
    finally:
        runtime.close()


def test_entering_optimizer_is_checked_and_unadvanced_one_may_leave() -> None:
    from saealib import max_fe
    from saealib.component.base import Component
    from saealib.exceptions import ReplacementRejectedError
    from saealib.execution.commit import ReplaceComponent

    class Slot(Component):
        pass

    class RefillingNoOp(_NoOp):
        _optional_children = ("extra",)
        supports_async_refill = False

    root = _Parent(
        Optimizer(
            strategy=ScriptedStrategy(n=1),
            initializer=None,
            termination=max_gen(1),
            problem=_problem(2),
        ),
        Optimizer(
            strategy=ScriptedStrategy(n=1),
            initializer=None,
            termination=max_gen(1),
            problem=_problem(2),
        ),
    )
    root.strategy = RefillingNoOp()
    root.strategy.extra = Slot()
    runtime = _runtime_configured(
        root, _problem(1), ScriptedEvaluator(), seed=14, on_rejection="stop"
    )
    try:
        position = runtime.tree.position_of(root.strategy.extra)
        refused = Optimizer(
            strategy=ScriptedStrategy(n=1),
            initializer=None,
            termination=max_fe(2),
            problem=runtime.optimization.problem,
        )
        runtime.request(ReplaceComponent(position, refused))
        with pytest.raises(ReplacementRejectedError, match="derive"):
            runtime.step()
        accepted = Optimizer(
            strategy=ScriptedStrategy(n=1),
            initializer=None,
            termination=max_gen(1),
            problem=_problem(2),
        )
        runtime.request(ReplaceComponent(position, accepted))
        runtime.step()
        accepted = run_copy(runtime, accepted, changed=("comparator",))
        assert runtime.tree.position_of(accepted) == position
        runtime.request(ReplaceComponent(position, None))
        runtime.step()
        assert not any(component is accepted for component in runtime.tree.values())
    finally:
        runtime.close()


def test_child_under_refilling_root_and_refilling_child_waits_itself() -> None:
    class Refilling(ScriptedStrategy):
        supports_async_refill = True

    first = Optimizer(
        strategy=Refilling(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        problem=_problem(2),
    )
    second = Optimizer(
        strategy=Refilling(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        problem=_problem(2),
    )
    root = _Parent(first, second)
    root.strategy = Refilling()
    runtime = _runtime_configured(
        root, _problem(1), ScriptedEvaluator(), seed=15, max_pending=2
    )
    try:
        runtime.run()
        assert first.observation.finish_reason == "termination"
        assert second.observation.finish_reason == "termination"
        assert runtime.optimization.finish_reason == "termination"
    finally:
        runtime.close()


def test_replacing_an_advanced_optimizer_is_refused() -> None:
    from saealib.component.base import Component
    from saealib.exceptions import ReplacementRejectedError
    from saealib.execution.commit import ReplaceComponent

    class Slot(Component):
        pass

    grandchild = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        problem=_problem(2),
    )
    middle = _ChildHolder(grandchild, max_gen(2))
    other = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
        problem=_problem(2),
    )
    root = _Parent(middle, other)
    runtime = _runtime_configured(
        root, _problem(1), ScriptedEvaluator(), seed=16, on_rejection="stop"
    )
    try:
        runtime.step()  # root step 0
        runtime.step()  # root step 1: middle creates state and advances grandchild
        assert middle.observation.step == 0
        position = runtime.tree.position_of(middle)
        runtime.request(ReplaceComponent(position, Slot()))
        with pytest.raises(ReplacementRejectedError):
            runtime.step()
    finally:
        runtime.close()
