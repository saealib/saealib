"""Attempt rollback, publication timing, and inner optimizer comparators."""

from __future__ import annotations

import gc
import weakref
from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.narrowing import event_context
from test_driver import ScriptedEvaluator, Strategy

from saealib import Problem, RandomInitializer, max_fe, max_gen
from saealib.callback import InitialEvaluationStartEvent, RunStartEvent
from saealib.component.base import Component
from saealib.exceptions import ReplacementRejectedError
from saealib.execution._driver import _Runtime
from saealib.execution.commit import ReplaceComponent
from saealib.execution.driving import (
    Optimizer,
    Proposal,
    StepStatus,
)


def _problem(dim: int, *, n_obj: int = 1) -> Problem:
    def default(x: Any) -> np.ndarray:
        values = np.asarray(x, dtype=float)
        return np.array([float(np.sum(values**2))] * n_obj)

    return Problem(
        func=default,
        dim=dim,
        n_obj=n_obj,
        direction=np.array([-1.0] * n_obj),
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

    def initialize(self, population, archive, pareto_archive, *, progress, limit):
        return Proposal(candidates=population.empty_like())

    def propose(self, population, archive, pareto_archive, *, progress, limit):
        self.first.step_once()
        if self.state.get("after_first"):
            self.state["after_first"] = False
            raise RuntimeError("failed after the first child")
        self.second.step_once()
        if self.state.get("after_both"):
            self.state["after_both"] = False
            raise RuntimeError("failed after both children")
        return Proposal(candidates=population.empty_like())

    def apply_results(self, results, population, archive, pareto_archive, *, progress):
        pass

    def should_stop(self, observation: Any) -> bool:
        return (
            self.first.observation.finish_reason is not None
            and self.second.observation.finish_reason is not None
        )


class _Slot(Component):
    pass


def _run_until_finished(runtime: _Runtime, cap: int = 100) -> int:
    failures = 0
    for _ in range(cap):
        try:
            status = runtime.step()
        except RuntimeError:
            failures += 1
            continue
        if status is StepStatus.FINISHED:
            return failures
    raise AssertionError("the run did not finish")


def test_closed_runtime_and_optimizers_are_released_after_collection() -> None:
    def once() -> tuple[Any, Any, Any]:
        first = Optimizer(
            strategy=Strategy(n=1),
            initializer=RandomInitializer(1, 1),
            termination=max_gen(1),
            problem=_problem(2),
        )
        second = Optimizer(
            strategy=Strategy(n=1),
            initializer=RandomInitializer(1, 1),
            termination=max_gen(1),
            problem=_problem(2),
        )
        root = _Parent(first, second)
        runtime = _runtime_configured(root, _problem(1), ScriptedEvaluator(), seed=1)
        runtime.step()
        runtime.close()
        return weakref.ref(runtime), weakref.ref(root), weakref.ref(first)

    references = [once() for _ in range(5)]
    gc.collect()
    assert all(reference() is None for group in references for reference in group)


def test_child_bookkeeping_is_restored_after_a_failed_root_step() -> None:
    state: dict[str, Any] = {}
    first = Optimizer(
        strategy=Strategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(5),
        problem=_problem(2),
    )
    second = Optimizer(
        strategy=Strategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(5),
        problem=_problem(2),
    )
    root = _Parent(first, second, state)
    runtime = _runtime_configured(root, _problem(1), ScriptedEvaluator(), seed=2)
    try:
        runtime.step()
        runtime.step()
        states = {
            child: runtime._optimizations[child.observation.position]
            for child in (first, second)
        }

        def bookkeeping(state: Any) -> tuple[Any, ...]:
            return (
                [arrival.serial for arrival in state._arrivals],
                set(state._seen),
                state._consumed_serial,
                state._stop_cause,
                state._trial,
                state.step_index,
                state.gen,
                state.decision_count,
                state._observation,
                state._orphan_ids,
                state._finished,
                state.finish_reason,
            )

        before = {
            child: bookkeeping(child_state) for child, child_state in states.items()
        }
        state["after_both"] = True
        with pytest.raises(RuntimeError, match="both"):
            runtime.step()
        for child, child_state in states.items():
            assert bookkeeping(child_state) == before[child]
            assert child_state._plans and child_state._memory
        runtime.step()
        assert first.observation.step >= 1
        assert second.observation.step >= 1
    finally:
        runtime.close()


def test_budgeted_children_keep_the_rows_of_a_failed_attempt() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("complete", 0)]
    state: dict[str, Any] = {}
    nodes = [Strategy(n=3, vary=True) for _ in range(2)]
    first_problem, second_problem = _problem(2), _problem(2)
    first = Optimizer(
        strategy=nodes[0],
        initializer=RandomInitializer(3, 3),
        termination=max_gen(5),
        problem=first_problem,
    )
    second = Optimizer(
        strategy=nodes[1],
        initializer=RandomInitializer(3, 3),
        termination=max_gen(5),
        problem=second_problem,
    )
    root = _Parent(first, second, state)
    runtime = _runtime_configured(
        root,
        _problem(1),
        evaluator,
        seed=2,
        on_rejection="stop",
        failed_trial_results="budget",
    )
    try:
        runtime.step()
        runtime.step()
        state["after_both"] = True
        with pytest.raises(RuntimeError, match="both"):
            runtime.step()
        runtime.step()
        runtime.step()
        assert runtime.ledger.charged_for(first_problem) == 12
        assert runtime.ledger.charged_for(second_problem) == 12
        assert len(first.observation.archive) == 12
        assert len(second.observation.archive) == 12
        assert first.observation.fe == second.observation.fe == 12
    finally:
        runtime.close()


class _RoleParent(Optimizer):
    def __init__(
        self, child: Optimizer, role: str | None, state: dict[str, Any]
    ) -> None:
        super().__init__(
            strategy=Strategy(n=3, completion="partial_allowed"),
            initializer=RandomInitializer(3, 3),
            termination=max_gen(4),
        )
        self.first = child
        self.role = role
        self.state = state

    def _fail(self, role: str, progress: Any) -> None:
        if self.role != role:
            return
        if role == "apply_results":
            if self.state.get("apply_step") != progress.step:
                self.state["apply_step"] = progress.step
                self.state["apply_calls"] = 0
            self.state["apply_calls"] = self.state.get("apply_calls", 0) + 1
            if progress.step != 1 or self.state["apply_calls"] != 2:
                return
        elif progress.step != (0 if role == "initialize" else 1):
            return
        if self.state.get("fired"):
            return
        self.state["fired"] = True
        raise RuntimeError(f"failed in {role}")

    def initialize(self, population, archive, pareto_archive, *, progress, limit):
        self.first.step_once()
        self._fail("initialize", progress)
        return super().initialize(
            population, archive, pareto_archive, progress=progress, limit=limit
        )

    def propose(self, population, archive, pareto_archive, *, progress, limit):
        self.first.step_once()
        self._fail("propose", progress)
        return super().propose(
            population, archive, pareto_archive, progress=progress, limit=limit
        )

    def apply_results(self, results, population, archive, pareto_archive, *, progress):
        self.first.step_once()
        self._fail("apply_results", progress)
        return super().apply_results(
            results, population, archive, pareto_archive, progress=progress
        )


def _role_run(role: str | None) -> tuple[tuple[Any, ...], int]:
    state: dict[str, Any] = {}
    child = Optimizer(
        strategy=Strategy(n=2, completion="partial_allowed"),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(20),
        problem=_problem(2),
    )
    root = _RoleParent(child, role, state)
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [
        ("partial", 1),
        ("silent", 0),
        ("partial", 1),
        ("silent", 0),
        ("complete", 0),
    ]
    runtime = _runtime_configured(root, _problem(3), evaluator, seed=5)
    try:
        failures = _run_until_finished(runtime)
        result = (
            child.observation.step,
            child.observation.fe,
            child.observation.archive.get_array("id")[
                : len(child.observation.archive)
            ].tolist(),
            child.observation.archive.get_array("x")[
                : len(child.observation.archive)
            ].tolist(),
            child.observation.archive.get_array("f")[
                : len(child.observation.archive)
            ].tolist(),
            runtime.ledger.charged,
            len(evaluator.submitted),
        )
        return result, failures
    finally:
        runtime.close()


@pytest.mark.parametrize("role", ["initialize", "propose", "apply_results"])
def test_parent_failure_after_a_child_advances_in_each_role_is_replayed(
    role: str,
) -> None:
    expected, failures = _role_run(None)
    assert failures == 0
    actual, failed = _role_run(role)
    assert failed == 1
    assert actual == expected


def test_failure_after_a_child_terminates_at_the_opening_retries() -> None:
    def run(fail: bool) -> tuple[Any, ...]:
        state: dict[str, Any] = {}
        first = Optimizer(
            strategy=Strategy(n=1),
            initializer=RandomInitializer(1, 1),
            termination=max_gen(1),
            problem=_problem(2),
        )
        second = Optimizer(
            strategy=Strategy(n=1),
            initializer=RandomInitializer(1, 1),
            termination=max_gen(1),
            problem=_problem(2),
        )
        root = _Parent(first, second, state)
        runtime = _runtime_configured(root, _problem(1), ScriptedEvaluator(), seed=7)
        try:
            runtime.step()
            runtime.step()
            if fail:
                before = first.observation
                state["after_first"] = True
                with pytest.raises(RuntimeError, match="first"):
                    runtime.step()
                assert first.observation is before
                assert first.observation.finish_reason is None
                first_state = runtime._optimizations[first.observation.position]
                assert not first_state._finished
            failures = _run_until_finished(runtime)
            assert first.observation.finish_reason == "termination"
            assert second.observation.finish_reason == "termination"
            return (
                failures,
                first.observation.step,
                first.observation.archive.get_array("x")[
                    : len(first.observation.archive)
                ].tolist(),
                second.observation.archive.get_array("x")[
                    : len(second.observation.archive)
                ].tolist(),
                runtime.ledger.charged,
            )
        finally:
            runtime.close()

    expected = run(False)
    actual = run(True)
    assert expected[0] == actual[0] == 0
    assert actual[1:] == expected[1:]


def test_child_advancing_twice_with_a_failing_second_step_retries() -> None:
    def run(fail: bool) -> tuple[Any, ...]:
        class TwiceParent(_Parent):
            def propose(self, population, archive, pareto_archive, *, progress, limit):
                self.first.step_once()
                self.first.step_once()
                self.second.step_once()
                return Proposal(candidates=population.empty_like())

        first_strategy = Strategy(n=2)
        if fail:
            first_strategy.fail_on_call = {1: RuntimeError("second child step failed")}
        first = Optimizer(
            strategy=first_strategy,
            initializer=RandomInitializer(2, 2),
            termination=max_gen(5),
            problem=_problem(2),
        )
        second = Optimizer(
            strategy=Strategy(n=2),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(5),
            problem=_problem(2),
        )
        root = TwiceParent(first, second)
        runtime = _runtime_configured(root, _problem(1), ScriptedEvaluator(), seed=8)
        try:
            failures = _run_until_finished(runtime)
            return (
                failures,
                first.observation.step,
                first.observation.archive.get_array("id")[
                    : len(first.observation.archive)
                ].tolist(),
                first.observation.archive.get_array("f")[
                    : len(first.observation.archive)
                ].tolist(),
                second.observation.archive.get_array("id")[
                    : len(second.observation.archive)
                ].tolist(),
                runtime.ledger.charged,
            )
        finally:
            runtime.close()

    expected = run(False)
    actual = run(True)
    assert expected[0] == 0
    assert actual[0] == 1
    assert actual[1:] == expected[1:]


def test_reusing_an_inner_optimizer_in_another_run_rechooses_its_comparator() -> None:
    child = Optimizer(
        strategy=Strategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        problem=None,
    )
    root = _Parent(
        child,
        Optimizer(
            strategy=Strategy(n=1),
            initializer=RandomInitializer(1, 1),
            termination=max_gen(1),
            problem=None,
        ),
    )
    first = _runtime_configured(root, _problem(1, n_obj=1), ScriptedEvaluator(), seed=1)
    try:
        first_comparator = child.comparator
        assert type(first_comparator).__name__ == "SingleObjectiveComparator"
    finally:
        first.close()
    second = _runtime_configured(
        root, _problem(1, n_obj=2), ScriptedEvaluator(), seed=1
    )
    try:
        assert child.comparator is not first_comparator
        assert type(child.comparator).__name__ == "NSGA2Comparator"
        assert second.tree.position_of(child.comparator).parts
    finally:
        second.close()


def test_an_entering_optimizer_gets_a_default_comparator_and_advances() -> None:
    second = Optimizer(
        strategy=Strategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        problem=_problem(1),
    )
    root = _Parent(_Slot(), second)  # type: ignore[arg-type]
    runtime = _runtime_configured(root, _problem(1), ScriptedEvaluator(), seed=9)
    try:
        runtime.step()
        entering = Optimizer(
            strategy=Strategy(n=1),
            initializer=RandomInitializer(1, 1),
            termination=max_gen(1),
            problem=None,
        )
        position = runtime.tree.position_of(root.first)
        runtime.request(ReplaceComponent(position, entering))
        runtime.step()
        assert runtime.tree.position_of(entering) == position
        assert entering.comparator is not None
        assert type(entering.comparator).__name__ == "SingleObjectiveComparator"
        assert runtime.tree.position_of(entering.comparator) != position
        _run_until_finished(runtime)
        assert entering.observation.archive.get_array("x").shape[1] == 1
    finally:
        runtime.close()


def test_a_rejected_entering_optimizer_keeps_its_comparator_state() -> None:
    second = Optimizer(
        strategy=Strategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        problem=_problem(1),
    )
    root = _Parent(_Slot(), second)  # type: ignore[arg-type]
    runtime = _runtime_configured(
        root, _problem(1), ScriptedEvaluator(), seed=10, on_rejection="stop"
    )
    try:
        runtime.step()
        entering = Optimizer(
            strategy=Strategy(n=1),
            initializer=None,
            termination=max_fe(2),
            problem=runtime.optimization.problem,
        )
        before = {
            name: (name in entering.__dict__, entering.__dict__.get(name))
            for name in ("comparator", "_default_component_provenance")
        }
        position = runtime.tree.position_of(root.first)
        runtime.request(ReplaceComponent(position, entering))
        with pytest.raises(ReplacementRejectedError, match="derive"):
            runtime.step()
        after = {
            name: (name in entering.__dict__, entering.__dict__.get(name))
            for name in ("comparator", "_default_component_provenance")
        }
        assert entering.comparator is None
        assert after == before
    finally:
        runtime.close()


def test_a_child_stopped_by_hard_max_fe_at_the_opening_retries() -> None:
    def run(fail: bool) -> tuple[Any, ...]:
        state: dict[str, Any] = {}
        first = Optimizer(
            strategy=Strategy(n=2),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(10),
            problem=_problem(2).derive(hard_max_fe=2),
        )
        second = Optimizer(
            strategy=Strategy(n=2),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(10),
            problem=_problem(2).derive(hard_max_fe=2),
        )
        root = _Parent(first, second, state)
        runtime = _runtime_configured(root, _problem(1), ScriptedEvaluator(), seed=11)
        try:
            runtime.step()
            runtime.step()
            if fail:
                before = first.observation
                state["after_first"] = True
                with pytest.raises(RuntimeError, match="first"):
                    runtime.step()
                assert first.observation is before
                assert first.observation.finish_reason is None
                first_state = runtime._optimizations[first.observation.position]
                assert first_state._stop_cause is None
                assert not first_state._finished
            _run_until_finished(runtime)
            assert first.observation.finish_reason == "hard_max_fe"
            assert second.observation.finish_reason == "hard_max_fe"
            return (
                first.observation.fe,
                second.observation.fe,
                first.observation.archive.get_array("x")[
                    : len(first.observation.archive)
                ].tolist(),
                second.observation.archive.get_array("x")[
                    : len(second.observation.archive)
                ].tolist(),
                runtime.ledger.charged,
            )
        finally:
            runtime.close()

    assert run(False) == run(True)


def test_a_failed_attempt_after_a_physical_retry_sees_the_first_attempt_counts() -> (
    None
):
    state: dict[str, Any] = {}
    first = Optimizer(
        strategy=Strategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(2),
        problem=_problem(2).derive(hard_max_fe=50),
    )
    second = Optimizer(
        strategy=Strategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(2),
        problem=_problem(2).derive(hard_max_fe=50),
    )
    root = _Parent(first, second, state)
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("fail", 0)]
    runtime = _runtime_configured(root, _problem(1), evaluator, seed=12, retry_limit=1)
    seen: list[tuple[Any, tuple[int, int, int | None]]] = []
    try:
        runtime.callbacks.register(
            InitialEvaluationStartEvent,
            lambda event: seen.append(
                (
                    event_context(event).position,
                    (
                        event_context(event).step,
                        event_context(event).fe,
                        event_context(event).remaining_fe,
                    ),
                )
            ),
        )
        runtime.step()
        state["after_first"] = True
        with pytest.raises(RuntimeError, match="first"):
            runtime.step()
        _run_until_finished(runtime)
        position = first.observation.position
        child_events = [values for at, values in seen if at == position]
        assert child_events == [(0, 0, 50), (0, 0, 50)]
    finally:
        runtime.close()


def test_replacing_an_observed_optimizer_with_another_problem_does_not_collide() -> (
    None
):
    old = Optimizer(
        strategy=Strategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(2),
        problem=_problem(2),
    )
    second = Optimizer(
        strategy=Strategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        problem=_problem(2),
    )
    root = _Parent(old, second)
    runtime = _runtime_configured(
        root, _problem(1), ScriptedEvaluator(), seed=13, on_rejection="stop"
    )
    try:
        assert old.observation.step == 0
        position = runtime.tree.position_of(old)
        new_problem = _problem(2)
        new = Optimizer(
            strategy=Strategy(n=2),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(2),
            problem=new_problem,
        )
        runtime.request(ReplaceComponent(position, new))
        runtime.step()
        runtime.step()
        assert new.observation.position == position
        assert new.observation.fe == 2
        assert runtime.ledger.charged_for(new_problem) == 2
    finally:
        runtime.close()


def test_a_root_end_handler_failure_keeps_the_first_finish_reason() -> None:
    runtime = _runtime_configured(
        _Parent(
            Optimizer(
                strategy=Strategy(n=1),
                initializer=RandomInitializer(1, 1),
                termination=max_gen(2),
            ),
            Optimizer(
                strategy=Strategy(n=1),
                initializer=RandomInitializer(1, 1),
                termination=max_gen(2),
            ),
        ),
        _problem(1).derive(hard_max_fe=0),
        ScriptedEvaluator(),
        seed=14,
    )
    raised = {"once": True}

    def fail_start(event: Any) -> None:
        if raised["once"]:
            raised["once"] = False
            raise RuntimeError("start observer failed")

    try:
        runtime.callbacks.register(RunStartEvent, fail_start)
        with pytest.raises(RuntimeError, match="start observer failed"):
            runtime.step()
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "hard_max_fe"
        assert runtime.optimization._stop_cause == "hard_max_fe"
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "hard_max_fe"
    finally:
        runtime.close()


def test_refusal_of_a_failed_child_names_both_self_and_sibling() -> None:
    state: dict[str, Any] = {}

    class Failing(Strategy):
        def _propose(self, population, progress, limit):
            if not state.get("failed"):
                state["failed"] = True
                raise RuntimeError("child failed")
            return super()._propose(population, progress, limit)

    class Parent(_Parent):
        def propose(self, population, archive, pareto_archive, *, progress, limit):
            try:
                self.first.step_once()
            except RuntimeError:
                for child, key in ((self.first, "same"), (self.second, "sibling")):
                    try:
                        child.step_once()
                    except Exception as error:
                        state[key] = (type(error).__name__, str(error))
            return Proposal(candidates=population.empty_like())

    first = Optimizer(
        strategy=Failing(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
        problem=_problem(2),
    )
    second = Optimizer(
        strategy=Strategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
        problem=_problem(2),
    )
    root = Parent(first, second, state)
    runtime = _runtime_configured(root, _problem(1), ScriptedEvaluator(), seed=15)
    try:
        runtime.step()
        runtime.step()
        with pytest.raises(RuntimeError, match="child failed"):
            runtime.step()
        for key in ("same", "sibling"):
            kind, message = state[key]
            assert kind == "ConfigurationError"
            assert message.endswith("a child optimization already failed in this step")
    finally:
        runtime.close()
