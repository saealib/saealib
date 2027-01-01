"""Handing candidate rows to a child optimization."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any, ClassVar

import numpy as np
import pytest
from _support.composite_optimizers import RelayOptimizer, child_optimizer_and_strategy
from _support.driven_runtimes import open_relay_runtime
from _support.problems import callable_sphere_problem, weighted_permutation_problem
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_builders import (
    baseline_ga,
    genome_algorithm,
    individual_strategy,
)
from _support.strategy_nodes import ScriptedStrategy

import saealib.execution._driver as driver_module
from saealib import (
    PSO,
    RandomInitializer,
    SteadyStateStrategy,
    max_gen,
)
from saealib.callback import (
    ConfigurationCommittedEvent,
    PostEvaluationEvent,
    PostEvaluationRequestEvent,
)
from saealib.component import Component
from saealib.component.position import Position
from saealib.evaluator import ORIGIN_KIND_APPENDED_ROWS
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution._driver import _Runtime
from saealib.execution.driving import (
    Optimizer,
    Proposal,
    StepStatus,
)
from saealib.initializer import GenomeInitializer
from saealib.population import Population
from saealib.population.genome import DenseVectorBatch
from saealib.strategy.direct import DirectStrategy
from saealib.surrogate import RBFSurrogate
from saealib.surrogate.manager import GlobalSurrogateManager
from saealib.surrogate.rbf_kernel import GaussianKernel


def _rows(collection: Any, name: str) -> list[Any]:
    return np.asarray(collection.get_array(name)[: len(collection)]).tolist()


def _row_values(collection: Any, row: list[float]) -> np.ndarray:
    values = np.asarray(collection.get_array("x")[: len(collection)])
    matches = np.flatnonzero(np.all(values == np.asarray(row), axis=1))
    assert len(matches) == 1
    return matches[0]


def test_receive_evaluates_a_batch_with_the_child_problem_on_its_next_step() -> None:
    child, _ = child_optimizer_and_strategy(callable_sphere_problem(2))
    received = [[1.0, 2.0], [3.0, 4.0]]

    def action(target: Optimizer, step: int) -> None:
        if step == 2:
            target.receive(received)

    evaluator = ScriptedEvaluator()
    root = RelayOptimizer(child, action=action)
    with open_relay_runtime(root, callable_sphere_problem(1), evaluator) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert child.observation.fe == 2
        assert runtime.step() is StepStatus.ADVANCED
        assert child.observation.fe == 2 + len(received) + 2
        archive = child.observation.archive
        appended_ids = []
        for row in received:
            match = _row_values(archive, row)
            appended_ids.append(int(archive.get_array("id")[match]))
            assert float(archive.get_array("f")[match][0]) == float(
                np.sum(np.asarray(row) ** 2)
            )
        appended = [
            request
            for request in evaluator.submitted
            if request.metadata.get("origin_kind") == ORIGIN_KIND_APPENDED_ROWS
        ]
        assert len(appended) == 1
        assert appended[0].candidate_ids.tolist() == appended_ids


def test_receive_with_population_target_adds_each_row_once_to_both_collections() -> (
    None
):
    child, _ = child_optimizer_and_strategy(callable_sphere_problem(2))
    received = [1.0, 2.0]

    def action(target: Optimizer, step: int) -> None:
        if step == 2:
            target.receive(received, target="population")

    root = RelayOptimizer(child, action=action)
    with open_relay_runtime(root, callable_sphere_problem(1)) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        population = child.observation.population
        archive = child.observation.archive
        row = _row_values(population, received)
        candidate_id = int(population.get_array("id")[row])
        assert (
            int(archive.get_array("id")[: len(archive)].tolist().count(candidate_id))
            == 1
        )
        before = child.observation.fe
        assert before == 5
        assert runtime.step() is StepStatus.ADVANCED
        assert child.observation.fe == before + 2


def test_receive_accepts_a_single_candidate_and_a_two_dimensional_batch() -> None:
    child, _ = child_optimizer_and_strategy(callable_sphere_problem(2))

    def action(target: Optimizer, step: int) -> None:
        if step == 2:
            target.receive([1.0, 2.0])
        if step == 3:
            target.receive(np.asarray([[3.0, 4.0], [-5.0, 5.0]]))
            target.receive(DenseVectorBatch([[-1.0, -2.0]]))

    root = RelayOptimizer(child, action=action)
    with open_relay_runtime(root, callable_sphere_problem(1)) as runtime:
        for _ in range(5):
            runtime.step()
        archive = child.observation.archive
        for row in ([1.0, 2.0], [3.0, 4.0], [-5.0, 5.0], [-1.0, -2.0]):
            _row_values(archive, row)


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        ([1.0], "dimension mismatch"),
        (["a", 1.0], "not numeric"),
        ([float("nan"), 1.0], "out of bounds or non-finite"),
        ([50.0, 1.0], "out of bounds or non-finite"),
        ({"a": 1}, "not numeric"),
        ([[[1.0, 2.0]]], "2D array"),
    ],
)
def test_receive_refuses_bad_candidates_in_the_call_with_the_child_position(
    bad: Any, match: str
) -> None:
    child, _ = child_optimizer_and_strategy(callable_sphere_problem(2))
    errors: list[ValidationError] = []
    evaluator = ScriptedEvaluator()

    def action(target: Optimizer, step: int) -> None:
        if step != 2:
            return
        with pytest.raises(ValidationError, match=match) as raised:
            target.receive(bad)
        errors.append(raised.value)

    root = RelayOptimizer(child, action=action)
    with open_relay_runtime(root, callable_sphere_problem(1), evaluator) as runtime:
        for _ in range(3):
            runtime.step()
        assert errors
        assert str(child.observation.position) in str(errors[0])
        assert not any(
            request.metadata.get("origin_kind") == ORIGIN_KIND_APPENDED_ROWS
            for request in evaluator.submitted
        )
        assert child.observation.fe == 4


def test_receive_refuses_a_closed_population_only_for_the_population_target() -> None:
    class Closed(Component):
        _assumptions: ClassVar[dict[str, bool]] = {
            "population.accepts_injected_rows": False
        }

    child, strategy = child_optimizer_and_strategy(callable_sphere_problem(2))
    closed = Closed()
    strategy.extra = closed
    refused: list[ConfigurationError] = []

    def action(target: Optimizer, step: int) -> None:
        if step != 2:
            return
        try:
            target.receive([1.0, 2.0], target="population")
        except ConfigurationError as error:
            refused.append(error)
        target.receive([1.0, 2.0], target="archive")

    root = RelayOptimizer(child, action=action)
    with open_relay_runtime(root, callable_sphere_problem(1)) as runtime:
        for _ in range(3):
            runtime.step()
        assert len(refused) == 1
        assert refused[0].code == "optimization_takes_no_rows"
        assert refused[0].diagnostics[0].path == runtime.tree.position_of(closed)
        _row_values(child.observation.archive, [1.0, 2.0])
        assert child.observation.fe == 5


def test_receive_is_available_where_step_once_is_allowed() -> None:
    child, _ = child_optimizer_and_strategy(callable_sphere_problem(2))
    runtime_error: list[ConfigurationError] = []
    unbound, _ = child_optimizer_and_strategy(callable_sphere_problem(2))
    with pytest.raises(ConfigurationError, match="not bound"):
        unbound.receive([1.0, 2.0])

    def action(target: Optimizer, step: int) -> None:
        del target
        if step != 2:
            return
        with pytest.raises(ConfigurationError) as raised:
            root.receive([1.0, 2.0])
        runtime_error.append(raised.value)

    root = RelayOptimizer(child, action=action)
    with open_relay_runtime(root, callable_sphere_problem(1)) as runtime:
        with pytest.raises(ConfigurationError, match="root optimization"):
            root.receive([1.0, 2.0])
        with pytest.raises(ConfigurationError, match="itself, not from a callback"):
            child.receive([1.0, 2.0])
        runtime.step()
        runtime.step()
        runtime.step()
        assert runtime_error
        assert runtime_error[0].code == "runtime_reentered"


def test_receive_works_for_a_child_inside_a_child() -> None:
    grandchild, _ = child_optimizer_and_strategy(callable_sphere_problem(2), n=1)

    class Middle(Optimizer):
        _required_children = ()

        def __init__(self, inner: Optimizer) -> None:
            super().__init__(strategy=None, initializer=None, termination=max_gen(3))
            self.inner = inner

        def initialize(self, population, archive, pareto_archive, *, limit):
            return Proposal(candidates=population.empty_like())

        def propose(self, population, archive, pareto_archive, *, limit):
            if self.progress.step == 1:
                self.inner.receive([1.0, 2.0], target="population")
            self.inner.step_once()
            return Proposal(candidates=population.empty_like())

        def apply_results(self, results, population, archive, pareto_archive):
            pass
            return population

        def should_stop(self, observation: Any) -> bool:
            return self.inner.observation.finish_reason is not None

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    middle = Middle(grandchild)
    root = RelayOptimizer(middle)
    with open_relay_runtime(root, callable_sphere_problem(1)) as runtime:
        for _ in range(4):
            runtime.step()
        assert grandchild.observation.fe > 0
        _row_values(grandchild.observation.population, [1.0, 2.0])


def test_receive_from_a_sibling_is_refused() -> None:
    errors: list[ConfigurationError] = []

    class Reaching(ScriptedStrategy):
        def __init__(self, reach: Callable[[], None]) -> None:
            super().__init__(n=1)
            self.reach = reach

        def propose(self, population, archive, *, limit, comparator=None):
            if self.progress.step == 1:
                try:
                    self.reach()
                except ConfigurationError as error:
                    errors.append(error)
            return super().propose(
                population,
                archive,
                limit=limit,
                comparator=comparator,
            )

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    class Two(Optimizer):
        _required_children = ()

        def __init__(self, first: Optimizer, second: Optimizer) -> None:
            super().__init__(strategy=None, initializer=None, termination=None)
            self.first = first
            self.second = second

        def initialize(self, population, archive, pareto_archive, *, limit):
            return Proposal(candidates=population.empty_like())

        def propose(self, population, archive, pareto_archive, *, limit):
            self.first.step_once()
            self.second.step_once()
            return Proposal(candidates=population.empty_like())

        def apply_results(self, results, population, archive, pareto_archive):
            pass
            return population

        def should_stop(self, observation: Any) -> bool:
            return all(
                item.observation.finish_reason is not None
                for item in (self.first, self.second)
            )

    second = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        problem=callable_sphere_problem(2),
    )
    first = Optimizer(
        strategy=Reaching(lambda: second.receive([1.0, 2.0])),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        problem=callable_sphere_problem(2),
    )
    evaluator = ScriptedEvaluator()
    with open_relay_runtime(
        Two(first, second), callable_sphere_problem(1), evaluator
    ) as runtime:
        while runtime.step() is not StepStatus.FINISHED:
            pass
        assert any("not below the calling" in str(error) for error in errors)
        assert not any(
            request.metadata.get("origin_kind") == ORIGIN_KIND_APPENDED_ROWS
            for request in evaluator.submitted
        )


def test_received_rows_wait_across_parent_steps_until_the_child_steps() -> None:
    child, _ = child_optimizer_and_strategy(callable_sphere_problem(2))
    received = [1.0, 2.0]

    def action(target: Optimizer, step: int) -> None:
        if step == 2:
            target.receive(received)

    class Patient(RelayOptimizer):
        def propose(self, population, archive, pareto_archive, *, limit):
            if self.progress.step == 2:
                self.step_child = False
            elif self.progress.step == 4:
                self.step_child = True
            return super().propose(
                population,
                archive,
                pareto_archive,
                limit=limit,
            )

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    root = Patient(child, action=action)
    with open_relay_runtime(root, callable_sphere_problem(1)) as runtime:
        runtime.step()
        runtime.step()
        runtime.step()
        runtime.step()
        assert child.observation.fe == 2
        runtime.step()
        assert child.observation.fe == 5
        _row_values(child.observation.archive, received)


def test_retry_reuses_a_row_queued_before_the_failed_step() -> None:
    def run(fail_after_step: bool) -> tuple[Any, ...]:
        child, _ = child_optimizer_and_strategy(
            callable_sphere_problem(2), n=2, termination=max_gen(4)
        )
        received = [1.0, 2.0]
        armed = {"receive": True, "fail": fail_after_step}

        def action(target: Optimizer, step: int) -> None:
            if step == 2 and armed["receive"]:
                armed["receive"] = False
                target.receive(received, target="population")

        def after_step(step: int) -> None:
            if armed["fail"] and step == 3:
                armed["fail"] = False
                raise RuntimeError("after reused evaluation")

        class Delayed(RelayOptimizer):
            def propose(self, population, archive, pareto_archive, *, limit):
                self.step_child = self.progress.step != 2
                return super().propose(
                    population,
                    archive,
                    pareto_archive,
                    limit=limit,
                )

            reads = (
                "progress.step",
                "progress.fe",
                "progress.gen",
                "progress.decision_count",
            )

        parent = Delayed(child, action=action, after_step=after_step)
        evaluator = ScriptedEvaluator()
        events: list[Any] = []
        with open_relay_runtime(
            parent, callable_sphere_problem(1), evaluator, seed=3
        ) as runtime:
            runtime.callbacks.register(PostEvaluationRequestEvent, events.append)
            assert runtime.step() is StepStatus.ADVANCED
            assert runtime.step() is StepStatus.ADVANCED
            assert runtime.step() is StepStatus.ADVANCED
            assert child.observation.fe == 2
            if fail_after_step:
                with pytest.raises(RuntimeError, match="reused evaluation"):
                    runtime.step()
            else:
                assert runtime.step() is StepStatus.ADVANCED
            while runtime.step() is not StepStatus.FINISHED:
                pass
            return _failure_snapshot(runtime, child, evaluator, events)

    assert run(True) == run(False)


def test_received_rows_are_dropped_when_the_child_stops_without_evaluating() -> None:
    child, _ = child_optimizer_and_strategy(
        callable_sphere_problem(2), n=1, termination=max_gen(1)
    )
    received = [1.0, 2.0]
    child_state: list[Any] = []

    def action(target: Optimizer, step: int) -> None:
        if step == 3:
            target.receive(received)

    evaluator = ScriptedEvaluator()
    root = RelayOptimizer(child, action=action)
    with open_relay_runtime(root, callable_sphere_problem(1), evaluator) as runtime:
        runtime.step()
        runtime.step()
        runtime.step()
        child_state.append(runtime._optimizations[child.observation.position])
        assert child_state[0]._rows == []
        submitted = len(evaluator.submitted)
        while runtime.step() is not StepStatus.FINISHED:
            pass
        assert len(evaluator.submitted) == submitted
        assert child.observation.fe == 2
        assert child_state[0]._rows == []


def test_receive_over_the_remaining_budget_drops_before_allocating() -> None:
    child, _ = child_optimizer_and_strategy(
        callable_sphere_problem(2, hard_max_fe=3), n=1, termination=max_gen(4)
    )
    received = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
    evaluator = ScriptedEvaluator()

    def action(target: Optimizer, step: int) -> None:
        if step == 2:
            target.receive(received)

    root = RelayOptimizer(child, action=action)
    with open_relay_runtime(root, callable_sphere_problem(1), evaluator) as runtime:
        runtime.step()
        runtime.step()
        with pytest.warns(RuntimeWarning, match="needs more than the remaining"):
            runtime.step()
        assert not any(
            request.metadata.get("origin_kind") == ORIGIN_KIND_APPENDED_ROWS
            for request in evaluator.submitted
        )
        assert child.observation.fe == 2
        assert len(child.observation.archive) == 2


@pytest.mark.parametrize("target", ["archive", "population"])
def test_receive_using_the_last_budget_takes_the_row_and_finishes(
    target: str,
) -> None:
    child, _ = child_optimizer_and_strategy(
        callable_sphere_problem(2, hard_max_fe=2), n=1, termination=max_gen(4)
    )
    events: list[Any] = []

    def action(target_optimizer: Optimizer, step: int) -> None:
        if step == 2:
            target_optimizer.receive([1.0, 2.0], target=target)

    root = RelayOptimizer(child, action=action)
    with open_relay_runtime(root, callable_sphere_problem(1)) as runtime:
        runtime.callbacks.register(PostEvaluationRequestEvent, events.append)
        runtime.step()
        runtime.step()
        assert runtime.step() is StepStatus.ADVANCED
        assert child.observation.fe == 2
        assert child.observation.finish_reason == "hard_max_fe"
        assert child.observation.step == 1
        assert [1.0, 2.0] in _rows(child.observation.archive, "x")
        if target == "population":
            assert [1.0, 2.0] in _rows(child.observation.population, "x")
        appended = [
            event for event in events if event.origin_kind == ORIGIN_KIND_APPENDED_ROWS
        ]
        assert len(appended) == 1
        assert appended[0].size == 1


def test_receive_reports_the_request_event_at_the_child_position_once() -> None:
    child, _ = child_optimizer_and_strategy(callable_sphere_problem(2))
    events: list[Any] = []
    committed: list[Any] = []

    def action(target: Optimizer, step: int) -> None:
        if step == 2:
            target.receive([1.0, 2.0], target="population")

    root = RelayOptimizer(child, action=action)
    with open_relay_runtime(root, callable_sphere_problem(1)) as runtime:
        runtime.callbacks.register(PostEvaluationRequestEvent, events.append)
        runtime.callbacks.register(ConfigurationCommittedEvent, committed.append)
        for _ in range(3):
            runtime.step()
        appended = [
            event for event in events if event.origin_kind == ORIGIN_KIND_APPENDED_ROWS
        ]
        assert len(appended) == 1
        assert appended[0].ctx.position == child.observation.position
        assert appended[0].size == 1
        assert committed == []


class _FailCollectOnce(ScriptedEvaluator):
    def __init__(self, error: BaseException) -> None:
        super().__init__()
        self.error = error
        self.armed = False

    def collect(self, handle: Any, *, wait: bool = True) -> Any:
        if self.armed:
            self.armed = False
            raise self.error
        return super().collect(handle, wait=wait)


def _failure_snapshot(
    runtime: _Runtime,
    child: Optimizer,
    evaluator: ScriptedEvaluator,
    events: list[Any],
) -> tuple[Any, ...]:
    observation = child.observation
    return (
        observation.step,
        observation.gen,
        observation.fe,
        observation.finish_reason,
        _rows(observation.population, "id"),
        _rows(observation.population, "x"),
        _rows(observation.population, "f"),
        _rows(observation.archive, "id"),
        _rows(observation.archive, "x"),
        _rows(observation.archive, "f"),
        [
            (
                int(request.request_id),
                request.candidate_ids.tolist(),
                request.metadata.get("origin_kind"),
            )
            for request in evaluator.submitted
        ],
        [
            (
                int(event.origin_kind),
                str(event.ctx.position),
                event.candidate_ids.tolist(),
                int(event.size),
            )
            for event in events
        ],
    )


def _receive_failure_run(
    point: str | None,
    monkeypatch: pytest.MonkeyPatch,
    *,
    hard_max_fe: int | None = None,
) -> tuple[Any, ...]:
    child, strategy = child_optimizer_and_strategy(
        callable_sphere_problem(2, hard_max_fe=hard_max_fe), n=2, termination=max_gen(4)
    )
    received = [1.0, 2.0]
    evaluator = _FailCollectOnce(RuntimeError("collect failed"))
    events: list[Any] = []
    armed = {
        "receive": point == "after_receive",
        "append": point == "intake",
        "evaluation": point == "evaluation",
        "after_step": point == "after_step",
    }
    original_append = driver_module._append_evaluated_rows
    if point == "intake":

        def failing_append(optimization: Any, trial: Any, requests: list[Any]) -> None:
            if armed["append"]:
                armed["append"] = False
                raise RuntimeError("intake failed")
            original_append(optimization, trial, requests)

        monkeypatch.setattr(driver_module, "_append_evaluated_rows", failing_append)
    if point == "propose":
        strategy.fail_on_call[1] = RuntimeError("proposal failed")
    if point == "apply":
        strategy.fail_apply_on[1] = RuntimeError("application failed")
    if point == "publication":
        real = driver_module.OptimizationState
        failed = {"once": True}

        def building(**kwargs: Any) -> Any:
            if (
                failed["once"]
                and kwargs.get("position") == Position.root()
                and kwargs.get("step") == 2
            ):
                failed["once"] = False
                raise RuntimeError("publication failed")
            return real(**kwargs)

        monkeypatch.setattr(driver_module, "OptimizationState", building)

    def action(target: Optimizer, step: int) -> None:
        if step != 2:
            return
        target.receive(received, target="population")
        if armed["receive"]:
            armed["receive"] = False
            raise RuntimeError("after receive")
        if armed["evaluation"]:
            armed["evaluation"] = False
            evaluator.armed = True

    def after_step(step: int) -> None:
        if armed["after_step"] and step == 2:
            armed["after_step"] = False
            raise RuntimeError("after child step")

    root = RelayOptimizer(child, action=action, after_step=after_step)
    with open_relay_runtime(
        root, callable_sphere_problem(1), evaluator, seed=2
    ) as runtime:
        runtime.callbacks.register(PostEvaluationRequestEvent, events.append)
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        if point is not None:
            with pytest.raises(RuntimeError):
                runtime.step()
        else:
            assert runtime.step() is StepStatus.ADVANCED
        while runtime.step() is not StepStatus.FINISHED:
            pass
        return _failure_snapshot(runtime, child, evaluator, events)


@pytest.mark.parametrize(
    "point",
    [
        None,
        "after_receive",
        "evaluation",
        "intake",
        "propose",
        "apply",
        "after_step",
        "publication",
    ],
)
def test_receive_failure_at_each_point_retries_like_the_uninterrupted_run(
    point: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = _receive_failure_run(None, monkeypatch)
    assert _receive_failure_run(point, monkeypatch) == expected


@pytest.mark.parametrize(
    ("point", "hard_max_fe"),
    [
        ("after_receive", 3),
        ("evaluation", 3),
        ("intake", 3),
        ("propose", 4),
        ("apply", 5),
        ("after_step", 5),
        ("publication", 5),
    ],
)
def test_receive_failure_at_each_point_retries_under_a_tight_budget(
    point: str, hard_max_fe: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        expected = _receive_failure_run(None, monkeypatch, hard_max_fe=hard_max_fe)
        actual = _receive_failure_run(point, monkeypatch, hard_max_fe=hard_max_fe)
    assert actual == expected
    assert not any(
        "needs more than the remaining" in str(item.message) for item in caught
    )


def test_a_retry_reuses_one_row_and_evaluates_another_under_a_tight_budget() -> None:
    problem = callable_sphere_problem(2, hard_max_fe=6)
    child, _ = child_optimizer_and_strategy(problem, n=1, termination=max_gen(4))
    reused = [[1.0, 2.0], [0.25, -0.5]]
    replaced = [[0.5, 0.5]]
    added = [[0.75, -0.25]]
    state = {"attempts": 0}
    events: list[Any] = []

    def action(target: Optimizer, step: int) -> None:
        if step != 2:
            return
        state["attempts"] += 1
        target.receive(reused, target="population")
        target.receive(
            replaced if state["attempts"] == 1 else added, target="population"
        )

    def after_step(step: int) -> None:
        if step == 2 and state["attempts"] == 1:
            raise RuntimeError("failed after the first child step")

    root = RelayOptimizer(child, action=action, after_step=after_step)
    evaluator = ScriptedEvaluator()
    with open_relay_runtime(
        root, callable_sphere_problem(1), evaluator, seed=4
    ) as runtime:
        runtime.callbacks.register(PostEvaluationRequestEvent, events.append)
        runtime.step()
        runtime.step()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            allocated = runtime.allocator.next_value
            with pytest.raises(RuntimeError, match="first child step"):
                runtime.step()
            assert runtime.allocator.next_value == allocated
            while runtime.step() is not StepStatus.FINISHED:
                pass
        assert not any(
            "needs more than the remaining" in str(item.message) for item in caught
        )
        assert runtime.ledger.charged_for(problem) <= 6
        archive_x = _rows(child.observation.archive, "x")
        for row in (*reused, *added):
            assert row in archive_x
        assert replaced[0] not in archive_x
        appended = [
            request.candidate_ids.tolist()
            for request in evaluator.submitted
            if request.metadata.get("origin_kind") == ORIGIN_KIND_APPENDED_ROWS
        ]
        assert len(appended) == 3


@pytest.mark.parametrize("failure", ["before the child stepped", "child proposal"])
def test_new_rows_between_a_failed_attempt_and_its_retry_are_taken(
    failure: str,
) -> None:
    problem = callable_sphere_problem(2, hard_max_fe=2)
    child, strategy = child_optimizer_and_strategy(problem, n=1, termination=max_gen(4))
    new_row = [0.25, -0.5]
    state = {"attempts": 0}

    def action(target: Optimizer, step: int) -> None:
        if step != 2:
            return
        state["attempts"] += 1
        if state["attempts"] > 1:
            target.receive(new_row, target="population")
        elif failure == "child proposal":
            strategy.fail_on_call[len(strategy.attempts) + 1] = RuntimeError(failure)
        else:
            raise RuntimeError(failure)

    root = RelayOptimizer(child, action=action)
    with open_relay_runtime(root, callable_sphere_problem(1), seed=5) as runtime:
        runtime.step()
        runtime.step()
        with pytest.raises(RuntimeError, match=failure):
            runtime.step()
        while runtime.step() is not StepStatus.FINISHED:
            pass
        assert child.observation.fe == 2
        assert child.observation.finish_reason == "hard_max_fe"
        assert new_row in _rows(child.observation.archive, "x")
        assert new_row in _rows(child.observation.population, "x")


def test_a_retry_that_requests_other_rows_respects_the_hard_budget() -> None:
    problem = callable_sphere_problem(2, hard_max_fe=3)
    child, _ = child_optimizer_and_strategy(problem, n=1, termination=max_gen(4))
    received = {"rows": [[0.1, 0.2], [0.3, 0.4]]}
    attempts = {"n": 0}

    def action(target: Optimizer, step: int) -> None:
        if step != 2:
            return
        attempts["n"] += 1
        if attempts["n"] == 1:
            target.receive(received["rows"], target="population")
        else:
            target.receive([[0.5, 0.6], [0.7, 0.8]], target="population")

    def after_step(step: int) -> None:
        if step == 2 and attempts["n"] == 1:
            raise RuntimeError("failed after the first attempt")

    root = RelayOptimizer(child, action=action, after_step=after_step)
    with open_relay_runtime(root, callable_sphere_problem(1)) as runtime:
        runtime.step()
        runtime.step()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(RuntimeError, match="first attempt"):
                runtime.step()
            while runtime.step() is not StepStatus.FINISHED:
                pass
        assert any(
            "needs more than the remaining" in str(item.message) for item in caught
        )
        assert runtime.ledger.charged_for(problem) <= 3
        archive_x = _rows(child.observation.archive, "x")
        assert [0.5, 0.6] not in archive_x
        assert [0.7, 0.8] not in archive_x


def test_ga_receiver_keeps_the_received_row_as_a_member_of_its_population() -> None:
    problem = callable_sphere_problem(2)
    strategy = DirectStrategy(n_offspring=4, algorithm=baseline_ga(problem))
    child = Optimizer(
        strategy=strategy,
        initializer=RandomInitializer(4, 4),
        termination=max_gen(3),
        problem=problem,
    )
    received = [1.0, 2.0]

    def action(target: Optimizer, step: int) -> None:
        if step == 2:
            target.receive(received, target="population")

    root = RelayOptimizer(child, action=action)
    with open_relay_runtime(root, callable_sphere_problem(1)) as runtime:
        for _ in range(3):
            runtime.step()
        assert len(child.observation.population) == 5
        _row_values(child.observation.population, received)
        _row_values(child.observation.archive, received)
        runtime.step()
        assert len(child.observation.population) == 5
        _row_values(child.observation.population, received)


def test_pso_receiver_initialises_the_personal_best_of_the_received_row() -> None:
    problem = callable_sphere_problem(2)
    base = PSO()
    algorithm = type(base)(w=base.w, c1=base.c1, c2=base.c2, v_max=base.v_max)
    child = Optimizer(
        strategy=DirectStrategy(n_offspring=4, algorithm=algorithm),
        initializer=RandomInitializer(4, 4),
        termination=max_gen(3),
        problem=problem,
    )
    received = [1.0, 2.0]

    def action(target: Optimizer, step: int) -> None:
        if step == 2:
            target.receive(received, target="population")

    root = RelayOptimizer(child, action=action)
    with open_relay_runtime(root, callable_sphere_problem(1)) as runtime:
        for _ in range(3):
            runtime.step()
        population = child.observation.population
        row = _row_values(population, received)
        assert len(population) == 5
        assert _rows(population, "pbest_x")[row] == received
        assert _rows(population, "pbest_f")[row] == [float(np.sum(np.square(received)))]
        runtime.step()
        next_population = child.observation.population
        next_x = np.asarray(_rows(next_population, "pbest_x"), dtype=float)
        next_f = np.asarray(_rows(next_population, "pbest_f"), dtype=float)
        assert len(next_x) == 5
        np.testing.assert_allclose(
            np.sum(next_x**2, axis=1)[:, None], next_f, rtol=1e-12, atol=1e-12
        )
        assert float(next_f.min()) <= float(np.sum(np.square(received)))


def test_surrogate_receiver_includes_the_received_row_in_its_next_fit() -> None:
    class RecordingRBF(RBFSurrogate):
        default_transform: ClassVar = {"x": None}

        def __init__(self) -> None:
            super().__init__(GaussianKernel())
            self.train_x: list[np.ndarray] = []

        def fit(self, train_x: Any, train_y: Any) -> Any:
            self.train_x.append(np.array(train_x, dtype=float, copy=True))
            return super().fit(train_x, train_y)

    problem = callable_sphere_problem(2)
    surrogate = RecordingRBF()
    manager = GlobalSurrogateManager(surrogate)
    strategy = individual_strategy(
        problem, algorithm=baseline_ga(problem), manager=manager
    )
    child = Optimizer(
        strategy=strategy,
        initializer=RandomInitializer(4, 4),
        termination=max_gen(3),
        problem=problem,
    )
    received = [1.0, 2.0]

    def action(target: Optimizer, step: int) -> None:
        if step == 2:
            target.receive(received, target="population")

    root = RelayOptimizer(child, action=action)
    with open_relay_runtime(root, callable_sphere_problem(1)) as runtime:
        for _ in range(3):
            runtime.step()
        assert len(child.observation.population) == 5
        _row_values(child.observation.population, received)
        _row_values(child.observation.archive, received)
        fitted = surrogate.train_x[-1]
        assert np.any(np.all(fitted == np.asarray(received), axis=1))


def test_steady_state_receiver_takes_the_received_row_without_refilling() -> None:
    problem = callable_sphere_problem(2)
    strategy = SteadyStateStrategy(algorithm=baseline_ga(problem))
    child = Optimizer(
        strategy=strategy,
        initializer=RandomInitializer(4, 4),
        termination=max_gen(3),
        problem=problem,
    )
    received = [1.0, 2.0]

    def action(target: Optimizer, step: int) -> None:
        if step == 2:
            target.receive(received, target="population")

    root = RelayOptimizer(child, action=action)
    with open_relay_runtime(root, callable_sphere_problem(1)) as runtime:
        for _ in range(3):
            runtime.step()
        assert len(child.observation.population) == 5
        _row_values(child.observation.population, received)
        _row_values(child.observation.archive, received)
        runtime.step()
        _row_values(child.observation.population, received)


def test_a_child_that_finishes_keeps_the_step_it_published_last() -> None:
    child, _ = child_optimizer_and_strategy(
        callable_sphere_problem(2), termination=max_gen(2)
    )
    root = RelayOptimizer(child)
    with open_relay_runtime(root, callable_sphere_problem(1)) as runtime:
        steps = []
        while child.observation.finish_reason is None:
            runtime.step()
            steps.append(child.observation.step)
        assert steps == [0, 0, 1, 2, 2]


def test_a_received_row_is_reported_before_the_results_of_the_step() -> None:
    child, _ = child_optimizer_and_strategy(callable_sphere_problem(2))
    seen: list[Any] = []

    def action(target: Optimizer, step: int) -> None:
        if step == 2:
            target.receive([1.0, 2.0])

    root = RelayOptimizer(child, action=action)
    with open_relay_runtime(root, callable_sphere_problem(1)) as runtime:
        runtime.step()
        runtime.step()
        runtime.callbacks.register(
            PostEvaluationRequestEvent, lambda event: seen.append(event.origin_kind)
        )
        runtime.callbacks.register(
            PostEvaluationEvent, lambda event: seen.append("results")
        )
        runtime.step()
    assert seen == [ORIGIN_KIND_APPENDED_ROWS, "results", 0]


def test_a_permutation_receiver_breeds_from_a_population_of_odd_size() -> None:
    problem = weighted_permutation_problem()
    child = Optimizer(
        strategy=DirectStrategy(n_offspring=None, algorithm=genome_algorithm(problem)),
        initializer=GenomeInitializer(4, 4),
        termination=max_gen(3),
        problem=problem,
    )

    def action(target: Optimizer, step: int) -> None:
        if step == 2:
            target.receive(list(range(7)), target="population")

    root = RelayOptimizer(child, action=action)
    with open_relay_runtime(root, callable_sphere_problem(1)) as runtime:
        for _ in range(4):
            runtime.step()
        assert child.observation.gen == 2
        assert child.observation.fe == 4 + 1 + 5 + 5


def test_receive_warns_when_a_received_row_repeats_an_archived_point(
    checked_runtime,
) -> None:
    from _support.strategy_builders import baseline_ga

    from saealib import DirectStrategy, Problem, max_fe
    from saealib.initializer import Initializer

    calls = [0]

    def objective(x):
        calls[0] += 1
        return np.array([float(x[0]) + (10.0 if calls[0] > 5 else 0.0)])

    problem = Problem(
        objective,
        1,
        1,
        np.array([-1.0]),
        lb=[0.0],
        ub=[1.0],
    )

    class Fixed(Initializer):
        def __init__(self, rows):
            self.rows = np.asarray(rows, dtype=float).reshape(-1, 1)

        def initial_candidates(self, population, archive, *, limit):
            del archive, limit
            candidates = population.empty_like(capacity=len(self.rows))
            candidates.extend({"x": self.rows})
            return candidates

    inner = Optimizer(
        strategy=DirectStrategy(1, algorithm=baseline_ga(problem)),
        initializer=Fixed([[0.1], [0.2], [0.3]]),
        termination=max_gen(5),
    )

    class Host(DirectStrategy):
        def __init__(self, algorithm, template, target):
            super().__init__(2, algorithm=algorithm)
            self.inner = template
            self.target = target

        def propose(self, population, archive, *, limit, comparator=None):
            del limit, comparator
            branch = self.branch(self.inner, key=0)
            branch.step_once()
            branch.receive(np.array([[0.1], [0.2]]), self.target)
            branch.step_once()
            return Proposal(candidates=population.empty_like(capacity=0), generations=1)

        def apply_results(
            self, results, population, archive, *, comparator=None
        ) -> Population:
            del results, archive, comparator
            return population

    optimizer = Optimizer(
        problem,
        strategy=Host(baseline_ga(problem), inner, "archive"),
        initializer=Fixed([[0.7], [0.8]]),
        termination=max_fe(6),
    )
    with (
        pytest.warns(
            RuntimeWarning,
            match=r"archive and result\(\) keep the first value, and a later "
            r"value may remain in the population$",
        ) as recorded,
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.run()
    assert len(recorded) == 1
