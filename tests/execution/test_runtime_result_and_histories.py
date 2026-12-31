"""Results and histories from the public Runtime."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pytest
from _support.sticky import StickyList, StickySet

from saealib import (
    DirectStrategy,
    Optimizer,
    Problem,
    RandomInitializer,
    Runtime,
    SerialEvaluator,
    max_gen,
    minimize,
)
from saealib.callback import (
    GenerationEndEvent,
    GenerationStartEvent,
    PostEvaluationRequestEvent,
    logging_generation,
)
from saealib.evaluators import EvaluationStatus
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution.driving import (
    Proposal,
    StepStatus,
)
from saealib.population import Population
from saealib.result import Result
from saealib.strategies import OptimizationStrategy

_STATUS_CODES = {
    EvaluationStatus.PENDING: 0,
    EvaluationStatus.RUNNING: 1,
    EvaluationStatus.PARTIAL: 2,
    EvaluationStatus.COMPLETED: 3,
    EvaluationStatus.FAILED: 4,
    EvaluationStatus.CANCELLED: 5,
}


def _problem() -> Problem:
    return Problem(
        func=lambda x: np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )


def _leaf(problem: Problem, generations: int = 1) -> Optimizer:
    return Optimizer(
        problem,
        strategy=DirectStrategy(),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(generations),
    )


class _ChildStepStrategy(OptimizationStrategy):
    requires_surrogate = False

    def __init__(
        self,
        child: Optimizer,
        template: Optimizer | None = None,
        failures: tuple[int, ...] = (),
    ) -> None:
        self.child = child
        self.template = template
        self.failures = StickySet(failures)
        self.branch_copies: list[Optimizer] = StickyList()
        self.branch_observations: list[Any] = StickyList()
        self.solve_results: list[Any] = StickyList()

    def propose(self, population, archive, *, limit, comparator=None):
        if self.progress.step >= 1:
            if self.child.observation.finish_reason is None:
                self.child.step_once()
            if self.progress.step in self.failures:
                self.failures.discard(self.progress.step)
                if self.template is not None:
                    solved = self.solve(
                        self.template,
                        key=f"failed-{self.progress.step}",
                        problem=_problem(),
                        evaluator=SerialEvaluator(),
                    )
                    self.solve_results.append(solved)
                raise RuntimeError("the step failed after the inner optimization")
            if self.template is not None and self.progress.step == 1:
                copy = self.branch(
                    self.template,
                    key="held",
                    problem=_problem(),
                    evaluator=SerialEvaluator(),
                )
                copy.step_once()
                self.branch_copies.append(copy)
                self.branch_observations.append(copy.observation)
                self.solve_results.append(
                    self.solve(
                        self.template,
                        key="solved",
                        problem=_problem(),
                        evaluator=SerialEvaluator(),
                    )
                )
        return Proposal(candidates=population.empty_like())

    def apply_results(self, results, population, archive, *, comparator=None):
        pass
        return population

    reads = ("progress.step", "progress.fe", "progress.gen", "progress.decision_count")


class _NestedStrategy(OptimizationStrategy):
    requires_surrogate = False

    def __init__(self, child: Optimizer) -> None:
        self.child = child

    def propose(self, population, archive, *, limit, comparator=None):
        if self.progress.step >= 1 and self.child.observation.finish_reason is None:
            self.child.step_once()
        return Proposal(candidates=population.empty_like())

    def apply_results(self, results, population, archive, *, comparator=None):
        pass
        return population

    reads = ("progress.step", "progress.fe", "progress.gen", "progress.decision_count")


class _CopyCallsStrategy(OptimizationStrategy):
    requires_surrogate = False

    def __init__(
        self,
        template: Optimizer,
        *,
        fail_step: int | None = None,
        fail_nested: bool = False,
    ) -> None:
        self.template = template
        self.fail_steps = StickySet() if fail_step is None else StickySet({fail_step})
        self.fail_nested = fail_nested
        self.run_step = 1
        self.branch_copies: list[Optimizer] = StickyList()
        self.branch_observations: list[Any] = StickyList()
        self.solve_results: list[Any] = StickyList()

    def _run_calls(self, step: int) -> None:
        copy = self.branch(
            self.template,
            key=f"k1-{step}",
            problem=_problem(),
            evaluator=SerialEvaluator(),
        )
        for _ in range(4):
            if copy.step_once() is StepStatus.FINISHED:
                break
        self.branch_copies.append(copy)
        self.branch_observations.append(copy.observation)
        self.solve_results.append(
            self.solve(
                self.template,
                key=f"k2-{step}",
                problem=_problem(),
                evaluator=SerialEvaluator(),
            )
        )
        self.solve_results.append(
            self.solve(
                self.template,
                key=f"k3-{step}",
                problem=_problem(),
                evaluator=SerialEvaluator(),
            )
        )

    def propose(self, population, archive, *, limit, comparator=None):
        if self.progress.step >= 1 and self.progress.step == self.run_step:
            if self.progress.step in self.fail_steps and self.fail_nested:
                self.fail_steps.discard(self.progress.step)
                self._run_calls(self.progress.step)
                raise RuntimeError("the step failed inside nested copies")
            self._run_calls(self.progress.step)
            if self.progress.step in self.fail_steps:
                self.fail_steps.discard(self.progress.step)
                raise RuntimeError("the step failed after nested copies")
        return Proposal(candidates=population.empty_like())

    def apply_results(self, results, population, archive, *, comparator=None):
        pass
        return population

    reads = ("progress.step", "progress.fe", "progress.gen", "progress.decision_count")


class _HolderStrategy(OptimizationStrategy):
    requires_surrogate = False

    def __init__(self, items: tuple[Optimizer, ...]) -> None:
        self.items = items

    def propose(self, population, archive, *, limit, comparator=None):
        return Proposal(candidates=population.empty_like())

    def apply_results(self, results, population, archive, *, comparator=None):
        pass
        return population


class _IslandsRoot(Optimizer):
    _required_children = ()

    def __init__(self, islands: tuple[Optimizer, ...]) -> None:
        super().__init__(
            _problem(),
            strategy=None,
            initializer=None,
            termination=max_gen(2),
        )
        self.islands = islands

    def initialize(self, population, archive, pareto_archive, *, limit):
        for island in self.islands:
            island.step_once()
        return Proposal(candidates=population.empty_like())

    def propose(self, population, archive, pareto_archive, *, limit):
        for island in self.islands:
            if island.observation.finish_reason is None:
                island.step_once()
        return Proposal(candidates=population.empty_like())

    def apply_results(self, results, population, archive, pareto_archive) -> Population:
        pass
        return population


def _entry_for(runtime: Runtime, position: str, *, key: Any = None) -> Any:
    matches = [
        entry
        for entry in runtime.histories
        if str(entry.position) == position and entry.key == key
    ]
    assert len(matches) == 1, [
        (str(entry.position), entry.step, entry.key) for entry in runtime.histories
    ]
    return matches[0]


def _record_count(runtime: Runtime) -> int:
    total = 0
    for entry in runtime.histories:
        for name in entry.history.enabled:
            columns = entry.history.channel(name)
            if columns:
                total += len(next(iter(columns.values())))
    return total


def _record_events(runtime: Runtime) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = StickyList([])

    def on_request(event: Any) -> None:
        ctx = event.ctx
        events.append(
            {
                "kind": "request",
                "position": str(ctx.position),
                "key": ctx.key,
                "request_id": int(event.request_id),
                "size": int(event.size),
                "status_code": _STATUS_CODES[event.status],
                "gen": int(ctx.gen),
                "fe": int(ctx.fe),
            }
        )

    def on_end(event: Any) -> None:
        ctx = event.ctx
        events.append(
            {
                "kind": "end",
                "position": str(ctx.position),
                "key": ctx.key,
                "gen": int(ctx.gen),
                "fe": int(ctx.fe),
            }
        )

    runtime.callbacks.register(PostEvaluationRequestEvent, on_request)
    runtime.callbacks.register(GenerationEndEvent, on_end)
    return events


def _assert_history_matches_events(entry: Any, events: list[dict[str, Any]]) -> None:
    identity = (str(entry.position), entry.key)
    requests = [
        event
        for event in events
        if event["kind"] == "request" and (event["position"], event["key"]) == identity
    ]
    ends = [
        event
        for event in events
        if event["kind"] == "end" and (event["position"], event["key"]) == identity
    ]
    summary = entry.history.channel("summary")
    expected_summary: list[tuple[int, int]] = []
    for event in events:
        if (event["position"], event["key"]) != identity or event["kind"] not in {
            "request",
            "end",
        }:
            continue
        pair = (event["gen"], event["fe"])
        if not expected_summary or expected_summary[-1] != pair:
            expected_summary.append(pair)
    assert (
        list(zip(summary["gen"].tolist(), summary["fe"].tolist())) == expected_summary
    )
    if ends:
        assert [(event["gen"], event["fe"]) for event in ends] == (
            expected_summary[-len(ends) :]
        )
    evaluation = entry.history.channel("evaluation")
    assert evaluation["request_id"].tolist() == [
        request["request_id"] for request in requests
    ]
    assert evaluation["size"].tolist() == [request["size"] for request in requests]
    assert evaluation["status_code"].tolist() == [
        request["status_code"] for request in requests
    ]
    assert evaluation["gen"].tolist() == [request["gen"] for request in requests]
    assert evaluation["sequence"].tolist() == [0] * len(requests)
    assert evaluation["attempt"].tolist() == [0] * len(requests)


def test_history_channels_forms_record_the_matched_optimizations() -> None:
    def islands() -> _IslandsRoot:
        return _IslandsRoot((_leaf(_problem()), _leaf(_problem())))

    sequence = islands()
    with sequence.create_runtime(seed=1, history_channels=("summary",)) as runtime:
        runtime.run()
        assert [str(entry.position) for entry in runtime.histories] == [""]
        assert runtime.histories[0].step is None
        assert runtime.histories[0].key is None
        assert runtime.histories[0].history.enabled == frozenset({"summary"})
        assert runtime.histories[0].history.channel("summary")["gen"].size > 0

    positioned = islands()
    with positioned.create_runtime(
        seed=1, history_channels={"islands[0]": ("summary",)}
    ) as runtime:
        runtime.run()
        assert [str(entry.position) for entry in runtime.histories] == ["islands[0]"]
        island = getattr(runtime.optimizer, "islands")[0]
        result = runtime.result(island)
        assert isinstance(result, Result)
        assert result.history is runtime.histories[0].history
        assert result.history.channel("summary")["gen"].size > 0
        positioned_result = runtime.result(positioned.islands[0])
        assert (
            positioned_result.f is not None
            and result.f is not None
            and positioned_result.f.tolist() == result.f.tolist()
        )

    patterned = islands()
    with patterned.create_runtime(
        seed=1, history_channels={re.compile(".*"): ("summary",)}
    ) as runtime:
        runtime.run()
        assert sorted(str(entry.position) for entry in runtime.histories) == [
            "",
            "islands[0]",
            "islands[1]",
        ]
        assert all(
            entry.history.enabled == frozenset({"summary"})
            for entry in runtime.histories
        )

    mixed = islands()
    with mixed.create_runtime(
        seed=1,
        history_channels={
            "": ("summary",),
            re.compile(".*"): ("summary", "front"),
        },
    ) as runtime:
        runtime.run()
        assert _entry_for(runtime, "").history.enabled == frozenset({"summary"})
        assert _entry_for(runtime, "islands[0]").history.enabled == frozenset(
            {"summary", "front"}
        )
        assert _entry_for(runtime, "islands[1]").history.enabled == frozenset(
            {"summary", "front"}
        )


def test_runtime_result_works_mid_run_and_after_the_run() -> None:
    optimizer = _leaf(_problem(), generations=3)
    with optimizer.create_runtime(
        seed=3, history_channels=("summary", "evaluation")
    ) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        mid = runtime.result()
        assert isinstance(mid, Result)
        observation = runtime.optimizer.observation
        assert (mid.fe, mid.gen) == (observation.fe, observation.gen)
        assert mid.history is _entry_for(runtime, "").history
        mid_rows = mid.history.channel("summary")["gen"].size

        runtime.run()
        final = runtime.result()
        assert final.gen > mid.gen
        assert final.history is mid.history
        assert final.history.channel("summary")["gen"].size > mid_rows
        np.testing.assert_array_equal(final.f, runtime.result(runtime.optimizer).f)


def test_runtime_result_resolves_component_held_and_original_optimizations() -> None:
    child = _leaf(_problem())
    strategy = _ChildStepStrategy(child)
    root = Optimizer(
        _problem(),
        strategy=strategy,
        initializer=RandomInitializer(2, 2),
        termination=max_gen(2),
    )
    with root.create_runtime(
        seed=5, history_channels={"strategy.child": ("summary", "evaluation")}
    ) as runtime:
        events = _record_events(runtime)
        runtime.run()
        held = runtime.result(runtime.optimizer.strategy.child)
        original = runtime.result(child)
        assert isinstance(held, Result)
        assert original.history is held.history
        np.testing.assert_array_equal(original.f, held.f)
        entry = _entry_for(runtime, "strategy.child")
        assert held.history is entry.history
        _assert_history_matches_events(entry, events)
        np.testing.assert_array_equal(runtime.result(root).f, runtime.result().f)

    islands = _IslandsRoot((_leaf(_problem()), _leaf(_problem())))
    with islands.create_runtime(seed=5) as runtime:
        runtime.run()
        with pytest.raises(ValidationError, match=r"runtime\.result\(child\)"):
            runtime.result()


def test_history_channels_errors_name_positions_and_patterns() -> None:
    child = _leaf(_problem())
    root = Optimizer(
        _problem(),
        strategy=_ChildStepStrategy(child),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(1),
    )
    with pytest.raises(ValidationError) as unused:
        root.create_runtime(seed=1, history_channels={"strategy.missing": ("summary",)})
    message = str(unused.value)
    assert "Cannot apply history_channels" in message
    assert "strategy.child" in message
    assert "strategy.missing" in message

    leaf = _leaf(_problem())
    with pytest.raises(ValidationError) as shadowed:
        leaf.create_runtime(
            seed=1,
            history_channels={"": ("summary",), re.compile(".*"): ("summary",)},
        )
    assert "no optimization uses" in str(shadowed.value)
    assert "re.compile" in str(shadowed.value)

    with pytest.raises(ValidationError, match=r"re\.compile"):
        leaf.create_runtime(seed=1, history_channels={".*": ("summary",)})
    with pytest.raises(ValidationError, match=r"re\.compile"):
        leaf.create_runtime(seed=1, history_channels=".*")


def test_runtime_result_refuses_non_run_and_branch_copy_optimizers() -> None:
    child = _leaf(_problem())
    template = _leaf(_problem())
    strategy = _ChildStepStrategy(child, template)
    root = Optimizer(
        _problem(),
        strategy=strategy,
        initializer=RandomInitializer(2, 2),
        termination=max_gen(2),
    )
    with root.create_runtime(
        seed=7, history_channels={"strategy.template": ("summary",)}
    ) as runtime:
        runtime.run()
        copy = runtime.optimizer.strategy.branch_copies[0]
        with pytest.raises(ConfigurationError, match=r"branch\(\)/solve\(\)"):
            runtime.result(copy)
        unrelated = _leaf(_problem())
        with pytest.raises(ConfigurationError, match=r"runtime\.optimizer"):
            runtime.result(unrelated)


def test_branch_and_solve_histories_are_kept_without_event_handlers() -> None:
    child = _leaf(_problem())
    template = _leaf(_problem(), generations=2)
    strategy = _ChildStepStrategy(child, template)
    root = Optimizer(
        _problem(),
        strategy=strategy,
        initializer=RandomInitializer(2, 2),
        termination=max_gen(2),
    )
    with root.create_runtime(
        seed=9, history_channels={"strategy.template": ("summary", "evaluation")}
    ) as runtime:
        runtime.callbacks.unregister(GenerationStartEvent, logging_generation)
        runtime.run()
        branches = [
            entry
            for entry in runtime.histories
            if str(entry.position) == "strategy.template"
        ]
        by_key = {entry.key: entry for entry in branches}
        assert set(by_key) == {"held", "solved"}
        for entry in by_key.values():
            assert entry.step == 1
            assert entry.history.channel("summary")["gen"].size > 0
            assert entry.history.channel("evaluation")["request_id"].size > 0
        assert runtime.optimizer.strategy.branch_observations[0].key == "held"
        assert runtime.optimizer.strategy.solve_results[0].key == "solved"
        assert runtime.optimizer.observation.key is None
        assert runtime.result().ctx.key is None


def test_child_branch_and_solve_histories_match_delivered_events() -> None:
    child = _leaf(_problem(), generations=2)
    template = _leaf(_problem(), generations=2)
    strategy = _ChildStepStrategy(child, template)
    root = Optimizer(
        _problem(),
        strategy=strategy,
        initializer=RandomInitializer(2, 2),
        termination=max_gen(2),
    )
    with root.create_runtime(
        seed=12,
        history_channels={
            "strategy.child": ("summary", "evaluation"),
            "strategy.template": ("summary", "evaluation"),
        },
    ) as runtime:
        events = _record_events(runtime)
        runtime.run()
        identities = {(str(entry.position), entry.key) for entry in runtime.histories}
        assert identities == {
            ("strategy.child", None),
            ("strategy.template", "held"),
            ("strategy.template", "solved"),
        }
        for entry in runtime.histories:
            _assert_history_matches_events(entry, events)


def test_branch_and_solve_copies_share_call_keys_and_steps_at_every_depth() -> None:
    nested = _leaf(_problem(), generations=2)
    template = Optimizer(
        _problem(),
        strategy=_NestedStrategy(nested),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(2),
    )
    strategy = _CopyCallsStrategy(template)
    root = Optimizer(
        _problem(),
        strategy=strategy,
        initializer=RandomInitializer(2, 2),
        termination=max_gen(2),
    )
    with root.create_runtime(
        seed=13,
        history_channels={
            "strategy.template": ("summary", "evaluation"),
            "strategy.template.strategy.child": ("summary", "evaluation"),
        },
    ) as runtime:
        events = _record_events(runtime)
        runtime.run()
        expected_keys = {"k1-1", "k2-1", "k3-1"}
        assert runtime.histories
        for entry in runtime.histories:
            assert entry.step == 1
            assert entry.key in expected_keys
            assert str(entry.position) in {
                "strategy.template",
                "strategy.template.strategy.child",
            }
        for position in (
            "strategy.template",
            "strategy.template.strategy.child",
        ):
            assert {
                entry.key
                for entry in runtime.histories
                if str(entry.position) == position
            } == expected_keys
        for entry in runtime.histories:
            _assert_history_matches_events(entry, events)
        assert runtime.optimizer.strategy.branch_observations[0].key == "k1-1"
        assert [result.key for result in runtime.optimizer.strategy.solve_results] == [
            "k2-1",
            "k3-1",
        ]
        inner_events = [
            event
            for event in events
            if event["position"] == "strategy.template.strategy.child"
        ]
        assert inner_events
        assert {event["key"] for event in inner_events} == expected_keys


def test_failed_outer_step_removes_nested_branch_histories_at_every_depth() -> None:
    nested = _leaf(_problem())
    template = Optimizer(
        _problem(),
        strategy=_NestedStrategy(nested),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(2),
    )
    strategy = _CopyCallsStrategy(template, fail_step=1, fail_nested=True)
    root = Optimizer(
        _problem(),
        strategy=strategy,
        initializer=RandomInitializer(2, 2),
        termination=max_gen(2),
    )
    with root.create_runtime(
        seed=14,
        history_channels={
            "strategy.template": ("summary",),
            "strategy.template.strategy.child": ("summary",),
        },
    ) as runtime:
        with pytest.raises(RuntimeError, match="failed inside nested copies"):
            for _ in range(5):
                runtime.step()
        assert runtime.histories == ()
        runtime.run()
        assert runtime.histories
        assert all(entry.step == 1 for entry in runtime.histories)
        assert {entry.key for entry in runtime.histories} == {"k1-1", "k2-1", "k3-1"}
        assert {str(entry.position) for entry in runtime.histories} == {
            "strategy.template",
            "strategy.template.strategy.child",
        }


@pytest.mark.parametrize("failure_step", [1, 2])
def test_failed_outer_step_leaves_no_history_records_and_retry_records_once(
    failure_step: int,
) -> None:
    child = _leaf(_problem(), generations=2)
    template = _leaf(_problem(), generations=2)
    strategy = _ChildStepStrategy(child, template, failures=(failure_step,))
    root = Optimizer(
        _problem(),
        strategy=strategy,
        initializer=RandomInitializer(2, 2),
        termination=max_gen(3),
    )
    with root.create_runtime(
        seed=11,
        history_channels={
            "strategy.child": ("summary", "evaluation"),
            "strategy.template": ("summary", "evaluation"),
        },
    ) as runtime:
        events = _record_events(runtime)
        for _ in range(failure_step):
            runtime.step()
        before = _record_count(runtime)
        with pytest.raises(RuntimeError, match="the step failed"):
            runtime.step()
        assert _record_count(runtime) == before
        assert not any(
            entry.key == f"failed-{failure_step}" for entry in runtime.histories
        )
        if failure_step == 1:
            assert runtime.histories == ()

        runtime.run()
        assert _record_count(runtime) > before
        assert not any(
            entry.key == f"failed-{failure_step}" for entry in runtime.histories
        )
        for entry in runtime.histories:
            _assert_history_matches_events(entry, events)
        child_entry = _entry_for(runtime, "strategy.child")
        request_ids = child_entry.history.channel("evaluation")["request_id"].tolist()
        assert len(request_ids) == len(set(request_ids))


def test_create_runtime_refuses_the_same_optimizer_placed_twice() -> None:
    child = _leaf(_problem())
    root = Optimizer(
        _problem(),
        strategy=_HolderStrategy((child, child)),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(1),
    )
    with pytest.raises(ConfigurationError, match="duplicate_component_placement"):
        root.create_runtime(seed=1)


def test_minimize_builds_its_result_through_runtime_result(monkeypatch) -> None:
    calls: list[Any] = []
    original = Runtime.result

    def recording(runtime, optimizer=None):
        calls.append(optimizer)
        return original(runtime, optimizer)

    monkeypatch.setattr(Runtime, "result", recording)
    result = minimize(
        _problem(),
        max_fe=10,
        seed=2,
        history_channels=("summary",),
        verbose=False,
    )
    assert calls == [None]
    assert isinstance(result, Result)
    assert result.history is not None
    np.testing.assert_array_equal(
        result.f,
        minimize(
            _problem(),
            max_fe=10,
            seed=2,
            verbose=False,
        ).f,
    )
