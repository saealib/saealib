"""Commit-point preparation for the optimization that owns each changed place."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.component_fixtures import ColumnSource, SlotComponent
from _support.composite_optimizers import ParentOptimizer
from _support.problems import repeated_objective_sphere_problem
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_nodes import ScriptedStrategy

from saealib import RandomInitializer, max_fe, max_gen
from saealib.callback import ConfigurationCommittedEvent
from saealib.component.parameters import runtime_parameters
from saealib.component.position import Position
from saealib.exceptions import ConfigurationError, ReplacementRejectedError
from saealib.execution._driver import _Runtime
from saealib.execution.commit import ReplaceComponent, SetParameter
from saealib.execution.driving import (
    Optimizer,
    Proposal,
    StepStatus,
)
from saealib.execution.transition import EvaluateRequest, Transition, TransitionContext
from saealib.feedback import (
    OBJECTIVE_SOURCE_CODES,
    SURROGATE,
)
from saealib.population import PopulationAttribute
from saealib.population.population import OBJECTIVE_SOURCE_COLUMN


class _Column(ColumnSource):
    def __init__(self, name: str, dtype: Any = np.float64, default: Any = 0.0) -> None:
        self.name = name
        self.dtype = dtype
        self.default = default

    def get_required_attrs(self, problem: Any) -> list[Any]:
        return [PopulationAttribute(self.name, self.dtype, (), default=self.default)]


@runtime_parameters("name")
class _TunableColumn(ColumnSource):
    def __init__(self) -> None:
        self.name = "first_column"

    def get_required_attrs(self, problem: Any) -> list[Any]:
        return [PopulationAttribute(self.name, np.float64, (), default=0.0)]


class _Ask(Transition):
    def __init__(self, ids: Any, *, fail: bool = False) -> None:
        self.ids = np.asarray(ids, dtype=np.int64)
        self.fail = fail
        self.contexts: list[TransitionContext] = []

    def apply(self, tctx: TransitionContext) -> Any:
        self.contexts.append(tctx)
        if self.fail:
            raise RuntimeError("child transition failed")
        yield EvaluateRequest(self.ids)


class _TransitionParent(Optimizer):
    def __init__(self, child: Optimizer) -> None:
        super().__init__(
            strategy=ScriptedStrategy(n=2),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(5),
        )
        self.first = child

    def initialize(self, population, archive, pareto_archive, *, progress, limit):
        self.first.step_once()
        return super().initialize(
            population, archive, pareto_archive, progress=progress, limit=limit
        )

    def propose(self, population, archive, pareto_archive, *, progress, limit):
        self.first.step_once()
        return super().propose(
            population, archive, pareto_archive, progress=progress, limit=limit
        )

    def apply_results(self, results, population, archive, pareto_archive, *, progress):
        return super().apply_results(
            results, population, archive, pareto_archive, progress=progress
        )


def _predicted(population: Any) -> np.ndarray:
    ids = np.asarray(
        population.get_array("id")[: len(population)], dtype=np.int64
    ).copy()
    population.update_array(
        OBJECTIVE_SOURCE_COLUMN,
        np.full(len(population), OBJECTIVE_SOURCE_CODES[SURROGATE], dtype=np.uint8),
    )
    return ids


def _true_ids(runtime: _Runtime, optimization: Any) -> set[int]:
    population = runtime._optimizations[
        optimization.observation.position
    ].published.population
    ids = np.asarray(population.get_array("id")[: len(population)]).tolist()
    codes = np.asarray(
        population.get_array(OBJECTIVE_SOURCE_COLUMN)[: len(population)]
    ).tolist()
    return {
        int(identifier)
        for identifier, code in zip(ids, codes, strict=True)
        if code == 0
    }


def test_root_and_child_transition_changes_are_published_together() -> None:
    child = Optimizer(
        strategy=ScriptedStrategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(5),
        problem=repeated_objective_sphere_problem(2),
    )
    root = _TransitionParent(child)
    root.strategy.extra = SlotComponent()
    child.strategy.extra = SlotComponent()
    runtime = _runtime_configured(
        root, repeated_objective_sphere_problem(2), ScriptedEvaluator(), seed=21
    )
    try:
        runtime.step()
        root_before = runtime.optimization.observation
        child_before = child.observation
        root_ids = _predicted(runtime.optimization.published.population)
        child_state = runtime._optimizations[child.observation.position]
        child_ids = _predicted(child_state.published.population)
        root_transition = _Ask(root_ids)
        child_transition = _Ask(child_ids)
        runtime.request(
            ReplaceComponent(
                runtime.tree.position_of(root.strategy.extra),
                SlotComponent(),
                root_transition,
            )
        )
        runtime.request(
            ReplaceComponent(
                runtime.tree.position_of(child.strategy.extra),
                SlotComponent(),
                child_transition,
            )
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert len(root_transition.contexts) == len(child_transition.contexts) == 1
        root_context = root_transition.contexts[0]
        child_context = child_transition.contexts[0]
        assert root_context.observation is root_before
        assert root_context.problem is runtime.optimization.problem
        assert child_context.observation is child_before
        assert child_context.problem is child_state.problem
        assert root_context.problem is not child_context.problem
        assert root_context.population is not child_context.population
        assert set(root_ids.tolist()) <= _true_ids(runtime, root)
        assert set(child_ids.tolist()) <= _true_ids(runtime, child)
    finally:
        runtime.close()


def test_a_refusal_of_the_second_optimization_prepares_nothing() -> None:
    child = Optimizer(
        strategy=ScriptedStrategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(5),
        problem=repeated_objective_sphere_problem(2),
    )
    root = _TransitionParent(child)
    root.strategy.extra = _Column("root_base")
    child.strategy.extra = _Column("score", np.float64, 0.0)
    runtime = _runtime_configured(
        root,
        repeated_objective_sphere_problem(2),
        ScriptedEvaluator(),
        seed=22,
        on_rejection="stop",
    )
    try:
        runtime.step()
        before_root = (
            runtime.optimization.observation,
            runtime.optimization.published,
            runtime.optimization._declared_names,
            runtime.configuration_version,
        )
        child_state = runtime._optimizations[child.observation.position]
        before_child = (
            child_state.observation,
            child_state.published,
            child_state._declared_names,
        )
        old_root_extra = root.strategy.extra
        old_child_extra = child.strategy.extra
        runtime.request(
            ReplaceComponent(
                runtime.tree.position_of(root.strategy.extra),
                _Column("root_added"),
            )
        )
        conflict = _Column("score", np.int64, 0)
        runtime.request(
            ReplaceComponent(runtime.tree.position_of(child.strategy.extra), conflict)
        )
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is True
        assert raised.value.diagnostics[0].code == "column_declaration_failed"
        assert raised.value.diagnostics[0].path == runtime.tree.position_of(
            old_child_extra
        )
        assert (
            runtime.optimization.observation,
            runtime.optimization.published,
            runtime.optimization._declared_names,
            runtime.configuration_version,
        ) == before_root
        assert (
            child_state.observation,
            child_state.published,
            child_state._declared_names,
        ) == before_child
        assert root.strategy.extra is old_root_extra
        assert child.strategy.extra is old_child_extra
    finally:
        runtime.close()


def test_a_failure_in_the_second_transition_keeps_the_first_evaluations() -> None:
    child = Optimizer(
        strategy=ScriptedStrategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(5),
        problem=repeated_objective_sphere_problem(2),
    )
    root = _TransitionParent(child)
    root.strategy.extra = SlotComponent()
    child.strategy.extra = SlotComponent()
    runtime = _runtime_configured(
        root,
        repeated_objective_sphere_problem(2),
        ScriptedEvaluator(),
        seed=23,
        on_rejection="stop",
    )
    events: list[Any] = []
    try:
        runtime.callbacks.register(ConfigurationCommittedEvent, events.append)
        runtime.step()
        version = runtime.configuration_version
        root_ids = _predicted(runtime.optimization.published.population)
        child_state = runtime._optimizations[child.observation.position]
        child_before = child_state.observation
        child_ids = _predicted(child_state.published.population)
        runtime.request(
            ReplaceComponent(
                runtime.tree.position_of(root.strategy.extra),
                SlotComponent(),
                _Ask(root_ids),
            )
        )
        runtime.request(
            ReplaceComponent(
                runtime.tree.position_of(child.strategy.extra),
                SlotComponent(),
                _Ask(child_ids, fail=True),
            )
        )
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is False
        assert isinstance(raised.value.__cause__, RuntimeError)
        assert runtime.fatal
        assert runtime.configuration_version == version
        assert events == []
        assert set(root_ids.tolist()) <= _true_ids(runtime, root)
        assert runtime.optimization.observation.fe == runtime.ledger.charged_for(
            runtime.optimization.problem
        )
        assert child_state.observation is child_before
        assert runtime.ledger.charged_for(child_state.problem) == 2
        assert runtime.ledger.outstanding() == 0
        assert runtime.ledger.holds == ()
    finally:
        runtime.close()


def test_a_child_observation_keeps_the_attempt_count_after_a_failed_step() -> None:
    child_problem = repeated_objective_sphere_problem(2).derive(hard_max_fe=50)
    child = Optimizer(
        strategy=ScriptedStrategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(5),
        problem=child_problem,
    )
    state: dict[str, Any] = {}

    class Parent(_TransitionParent):
        def propose(self, population, archive, pareto_archive, *, progress, limit):
            state["seen"].append(
                (
                    self.first.observation.fe,
                    self.first.observation.remaining_fe,
                    state["runtime"].ledger.charged_for(state["problem"]),
                )
            )
            if state.pop("fail", False):
                self.first.step_once()
                raise RuntimeError("parent failed after child")
            return super().propose(
                population, archive, pareto_archive, progress=progress, limit=limit
            )

    root = Parent(child)
    root.strategy.extra = SlotComponent()
    child.strategy.extra = _TunableColumn()
    runtime = _runtime_configured(
        root, repeated_objective_sphere_problem(2), ScriptedEvaluator(), seed=24
    )
    state["runtime"] = runtime
    state["problem"] = child_problem
    state["seen"] = []
    try:
        runtime.step()
        state["fail"] = True
        with pytest.raises(RuntimeError, match="parent failed"):
            runtime.step()
        runtime.request(
            SetParameter(
                runtime.tree.position_of(child.strategy.extra),
                "name",
                "second_column",
            )
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert state["seen"][0][0] == state["seen"][1][0] == 2
        assert state["seen"][0][1] == state["seen"][1][1] == 48
        assert state["seen"][0][2] == 2
        assert state["seen"][1][2] > 2
    finally:
        runtime.close()


def test_a_column_enters_a_used_child_and_leaves_with_its_component() -> None:
    first = Optimizer(
        strategy=ScriptedStrategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(5),
        problem=repeated_objective_sphere_problem(2),
    )
    second = Optimizer(
        strategy=ScriptedStrategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(5),
        problem=repeated_objective_sphere_problem(2),
    )
    first.strategy.extra = SlotComponent()
    root = ParentOptimizer(first, second)
    runtime = _runtime_configured(
        root, repeated_objective_sphere_problem(1), ScriptedEvaluator(), seed=25
    )
    try:
        runtime.step()
        runtime.step()
        first_state = runtime._optimizations[first.observation.position]
        assert "score" not in first_state.published.population.schema
        assert "score" not in runtime.optimization.published.population.schema
        column = _Column("score")
        runtime.request(
            ReplaceComponent(runtime.tree.position_of(first.strategy.extra), column)
        )
        runtime.step()
        for collection in (
            first_state.published.population,
            first_state.published.archive,
            first_state.published.pareto_archive,
        ):
            assert "score" in collection.schema
        assert "score" in first.observation.population.schema
        for collection in (
            runtime.optimization.published.population,
            runtime.optimization.published.archive,
            runtime.optimization.published.pareto_archive,
        ):
            assert "score" not in collection.schema
        assert "score" not in runtime.optimization.observation.population.schema
        position = runtime.tree.position_of(column)
        runtime.request(ReplaceComponent(position, SlotComponent()))
        runtime.step()
        for collection in (
            first_state.published.population,
            first_state.published.archive,
            first_state.published.pareto_archive,
        ):
            assert "score" not in collection.schema
        assert position not in first_state._declared_names
        assert "score" not in runtime.optimization.published.population.schema
    finally:
        runtime.close()


def test_one_optimization_prepares_its_own_facts_and_history_only() -> None:
    state: dict[str, Any] = {}

    class Parent(ParentOptimizer):
        def propose(self, population, archive, pareto_archive, *, progress, limit):
            if state.get("skip"):
                return Proposal(candidates=population.empty_like())
            return super().propose(
                population, archive, pareto_archive, progress=progress, limit=limit
            )

    first = Optimizer(
        strategy=ScriptedStrategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(5),
        problem=repeated_objective_sphere_problem(2),
    )
    second = Optimizer(
        strategy=ScriptedStrategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(5),
        problem=repeated_objective_sphere_problem(2),
    )
    first.strategy.extra = SlotComponent()
    root = Parent(first, second, state)
    runtime = _runtime_configured(
        root, repeated_objective_sphere_problem(1), ScriptedEvaluator(), seed=26
    )
    try:
        runtime.step()
        runtime.step()
        first_before = first.observation
        second_before = second.observation
        root_before = runtime.optimization.observation
        state["skip"] = True
        replacement_slot = SlotComponent()
        slot_position = runtime.tree.position_of(first.strategy.extra)
        runtime.request(ReplaceComponent(slot_position, replacement_slot))
        runtime._commit_point()
        assert first.observation is not first_before
        assert second.observation is second_before
        assert runtime.optimization.observation is not root_before
        assert runtime.optimization.observation.tree[slot_position] is replacement_slot
    finally:
        runtime.close()


def test_replacing_a_used_child_strategy_updates_its_completion() -> None:
    first = Optimizer(
        strategy=ScriptedStrategy(n=3),
        initializer=RandomInitializer(3, 3),
        termination=max_gen(6),
        problem=repeated_objective_sphere_problem(2),
    )
    second = Optimizer(
        strategy=ScriptedStrategy(n=3),
        initializer=RandomInitializer(3, 3),
        termination=max_gen(6),
        problem=repeated_objective_sphere_problem(2),
    )
    root = ParentOptimizer(first, second)
    evaluator = ScriptedEvaluator()
    runtime = _runtime_configured(
        root, repeated_objective_sphere_problem(1), evaluator, seed=27
    )
    try:
        runtime.step()
        runtime.step()
        runtime.step()
        evaluator.default_script = [
            ("partial", 1),
            ("silent", 0),
            ("partial", 1),
            ("silent", 0),
            ("complete", 0),
        ]
        replacement = ScriptedStrategy(n=3, completion="partial_allowed")
        runtime.request(
            ReplaceComponent(runtime.tree.position_of(first.strategy), replacement)
        )
        runtime.step()
        for _ in range(20):
            if any(not entry["final"] for entry in replacement.applied):
                break
            runtime.step()
        assert [entry["final"] for entry in replacement.applied][:2] == [False, False]
    finally:
        runtime.close()


def test_root_history_records_only_the_root_transition_evaluations() -> None:
    child = Optimizer(
        strategy=ScriptedStrategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(5),
        problem=repeated_objective_sphere_problem(2),
    )
    root = _TransitionParent(child)
    root.strategy.extra = SlotComponent()
    child.strategy.extra = SlotComponent()
    evaluator = ScriptedEvaluator()
    runtime = _runtime_configured(
        root,
        repeated_objective_sphere_problem(2),
        evaluator,
        seed=28,
        history_channels=("summary", "evaluation"),
    )
    try:
        runtime.step()
        root_ids = _predicted(runtime.optimization.published.population)[:1]
        child_state = runtime._optimizations[child.observation.position]
        child_ids = _predicted(child_state.published.population)[:1]
        before = len(evaluator.submitted)
        runtime.request(
            ReplaceComponent(
                runtime.tree.position_of(root.strategy.extra),
                SlotComponent(),
                _Ask(root_ids),
            )
        )
        runtime.request(
            ReplaceComponent(
                runtime.tree.position_of(child.strategy.extra),
                SlotComponent(),
                _Ask(child_ids),
            )
        )
        runtime._commit_point()
        assert len(evaluator.submitted) == before + 2
        root_request = int(evaluator.submitted[before].request_id)
        child_request = int(evaluator.submitted[before + 1].request_id)
        history = runtime.optimization.history
        assert history is not None
        recorded = set(np.asarray(history.channel("evaluation")["request_id"]).tolist())
        assert root_request in recorded
        assert child_request not in recorded
        assert root_request != child_request
    finally:
        runtime.close()


class _Look(Transition):
    def __init__(self) -> None:
        self.contexts: list[TransitionContext] = []

    def apply(self, tctx: TransitionContext) -> Any:
        self.contexts.append(tctx)


@pytest.mark.parametrize("read_first", [False, True])
def test_a_transition_in_an_unused_child_sees_the_empty_child(
    read_first: bool,
) -> None:
    problem = repeated_objective_sphere_problem(3)
    child = Optimizer(
        strategy=ScriptedStrategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(5),
        problem=problem,
    )
    root = Optimizer(
        strategy=ScriptedStrategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(5),
    )
    root.strategy.extra = child
    runtime = _runtime_configured(
        root,
        repeated_objective_sphere_problem(2),
        ScriptedEvaluator(),
        seed=3,
        on_rejection="stop",
    )
    try:
        runtime.step()
        if read_first:
            assert child.observation.step == 0
        look = _Look()
        position = runtime.tree.position_of(child.strategy)
        new = ScriptedStrategy(n=2, completion="partial_allowed")
        runtime.request(ReplaceComponent(position, new, transition=look))
        runtime.step()
        (context,) = look.contexts
        assert context.problem is problem
        assert len(context.observation.population) == 0
        assert context.observation.position == runtime.tree.position_of(child)
        state = runtime._optimization_for_component(child)
        assert state.completion == "partial_allowed"
    finally:
        runtime.close()


def test_a_refusal_before_the_transitions_leaves_unused_children_without_state() -> (
    None
):
    good = Optimizer(
        strategy=ScriptedStrategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(5),
        problem=repeated_objective_sphere_problem(3),
    )
    shared = Optimizer(
        strategy=ScriptedStrategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_fe(10),
    )
    root = Optimizer(
        strategy=ScriptedStrategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(5),
    )
    root.strategy.extra = [good, shared]
    runtime = _runtime_configured(
        root,
        repeated_objective_sphere_problem(2),
        ScriptedEvaluator(),
        seed=3,
        on_rejection="stop",
    )

    class Refusing(ScriptedStrategy):
        def check_problem(self, problem: Any, population_size: Any) -> Any:
            raise ConfigurationError("entering strategy refused by its problem")

    try:
        runtime.step()
        kept = (good.strategy, shared.strategy)
        look = _Look()
        good_position = runtime.tree.position_of(good.strategy)
        shared_position = runtime.tree.position_of(shared.strategy)
        runtime.request(ReplaceComponent(good_position, Refusing(n=2), transition=look))
        runtime.request(
            ReplaceComponent(shared_position, ScriptedStrategy(n=2), transition=look)
        )
        with pytest.raises(ReplacementRejectedError, match="entering strategy refused"):
            runtime.step()
        assert not look.contexts
        assert (good.strategy, shared.strategy) == kept
        assert list(runtime._optimizations) == [Position.root()]
    finally:
        runtime.close()


def test_the_place_of_a_nested_optimizer_belongs_to_its_parent() -> None:
    look = _Look()
    child = Optimizer(
        strategy=ScriptedStrategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(5),
        problem=repeated_objective_sphere_problem(3),
    )
    child.strategy.extra = Optimizer(
        strategy=ScriptedStrategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(5),
        problem=repeated_objective_sphere_problem(4),
    )
    runtime = _runtime_configured(
        _TransitionParent(child),
        repeated_objective_sphere_problem(2),
        ScriptedEvaluator(),
        seed=3,
        on_rejection="stop",
    )
    try:
        runtime.step()
        before = runtime.optimization.observation
        position = runtime.tree.position_of(child.strategy.extra)
        new = Optimizer(
            strategy=ScriptedStrategy(n=2),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(5),
            problem=repeated_objective_sphere_problem(5),
        )
        runtime.request(ReplaceComponent(position, new, transition=look))
        runtime._commit_point()
        (context,) = look.contexts
        assert context.observation.position == runtime.tree.position_of(child)
        assert runtime.optimization.observation is not before
        assert runtime.optimization.observation.tree[position] is new
    finally:
        runtime.close()


@pytest.mark.parametrize("advances", [1, 2])
def test_a_child_transition_evaluates_in_the_step_of_the_run(
    advances: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Parent(Optimizer):
        child: Optimizer

        def propose(self, population, archive, pareto_archive, *, progress, limit):
            for _ in range(advances):
                self.child.step_once()
            return super().propose(
                population, archive, pareto_archive, progress=progress, limit=limit
            )

    def run(fail: bool) -> tuple[Any, ...]:
        problem = repeated_objective_sphere_problem(3)
        child = Optimizer(
            strategy=ScriptedStrategy(n=2),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(9),
            problem=problem,
        )
        root = Parent(
            strategy=ScriptedStrategy(n=2),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(9),
        )
        root.child = child
        child.strategy.extra = SlotComponent()
        runtime = _runtime_configured(
            root,
            repeated_objective_sphere_problem(2),
            ScriptedEvaluator(),
            seed=3,
            on_rejection="stop",
        )
        try:
            for _ in range(3):
                runtime.step()
            state = runtime._optimization_for_component(child)
            ids = _predicted(state.published.population)
            fe = child.observation.fe
            issued: list[int] = []
            issue = runtime.ledger.issue

            def record(*args: Any, step: int, **kwargs: Any) -> Any:
                issued.append(step)
                return issue(*args, step=step, **kwargs)

            monkeypatch.setattr(runtime.ledger, "issue", record)
            position = runtime.tree.position_of(child.strategy.extra)
            runtime.request(
                ReplaceComponent(position, SlotComponent(), transition=_Ask(ids))
            )
            if fail:
                root.strategy.fail_on_call[len(root.strategy.attempts) + 1] = (
                    RuntimeError("the parent failed")
                )
                with pytest.raises(RuntimeError, match="the parent failed"):
                    runtime.step()
            runtime.step()
            assert child.observation.fe == fe + len(ids) + 2 * advances
            assert set(issued) == {3}
            runtime.step()
            assert not runtime.ledger._tickets
            return (
                child.observation.fe,
                runtime.ledger.charged_for(problem),
                child.observation.population.get_array("x").tolist(),
                root.observation.population.get_array("x").tolist(),
            )
        finally:
            runtime.close()

    assert run(False) == run(True)


def test_a_change_in_a_finished_child_keeps_its_finish_reason() -> None:
    child = Optimizer(
        strategy=ScriptedStrategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(1),
        problem=repeated_objective_sphere_problem(3),
    )
    child.strategy.extra = SlotComponent()
    runtime = _runtime_configured(
        _TransitionParent(child),
        repeated_objective_sphere_problem(2),
        ScriptedEvaluator(),
        seed=3,
    )
    try:
        for _ in range(3):
            runtime.step()
        before = child.observation
        assert before.finish_reason == "termination"
        position = runtime.tree.position_of(child.strategy.extra)
        runtime.request(ReplaceComponent(position, SlotComponent()))
        runtime.step()
        assert child.observation is not before
        assert child.observation.finish_reason == "termination"
    finally:
        runtime.close()
