"""Replacing the termination component of a driven run."""

from __future__ import annotations

from typing import Any

import pytest
from _evaluator_limits import _runtime_configured
from _support.component_fixtures import DrawingInitializer
from _support.problems import sphere_problem_bounded_by_five as _problem
from _support.run_copies import run_copy
from _support.strategy_nodes import ScriptedStrategy

from saealib import SerialEvaluator
from saealib.component import Component
from saealib.component.position import Position
from saealib.exceptions import ConfigurationError, ReplacementRejectedError
from saealib.execution.commit import ReplaceComponent, SetParameter
from saealib.execution.driving import (
    Optimizer,
    Proposal,
    StepStatus,
)
from saealib.registry import build, to_spec
from saealib.strategies import OptimizationStrategy
from saealib.termination import Termination, max_gen


def _optimizer(*, termination: Any = max_gen(5)) -> Optimizer:
    return Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=DrawingInitializer(1),
        termination=termination,
    )


class _StubStrategy(OptimizationStrategy):
    """A minimal importable strategy for spec round-tripping."""

    requires_surrogate = False

    def __init__(self, n: int = 1) -> None:
        self.n = n

    def propose(
        self,
        population: Any,
        archive: Any,
        *,
        progress: Any,
        limit: Any,
        comparator: Any = None,
    ) -> Proposal:
        del archive, progress, limit, comparator
        return Proposal(candidates=population.empty_like())

    def apply_results(
        self,
        results: Any,
        population: Any,
        archive: Any,
        *,
        progress: Any,
        comparator: Any = None,
    ) -> None:
        del results, population, archive, progress, comparator


def _stop_after_first_observation(observation: Any) -> bool:
    return observation.step >= 0


def test_a_plain_callable_at_construction_occupies_the_termination_slot() -> None:
    calls: list[int] = []

    def stop(observation: Any) -> bool:
        calls.append(observation.step)
        return observation.step >= 0

    root = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=DrawingInitializer(1),
        termination=stop,
    )
    runtime = _runtime_configured(root, _problem(), SerialEvaluator(), seed=1)
    try:
        assert isinstance(root.termination, Termination)
        assert runtime.tree.position_of(root.termination) == Position.parse(
            "termination"
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "termination"
        assert calls == [0]
    finally:
        runtime.close()


def test_replacing_a_termination_component_changes_the_next_stop_test() -> None:
    old_calls: list[int] = []
    new_calls: list[int] = []

    def old(observation: Any) -> bool:
        old_calls.append(observation.step)
        return False

    def new(observation: Any) -> bool:
        new_calls.append(observation.step)
        return True

    root = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=DrawingInitializer(1),
        termination=old,
    )
    replacement = Termination(new)
    runtime = _runtime_configured(root, _problem(), SerialEvaluator(), seed=1)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert old_calls == []
        runtime.request(
            ReplaceComponent(runtime.tree.position_of(root.termination), replacement)
        )
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "termination"
        assert old_calls == []
        assert new_calls == [0]
        replacement = run_copy(runtime, replacement)
        assert runtime.tree.position_of(replacement) == Position.parse("termination")
        assert root.termination is replacement
    finally:
        runtime.close()


def test_a_pending_write_to_the_termination_slot_replaces_it_at_the_commit() -> None:
    calls: list[bool] = []

    def condition(observation: Any) -> bool:
        calls.append(True)
        return True

    root = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=DrawingInitializer(1),
        termination=max_gen(5),
    )
    runtime = _runtime_configured(root, _problem(), SerialEvaluator(), seed=2)
    try:
        replacement = Termination(condition)
        root.pending.termination = replacement
        assert root.termination is not replacement
        assert runtime.step() is StepStatus.ADVANCED
        replacement = run_copy(runtime, replacement)
        assert root.termination is replacement
        assert runtime.tree.position_of(replacement) == Position.parse("termination")
        assert runtime.step() is StepStatus.FINISHED
        assert calls == [True]
    finally:
        runtime.close()


def test_a_plain_callable_replacement_is_refused_and_points_to_the_wrapper() -> None:
    def later(observation: Any) -> bool:
        return True

    root = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=DrawingInitializer(1),
        termination=max_gen(5),
    )
    original = root.termination
    runtime = _runtime_configured(root, _problem(), SerialEvaluator(), seed=3)
    try:
        with pytest.raises(ConfigurationError) as requested:
            runtime.request(SetParameter(Position.root(), "termination", later))
        assert requested.value.code == "parameter_not_settable"
        assert "Termination(fn)" in str(requested.value)
        assert "@runtime_parameters" not in str(requested.value)
        assert any(
            "Termination(fn)" in text
            for diagnostic in requested.value.diagnostics
            for text in diagnostic.resolutions
        )
        assert all(
            "@runtime_parameters" not in text and "@updates" not in text
            for diagnostic in requested.value.diagnostics
            for text in diagnostic.resolutions
        )
        with pytest.raises(ConfigurationError) as replaced:
            runtime.request(
                ReplaceComponent(runtime.tree.position_of(root.termination), later)
            )
        assert replaced.value.code == "component_placement_changed"
        assert "Termination(fn)" in str(replaced.value)
        with pytest.raises(ConfigurationError) as pending:
            root.pending.termination = later
        assert "Termination(fn)" in str(pending.value)
        assert root.termination is original
    finally:
        runtime.close()


def test_a_run_without_termination_can_get_one_through_pending() -> None:
    root = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=DrawingInitializer(1),
        termination=None,
    )
    runtime = _runtime_configured(root, _problem(), SerialEvaluator(), seed=5)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert root.termination is None
        replacement = Termination(max_gen(100))
        root.pending.termination = replacement
        assert runtime.step() is StepStatus.ADVANCED
        replacement = run_copy(runtime, replacement)
        assert root.termination is replacement
        assert runtime.tree.position_of(replacement) == Position.parse("termination")
        assert root.termination is not None
    finally:
        runtime.close()


def test_an_empty_termination_slot_refills_after_removal() -> None:
    root = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=DrawingInitializer(1),
        termination=None,
    )
    runtime = _runtime_configured(root, _problem(), SerialEvaluator(), seed=6)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        first = Termination(max_gen(100))
        runtime.request(ReplaceComponent("termination", first))
        assert runtime.step() is StepStatus.ADVANCED
        first = run_copy(runtime, first)
        assert root.termination is first
        position = runtime.tree.position_of(first)
        assert position == Position.parse("termination")
        runtime.request(ReplaceComponent(position, None))
        assert runtime.step() is StepStatus.ADVANCED
        assert root.termination is None
        second = Termination(_stop_after_first_observation)
        runtime.request(ReplaceComponent("termination", second))
        assert runtime.step() is StepStatus.FINISHED
        second = run_copy(runtime, second)
        assert root.termination is second
        assert runtime.optimization.finish_reason == "termination"
    finally:
        runtime.close()


def test_a_plain_callable_optimizer_spec_rebuilds_an_equivalent_optimizer() -> None:
    root = Optimizer(
        strategy=_StubStrategy(1),
        initializer=None,
        termination=_stop_after_first_observation,
    )
    spec = to_spec(root)
    rebuilt = build(spec)
    assert isinstance(rebuilt, Optimizer)
    assert isinstance(rebuilt.termination, Termination)
    assert to_spec(rebuilt) == spec
    explicit = Termination(_stop_after_first_observation)
    explicit_rebuilt = build(to_spec(explicit))
    assert isinstance(explicit_rebuilt, Termination)
    assert to_spec(explicit_rebuilt) == to_spec(explicit)
    runtime = _runtime_configured(rebuilt, _problem(), SerialEvaluator(), seed=7)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "termination"
    finally:
        runtime.close()


def test_an_invalid_component_replacement_is_rejected_and_keeps_the_configuration() -> (
    None
):
    root = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=DrawingInitializer(1),
        termination=max_gen(5),
    )
    runtime = _runtime_configured(
        root, _problem(), SerialEvaluator(), seed=4, on_rejection="stop"
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        original = root.termination
        position = runtime.tree.position_of(original)
        version = runtime.configuration_version
        published = runtime.optimization.published
        observation = runtime.optimization.observation
        columns = tuple(published.archive.schema)
        charged = runtime.ledger.charged
        runtime.request(ReplaceComponent(position, Component()))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.version == version
        assert root.termination is original
        assert runtime.tree.position_of(original) == position
        assert runtime.configuration_version == version
        assert runtime.optimization.published is published
        assert runtime.optimization.observation is observation
        assert tuple(runtime.optimization.published.archive.schema) == columns
        assert runtime.ledger.charged == charged
    finally:
        runtime.close()
