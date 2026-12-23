"""Operator roles inside the driven runtime.

An operator child of a strategy draws from the generator of its own position,
records its role calls at that position, and accepts a declared parameter write
at the commit point.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
from _support.driven_runtimes import scripted_runtime
from _support.narrowing import require
from _support.strategy_nodes import ScriptedStrategy

from saealib.crossover import (
    Crossover,
    CrossoverSBX,
)
from saealib.exceptions import ConfigurationError
from saealib.execution.commit import SetParameter
from saealib.execution.driving import StepStatus
from saealib.mutation import MutationUniform

CANDIDATES = np.array([[0.1, 0.2], [0.3, 0.4]])
PARENTS = np.stack([CANDIDATES, CANDIDATES[::-1]], axis=0)
BOUNDS = (np.full(2, -1.0), np.full(2, 1.0))


class SuperMutation(MutationUniform):
    """Mutation whose batch method reaches the base implementation by super()."""

    def mutate_batch(self, candidates_batch, mutate_range, rng=None):
        return super().mutate_batch(candidates_batch, mutate_range, rng)


class WrapperCrossover(Crossover):
    """Crossover that hands the batch to a nested operator of its own."""

    def __init__(self, inner: Crossover) -> None:
        self.inner = inner
        self.prob = inner.prob
        self.n_parents = inner.n_parents
        self.n_children = inner.n_children

    def crossover_batch(self, parents_batch, bounds=None, rng=None):
        return self.inner.crossover_batch(parents_batch, bounds, rng)


class OperatorStrategy(ScriptedStrategy):
    """A strategy that holds operators and calls them inside its step."""

    def __init__(self) -> None:
        super().__init__()
        self.first = MutationUniform(prob=1.0, prob_var=1.0)
        self.second = MutationUniform(prob=1.0, prob_var=1.0)
        self.crossover = CrossoverSBX(prob=1.0, eta=20.0)
        self.streams: dict[str, np.random.Generator] = {}
        self.draws: dict[str, np.ndarray] = {}

    def call_operator(self) -> np.ndarray:
        """Run the operator role call the test observes, once per run."""
        raise NotImplementedError

    def _propose(self, population, progress, limit):
        if "first" not in self.draws:
            self.streams["first"] = copy.deepcopy(self.first.rng)
            self.draws["first"] = self.first.mutate_batch(CANDIDATES, BOUNDS)
            self.draws["second"] = self.second.mutate_batch(CANDIDATES, BOUNDS)
        if "call" not in self.draws:
            self.draws["call"] = self.call_operator()
        return super()._propose(population, progress, limit)


class PlainStrategy(OperatorStrategy):
    """Draw through the two mutation operators and through one crossover call."""

    def call_operator(self) -> np.ndarray:
        return self.crossover.crossover(CANDIDATES, BOUNDS)


class SuperCallStrategy(OperatorStrategy):
    """Draw through a mutation whose batch method calls super()."""

    def __init__(self) -> None:
        super().__init__()
        self.operator = SuperMutation(prob=1.0, prob_var=1.0)

    def call_operator(self) -> np.ndarray:
        return self.operator.mutate_batch(CANDIDATES, BOUNDS)


class WrapperCallStrategy(OperatorStrategy):
    """Draw through a crossover wrapper that holds a nested operator."""

    def __init__(self) -> None:
        super().__init__()
        self.crossover = WrapperCrossover(self.crossover)

    def call_operator(self) -> np.ndarray:
        return self.crossover.crossover_batch(PARENTS, BOUNDS)


def _records(runtime, role: str, position=None) -> list[tuple[str, str, str]]:
    """Return (position, method, status) of the trace records of one role."""
    return [
        (str(record.position), record.method, record.status)
        for record in runtime.hooks.trace or []
        if record.role == role
        and (position is None or str(record.position) == str(position))
    ]


def test_two_operator_positions_draw_from_their_own_streams() -> None:
    node = PlainStrategy()
    runtime = scripted_runtime(node)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert node.first.rng is not node.second.rng
        expected = MutationUniform(prob=1.0, prob_var=1.0).mutate_batch(
            CANDIDATES, BOUNDS, rng=node.streams["first"]
        )
        np.testing.assert_array_equal(node.draws["first"], expected)
        assert not np.array_equal(node.draws["first"], node.draws["second"])
    finally:
        runtime.close()


def test_an_explicit_generator_leaves_the_bound_stream_alone() -> None:
    node = PlainStrategy()
    runtime = scripted_runtime(node)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        before = copy.deepcopy(node.first.rng.bit_generator.state)
        result = node.first.mutate_batch(
            CANDIDATES, BOUNDS, rng=np.random.default_rng(5)
        )
        expected = MutationUniform(prob=1.0, prob_var=1.0).mutate_batch(
            CANDIDATES, BOUNDS, rng=np.random.default_rng(5)
        )
        np.testing.assert_array_equal(result, expected)
        assert node.first.rng.bit_generator.state == before
    finally:
        runtime.close()


def test_a_super_call_inside_a_role_method_makes_one_record_and_one_pair() -> None:
    node = SuperCallStrategy()
    runtime = scripted_runtime(node, trace=True)
    events: list[tuple[str, str, str]] = []
    runtime.hooks.subscribe(
        lambda event: events.append((str(event.position), event.method, event.phase)),
        role="mutation",
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        position = runtime.tree.position_of(node.operator)
        assert _records(runtime, "mutation", position) == [
            (str(position), "mutate_batch", "ok"),
        ]
        assert [
            (method, phase) for at, method, phase in events if at == str(position)
        ] == [("mutate_batch", "before"), ("mutate_batch", "after")]
    finally:
        runtime.close()


def test_a_wrapper_component_records_one_entry_per_position() -> None:
    node = WrapperCallStrategy()
    runtime = scripted_runtime(node, trace=True)
    events: list[tuple[str, str, str]] = []
    runtime.hooks.subscribe(
        lambda event: events.append((str(event.position), event.method, event.phase)),
        role="crossover",
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        wrapper = runtime.tree.position_of(node.crossover)
        inner = runtime.tree.position_of(node.crossover.inner)
        assert wrapper != inner
        assert _records(runtime, "crossover") == [
            (str(wrapper), "crossover_batch", "ok"),
            (str(inner), "crossover_batch", "ok"),
        ]
        assert [item for item in events if item[2] == "before"] == [
            (str(wrapper), "crossover_batch", "before"),
            (str(inner), "crossover_batch", "before"),
        ]
    finally:
        runtime.close()


def test_one_crossover_call_records_both_methods_in_phase_order() -> None:
    node = PlainStrategy()
    runtime = scripted_runtime(node, trace=True)
    events: list[tuple[str, object, str]] = []
    runtime.hooks.subscribe(
        lambda event: events.append(
            (event.method, require(event.position), event.phase)
        ),
        role="crossover",
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        position = runtime.tree.position_of(node.crossover)
        assert _records(runtime, "crossover") == [
            (str(position), "crossover", "ok"),
            (str(position), "crossover_batch", "ok"),
        ]
        assert events == [
            ("crossover", position, "before"),
            ("crossover_batch", position, "before"),
            ("crossover_batch", position, "after"),
            ("crossover", position, "after"),
        ]
    finally:
        runtime.close()


def test_setting_crossover_prob_at_the_commit_point_is_accepted() -> None:
    node = PlainStrategy()
    runtime = scripted_runtime(node)
    try:
        position = runtime.tree.position_of(node.crossover)
        runtime.request(SetParameter(position, "prob", 0.25))
        assert runtime.step() is StepStatus.ADVANCED
        assert node.crossover.prob == 0.25
    finally:
        runtime.close()


def test_setting_an_unknown_crossover_value_is_refused() -> None:
    node = PlainStrategy()
    runtime = scripted_runtime(node)
    try:
        position = runtime.tree.position_of(node.crossover)
        with pytest.raises(ConfigurationError) as refused:
            runtime.request(SetParameter(position, "unknown_setting", 10.0))
        assert refused.value.code == "parameter_not_settable"
        assert node.crossover.eta == 20.0
    finally:
        runtime.close()
