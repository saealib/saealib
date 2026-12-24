"""Place records applied in arrival order, dependent positions, and seeds."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.component_fixtures import (
    ChildContainerComponent,
    NamedChildComponent,
    SeededComponent,
)
from _support.driven_runtimes import commit_runtime
from _support.narrowing import root_strategy
from _support.run_copies import run_copy
from _support.strategy_nodes import ScaledStrategy

from saealib.callback import ConfigurationCommittedEvent
from saealib.component import Component
from saealib.component.position import Position
from saealib.exceptions import ConfigurationError, ReplacementRejectedError
from saealib.execution._random_streams import _derive_stream
from saealib.execution.commit import ReplaceComponent
from saealib.execution.driving import StepStatus


def _box(first: Any = None, **options: Any) -> Any:
    return commit_runtime(
        first=first if first is not None else ChildContainerComponent(), **options
    )


def _request(runtime: Any, position: Position | str, value: Any) -> None:
    runtime.request(ReplaceComponent(position, value))


def test_a_missing_element_is_accepted_after_an_earlier_record_that_creates_it() -> (
    None
):
    runtime = _box()
    box = root_strategy(runtime, ScaledStrategy).first
    try:
        with pytest.raises(ConfigurationError):
            _request(runtime, "strategy.first.parts[2]", NamedChildComponent("new"))
        box.pending.parts = (*box.parts, NamedChildComponent("third"))
        _request(runtime, "strategy.first.parts[2]", NamedChildComponent("new"))
        assert runtime.step() is StepStatus.ADVANCED
        assert box.parts[2].name == "new"
    finally:
        runtime.close()


def test_a_dependent_record_is_rejected_when_the_earlier_one_is_cancelled() -> None:
    runtime = _box(on_rejection="stop")
    box = root_strategy(runtime, ScaledStrategy).first
    try:
        box.pending.parts = (*box.parts, NamedChildComponent("third"))
        _request(runtime, "strategy.first.parts[2]", NamedChildComponent("new"))
        del box.pending.parts
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is True
        assert len(box.parts) == 2
    finally:
        runtime.close()


def test_two_dependent_records_from_one_controller_apply_in_order() -> None:
    class Controller:
        def decide(self, observation: Any) -> list[Any]:
            box = root_strategy(runtime, ScaledStrategy).first
            return [
                ReplaceComponent(
                    "strategy.first.parts", (*box.parts, NamedChildComponent("third"))
                ),
                ReplaceComponent("strategy.first.parts[2]", NamedChildComponent("new")),
            ]

    runtime = _box()
    runtime.add_controller(Controller())
    box = root_strategy(runtime, ScaledStrategy).first
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert box.parts[2].name == "new"
    finally:
        runtime.close()


def test_an_index_and_an_integer_key_are_distinct_places() -> None:
    runtime = _box()
    box = root_strategy(runtime, ScaledStrategy).first
    vars(box)["mapping"] = {"kept": box.mapping["kept"], 1: NamedChildComponent("key")}
    try:
        _request(runtime, "strategy.first.parts[0]", NamedChildComponent("index"))
        _request(
            runtime, "strategy.first.mapping[int:1]", NamedChildComponent("key-new")
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert box.parts[0].name == "index"
        assert box.mapping[1].name == "key-new"
    finally:
        runtime.close()


def test_a_none_element_of_a_place_container_is_replaced() -> None:
    runtime = _box()
    box = root_strategy(runtime, ScaledStrategy).first
    vars(box)["parts"] = (NamedChildComponent("p0"), None)
    try:
        _request(runtime, "strategy.first.parts[1]", NamedChildComponent("new"))
        assert runtime.step() is StepStatus.ADVANCED
        assert box.parts[1].name == "new"
    finally:
        runtime.close()


def test_a_child_and_then_its_sibling_apply_in_arrival_order() -> None:
    runtime = _box()
    box = root_strategy(runtime, ScaledStrategy).first
    try:
        _request(runtime, "strategy.first.parts[0].child", NamedChildComponent("a"))
        _request(runtime, "strategy.first.parts[1]", NamedChildComponent("b"))
        assert runtime.step() is StepStatus.ADVANCED
        assert box.parts[0].child.name == "a"
        assert box.parts[1].name == "b"
    finally:
        runtime.close()


def test_an_element_then_its_container_applies_in_arrival_order() -> None:
    runtime = _box()
    box = root_strategy(runtime, ScaledStrategy).first
    inner = NamedChildComponent("inner")
    vars(box)["parts"] = ([inner],)
    whole = [NamedChildComponent("whole")]
    try:
        _request(runtime, "strategy.first.parts[0][0]", NamedChildComponent("hidden"))
        _request(runtime, "strategy.first.parts[0]", whole)
        assert runtime.step() is StepStatus.ADVANCED
        assert box.parts[0] == [run_copy(runtime, whole[0])]
        assert box.parts[0] is not whole
        assert box.parts[0][0].name == "whole"
    finally:
        runtime.close()


def test_a_tuple_grown_then_its_new_element_set() -> None:
    runtime = _box()
    box = root_strategy(runtime, ScaledStrategy).first
    vars(box)["parts"] = (NamedChildComponent("p0"),)
    added = NamedChildComponent("added")
    try:
        _request(runtime, "strategy.first.parts", (box.parts[0], added))
        _request(runtime, "strategy.first.parts[1]", NamedChildComponent("final"))
        assert runtime.step() is StepStatus.ADVANCED
        assert box.parts[1].name == "final"
    finally:
        runtime.close()


def test_a_dict_key_added_then_set() -> None:
    runtime = _box()
    box = root_strategy(runtime, ScaledStrategy).first
    kept = box.mapping["kept"]
    try:
        _request(
            runtime,
            "strategy.first.mapping",
            {"kept": kept, "new": NamedChildComponent("x")},
        )
        _request(runtime, 'strategy.first.mapping["new"]', NamedChildComponent("final"))
        assert runtime.step() is StepStatus.ADVANCED
        assert box.mapping["new"].name == "final"
    finally:
        runtime.close()


def test_a_parent_replaced_then_its_child_set() -> None:
    runtime = _box()
    box = root_strategy(runtime, ScaledStrategy).first
    parent = NamedChildComponent("parent")
    try:
        _request(runtime, "strategy.first.first", parent)
        _request(runtime, "strategy.first.first.child", NamedChildComponent("final"))
        assert runtime.step() is StepStatus.ADVANCED
        placed = run_copy(runtime, parent)
        assert box.first is placed
        assert placed.child.name == "final"
        assert parent.child.name != "final"
    finally:
        runtime.close()


class OldPart(Component):
    """Hold one child in an attribute."""

    def __init__(self, child: Any) -> None:
        self.child = child


def test_a_parent_replaced_then_its_old_child_put_back_keeps_its_stream() -> None:
    child = NamedChildComponent("kept")
    runtime = commit_runtime(first=OldPart(child))
    replacement = OldPart(NamedChildComponent("temporary"))
    position = Position.parse("strategy.first.child")
    generator = child.rng
    state = generator.bit_generator.state
    seen: list[Any] = []
    runtime.callbacks.register(ConfigurationCommittedEvent, seen.append)
    try:
        _request(runtime, "strategy.first", replacement)
        _request(runtime, position, child)
        assert runtime.step() is StepStatus.ADVANCED
        replacement = run_copy(runtime, replacement, changed=("child",))
        assert root_strategy(runtime, ScaledStrategy).first is replacement
        assert replacement.child is child
        assert runtime.streams.stream(position) is child.rng is generator
        assert generator.bit_generator.state == state
        assert (
            runtime.streams.stream(Position.parse("strategy.first")) is replacement.rng
        )
        assert [str(change.position) for change in seen[0].changes] == [
            "strategy.first",
            str(position),
        ]
    finally:
        runtime.close()


def test_a_move_through_two_records_is_rejected_and_restores_the_tree() -> None:
    runtime = _box(on_rejection="stop")
    box = root_strategy(runtime, ScaledStrategy).first
    moved = box.parts[0]
    before = list(runtime.tree.items())
    try:
        _request(runtime, "strategy.first.parts[0]", None)
        _request(runtime, "strategy.first.parts[1]", moved)
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is True
        assert list(runtime.tree.items()) == before
        assert box.parts[0] is moved
    finally:
        runtime.close()


def test_a_duplicate_placement_is_rejected_and_restores_the_tree() -> None:
    runtime = _box(on_rejection="stop")
    box = root_strategy(runtime, ScaledStrategy).first
    before = box.parts
    try:
        _request(runtime, "strategy.first.parts[1]", box.parts[0])
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is True
        assert box.parts is before
    finally:
        runtime.close()


def test_a_new_container_with_the_same_components_changes_no_version_or_event() -> None:
    runtime = _box()
    box = root_strategy(runtime, ScaledStrategy).first
    seen: list[Any] = []
    runtime.callbacks.register(ConfigurationCommittedEvent, seen.append)
    before = runtime.tree
    positions = [before.position_of(part) for part in box.parts]
    version = runtime.configuration_version
    try:
        _request(runtime, "strategy.first.parts", list(box.parts))
        assert runtime.step() is StepStatus.ADVANCED
        assert [runtime.tree.position_of(part) for part in box.parts] == positions
        assert runtime.configuration_version == version
        assert runtime.tree is not before
        assert seen == []
    finally:
        runtime.close()


def test_a_foreign_component_on_the_path_is_rejected_and_both_runs_keep_places() -> (
    None
):
    foreign = NamedChildComponent("foreign")
    other = commit_runtime(first=foreign)
    runtime = _box(on_rejection="stop")
    box = root_strategy(runtime, ScaledStrategy).first
    original = box.parts
    child = foreign.child
    try:
        _request(runtime, "strategy.first.parts[0]", foreign)
        _request(runtime, "strategy.first.parts[0].child", NamedChildComponent("new"))
        _request(runtime, "strategy.first.parts", original)
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is True
        assert box.parts is original
        assert foreign.child is child
        assert other.tree.position_of(foreign) is not None
    finally:
        runtime.close()
        other.close()


def test_a_default_seed_replacement_advances_the_stream() -> None:
    runtime = _box()
    box = root_strategy(runtime, ScaledStrategy).first
    position = runtime.tree.position_of(box).child_attribute("first")
    before = runtime.streams.stream(position)
    replacement = NamedChildComponent("seeded")
    try:
        _request(runtime, "strategy.first.first", replacement)
        assert runtime.step() is StepStatus.ADVANCED
        replacement = run_copy(runtime, replacement)
        assert box.first is replacement
        assert replacement.rng is not before
        assert runtime.streams.stream(position) is replacement.rng
    finally:
        runtime.close()


def test_a_replacement_changes_position_and_descendant_draws_not_siblings() -> None:
    runtime = _box()
    box = root_strategy(runtime, ScaledStrategy).first
    position = runtime.tree.position_of(box).child_attribute("first")
    descendant = position.child_attribute("child")
    sibling = Position.parse("strategy.first.second")
    before_position = runtime.streams.stream(position).random(4)
    before_descendant = runtime.streams.stream(descendant).random(4)
    sibling_stream = runtime.streams.stream(sibling)
    sibling_state = sibling_stream.bit_generator.state
    replacement = NamedChildComponent("seeded")
    try:
        _request(runtime, "strategy.first.first", replacement)
        assert runtime.step() is StepStatus.ADVANCED
        after_position = runtime.streams.stream(position).random(4)
        after_descendant = runtime.streams.stream(descendant).random(4)
        assert not np.array_equal(before_position, after_position)
        assert not np.array_equal(before_descendant, after_descendant)
        assert runtime.streams.stream(sibling) is sibling_stream
        assert sibling_stream.bit_generator.state == sibling_state
    finally:
        runtime.close()


def test_an_explicit_seed_position_replaced_by_a_default_seed_component() -> None:
    runtime = _box(first=ChildContainerComponent(SeededComponent(seed=7)))
    box = root_strategy(runtime, ScaledStrategy).first
    position = Position.parse("strategy.first.first")
    previous = runtime.streams._numbers.get(position, 0)
    try:
        _request(runtime, "strategy.first.first", NamedChildComponent("plain"))
        assert runtime.step() is StepStatus.ADVANCED
        assert box.first.seed is None
        numbers = runtime.streams._numbers.copy()
        assert numbers[position] == previous + 1
        expected = _derive_stream(runtime.streams._entropy, position, None, numbers)
        assert runtime.streams.stream(position) is runtime.tree[position].rng
        assert (
            runtime.tree[position].rng.bit_generator.state
            == expected.bit_generator.state
        )
    finally:
        runtime.close()


def test_a_parent_and_child_entering_together_derive_from_advanced_numbers() -> None:
    runtime = _box()
    parent = NamedChildComponent("parent")
    child = NamedChildComponent("child")
    parent_position = Position.parse("strategy.first.first")
    child_position = parent_position.child_attribute("child")
    previous = runtime.streams._numbers.copy()
    try:
        _request(runtime, "strategy.first.first", parent)
        _request(runtime, "strategy.first.first.child", child)
        assert runtime.step() is StepStatus.ADVANCED
        numbers = runtime.streams._numbers.copy()
        assert numbers[parent_position] == previous.get(parent_position, 0) + 1
        assert numbers[child_position] == previous.get(child_position, 0) + 1
        parent = run_copy(runtime, parent)
        child = run_copy(runtime, child)
        assert parent.child is child
        assert runtime.streams.stream(parent_position) is parent.rng
        assert runtime.streams.stream(child_position) is child.rng
        expected = _derive_stream(
            runtime.streams._entropy, child_position, None, numbers
        )
        assert child.rng.bit_generator.state == expected.bit_generator.state
    finally:
        runtime.close()


def test_each_entering_seed_getter_is_read_once() -> None:
    reads: list[str] = []

    class CountedSeed(Component):
        def __init__(self, seed: int) -> None:
            self._seed = seed
            self.scale = 1

        @property
        def seed(self) -> int:
            reads.append("seed")
            return self._seed

        @seed.setter
        def seed(self, value: int) -> None:
            raise AttributeError("seed is read-only")

    runtime = _box()
    try:
        _request(runtime, "strategy.first.first", CountedSeed(5))
        _request(runtime, "strategy.first.second", CountedSeed(6))
        assert runtime.step() is StepStatus.ADVANCED
        assert reads == ["seed", "seed"]
    finally:
        runtime.close()


def test_a_negative_seed_refuses_the_replacement_recoverably() -> None:
    class BadSeed(Component):
        def __init__(self) -> None:
            self.seed = -1
            self.scale = 1

    runtime = _box(on_rejection="stop")
    box = root_strategy(runtime, ScaledStrategy).first
    try:
        _request(runtime, "strategy.first.first", BadSeed())
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is True
        assert box.first.name == "first"
    finally:
        runtime.close()


def _repositions(box: ChildContainerComponent, raises: bool) -> Component:
    class Repositions(Component):
        """Move the sibling attribute from its seed getter."""

        @property
        def seed(self) -> int:
            vars(box)["renamed"] = vars(box).pop("first")
            if raises:
                raise LookupError("seed failed")
            return 4

        @seed.setter
        def seed(self, value: int) -> None:
            raise AttributeError("seed is read-only")

    return Repositions()


@pytest.mark.parametrize("raises", [True, False])
def test_a_drift_with_a_changed_key_set_is_after_the_change(raises: bool) -> None:
    box = ChildContainerComponent()
    runtime = commit_runtime(first=box, on_rejection="stop")
    fresh = _repositions(box, raises)
    try:
        runtime.request(ReplaceComponent("strategy.first.first", fresh))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is False
        assert runtime._fatal is raised.value
        assert type(vars(box)["renamed"]) is type(fresh)
        assert vars(box)["renamed"] is not fresh
        assert "first" not in vars(box)
        assert runtime._records
        assert Position.parse("strategy.first.first") in runtime.tree
    finally:
        runtime.close()


def test_a_same_key_write_is_accepted_after_the_live_place_disappears() -> None:
    from _support.driven_runtimes import ScriptedOptimizer
    from _support.problems import sphere_problem_bounded_by_five
    from _support.strategy_nodes import ScaledStrategy

    from saealib.evaluators import SerialEvaluator

    accepted: list[bool] = []

    class Strategy(ScaledStrategy):
        def propose(self, population, archive, *, progress, limit, comparator=None):
            first, second = (
                NamedChildComponent("held"),
                NamedChildComponent("overwriting"),
            )
            self.pending.first = first
            self.first = None
            self.pending.first = second
            accepted.append(self.pending.first is second)
            return super().propose(
                population,
                archive,
                progress=progress,
                limit=limit,
                comparator=comparator,
            )

    runtime = _runtime_configured(
        ScriptedOptimizer(strategy=Strategy(first=NamedChildComponent())),
        sphere_problem_bounded_by_five(),
        SerialEvaluator(),
        seed=11,
    )
    try:
        runtime.step()
        assert accepted == [True]
    finally:
        runtime.close()
