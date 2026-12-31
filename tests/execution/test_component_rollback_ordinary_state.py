"""Rollback contracts for component state held in ordinary Python values."""

from __future__ import annotations

import array
from collections import Counter, OrderedDict, defaultdict, deque
from typing import Any

import numpy as np
import pytest
from _support.problems import sphere_problem_bounded_by_five

from saealib import standalone
from saealib.exceptions import ConfigurationError
from saealib.strategies import OptimizationStrategy


class _ValueBox:
    def __init__(self, value: int) -> None:
        self.value = value

    def __hash__(self) -> int:
        return id(self)


class _TaggedList(list):
    tag: str
    extra: bool


class _TaggedDict(OrderedDict):
    tag: str


class _TaggedSet(set):
    tag: str


class _TaggedDeque(deque):
    tag: str


class _SliceRefusingList(list):
    def __setitem__(self, key: Any, value: Any) -> None:
        if isinstance(key, slice):
            raise TypeError("slice assignment refused")
        super().__setitem__(key, value)


def _problem() -> Any:
    return sphere_problem_bounded_by_five()


def test_failed_boundary_restores_bytearray_and_legacy_random_state() -> None:
    class HoldsBuffersAndRandom(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.payload = bytearray(b"abc")
            self.legacy = np.random.RandomState(7)

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Any:
            del population, archive, limit, comparator
            self.payload[0] = ord("z")
            self.payload.extend(b"!")
            self.legacy.random_sample(3)
            raise RuntimeError("buffer failure")

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del results, archive, comparator
            return population

    strategy = HoldsBuffersAndRandom()
    with (
        pytest.raises(RuntimeError, match="buffer failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert strategy.payload == bytearray(b"abc")
    expected = np.random.RandomState(7).random_sample(3)
    np.testing.assert_array_equal(strategy.legacy.random_sample(3), expected)


def test_failed_boundary_restores_container_subclasses_and_their_attributes() -> None:
    class HoldsContainers(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.items = _TaggedList([1, 2])
            self.items.tag = "list"
            self.mapping = _TaggedDict([("a", 1), ("b", 2)])
            self.mapping.tag = "dict"
            self.unique = _TaggedSet({"x", "y"})
            self.unique.tag = "set"
            self.queue = _TaggedDeque([1, 2], maxlen=4)
            self.queue.tag = "deque"

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Any:
            del population, archive, limit, comparator
            self.items.append(3)
            self.items.tag = "changed"
            self.items.extra = True
            self.mapping["c"] = 3
            self.mapping.move_to_end("a")
            self.mapping.tag = "changed"
            self.unique.add("z")
            self.unique.tag = "changed"
            self.queue.append(3)
            self.queue.tag = "changed"
            raise RuntimeError("container failure")

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del results, archive, comparator
            return population

    strategy = HoldsContainers()
    with (
        pytest.raises(RuntimeError, match="container failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert list(strategy.items) == [1, 2]
    assert strategy.items.tag == "list"
    assert not hasattr(strategy.items, "extra")
    assert list(strategy.mapping.items()) == [("a", 1), ("b", 2)]
    assert strategy.mapping.tag == "dict"
    assert strategy.unique == {"x", "y"}
    assert strategy.unique.tag == "set"
    assert list(strategy.queue) == [1, 2]
    assert strategy.queue.maxlen == 4
    assert strategy.queue.tag == "deque"


def test_failed_boundary_restores_objects_inside_tuples_frozensets_and_lists() -> None:
    class HoldsTuples(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.left = _ValueBox(1)
            self.right = _ValueBox(2)
            self.pair = ((1, "atomic"), (2, ("nested", self.left)))
            self.frozen = frozenset((self.right, 7))
            self.atomics = [(1, "a"), ((2, None), ())]

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Any:
            del population, archive, limit, comparator
            self.left.value = 10
            self.right.value = 20
            self.atomics.append((3, "b"))
            raise RuntimeError("tuple failure")

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del results, archive, comparator
            return population

    strategy = HoldsTuples()
    with (
        pytest.raises(RuntimeError, match="tuple failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert strategy.left.value == 1
    assert strategy.right.value == 2
    assert strategy.atomics == [(1, "a"), ((2, None), ())]


def test_failed_boundary_restores_writable_and_readonly_object_arrays() -> None:
    class HoldsObjectArrays(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.first = _ValueBox(1)
            self.second = _ValueBox(2)
            self.objects = np.array([self.first, self.second], dtype=object)
            frozen = np.array([self.first, 5], dtype=object)
            frozen.setflags(write=False)
            self.frozen_objects = frozen

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Any:
            del population, archive, limit, comparator
            self.first.value = 10
            self.second.value = 20
            self.objects[1] = "replacement"
            raise RuntimeError("object array failure")

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del results, archive, comparator
            return population

    strategy = HoldsObjectArrays()
    with (
        pytest.raises(RuntimeError, match="object array failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert strategy.first.value == 1
    assert strategy.second.value == 2
    assert strategy.objects[0] is strategy.first
    assert strategy.objects[1] is strategy.second
    assert strategy.frozen_objects[0] is strategy.first
    assert strategy.frozen_objects.flags.writeable is False


def test_failed_boundary_restores_mappings_and_sets_with_nested_tuple_keys() -> None:
    class HoldsNested(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.box = _ValueBox(3)
            self.mapping: Any = OrderedDict(
                [
                    (("a", 1), (1, "x")),
                    ("nested", (2, self.box)),
                ]
            )
            self.mapping.tag = "ordered"
            self.counts = Counter({"a": 1})
            self.defaults = defaultdict(int, {"x": 1})
            self.unique = {("a", 1), ("b", 2)}

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Any:
            del population, archive, limit, comparator
            self.box.value = 30
            self.mapping[("a", 1)] = 9
            self.mapping.tag = "changed"
            self.counts["a"] += 1
            self.defaults["y"] += 2
            self.unique.add(("c", 3))
            raise RuntimeError("nested mapping failure")

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del results, archive, comparator
            return population

    strategy = HoldsNested()
    with (
        pytest.raises(RuntimeError, match="nested mapping failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert strategy.box.value == 3
    assert list(strategy.mapping.items()) == [
        (("a", 1), (1, "x")),
        ("nested", (2, strategy.box)),
    ]
    assert strategy.mapping.tag == "ordered"
    assert strategy.counts == Counter({"a": 1})
    assert strategy.defaults.default_factory is int
    assert strategy.defaults == {"x": 1}
    assert strategy.unique == {("a", 1), ("b", 2)}


def test_failed_boundary_restores_list_subclass_refusing_slice_assignment() -> None:
    class HoldsList(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.items = _SliceRefusingList([1, 2])

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Any:
            del population, archive, limit, comparator
            self.items.append(3)
            raise RuntimeError("slice refusal failure")

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del results, archive, comparator
            return population

    strategy = HoldsList()
    with (
        pytest.raises(RuntimeError, match="slice refusal failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert list(strategy.items) == [1, 2]


@pytest.mark.parametrize("initially_present", (False, True))
def test_failed_boundary_restores_component_slot_values(
    initially_present: bool,
) -> None:
    class HoldsSlot(OptimizationStrategy):
        __slots__ = ("slot_value",)
        reads = ()

        def __init__(self) -> None:
            self.plain = 0

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Any:
            del population, archive, limit, comparator
            self.slot_value = 5
            self.plain = 1
            raise RuntimeError("slot failure")

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del results, archive, comparator
            return population

    strategy = HoldsSlot()
    if initially_present:
        strategy.slot_value = 1
    with (
        pytest.raises(RuntimeError, match="slot failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert strategy.plain == 0
    if initially_present:
        assert strategy.slot_value == 1
    else:
        assert not hasattr(strategy, "slot_value")


class _ItemBox:
    def __init__(self, value: int) -> None:
        self.value = value

    def __hash__(self) -> int:
        return id(self)


class _RichList(list):
    __slots__ = ("absent", "object_attr", "tuple_attr")


class _RichDict(OrderedDict):
    __slots__ = ("absent", "object_attr", "tuple_attr")


class _RichSet(set):
    __slots__ = ("absent", "object_attr", "tuple_attr")


class _RichDeque(deque):
    __slots__ = ("absent", "object_attr", "tuple_attr")


def test_failed_boundary_restores_rich_list_and_dict_items_and_members() -> None:
    class HoldsRich(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.list_box = _ItemBox(1)
            self.dict_box = _ItemBox(2)
            self.items = _RichList([self.list_box, (2, 3)])
            self.items.tuple_attr = ((1, 2),)
            self.items.object_attr = _ItemBox(3)
            self.mapping = _RichDict([(("key", 1), (4, 5)), ("plain", self.dict_box)])
            self.mapping.tuple_attr = (6, "seven")
            self.mapping.object_attr = _ItemBox(4)

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Any:
            del population, archive, limit, comparator
            self.items[0] = _ItemBox(99)
            self.items.object_attr.value = 30
            self.mapping["plain"] = _ItemBox(98)
            self.mapping.object_attr.value = 40
            raise RuntimeError("rich collection failure")

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del results, archive, comparator
            return population

    strategy = HoldsRich()
    list_box = strategy.list_box
    dict_box = strategy.dict_box
    with (
        pytest.raises(RuntimeError, match="rich collection failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert strategy.items == [list_box, (2, 3)]
    assert strategy.items[0] is list_box
    assert strategy.items.tuple_attr == ((1, 2),)
    assert strategy.items.object_attr.value == 3
    assert list(strategy.mapping.items()) == [
        (("key", 1), (4, 5)),
        ("plain", dict_box),
    ]
    assert strategy.mapping["plain"] is dict_box
    assert strategy.mapping.tuple_attr == (6, "seven")
    assert strategy.mapping.object_attr.value == 4


def test_failed_boundary_restores_rich_set_and_deque_items_and_members() -> None:
    class HoldsRich(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.first = _ItemBox(1)
            self.second = _ItemBox(2)
            self.unique = _RichSet([self.first, ("a", 1)])
            self.unique.tuple_attr = ((2, 3),)
            self.unique.object_attr = _ItemBox(5)
            self.queue = _RichDeque([self.first, (4, 5)], maxlen=4)
            self.queue.tuple_attr = (("nested",),)
            self.queue.object_attr = _ItemBox(6)

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Any:
            del population, archive, limit, comparator
            self.unique.remove(self.first)
            self.unique.add(self.second)
            self.unique.object_attr.value = 50
            self.queue[0] = self.second
            self.queue.object_attr.value = 60
            raise RuntimeError("rich set failure")

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del results, archive, comparator
            return population

    strategy = HoldsRich()
    first = strategy.first
    second = strategy.second
    with (
        pytest.raises(RuntimeError, match="rich set failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert {id(item) for item in strategy.unique} == {
        id(first),
        id(("a", 1)),
    } or first in strategy.unique
    assert first in strategy.unique
    assert ("a", 1) in strategy.unique
    assert second not in strategy.unique
    assert strategy.unique.tuple_attr == ((2, 3),)
    assert strategy.unique.object_attr.value == 5
    assert list(strategy.queue) == [first, (4, 5)]
    assert strategy.queue[0] is first
    assert strategy.queue.tuple_attr == (("nested",),)
    assert strategy.queue.object_attr.value == 6


def test_failed_boundary_restores_excluded_descriptor_values() -> None:
    class ExternalDescriptor:
        def __init__(self) -> None:
            self._value = 1
            self.value = 2
            self._cache = 4
            self._cache_value = 3
            self.broken = False

        @property
        def cache(self) -> int:
            if self.broken:
                raise RuntimeError("cache lookup failed")
            return self._cache_value

        @cache.setter
        def cache(self, value: int) -> None:
            self._cache_value = value
            self.broken = False

        def __get__(self, instance: Any, owner: Any) -> Any:
            del instance, owner
            return self

        def __set__(self, instance: Any, value: Any) -> None:
            del instance, value

    ExternalDescriptor.__module__ = "torch._rollback_fixture"
    descriptor = ExternalDescriptor()
    untouched = ExternalDescriptor()
    probe = ExternalDescriptor()

    class HoldsDescriptor(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.descriptor = descriptor
            self.untouched = untouched
            self.probe = probe

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Any:
            del population, archive, limit, comparator
            descriptor._value = 10
            descriptor.value = 20
            descriptor.cache = 30
            descriptor._cache = 40
            descriptor.broken = True
            probe.broken = True
            raise RuntimeError("descriptor failure")

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del results, archive, comparator
            return population

    strategy = HoldsDescriptor()
    with (
        pytest.warns(RuntimeWarning, match="state held by excluded modules"),
        pytest.raises(RuntimeError, match="descriptor failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert descriptor._value == 1
    assert descriptor.value == 2
    assert descriptor.cache == 3
    assert descriptor._cache == 4
    assert untouched.cache == 3
    assert probe.cache == 3


def test_failed_boundary_reports_uncopyable_opaque_objects_in_containers() -> None:
    class Opaque:
        __slots__ = ()

        def __deepcopy__(self, memo: Any) -> Opaque:
            del memo
            return self

    original = [Opaque()]

    class HoldsOpaque(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.items = original

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Any:
            del population, archive, limit, comparator
            self.items = [Opaque()]
            raise RuntimeError("opaque failure")

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del results, archive, comparator
            return population

    strategy = HoldsOpaque()
    with (
        pytest.raises(ConfigurationError) as raised,
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert raised.value.code == "uncopyable_attribute"
    assert "shares the same opaque object" in str(raised.value)
    assert strategy.items is original


def test_failed_boundary_probes_slotted_object_with_dict_and_absent_slot() -> None:
    class MixedState:
        __slots__ = ("__dict__", "absent", "x")

    mixed = MixedState()
    mixed.x = 1
    mixed.__dict__["x"] = 2
    setattr(mixed, "extra", 3)

    class HoldsMixed(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.mixed = mixed

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Any:
            del population, archive, limit, comparator
            mixed.x = 9
            raise RuntimeError("mixed state failure")

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del results, archive, comparator
            return population

    strategy = HoldsMixed()
    with (
        pytest.raises(RuntimeError, match="mixed state failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert mixed.x == 1
    assert getattr(mixed, "extra") == 3
    assert not hasattr(mixed, "absent")


def test_failed_boundary_restores_sets_whose_equality_raises() -> None:
    class Value:
        def __init__(self, value: int, explode: bool = False) -> None:
            self.value = value
            self.explode = explode

        def __hash__(self) -> int:
            return 1

        def __eq__(self, other: Any) -> bool:
            if isinstance(other, Value) and other.explode:
                raise RuntimeError("equality failed")
            return self is other

    first = Value(1)
    second = Value(2)
    third = Value(3)

    class HoldsUnique(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.unique = {first, second}

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Any:
            del population, archive, limit, comparator
            self.unique.remove(first)
            self.unique.add(third)
            third.explode = True
            raise RuntimeError("set failure")

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del results, archive, comparator
            return population

    strategy = HoldsUnique()
    with (
        pytest.raises(RuntimeError, match="set failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert {id(item) for item in strategy.unique} == {id(first), id(second)}


def test_failed_boundary_restores_flaky_buffers_and_random_state_probes() -> None:
    import random as _random

    class FlakyArrayModule(array.array):
        armed: bool = False

        def tobytes(self) -> bytes:
            if self.armed:
                raise RuntimeError("tobytes failed")
            return super().tobytes()

    class FlakyRandom(_random.Random):
        armed: bool

        def __init__(self, seed: int) -> None:
            super().__init__(seed)
            self.armed = False

        def getstate(self) -> Any:
            if self.armed:
                raise RuntimeError("getstate failed")
            return super().getstate()

        def __deepcopy__(self, memo: Any) -> FlakyRandom:
            del memo
            return type(self)(0)

    class FlakyRandomState(np.random.RandomState):
        armed: bool

        def __init__(self, seed: int) -> None:
            super().__init__(seed)
            self.armed = False

        def get_state(self, *args: Any, **kwargs: Any) -> Any:
            if self.armed:
                raise RuntimeError("get_state failed")
            return super().get_state(*args, **kwargs)

        def __deepcopy__(self, memo: Any) -> FlakyRandomState:
            del memo
            return type(self)(0)

    class FlakyGenerator(np.random.Generator):
        def __init__(self) -> None:
            super().__init__(np.random.PCG64(7))
            self.armed = False

        @property
        def bit_generator(self) -> Any:
            if self.armed:
                self.armed = False
                raise RuntimeError("bit_generator failed")
            return super().bit_generator

    FlakyRandomState.__module__ = "numpy.random.rollback_fixture"
    values: Any = FlakyArrayModule("d", [1.0, 2.0])
    legacy = FlakyRandomState(7)
    python_random = FlakyRandom(7)
    modern = FlakyGenerator()
    expected_python = _random.Random(7).random()
    expected_numpy = np.random.RandomState(7).random_sample()
    expected_modern = np.random.default_rng(7).random()

    class HoldsFlaky(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.values = values
            self.legacy = legacy
            self.generator = python_random
            self.modern = modern

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Any:
            del population, archive, limit, comparator
            self.values[0] = 9.0
            self.legacy.random_sample()
            self.generator.random()
            self.modern.random()
            self.values.armed = True
            self.legacy.armed = True
            self.generator.armed = True
            self.modern.armed = True
            raise RuntimeError("flaky random failure")

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del results, archive, comparator
            return population

    strategy = HoldsFlaky()
    with (
        pytest.raises(RuntimeError, match="flaky random failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert list(values) == [1.0, 2.0]
    assert legacy.random_sample() == expected_numpy
    assert python_random.random() == expected_python
    assert modern.random() == expected_modern


def test_failed_boundary_restores_replaced_arrays_and_odd_equality_values() -> None:
    class UnreadableArray(np.ndarray):
        def __eq__(self, other: Any) -> bool:
            del other
            raise RuntimeError("array comparison failed")

        def __array_function__(
            self, func: Any, types: Any, args: Any, kwargs: Any
        ) -> Any:
            del func, types, args, kwargs
            raise RuntimeError("array function failed")

    class ArrayResult(int):
        def __eq__(self, other: Any) -> Any:
            del other
            return np.array([True, False])

    class RaisingText(str):
        def __eq__(self, other: Any) -> bool:
            del other
            raise RuntimeError("text comparison failed")

    class HoldsOdd(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            initial = np.array([1.0, 2.0]).view(UnreadableArray)
            initial.setflags(write=False)
            self.values = initial
            self.flag = ArrayResult(1)
            self.text = RaisingText("same")

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Any:
            del population, archive, limit, comparator
            replacement = np.array([5.0, 6.0]).view(UnreadableArray)
            replacement.setflags(write=False)
            self.values = replacement
            self.flag = ArrayResult(1)
            self.text = RaisingText("same")
            raise RuntimeError("odd equality failure")

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del results, archive, comparator
            return population

    strategy = HoldsOdd()
    values = strategy.values
    flag = strategy.flag
    text = strategy.text
    with (
        pytest.raises(RuntimeError, match="odd equality failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert strategy.values is values
    assert strategy.flag is flag
    assert strategy.text is text


def test_failed_boundary_probes_slot_only_objects_without_custom_copy() -> None:
    class EmptySlots:
        __slots__ = ()

    original = [EmptySlots()]

    class HoldsEmptySlots(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.items = original

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Any:
            del population, archive, limit, comparator
            self.items = [EmptySlots()]
            raise RuntimeError("slots failure")

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del results, archive, comparator
            return population

    strategy = HoldsEmptySlots()
    with (
        pytest.raises(RuntimeError, match="slots failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert strategy.items is original


def test_failed_boundary_ignores_unreadable_excluded_descriptor_property() -> None:
    class ExcludedDescriptor:
        def __init__(self) -> None:
            self.value = 1
            self.reads = 0

        @property
        def cache(self) -> int:
            self.reads += 1
            if self.reads == 2:
                raise RuntimeError("cache read failed")
            return 3

        def __get__(self, instance: Any, owner: Any) -> Any:
            del instance, owner
            return self

        def __set__(self, instance: Any, value: Any) -> None:
            del instance, value

    ExcludedDescriptor.__module__ = "torch._rollback_property_fixture"
    descriptor = ExcludedDescriptor()

    class HoldsDescriptor(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.descriptor = descriptor

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Any:
            del population, archive, limit, comparator
            descriptor.value = 9
            raise RuntimeError("descriptor property failure")

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del results, archive, comparator
            return population

    strategy = HoldsDescriptor()
    with (
        pytest.warns(RuntimeWarning, match="state held by excluded modules"),
        pytest.raises(RuntimeError, match="descriptor property failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert descriptor.value == 1
