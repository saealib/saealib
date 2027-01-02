"""Rollback contracts for component state held in ordinary Python values."""

from __future__ import annotations

import array
import random
from collections import Counter, OrderedDict, defaultdict, deque
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from _support.problems import sphere_problem_bounded_by_five
from _support.strategy_nodes import CallbackStrategy

from saealib import (
    Optimizer,
    Problem,
    max_fe,
    standalone,
)
from saealib.algorithm import GA
from saealib.crossover import BLXAlpha
from saealib.exceptions import ConfigurationError
from saealib.initializer import LHS
from saealib.mutation import Uniform
from saealib.parent_selection import Sequential
from saealib.strategy import (
    Direct,
    GenerationBased,
)
from saealib.survivor_selection import Truncation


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


class _AppendOnlyList(list):
    tag: str

    def _refuse(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise TypeError("append only")

    def clear(self) -> None:
        self._refuse()

    def __setitem__(self, key: Any, value: Any) -> None:
        del key, value
        self._refuse()

    def __delitem__(self, key: Any) -> None:
        del key
        self._refuse()

    def extend(self, values: Any) -> None:
        del values
        self._refuse()

    def pop(self, index: Any = -1, /) -> Any:
        del index
        self._refuse()

    def remove(self, value: Any) -> None:
        del value
        self._refuse()


class _WriteIgnoringList(list):
    tag: str

    def __setitem__(self, key: Any, value: Any) -> None:
        del key, value

    def clear(self) -> None:
        raise TypeError("list clear refused")


class _RefusingSet(set):
    tag: str

    def clear(self) -> None:
        raise TypeError("set clear refused")

    def update(self, *others: Any) -> None:
        del others
        raise TypeError("set update refused")


class _RefusingDeque(deque):
    tag: str

    def clear(self) -> None:
        raise TypeError("deque clear refused")

    def extend(self, values: Any) -> None:
        del values
        raise TypeError("deque extend refused")


class _SortingDeque(deque):
    def __init__(self, values: Any = (), maxlen: int | None = None) -> None:
        super().__init__(sorted(values), maxlen)

    def clear(self) -> None:
        raise TypeError("deque clear refused")


class _NegativeDeque(deque):
    def __init__(self, values: Any = (), maxlen: int | None = None) -> None:
        items = list(values)
        if any(item < 0 for item in items):
            raise ValueError("negative deque item")
        super().__init__(items, maxlen)

    def clear(self) -> None:
        raise TypeError("deque clear refused")

    def extend(self, values: Any) -> None:
        del values
        raise TypeError("deque extend refused")


class _RefusingOrderedDict(OrderedDict):
    tag: str

    def clear(self) -> None:
        raise TypeError("dict clear refused")

    def __delitem__(self, key: Any) -> None:
        del key
        raise TypeError("dict delete refused")

    def __setitem__(self, key: Any, value: Any) -> None:
        del key, value
        raise TypeError("dict setitem refused")

    def add(self, key: Any, value: Any) -> None:
        OrderedDict.__setitem__(self, key, value)


class _SetItemRefusingOrderedDict(OrderedDict):
    tag: str

    def __setitem__(self, key: Any, value: Any) -> None:
        del key, value
        raise TypeError("dict setitem refused")

    def add(self, key: Any, value: Any) -> None:
        OrderedDict.__setitem__(self, key, value)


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


def _problem() -> Any:
    return sphere_problem_bounded_by_five()


def _list_state_problem() -> Problem:
    return Problem(
        lambda x: float(np.sum(np.asarray(x) ** 2)),
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0] * 3,
        ub=[1.0] * 3,
    )


def _list_state_ga(
    *,
    failures: int = 0,
    make_value: Callable[[Any], Any] | None = None,
    initial: list[Any] | None = None,
) -> GA:
    if make_value is None:

        def make_value(population: Any) -> Any:
            return np.array(population.get_array("x")[0])

    class ListStateGA(GA):
        remaining_failures = failures

        def __init__(self, **options: Any) -> None:
            super().__init__(**options)
            self.best = [None, None] if initial is None else list(initial)

        def tell(self, population, offspring, feedback, *, comparator):
            self.best[0] = make_value(population)
            if ListStateGA.remaining_failures:
                ListStateGA.remaining_failures -= 1
                raise RuntimeError("the real cause")
            return super().tell(population, offspring, feedback, comparator=comparator)

    return ListStateGA(
        crossover=BLXAlpha(prob=0.9, alpha=0.4),
        mutation=Uniform(prob_var=0.3),
        parent_selection=Sequential(),
        survivor_selection=Truncation(),
    )


def test_generation_based_algorithm_can_replace_none_with_array_in_plain_list(
    checked_runtime: Any,
) -> None:
    optimizer = Optimizer(
        _list_state_problem(),
        strategy=GenerationBased(3, algorithm=_list_state_ga()),
        initializer=LHS(8, 8, 3),
        termination=max_fe(40),
    )
    with checked_runtime(optimizer, seed=1) as runtime:
        result = runtime.run()
        algorithm = runtime.optimizer.strategy.algorithm
    assert result.fe == 40
    assert isinstance(algorithm.best[0], np.ndarray)


@pytest.mark.parametrize("strategy_kind", ["direct", "generation"])
def test_failed_algorithm_restores_plain_list_with_array_and_retries(
    strategy_kind: str, checked_runtime: Any
) -> None:
    ga = _list_state_ga(failures=1)
    strategy = (
        Direct(algorithm=ga)
        if strategy_kind == "direct"
        else GenerationBased(3, algorithm=ga)
    )
    optimizer = Optimizer(
        _list_state_problem(),
        strategy=strategy,
        initializer=LHS(8, 8, 3),
        termination=max_fe(40),
    )
    with checked_runtime(optimizer, seed=1) as runtime:
        with pytest.raises(RuntimeError, match="the real cause"):
            runtime.run()
        algorithm = runtime.optimizer.strategy.algorithm
        assert algorithm.best[0] is None
        assert algorithm.best[1] is None
        result = runtime.run()
        assert result.fe == 40
        assert isinstance(algorithm.best[0], np.ndarray)


@pytest.mark.parametrize(
    "initial",
    [pytest.param(None, id="none"), pytest.param([0.0, 0.0], id="numeric")],
)
def test_failed_algorithm_restores_plain_list_with_tensor_and_retries(
    initial: list[float] | None, checked_runtime: Any
) -> None:
    torch = pytest.importorskip("torch")
    ga = _list_state_ga(
        failures=1,
        make_value=lambda population: torch.tensor(population.get_array("x")[0]),
        initial=initial,
    )
    optimizer = Optimizer(
        _list_state_problem(),
        strategy=Direct(algorithm=ga),
        initializer=LHS(8, 8, 3),
        termination=max_fe(40),
    )
    expected = [None, None] if initial is None else [0.0, 0.0]
    with checked_runtime(optimizer, seed=1) as runtime:
        with pytest.raises(RuntimeError, match="the real cause"):
            runtime.run()
        algorithm = runtime.optimizer.strategy.algorithm
        assert algorithm.best == expected
        result = runtime.run()
        assert result.fe == 40
        assert isinstance(algorithm.best[0], torch.Tensor)


def test_generation_based_algorithm_can_replace_plain_dict_key(
    checked_runtime: Any,
) -> None:
    torch = pytest.importorskip("torch")

    class DictStateGA(GA):
        def __init__(self, **options: Any) -> None:
            super().__init__(**options)
            self.seen = {torch.zeros(3): 1}

        def tell(self, population, offspring, feedback, *, comparator):
            self.seen.clear()
            self.seen[torch.tensor(population.get_array("x")[0])] = 1
            return super().tell(population, offspring, feedback, comparator=comparator)

    ga = DictStateGA(
        crossover=BLXAlpha(prob=0.9, alpha=0.4),
        mutation=Uniform(prob_var=0.3),
        parent_selection=Sequential(),
        survivor_selection=Truncation(),
    )
    optimizer = Optimizer(
        _list_state_problem(),
        strategy=GenerationBased(3, algorithm=ga),
        initializer=LHS(8, 8, 3),
        termination=max_fe(40),
    )
    with checked_runtime(optimizer, seed=1) as runtime:
        result = runtime.run()
        algorithm = runtime.optimizer.strategy.algorithm
    assert result.fe == 40
    assert len(algorithm.seen) == 1
    (key,) = algorithm.seen
    assert isinstance(key, torch.Tensor)


def test_failed_boundary_restores_dict_when_item_comparison_raises() -> None:
    class FailingComparisonKey:
        def __init__(self, name: str, *, broken: bool = False) -> None:
            self.name = name
            self.broken = broken

        def __hash__(self) -> int:
            if self.broken:
                raise TypeError("hashing refused")
            return id(self)

        def __eq__(self, other: Any) -> Any:
            if self.broken:
                return np.array([True, False])
            return self is other

    original = FailingComparisonKey("original")
    mapping = {original: 1}
    replacement = FailingComparisonKey("replacement")

    def change(_strategy: Any, _population: Any, _archive: Any) -> None:
        del _strategy, _population, _archive
        mapping.pop(original)
        mapping[replacement] = 2
        replacement.broken = True

    strategy = CallbackStrategy(
        state={"mapping": mapping},
        on_propose=change,
        error="mapping failure",
    )
    with (
        pytest.raises(RuntimeError, match="mapping failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert list(strategy.mapping) == [original]
    assert strategy.mapping[original] == 1


def test_failed_boundary_restores_bytearray_and_legacy_random_state() -> None:
    strategy = CallbackStrategy(
        state={"payload": bytearray(b"abc"), "legacy": np.random.RandomState(7)},
        on_propose=lambda s, _p, _a: (
            s.payload.__setitem__(0, ord("z")),
            s.payload.extend(b"!"),
            s.legacy.random_sample(3),
        ),
        error="buffer failure",
    )
    with (
        pytest.raises(RuntimeError, match="buffer failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert strategy.payload == bytearray(b"abc")
    expected = np.random.RandomState(7).random_sample(3)
    np.testing.assert_array_equal(strategy.legacy.random_sample(3), expected)


def test_failed_boundary_restores_container_subclasses_and_their_attributes() -> None:
    items = _TaggedList([1, 2])
    items.tag = "list"
    mapping = _TaggedDict([("a", 1), ("b", 2)])
    mapping.tag = "dict"
    unique = _TaggedSet({"x", "y"})
    unique.tag = "set"
    queue = _TaggedDeque([1, 2], maxlen=4)
    queue.tag = "deque"
    strategy = CallbackStrategy(
        state={
            "items": items,
            "mapping": mapping,
            "unique": unique,
            "queue": queue,
        },
        on_propose=lambda s, _p, _a: (
            s.items.append(3),
            setattr(s.items, "tag", "changed"),
            setattr(s.items, "extra", True),
            s.mapping.__setitem__("c", 3),
            s.mapping.move_to_end("a"),
            setattr(s.mapping, "tag", "changed"),
            s.unique.add("z"),
            setattr(s.unique, "tag", "changed"),
            s.queue.append(3),
            setattr(s.queue, "tag", "changed"),
        ),
        error="container failure",
    )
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
    left = _ValueBox(1)
    right = _ValueBox(2)
    atomics = [(1, "a"), ((2, None), ())]
    strategy = CallbackStrategy(
        state={
            "left": left,
            "right": right,
            "pair": ((1, "atomic"), (2, ("nested", left))),
            "frozen": frozenset((right, 7)),
            "atomics": atomics,
        },
        on_propose=lambda s, _p, _a: (
            setattr(s.left, "value", 10),
            setattr(s.right, "value", 20),
            s.atomics.append((3, "b")),
        ),
        error="tuple failure",
    )
    with (
        pytest.raises(RuntimeError, match="tuple failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert strategy.left.value == 1
    assert strategy.right.value == 2
    assert strategy.atomics == [(1, "a"), ((2, None), ())]


def test_failed_boundary_restores_writable_and_readonly_object_arrays() -> None:
    first = _ValueBox(1)
    second = _ValueBox(2)
    frozen = np.array([first, 5], dtype=object)
    frozen.setflags(write=False)
    strategy = CallbackStrategy(
        state={
            "first": first,
            "second": second,
            "objects": np.array([first, second], dtype=object),
            "frozen_objects": frozen,
        },
        on_propose=lambda s, _p, _a: (
            setattr(s.first, "value", 10),
            setattr(s.second, "value", 20),
            s.objects.__setitem__(1, "replacement"),
        ),
        error="object array failure",
    )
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
    box = _ValueBox(3)
    mapping: Any = OrderedDict(
        [
            (("a", 1), (1, "x")),
            ("nested", (2, box)),
        ]
    )
    mapping.tag = "ordered"
    strategy = CallbackStrategy(
        state={
            "box": box,
            "mapping": mapping,
            "counts": Counter({"a": 1}),
            "defaults": defaultdict(int, {"x": 1}),
            "unique": {("a", 1), ("b", 2)},
        },
        on_propose=lambda s, _p, _a: (
            setattr(s.box, "value", 30),
            s.mapping.__setitem__(("a", 1), 9),
            setattr(s.mapping, "tag", "changed"),
            s.counts.__setitem__("a", s.counts["a"] + 1),
            s.defaults.__setitem__("y", s.defaults["y"] + 2),
            s.unique.add(("c", 3)),
        ),
        error="nested mapping failure",
    )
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
    strategy = CallbackStrategy(
        state={"items": _SliceRefusingList([1, 2])},
        on_propose=lambda s, _p, _a: s.items.append(3),
        error="slice refusal failure",
    )
    with (
        pytest.raises(RuntimeError, match="slice refusal failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert list(strategy.items) == [1, 2]


def test_failed_boundary_restores_list_subclass_refusing_mutation() -> None:
    items = _AppendOnlyList([1, 2])
    items.tag = "original"
    attempts = 0

    def propose(strategy: Any, _population: Any, _archive: Any) -> None:
        nonlocal attempts
        attempts += 1
        strategy.items.append(3)
        setattr(strategy.items, "tag", "changed")
        if attempts == 1:
            raise RuntimeError("append only failure")

    strategy = CallbackStrategy(state={"items": items}, on_propose=propose)
    with standalone(strategy, problem=_problem()):
        with pytest.raises(RuntimeError, match="append only failure"):
            strategy.propose(None, None, limit=None)
        assert list(strategy.items) == [1, 2]
        assert strategy.items.tag == "original"
        strategy.propose(None, None, limit=None)
    assert list(strategy.items) == [1, 2, 3]
    assert strategy.items.tag == "changed"


def test_failed_boundary_restores_list_subclass_ignoring_writes() -> None:
    items = _WriteIgnoringList([1, 2])
    items.tag = "original"
    attempts = 0

    def propose(strategy: Any, _population: Any, _archive: Any) -> None:
        nonlocal attempts
        attempts += 1
        strategy.items.append(3)
        setattr(strategy.items, "tag", "changed")
        if attempts == 1:
            raise RuntimeError("ignored write failure")

    strategy = CallbackStrategy(state={"items": items}, on_propose=propose)
    with standalone(strategy, problem=_problem()):
        with pytest.raises(RuntimeError, match="ignored write failure"):
            strategy.propose(None, None, limit=None)
        assert list(strategy.items) == [1, 2]
        assert strategy.items.tag == "original"
        strategy.propose(None, None, limit=None)
    assert list(strategy.items) == [1, 2, 3]
    assert strategy.items.tag == "changed"


def test_failed_boundary_restores_set_subclass_refusing_mutation() -> None:
    unique = _RefusingSet({"x", "y"})
    unique.tag = "original"
    attempts = 0

    def propose(strategy: Any, _population: Any, _archive: Any) -> None:
        nonlocal attempts
        attempts += 1
        strategy.unique.add("z")
        setattr(strategy.unique, "tag", "changed")
        if attempts == 1:
            raise RuntimeError("set refusal failure")

    strategy = CallbackStrategy(state={"unique": unique}, on_propose=propose)
    with standalone(strategy, problem=_problem()):
        with pytest.raises(RuntimeError, match="set refusal failure"):
            strategy.propose(None, None, limit=None)
        assert strategy.unique == {"x", "y"}
        assert strategy.unique.tag == "original"
        strategy.propose(None, None, limit=None)
    assert strategy.unique == {"x", "y", "z"}
    assert strategy.unique.tag == "changed"


def test_failed_boundary_restores_deque_subclass_refusing_mutation() -> None:
    queue = _RefusingDeque([1, 2], maxlen=4)
    queue.tag = "original"
    attempts = 0

    def propose(strategy: Any, _population: Any, _archive: Any) -> None:
        nonlocal attempts
        attempts += 1
        strategy.queue.append(3)
        setattr(strategy.queue, "tag", "changed")
        if attempts == 1:
            raise RuntimeError("deque refusal failure")

    strategy = CallbackStrategy(state={"queue": queue}, on_propose=propose)
    with standalone(strategy, problem=_problem()):
        with pytest.raises(RuntimeError, match="deque refusal failure"):
            strategy.propose(None, None, limit=None)
        assert list(strategy.queue) == [1, 2]
        assert strategy.queue.maxlen == 4
        assert strategy.queue.tag == "original"
        strategy.propose(None, None, limit=None)
    assert list(strategy.queue) == [1, 2, 3]
    assert strategy.queue.maxlen == 4
    assert strategy.queue.tag == "changed"


def test_failed_boundary_restores_deque_subclass_starting_order() -> None:
    queue = _SortingDeque([1, 2], maxlen=4)
    attempts = 0

    def propose(strategy: Any, _population: Any, _archive: Any) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            strategy.queue.appendleft(3)
            return
        strategy.queue.append(4)
        if attempts == 2:
            raise RuntimeError("deque order failure")

    strategy = CallbackStrategy(state={"queue": queue}, on_propose=propose)
    with standalone(strategy, problem=_problem()):
        strategy.propose(None, None, limit=None)
        assert list(deque.__iter__(strategy.queue)) == [3, 1, 2]
        with pytest.raises(RuntimeError, match="deque order failure"):
            strategy.propose(None, None, limit=None)
        assert list(deque.__iter__(strategy.queue)) == [3, 1, 2]
        strategy.propose(None, None, limit=None)
    assert list(deque.__iter__(strategy.queue)) == [3, 1, 2, 4]


def test_failed_boundary_preserves_error_for_deque_refusing_negative_items() -> None:
    queue = _NegativeDeque([1, 2])
    attempts = 0

    def propose(strategy: Any, _population: Any, _archive: Any) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            strategy.queue.append(-1)
            raise RuntimeError("negative item failure")
        strategy.queue.append(3)

    strategy = CallbackStrategy(state={"queue": queue}, on_propose=propose)
    with standalone(strategy, problem=_problem()):
        with pytest.raises(RuntimeError, match="negative item failure"):
            strategy.propose(None, None, limit=None)
        assert list(deque.__iter__(strategy.queue)) == [1, 2]
        strategy.propose(None, None, limit=None)
    assert list(deque.__iter__(strategy.queue)) == [1, 2, 3]


def test_failed_boundary_restores_ordered_dict_subclass_refusing_mutation() -> None:
    mapping = _RefusingOrderedDict()
    mapping.add("x", 1)
    mapping.tag = "original"
    attempts = 0

    def propose(strategy: Any, _population: Any, _archive: Any) -> None:
        nonlocal attempts
        attempts += 1
        strategy.mapping.add("y", 2)
        setattr(strategy.mapping, "tag", "changed")
        if attempts == 1:
            raise RuntimeError("ordered dict refusal failure")

    strategy = CallbackStrategy(state={"mapping": mapping}, on_propose=propose)
    with standalone(strategy, problem=_problem()):
        with pytest.raises(RuntimeError, match="ordered dict refusal failure"):
            strategy.propose(None, None, limit=None)
        assert list(strategy.mapping.items()) == [("x", 1)]
        assert strategy.mapping.tag == "original"
        strategy.propose(None, None, limit=None)
    assert list(strategy.mapping.items()) == [("x", 1), ("y", 2)]
    assert strategy.mapping.tag == "changed"


def test_failed_boundary_restores_ordered_dict_refusing_only_setitem() -> None:
    mapping = _SetItemRefusingOrderedDict()
    mapping.add("b", 2)
    mapping.add("a", 1)
    mapping.tag = "original"
    attempts = 0

    def propose(strategy: Any, _population: Any, _archive: Any) -> None:
        nonlocal attempts
        attempts += 1
        strategy.mapping.move_to_end("b")
        strategy.mapping.add("y", 2)
        setattr(strategy.mapping, "tag", "changed")
        if attempts == 1:
            raise RuntimeError("setitem refusal failure")

    strategy = CallbackStrategy(state={"mapping": mapping}, on_propose=propose)
    with standalone(strategy, problem=_problem()):
        with pytest.raises(RuntimeError, match="setitem refusal failure"):
            strategy.propose(None, None, limit=None)
        assert list(strategy.mapping.items()) == [("b", 2), ("a", 1)]
        assert strategy.mapping.tag == "original"
        strategy.propose(None, None, limit=None)
    assert list(strategy.mapping.items()) == [
        ("a", 1),
        ("b", 2),
        ("y", 2),
    ]
    assert strategy.mapping.tag == "changed"


@pytest.mark.parametrize("initially_present", (False, True))
def test_failed_boundary_restores_component_slot_values(
    initially_present: bool,
) -> None:
    class HoldsSlot(CallbackStrategy):
        __slots__ = ("slot_value",)

    strategy = HoldsSlot(
        state={"plain": 0},
        on_propose=lambda s, _p, _a: (
            setattr(s, "slot_value", 5),
            setattr(s, "plain", 1),
        ),
        error="slot failure",
    )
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


def test_failed_boundary_restores_rich_list_and_dict_items_and_members() -> None:
    list_box = _ItemBox(1)
    dict_box = _ItemBox(2)
    items = _RichList([list_box, (2, 3)])
    items.tuple_attr = ((1, 2),)
    items.object_attr = _ItemBox(3)
    mapping = _RichDict([(("key", 1), (4, 5)), ("plain", dict_box)])
    mapping.tuple_attr = (6, "seven")
    mapping.object_attr = _ItemBox(4)
    strategy = CallbackStrategy(
        state={
            "list_box": list_box,
            "dict_box": dict_box,
            "items": items,
            "mapping": mapping,
        },
        on_propose=lambda s, _p, _a: (
            s.items.__setitem__(0, _ItemBox(99)),
            setattr(s.items.object_attr, "value", 30),
            s.mapping.__setitem__("plain", _ItemBox(98)),
            setattr(s.mapping.object_attr, "value", 40),
        ),
        error="rich collection failure",
    )
    with (
        pytest.raises(RuntimeError, match="rich collection failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert strategy.items == [strategy.list_box, (2, 3)]
    assert strategy.items[0] is strategy.list_box
    assert strategy.items.tuple_attr == ((1, 2),)
    assert strategy.items.object_attr.value == 3
    assert list(strategy.mapping.items()) == [
        (("key", 1), (4, 5)),
        ("plain", strategy.dict_box),
    ]
    assert strategy.mapping["plain"] is strategy.dict_box
    assert strategy.mapping.tuple_attr == (6, "seven")
    assert strategy.mapping.object_attr.value == 4


def test_failed_boundary_restores_rich_set_and_deque_items_and_members() -> None:
    first = _ItemBox(1)
    second = _ItemBox(2)
    unique = _RichSet([first, ("a", 1)])
    unique.tuple_attr = ((2, 3),)
    unique.object_attr = _ItemBox(5)
    queue = _RichDeque([first, (4, 5)], maxlen=4)
    queue.tuple_attr = (("nested",),)
    queue.object_attr = _ItemBox(6)
    strategy = CallbackStrategy(
        state={
            "first": first,
            "second": second,
            "unique": unique,
            "queue": queue,
        },
        on_propose=lambda s, _p, _a: (
            s.unique.remove(s.first),
            s.unique.add(s.second),
            setattr(s.unique.object_attr, "value", 50),
            s.queue.__setitem__(0, s.second),
            setattr(s.queue.object_attr, "value", 60),
        ),
        error="rich set failure",
    )
    with (
        pytest.raises(RuntimeError, match="rich set failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert strategy.first in strategy.unique
    assert ("a", 1) in strategy.unique
    assert strategy.second not in strategy.unique
    assert strategy.unique.tuple_attr == ((2, 3),)
    assert strategy.unique.object_attr.value == 5
    assert list(strategy.queue) == [strategy.first, (4, 5)]
    assert strategy.queue[0] is strategy.first
    assert strategy.queue.tuple_attr == (("nested",),)
    assert strategy.queue.object_attr.value == 6


def test_failed_boundary_reports_uncopyable_opaque_objects_in_containers() -> None:
    class Opaque:
        __slots__ = ()

        def __deepcopy__(self, memo: Any) -> Opaque:
            del memo
            return self

    original = [Opaque()]
    strategy = CallbackStrategy(
        state={"items": original},
        on_propose=lambda s, _p, _a: setattr(s, "items", [Opaque()]),
        error="opaque failure",
    )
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
    strategy = CallbackStrategy(
        state={"mixed": mixed},
        on_propose=lambda _s, _p, _a: setattr(mixed, "x", 9),
        error="mixed state failure",
    )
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
    strategy = CallbackStrategy(
        state={"unique": {first, second}},
        on_propose=lambda s, _p, _a: (
            s.unique.remove(first),
            s.unique.add(third),
            setattr(third, "explode", True),
        ),
        error="set failure",
    )
    with (
        pytest.raises(RuntimeError, match="set failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert {id(item) for item in strategy.unique} == {id(first), id(second)}


def test_failed_boundary_restores_buffers_and_random_states() -> None:
    values: Any = array.array("d", [1.0, 2.0])
    legacy = np.random.RandomState(7)
    python_random = random.Random(7)
    modern = np.random.default_rng(7)
    expected_python = random.Random(7).random()
    expected_numpy = np.random.RandomState(7).random_sample()
    expected_modern = np.random.default_rng(7).random()
    strategy = CallbackStrategy(
        state={
            "values": values,
            "legacy": legacy,
            "generator": python_random,
            "modern": modern,
        },
        on_propose=lambda s, _p, _a: (
            s.values.__setitem__(0, 9.0),
            s.legacy.random_sample(),
            s.generator.random(),
            s.modern.random(),
        ),
        error="random failure",
    )
    with (
        pytest.raises(RuntimeError, match="random failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert list(values) == [1.0, 2.0]
    assert legacy.random_sample() == expected_numpy
    assert python_random.random() == expected_python
    assert modern.random() == expected_modern


def test_failed_boundary_restores_replaced_arrays_and_odd_equality_values() -> None:
    class UnreadableArray(np.ndarray):
        def __eq__(self, other: Any) -> Any:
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

    initial = np.array([1.0, 2.0]).view(UnreadableArray)
    initial.setflags(write=False)
    flag = ArrayResult(1)
    text = RaisingText("same")
    strategy = CallbackStrategy(
        state={"values": initial, "flag": flag, "text": text},
        on_propose=lambda s, _p, _a: (
            setattr(s, "values", _readonly_replacement(UnreadableArray)),
            setattr(s, "flag", ArrayResult(1)),
            setattr(s, "text", RaisingText("same")),
        ),
        error="odd equality failure",
    )
    with (
        pytest.raises(RuntimeError, match="odd equality failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert strategy.values is initial
    assert strategy.flag is flag
    assert strategy.text is text


def _readonly_replacement(cls: type[np.ndarray]) -> np.ndarray:
    replacement = np.array([5.0, 6.0]).view(cls)
    replacement.setflags(write=False)
    return replacement


def test_failed_boundary_probes_slot_only_objects_without_custom_copy() -> None:
    class EmptySlots:
        __slots__ = ()

    original = [EmptySlots()]
    strategy = CallbackStrategy(
        state={"items": original},
        on_propose=lambda s, _p, _a: setattr(s, "items", [EmptySlots()]),
        error="slots failure",
    )
    with (
        pytest.raises(RuntimeError, match="slots failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert strategy.items is original


def test_failed_boundary_continues_restoring_after_one_node_fails() -> None:
    class RefusingStateRandom(random.Random):
        def setstate(self, state: Any) -> None:
            del state
            raise TypeError("setstate refused")

        def __deepcopy__(self, memo: Any) -> random.Random:
            del memo
            return random.Random(0)

    items = [1]
    strategy = CallbackStrategy(
        state={"items": items, "z_bad": RefusingStateRandom(7), "changed": 0},
        on_propose=lambda s, _p, _a: (
            s.z_bad.random(),
            s.items.append(2),
            setattr(s, "changed", 1),
        ),
        error="first failure",
    )
    with (
        pytest.raises(TypeError, match="setstate refused"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert items == [1]
    assert strategy.changed == 0


def _unreadable(name: str, base: type, *arguments: Any) -> Any:
    """Return a base whose named read raises while it is armed."""

    def read(self: Any, *args: Any) -> Any:
        if self.armed:
            raise RuntimeError(f"{name} failed")
        return getattr(base, name)(self, *args)

    body: dict[str, Any] = {name: read, "armed": False}
    if base is random.Random:
        body["__deepcopy__"] = lambda self, memo: made(*arguments)
    made: Any = type("Unreadable", (base,), body)
    if base is np.random.RandomState:
        made.__module__ = "numpy.random.rollback_fixture"
    return made(*arguments)


@pytest.mark.parametrize(
    ("name", "base", "arguments", "change", "content"),
    [
        (
            "tobytes",
            array.array,
            ("d", [1.0, 2.0]),
            lambda value: value.__setitem__(0, 9.0),
            list,
        ),
        ("getstate", random.Random, (7,), random.Random.random, random.Random.random),
        (
            "get_state",
            np.random.RandomState,
            (7,),
            lambda value: value.random_sample(),
            lambda value: value.random_sample(),
        ),
    ],
    ids=("array", "random", "random-state"),
)
def test_failed_boundary_restores_a_value_that_cannot_be_read(
    name: str, base: type, arguments: tuple[Any, ...], change: Any, content: Any
) -> None:
    value = _unreadable(name, base, *arguments)

    def spend(strategy: Any, _population: Any, _archive: Any) -> None:
        change(strategy.value)
        strategy.value.armed = True

    strategy = CallbackStrategy(
        state={"value": value}, on_propose=spend, error="the call failed"
    )
    with (
        pytest.raises(RuntimeError, match="the call failed"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    value.armed = False
    assert content(value) == content(base(*arguments))
