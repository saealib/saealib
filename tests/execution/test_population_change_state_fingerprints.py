"""Population-change warnings describe the running state they found changed."""

from __future__ import annotations

import warnings
from collections import OrderedDict, deque
from typing import Any

import numpy as np
from _support.composite_optimizers import RelayOptimizer
from _support.problems import branch_sphere_problem
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_builders import GA_OPERATOR_FIELDS, baseline_ga

from saealib import (
    GA,
    DirectStrategy,
    Optimizer,
    RandomInitializer,
    ReplaceInPopulation,
    max_gen,
)


class _Box:
    def __init__(self, value: int) -> None:
        self.value = value


class _SlottedBox:
    __slots__ = ("absent", "value")

    def __init__(self, value: int) -> None:
        self.value = value


class _ListWithSlots(list):
    __slots__ = ("absent", "tag")


class _DictWithSlots(dict):
    __slots__ = ("absent", "tag")


class _TaggedList(list):
    tag: str


class _TaggedOrderedDict(OrderedDict):
    tag: str


class _TaggedDeque(deque):
    tag: str


class _ListWithDictAndSlots(list):
    __slots__ = ("__dict__", "absent", "tag")


class _DictWithSlotsAndDict(dict):
    __slots__ = ("__dict__", "tag")


class _ObjectWithDictAndSlots:
    __slots__ = ("__dict__", "absent", "value")

    def __init__(self, value: int) -> None:
        self.value = value


class _FlakyArray(np.ndarray):
    armed = False

    @property
    def shape(self) -> tuple[int, ...]:  # ty: ignore[incompatible-property-override]
        if type(self).armed:
            type(self).armed = False
            raise RuntimeError("shape unavailable")
        return np.ndarray.shape.__get__(self)


class _FlakyScalar(np.int64):
    armed = False

    def tobytes(self, order: Any = "C") -> bytes:
        del order
        if type(self).armed:
            type(self).armed = False
            raise RuntimeError("bytes unavailable")
        return super().tobytes()


def test_population_change_warning_fingerprints_nested_running_values(
    checked_runtime: Any,
) -> None:
    problem = branch_sphere_problem()
    base = baseline_ga(problem)
    fields = {name: getattr(base, name) for name in GA_OPERATOR_FIELDS}

    class MethodOwner:
        def method(self) -> int:
            return 3

    owner = MethodOwner()
    first = _Box(1)
    second = _Box(2)
    readonly = np.array([1.0, 2.0])
    readonly.setflags(write=False)
    object_array = np.array([first, second], dtype=object)
    slotted_list = _ListWithSlots([1, ("a", 2)])
    slotted_list.tag = "slots"
    slotted_dict = _DictWithSlots([("a", 1)])
    slotted_dict.tag = "slots"
    tagged_list = _TaggedList([1, ("b", 2)])
    tagged_list.tag = "dict"
    tagged_dict = _TaggedOrderedDict([("a", 1)])
    tagged_dict.tag = "dict"
    tagged_deque = _TaggedDeque([1, 2])
    tagged_deque.tag = "deque"
    cyclic: list[Any] = []
    cyclic.append(cyclic)
    duplicate_list = _ListWithDictAndSlots([1, (2, 3)])
    duplicate_list.tag = "slot"
    duplicate_list.__dict__["tag"] = "dict"
    duplicate_dict = _DictWithSlotsAndDict([("a", 1)])
    duplicate_dict.tag = "slot"
    duplicate_dict.__dict__["tag"] = "dict"
    duplicate_object = _ObjectWithDictAndSlots(1)
    duplicate_object.__dict__["value"] = 2

    class StatefulGA(GA):
        __slots__ = ("changed_box", "empty_slot", "slot_value")

        def __init__(self) -> None:
            super().__init__(**fields)
            self.changed_box = _Box(1)
            self.slot_value = 7
            self.plain = None
            self.scalar = np.int64(4)
            self.number = 1.5
            self.text = "state"
            self.kind = _Box
            self.function = len
            self.method = owner.method
            self.objects = object_array
            self.readonly = readonly
            self.readonly_alias = readonly
            self.first = first
            self.second = second
            self.repeated = [first, first]
            self.cyclic = cyclic
            self.slotted = _SlottedBox(5)
            self.duplicate_list = duplicate_list
            self.duplicate_dict = duplicate_dict
            self.duplicate_object = duplicate_object
            self.slotted_list = slotted_list
            self.slotted_dict = slotted_dict
            self.tagged_list = tagged_list
            self.tagged_dict = tagged_dict
            self.tagged_deque = tagged_deque
            self.queue = deque([1, 2])
            self.unique = {"b", "a"}
            self.frozen = frozenset({2, 1})
            self.pair = (1, ("nested", 2))
            self.mutated = False

        def ask(
            self, population: Any, archive: Any, *, n_offspring: Any, comparator: Any
        ) -> Any:
            if not self.mutated:
                self.mutated = True
                self.changed_box.value += 1
            return super().ask(
                population,
                archive,
                n_offspring=n_offspring,
                comparator=comparator,
            )

    child = Optimizer(
        problem.derive(),
        strategy=DirectStrategy(1, algorithm=StatefulGA()),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(4),
    )

    def action(target: Optimizer, step: int) -> None:
        if step != 3:
            return
        population = target.observation.population
        row = population.extract([0])
        row.update_array("x", np.array([[0.55, 0.66]]))
        row.update_array("f", np.array([[4.0]]))
        row._data["id"][0] = 999
        row._run_token = None
        target_id = int(population.get_array("id")[1])
        strategy = target.strategy
        assert strategy is not None
        algorithm = strategy.algorithm
        _FlakyArray.armed = True
        object.__setattr__(
            algorithm,
            "bad_array",
            np.array([1.0, 2.0]).view(_FlakyArray),
        )
        _FlakyScalar.armed = True
        object.__setattr__(algorithm, "bad_scalar", _FlakyScalar(4))
        target.request(ReplaceInPopulation(ids=[target_id], rows=row))

    root = RelayOptimizer(child, action=action, problem=problem)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with checked_runtime(root, seed=1, evaluator=ScriptedEvaluator()) as runtime:
            for _ in range(4):
                runtime.step()
    messages = [str(item.message) for item in caught]
    matching = [
        message for message in messages if "StatefulGA keeps running state" in message
    ]
    assert len(matching) == 1
    assert "'changed_box'" in matching[0]
    assert "'mutated'" in matching[0]
    assert "'bad_array'" in matching[0]
    assert "'bad_scalar'" in matching[0]
