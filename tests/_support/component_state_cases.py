"""User-authored components for state and rebuild conformance checks."""

from __future__ import annotations

import copy
import functools
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any, cast

import numpy as np

from saealib.component import (
    Component,
    Role,
    RoleMethod,
    register_role,
    runtime_parameters,
)
from saealib.core import build_from_spec, build_tree, capture_configuration
from saealib.crossover import Crossover
from saealib.mutation import Mutation
from saealib.surrogate import Surrogate, SurrogatePrediction

STATE_CALLS: list[int] = []
FAIL_NEXT_STATE_CALL: list[bool] = [False]
MUTATION_TRACE: list[tuple[int, float, np.ndarray, np.ndarray, Any]] = []
SURROGATE_PREDICTIONS: list[np.ndarray] = []
DEFAULT_OBJECT_MARKER = object()


class StateMutation(Mutation):
    """A mutation whose output exposes its stored state."""

    def __init__(self, shift: float = 0.0) -> None:
        self.shift = shift
        self.count = 0

    def change_held_state(self) -> None:
        pass

    def held_state(self) -> Any:
        return self.count

    def transfer_held_state_to(self, target: StateMutation) -> None:
        del target

    def mutate_batch(self, candidates_batch, mutate_range, rng=None):
        del rng
        self.count += 1
        STATE_CALLS.append(self.count)
        self.change_held_state()
        if FAIL_NEXT_STATE_CALL[0]:
            FAIL_NEXT_STATE_CALL[0] = False
            raise RuntimeError("the mutation failed once")
        low, high = mutate_range
        candidates = np.asarray(candidates_batch, dtype=float)
        result = np.clip(
            candidates + self.shift + self.count,
            low,
            high,
        )
        MUTATION_TRACE.append(
            (
                self.count,
                self.shift,
                np.array(candidates, copy=True),
                np.array(result, copy=True),
                self.held_state(),
            )
        )
        return result


class FailingStateMutation(StateMutation):
    def mutate_batch(self, candidates_batch, mutate_range, rng=None):
        del rng
        self.count += 1
        STATE_CALLS.append(self.count)
        if FAIL_NEXT_STATE_CALL[0]:
            FAIL_NEXT_STATE_CALL[0] = False
            raise RuntimeError("the mutation failed once")
        low, high = mutate_range
        return np.clip(
            np.asarray(candidates_batch, dtype=float) + self.shift + self.count,
            low,
            high,
        )


class Child(Component):
    def __init__(self, value: int = 2) -> None:
        self.value = value
        self.calls = 0

    def bump(self) -> int:
        self.calls += 1
        return self.value + self.calls


register_role(
    Child,
    Role(
        name="state_child",
        methods=(RoleMethod("bump", (), "the incremented child value"),),
    ),
)


class ContainerStateMutation(StateMutation):
    def __init__(self, child: Child, *, shift: float = 0.25) -> None:
        super().__init__(shift)
        self.values: dict[str, Any] = {"child": [child], "count": Counter(a=3)}

    def change_held_state(self) -> None:
        self.values["child"][0].bump()
        self.values["count"]["a"] += 1

    def held_state(self) -> Any:
        child = self.values["child"][0]
        return child.value, child.calls, self.values["count"]["a"]

    def transfer_held_state_to(self, target: StateMutation) -> None:
        assert isinstance(target, ContainerStateMutation)
        outgoing_child = self.values["child"][0]
        incoming_child = target.values["child"][0]
        incoming_child.value = outgoing_child.value
        incoming_child.calls = outgoing_child.calls
        target.values["count"].clear()
        target.values["count"].update(self.values["count"])


class SharedStateMutation(StateMutation):
    def __init__(self, shift: float = 0.5) -> None:
        super().__init__(shift)
        value = [1, 2]
        self.left = value
        self.right = value

    def change_held_state(self) -> None:
        self.left.append(len(self.left) + 1)

    def held_state(self) -> Any:
        return tuple(self.left), self.left is self.right

    def transfer_held_state_to(self, target: StateMutation) -> None:
        assert isinstance(target, SharedStateMutation)
        target.left, target.right = copy.deepcopy((self.left, self.right))


class DynamicChildrenMutation(StateMutation):
    def __init__(self, children: list[Child], *, shift: float = 0.625) -> None:
        super().__init__(shift)
        self.children = children

    def change_held_state(self) -> None:
        for child in self.children:
            child.bump()

    def held_state(self) -> Any:
        return tuple((child.value, child.calls) for child in self.children)

    def transfer_held_state_to(self, target: StateMutation) -> None:
        assert isinstance(target, DynamicChildrenMutation)
        assert len(target.children) == len(self.children)
        for incoming_child, outgoing_child in zip(target.children, self.children):
            incoming_child.value = outgoing_child.value
            incoming_child.calls = outgoing_child.calls


class BoundStateMutation(StateMutation):
    def __init__(self, child: Child, *, shift: float = 0.75) -> None:
        super().__init__(shift)
        self.child = child
        self.method = self.child.bump
        self.partial = functools.partial(self.child.bump)

    def change_held_state(self) -> None:
        self.method()
        self.partial()

    def held_state(self) -> Any:
        return self.child.value, self.child.calls

    def transfer_held_state_to(self, target: StateMutation) -> None:
        assert isinstance(target, BoundStateMutation)
        target.child.value = self.child.value
        target.child.calls = self.child.calls


class SlotsStateMutation(StateMutation):
    __slots__ = ("slot_marker", "slot_value")

    def __init__(self, shift: float = 1.0) -> None:
        super().__init__(shift)
        self.slot_value = [3, 4]
        marker = object()
        self.slot_marker = marker
        self.values = {marker}

    def change_held_state(self) -> None:
        self.slot_value.append(len(self.slot_value) + 1)

    def held_state(self) -> Any:
        return tuple(self.slot_value), self.slot_marker is next(iter(self.values))

    def transfer_held_state_to(self, target: StateMutation) -> None:
        assert isinstance(target, SlotsStateMutation)
        target.slot_value, target.slot_marker, target.values = copy.deepcopy(
            (self.slot_value, self.slot_marker, self.values)
        )


class SlotsAliasMutation(StateMutation):
    __slots__ = ("slot_value",)

    def __init__(self, shift: float = 1.125) -> None:
        super().__init__(shift)
        marker = object()
        self.slot_value = marker
        self.values = {marker}


class DefaultChildMutation(StateMutation):
    def __init__(self, child: Child = Child(17), *, shift: float = 1.375) -> None:
        super().__init__(shift)
        self.child = child


class ChildResetMutation(StateMutation):
    def __init__(self, child: Child, shift: float = 1.875) -> None:
        super().__init__(shift)
        self.child_state = child

    def mutate_batch(self, candidates_batch, mutate_range, rng=None):
        self.shift += self.child_state.bump()
        return super().mutate_batch(candidates_batch, mutate_range, rng)


@dataclass
class DataclassStateMutation(StateMutation):
    label: str = "dataclass"
    shift: float = 1.25

    def __post_init__(self) -> None:
        StateMutation.__init__(self, self.shift)
        self.extra = [5, 6]

    def change_held_state(self) -> None:
        if hasattr(self, "extra"):
            self.extra.append(len(self.extra) + 1)

    def held_state(self) -> Any:
        return tuple(self.extra) if hasattr(self, "extra") else None

    def transfer_held_state_to(self, target: StateMutation) -> None:
        assert isinstance(target, DataclassStateMutation)
        target.extra = self.extra.copy()


class CompleteCopyStateMutation(StateMutation):
    def __init__(self, shift: float = 1.5) -> None:
        super().__init__(shift)
        self.state = [8, 9]

    def change_held_state(self) -> None:
        self.state.append(len(self.state) + 1)

    def held_state(self) -> Any:
        return tuple(self.state)

    def transfer_held_state_to(self, target: StateMutation) -> None:
        assert isinstance(target, CompleteCopyStateMutation)
        target.state = self.state.copy()

    def __copy__(self):
        result = type(self)(shift=self.shift)
        result.state = self.state.copy()
        result.count = self.count
        return result

    def __getstate__(self) -> dict[str, Any]:
        return dict(self.__dict__)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)


class CustomCopyStateMutation(CompleteCopyStateMutation):
    """Custom state hooks that omit the construction record from ``__dict__``."""

    def __getstate__(self) -> dict[str, Any]:
        return {"shift": self.shift, "count": self.count, "state": self.state}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.shift = state["shift"]
        self.count = state["count"]
        self.state = list(state["state"])


class ExternalModelStateMutation(StateMutation):
    def __init__(self, shift: float = 1.625) -> None:
        from sklearn.linear_model import LinearRegression

        super().__init__(shift)
        self.model = LinearRegression()
        self.model.fit(np.array([[1.0], [2.0]]), np.array([5.0, 8.0]))

    def change_held_state(self) -> None:
        self.model.coef_[0] += 1.0

    def held_state(self) -> Any:
        return tuple(float(value) for value in self.model.coef_)

    def transfer_held_state_to(self, target: StateMutation) -> None:
        assert isinstance(target, ExternalModelStateMutation)
        target.model = copy.deepcopy(self.model)


class RenamedArgumentMutation(StateMutation):
    def __init__(self, amount: float = 1.75) -> None:
        super().__init__(amount)
        self.stored = amount


class PositionalOnlyMutation(StateMutation):
    def __init__(self, shift: float = 2.0, /) -> None:
        super().__init__(shift)


class Marker(Enum):
    DEFAULT = "default"
    OTHER = "other"


class DefaultStateMutation(StateMutation):
    def __init__(
        self,
        marker: Marker = Marker.DEFAULT,
        values: list[int] | None = None,
        child: Child = Child(17),
        *,
        shift: float = 2.25,
    ):
        super().__init__(shift)
        self.marker = marker
        self.values = [] if values is None else values
        self.child = child

    def change_held_state(self) -> None:
        self.child.bump()

    def held_state(self) -> Any:
        return self.marker.value, tuple(self.values), self.child.value, self.child.calls

    def transfer_held_state_to(self, target: StateMutation) -> None:
        assert isinstance(target, DefaultStateMutation)
        target.marker = self.marker
        target.values = self.values.copy()
        target.child.value = self.child.value
        target.child.calls = self.child.calls


class PostConstructedAttributeMutation(StateMutation):
    def __init__(self, shift: float = 2.375) -> None:
        super().__init__(shift)

    def change_held_state(self) -> None:
        if hasattr(self, "extra"):
            extra = cast(list[int], self.extra)
            extra.append(len(extra) + 1)

    def held_state(self) -> Any:
        return tuple(cast(list[int], self.extra)) if hasattr(self, "extra") else None

    def transfer_held_state_to(self, target: StateMutation) -> None:
        assert isinstance(target, PostConstructedAttributeMutation)
        if hasattr(self, "extra"):
            target.extra = cast(list[int], self.extra).copy()


def post_constructed_mutation() -> PostConstructedAttributeMutation:
    component = PostConstructedAttributeMutation()
    component.extra = [13]
    return component


class ConstructedAttributeMutation(StateMutation):
    def __init__(self) -> None:
        super().__init__(2.5)
        self.values = [10]


class ObjectDefaultMutation(StateMutation):
    def __init__(self, marker: object = DEFAULT_OBJECT_MARKER) -> None:
        super().__init__(2.625)
        self.marker = marker


class NewArgumentMutation(Mutation):
    size: int

    def __new__(cls, size: int = 2) -> NewArgumentMutation:
        instance = super().__new__(cls)
        instance.size = size
        return instance

    def mutate_batch(self, candidates_batch, mutate_range, rng=None):
        del mutate_range, rng
        return np.asarray(candidates_batch, dtype=float) + self.size


class ConvertedArgumentMutation(StateMutation):
    def __init__(self, amount: float = 70.0, setting: int = 1) -> None:
        super().__init__(amount / 100.0)
        self.amount = amount / 100.0
        self.setting = setting


@runtime_parameters("scale")
class DeclaredStateMutation(StateMutation):
    def __init__(self, scale: float = 1.0) -> None:
        super().__init__(scale)
        self.scale = scale

    def mutate_batch(self, candidates_batch, mutate_range, rng=None):
        self.shift = self.scale
        return super().mutate_batch(candidates_batch, mutate_range, rng)


class StateSurrogate(Surrogate):
    """A fitted model whose prediction exposes its learned state."""

    def __init__(self, offset: float = 0.0) -> None:
        self.offset = offset
        self.mean = np.zeros(1, dtype=float)
        self.fitted_rows = 0

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        self.fitted_rows = len(train_x)
        self.mean = np.atleast_1d(np.mean(train_y, axis=0)).astype(float)

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        value = np.broadcast_to(
            self.mean + self.offset, (len(test_x), len(self.mean))
        ).copy()
        SURROGATE_PREDICTIONS.append(np.array(value, copy=True))
        return SurrogatePrediction.objective(value=value, x=test_x)


@dataclass
class StateCrossover(Crossover):
    """A dataclass crossover whose output exposes its probability setting."""

    prob: float = 0.6
    calls: int = 0

    def crossover_batch(
        self,
        parents_batch: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        del bounds, rng
        self.calls += 1
        return np.asarray(parents_batch, dtype=float) * self.prob


def constructor_mutation() -> ConvertedArgumentMutation:
    return ConvertedArgumentMutation(70.0, 1)


@dataclass(frozen=True)
class StateWay:
    name: str
    build: Callable[[], StateMutation]
    setting_name: str
    setting_value: Any
    initial_shift: float
    expected_shift: float
    setting_changes_constructor: bool
    documented_false: tuple[str, ...] = ()


STATE_WAYS: tuple[StateWay, ...] = (
    StateWay(
        "ordinary-values",
        StateMutation,
        "shift",
        9.0,
        0.0,
        9.0,
        True,
        ("copy", "pickle", "Transition replacement"),
    ),
    StateWay(
        "child-in-containers",
        lambda: ContainerStateMutation(Child(7)),
        "shift",
        9.0,
        0.25,
        9.0,
        False,
        ("copy", "pickle", "Transition replacement"),
    ),
    StateWay(
        "shared-value",
        SharedStateMutation,
        "shift",
        9.0,
        0.5,
        9.0,
        True,
        ("copy", "pickle", "Transition replacement"),
    ),
    StateWay(
        "bound-methods",
        lambda: BoundStateMutation(Child(11)),
        "shift",
        9.0,
        0.75,
        9.0,
        True,
        ("copy", "pickle", "Transition replacement"),
    ),
    StateWay(
        "dynamic-children",
        lambda: DynamicChildrenMutation([Child(3), Child(4)]),
        "shift",
        9.0,
        0.625,
        9.0,
        True,
        ("copy", "pickle", "Transition replacement"),
    ),
    StateWay(
        "external-model",
        ExternalModelStateMutation,
        "shift",
        9.0,
        1.625,
        9.0,
        True,
        ("copy", "pickle", "Transition replacement"),
    ),
    StateWay(
        "slots",
        SlotsStateMutation,
        "shift",
        9.0,
        1.0,
        9.0,
        True,
        ("copy", "pickle", "Transition replacement"),
    ),
    StateWay(
        "dataclass",
        DataclassStateMutation,
        "label",
        "changed",
        1.25,
        1.25,
        True,
        ("copy", "pickle", "Transition replacement"),
    ),
    StateWay(
        "custom-copy-and-pickle",
        CompleteCopyStateMutation,
        "shift",
        9.0,
        1.5,
        9.0,
        True,
        ("copy", "pickle", "Transition replacement"),
    ),
    StateWay(
        "renamed-argument",
        lambda: RenamedArgumentMutation(1.75),
        "stored",
        9.0,
        1.75,
        1.75,
        False,
        ("copy", "pickle", "Transition replacement"),
    ),
    StateWay(
        "position-only",
        lambda: PositionalOnlyMutation(3.0),
        "shift",
        9.0,
        3.0,
        9.0,
        True,
        ("copy", "pickle", "Transition replacement"),
    ),
    StateWay(
        "enum-default",
        DefaultStateMutation,
        "marker",
        Marker.OTHER,
        2.25,
        2.25,
        True,
        ("Transition replacement",),
    ),
    StateWay(
        "post-construction-attribute",
        post_constructed_mutation,
        "shift",
        9.0,
        2.375,
        9.0,
        True,
        ("copy", "pickle", "Transition replacement"),
    ),
    StateWay(
        "converted-argument",
        constructor_mutation,
        "setting",
        2,
        0.7,
        0.006999999999999999,
        True,
        ("copy", "pickle", "Transition replacement"),
    ),
)


def undocumented_state_cells() -> tuple[tuple[str, str], ...]:
    return tuple(
        (way.name, operation)
        for way in STATE_WAYS
        for operation in way.documented_false
    )


CONFORMING_STATE_WAYS: tuple[StateWay, ...] = tuple(
    way
    for way in STATE_WAYS
    if way.name not in {"child-in-containers", "renamed-argument", "converted-argument"}
)


def draw(component: Mutation) -> np.ndarray:
    return component.mutate_batch(np.zeros((1, 1)), (-1_000.0, 1_000.0))


def copy_round_trip(
    component: Any,
    *,
    include_spec: bool = True,
) -> tuple[Any, Any, Any, Any]:
    import pickle

    spec_copy = (
        build_from_spec(capture_configuration(build_tree(component)).to_spec())
        if include_spec
        else None
    )
    return (
        copy.copy(component),
        copy.deepcopy(component),
        pickle.loads(pickle.dumps(component)),
        spec_copy,
    )
