"""User-authored components for state and rebuild conformance checks."""

from __future__ import annotations

import copy
import functools
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import Any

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
DEFAULT_OBJECT_MARKER = object()


class StateMutation(Mutation):
    """A mutation whose output exposes its stored state."""

    def __init__(self, shift: float = 0.0) -> None:
        self.shift = shift
        self.count = 0

    def mutate_batch(self, candidates_batch, mutate_range, rng=None):
        del rng
        self.count += 1
        low, high = mutate_range
        return np.clip(
            np.asarray(candidates_batch, dtype=float) + self.shift + self.count,
            low,
            high,
        )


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
    def __init__(self, child: Child) -> None:
        super().__init__(0.25)
        self.values = {"child": [child], "count": Counter(a=3)}


class SharedStateMutation(StateMutation):
    def __init__(self) -> None:
        super().__init__(0.5)
        value = [1, 2]
        self.left = value
        self.right = value


class DynamicChildrenMutation(StateMutation):
    def __init__(self, children: list[Child]) -> None:
        super().__init__(0.625)
        self.children = children


class BoundStateMutation(StateMutation):
    def __init__(self, child: Child) -> None:
        super().__init__(0.75)
        self.child = child
        self.method = self.child.bump
        self.partial = functools.partial(self.child.bump)


class SlotsStateMutation(StateMutation):
    __slots__ = ("slot_value",)

    def __init__(self) -> None:
        super().__init__(1.0)
        self.slot_value = [3, 4]


class SlotsAliasMutation(StateMutation):
    __slots__ = ("slot_value",)

    def __init__(self) -> None:
        super().__init__(1.125)
        marker = object()
        self.slot_value = marker
        self.values = {marker}


class DefaultChildMutation(StateMutation):
    def __init__(self, child: Child = Child(17)) -> None:
        super().__init__(1.375)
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

    def __post_init__(self) -> None:
        StateMutation.__init__(self, 1.25)
        self.extra = [5, 6]


class CustomCopyStateMutation(StateMutation):
    def __init__(self) -> None:
        super().__init__(1.5)
        self.state = [8, 9]

    def __copy__(self):
        result = type(self)()
        result.state = self.state.copy()
        result.count = self.count
        return result

    def __getstate__(self) -> dict[str, Any]:
        return {"shift": self.shift, "count": self.count, "state": self.state}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.shift = state["shift"]
        self.count = state["count"]
        self.state = list(state["state"])


class ExternalModelStateMutation(StateMutation):
    def __init__(self) -> None:
        from sklearn.linear_model import LinearRegression

        super().__init__(1.625)
        self.model = LinearRegression()
        self.model.fit(np.array([[1.0], [2.0]]), np.array([5.0, 8.0]))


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
        self, marker: Marker = Marker.DEFAULT, values: list[int] | None = None
    ):
        super().__init__(2.25)
        self.marker = marker
        self.values = [] if values is None else values


class PostConstructedAttributeMutation(StateMutation):
    def __init__(self) -> None:
        super().__init__(2.375)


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
