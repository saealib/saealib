"""User component names either work for their purpose or are refused clearly."""

from __future__ import annotations

import copy
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import saealib as sl
from saealib.core import build_from_spec, build_tree, capture_configuration
from saealib.mutation import Mutation


@dataclass(frozen=True)
class NameCase:
    name: str
    undocumented: bool = False


NAME_CASES = (
    *(
        NameCase(name)
        for name in ("rng", "problem", "pending", "progress", "shared", "archives")
    ),
    *(
        NameCase(name, undocumented=True)
        for name in (
            "channel",
            "channels",
            "feedback_builder",
            "initialize",
            "build_graph",
            "_sample",
            "_ranked",
            "cost",
            "noise",
            "failed",
            "args",
        )
    ),
    NameCase("reads"),
    NameCase("writes"),
)


def _name_component(name: str, value: float = 0.25) -> Mutation:
    def init(self: Mutation) -> None:
        setattr(self, name, value)

    def mutate_batch(
        self: Mutation,
        candidates_batch: Any,
        mutate_range: Any,
        rng: Any = None,
    ) -> np.ndarray:
        del mutate_range, rng
        return np.asarray(candidates_batch, dtype=float) + getattr(self, name)

    component_type = type(
        "NamedMutation",
        (Mutation,),
        {"__init__": init, "mutate_batch": mutate_batch},
    )
    return component_type()


@pytest.mark.parametrize(
    "case",
    [
        case
        for case in NAME_CASES
        if case.name in {"rng", "problem", "pending", "progress", "shared", "archives"}
    ],
)
def test_run_owned_component_names_are_refused_with_a_reason(case: NameCase) -> None:
    with pytest.raises(sl.ConfigurationError) as error:
        _name_component(case.name)
    assert error.value.code == "reserved_attribute"
    assert f"cannot assign '{case.name}'" in str(error.value)


@pytest.mark.parametrize(
    "case",
    [case for case in NAME_CASES if case.undocumented],
)
def test_unreserved_component_names_keep_their_own_effect(case: NameCase) -> None:
    component = _name_component(case.name)
    output = component.mutate_batch(
        np.array([[1.0]]), (np.array([-2.0]), np.array([2.0]))
    )
    np.testing.assert_array_equal(output, [[1.25]])
    assert getattr(component, case.name) == 0.25


@pytest.mark.parametrize(
    "case", [case for case in NAME_CASES if case.name in {"reads", "writes"}]
)
def test_component_declaration_names_reject_invalid_declarations(
    case: NameCase,
) -> None:
    with pytest.raises(sl.ConfigurationError) as error:
        type("InvalidDeclaration", (Mutation,), {case.name: "value"})
    assert error.value.code == "unknown_declared_value"


class Uniform(Mutation):
    """A user mutation deliberately sharing a bundled class name."""

    def __init__(self, amount: float = 0.375) -> None:
        self.amount = amount

    def mutate_batch(
        self,
        candidates_batch: Any,
        mutate_range: Any,
        rng: Any = None,
    ) -> np.ndarray:
        del mutate_range, rng
        return np.asarray(candidates_batch, dtype=float) + self.amount


@pytest.mark.parametrize(
    "roundtrip",
    ["copy", "pickle", "component-spec", "registry-spec", "preset"],
)
def test_user_class_matching_a_bundled_name_keeps_its_identity(
    roundtrip: str, tmp_path: Path
) -> None:
    original = Uniform(0.625)
    if roundtrip == "copy":
        restored = copy.deepcopy(original)
    elif roundtrip == "pickle":
        restored = pickle.loads(pickle.dumps(original))
    elif roundtrip == "component-spec":
        captured = capture_configuration(build_tree(original))
        restored = build_from_spec(captured.to_spec())
    else:
        algorithm = sl.algorithm.GA(
            crossover=sl.crossover.BLXAlpha(prob=0.0, alpha=0.5),
            mutation=original,
            parent_selection=sl.parent_selection.Sequential(),
            survivor_selection=sl.survivor_selection.Truncation(),
        )
        if roundtrip == "registry-spec":
            restored_algorithm = sl.registry.build(sl.registry.to_spec(algorithm))
        else:
            problem = sl.Problem(
                func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
                dim=1,
                n_obj=1,
                direction=np.array([-1.0]),
                lb=[-2.0],
                ub=[2.0],
            )
            optimizer = sl.Optimizer(
                problem,
                strategy=sl.strategy.Direct(algorithm=algorithm),
                initializer=sl.initializer.Random(2, 2),
                termination=sl.max_fe(2),
            )
            path = sl.save_preset(optimizer, tmp_path / "same-name.yaml")
            loaded = sl.load_preset(path)
            restored_algorithm = loaded["strategy"].algorithm
        restored = restored_algorithm.mutation

    assert type(restored) is Uniform
    assert restored.amount == 0.625
    np.testing.assert_array_equal(
        restored.mutate_batch(np.array([[0.0]]), None), [[0.625]]
    )
