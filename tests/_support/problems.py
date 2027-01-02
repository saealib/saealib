"""Problem builders shared by tests of the driven runtime."""

from __future__ import annotations

from typing import Any

import numpy as np

from saealib.problem import Problem
from saealib.problem.constraint import InequalityConstraint
from saealib.space import ObjectSpace, PermutationSpace, SequenceSpace, VectorSpace
from saealib.space._representation import Fixed, ParameterSpec, RepresentationSpec
from saealib.variables import IntegerVariable

SPHERE_LOWER = [-5.0, -5.0]
SPHERE_UPPER = [5.0, 5.0]


def sphere_problem_bounded_by_five() -> Problem:
    return Problem(
        func=lambda x: np.array([float(np.sum(np.asarray(x) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )


def constant_problem() -> Problem:
    """Return a single-objective problem whose value never changes."""
    return Problem(
        func=lambda x: np.array([0.0]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )


def sphere_value(x: Any) -> np.ndarray:
    return np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))])


def optional_constraint_sphere_problem(constrained: bool = False) -> Problem:
    constraints = (
        [InequalityConstraint(lambda x: float(np.sum(np.asarray(x, dtype=float))))]
        if constrained
        else []
    )
    return Problem(
        func=sphere_value,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=constraints,
    )


def maximised_sphere_problem() -> Problem:
    return Problem(
        func=lambda x: np.asarray([-float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )


def linear_permutation_problem() -> Problem:
    space = PermutationSpace(5)
    return Problem(
        func=lambda g: np.asarray(
            [float(np.dot(np.asarray(g, dtype=float), np.arange(1, 6)))]
        ),
        dim=space.dim,
        n_obj=1,
        direction=np.array([-1.0]),
        space=space,
    )


def short_sequence_problem() -> Problem:
    space = SequenceSpace(tuple(range(5)), 2, 4)
    return Problem(
        func=lambda g: np.asarray([float(sum(g))]),
        dim=space.dim,
        n_obj=1,
        direction=np.array([-1.0]),
        space=space,
    )


class FixedDimObjectSpace(ObjectSpace):
    @property
    def dim(self) -> int:
        return 2


def missing_encoder_problem() -> Problem:
    space = FixedDimObjectSpace(RepresentationSpec(kind="vector"))
    vector_services = VectorSpace(dim=2, lb=[-5.0, -5.0], ub=[5.0, 5.0]).services
    space.services.register("BoundsService", vector_services.require("BoundsService"))
    space.services.register(
        "DenseNumericView", vector_services.require("DenseNumericView")
    )
    return Problem(
        func=sphere_value,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        space=space,
    )


def branch_sphere_problem(
    dim: int = 2,
    *,
    direction: float = -1.0,
    func: Any | None = None,
    lb: Any = None,
    ub: Any = None,
    space: Any = None,
    source: Any = None,
    hard_max_fe: int | None = None,
) -> Problem:
    def default(x: Any) -> np.ndarray:
        return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

    return Problem(
        func=default if func is None else func,
        dim=dim,
        n_obj=1,
        direction=np.array([direction]),
        lb=[-5.0] * dim if lb is None else lb,
        ub=[5.0] * dim if ub is None else ub,
        space=space,
        source=source,
        hard_max_fe=hard_max_fe,
    )


def shifted_maximise_sphere_problem() -> Problem:
    return branch_sphere_problem(
        2,
        direction=1.0,
        func=lambda x: np.array(
            [-float(np.sum((np.asarray(x, dtype=float) - 0.25) ** 2))]
        ),
    )


def symbol_sequence_problem() -> Problem:
    return Problem(
        func=lambda x: float(len(x)),
        dim=None,
        n_obj=1,
        direction=np.array([-1.0]),
        space=SequenceSpace(("a", "b"), min_length=1, max_length=2),
    )


def repeated_sphere_problem(dim: int = 2, *, n_obj: int = 1) -> Problem:
    return Problem(
        func=lambda x: np.repeat(sphere_value(x), n_obj),
        dim=dim,
        n_obj=n_obj,
        direction=np.array([-1.0] * n_obj),
        lb=[-5.0] * dim,
        ub=[5.0] * dim,
    )


def mixed_variable_problem() -> Problem:
    return Problem(
        func=sphere_value,
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[
            IntegerVariable(-3, 3),
            IntegerVariable(-3, 3),
            IntegerVariable(-3, 3),
        ],
    )


def weighted_permutation_value(values: Any) -> np.ndarray:
    return np.asarray([sum((index + 1) * value for index, value in enumerate(values))])


def weighted_permutation_problem() -> Problem:
    space = PermutationSpace(7)
    return Problem(
        func=weighted_permutation_value,
        dim=space.dim,
        n_obj=1,
        direction=np.array([-1.0]),
        space=space,
    )


def sequence_sum_value(genome: Any) -> np.ndarray:
    return np.asarray([float(sum(genome))])


def long_sequence_problem() -> Problem:
    space = SequenceSpace(tuple(range(8)), 2, 6)
    return Problem(
        func=sequence_sum_value,
        dim=space.dim,
        n_obj=1,
        direction=np.array([-1.0]),
        space=space,
    )


def constrained_sphere_problem(hard_max_fe: int | None = None) -> Problem:
    return Problem(
        func=lambda x: np.array([float(np.sum(np.asarray(x) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=SPHERE_LOWER,
        ub=SPHERE_UPPER,
        constraints=[InequalityConstraint(lambda x: x[0] - 1.0)],
        hard_max_fe=hard_max_fe,
    )


def unweighted_permutation_problem() -> Problem:
    space = PermutationSpace(4)
    return Problem(
        func=lambda g: np.asarray([float(np.sum(g, dtype=float))]),
        dim=space.dim,
        n_obj=1,
        direction=np.array([-1.0]),
        space=space,
    )


def multi_objective_values(x: Any) -> np.ndarray:
    values = np.asarray(x, dtype=float)
    return np.asarray(
        [
            float(np.sum(values**2)),
            float(np.sum((values - 1.0) ** 2)),
            float(np.max(np.abs(values))),
        ]
    )


def multi_objective_sphere_problem(n_obj: int = 1) -> Problem:
    return Problem(
        func=lambda x: multi_objective_values(x)[:n_obj],
        dim=2,
        n_obj=n_obj,
        direction=np.array([-1.0] * n_obj),
        lb=SPHERE_LOWER,
        ub=SPHERE_UPPER,
    )


def islands_sphere_problem(
    dim: int = 2,
    *,
    n_obj: int = 1,
    func: Any | None = None,
    constraints: list[Any] | None = None,
    lb: float = -1000.0,
    ub: float = 1000.0,
) -> Problem:
    if func is None:

        def func(x: Any) -> np.ndarray:
            values = np.asarray(x, dtype=float)
            return np.asarray(
                [float(np.sum(values**2)) + index for index in range(n_obj)],
                dtype=float,
            )

    return Problem(
        func=func,
        dim=dim,
        n_obj=n_obj,
        direction=np.array([-1.0] * n_obj),
        lb=[lb] * dim,
        ub=[ub] * dim,
        constraints=[] if constraints is None else constraints,
    )


def bounded_sequence_problem(max_length: int) -> Problem:
    space = SequenceSpace(tuple(range(8)), 2, max_length)
    return Problem(
        func=lambda g: np.asarray([float(sum(g))]),
        dim=space.dim,
        n_obj=1,
        direction=np.asarray([-1.0]),
        space=space,
    )


def identical_objective_sphere_problem() -> Problem:
    return Problem(
        func=lambda x: np.asarray(
            [
                float(np.sum(np.asarray(x, dtype=float) ** 2)),
                float(np.sum(np.asarray(x, dtype=float) ** 2)),
            ]
        ),
        dim=2,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=SPHERE_LOWER,
        ub=SPHERE_UPPER,
    )


def callable_sphere_problem(
    dim: int = 2,
    *,
    hard_max_fe: int | None = None,
    func: Any | None = None,
) -> Problem:
    if func is None:

        def sphere(x: Any) -> np.ndarray:
            return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

        func = sphere
    return Problem(
        func=func,
        dim=dim,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0] * dim,
        ub=[5.0] * dim,
        hard_max_fe=hard_max_fe,
    )


def single_symbol_object_space() -> ObjectSpace:
    return ObjectSpace(
        RepresentationSpec(
            kind="sequence",
            parameters=(
                ParameterSpec(name="alphabet", value=Fixed(value=frozenset({"a"}))),
                ParameterSpec(name="min_length", value=Fixed(value=1)),
                ParameterSpec(name="max_length", value=Fixed(value=10)),
            ),
        )
    )
