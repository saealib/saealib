"""Read-only problem views and the problem they wrap."""

from __future__ import annotations

import pickle
from typing import cast

import numpy as np
import pytest

from saealib.component import Component
from saealib.exceptions import ValidationError
from saealib.execution._component_streams import _standalone
from saealib.problem import Problem, ProblemView
from saealib.variables import ContinuousVariable, IntegerVariable


def _problem() -> Problem:
    return Problem(
        func=lambda x: np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, 0.0],
        ub=[2.0, 4.0],
        variables=[ContinuousVariable(-2.0, 2.0), IntegerVariable(0, 4)],
    )


def test_arrays_read_through_the_view_are_frozen_and_cannot_be_written() -> None:
    problem = _problem()
    view = ProblemView(problem)

    assert view.space is problem.space
    assert view.space.lb is problem.space.lb
    assert not view.space.lb.flags.writeable
    with pytest.raises(ValueError):
        view.space.lb[0] = 1.0
    assert view.dim == 2
    assert view.n_obj == 1
    assert view.n_constraints == 0
    arrays = (
        view.direction,
        view.lb,
        view.ub,
        view.continuous_mask,
        view.integer_mask,
        view.categorical_mask,
        view.n_categories,
    )
    for array in arrays:
        assert isinstance(array, np.ndarray)
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array.setflags(write=True)
        with pytest.raises(ValueError):
            array[...] = 0
    assert np.shares_memory(view.lb, view.lb)
    assert np.shares_memory(view.direction, view.direction)
    assert not np.shares_memory(view.integer_mask, problem.integer_mask)
    assert not np.shares_memory(view.integer_mask, view.integer_mask)
    with pytest.raises(AttributeError):
        view.dim = 5
    with pytest.raises(AttributeError):
        del view.dim
    with pytest.raises(AttributeError):
        view.direction = np.array([1.0])


def test_a_changed_problem_attribute_is_seen_through_the_view() -> None:
    problem = _problem()
    setattr(problem, "temperature", 1.0)
    view = ProblemView(problem)

    assert view.temperature == 1.0
    setattr(problem, "temperature", 5.0)
    assert view.temperature == 5.0
    assert view.direction.tolist() == [-1.0]


def test_objects_the_problem_holds_are_returned_as_they_are() -> None:
    problem = _problem()
    view = ProblemView(problem)
    derived = problem.derive()
    derived_view = ProblemView(derived)

    assert view.handler is problem.handler
    assert view.comparator is problem.comparator
    assert view.space is problem.space
    assert derived_view.source is problem
    assert isinstance(derived_view.source, Problem)


def test_derive_and_problem_source_unwrap_the_view() -> None:
    problem = _problem()
    view = ProblemView(problem)

    derived = view.derive(lb=[-1.0, 0.0], ub=[1.0, 2.0], hard_max_fe=3)
    assert isinstance(derived, Problem)
    assert derived.source is problem
    assert derived.hard_max_fe == 3
    assert derived.lb.tolist() == [-1.0, 0.0]
    wrapped = Problem(
        lambda x: np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, 0.0],
        ub=[2.0, 4.0],
        # Problem(source=...) unwraps a ProblemView; its annotation names Problem.
        source=cast(Problem, view),
    )
    assert wrapped.source is problem
    with pytest.raises(ValidationError):
        Problem(
            lambda x: np.array([0.0]),
            dim=1,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-1.0],
            ub=[1.0],
            source=object(),  # ty: ignore[invalid-argument-type]
        )


class _ArrayAttributeProblem(Problem):
    def __init__(self, lb_array: np.ndarray) -> None:
        self._lb_array = lb_array
        super().__init__(
            func=lambda x: np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-2.0, -2.0],
            ub=[2.0, 2.0],
        )

    @property
    def lb(self) -> np.ndarray:
        return self._lb_array


@pytest.mark.parametrize("kind", ("broadcast", "writable-base-view"))
def test_a_read_only_array_over_a_writable_base_is_copied(kind: str) -> None:
    base = np.array([-2.0, -2.0])
    if kind == "broadcast":
        source = np.broadcast_to(base, (2,))
    else:
        source = base.view()
        source.setflags(write=False)
    problem = _ArrayAttributeProblem(source)
    view = ProblemView(problem)

    assert not np.shares_memory(view.lb, base)
    assert not view.lb.flags.writeable
    with pytest.raises(ValueError):
        view.lb.setflags(write=True)
    with pytest.raises(ValueError):
        view.lb[0] = 999.0
    assert base.tolist() == [-2.0, -2.0]


def _pickle_objective(x: np.ndarray) -> np.ndarray:
    return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])


class _HoldingComponent(Component):
    def __init__(self) -> None:
        self.held: ProblemView | None = None

    def remember(self) -> None:
        self.held = self.problem


def test_a_component_holding_its_problem_view_survives_pickling() -> None:
    problem = Problem(
        func=_pickle_objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )
    component = _HoldingComponent()
    with _standalone(component, problem):
        component.remember()
    restored = pickle.loads(pickle.dumps(component))

    assert isinstance(restored.held, ProblemView)
    assert restored.held.dim == 2
    assert restored.held.direction.tolist() == [-1.0]
    assert restored.held.space.representation.kind == "vector"
