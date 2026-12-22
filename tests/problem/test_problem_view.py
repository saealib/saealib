"""Read-only problem views and the problem they wrap."""

from __future__ import annotations

import copy
import pickle
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import pytest

from saealib.component import Component
from saealib.exceptions import ValidationError
from saealib.execution._component_streams import _standalone
from saealib.problem import (
    EqualityConstraint,
    InequalityConstraint,
    Problem,
    ProblemView,
)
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


def test_the_view_keeps_its_objective_count_and_direction() -> None:
    problem = _problem()
    view = ProblemView(problem)

    setattr(problem, "n_obj", 2)
    setattr(problem, "direction", np.array([1.0]))

    assert view.n_obj == 1
    assert view.direction.tolist() == [-1.0]


def test_arbitrary_containers_are_read_only_through_the_view() -> None:
    problem = _problem()
    setattr(problem, "nested", {"items": [1, 2]})
    setattr(problem, "pair", (1, [2]))
    setattr(problem, "labels", {1, 2})
    view = ProblemView(problem)

    nested = view.nested
    pair = view.pair
    labels = view.labels

    assert isinstance(labels, frozenset)
    assert pair == (1, (2,))
    assert dict(nested) == {"items": (1, 2)}
    with pytest.raises(TypeError):
        nested["items"] = (3,)
    with pytest.raises(AttributeError):
        nested["items"].append(3)
    with pytest.raises(TypeError):
        pair[0] = 9
    with pytest.raises(AttributeError):
        labels.add(3)
    assert getattr(problem, "nested") == {"items": [1, 2]}
    assert getattr(problem, "pair") == (1, [2])
    assert getattr(problem, "labels") == {1, 2}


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


def test_direct_objective_entry_points_are_refused_with_a_counted_alternative() -> None:
    calls = {"n": 0}

    def func(x: np.ndarray) -> np.ndarray:
        calls["n"] += 1
        return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

    problem = _problem_with(func, constraints=[])
    view = ProblemView(problem)
    for name in ("evaluate", "evaluate_batch", "func"):
        with pytest.raises(AttributeError) as raised:
            getattr(view, name)
        message = str(raised.value)
        assert f"ProblemView.{name}" in message
        assert "self.solve" in message
        assert "problem=self.problem" in message
        assert "problem=self.problem.derive()" in message
        assert "max_gen" in message
        assert "max_fe" in message
        assert "default evaluator" in message
    assert hasattr(view, "evaluate") is False
    assert calls["n"] == 0


def _problem_with(
    func: Callable[[np.ndarray], np.ndarray],
    *,
    constraints: list[InequalityConstraint],
) -> Problem:
    return Problem(
        func=func,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, 0.0],
        ub=[2.0, 4.0],
        constraints=constraints,
    )


class _CustomEquality(EqualityConstraint):
    def __init__(self, func: Callable[[np.ndarray], float]) -> None:
        super().__init__(func=func, tolerance=0.1)
        self.weights = [1.0, 2.0]
        self.mask = np.array([True, False])

    def gradient(self, x: np.ndarray) -> np.ndarray:
        return np.array([1.0, 1.0])

    def weighted_value(self, x: np.ndarray) -> float:
        return float(np.dot(self.weights, x))


def test_constraint_references_are_read_only_and_keep_values_and_gradients() -> None:
    def ineq_func(x: np.ndarray) -> float:
        return float(x[0]) - 0.5

    def eq_func(x: np.ndarray) -> float:
        return float(x[0] + x[1]) - 1.0

    ineq = InequalityConstraint(ineq_func, threshold=0.25)
    eq = _CustomEquality(eq_func)
    problem = _problem_with(
        lambda x: np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        constraints=[ineq, eq],
    )
    view = ProblemView(problem)
    references = view.constraints
    x = np.array([0.75, 0.5])

    assert isinstance(references, tuple)
    assert len(references) == 2
    assert references[0] is not ineq
    assert references[1] is not eq
    assert isinstance(references[0], InequalityConstraint)
    assert not isinstance(references[0], EqualityConstraint)
    assert isinstance(references[1], EqualityConstraint)
    assert references[1].weights == (1.0, 2.0)
    assert references[1].mask.flags.writeable is False
    assert copy.copy(references[0]) is references[0]
    assert copy.deepcopy(references[1]) is references[1]
    assert references[1].weighted_value(x) == pytest.approx(1.75)
    assert references[0].evaluate(x) == pytest.approx(ineq.evaluate(x))
    assert references[0].violation(x) == pytest.approx(ineq.violation(x))
    assert references[0].violation_from_value(0.5) == pytest.approx(
        ineq.violation_from_value(0.5)
    )
    assert references[0].evaluate_with_violation(x) == pytest.approx(
        ineq.evaluate_with_violation(x)
    )
    assert references[1].gradient(x).tolist() == [1.0, 1.0]

    g, cv = view.evaluate_constraints(x)
    expected_g, expected_cv = problem.evaluate_constraints(x)
    np.testing.assert_allclose(g, expected_g)
    assert cv == pytest.approx(expected_cv)

    with pytest.raises(AttributeError):
        references[0].func = lambda value: 42.0
    with pytest.raises(AttributeError):
        references[0].threshold = 99.0
    with pytest.raises(AttributeError):
        del references[0].func
    with pytest.raises(AttributeError):
        references[1].extra = 1
    with pytest.raises(AttributeError):
        getattr(references[1], "__dict__")
    with pytest.raises(TypeError):
        cast(Any, references)[0] = ineq
    assert ineq.func is ineq_func
    assert ineq.threshold == 0.25
    assert eq.func is eq_func
    assert eq.tolerance == 0.1
    assert eq.weights == [1.0, 2.0]


def test_same_evaluated_problem_unwraps_views_without_exposing_objective() -> None:
    from saealib.execution import same_evaluated_problem

    constraint = InequalityConstraint(lambda x: float(x[0]) - 1.0)
    problem = _problem_with(
        lambda x: np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        constraints=[constraint],
    )
    other = _problem_with(
        lambda x: np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        constraints=[InequalityConstraint(lambda x: float(x[0]) - 2.0)],
    )
    view = ProblemView(problem)
    other_view = ProblemView(other)

    assert same_evaluated_problem(view, problem)
    assert same_evaluated_problem(view, view)
    assert not same_evaluated_problem(view, other_view)


def test_a_standalone_view_preserves_none_constraints() -> None:
    from types import SimpleNamespace

    fixture = SimpleNamespace(
        direction=np.array([-1.0]),
        n_obj=1,
        constraints=None,
    )
    view = ProblemView(fixture)

    assert view.constraints is None
