"""
Tests for Problem.evaluate_batch.

Tests cover:
- Default Problem.evaluate_batch returns None (batch evaluation unsupported)
- A subclass overriding evaluate_batch satisfies the (f_batch, g_batch) shape
  contract, both without and with constraints
"""

from typing import Any

import numpy as np
import pytest

from saealib import (
    Algorithm,
    IndividualBasedStrategy,
    LHSInitializer,
    Optimizer,
    SerialEvaluator,
    max_fe,
)
from saealib.exceptions import ValidationError
from saealib.problem import EqualityConstraint, InequalityConstraint, Problem
from saealib.variables import (
    CategoricalVariable,
    ContinuousVariable,
    IntegerVariable,
)

BATCH_DTYPES: list[Any] = []


def _sphere_problem(constraints=None):
    return Problem(
        func=lambda x: np.sum(x**2),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=constraints,
    )


def test_rejects_lower_bound_with_wrong_length():
    with pytest.raises(ValidationError, match=r"lb.*length=1.*dim=2"):
        Problem(
            func=lambda x: np.sum(x**2),
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-5.0],
            ub=[5.0, 5.0],
        )


def test_rejects_upper_bound_with_wrong_length():
    with pytest.raises(ValidationError, match=r"ub.*length=3.*dim=2"):
        Problem(
            func=lambda x: np.sum(x**2),
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-5.0, -5.0],
            ub=[5.0, 5.0, 5.0],
        )


def test_rejects_multidimensional_lower_bound():
    with pytest.raises(ValidationError, match=r"lb.*shape=\(1, 2\).*dim=2"):
        Problem(
            func=lambda x: np.sum(x**2),
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=np.array([[-5.0, -5.0]]),
            ub=[5.0, 5.0],
        )


def test_broadcasts_scalar_bounds():
    problem = Problem(
        func=lambda x: np.sum(x**2),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=-5.0,
        ub=5.0,
    )

    np.testing.assert_array_equal(problem.lb, [-5.0, -5.0])
    np.testing.assert_array_equal(problem.ub, [5.0, 5.0])


def test_accepts_bounds_with_length_dim():
    problem = Problem(
        func=lambda x: np.sum(x**2),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=np.array([-5.0, -1.0]),
        ub=np.array([5.0, 1.0]),
    )

    np.testing.assert_array_equal(problem.lb, [-5.0, -1.0])
    np.testing.assert_array_equal(problem.ub, [5.0, 1.0])


class TestDefaultEvaluateBatch:
    def test_returns_none(self):
        p = _sphere_problem()
        x = np.array([[0.0, 0.0], [1.0, 2.0], [-3.0, 4.0]])
        assert p.evaluate_batch(x) is None

    def test_returns_none_with_constraints(self):
        p = _sphere_problem(constraints=[InequalityConstraint(lambda x: x[0] - 1.0)])
        x = np.array([[0.0, 0.0], [2.0, 0.0]])
        assert p.evaluate_batch(x) is None


class _BatchSphereProblem(Problem):
    """Toy subclass whose evaluate_batch scores all rows in one call."""

    def evaluate_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        x = np.asarray(x, dtype=float)
        f_batch = np.sum(x**2, axis=1, keepdims=True)
        g_batch = np.empty((x.shape[0], len(self.constraints)), dtype=float)
        for i, c in enumerate(self.constraints):
            g_batch[:, i] = [c.evaluate(row) for row in x]
        return f_batch, g_batch


class TestOverriddenEvaluateBatch:
    def test_shapes_without_constraints(self):
        p = _BatchSphereProblem(
            func=lambda x: np.sum(x**2),
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-5.0, -5.0],
            ub=[5.0, 5.0],
        )
        n = 4
        x = np.array([[0.0, 0.0], [1.0, 2.0], [-3.0, 4.0], [5.0, -5.0]])
        result = p.evaluate_batch(x)
        assert result is not None
        f_batch, g_batch = result
        assert f_batch.shape == (n, p.n_obj)
        assert g_batch.shape == (n, p.n_constraints)
        assert g_batch.shape == (n, 0)

    def test_shapes_with_constraints(self):
        constraints = [
            InequalityConstraint(lambda x: x[0] - 1.0),
            InequalityConstraint(lambda x: x[1] + 1.0),
        ]
        p = _BatchSphereProblem(
            func=lambda x: np.sum(x**2),
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-5.0, -5.0],
            ub=[5.0, 5.0],
            constraints=constraints,
        )
        n = 3
        x = np.array([[0.0, 0.0], [2.0, 0.0], [-3.0, 1.0]])
        result = p.evaluate_batch(x)
        assert result is not None
        f_batch, g_batch = result
        assert f_batch.shape == (n, p.n_obj)
        assert g_batch.shape == (n, p.n_constraints)
        for i, xi in enumerate(x):
            assert f_batch[i] == pytest.approx(np.sum(xi**2))
            for j, c in enumerate(constraints):
                assert g_batch[i, j] == pytest.approx(c.evaluate(xi))


def test_problem_copies_direction_and_bounds_and_keeps_user_arrays_writable() -> None:
    direction = np.array([-1.0])
    lb = np.array([-2.0, -3.0])
    ub = np.array([4.0, 5.0])
    constraints = []
    problem = Problem(
        lambda x: float(np.sum(np.asarray(x) ** 2)),
        dim=2,
        n_obj=1,
        direction=direction,
        lb=lb,
        ub=ub,
        constraints=constraints,
    )
    constraints.append(InequalityConstraint(lambda x: 0.0))
    direction[0] = 1.0
    lb[0] = -100.0
    ub[0] = 100.0
    assert np.array_equal(problem.direction, [-1.0])
    assert np.array_equal(problem.lb, [-2.0, -3.0])
    assert np.array_equal(problem.ub, [4.0, 5.0])
    assert problem.n_constraints == 0
    for array in (direction, lb, ub):
        assert array.flags.writeable
        array[0] = array[0]
    assert not np.shares_memory(problem.direction, direction)
    assert not np.shares_memory(problem.lb, lb)
    assert not np.shares_memory(problem.ub, ub)


def test_constraint_public_numeric_types_are_float() -> None:
    from typing import get_type_hints

    assert get_type_hints(InequalityConstraint.__init__)["threshold"] is float
    assert get_type_hints(EqualityConstraint.__init__)["tolerance"] is float
    for name in ("violation_from_value", "violation"):
        for cls in (InequalityConstraint, EqualityConstraint):
            assert get_type_hints(getattr(cls, name))["return"] is float
    assert (
        get_type_hints(InequalityConstraint.evaluate_with_violation)["return"]
        == tuple[float, float]
    )


def test_constraint_copies_array_thresholds_and_tolerances() -> None:
    threshold = np.array([0.5])
    tolerance = np.array([0.1])
    inequality = InequalityConstraint(
        lambda x: 0.0,
        threshold=threshold,  # ty: ignore[invalid-argument-type]
    )
    equality = EqualityConstraint(
        lambda x: 0.0,
        tolerance=tolerance,  # ty: ignore[invalid-argument-type]
    )
    threshold[0] = 9.0
    tolerance[0] = 9.0
    assert np.array_equal(np.asarray(inequality.threshold), [0.5])
    assert np.array_equal(np.asarray(equality.tolerance), [0.1])
    assert threshold.flags.writeable and tolerance.flags.writeable


def test_integer_only_functions_receive_integer_x_and_mixed_receive_float(
    checked_runtime: Any,
) -> None:
    integer_dtypes: list[np.dtype[Any]] = []

    def integer_objective(x: np.ndarray) -> float:
        integer_dtypes.append(x.dtype)
        return float(np.sum(np.asarray(x) ** 2))

    def integer_constraint(x: np.ndarray) -> float:
        integer_dtypes.append(x.dtype)
        return float(x[0] - 1)

    integer_problem = Problem(
        integer_objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[IntegerVariable(-2, 2), IntegerVariable(-2, 2)],
        constraints=[InequalityConstraint(integer_constraint)],
    )
    np.testing.assert_array_equal(
        integer_problem.evaluate(np.array([1.0, -1.0])), [2.0]
    )
    integer_problem.evaluate_constraints(np.array([1.0, -1.0]))
    optimizer = Optimizer(
        integer_problem,
        initializer=LHSInitializer(6, 6),
        termination=max_fe(10),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
    assert integer_dtypes
    assert all(np.issubdtype(dtype, np.integer) for dtype in integer_dtypes)

    mixed_dtypes: list[np.dtype[Any]] = []

    def mixed_objective(x: np.ndarray) -> float:
        mixed_dtypes.append(x.dtype)
        return float(np.sum(np.asarray(x) ** 2))

    def mixed_constraint(x: np.ndarray) -> float:
        mixed_dtypes.append(x.dtype)
        return float(x[0] - 1)

    mixed_problem = Problem(
        mixed_objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[ContinuousVariable(-2.0, 2.0), IntegerVariable(-2, 2)],
        constraints=[InequalityConstraint(mixed_constraint)],
    )
    optimizer = Optimizer(
        mixed_problem,
        initializer=LHSInitializer(6, 6),
        termination=max_fe(10),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
    assert mixed_dtypes
    assert all(dtype == np.dtype(np.float64) for dtype in mixed_dtypes)


def test_integer_only_categorical_mix_keeps_float_x() -> None:
    dtypes: list[np.dtype[Any]] = []
    problem = Problem(
        lambda x: dtypes.append(x.dtype) or float(np.sum(np.asarray(x) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[IntegerVariable(0, 2), CategoricalVariable([0, 1])],
    )
    Problem.evaluate(problem, np.array([1.0, 0.0]))
    assert dtypes == [np.dtype(np.float64)]


def test_batch_evaluation_receives_integer_payload_for_integer_only(
    checked_runtime: Any,
) -> None:
    class BatchRecorder(Problem):
        def evaluate_batch(self, x: Any) -> tuple[np.ndarray, np.ndarray]:
            values = np.asarray(x)
            BATCH_DTYPES.append(values.dtype)
            f = np.sum(values.astype(float) ** 2, axis=1, keepdims=True)
            return f, np.zeros((len(values), 0))

    BATCH_DTYPES.clear()
    integer_problem = BatchRecorder(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[IntegerVariable(-2, 2), IntegerVariable(-2, 2)],
    )
    optimizer = Optimizer(
        integer_problem,
        initializer=LHSInitializer(4, 4),
        termination=max_fe(4),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
    assert BATCH_DTYPES
    assert all(np.issubdtype(dtype, np.integer) for dtype in BATCH_DTYPES)

    BATCH_DTYPES.clear()
    mixed_problem = BatchRecorder(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[ContinuousVariable(-2.0, 2.0), IntegerVariable(-2, 2)],
    )
    optimizer = Optimizer(
        mixed_problem,
        initializer=LHSInitializer(4, 4),
        termination=max_fe(4),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
    assert BATCH_DTYPES
    assert all(dtype == np.dtype(np.float64) for dtype in BATCH_DTYPES)


def test_integer_only_fractional_original_values_are_refused() -> None:
    calls: list[np.ndarray] = []
    problem = Problem(
        lambda x: calls.append(np.array(x, copy=True)) or float(np.sum(x**2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[IntegerVariable(-2, 2), IntegerVariable(-2, 2)],
        constraints=[InequalityConstraint(lambda x: float(x[0]))],
    )
    with pytest.raises(ValidationError, match="integer"):
        problem.evaluate(np.array([1.4, 0.6]))
    with pytest.raises(ValidationError, match="integer"):
        problem.evaluate_constraints(np.array([1.4, 0.6]))
    with pytest.raises(ValidationError, match="integer"):
        SerialEvaluator().evaluate_batch(np.array([[1.4, 0.6]]), problem)
    with pytest.raises(ValidationError, match="dtype"):
        problem.evaluate(np.array(["a", "b"]))
    assert calls == []
    np.testing.assert_array_equal(problem.evaluate(np.array([1.0, -1.0])), [2.0])
    np.testing.assert_array_equal(
        problem.evaluate(np.array([1, -1], dtype=np.int64)), [2.0]
    )
    assert calls and np.issubdtype(calls[-1].dtype, np.integer)


def test_integer_only_fractional_candidates_are_rounded_before_evaluation(
    checked_runtime: Any,
) -> None:
    class FractionalCandidates(Algorithm):
        def ask(
            self,
            population: Any,
            archive: Any,
            *,
            n_offspring: Any,
            comparator: Any,
        ) -> Any:
            del archive, n_offspring, comparator
            candidates = population.empty_like(capacity=1)
            candidates.extend({"x": np.array([[1.6, -1.4]])})
            return candidates

        def tell(
            self,
            population: Any,
            offspring: Any,
            feedback: Any,
            *,
            comparator: Any,
        ) -> Any:
            del offspring, feedback, comparator
            return population

    evaluated: list[tuple[np.ndarray, np.dtype[Any]]] = []

    def objective(x: Any) -> float:
        values = np.asarray(x)
        evaluated.append((values.copy(), values.dtype))
        return float(np.sum(values.astype(float) ** 2))

    problem = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[IntegerVariable(-2, 2), IntegerVariable(-2, 2)],
    )
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.5, algorithm=FractionalCandidates()),
        initializer=LHSInitializer(2, 2),
        termination=max_fe(4),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.step()
        evaluated.clear()
        runtime.step()
    assert evaluated
    for _, dtype in evaluated:
        assert np.issubdtype(dtype, np.integer)
    np.testing.assert_array_equal([values for values, _ in evaluated], [[2.0, -1.0]])


def test_nested_integer_only_problem_receives_integer_array(
    checked_runtime: Any,
) -> None:
    seen: list[np.dtype[Any]] = []

    def inner_objective(x: Any) -> float:
        seen.append(np.asarray(x).dtype)
        return float(np.sum(np.asarray(x) ** 2))

    inner = Problem(
        inner_objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[IntegerVariable(-2, 2), IntegerVariable(-2, 2)],
    )

    def outer_objective(x: Any) -> float:
        return float(inner.evaluate(np.array([1.0, -1.0]))[0]) + float(
            np.sum(np.asarray(x, dtype=float) ** 2)
        )

    outer = Problem(
        outer_objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[ContinuousVariable(-2.0, 2.0), ContinuousVariable(-2.0, 2.0)],
    )
    optimizer = Optimizer(
        outer,
        initializer=LHSInitializer(2, 2),
        termination=max_fe(4),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        result = runtime.run()
    assert result.fe > 0
    assert seen and all(np.issubdtype(dtype, np.integer) for dtype in seen)


def test_integer_only_problem_with_adapter_passes_payload_unchanged() -> None:
    seen: list[Any] = []

    class Adapter:
        def transform(self, genomes: Any, request: Any) -> Any:
            del genomes, request
            return []

    def objective(row: Any) -> float:
        seen.append(row)
        return float(row["value"])

    problem = Problem(
        objective,
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[IntegerVariable(0, 4)],
        evaluation_adapter=Adapter(),
    )
    np.testing.assert_allclose(problem.evaluate({"value": 0.25}), [0.25])
    assert seen == [{"value": 0.25}]


def test_derive_rejects_an_unexpected_keyword_argument():
    problem = _sphere_problem()
    with pytest.raises(ValidationError, match="unexpected keyword argument 'other'"):
        problem.derive(other=1)
