"""Candidate repair parts and the shared repair function."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from saealib import (
    BoundReflect,
    BoundReinit,
    ConfigurationError,
    EqualityConstraint,
    GradientRepair,
    InequalityConstraint,
    LHSInitializer,
    Optimizer,
    Problem,
    Repair,
    max_fe,
    max_gen,
    standalone,
)
from saealib.exceptions import ValidationError
from saealib.execution.preparation import preparation_diagnostics
from saealib.repair import repair_candidates
from saealib.space import PermutationSpace
from saealib.variables import ContinuousVariable, IntegerVariable


def _problem(**overrides: Any):
    values: dict[str, Any] = dict(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )
    values.update(overrides)
    return Problem(**values)


class _AddOne(Repair):
    def repair(self, x, *, constraints, lb, ub):
        del constraints, lb, ub
        return np.asarray(x, dtype=float) + 1.0


class _NanRepair(Repair):
    def repair(self, x, *, constraints, lb, ub):
        del constraints, lb, ub
        return np.full_like(np.asarray(x, dtype=float), np.nan)


class _WrongShape(Repair):
    def repair(self, x, *, constraints, lb, ub):
        del constraints, lb, ub
        return np.zeros(3)


def test_repair_parts_run_in_order_then_clip_and_round() -> None:
    problem = Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[
            __import__("saealib").IntegerVariable(0, 2),
            __import__("saealib").ContinuousVariable(-2.0, 2.0),
        ],
    )
    result = problem.repair(np.array([5.0, 5.0]))
    np.testing.assert_array_equal(result, [2.0, 2.0])

    from saealib.repair import repair_candidates

    out = repair_candidates(
        np.array([[1.4, 0.9]]), problem=problem, repair=[_AddOne(), _AddOne()]
    )
    np.testing.assert_array_equal(out, [[2.0, 2.0]])


def test_wrong_shape_and_nan_name_the_part() -> None:
    from saealib.repair import repair_candidates

    problem = _problem()
    with pytest.raises(ValidationError, match="_WrongShape"):
        repair_candidates(np.zeros((1, 2)), problem=problem, repair=_WrongShape())
    with pytest.raises(ValidationError, match="_NanRepair"):
        repair_candidates(np.zeros((1, 2)), problem=problem, repair=_NanRepair())


def test_space_only_problem_repairs_to_the_space_bounds() -> None:
    from saealib.space import VectorSpace

    problem = Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        space=VectorSpace(2, [-1.0, -1.0], [1.0, 1.0]),
    )
    np.testing.assert_array_equal(
        problem.repair(np.array([-3.0, 4.0])), np.array([-1.0, 1.0])
    )


def test_bound_reflect_reflects_into_the_bounds() -> None:
    part = BoundReflect()
    result = part.repair(
        np.array([-3.0, 3.0, 1.5]),
        constraints=(),
        lb=np.array([-2.0, -2.0, -2.0]),
        ub=np.array([2.0, 2.0, 2.0]),
    )
    np.testing.assert_allclose(result, [-1.0, 1.0, 1.5])


def test_bound_reinit_draws_in_bounds_from_its_rng_and_repeats() -> None:
    first = BoundReinit()
    first.seed = 7
    second = BoundReinit()
    second.seed = 7
    args = dict(
        constraints=(),
        lb=np.array([-2.0, -2.0]),
        ub=np.array([2.0, 2.0]),
    )
    x = np.array([-5.0, 5.0])
    a = first.repair(x, **args)
    b = second.repair(x, **args)
    np.testing.assert_array_equal(a, b)
    assert np.all((a >= -2.0) & (a <= 2.0))
    np.testing.assert_array_equal(
        first.repair(np.array([1.0, 1.0]), **args), [1.0, 1.0]
    )


def test_gradient_repair_moves_a_violated_solution_toward_feasibility() -> None:
    constraint = InequalityConstraint(lambda x: float(x[0] + x[1] - 0.5))
    part = GradientRepair(max_iter=1)
    result = part.repair(
        np.array([1.0, 1.0]),
        constraints=[constraint],
        lb=np.array([-2.0, -2.0]),
        ub=np.array([2.0, 2.0]),
    )
    assert constraint.violation(result) == pytest.approx(0.0, abs=1e-8)


def test_gradient_repair_supports_equalities_with_numerical_gradients() -> None:
    constraint = EqualityConstraint(lambda x: float(x[0] - 1.0), tolerance=0.0)
    result = GradientRepair(max_iter=2).repair(
        np.array([0.0, 0.0]),
        constraints=[constraint],
        lb=np.array([-2.0, -2.0]),
        ub=np.array([2.0, 2.0]),
    )
    assert abs(float(result[0]) - 1.0) < 1e-5


def test_non_vector_space_refuses_repair_at_preparation() -> None:
    space = PermutationSpace(4)
    problem = Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float))),
        dim=space.dim,
        n_obj=1,
        direction=np.array([-1.0]),
        space=space,
    )
    root = Optimizer(problem, repair=BoundReflect(), termination=max_gen(1))
    _, diagnostics = preparation_diagnostics(root, problem)
    repair_messages = [
        item for item in diagnostics if item.code == "repair_requires_vector_space"
    ]
    assert len(repair_messages) == 1
    assert "repair= requires a vector space" in repair_messages[0].message


def test_bound_reflect_keeps_in_bounds_values_bit_for_bit() -> None:
    part = BoundReflect()
    values = np.array([-0.0, 0.0, 0.1, 0.3, -0.7, 1.5, -2.0, 2.0])
    result = part.repair(
        values,
        constraints=(),
        lb=np.full(len(values), -2.0),
        ub=np.full(len(values), 2.0),
    )
    assert result.tobytes() == values.tobytes()


def test_bound_reflect_uses_the_finite_bound_when_the_other_is_infinite() -> None:
    part = BoundReflect()
    result = part.repair(
        np.array([3.0, 1.0, 5.0]),
        constraints=(),
        lb=np.array([-np.inf, -np.inf, -np.inf]),
        ub=np.array([2.0, 2.0, 2.0]),
    )
    np.testing.assert_array_equal(result, [1.0, 1.0, -1.0])
    result = part.repair(
        np.array([-3.0, -1.0]),
        constraints=(),
        lb=np.array([0.0, 0.0]),
        ub=np.array([np.inf, np.inf]),
    )
    np.testing.assert_array_equal(result, [3.0, 1.0])


def test_bound_reinit_infinite_bounds_pass_in_bounds_and_refuse_outside() -> None:
    part = BoundReinit()
    values = np.array([1.0, 2.0])
    result = part.repair(
        values,
        constraints=(),
        lb=np.array([0.0, -np.inf]),
        ub=np.array([np.inf, 3.0]),
    )
    np.testing.assert_array_equal(result, values)
    assert result.tobytes() == values.tobytes()
    with pytest.raises(ValidationError, match=r"BoundReinit.*infinite"):
        part.repair(
            np.array([-1.0, 2.0]),
            constraints=(),
            lb=np.array([0.0, -np.inf]),
            ub=np.array([np.inf, 3.0]),
        )


class _LinearInequality(InequalityConstraint):
    def __init__(self, index: int, threshold: float) -> None:
        super().__init__(lambda x: float(x[index]), threshold=threshold)
        self.index = index
        self.gradient_calls = 0

    def gradient(self, x: np.ndarray) -> np.ndarray:
        del x
        self.gradient_calls += 1
        result = np.zeros(2)
        result[self.index] = 1.0
        return result


def test_gradient_repair_uses_the_analytical_gradient() -> None:
    constraint = _LinearInequality(0, 0.5)
    repaired = GradientRepair().repair(
        np.array([0.8, 0.3]),
        constraints=[constraint],
        lb=np.zeros(2),
        ub=np.ones(2),
    )
    assert constraint.gradient_calls > 0
    assert repaired[0] == pytest.approx(0.5)


def test_gradient_repair_runs_more_than_one_iteration() -> None:
    def circle():
        return EqualityConstraint(
            lambda x: float(x[0] ** 2 + x[1] ** 2) - 1.0, tolerance=0.0
        )

    one_constraint = circle()
    two_constraint = circle()
    x = np.array([0.9, 0.9])
    one = GradientRepair(max_iter=1, epsilon=0.0).repair(
        x, constraints=[one_constraint], lb=np.zeros(2), ub=np.ones(2)
    )
    two = GradientRepair(max_iter=2, epsilon=0.0).repair(
        x, constraints=[two_constraint], lb=np.zeros(2), ub=np.ones(2)
    )
    assert abs(two_constraint.evaluate(two)) < abs(one_constraint.evaluate(one))


def test_gradient_repair_stops_on_epsilon() -> None:
    def circle():
        return EqualityConstraint(
            lambda x: float(x[0] ** 2 + x[1] ** 2) - 1.0, tolerance=0.0
        )

    x = np.array([0.9, 0.9])
    one = GradientRepair(max_iter=1, epsilon=0.0).repair(
        x, constraints=[circle()], lb=np.zeros(2), ub=np.ones(2)
    )
    stopped = GradientRepair(max_iter=10, epsilon=1e9).repair(
        x, constraints=[circle()], lb=np.zeros(2), ub=np.ones(2)
    )
    np.testing.assert_allclose(stopped, one)


def test_gradient_repair_repairs_every_violated_constraint() -> None:
    first = _LinearInequality(0, 0.5)
    second = _LinearInequality(1, 0.5)
    repaired = GradientRepair().repair(
        np.array([0.8, 0.8]),
        constraints=[first, second],
        lb=np.zeros(2),
        ub=np.ones(2),
    )
    np.testing.assert_allclose(repaired, [0.5, 0.5])


def test_gradient_repair_uses_inequality_thresholds() -> None:
    constraint = _LinearInequality(0, 0.5)
    repaired = GradientRepair().repair(
        np.array([0.8, 0.3]),
        constraints=[constraint],
        lb=np.zeros(2),
        ub=np.ones(2),
    )
    assert constraint.evaluate(repaired) == pytest.approx(0.5)


def test_gradient_repair_leaves_equalities_within_tolerance() -> None:
    constraint = EqualityConstraint(lambda x: float(x[0]), tolerance=0.2)
    repaired = GradientRepair().repair(
        np.array([0.1, 0.5]),
        constraints=[constraint],
        lb=np.zeros(2),
        ub=np.ones(2),
    )
    np.testing.assert_array_equal(repaired, [0.1, 0.5])


def test_repair_that_is_not_a_part_is_refused_at_construction() -> None:
    with pytest.raises(ValidationError, match="must be a Repair component"):
        Optimizer(_problem(), repair=lambda x: x)  # type: ignore[arg-type]


def test_repair_refuses_non_numeric_parts_and_higher_dimensional_input() -> None:
    from saealib.repair import repair_candidates

    class Words(Repair):
        def repair(self, x, *, constraints, lb, ub):
            del x, constraints, lb, ub
            return ["a", "b"]

    with pytest.raises(ValidationError, match=r"Words\.repair\(\) must return"):
        repair_candidates(np.zeros(2), problem=_problem(), repair=Words())
    with pytest.raises(ValidationError, match="one solution or a batch"):
        repair_candidates(np.zeros((1, 1, 2)), problem=_problem(), repair=_AddOne())


def test_bound_reinit_continues_its_stream_between_calls() -> None:
    part = BoundReinit()
    part.seed = 7
    args = dict(constraints=(), lb=np.full(2, -2.0), ub=np.full(2, 2.0))
    x = np.array([-5.0, 5.0])
    first = part.repair(x, **args)
    assert not np.array_equal(first, part.repair(x, **args))


def test_gradient_repair_ignores_satisfied_inequalities() -> None:
    satisfied = InequalityConstraint(lambda x: float(x[1] - 1.0))
    violated = InequalityConstraint(lambda x: float(x[0] - 0.5))
    result = GradientRepair().repair(
        np.array([1.0, 0.0]),
        constraints=(satisfied, violated),
        lb=np.full(2, -2.0),
        ub=np.full(2, 2.0),
    )
    np.testing.assert_allclose(result, [0.5, 0.0], atol=1e-6)


@pytest.mark.parametrize("bad", [-1, 1.5, True, float("nan"), "2"])
def test_gradient_repair_refuses_invalid_max_iter(bad) -> None:
    with pytest.raises(ValidationError) as raised:
        GradientRepair(max_iter=bad)
    message = str(raised.value)
    assert "max_iter" in message
    assert repr(bad) in message


def test_gradient_repair_max_iter_is_checked_when_set() -> None:
    repair = GradientRepair(max_iter=2.0)
    assert type(repair.max_iter) is int
    assert repair.max_iter == 2
    assert GradientRepair(max_iter=0).max_iter == 0
    repair.set_params(max_iter=3.0)
    assert type(repair.max_iter) is int
    assert repair.max_iter == 3
    for bad in (-1, 1.5, True, float("nan"), "2"):
        with pytest.raises(ValidationError) as raised:
            repair.set_params(max_iter=bad)
        message = str(raised.value)
        assert "max_iter" in message
        assert repr(bad) in message
        assert repair.max_iter == 3


class _StatedBand(InequalityConstraint):
    def __init__(self, func, intervals):
        super().__init__(func)
        self._intervals = intervals
        self.interval_reads = 0

    def violation_from_value(self, g: float) -> float:
        inside = any(lower <= g <= upper for lower, upper in self._intervals)
        return 0.0 if inside else 1.0

    def feasible_intervals(self):
        self.interval_reads += 1
        return self._intervals


@pytest.mark.parametrize(
    ("start", "expected"),
    [(3.0, 5.0), (7.0, 6.0), (-2.0, -2.0)],
    ids=("gap-to-right", "above-to-upper", "already-feasible"),
)
def test_gradient_repair_moves_to_the_nearest_end_of_the_nearest_interval(
    start, expected
) -> None:
    constraint = _StatedBand(lambda x: float(x[0]), ((-np.inf, 0.0), (5.0, 6.0)))
    repaired = GradientRepair(max_iter=1, epsilon=0.0).repair(
        np.array([start, 0.0]),
        constraints=[constraint],
        lb=np.full(2, -4.0),
        ub=np.full(2, 8.0),
    )
    assert repaired[0] == pytest.approx(expected, abs=1e-9)


def test_gradient_repair_keeps_equality_target_zero_for_base_violation() -> None:
    constraint = EqualityConstraint(lambda x: float(x[0]), tolerance=0.2)
    repaired = GradientRepair(max_iter=1, epsilon=0.0).repair(
        np.array([0.5, 0.0]),
        constraints=[constraint],
        lb=np.full(2, -2.0),
        ub=np.full(2, 2.0),
    )
    assert repaired[0] == pytest.approx(0.0, abs=1e-6)


def test_gradient_repair_moves_custom_equality_to_its_nearest_interval_end() -> None:
    class ScaledEquality(EqualityConstraint):
        def violation_from_value(self, g: float) -> float:
            return 10.0 * super().violation_from_value(g)

        def feasible_intervals(self):
            return super().feasible_intervals()

    constraint = ScaledEquality(lambda x: float(x[0]), tolerance=0.2)
    repaired = GradientRepair(max_iter=1, epsilon=0.0).repair(
        np.array([0.5, 0.0]),
        constraints=[constraint],
        lb=np.full(2, -2.0),
        ub=np.full(2, 2.0),
    )
    assert repaired[0] == pytest.approx(0.2, abs=1e-6)


def test_gradient_repair_reads_intervals_once_per_call() -> None:
    constraint = _StatedBand(lambda x: float(x[0]), ((-np.inf, 0.5),))
    repaired = GradientRepair(max_iter=4, epsilon=0.0).repair(
        np.array([3.0, 0.0]),
        constraints=[constraint],
        lb=np.full(2, -4.0),
        ub=np.full(2, 8.0),
    )
    assert repaired[0] == pytest.approx(0.5, abs=1e-9)
    assert constraint.interval_reads == 1


def test_gradient_repair_refuses_integer_only_problem(
    checked_runtime: Any,
) -> None:
    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[IntegerVariable(0, 4), IntegerVariable(0, 4)],
        constraints=[InequalityConstraint(lambda x: float(x[0] + x[1] - 1))],
    )
    optimizer = Optimizer(
        problem,
        repair=GradientRepair(max_iter=1),
        initializer=LHSInitializer(6, 6),
        termination=max_fe(10),
    )
    errors = _error_codes(optimizer, problem, "gradient_repair_integer_only")
    assert len(errors) == 1
    assert "integer-only" in errors[0].message
    assert "fractional perturbations" in errors[0].message
    with (
        pytest.raises(ConfigurationError, match="GradientRepair"),
        checked_runtime(optimizer, seed=0),
    ):
        pass
    unconstrained = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[IntegerVariable(0, 4), IntegerVariable(0, 4)],
    )
    unconstrained_optimizer = Optimizer(
        unconstrained,
        repair=GradientRepair(max_iter=1),
        initializer=LHSInitializer(6, 6),
        termination=max_fe(10),
    )
    assert (
        len(
            _error_codes(
                unconstrained_optimizer, unconstrained, "gradient_repair_integer_only"
            )
        )
        == 1
    )
    with (
        pytest.raises(ConfigurationError, match="GradientRepair"),
        checked_runtime(unconstrained_optimizer, seed=0),
    ):
        pass
    with pytest.raises(ValidationError, match="GradientRepair"):
        repair_candidates(
            np.array([1.0, 1.0]),
            problem=problem,
            repair=GradientRepair(max_iter=1),
        )
    part = GradientRepair(max_iter=1)
    with (
        standalone(part, problem=problem, rng=np.random.default_rng(17)),
        pytest.raises(ValidationError, match="GradientRepair"),
    ):
        part.repair(
            np.array([1.0, 1.0]),
            constraints=problem.constraints,
            lb=problem.lb,
            ub=problem.ub,
        )


def test_gradient_repair_works_on_mixed_integer_and_continuous_problem(
    checked_runtime: Any,
) -> None:
    dtypes: list[np.dtype[Any]] = []

    def objective(x: Any) -> float:
        values = np.asarray(x)
        dtypes.append(values.dtype)
        return float(values[0] ** 2 + values[1] ** 2)

    def constraint(x: Any) -> float:
        values = np.asarray(x)
        dtypes.append(values.dtype)
        return float(values[0] + values[1] - 0.5)

    problem = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[ContinuousVariable(-2.0, 2.0), IntegerVariable(-2, 2)],
        constraints=[InequalityConstraint(constraint)],
    )
    part = GradientRepair(max_iter=2)
    optimizer = Optimizer(
        problem,
        repair=part,
        initializer=LHSInitializer(6, 6),
        termination=max_fe(10),
    )
    assert _error_codes(optimizer, problem, "gradient_repair_integer_only") == []
    with checked_runtime(optimizer, seed=0) as runtime:
        result = runtime.run()
    assert result.fe > 0
    assert dtypes
    assert all(dtype == np.dtype(np.float64) for dtype in dtypes)
    direct = standalone(
        GradientRepair(max_iter=2), problem=problem, rng=np.random.default_rng(18)
    )
    with direct as bound:
        repaired = bound.repair(
            np.array([1.1, 1.0]),
            constraints=problem.constraints,
            lb=problem.lb,
            ub=problem.ub,
        )
    assert problem.evaluate_constraints(repaired)[0] <= 0.0
    rounded = repair_candidates(np.array([1.1, 1.0]), problem=problem, repair=part)
    assert problem.evaluate_constraints(rounded)[0] <= 0.0
    assert rounded[1] == pytest.approx(round(rounded[1]))


def _error_codes(root: Any, problem: Any, code: str) -> list[Any]:
    _, diagnostics = preparation_diagnostics(root, problem)
    return [
        item
        for item in diagnostics
        if item.code == code and item.severity.name == "ERROR"
    ]
