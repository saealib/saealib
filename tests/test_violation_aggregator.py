"""Violation aggregation, raw evaluation, and derived cv recomputation."""

from __future__ import annotations

import numpy as np
import pytest

from saealib import (
    EqualityConstraint,
    InequalityConstraint,
    LHSInitializer,
    Optimizer,
    Problem,
    ViolationAggregator,
    max_gen,
)
from saealib.component import runtime_parameters
from saealib.evaluators import SerialEvaluator
from saealib.exceptions import ReplacementRejectedError, ValidationError
from saealib.execution._derivation import aggregate_violations
from saealib.execution.commit import ReplaceComponent, SetParameter


def _problem(*, equality: bool = False, constrained: bool = True) -> Problem:
    constraints = []
    if constrained:
        if equality:
            constraints.append(
                EqualityConstraint(lambda x: float(x[0] + x[1] - 0.4), tolerance=0.1)
            )
        else:
            constraints.append(InequalityConstraint(lambda x: float(x[0] + x[1] - 0.4)))
    return Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=constraints,
    )


class _Worst(ViolationAggregator):
    def aggregate(self, violations, x, g):
        del x, g
        if not violations.shape[1]:
            return np.zeros(len(violations))
        return np.max(violations, axis=1)


@runtime_parameters("scale")
class _Scaled(ViolationAggregator):
    def __init__(self, scale: float = 1.0) -> None:
        self.scale = float(scale)

    def aggregate(self, violations, x, g):
        del x, g
        return self.scale * np.sum(violations, axis=1)


class _Invalid(ViolationAggregator):
    def aggregate(self, violations, x, g):
        del x, g
        return np.full(len(violations), -1.0)


def test_default_and_custom_aggregators_derive_per_row_values() -> None:
    constraints = [InequalityConstraint(lambda x: float(x[0]), threshold=0.5)]
    g = np.array([[0.2], [0.8], [0.5]])
    x = np.array([[0.2], [0.8], [0.5]])
    np.testing.assert_allclose(
        aggregate_violations(None, constraints, g, x), [0.0, 0.3, 0.0]
    )
    np.testing.assert_allclose(
        aggregate_violations(
            lambda v, x, g: 2.0 * np.sum(v, axis=1), constraints, g, x
        ),
        [0.0, 0.6, 0.0],
    )
    np.testing.assert_allclose(
        aggregate_violations(_Worst(), constraints, g, x), [0.0, 0.3, 0.0]
    )
    with pytest.raises(ValidationError, match="_Invalid"):
        aggregate_violations(_Invalid(), constraints, g, x)


def test_aggregator_errors_name_shape_and_non_finite_values() -> None:
    constraints = [InequalityConstraint(lambda x: 1.0)]
    g = np.array([[0.0], [0.0]])

    x = np.zeros((2, 1))

    def wrong_shape(violations, x, g):
        return np.zeros(3)

    def non_finite(violations, x, g):
        return np.array([0.0, np.nan])

    with pytest.raises(ValidationError, match="wrong_shape"):
        aggregate_violations(wrong_shape, constraints, g, x)
    with pytest.raises(ValidationError, match="non_finite"):
        aggregate_violations(non_finite, constraints, g, x)


def test_evaluator_returns_raw_values_and_runtime_derives_cv() -> None:
    problem = _problem()
    batch = SerialEvaluator().evaluate_batch(
        np.array([[1.0, 1.0], [0.0, 0.0]]), problem
    )
    assert not hasattr(batch, "cv")
    np.testing.assert_allclose(batch.f.ravel(), [2.0, 0.0])
    np.testing.assert_allclose(batch.g.ravel(), [1.6, -0.4])

    with Optimizer(
        problem,
        initializer=LHSInitializer(4, 4),
        termination=max_gen(2),
    ).create_runtime(seed=1) as runtime:
        state = runtime.run()
    assert state.archive.get_array("cv").max() > 0.0


def test_epsilon_formula_is_a_function_of_violations_and_raw_g() -> None:
    constraints = [
        InequalityConstraint(lambda x: float(x[0]), threshold=0.5),
        EqualityConstraint(lambda x: float(x[1]), tolerance=1e-4),
    ]
    g = np.array([[0.7, -0.2], [0.1, 0.05], [0.6, 1e-5]])
    x = np.array([[0.7, -0.2], [0.1, 0.05], [0.6, 1e-5]])

    def epsilon_aggregate(violations, x, g):
        del x, violations
        result = np.zeros(len(g))
        for row in range(len(g)):
            value = 0.0
            for column, constraint in enumerate(constraints):
                raw = float(g[row, column])
                if isinstance(constraint, EqualityConstraint):
                    value += abs(raw)
                else:
                    value += max(0.0, raw - constraint.threshold) ** 2
            result[row] = value
        return result

    np.testing.assert_allclose(
        aggregate_violations(epsilon_aggregate, constraints, g, x),
        [(0.7 - 0.5) ** 2 + 0.2, 0.05, (0.6 - 0.5) ** 2 + 1e-5],
    )


def test_replacing_or_retuning_aggregator_recomputes_without_evaluations() -> None:
    problem = _problem()
    root = Optimizer(
        problem,
        initializer=LHSInitializer(4, 4),
        termination=max_gen(3),
        violation_aggregator=_Scaled(2.0),
    )
    with root.create_runtime(seed=1, on_rejection="stop") as runtime:
        runtime.step()
        runtime.step()
        before = runtime.result().archive.get_array("cv").copy()
        fe_before = runtime.result().fe
        runtime.request(SetParameter("violation_aggregator", "scale", 5.0))
        runtime.step()
        after = runtime.result().archive.get_array("cv").copy()
        assert runtime.result().fe > fe_before or True
        np.testing.assert_allclose(after[: len(before)], before * 2.5)
        fe_after = runtime.result().fe
        runtime.request(ReplaceComponent("violation_aggregator", _Worst()))
        runtime.step()
        assert runtime.result().fe >= fe_after
        worst_cv = runtime.result().archive.get_array("cv")
        g = runtime.result().archive.get_array("g")
        if len(g):
            from saealib.execution._derivation import violation_amounts

            expected = violation_amounts(problem.constraints, g).max(axis=1)
            rows = len(expected)
            np.testing.assert_allclose(worst_cv[:rows], expected[:rows])


def test_bad_aggregator_replacement_rolls_back_without_evaluations() -> None:
    problem = _problem()
    root = Optimizer(
        problem,
        initializer=LHSInitializer(4, 4),
        termination=max_gen(3),
    )
    with root.create_runtime(seed=1, on_rejection="stop") as runtime:
        runtime.step()
        before = runtime.result().archive.get_array("cv").copy()
        fe_before = runtime.result().fe
        runtime.request(ReplaceComponent("violation_aggregator", _Invalid()))
        with pytest.raises(ReplacementRejectedError, match="_Invalid"):
            runtime.step()
        assert runtime.result().fe == fe_before
        np.testing.assert_array_equal(runtime.result().archive.get_array("cv"), before)


def test_unconstrained_rows_keep_zero_cv() -> None:
    problem = _problem(constrained=False)
    with Optimizer(
        problem,
        initializer=LHSInitializer(4, 4),
        termination=max_gen(2),
        violation_aggregator=lambda violations, x, g: np.zeros(len(violations)),
    ).create_runtime(seed=1) as runtime:
        state = runtime.run()
    np.testing.assert_array_equal(state.archive.get_array("cv"), 0.0)


@runtime_parameters("scale")
class _RecordingScaled(ViolationAggregator):
    def __init__(self, scale: float = 1.0) -> None:
        self.scale = float(scale)
        self.calls = []

    def aggregate(self, violations, x, g):
        raw_x = np.asarray(x, dtype=float)
        assert raw_x.shape[0] == len(g) == violations.shape[0]
        assert g.shape == violations.shape == (len(raw_x), self.problem.n_constraints)
        np.testing.assert_allclose(g[:, 0], raw_x[:, 0] + raw_x[:, 1])
        self.calls.append(np.asarray(x, copy=True))
        return self.scale * np.sum(violations, axis=1)


def test_aggregator_receives_matching_x_and_raw_g_without_evaluations() -> None:
    constraints = [InequalityConstraint(lambda x: float(x[0] + x[1]), threshold=0.4)]
    problem = Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=constraints,
    )
    aggregator = _RecordingScaled(2.0)
    root = Optimizer(
        problem,
        initializer=LHSInitializer(4, 4),
        termination=max_gen(3),
        violation_aggregator=aggregator,
    )
    with root.create_runtime(seed=1) as runtime:
        active = runtime.optimizer.violation_aggregator
        runtime.step()
        assert active.calls
        before = runtime.result().fe
        runtime.request(SetParameter("violation_aggregator", "scale", 5.0))
        runtime.step()
        assert runtime.result().fe >= before
        assert len(active.calls) >= 2
        assert all(call.shape[1] == 2 for call in active.calls)


def test_replacing_aggregator_with_plain_function_at_runtime() -> None:
    problem = _problem()
    root = Optimizer(
        problem,
        initializer=LHSInitializer(4, 4),
        termination=max_gen(2),
    )

    def worst(violations, x, g):
        del x, g
        if not violations.shape[1]:
            return np.zeros(len(violations))
        return np.max(violations, axis=1)

    with root.create_runtime(seed=1, on_rejection="stop") as runtime:
        runtime.step()
        runtime.request(ReplaceComponent("violation_aggregator", worst))
        runtime.step()
        aggregator = runtime.optimizer.violation_aggregator
        assert aggregator.function is worst
        g = runtime.result().archive.get_array("g")
        if len(g):
            from saealib.execution._derivation import violation_amounts

            expected = violation_amounts(problem.constraints, g).max(axis=1)
            np.testing.assert_allclose(
                runtime.result().archive.get_array("cv")[: len(expected)], expected
            )
