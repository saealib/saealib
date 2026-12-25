"""Violation aggregation, raw evaluation, and derived cv recomputation."""

from __future__ import annotations

import contextlib
from typing import Any

import numpy as np
import pytest

from saealib import (
    DirectStrategy,
    EqualityConstraint,
    InequalityConstraint,
    Initializer,
    LHSInitializer,
    Optimizer,
    Problem,
    RoleCallEvent,
    SetParameter,
    ViolationAggregator,
    max_fe,
    max_gen,
)
from saealib.callback import RunEndEvent
from saealib.comparators import SingleObjectiveComparator
from saealib.component import Component, runtime_parameters
from saealib.evaluators import SerialEvaluator
from saealib.exceptions import ReplacementRejectedError, ValidationError
from saealib.execution._derivation import aggregate_violations
from saealib.execution.commit import RejectedParameterChange, ReplaceComponent
from saealib.execution.transition import EvaluateRequest, Transition
from saealib.feedback import OBJECTIVE_SOURCE_CODES, SURROGATE, TRUE
from saealib.population import Population, PopulationAttribute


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
    control = Optimizer(
        problem,
        initializer=LHSInitializer(4, 4),
        termination=max_gen(3),
        violation_aggregator=_Scaled(2.0),
    )
    with control.create_runtime(seed=1, on_rejection="stop") as control_runtime:
        control_runtime.step()
        control_runtime.step()
        control_runtime.step()
        control_fe = control_runtime.result().fe
    with root.create_runtime(seed=1, on_rejection="stop") as runtime:
        runtime.step()
        runtime.step()
        before = runtime.result().archive.get_array("cv").copy()
        runtime.request(SetParameter("violation_aggregator", "scale", 5.0))
        runtime.step()
        after = runtime.result().archive.get_array("cv").copy()
        assert runtime.result().fe == control_fe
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


def test_each_received_row_is_aggregated_once() -> None:
    seen: list[int] = []

    def count(violations, x, g):
        del x, g
        seen.append(len(violations))
        return np.sum(violations, axis=1)

    problem = _problem()
    root = Optimizer(
        problem,
        strategy=DirectStrategy(),
        initializer=LHSInitializer(4, 4),
        termination=max_fe(12),
        violation_aggregator=count,
    )
    with root.create_runtime(seed=1) as runtime:
        runtime.run()
        assert sum(seen) == runtime.result().fe


def test_positive_infinity_is_a_valid_aggregate_and_bad_columns_are_refused() -> None:
    constraints = [InequalityConstraint(lambda x: 1.0)]
    g = np.array([[np.inf], [-np.inf]])
    x = np.zeros((2, 1))
    np.testing.assert_array_equal(
        aggregate_violations(None, constraints, g, x), [np.inf, 0.0]
    )

    def returns_infinity(violations, x, g):
        del x, g
        return np.full(len(violations), np.inf)

    np.testing.assert_array_equal(
        aggregate_violations(returns_infinity, constraints, g, x), [np.inf, np.inf]
    )
    with pytest.raises(ValidationError, match="column"):
        aggregate_violations(None, constraints, np.zeros((2, 2)), x)


def test_aggregator_arrays_are_read_only_and_errors_name_the_aggregator() -> None:
    constraints = [InequalityConstraint(lambda x: float(x[0]), threshold=0.5)]
    g = np.array([[0.2], [0.8]])
    x = np.array([[0.2], [0.8]])

    class MutatesInputs(ViolationAggregator):
        def aggregate(self, violations, x, g):
            violations[0, 0] = 10.0
            return np.sum(violations, axis=1)

    with pytest.raises(ValidationError, match="MutatesInputs"):
        aggregate_violations(MutatesInputs(), constraints, g, x)
    np.testing.assert_array_equal(g, [[0.2], [0.8]])
    np.testing.assert_array_equal(x, [[0.2], [0.8]])

    class MutatesX(ViolationAggregator):
        def aggregate(self, violations, x, g):
            del violations, g
            x[0, 0] = 99.0
            return np.zeros(len(x))

    with pytest.raises(ValidationError, match="MutatesX"):
        aggregate_violations(MutatesX(), constraints, g, x)
    np.testing.assert_array_equal(x, [[0.2], [0.8]])


def test_predicted_rows_keep_cv_when_an_aggregator_is_reapplied() -> None:
    from saealib import PopulationAttribute
    from saealib.execution._derivation import rederive_collection_cv
    from saealib.feedback import OBJECTIVE_SOURCE_CODES, TRUE
    from saealib.population import Population
    from saealib.population.population import OBJECTIVE_SOURCE_COLUMN

    attrs = [
        PopulationAttribute("x", np.float64, (1,)),
        PopulationAttribute("f", np.float64, (1,)),
        PopulationAttribute("g", np.float64, (1,)),
        PopulationAttribute("cv", np.float64, (), default=0.0),
        PopulationAttribute(OBJECTIVE_SOURCE_COLUMN, np.uint8, (), default=255),
    ]
    population = Population(attrs, 2)
    population._extend_internal(
        {
            "x": np.array([[0.0], [2.0]]),
            "f": np.array([[0.0], [4.0]]),
            "g": np.array([[-1.0], [2.0]]),
            "cv": np.array([0.0, 99.0]),
            OBJECTIVE_SOURCE_COLUMN: np.array(
                [OBJECTIVE_SOURCE_CODES[TRUE], OBJECTIVE_SOURCE_CODES["surrogate"]],
                dtype=np.uint8,
            ),
        },
        preserve_ids=True,
    )
    constraints = [InequalityConstraint(lambda x: 0.0)]
    rederive_collection_cv(population, constraints=constraints, aggregator=None)
    np.testing.assert_array_equal(population.get_array("cv"), [0.0, 99.0])


def test_replacing_aggregator_binds_problem_and_rng_before_recompute() -> None:
    problem = _problem()
    root = Optimizer(
        problem,
        strategy=DirectStrategy(),
        initializer=LHSInitializer(4, 4),
        termination=max_gen(3),
    )

    class Bound(ViolationAggregator):
        def __init__(self) -> None:
            self.draw = None

        def aggregate(self, violations, x, g):
            assert self.problem.n_constraints == 1
            self.draw = float(self.rng.random())
            return 2.0 * np.sum(violations, axis=1)

    replacement = Bound()
    with root.create_runtime(seed=1, on_rejection="stop") as runtime:
        runtime.step()
        runtime.request(ReplaceComponent("violation_aggregator", replacement))
        runtime.step()
        active = runtime.optimizer.violation_aggregator
        assert active.draw is not None
        g = runtime.result().archive.get_array("g")
        np.testing.assert_allclose(
            runtime.result().archive.get_array("cv")[: len(g)],
            2.0 * np.maximum(0.0, g[:, 0]),
        )


def test_replacing_aggregator_recomputes_pso_personal_bests() -> None:
    from saealib import PSO

    def weighted(first: float, second: float):
        weights = np.array([first, second])

        def aggregate(violations, x, g):
            del x, g
            return violations @ weights

        return aggregate

    problem = Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            InequalityConstraint(lambda x: 5.0 - float(np.sum(x))),
            InequalityConstraint(lambda x: 5.0 + float(x[0])),
        ],
    )
    root = Optimizer(
        problem,
        algorithm=PSO(),
        strategy=DirectStrategy(),
        initializer=LHSInitializer(6, 6),
        termination=max_gen(4),
        violation_aggregator=weighted(1.0, 1.0),
    )
    with root.create_runtime(seed=1) as runtime:
        runtime.step()
        runtime.step()
        runtime.request(ReplaceComponent("violation_aggregator", _Scaled(1.0)))
        runtime.step()
        population = runtime.result().population
        pbest_g = population.get_array("pbest_g")
        pbest_cv = population.get_array("pbest_cv")
        expected = np.maximum(0.0, pbest_g).sum(axis=1)
        initialized = ~np.isnan(pbest_g).any(axis=1)
        np.testing.assert_allclose(pbest_cv[initialized], expected[initialized])


def test_aggregator_change_rebuilds_pareto_archive_from_the_archive() -> None:
    problem = Problem(
        func=lambda x: float(x[0]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[
            InequalityConstraint(lambda x: 3.0 + float(x[0])),
            InequalityConstraint(lambda x: 3.0 - float(x[0])),
        ],
    )

    def old(violations, x, g):
        del x, g
        return 10.0 * violations[:, 0] + violations[:, 1]

    def new(violations, x, g):
        del x, g
        return violations[:, 0] + 10.0 * violations[:, 1]

    with Optimizer(
        problem,
        strategy=DirectStrategy(),
        initializer=LHSInitializer(8, 8),
        termination=max_gen(6),
        violation_aggregator=old,
    ).create_runtime(seed=1) as runtime:
        runtime.step()
        runtime.step()
        runtime.request(ReplaceComponent("violation_aggregator", new))
        runtime.step()
        archive = runtime.result().archive
        pareto = runtime.result().pareto_archive
        assert float(pareto.get_array("cv").min()) == pytest.approx(
            float(archive.get_array("cv").min())
        )


def test_islands_with_different_aggregators_merge_with_default_sum() -> None:
    from saealib import Islands
    from saealib.execution._derivation import violation_amounts

    problem = _problem()

    def doubled(violations, x, g):
        del x, g
        return 2.0 * np.sum(violations, axis=1)

    def island(aggregator) -> Optimizer:
        return Optimizer(
            problem,
            strategy=DirectStrategy(),
            initializer=LHSInitializer(4, 4),
            termination=max_gen(2),
            violation_aggregator=aggregator,
        )

    with Islands(
        [island(None), island(doubled)], problem=problem, migration_interval=1
    ).create_runtime(seed=1) as runtime:
        runtime.run()
        with pytest.warns(RuntimeWarning, match="default sum"):
            archive = runtime.result().archive
        g = archive.get_array("g")
        expected = violation_amounts(problem.constraints, g).sum(axis=1)
        np.testing.assert_allclose(
            archive.get_array("cv")[: len(g)], expected[: len(g)]
        )


def test_islands_merge_warns_for_separate_equal_aggregators_and_not_for_none() -> None:
    import warnings

    from saealib import Islands
    from saealib.execution._derivation import violation_amounts

    problem = _problem()

    def island(aggregator) -> Optimizer:
        return Optimizer(
            problem,
            strategy=DirectStrategy(),
            initializer=LHSInitializer(4, 4),
            termination=max_gen(2),
            violation_aggregator=aggregator,
        )

    class CallableAggregator:
        def __call__(self, violations, x, g):
            del x, g
            return 2.0 * np.sum(violations, axis=1)

    for aggregators, expected_warning in (
        ((CallableAggregator(), CallableAggregator()), True),
        ((None, None), False),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with Islands(
                [island(aggregators[0]), island(aggregators[1])],
                problem=problem,
                migration_interval=1,
            ).create_runtime(seed=1) as runtime:
                runtime.run()
                archive = runtime.result().archive
        messages = [str(item.message) for item in caught]
        if expected_warning:
            assert len(messages) == 1
            assert "default sum" in messages[0]
            g = archive.get_array("g")
            expected = violation_amounts(problem.constraints, g).sum(axis=1)
            np.testing.assert_allclose(
                archive.get_array("cv")[: len(g)], expected[: len(g)]
            )
        else:
            assert messages == []


def test_replacement_parts_must_carry_their_role() -> None:
    from saealib import BoundReflect, BoundReinit

    problem = _problem()
    root = Optimizer(
        problem,
        strategy=DirectStrategy(),
        initializer=LHSInitializer(4, 4),
        termination=max_gen(2),
    )
    with root.create_runtime(seed=1, on_rejection="stop") as runtime:
        runtime.step()
        runtime.request(ReplaceComponent("comparator.constraint_rule", BoundReinit()))
        with pytest.raises(ReplacementRejectedError, match="constraint_rule"):
            runtime.step()
        runtime.request(ReplaceComponent("violation_aggregator", BoundReflect()))
        with pytest.raises(ReplacementRejectedError, match="violation_aggregator"):
            runtime.step()


class _Child(ViolationAggregator):
    def __init__(self, child: Any) -> None:
        self.child = child

    def aggregate(self, violations, x, g):
        del x, g
        return self.child.factor() * violations[:, 0]


class _BoundChild(Component):
    def factor(self) -> float:
        return float(self.problem.n_constraints) + 0.0 * self.rng.random()


class _Asker(Transition):
    def __init__(self) -> None:
        self.generator: Any = None
        self.closed: list[str] = []

    def apply(self, tctx):
        del tctx

        def body():
            try:
                yield EvaluateRequest(np.empty(0, dtype=np.int64))
            finally:
                self.closed.append("closed")

        self.generator = body()
        return self.generator


class _Raising(Transition):
    def __init__(self) -> None:
        self.closed: list[str] = []

    def apply(self, tctx):
        del tctx
        try:
            if False:
                yield None
            raise RuntimeError("boom")
        finally:
            self.closed.append("closed")


def _constrained_runtime(aggregator=None, *, comparator=None, on_rejection="stop"):
    problem = Problem(
        func=lambda x: float(np.asarray(x, dtype=float)[0]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[InequalityConstraint(lambda x: float(x[0] - 0.5))],
    )
    return Optimizer(
        problem,
        strategy=DirectStrategy(),
        initializer=LHSInitializer(6, 6),
        termination=max_gen(3),
        comparator=comparator,
        violation_aggregator=aggregator,
    ).create_runtime(seed=1, on_rejection=on_rejection)


def test_aggregator_change_with_a_transition_request_is_refused_before_evaluation() -> (
    None
):
    with _constrained_runtime(_Scaled(1.0)) as runtime:
        runtime.step()
        charged = runtime._runtime.ledger.charged
        old = runtime.optimizer.violation_aggregator
        transition = _Asker()
        runtime.request(
            ReplaceComponent("violation_aggregator", _Scaled(5.0), transition)
        )
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        error = raised.value
        assert error.recoverable is True
        assert "different steps" in str(error)
        assert len(error.changes) == 1
        assert runtime.optimizer.violation_aggregator is old
        assert runtime._runtime.ledger.charged == charged
        assert transition.closed == ["closed"]
        assert transition.generator.gi_frame is None


@pytest.mark.parametrize("on_rejection", ["stop", "continue"])
def test_a_rejected_aggregator_change_undoes_every_parameter_write(
    on_rejection: str,
) -> None:
    comparator = SingleObjectiveComparator(
        constraint_rule=__import__(
            "saealib.comparators", fromlist=["FeasibilityFirst"]
        ).FeasibilityFirst(eps_cv=0.0),
    )
    old = _Scaled(1.0)
    with _constrained_runtime(
        old, comparator=comparator, on_rejection=on_rejection
    ) as runtime:
        runtime.step()
        runtime.request(SetParameter("violation_aggregator", "scale", -3.0))
        runtime.request(SetParameter("comparator.constraint_rule", "eps_cv", 0.5))
        if on_rejection == "stop":
            with pytest.raises(ReplacementRejectedError) as raised:
                runtime.step()
            error = raised.value
            assert error.recoverable is True
            assert len(error.changes) == 2
            assert all(
                isinstance(change, RejectedParameterChange) for change in error.changes
            )
        else:
            with pytest.warns(RuntimeWarning):
                runtime.step()
            runtime.run()
        assert runtime.optimizer.violation_aggregator.scale == 1.0
        assert runtime.optimizer.comparator.constraint_rule.eps_cv == 0.0


@pytest.mark.parametrize("on_rejection", ["stop", "continue"])
def test_a_rejected_aggregator_replacement_undoes_other_parameter_writes(
    on_rejection: str,
) -> None:
    with _constrained_runtime(_Scaled(1.0), on_rejection=on_rejection) as runtime:
        runtime.step()
        old = runtime.optimizer.violation_aggregator
        runtime.request(SetParameter("comparator.constraint_rule", "eps_cv", 0.5))
        runtime.request(ReplaceComponent("violation_aggregator", _Invalid()))
        if on_rejection == "stop":
            with pytest.raises(ReplacementRejectedError) as raised:
                runtime.step()
            assert raised.value.recoverable is True
            assert len(raised.value.changes) == 2
        else:
            with pytest.warns(RuntimeWarning):
                runtime.step()
            runtime.run()
        assert runtime.optimizer.violation_aggregator is old
        assert runtime.optimizer.comparator.constraint_rule.eps_cv == 0.0


@pytest.mark.parametrize("on_rejection", ["stop", "continue"])
def test_a_transition_failure_after_parameter_writes_stops_the_run(
    on_rejection: str,
) -> None:
    with _constrained_runtime(
        _Scaled(1.0),
        comparator=SingleObjectiveComparator(),
        on_rejection=on_rejection,
    ) as runtime:
        runtime.step()
        runtime.request(SetParameter("violation_aggregator", "scale", 5.0))
        transition = _Raising()
        runtime.request(
            ReplaceComponent("comparator", SingleObjectiveComparator(), transition)
        )
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is False
        assert len(raised.value.changes) == 2
        with pytest.raises(ReplacementRejectedError):
            runtime.step()
        assert transition.closed == ["closed"]


def test_temporary_binding_covers_aggregator_child_components() -> None:
    with _constrained_runtime(_Scaled(1.0)) as runtime:
        runtime.step()
        runtime.request(ReplaceComponent("violation_aggregator", _Child(_BoundChild())))
        runtime.run()
        archive = runtime.result().archive
        g = archive.get_array("g")[:, 0]
        ratio = archive.get_array("cv")[g > 0] / g[g > 0]
        assert np.allclose(ratio, 1.0)


def test_rederivation_keeps_personal_bests_from_predicted_rows() -> None:
    from saealib.algorithms import PSO
    from saealib.execution._derivation import rederive_collection_cv
    from saealib.population.population import OBJECTIVE_SOURCE_COLUMN

    attrs = [
        PopulationAttribute("x", np.float64, (1,)),
        PopulationAttribute("f", np.float64, (1,)),
        PopulationAttribute("g", np.float64, (1,)),
        PopulationAttribute("cv", np.float64, (), default=0.0),
        PopulationAttribute("pbest_x", np.float64, (1,), default=np.nan),
        PopulationAttribute("pbest_f", np.float64, (1,), default=np.nan),
        PopulationAttribute("pbest_g", np.float64, (1,), default=np.nan),
        PopulationAttribute("pbest_cv", np.float64, (), default=np.nan),
        PopulationAttribute("pbest_source", np.uint8, (), default=255),
        PopulationAttribute(OBJECTIVE_SOURCE_COLUMN, np.uint8, (), default=255),
    ]
    population = Population(attrs, 3)
    population._extend_internal(
        {
            "x": np.array([[0.0], [1.0], [2.0]]),
            "f": np.array([[0.0], [1.0], [4.0]]),
            "g": np.array([[2.0], [2.0], [2.0]]),
            "cv": np.zeros(3),
            "pbest_x": np.array([[0.0], [1.0], [2.0]]),
            "pbest_f": np.array([[0.0], [1.0], [4.0]]),
            "pbest_g": np.array([[2.0], [2.0], [2.0]]),
            "pbest_cv": np.array([99.0, 88.0, 77.0]),
            "pbest_source": np.array(
                [
                    OBJECTIVE_SOURCE_CODES[TRUE],
                    OBJECTIVE_SOURCE_CODES[SURROGATE],
                    255,
                ],
                dtype=np.uint8,
            ),
            OBJECTIVE_SOURCE_COLUMN: np.array(
                [
                    OBJECTIVE_SOURCE_CODES[TRUE],
                    OBJECTIVE_SOURCE_CODES[SURROGATE],
                    OBJECTIVE_SOURCE_CODES[TRUE],
                ],
                dtype=np.uint8,
            ),
        },
        preserve_ids=True,
    )
    constraints = [InequalityConstraint(lambda x: 0.0)]
    rederive_collection_cv(
        population,
        constraints=constraints,
        aggregator=_Scaled(2.0),
        derived_columns=PSO._derived_cv_columns,
    )
    np.testing.assert_allclose(population.get_array("pbest_cv"), [4.0, 88.0, 77.0])


def test_same_aggregator_object_is_always_equal() -> None:
    from saealib.execution.runtime import _same_aggregator

    class Unstable(ViolationAggregator):
        def _criterion_key(self):
            raise RuntimeError("not inspectable")

    aggregator = Unstable()
    assert _same_aggregator(aggregator, aggregator)
    assert not _same_aggregator(Unstable(), Unstable())


def _double_sum(violations, x, g):
    del x, g
    return 2.0 * np.sum(violations, axis=1)


def _assert_archive_violations(archive, scale: float) -> None:
    g = np.asarray(archive.get_array("g"), dtype=float)
    expected = scale * np.maximum(g, 0.0).sum(axis=1)
    assert np.any(expected > 0.0)
    np.testing.assert_allclose(archive.get_array("cv"), expected)


def test_initial_rows_with_stored_values_get_the_aggregate_of_the_run() -> None:
    evaluated: list[np.ndarray] = []
    problem = _problem()
    problem.func = lambda x: (
        evaluated.append(np.array(x)) or float(np.sum(np.asarray(x) ** 2))
    )
    rows_x = np.array([[1.0, 1.0], [0.0, 0.0], [1.5, 0.5], [-1.0, 0.0]])

    class PartlyStored(Initializer):
        n_init_archive = 4
        n_init_population = 4

        def initial_candidates(self, population, archive, *, progress, limit):
            del archive, progress, limit
            rows = population.empty_like(capacity=4)
            stored = np.array([True, True, False, False])
            f = np.where(stored, np.sum(rows_x**2, axis=1), np.nan)
            g = np.where(stored, rows_x.sum(axis=1) - 0.4, np.nan)
            rows.extend(
                {"x": rows_x, "f": f[:, None], "g": g[:, None], "cv": np.zeros(4)}
            )
            return rows

    root = Optimizer(
        problem,
        strategy=DirectStrategy(),
        initializer=PartlyStored(),
        termination=max_fe(2),
        violation_aggregator=_double_sum,
    )
    with root.create_runtime(seed=1) as runtime:
        runtime.step()
        archive = runtime.result().archive
        assert len(archive) == 4
        _assert_archive_violations(archive, 2.0)
    np.testing.assert_array_equal(np.sort(evaluated, axis=0), np.sort(rows_x[2:], 0))


def test_taken_rows_get_the_aggregate_of_the_taking_optimization() -> None:
    class SolveThenTake(DirectStrategy):
        def __init__(self, inner: Optimizer) -> None:
            super().__init__()
            self.inner = inner

        def propose(self, population, archive, *, progress, limit, comparator=None):
            if progress.step == 1:
                self.take(self.solve(self.inner, key="inner", problem=self.problem))
                _assert_archive_violations(archive, 2.0)
            return super().propose(
                population,
                archive,
                progress=progress,
                limit=limit,
                comparator=comparator,
            )

    inner = Optimizer(
        strategy=DirectStrategy(),
        initializer=LHSInitializer(8, 8),
        termination=max_gen(1),
    )
    root = Optimizer(
        _problem(),
        strategy=SolveThenTake(inner),
        initializer=LHSInitializer(6, 6),
        termination=max_gen(1),
        violation_aggregator=_double_sum,
    )
    with root.create_runtime(seed=1) as runtime:
        runtime.step()
        before = len(runtime.result().archive)
        runtime.step()
        archive = runtime.result().archive
        assert len(archive) > 2 * before
        _assert_archive_violations(archive, 2.0)


def test_an_aggregator_that_is_not_callable_is_refused_at_construction() -> None:
    with pytest.raises(ValidationError, match="ViolationAggregator or callable"):
        Optimizer(_problem(), violation_aggregator=1.0)  # type: ignore[arg-type]


def test_a_non_numeric_aggregate_names_the_aggregator() -> None:
    def words(violations, x, g):
        del x, g
        return ["bad"] * len(violations)

    with pytest.raises(ValidationError, match="words must return one non-negative"):
        aggregate_violations(
            words, [InequalityConstraint(lambda x: 1.0)], np.zeros((2, 1)), None
        )


@pytest.mark.parametrize(
    ("g", "message"),
    [
        ([["bad"]], "must be numeric"),
        (np.zeros((1, 1, 1)), "must have shape"),
        (np.zeros((1, 2)), "2 column"),
    ],
)
def test_malformed_constraint_values_are_refused(g, message) -> None:
    with pytest.raises(ValidationError, match=message):
        aggregate_violations(None, [InequalityConstraint(lambda x: 1.0)], g, None)


def test_aggregator_events_cover_adopted_rows_once_on_the_successful_step() -> None:
    from saealib import (
        GA,
        CrossoverBLXAlpha,
        MutationUniform,
        SequentialSelection,
        TruncationSelection,
    )

    calls = [0]

    def objective(x):
        calls[0] += 1
        if calls[0] == 11:
            raise RuntimeError("the row failed")
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    class Aggregator(ViolationAggregator):
        def aggregate(self, violations, x, g):
            del x, g
            return violations.sum(axis=1)

    problem = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[InequalityConstraint(lambda x: float(x[0] - 1.0))],
    )
    algorithm = GA(
        CrossoverBLXAlpha(0.7, 0.4),
        MutationUniform(prob_var=0.3),
        SequentialSelection(),
        TruncationSelection(),
    )
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(4, algorithm=algorithm),
        initializer=LHSInitializer(8, 8),
        termination=max_fe(30),
        violation_aggregator=Aggregator(),
    )
    with optimizer.create_runtime(seed=0, evaluator=SerialEvaluator()) as runtime:
        events: list[RoleCallEvent] = []
        runtime.callbacks.register(RoleCallEvent, events.append)
        runtime.step()
        assert len(events) >= 2
        events.clear()
        with contextlib.suppress(RuntimeError):
            runtime.step()
        assert not [
            event
            for event in events
            if event.role == "violation_aggregator" and event.phase == "after"
        ]
        events.clear()
        # The failed step charged two rows; the next attempt evaluates two more.
        runtime.step()
        rows = [
            len(event.inputs["x"])
            for event in events
            if event.role == "violation_aggregator" and event.phase == "after"
        ]
        assert rows
        assert sum(rows) == 4
        assert runtime.result().fe == 14


class _StoredRows(Initializer):
    def initial_candidates(self, population, archive, *, progress, limit):
        del archive, progress, limit
        rows = population.empty_like(capacity=2)
        rows.extend(
            {
                "x": np.array([[0.0, 0.0], [1.0, 1.0]]),
                "f": np.array([[0.0], [2.0]]),
                "g": np.array([[1.0], [-1.0]]),
                "cv": np.zeros(2),
            }
        )
        return rows


class _RefusingComparator(SingleObjectiveComparator):
    def __init__(self, attempts: list[int], fail: int) -> None:
        super().__init__()
        self.attempts = attempts
        self.fail = fail

    def sort_population(self, population):  # ty: ignore[incompatible-method-override]
        self.attempts.append(1)
        if len(self.attempts) <= self.fail:
            raise RuntimeError("comparison refused")
        return np.arange(len(population))


def _aggregator_after(events: list[Any]) -> list[RoleCallEvent]:
    return [
        event
        for event in events
        if isinstance(event, RoleCallEvent)
        and event.role == "violation_aggregator"
        and event.phase == "after"
    ]


@pytest.mark.parametrize("failures", [1, 2], ids=["one-failure", "two-failures"])
def test_retried_stored_rows_publish_one_aggregator_call(
    failures: int, checked_runtime
) -> None:
    attempts: list[int] = []
    root = Optimizer(
        _problem(),
        strategy=DirectStrategy(),
        initializer=_StoredRows(),
        termination=max_gen(2),
        violation_aggregator=_Scaled(1.0),
        comparator=_RefusingComparator(attempts, failures),
    )
    with checked_runtime(root, seed=1) as runtime:
        events: list[RoleCallEvent] = []
        runtime.callbacks.register(RoleCallEvent, events.append)
        for _ in range(failures):
            with pytest.raises(RuntimeError, match="comparison refused"):
                runtime.step()
        assert runtime.step() is not None
        after = _aggregator_after(events)
        assert len(after) == 1
        assert len(after[0].inputs["x"]) == 2


def test_discarded_initial_rows_publish_no_aggregator_call(checked_runtime) -> None:
    class StoredAndEvaluated(Initializer):
        def initial_candidates(self, population, archive, *, progress, limit):
            del progress, limit
            for index, x in enumerate(([0.0, 0.0], [1.0, 1.0])):
                archive.add(
                    x=np.asarray(x, dtype=float),
                    f=np.array([float(np.sum(np.asarray(x) ** 2))]),
                    g=np.array([float(np.sum(x) - 0.4)]),
                    cv=0.0,
                    id=100 + index,
                )
            candidates = population.empty_like(capacity=2)
            candidates.extend({"x": np.array([[0.5, 0.5], [1.5, 1.5]])})
            return candidates

    root = Optimizer(
        _problem().derive(hard_max_fe=1),
        strategy=DirectStrategy(),
        initializer=StoredAndEvaluated(),
        termination=max_gen(2),
        violation_aggregator=_Scaled(1.0),
    )
    with checked_runtime(root, seed=1) as runtime:
        events: list[Any] = []
        runtime.callbacks.register(RoleCallEvent, events.append)
        runtime.callbacks.register(RunEndEvent, events.append)
        assert runtime.step() is not None
        assert not _aggregator_after(events)
        assert not [
            event
            for event in events
            if isinstance(event, RoleCallEvent) and event.role == "violation_aggregator"
        ]
        ends = [
            index
            for index, event in enumerate(events)
            if isinstance(event, RunEndEvent)
        ]
        assert ends
        assert ends[-1] == len(events) - 1


def test_asynchronous_arrivals_publish_one_aggregator_call_per_row() -> None:
    from saealib import AsyncEvaluator

    root = Optimizer(
        _problem(),
        strategy=DirectStrategy(),
        initializer=LHSInitializer(4, 4),
        termination=max_fe(6),
        violation_aggregator=_Scaled(1.0),
    )
    events: list[RoleCallEvent] = []
    with root.create_runtime(
        seed=1, evaluator=AsyncEvaluator(SerialEvaluator(), max_workers=1)
    ) as runtime:
        runtime.callbacks.register(RoleCallEvent, events.append)
        state = runtime.run()
    after = _aggregator_after(events)
    assert sum(len(event.inputs["x"]) for event in after) == state.fe


def test_inner_optimizations_publish_one_aggregator_call_per_row() -> None:
    inner = Optimizer(
        strategy=DirectStrategy(),
        initializer=LHSInitializer(4, 4),
        termination=max_gen(1),
        violation_aggregator=_Scaled(1.0),
    )

    class Solver(DirectStrategy):
        def __init__(self, template) -> None:
            super().__init__()
            self.inner = template

        def propose(self, population, archive, *, progress, limit, comparator=None):
            if progress.step == 1:
                self.solve(self.inner, key="inner", problem=self.problem)
            return super().propose(
                population,
                archive,
                progress=progress,
                limit=limit,
                comparator=comparator,
            )

    root = Optimizer(
        _problem(),
        strategy=Solver(inner),
        initializer=LHSInitializer(2, 2),
        termination=max_fe(6),
        violation_aggregator=_Scaled(1.0),
    )
    events: list[RoleCallEvent] = []
    with root.create_runtime(seed=1) as runtime:
        runtime.callbacks.register(RoleCallEvent, events.append)
        state = runtime.run()
    after = _aggregator_after(events)
    assert sum(len(event.inputs["x"]) for event in after) == state.fe
