"""Built-in constraint rules, extra value columns, and rule caches."""

from __future__ import annotations

from functools import partial
from typing import Any

import numpy as np
import pytest

from saealib import (
    ConstraintRule,
    DirectStrategy,
    FeasibilityFirst,
    FixedSchedule,
    InequalityConstraint,
    LHSInitializer,
    NSGA2Comparator,
    Optimizer,
    Penalty,
    Population,
    PopulationAttribute,
    Problem,
    SetParameter,
    SingleObjectiveComparator,
    StochasticRanking,
    WeightedSumComparator,
    max_gen,
)
from saealib.comparators import (
    Comparator,
    EpsilonDominanceComparator,
    HypervolumeComparator,
    NSGA3Comparator,
    ParetoComparator,
    RNSGA2Comparator,
    SPEA2Comparator,
)
from saealib.component import Component, standalone
from saealib.decomposition import DecompositionComparator, TchebycheffDecomposition
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution._component_streams import _standalone
from saealib.population import Archive
from saealib.registry import build, to_spec
from saealib.surrogate.training_set import (
    PairwiseComparisonSet,
    ReferencePointComparisonSet,
)


def _problem(n_obj: int = 1, direction: float = -1.0) -> Problem:
    def func(x):
        values = np.asarray(x, dtype=float)
        if n_obj == 1:
            return float(np.sum(values**2))
        return np.asarray(
            [
                float(np.sum(values**2)),
                float(np.sum((values - 1.0) ** 2)),
            ]
        )[:n_obj]

    d = np.array([direction]) if n_obj == 1 else np.full(n_obj, direction)
    return Problem(
        func=func,
        dim=2,
        n_obj=n_obj,
        direction=d,
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )


def _population(
    f: Any, cv: Any, *, n_obj: int | None = None, g: Any = None
) -> Population:
    f_arr = np.asarray(f, dtype=float)
    if f_arr.ndim == 1:
        f_arr = f_arr[:, None]
    n = len(f_arr)
    if n_obj is None:
        n_obj = f_arr.shape[1]
    if g is None:
        g_arr = np.zeros((n, 0), dtype=float)
    else:
        g_arr = np.asarray(g, dtype=float)
        if g_arr.ndim == 1:
            g_arr = g_arr[:, None]
    attrs = [
        PopulationAttribute("f", np.float64, (n_obj,)),
        PopulationAttribute("g", np.float64, (g_arr.shape[1],), default=0.0),
        PopulationAttribute("cv", np.float64, (), default=0.0),
        PopulationAttribute("id", np.int64, (), default=-1),
    ]
    pop = Population(attrs, max(n, 1))
    if n:
        pop._extend_internal(
            {
                "f": f_arr,
                "g": g_arr,
                "cv": np.asarray(cv, dtype=float),
                "id": np.arange(n, dtype=np.int64),
            },
            preserve_ids=True,
        )
    return pop


class _ViolationColumn(ConstraintRule):
    def apply(self, population):
        f = np.asarray(population.get_array("f"), dtype=float)
        cv = np.asarray(population.get_array("cv"), dtype=float)
        return np.zeros(len(cv)), np.column_stack([f, cv])


class TestPenalty:
    def test_minimization_penalizes_infeasible_rows(self) -> None:
        comp = SingleObjectiveComparator(constraint_rule=Penalty(10.0))
        pop = _population([1.0, 2.0], [5.0, 0.0])
        assert comp.sort_population(pop).tolist() == [1, 0]
        assert comp.compare_population(pop, 0, 1) == 1
        assert comp.compare_population(pop, 0, 0) == 0

    def test_maximization_penalizes_infeasible_rows(self) -> None:
        comp = SingleObjectiveComparator(constraint_rule=Penalty(10.0))
        pop = _population([5.0, 2.0], [1.0, 0.0])
        # Maximize 5 - 10 = -5 versus 2; the feasible row wins.
        assert comp.sort_population(pop, direction=[1.0]).tolist() == [1, 0]

    def test_weight_change_reorders_an_unchanged_population(self) -> None:
        rule = Penalty(1.0)
        comp = SingleObjectiveComparator(constraint_rule=rule)
        pop = _population([0.0, 4.0], [1.0, 0.5])
        assert comp.sort_population(pop).tolist() == [0, 1]
        rule.set_params(weight=10.0)
        assert comp.sort_population(pop).tolist() == [1, 0]

    def test_values_are_compared_in_the_problem_direction(self) -> None:
        rule = Penalty(4.0)
        comp = SingleObjectiveComparator(constraint_rule=rule)
        pop = _population([3.0, 0.0], [1.0, 0.0])
        # Values are 3 - 4 = -1 for row 0 and 0 for row 1 under maximize.
        assert comp.sort_population(pop, direction=[1.0]).tolist() == [1, 0]

    def test_zero_weight_keeps_infinite_violation_from_making_nan(self) -> None:
        rule = Penalty(0.0)
        pop = _population([1.0, 2.0], [np.inf, 0.0])
        with _standalone(rule, _problem(), seed=0):
            _tier, values = rule.apply(pop)
        np.testing.assert_array_equal(values, [[1.0], [2.0]])


class TestStochasticRanking:
    def test_pf_one_orders_by_objective_only(self) -> None:
        problem = _problem()
        comp = SingleObjectiveComparator(constraint_rule=StochasticRanking(pf=1.0))
        pop = _population([0.0, 1.0, 2.0], [10.0, 10.0, 0.0])
        with _standalone(comp, problem, seed=0):
            assert comp.sort_population(pop).tolist() == [0, 1, 2]
            assert comp.compare_population(pop, 0, 2) == -1
            assert comp.compare_population(pop, 2, 2) == 0

    def test_pf_zero_orders_by_violation_for_infeasible_pairs(self) -> None:
        problem = _problem()
        comp = SingleObjectiveComparator(constraint_rule=StochasticRanking(pf=0.0))
        pop = _population([0.0, 1.0, 2.0], [10.0, 5.0, 0.0])
        with _standalone(comp, problem, seed=0):
            assert comp.sort_population(pop).tolist() == [2, 1, 0]

    def test_multiobjective_uses_rank_objectives(self) -> None:
        problem = _problem(n_obj=2)
        f = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [2.0, 2.0]])
        cv = np.zeros(4)
        nsga = NSGA2Comparator()
        stoch = NSGA2Comparator(
            constraint_rule=StochasticRanking(pf=1.0),
        )
        expected = nsga.sort_population(_population(f, cv, n_obj=2)).tolist()
        with _standalone(stoch, problem, seed=0):
            order = stoch.sort_population(_population(f, cv, n_obj=2)).tolist()
        assert order == expected

    def test_maximization_uses_problem_direction(self) -> None:
        problem = _problem(direction=1.0)
        comp = SingleObjectiveComparator(constraint_rule=StochasticRanking(pf=1.0))
        pop = _population([1.0, 3.0, 2.0], [0.0, 0.0, 0.0])
        with _standalone(comp, problem, seed=0):
            assert comp.sort_population(pop).tolist() == [1, 2, 0]

    def test_fixed_seed_reproduces_and_reuses_the_ranked_result(self) -> None:
        problem = _problem()
        f = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        cv = np.array([3.0, 0.0, 2.0, 0.0, 1.0, 0.0])

        def order(seed: int) -> list[int]:
            comp = SingleObjectiveComparator(constraint_rule=StochasticRanking(pf=0.45))
            pop = _population(f, cv)
            with _standalone(comp, problem, seed=seed):
                first = comp.sort_population(pop).tolist()
                second = comp.sort_population(pop).tolist()
                assert first == second
                return first

        assert order(3) == order(3)
        assert order(3) != order(4)

    def test_pf_change_invalidates_the_cached_rank(self) -> None:
        problem = _problem()
        rule = StochasticRanking(pf=0.0)
        comp = SingleObjectiveComparator(constraint_rule=rule)
        pop = _population([0.0, 1.0], [10.0, 0.0])
        with _standalone(comp, problem, seed=0):
            assert comp.sort_population(pop).tolist() == [1, 0]
            rule.set_params(pf=1.0)
            assert comp.sort_population(pop).tolist() == [0, 1]

    def test_rejects_probability_outside_unit_interval(self) -> None:
        from saealib.exceptions import ConfigurationError

        with pytest.raises(ConfigurationError, match="pf"):
            StochasticRanking(pf=1.5)


class TestExtraValueColumns:
    def test_extra_violation_column_ranks_with_pareto_comparison(self) -> None:
        comp = NSGA2Comparator(constraint_rule=_ViolationColumn())
        pop = _population([0.0, 2.0, 1.0], [5.0, 0.0, 0.0])
        order = comp.sort_population(pop).tolist()
        assert order[-1] == 1
        assert set(order[:2]) == {0, 2}
        assert comp.compare_population(pop, 2, 1) == -1

    def test_extra_column_is_smaller_better_with_maximization(self) -> None:
        comp = ParetoComparator(constraint_rule=_ViolationColumn())
        pop = _population([5.0, 5.0], [10.0, 0.0])
        assert comp.sort_population(pop, direction=[1.0]).tolist() == [1, 0]
        assert comp.compare_population(pop, 1, 0, direction=[1.0]) == -1
        pop2 = _population([5.0, 4.0], [0.0, 0.0])
        assert comp.sort_population(pop2, direction=[1.0]).tolist() == [0, 1]

    @pytest.mark.parametrize(
        ("comparator", "name"),
        [
            (
                lambda: SingleObjectiveComparator(constraint_rule=_ViolationColumn()),
                "SingleObjectiveComparator",
            ),
            (
                lambda: WeightedSumComparator(constraint_rule=_ViolationColumn()),
                "WeightedSumComparator",
            ),
            (
                lambda: DecompositionComparator(
                    TchebycheffDecomposition(),
                    np.array([0.5]),
                    constraint_rule=_ViolationColumn(),
                ),
                "DecompositionComparator",
            ),
            (
                lambda: HypervolumeComparator(constraint_rule=_ViolationColumn()),
                "HypervolumeComparator",
            ),
            (
                lambda: NSGA3Comparator(
                    np.array([[1.0]]),
                    constraint_rule=_ViolationColumn(),
                ),
                "NSGA3Comparator",
            ),
            (
                lambda: RNSGA2Comparator(
                    np.array([[0.5]]),
                    constraint_rule=_ViolationColumn(),
                ),
                "RNSGA2Comparator",
            ),
        ],
    )
    def test_comparators_without_extra_columns_refuse_the_rule(
        self, comparator, name: str
    ) -> None:
        pop = _population([1.0, 2.0], [0.0, 1.0])
        with pytest.raises(
            ValidationError, match=f"{name}.*_ViolationColumn|_ViolationColumn.*{name}"
        ):
            comparator().sort_population(pop)

    def test_custom_comparator_can_use_extra_columns(self) -> None:
        class SecondColumn(Comparator):
            accepts_extra_values = True

            def __init__(self, *, constraint_rule=None):
                super().__init__(np.empty(0), 1e-6, constraint_rule=constraint_rule)

            def order(self, group):
                values = np.asarray(group.get_array("f"), dtype=float)
                return np.argsort(values[:, 1], kind="stable")

        comp = SecondColumn(constraint_rule=_ViolationColumn())
        pop = _population([0.0, 1.0, 2.0], [5.0, 2.0, 0.0])
        assert comp.sort_population(pop).tolist() == [2, 1, 0]


class TestRuleIntegration:
    def test_required_attribute_is_written_by_prepare_population(self) -> None:
        attrs = [
            PopulationAttribute("f", np.float64, (2,)),
            PopulationAttribute("g", np.float64, (0,)),
            PopulationAttribute("cv", np.float64, (), default=0.0),
            PopulationAttribute("spea2_fitness", np.float64, (), default=np.nan),
        ]
        pop = Population(attrs, 5)
        f = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [2.0, 2.0], [3.0, 3.0]])
        pop._extend_internal(
            {
                "f": f,
                "g": np.zeros((5, 0)),
                "cv": np.array([0.0, 0.0, 0.0, 1.0, 2.0]),
                "spea2_fitness": np.full(5, np.nan),
            },
            preserve_ids=True,
        )
        comp = SPEA2Comparator()
        comp.rank_population(pop)
        expected = comp._compute_fitness(_population(f[:3], [0.0, 0.0, 0.0], n_obj=2))
        np.testing.assert_allclose(pop.get_array("spea2_fitness")[:3], expected)
        for row in (3, 4):
            single = comp._compute_fitness(_population([f[row]], [0.0], n_obj=2))
            assert pop.get_array("spea2_fitness")[row] == pytest.approx(single[0])

    def test_equal_rows_compare_equal_and_empty_population_sorts_empty(self) -> None:
        problem = _problem()
        comp = SingleObjectiveComparator(constraint_rule=Penalty(1.0))
        pop = _population([1.0, 1.0], [0.5, 0.5])
        assert comp.compare_population(pop, 0, 1) == 0
        for comparator in (
            SingleObjectiveComparator(),
            NSGA2Comparator(),
            SingleObjectiveComparator(constraint_rule=Penalty(1.0)),
        ):
            empty = _population([], [])
            assert comparator.sort_population(empty).tolist() == []
        stoch = SingleObjectiveComparator(constraint_rule=StochasticRanking())
        empty = _population([], [])
        with _standalone(stoch, problem, seed=0):
            assert stoch.sort_population(empty).tolist() == []

    def test_controller_rule_parameter_write_keeps_rows_and_evaluations(self) -> None:
        problem = Problem(
            func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-2.0, -2.0],
            ub=[2.0, 2.0],
            constraints=[InequalityConstraint(lambda x: 1.0 - float(np.sum(x)))],
        )
        optimizer = Optimizer(
            problem,
            strategy=DirectStrategy(),
            comparator=SingleObjectiveComparator(constraint_rule=Penalty(1.0)),
            initializer=LHSInitializer(8, 4, 3),
            termination=max_gen(2),
        )
        runtime = optimizer.create_runtime(seed=3)
        runtime.add_controller(
            FixedSchedule(
                {1: [SetParameter("comparator.constraint_rule", "weight", 50.0)]}
            )
        )
        try:
            state = runtime.run()
            rule = runtime.optimizer.comparator.constraint_rule
            assert rule.weight == pytest.approx(50.0)
            assert state.fe == 16
            archive = state.archive
            x = archive.get_array("x")
            f = archive.get_array("f")
            np.testing.assert_allclose(
                f[:, 0],
                np.sum(np.asarray(x, dtype=float) ** 2, axis=1),
            )
        finally:
            runtime.close()

    def test_pairwise_training_set_uses_the_rule_for_pairs(self) -> None:
        arc = Archive(
            [
                PopulationAttribute("x", np.float64, (2,)),
                PopulationAttribute("f", np.float64, (1,)),
                PopulationAttribute("g", np.float64, (0,)),
                PopulationAttribute("cv", np.float64, ()),
            ],
            8,
        )
        rows = [
            (np.array([0.0, 0.0]), 0.0, 1.0),
            (np.array([1.0, 0.0]), 1.0, 0.0),
            (np.array([2.0, 0.0]), 2.0, 0.0),
        ]
        for x, f, cv in rows:
            arc.add(x=x, f=np.array([f]), g=np.zeros(0), cv=cv)
        problem = _problem()
        comparator = SingleObjectiveComparator(
            constraint_rule=Penalty(10.0),
        )
        training_set = PairwiseComparisonSet(source="archive")
        with _standalone(training_set, problem, seed=0):
            data = training_set.build(arc, None, comparator=comparator)
        # The penalty ranks row 1 first, row 2 second, and row 0 last.
        order = [1.0, 2.0, 0.0]
        wins = [order.index(a) < order.index(b) for a, b in data.train_x[:, [0, 2]]]
        assert data.train_y.tolist() == wins


class TestOrderOnlyComparator:
    def test_order_only_comparator_works_with_every_rule(self) -> None:
        class FirstObjective(Comparator):
            def __init__(self, *, constraint_rule=None):
                super().__init__(np.empty(0), 1e-6, constraint_rule=constraint_rule)

            def order(self, group):
                values = np.asarray(group.get_array("f"), dtype=float)
                return np.argsort(values[:, 0], kind="stable")

        problem = _problem()
        expected_orders = {
            "FeasibilityFirst": [1, 2, 0],
            "Penalty": [1, 2, 0],
            "StochasticRanking": None,
        }
        for rule in (
            FeasibilityFirst(),
            Penalty(2.0),
            StochasticRanking(pf=0.5),
        ):
            comparator = FirstObjective(constraint_rule=rule)
            pop = _population([3.0, 1.0, 2.0], [1.0, 0.0, 0.2])
            with _standalone(comparator, problem, seed=5):
                order = comparator.sort_population(pop).tolist()
                assert sorted(order) == [0, 1, 2]
                expected = expected_orders[type(rule).__name__]
                if expected is not None:
                    assert order == expected
                for position, row_a in enumerate(order):
                    for row_b in order[position + 1 :]:
                        assert comparator.compare_population(pop, row_a, row_b) <= 0
                assert comparator.compare_population(pop, order[0], order[-1]) == -1


class TestRuleSpecs:
    def test_rules_and_rule_bearing_comparators_round_trip(self) -> None:
        for rule in (
            FeasibilityFirst(eps_cv=0.25),
            Penalty(3.0),
            StochasticRanking(0.3),
        ):
            rebuilt = build(to_spec(rule))
            assert type(rebuilt) is type(rule)
            assert rebuilt._criterion_key() == rule._criterion_key()
        assert Penalty(3.0)._criterion_key() != Penalty(4.0)._criterion_key()
        assert (
            FeasibilityFirst(eps_cv=0.1)._criterion_key()
            != FeasibilityFirst(eps_cv=0.2)._criterion_key()
        )
        assert (
            StochasticRanking(pf=0.1)._criterion_key()
            != StochasticRanking(pf=0.2)._criterion_key()
        )
        comparator = NSGA2Comparator(
            constraint_rule=Penalty(7.0),
        )
        rebuilt = build(to_spec(comparator))
        assert isinstance(rebuilt, NSGA2Comparator)
        assert isinstance(rebuilt.constraint_rule, Penalty)
        assert rebuilt.constraint_rule.weight == pytest.approx(7.0)

    def test_rule_validation_errors_name_the_rule(self) -> None:
        class BadTier(ConstraintRule):
            def apply(self, population):
                tier = np.zeros(len(population))
                tier[0] = np.nan
                return tier, population.get_array("f")

        class MissingValues(ConstraintRule):
            def apply(self, population):
                return np.zeros(len(population)), np.zeros((len(population), 0))

        class NotPair(ConstraintRule):
            def apply(self, population):
                return np.zeros(len(population))

        pop = _population([1.0, 2.0], [0.0, 0.0])
        for rule, name in (
            (BadTier(), "BadTier"),
            (MissingValues(), "MissingValues"),
            (NotPair(), "NotPair"),
        ):
            with pytest.raises(ValidationError, match=name):
                SingleObjectiveComparator(constraint_rule=rule).sort_population(pop)


class TestFeasibilityFirstRule:
    def test_rule_result_cache_is_invalidated_by_parameter(self) -> None:
        rule = FeasibilityFirst(eps_cv=0.0)
        comp = SingleObjectiveComparator(constraint_rule=rule)
        pop = _population([1.0, 2.0], [0.4, 0.0])
        assert comp.sort_population(pop).tolist() == [1, 0]
        rule.set_params(eps_cv=0.5)
        assert comp.sort_population(pop).tolist() == [0, 1]


class TestFixedReviewRegressions:
    def test_ranking_cache_uses_comparator_attributes_and_rule_parameters(self) -> None:
        class ByColumn(Comparator):
            def __init__(self, k=0, *, constraint_rule=None):
                super().__init__(
                    np.empty(0),
                    1e-6,
                    constraint_rule=constraint_rule,
                )
                self.k = k

            def order(self, group):
                values = np.asarray(group.get_array("f"), dtype=float)
                return np.argsort(values[:, self.k], kind="stable")

        f = [[0.0, 2.0], [1.0, 1.0], [2.0, 0.0]]
        first = ByColumn(0)
        pop = _population(f, [0.0, 0.0, 0.0])
        assert first.sort_population(pop).tolist() == [0, 1, 2]
        assert ByColumn(1).sort_population(pop).tolist() == [2, 1, 0]
        first.k = 1
        assert first.sort_population(pop).tolist() == [2, 1, 0]

    def test_extra_values_are_refused_until_comparator_accepts_them(self) -> None:
        class OrderSecond(Comparator):
            accepts_extra_values = True

            def __init__(self, *, constraint_rule=None):
                super().__init__(np.empty(0), 1e-6, constraint_rule=constraint_rule)

            def order(self, group):
                values = np.asarray(group.get_array("f"), dtype=float)
                return np.argsort(values[:, 1], kind="stable")

        class Refusing(OrderSecond):
            accepts_extra_values = False

        pop = _population([0.0, 1.0, 2.0], [5.0, 2.0, 0.0])
        with pytest.raises(
            ValidationError, match=r"Refusing.*_ViolationColumn|Provides"
        ):
            Refusing(constraint_rule=_ViolationColumn()).sort_population(pop)
        accepted = OrderSecond(constraint_rule=_ViolationColumn())
        assert accepted.sort_population(pop).tolist() == [2, 1, 0]

    def test_reversed_f_view_is_not_treated_as_the_population_f(self) -> None:
        class ReverseColumns(ConstraintRule):
            def apply(self, population):
                return np.zeros(len(population)), population.get_array("f")[:, ::-1]

        class FirstValue(Comparator):
            def __init__(self, *, constraint_rule=None):
                super().__init__(np.empty(0), 1e-6, constraint_rule=constraint_rule)

            def order(self, group):
                values = np.asarray(group.get_array("f"), dtype=float)
                return np.argsort(values[:, 0], kind="stable")

        pop = _population([[0.0, 2.0], [1.0, 1.0]], [0.0, 0.0], n_obj=2)
        comp = FirstValue(constraint_rule=ReverseColumns())
        assert comp.sort_population(pop).tolist() == [1, 0]

    def test_negative_row_indices_compare_like_positive_ones(self) -> None:
        pop = _population([0.0, 1.0, 2.0], [1.0, 0.0, 0.0])
        comp = NSGA2Comparator()
        assert comp.compare_population(pop, 1, -1) == comp.compare_population(pop, 1, 2)
        with pytest.raises(IndexError):
            comp.compare_population(pop, 0, 3)

    def test_equal_violation_compares_by_objective_not_tie(self) -> None:
        rule = FeasibilityFirst()
        comp = SingleObjectiveComparator(constraint_rule=rule)
        pop = _population([3.0, 1.0], [1.0, 1.0])
        assert comp.sort_population(pop).tolist() == [1, 0]
        assert comp.compare_population(pop, 0, 1) == 1
        assert comp.compare_population(pop, 1, 0) == -1

    def test_stochastic_ranking_direct_call_and_result_best_front(self) -> None:
        from saealib.execution._component_streams import _standalone

        pop = _population([0.0, 1.0, 2.0], [10.0, 10.0, 0.0])
        direct = SingleObjectiveComparator(constraint_rule=StochasticRanking(seed=3))
        first = direct.sort_population(pop).tolist()
        again = SingleObjectiveComparator(constraint_rule=StochasticRanking(seed=3))
        assert again.sort_population(pop).tolist() == first
        assert direct.sort_population(pop).tolist() == first

        problem = Problem(
            func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-2.0, -2.0],
            ub=[2.0, 2.0],
            constraints=[InequalityConstraint(lambda x: 1.0 - float(np.sum(x)))],
        )
        comparator = SingleObjectiveComparator(
            constraint_rule=StochasticRanking(seed=5)
        )
        optimizer = Optimizer(
            problem,
            strategy=DirectStrategy(),
            comparator=comparator,
            initializer=LHSInitializer(8, 4, 3),
            termination=max_gen(2),
        )
        runtime = optimizer.create_runtime(seed=7)
        try:
            runtime.run()
            result = runtime.result()
        finally:
            runtime.close()
        assert result.best(result.ctx.comparator)[1].shape == (1,)
        assert result.front(result.ctx.comparator)[1].shape[1] == 1
        with _standalone(comparator, problem, seed=7):
            assert comparator.sort_population(pop).tolist() == sorted(first)

    def test_user_rule_with_random_numbers_runs_in_result(self) -> None:
        class RandomShuffle(ConstraintRule):
            def __init__(self, seed=None):
                self.seed = seed

            def apply(self, population):
                n = len(population)
                f = np.asarray(population.get_array("f"), dtype=float)
                order = self.rng.permutation(n)
                tier = np.empty(n, dtype=float)
                tier[order] = np.arange(n, dtype=float)
                return tier, f

        problem = Problem(
            func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-2.0, -2.0],
            ub=[2.0, 2.0],
        )
        comparator = SingleObjectiveComparator(constraint_rule=RandomShuffle(seed=4))
        optimizer = Optimizer(
            problem,
            strategy=DirectStrategy(),
            comparator=comparator,
            initializer=LHSInitializer(8, 4, 3),
            termination=max_gen(2),
        )
        runtime = optimizer.create_runtime(seed=7)
        try:
            runtime.run()
            result = runtime.result()
        finally:
            runtime.close()
        assert result.best(result.ctx.comparator)[1].shape == (1,)
        assert result.front(result.ctx.comparator)[1].shape[1] == 1

    def test_rank_objectives_missing_column_lists_available_columns(self) -> None:
        class ReadsG(SingleObjectiveComparator):
            def order(self, group):
                return np.argsort(group.get_array("g")[:, 0], kind="stable")

        comp = ReadsG(constraint_rule=StochasticRanking(seed=0))
        with pytest.raises(ValidationError, match=r"f.*cv|available"):
            comp.sort_population(_population([0.0, 1.0], [1.0, 0.0]))

    def test_rule_direction_does_not_swallow_problem_errors(self) -> None:
        from saealib.exceptions import ConfigurationError

        pop = _population([0.0, 1.0], [1.0, 0.0])
        with pytest.raises(ConfigurationError):
            Penalty().apply(pop)

    def test_spea2_prepare_uses_penalized_values_and_keeps_ranking_valid(self) -> None:
        attrs = [
            PopulationAttribute("f", np.float64, (2,)),
            PopulationAttribute("g", np.float64, (0,)),
            PopulationAttribute("cv", np.float64, (), default=0.0),
            PopulationAttribute("spea2_fitness", np.float64, (), default=np.nan),
        ]
        pop = Population(attrs, 4)
        f = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        pop._extend_internal(
            {
                "f": f,
                "g": np.zeros((3, 0)),
                "cv": np.array([1.0, 0.0, 0.0]),
                "spea2_fitness": np.full(3, np.nan),
            },
            preserve_ids=True,
        )
        comp = SPEA2Comparator(constraint_rule=Penalty(10.0))
        order = comp.rank_population(pop)
        assert order.tolist() == [1, 2, 0]
        assert comp.compare_population(pop, order[0], order[-1]) == -1

    def test_stochastic_ranking_docstring_mentions_quadratic_time(self) -> None:
        assert "square" in (StochasticRanking.__doc__ or "")


class TestPSOAndPairwiseBatchedRules:
    def test_random_order_sort_and_compare_agree_across_tiers(self) -> None:
        calls: list[int] = []

        class RandomOrder(Comparator):
            def __init__(self, *, constraint_rule=None):
                super().__init__(np.empty(0), 1e-6, constraint_rule=constraint_rule)
                self.generator = np.random.default_rng(12)

            def order(self, group):
                calls.append(len(group))
                return self.generator.permutation(len(group))

        comp = RandomOrder()
        pop = _population(
            [float(i) for i in range(6)],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        )
        order = comp.sort_population(pop).tolist()
        assert calls == [5]
        for i, row_a in enumerate(order):
            for row_b in order[i + 1 :]:
                assert comp.compare_population(pop, row_a, row_b) == -1
                assert comp.compare_population(pop, row_b, row_a) == 1
        assert calls == [5]

    def test_pso_applies_rule_once_per_set_and_keeps_pbest_g(self) -> None:
        from saealib import PSO

        sizes: list[int] = []
        mismatches: list[float] = []

        class SpyRule(ConstraintRule):
            def apply(self, population):
                g = np.asarray(population.get_array("g"), dtype=float)
                cv = np.asarray(population.get_array("cv"), dtype=float)
                sizes.append(len(population))
                if len(population) and g.shape[1]:
                    mismatches.append(
                        float(np.max(np.abs(np.maximum(g[:, 0], 0.0) - cv)))
                    )
                return np.zeros(len(population)), population.get_array("f")

        rule = SpyRule()
        problem = Problem(
            func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-2.0, -2.0],
            ub=[2.0, 2.0],
            constraints=[InequalityConstraint(lambda x: 1.0 - float(np.sum(x)))],
        )
        optimizer = Optimizer(
            problem,
            strategy=DirectStrategy(algorithm=PSO()),
            comparator=SingleObjectiveComparator(constraint_rule=rule),
            initializer=LHSInitializer(8, 4, 3),
            termination=max_gen(2),
        )
        runtime = optimizer.create_runtime(seed=3)
        try:
            state = runtime.run()
            pop = state.population
            pbest_g = np.asarray(pop.get_array("pbest_g"), dtype=float)
            pbest_cv = np.asarray(pop.get_array("pbest_cv"), dtype=float)
        finally:
            runtime.close()
        assert set(sizes) <= {len(pop), 2 * len(pop)}
        assert 2 not in sizes
        assert all(value <= 1e-12 for value in mismatches)
        np.testing.assert_allclose(np.maximum(pbest_g[:, 0], 0.0), pbest_cv)

    def test_pairwise_and_reference_training_apply_rule_once(self) -> None:
        pairwise_sizes: list[int] = []

        class PairwiseCountingRule(ConstraintRule):
            def apply(self, population):
                pairwise_sizes.append(len(population))
                return FeasibilityFirst().apply(population)

        arc = Archive(
            [
                PopulationAttribute("x", np.float64, (2,)),
                PopulationAttribute("f", np.float64, (1,)),
                PopulationAttribute("g", np.float64, (0,)),
                PopulationAttribute("cv", np.float64, ()),
            ],
            8,
        )
        rows = [
            (np.array([0.0, 0.0]), 0.0, 1.0),
            (np.array([1.0, 0.0]), 2.0, 0.0),
            (np.array([2.0, 0.0]), 1.0, 0.0),
            (np.array([3.0, 0.0]), 3.0, 0.0),
        ]
        for x, f, cv in rows:
            arc.add(x=x, f=np.array([f]), g=np.zeros(0), cv=cv)
        problem = _problem()

        pairwise = PairwiseComparisonSet(source="archive")
        with _standalone(
            pairwise,
            problem,
            seed=0,
        ):
            pairwise_data = pairwise.build(
                arc,
                None,
                comparator=SingleObjectiveComparator(
                    constraint_rule=PairwiseCountingRule()
                ),
            )
        assert pairwise_sizes == [4]
        pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
        expected = []
        for (i, j), first in zip(pairs, pairwise_data.train_x[:, 0], strict=True):
            i, j = (i, j) if first == i else (j, i)
            pair = _population([rows[i][1], rows[j][1]], [rows[i][2], rows[j][2]])
            expected.append(
                1.0
                if SingleObjectiveComparator().compare_population(pair, 0, 1) <= 0
                else 0.0
            )
        assert pairwise_data.train_y.tolist() == expected

        reference_sizes: list[int] = []

        class ReferenceCountingRule(ConstraintRule):
            def apply(self, population):
                reference_sizes.append(len(population))
                return FeasibilityFirst().apply(population)

        reference = ReferencePointComparisonSet(ref_source="archive_best")
        with _standalone(reference, problem, seed=0):
            reference_data = reference.build(
                arc,
                None,
                comparator=SingleObjectiveComparator(
                    constraint_rule=ReferenceCountingRule()
                ),
            )
        assert reference_sizes == [4]
        assert reference_data.train_y.shape == (4,)

    def test_spea2_sort_population_does_not_write_required_column(self) -> None:
        attrs = [
            PopulationAttribute("f", np.float64, (2,)),
            PopulationAttribute("g", np.float64, (0,)),
            PopulationAttribute("cv", np.float64, (), default=0.0),
            PopulationAttribute("spea2_fitness", np.float64, (), default=np.nan),
        ]
        pop = Population(attrs, 2)
        pop._extend_internal(
            {
                "f": np.array([[0.0, 1.0], [1.0, 0.0]]),
                "g": np.zeros((2, 0)),
                "cv": np.zeros(2),
                "spea2_fitness": np.full(2, np.nan),
            },
            preserve_ids=True,
        )
        SPEA2Comparator().sort_population(pop)
        assert np.isnan(pop.get_array("spea2_fitness")).all()
        SPEA2Comparator().prepare_population(pop)
        assert np.isfinite(pop.get_array("spea2_fitness")).all()


def test_rule_keys_distinguish_same_named_classes_and_child_parameters() -> None:
    class Child:
        def __init__(self, k: float) -> None:
            self.k = k

    child = Child(1.0)

    class Scaled(ConstraintRule):
        def __init__(self, child) -> None:
            self.child = child

        def apply(self, population):
            f = np.asarray(population.get_array("f"), dtype=float)
            return np.zeros(len(f)), f * self.child.k

    def make_rule(sign: float) -> ConstraintRule:
        class SameName(ConstraintRule):
            def apply(self, population):
                f = np.asarray(population.get_array("f"), dtype=float)
                return np.zeros(len(f)), f * sign

        return SameName()

    pop = _population([1.0, 2.0, 3.0], [0.0, 0.0, 0.0])
    assert SingleObjectiveComparator(constraint_rule=make_rule(1.0)).sort_population(
        pop
    ).tolist() == [0, 1, 2]
    assert SingleObjectiveComparator(constraint_rule=make_rule(-1.0)).sort_population(
        pop
    ).tolist() == [2, 1, 0]
    scaled = SingleObjectiveComparator(constraint_rule=Scaled(child))
    assert scaled.sort_population(pop).tolist() == [0, 1, 2]
    child.k = -1.0
    assert scaled.sort_population(pop).tolist() == [2, 1, 0]


def test_pf_parameter_write_validates_before_publication() -> None:
    from saealib.exceptions import ReplacementRejectedError

    problem = _problem()
    root = Optimizer(
        problem,
        comparator=SingleObjectiveComparator(constraint_rule=StochasticRanking(pf=0.5)),
        termination=max_gen(2),
    )
    with root.create_runtime(seed=1, on_rejection="stop") as runtime:
        runtime.step()
        runtime.request(SetParameter("comparator.constraint_rule", "pf", 2.0))
        with pytest.raises(ReplacementRejectedError, match="pf"):
            runtime.step()
        assert runtime.optimizer.comparator.constraint_rule.pf == pytest.approx(0.5)


def test_penalty_does_not_depend_on_the_weights() -> None:
    pop = _population([[1.0, 1.0], [1.5, 1.5]], [1.0, 0.0])
    for weights in ([1.0, 1.0], [0.5, 0.5], [0.1, 0.1]):
        comparator = WeightedSumComparator(
            np.asarray(weights), constraint_rule=Penalty(1.0)
        )
        assert comparator.sort_population(pop).tolist() == [1, 0]


def test_direct_rule_without_a_run_refuses_constraint_access() -> None:
    from saealib.exceptions import ConfigurationError

    class ReadsConstraints(ConstraintRule):
        def apply(self, population):
            thresholds = [c.threshold for c in self.problem.constraints]
            return np.zeros(len(population)), population.get_array("f") + sum(
                thresholds
            )

    pop = _population([1.0, 2.0], [0.0, 1.0])
    with pytest.raises(ConfigurationError, match="not bound to a run"):
        SingleObjectiveComparator(constraint_rule=ReadsConstraints()).sort_population(
            pop
        )
    assert SingleObjectiveComparator().sort_population(pop).tolist() == [0, 1]


def test_sort_result_is_read_only_and_independent_of_another_comparator() -> None:
    pop = _population([1.0, 2.0, 3.0], [0.0, 0.0, 0.0])
    first = SingleObjectiveComparator()
    order = first.sort_population(pop)
    with pytest.raises(ValueError, match="read-only"):
        order[0] = 2
    second = SingleObjectiveComparator()
    assert first.sort_population(pop, direction=[1.0]).tolist() == [2, 1, 0]
    assert second.sort_population(pop).tolist() == [0, 1, 2]


def test_pairwise_labels_compare_same_tier_rows_as_a_pair() -> None:
    from saealib.population import Archive

    arc = Archive(
        [
            PopulationAttribute("x", np.float64, (1,)),
            PopulationAttribute("f", np.float64, (2,)),
            PopulationAttribute("g", np.float64, (0,)),
            PopulationAttribute("cv", np.float64, ()),
        ],
        4,
    )
    for index, f in enumerate(([0.0, 1.0], [0.5, 0.5], [1.0, 0.0])):
        arc.add(x=np.array([float(index)]), f=np.asarray(f), g=np.zeros(0), cv=0.0)
    problem = Problem(
        func=lambda x: np.asarray([x[0], x[0]]),
        dim=1,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[0.0],
        ub=[1.0],
    )
    comparator = NSGA2Comparator()
    training_set = PairwiseComparisonSet(source="archive")
    with _standalone(training_set, problem, seed=0):
        data = training_set.build(arc, None, comparator=comparator)
    # Every pair is non-dominated in its own two-row group, so every pair ties
    # even though crowding in the three-row set would order them.
    assert data.train_y.tolist() == [1.0, 1.0, 1.0]


def test_reference_row_comes_from_ref_source_best() -> None:
    from saealib.population import Archive

    attrs = [
        PopulationAttribute("x", np.float64, (1,)),
        PopulationAttribute("f", np.float64, (2,)),
        PopulationAttribute("g", np.float64, (0,)),
        PopulationAttribute("cv", np.float64, ()),
    ]
    archive = Archive(attrs, 4)
    population = Population(attrs, 3)
    archive.add(x=np.zeros(1), f=np.array([0.1, 0.5]), g=np.zeros(0), cv=0.0)
    archive.add(x=np.ones(1), f=np.array([0.35, 0.35]), g=np.zeros(0), cv=0.0)
    population._extend_internal(
        {
            "x": np.array([[2.0], [3.0]]),
            "f": np.array([[0.5, 0.5], [0.3, 0.3]]),
            "g": np.zeros((2, 0)),
            "cv": np.zeros(2),
        },
        preserve_ids=True,
    )
    problem = Problem(
        func=lambda x: np.asarray([x[0], x[0]]),
        dim=1,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[0.0],
        ub=[1.0],
    )
    training_set = ReferencePointComparisonSet(ref_source="population_best")
    with _standalone(training_set, problem, seed=0):
        data = training_set.build(
            archive,
            population,
            comparator=NSGA2Comparator(),
        )
    assert data.train_y.tolist() == [1.0, 0.0]


def _labels_by_pair_loop(comparator, population, pairs):
    return comparator._pairwise_same_tier_loop(
        population, *comparator._pairwise_setup(population, pairs)
    )


@pytest.mark.parametrize("n_obj", [2, 3, 4])
def test_vectorized_pairwise_labels_match_the_pair_loop(n_obj: int) -> None:
    from saealib.comparators import (
        EpsilonDominanceComparator,
        HypervolumeComparator,
        RNSGA2Comparator,
        SPEA2Comparator,
    )

    rng = np.random.default_rng(5)
    n = 16
    f = rng.random((n, n_obj))
    cv = np.where(rng.random(n) < 0.3, rng.random(n), 0.0)
    population = _population(f, cv, n_obj=n_obj)
    pairs = np.array([(i, j) for i in range(n) for j in range(i + 1, n)])
    comparators = [
        WeightedSumComparator(),
        ParetoComparator(),
        NSGA2Comparator(),
        SPEA2Comparator(),
        HypervolumeComparator(),
        EpsilonDominanceComparator(0.2),
        NSGA3Comparator(
            np.vstack([np.eye(n_obj), np.full(n_obj, 1.0 / n_obj)]),
            seed=1,
        ),
        RNSGA2Comparator(
            np.eye(n_obj),
        ),
    ]
    for comparator in comparators:
        assert np.array_equal(
            comparator._pairwise_labels(population, pairs),
            _labels_by_pair_loop(comparator, population, pairs),
        ), type(comparator).__name__
    single = _population(rng.random((n, 1)), cv, n_obj=1)
    comparator = SingleObjectiveComparator()
    assert np.array_equal(
        comparator._pairwise_labels(single, pairs),
        _labels_by_pair_loop(comparator, single, pairs),
    )


def test_epsilon_dominance_refuses_extra_columns() -> None:
    from saealib.comparators import EpsilonDominanceComparator

    comparator = EpsilonDominanceComparator(0.1, constraint_rule=_ViolationColumn())
    pop = _population([1.0, 2.0], [0.0, 1.0])
    with pytest.raises(ValidationError, match="EpsilonDominanceComparator"):
        comparator.sort_population(pop)


def test_pairwise_fast_path_requires_builtin_public_methods(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class CustomOrder(SingleObjectiveComparator):
        def order(self, group):
            return super().order(group)

    class CustomCompare(ParetoComparator):
        def compare(self, group, idx_a, idx_b):
            return super().compare(group, idx_a, idx_b)

    class CustomPopulation(ParetoComparator):
        def compare_population(self, population, idx_a, idx_b):  # ty: ignore[incompatible-method-override]
            return super().compare_population(population, idx_a, idx_b)

    pairs = np.array([[0, 1], [1, 2], [0, 2]])
    cases = [
        (SingleObjectiveComparator(), _population([1.0, 2.0, 3.0], [0, 0, 0])),
        (CustomOrder(), _population([1.0, 2.0, 3.0], [0, 0, 0])),
        (
            CustomCompare(),
            _population([[1.0, 1.0], [2.0, 2.0], [0.0, 3.0]], [0, 0, 0]),
        ),
        (
            CustomPopulation(),
            _population([[1.0, 1.0], [2.0, 2.0], [0.0, 3.0]], [0, 0, 0]),
        ),
    ]
    for comparator, population in cases:
        calls: list[int] = []
        original = comparator._pairwise_same_tier_loop

        def counted(population, ranking, array, same, outcomes, original=original):
            calls.append(int(same.sum()))
            return original(population, ranking, array, same, outcomes)

        monkeypatch.setattr(comparator, "_pairwise_same_tier_loop", counted)
        comparator._pairwise_labels(population, pairs)
        assert calls == [0 if type(comparator) is SingleObjectiveComparator else 3]


def test_pairwise_fast_path_falls_back_when_values_are_not_finite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    comparator = SingleObjectiveComparator()
    calls: list[int] = []
    original = comparator._pairwise_same_tier_loop

    def counted(population, ranking, array, same, outcomes):
        calls.append(int(same.sum()))
        return original(population, ranking, array, same, outcomes)

    monkeypatch.setattr(comparator, "_pairwise_same_tier_loop", counted)
    pairs = np.array([[0, 1], [1, 2], [0, 2]])
    finite = _population([1.0, 2.0, 3.0], [0.0, 0.0, 0.0])
    non_finite = _population([1.0, np.inf, 3.0], [0.0, 0.0, 0.0])
    comparator._pairwise_labels(finite, pairs)
    assert calls == [0]
    result = comparator._pairwise_labels(non_finite, pairs)
    assert calls == [0, 3]
    assert np.array_equal(result, _labels_by_pair_loop(comparator, non_finite, pairs))


@pytest.mark.parametrize("extra", [[], [[np.inf, np.inf], [np.inf, 5.0]]])
def test_spea2_sorts_infinite_values_by_dominance(extra) -> None:
    comparator = SPEA2Comparator()
    values = [[2.0, 2.0], [3.0, 3.0], [-np.inf, 0.0], *extra]
    pop = _population(values, [0.0] * len(values))
    order = comparator.sort_population(pop).tolist()
    assert order[:3] == [2, 0, 1]
    assert sorted(order) == list(range(len(values)))


def test_spea2_compare_agrees_with_dominance_for_infinite_values() -> None:
    comparator = SPEA2Comparator()
    pop = _population([[1.0, 1.0], [np.inf, 2.0], [3.0, -np.inf]], [0, 0, 0])
    pairs = np.array([[0, 1], [0, 2], [1, 2]])
    labels = comparator._pairwise_labels(pop, pairs)
    assert labels.tolist() == [-1, 0, 1]
    np.testing.assert_array_equal(labels, _labels_by_pair_loop(comparator, pop, pairs))
    group = comparator._make_group(
        pop,
        np.array([0, 1], dtype=np.intp),
        np.asarray(pop.get_array("f")[:2], dtype=float),
        True,
    )
    assert comparator.compare(group, 0, 1) == int(labels[0])


class _Fixed(ConstraintRule):
    """Return the given pair whatever the population is."""

    def __init__(self, tier: Any, values: Any) -> None:
        self.tier = tier
        self.values = values

    def apply(self, population):
        del population
        return self.tier, self.values


@pytest.mark.parametrize(
    ("tier", "values", "message"),
    [
        (["a", "b"], [[1.0], [2.0]], "non-numeric tier"),
        ([0, np.nan], [[1.0], [2.0]], "NaN tier"),
        ([0, 0], [["a"], ["b"]], "non-numeric values"),
        ([0, 0], [1.0, 2.0], r"values of shape \(2,\)"),
    ],
)
def test_malformed_rule_results_name_the_rule(tier, values, message) -> None:
    comparator = SingleObjectiveComparator(constraint_rule=_Fixed(tier, values))
    with pytest.raises(ValidationError, match=rf"_Fixed\.apply\(\).*{message}"):
        comparator.sort_population(_population([1.0, 2.0], [0.0, 0.0]))


@pytest.mark.parametrize("order", [[0, 0], [0], [0.0, 1.0]])
def test_an_order_that_is_not_a_permutation_names_the_comparator(order) -> None:
    class BadOrder(Comparator):
        def __init__(self) -> None:
            super().__init__(np.empty(0), 1e-6)

        def order(self, group):
            del group
            return np.asarray(order)

    comparator = BadOrder()
    with pytest.raises(ValidationError, match=r"BadOrder\.order\(\).*permutation"):
        comparator.sort_population(_population([1.0, 2.0], [0.0, 0.0]))


def test_order_only_comparator_compares_a_group_by_its_order() -> None:
    class Descending(Comparator):
        def __init__(self) -> None:
            super().__init__(np.empty(0), 1e-6)

        def order(self, group):
            return np.argsort(-group.get_array("f")[:, 0], kind="stable")

    comparator = Descending()
    group = _population([1.0, 3.0], [0.0, 0.0])
    assert comparator.compare(group, 0, 1) == 1
    assert comparator.compare(group, 1, 0) == -1


def test_problem_free_standalone_rules_match_direct_calls_and_restore_binding() -> None:
    single_f = np.array([[1.0], [2.0], [3.0], [0.5]])
    single_cv = np.array([0.0, 2.0, 0.5, 0.0])
    direct = SingleObjectiveComparator(constraint_rule=Penalty(2.0)).sort_population(
        _population(single_f, single_cv)
    )
    comparator = SingleObjectiveComparator(constraint_rule=Penalty(2.0))
    with standalone(comparator):
        inside = comparator.sort_population(_population(single_f, single_cv))
    np.testing.assert_array_equal(inside, direct)

    def two_objective_factories():
        return [
            lambda: WeightedSumComparator(
                np.array([0.4, 0.6]), constraint_rule=Penalty(2.0)
            ),
            lambda: ParetoComparator(constraint_rule=Penalty(2.0)),
            lambda: NSGA2Comparator(constraint_rule=Penalty(2.0)),
            lambda: SPEA2Comparator(constraint_rule=Penalty(2.0)),
            lambda: HypervolumeComparator(constraint_rule=Penalty(2.0)),
            lambda: EpsilonDominanceComparator(0.3, constraint_rule=Penalty(2.0)),
            lambda: NSGA3Comparator(
                _REFERENCE_POINTS, constraint_rule=Penalty(2.0), seed=0
            ),
            lambda: RNSGA2Comparator(
                np.array([[0.2, 0.4], [0.8, 0.6]]), constraint_rule=Penalty(2.0)
            ),
            lambda: DecompositionComparator(
                TchebycheffDecomposition(),
                np.array([0.5, 0.5]),
                constraint_rule=Penalty(2.0),
            ),
        ]

    for factory in two_objective_factories():
        f = np.array([[1.0, 3.0], [2.0, 1.0], [3.0, 2.0], [0.5, 4.0]])
        cv = np.array([0.0, 2.0, 0.5, 0.0])
        direct = factory().sort_population(_population(f, cv))
        comparator = factory()
        with standalone(comparator):
            inside = comparator.sort_population(_population(f, cv))
        np.testing.assert_array_equal(inside, direct)

    class ReadsNobj(ConstraintRule):
        def apply(self, population):
            f = np.asarray(population.get_array("f"), dtype=float)
            n_obj = int(self.problem.n_obj)
            return np.zeros(len(f)), f * n_obj

    f = np.array([[1.0, 3.0], [2.0, 1.0], [3.0, 2.0], [0.5, 4.0]])
    cv = np.array([0.0, 2.0, 0.5, 0.0])
    direct = ParetoComparator(constraint_rule=ReadsNobj()).sort_population(
        _population(f, cv)
    )
    comparator = ParetoComparator(constraint_rule=ReadsNobj())
    with standalone(comparator):
        inside = comparator.sort_population(_population(f, cv))
    np.testing.assert_array_equal(inside, direct)

    class Raising(ConstraintRule):
        def apply(self, population):
            raise RuntimeError("rule failed")

    comparator = ParetoComparator(constraint_rule=Raising())
    rule = comparator.constraint_rule
    block_rng = np.random.default_rng(9)
    with standalone(comparator, rng=block_rng):
        with pytest.raises(RuntimeError, match="rule failed"):
            comparator.sort_population(_population(f, cv))
        assert rule.rng is block_rng
        with pytest.raises(ConfigurationError) as refused:
            rule.problem
        assert refused.value.code == "component_unbound"


def test_rank_objectives_needs_a_comparator_applying_the_rule() -> None:
    from saealib.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError, match="while a comparator applies"):
        FeasibilityFirst().rank_objectives(np.zeros((2, 1)))


def test_changing_a_nested_value_of_a_rule_reorders_the_same_population() -> None:
    class Factor(Component):
        def __init__(self, k: float) -> None:
            self.k = k
            self.owner: Any = self

    class Holder(ConstraintRule):
        def __init__(self) -> None:
            self.factor = Factor(1.0)
            self.flipped = {"no"}
            self.scale = np.float32(1.0)

        def apply(self, population):
            f = np.asarray(population.get_array("f"), dtype=float)
            sign = -1.0 if "yes" in self.flipped else 1.0
            return np.zeros(len(f)), f * self.factor.k * self.scale * sign

    rule = Holder()
    comparator = SingleObjectiveComparator(constraint_rule=rule)
    pop = _population([1.0, 2.0, 3.0], [0.0, 0.0, 0.0])
    assert comparator.sort_population(pop).tolist() == [0, 1, 2]
    rule.factor.k = -1.0
    assert comparator.sort_population(pop).tolist() == [2, 1, 0]
    rule.flipped.add("yes")
    assert comparator.sort_population(pop).tolist() == [0, 1, 2]
    rule.scale = np.float32(-1.0)
    assert comparator.sort_population(pop).tolist() == [2, 1, 0]


_REFERENCE_POINTS = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])


@pytest.mark.parametrize(
    "rule",
    [
        lambda: FeasibilityFirst(),
        lambda: FeasibilityFirst(eps_cv=0.5),
        lambda: FeasibilityFirst(eps_cv=np.inf),
        lambda: Penalty(),
        lambda: Penalty(weight=0.0),
        lambda: StochasticRanking(seed=0),
    ],
    ids=["feasibility", "eps", "eps_inf", "penalty", "no_penalty", "stochastic"],
)
@pytest.mark.parametrize(
    ("n_obj", "comparator"),
    [
        (1, SingleObjectiveComparator),
        (1, SPEA2Comparator),
        (2, WeightedSumComparator),
        (2, ParetoComparator),
        (2, NSGA2Comparator),
        (2, SPEA2Comparator),
        (2, HypervolumeComparator),
        (2, partial(EpsilonDominanceComparator, eps=0.1)),
        (2, partial(NSGA3Comparator, _REFERENCE_POINTS, seed=0)),
        (2, partial(RNSGA2Comparator, _REFERENCE_POINTS)),
        (
            2,
            partial(
                DecompositionComparator,
                TchebycheffDecomposition(),
                np.array([0.5, 0.5]),
            ),
        ),
    ],
)
def test_rows_without_value_rank_last_and_leave_the_other_rows_in_order(
    n_obj: int, comparator: Any, rule: Any
) -> None:
    rng = np.random.default_rng(3)
    f = rng.normal(size=(14, n_obj))
    cv = np.where(rng.random(14) < 0.5, rng.random(14) * 2.0, 0.0)
    missing = np.zeros(14, dtype=bool)
    missing[[0, 4, 9, 13]] = True
    f[missing], cv[missing] = np.nan, np.inf
    direction = -np.ones(n_obj)
    valued = np.flatnonzero(~missing)

    ranked = comparator(constraint_rule=rule())
    population = _rows(f, cv)
    order = ranked.sort_population(population, direction=direction)
    alone = comparator(constraint_rule=rule()).sort_population(
        _rows(f[valued], cv[valued]), direction=direction
    )
    assert order[: len(valued)].tolist() == valued[alone].tolist()
    for row in valued:
        assert ranked.compare_population(population, row, 0, direction=direction) == -1


def test_a_row_without_value_ranks_behind_an_infinite_violation() -> None:
    f = np.array([[np.nan], [5.0], [1.0], [2.0]])
    population = _rows(f, np.array([np.inf, np.inf, 0.5, 0.0]))
    comparator = SPEA2Comparator()
    assert comparator.sort_population(population).tolist() == [3, 2, 1, 0]
    assert comparator.compare_population(population, 1, 0) == -1


def _rows(f: np.ndarray, cv: np.ndarray) -> Population:
    attrs = [
        PopulationAttribute("f", np.float64, (f.shape[1],)),
        PopulationAttribute("cv", np.float64, ()),
    ]
    population = Population(attrs, len(f))
    population.extend({"f": f, "cv": cv})
    return population
