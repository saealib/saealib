"""Built-in constraint rules, extra value columns, and rule caches."""

from __future__ import annotations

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
    HypervolumeComparator,
    NSGA3Comparator,
    ParetoComparator,
    RNSGA2Comparator,
    SPEA2Comparator,
)
from saealib.decomposition import DecompositionComparator, TchebycheffDecomposition
from saealib.exceptions import ValidationError
from saealib.execution._component_streams import _standalone
from saealib.population import Archive
from saealib.registry import build, to_spec
from saealib.surrogate.training_set import PairwiseComparisonSet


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
        comp = SingleObjectiveComparator(direction=-1.0, constraint_rule=Penalty(10.0))
        pop = _population([1.0, 2.0], [5.0, 0.0])
        assert comp.sort_population(pop).tolist() == [1, 0]
        assert comp.compare_population(pop, 0, 1) == 1
        assert comp.compare_population(pop, 0, 0) == 0

    def test_maximization_penalizes_infeasible_rows(self) -> None:
        comp = SingleObjectiveComparator(direction=1.0, constraint_rule=Penalty(10.0))
        pop = _population([5.0, 2.0], [1.0, 0.0])
        # Maximize 5 - 10 = -5 versus 2; the feasible row wins.
        assert comp.sort_population(pop).tolist() == [1, 0]

    def test_weight_change_reorders_an_unchanged_population(self) -> None:
        rule = Penalty(1.0)
        comp = SingleObjectiveComparator(direction=-1.0, constraint_rule=rule)
        pop = _population([0.0, 4.0], [1.0, 0.5])
        assert comp.sort_population(pop).tolist() == [0, 1]
        rule.set_params(weight=10.0)
        assert comp.sort_population(pop).tolist() == [1, 0]

    def test_values_are_compared_in_the_problem_direction(self) -> None:
        rule = Penalty(4.0)
        comp = SingleObjectiveComparator(direction=1.0, constraint_rule=rule)
        pop = _population([3.0, 0.0], [1.0, 0.0])
        # Values are 3 - 4 = -1 for row 0 and 0 for row 1 under maximize.
        assert comp.sort_population(pop).tolist() == [1, 0]


class TestStochasticRanking:
    def test_pf_one_orders_by_objective_only(self) -> None:
        problem = _problem()
        comp = SingleObjectiveComparator(
            direction=-1.0, constraint_rule=StochasticRanking(pf=1.0)
        )
        pop = _population([0.0, 1.0, 2.0], [10.0, 10.0, 0.0])
        with _standalone(comp, problem, seed=0):
            assert comp.sort_population(pop).tolist() == [0, 1, 2]
            assert comp.compare_population(pop, 0, 2) == -1
            assert comp.compare_population(pop, 2, 2) == 0

    def test_pf_zero_orders_by_violation_for_infeasible_pairs(self) -> None:
        problem = _problem()
        comp = SingleObjectiveComparator(
            direction=-1.0, constraint_rule=StochasticRanking(pf=0.0)
        )
        pop = _population([0.0, 1.0, 2.0], [10.0, 5.0, 0.0])
        with _standalone(comp, problem, seed=0):
            assert comp.sort_population(pop).tolist() == [2, 1, 0]

    def test_multiobjective_uses_rank_objectives(self) -> None:
        problem = _problem(n_obj=2)
        f = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [2.0, 2.0]])
        cv = np.zeros(4)
        nsga = NSGA2Comparator(direction=problem.direction)
        stoch = NSGA2Comparator(
            direction=problem.direction,
            constraint_rule=StochasticRanking(pf=1.0),
        )
        expected = nsga.sort_population(_population(f, cv, n_obj=2)).tolist()
        with _standalone(stoch, problem, seed=0):
            order = stoch.sort_population(_population(f, cv, n_obj=2)).tolist()
        assert order == expected

    def test_maximization_uses_problem_direction(self) -> None:
        problem = _problem(direction=1.0)
        comp = SingleObjectiveComparator(
            direction=1.0, constraint_rule=StochasticRanking(pf=1.0)
        )
        pop = _population([1.0, 3.0, 2.0], [0.0, 0.0, 0.0])
        with _standalone(comp, problem, seed=0):
            assert comp.sort_population(pop).tolist() == [1, 2, 0]

    def test_fixed_seed_reproduces_and_reuses_the_ranked_result(self) -> None:
        problem = _problem()
        f = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        cv = np.array([3.0, 0.0, 2.0, 0.0, 1.0, 0.0])

        def order(seed: int) -> list[int]:
            comp = SingleObjectiveComparator(
                direction=-1.0, constraint_rule=StochasticRanking(pf=0.45)
            )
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
        comp = SingleObjectiveComparator(direction=-1.0, constraint_rule=rule)
        pop = _population([0.0, 1.0], [10.0, 0.0])
        with _standalone(comp, problem, seed=0):
            assert comp.sort_population(pop).tolist() == [1, 0]
            rule.set_params(pf=1.0)
            assert comp.sort_population(pop).tolist() == [0, 1]

    def test_rejects_probability_outside_unit_interval(self) -> None:
        with pytest.raises(Exception):
            StochasticRanking(pf=1.5)


class TestExtraValueColumns:
    def test_extra_violation_column_ranks_with_pareto_comparison(self) -> None:
        comp = NSGA2Comparator(
            direction=np.array([-1.0]), constraint_rule=_ViolationColumn()
        )
        pop = _population([0.0, 2.0, 1.0], [5.0, 0.0, 0.0])
        order = comp.sort_population(pop).tolist()
        assert order[-1] == 1
        assert set(order[:2]) == {0, 2}
        assert comp.compare_population(pop, 2, 1) == -1

    def test_extra_column_is_smaller_better_with_maximization(self) -> None:
        comp = ParetoComparator(
            direction=np.array([1.0]), constraint_rule=_ViolationColumn()
        )
        pop = _population([5.0, 5.0], [10.0, 0.0])
        assert comp.sort_population(pop).tolist() == [1, 0]
        assert comp.compare_population(pop, 1, 0) == -1
        pop2 = _population([5.0, 4.0], [0.0, 0.0])
        assert comp.sort_population(pop2).tolist() == [0, 1]

    @pytest.mark.parametrize(
        ("comparator", "name"),
        [
            (
                lambda: SingleObjectiveComparator(
                    direction=-1.0, constraint_rule=_ViolationColumn()
                ),
                "SingleObjectiveComparator",
            ),
            (
                lambda: WeightedSumComparator(
                    direction=np.array([-1.0]), constraint_rule=_ViolationColumn()
                ),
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
                lambda: HypervolumeComparator(
                    direction=np.array([-1.0]), constraint_rule=_ViolationColumn()
                ),
                "HypervolumeComparator",
            ),
            (
                lambda: NSGA3Comparator(
                    np.array([[1.0]]),
                    direction=np.array([-1.0]),
                    constraint_rule=_ViolationColumn(),
                ),
                "NSGA3Comparator",
            ),
            (
                lambda: RNSGA2Comparator(
                    np.array([[0.5]]),
                    direction=np.array([-1.0]),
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
            def __init__(self, direction=None, *, constraint_rule=None):
                super().__init__(
                    np.empty(0),
                    1e-6,
                    direction=direction,
                    constraint_rule=constraint_rule,
                )

            def order(self, group):
                values = np.asarray(group.get_array("f"), dtype=float)
                return np.argsort(values[:, 1], kind="stable")

        comp = SecondColumn(
            direction=np.array([-1.0]), constraint_rule=_ViolationColumn()
        )
        pop = _population([0.0, 1.0, 2.0], [5.0, 2.0, 0.0])
        assert comp.sort_population(pop).tolist() == [2, 1, 0]


class TestRuleIntegration:
    def test_required_attribute_computed_on_group_is_written_back(self) -> None:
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
        comp = SPEA2Comparator(direction=np.array([-1.0, -1.0]))
        comp.sort_population(pop)
        expected = comp._compute_fitness(_population(f[:3], [0.0, 0.0, 0.0], n_obj=2))
        np.testing.assert_allclose(pop.get_array("spea2_fitness")[:3], expected)
        assert np.isnan(pop.get_array("spea2_fitness")[3:]).all()

    def test_equal_rows_compare_equal_and_empty_population_sorts_empty(self) -> None:
        problem = _problem()
        comp = SingleObjectiveComparator(direction=-1.0, constraint_rule=Penalty(1.0))
        pop = _population([1.0, 1.0], [0.5, 0.5])
        assert comp.compare_population(pop, 0, 1) == 0
        for comparator in (
            SingleObjectiveComparator(direction=-1.0),
            NSGA2Comparator(direction=np.array([-1.0])),
            SingleObjectiveComparator(direction=-1.0, constraint_rule=Penalty(1.0)),
        ):
            empty = _population([], [])
            assert comparator.sort_population(empty).tolist() == []
        stoch = SingleObjectiveComparator(
            direction=-1.0, constraint_rule=StochasticRanking()
        )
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
            comparator=SingleObjectiveComparator(
                direction=-1.0, constraint_rule=Penalty(1.0)
            ),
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
            direction=-1.0,
            constraint_rule=Penalty(10.0),
        )
        training_set = PairwiseComparisonSet(source="archive")
        with _standalone(training_set, problem, seed=0):
            data = training_set.build(arc, None, comparator=comparator)
        # Row 0 is penalized above row 1 and row 2; row 1 beats row 2.
        assert data.train_y.tolist() == [0.0, 0.0, 1.0]


class TestOrderOnlyComparator:
    def test_order_only_comparator_works_with_every_rule(self) -> None:
        class FirstObjective(Comparator):
            def __init__(self, direction=None, *, constraint_rule=None):
                super().__init__(
                    np.empty(0),
                    1e-6,
                    direction=direction,
                    constraint_rule=constraint_rule,
                )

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
            comparator = FirstObjective(
                direction=np.array([-1.0]), constraint_rule=rule
            )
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
            direction=np.array([-1.0, -1.0]),
            constraint_rule=Penalty(7.0),
        )
        rebuilt = build(to_spec(comparator))
        assert isinstance(rebuilt, NSGA2Comparator)
        assert isinstance(rebuilt.constraint_rule, Penalty)
        assert rebuilt.constraint_rule.weight == pytest.approx(7.0)
        assert rebuilt.direction.tolist() == [-1.0, -1.0]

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
                SingleObjectiveComparator(
                    direction=-1.0, constraint_rule=rule
                ).sort_population(pop)


class TestFeasibilityFirstRule:
    def test_rule_result_cache_is_invalidated_by_parameter(self) -> None:
        rule = FeasibilityFirst(eps_cv=0.0)
        comp = SingleObjectiveComparator(direction=-1.0, constraint_rule=rule)
        pop = _population([1.0, 2.0], [0.4, 0.0])
        assert comp.sort_population(pop).tolist() == [1, 0]
        rule.set_params(eps_cv=0.5)
        assert comp.sort_population(pop).tolist() == [0, 1]
