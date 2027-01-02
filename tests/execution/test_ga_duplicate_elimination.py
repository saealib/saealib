"""Duplicate elimination inside GA candidate generation."""

from __future__ import annotations

from typing import Any

import numpy as np
from _support.problems import sphere_problem_bounded_by_five

from saealib import (
    Optimizer,
    Problem,
    max_gen,
    standalone,
)
from saealib.algorithm import (
    GA,
    DuplicateElimination,
)
from saealib.comparator import SingleObjective
from saealib.crossover import BLXAlpha
from saealib.evaluation_planner import EvaluateAll
from saealib.initializer import Initializer
from saealib.mutation import Mutation, Polynomial
from saealib.parent_selection import Tournament
from saealib.population import Population, PopulationAttribute
from saealib.repair import Repair
from saealib.strategy import Direct
from saealib.survivor_selection import Truncation
from saealib.variables import CategoricalVariable, IntegerVariable


def _problem(objective: Any = None) -> Problem:
    return Problem(
        objective
        if objective is not None
        else lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    )


def _batch_mutation(
    calls: list[int], first: float, later: float, *, first_calls: int = 1
) -> Mutation:
    class BatchMutation(Mutation):
        def __init__(self) -> None:
            self.prob = 1.0
            self.prob_var = 1.0

        def mutate_batch(self, candidates_batch, mutate_range, rng=None):
            del mutate_range, rng
            calls.append(1)
            value = first if len(calls) <= first_calls else later
            return np.full((len(candidates_batch), 2), value)

    return BatchMutation()


def test_ga_ask_uses_its_population_size_when_no_count_is_requested() -> None:
    problem = _problem()
    attrs = [
        PopulationAttribute("id", np.int64, (), default=-1),
        PopulationAttribute("x", np.float64, (2,)),
        PopulationAttribute("f", np.float64, (1,)),
        PopulationAttribute("g", np.float64, (0,), default=0.0),
        PopulationAttribute("cv", np.float64, (), default=0.0),
    ]
    population = Population(attrs, init_capacity=6, space=problem.space)
    rows = np.asarray(
        [[-0.8, -0.5], [-0.5, -0.2], [-0.2, 0.1], [0.1, 0.4], [0.4, 0.7], [0.7, 0.9]],
        dtype=float,
    )
    population.extend(
        {
            "x": rows,
            "f": np.sum(rows**2, axis=1, keepdims=True),
            "g": np.empty((len(rows), 0)),
            "cv": np.zeros(len(rows)),
        }
    )
    algorithm = GA(
        BLXAlpha(prob=0.9, alpha=0.4),
        Polynomial(eta=20),
        Tournament(2),
        Truncation(),
        population_size=3,
    )
    comparator = SingleObjective()
    with (
        standalone(algorithm, problem=problem, rng=np.random.default_rng(7)),
        standalone(comparator, problem=problem),
    ):
        offspring = algorithm.ask(
            population,
            population,
            n_offspring=None,
            comparator=comparator,
        )
    assert len(offspring) == 3


class FixedInitial(Initializer):
    n_init_population = 4

    def __init__(self, rows: Any = None) -> None:
        self.rows = (
            np.array(
                [[0.5, 0.5], [0.5, 0.0], [0.0, 0.5], [0.0, 0.0]],
                dtype=float,
            )
            if rows is None
            else np.asarray(rows, dtype=float)
        )

    def initial_candidates(self, population, archive, *, limit):
        del archive, limit
        candidates = population.empty_like(capacity=len(self.rows))
        candidates.extend({"x": self.rows})
        return candidates


def test_duplicate_elimination_checks_projected_rows_and_repairs_each_once(
    checked_runtime,
) -> None:
    repair_calls: list[np.ndarray] = []

    class InteriorRepair(Repair):
        def repair(self, x, *, constraints, lb, ub):
            del constraints, lb, ub
            values = np.asarray(x, dtype=float).copy()
            repair_calls.append(values.copy())
            interior = (values != 0.0).all(axis=-1) & (np.abs(values) < 1.0).all(
                axis=-1
            )
            values[interior] = 1.0
            return values

    mutation_calls: list[int] = []
    optimizer = Optimizer(
        _problem(),
        strategy=Direct(
            n_offspring=4,
            algorithm=GA(
                BLXAlpha(prob=0.0, alpha=0.4),
                _batch_mutation(mutation_calls, 3.0, 0.0),
                Tournament(2),
                Truncation(),
                duplicate_elimination=DuplicateElimination(max_retries=2),
                population_size=4,
            ),
        ),
        initializer=FixedInitial(np.tile([0.5, 0.5], (4, 1))),
        termination=max_gen(2),
        repair=InteriorRepair(),
    )
    with checked_runtime(optimizer, seed=59) as runtime:
        runtime.step()
        np.testing.assert_array_equal(
            runtime.optimizer.observation.population.get_array("x"),
            np.ones((4, 2)),
        )
        repair_calls.clear()
        mutation_calls.clear()
        runtime.step()
        evaluated = runtime.optimizer.observation.population.get_array("x")
    assert len(mutation_calls) == 2
    np.testing.assert_array_equal(evaluated, np.zeros((4, 2)))
    assert len(repair_calls) == 12


def test_duplicate_elimination_retries_more_than_once(checked_runtime) -> None:
    mutation_calls: list[int] = []
    evaluated: list[np.ndarray] = []

    def objective(x: Any) -> float:
        evaluated.append(np.asarray(x, dtype=float).copy())
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    optimizer = Optimizer(
        _problem(objective),
        strategy=Direct(
            n_offspring=4,
            algorithm=GA(
                BLXAlpha(prob=0.0, alpha=0.4),
                _batch_mutation(mutation_calls, 0.5, 0.2, first_calls=2),
                Tournament(2),
                Truncation(),
                duplicate_elimination=DuplicateElimination(max_retries=3),
                population_size=4,
            ),
        ),
        initializer=FixedInitial(),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=61) as runtime:
        runtime.step()
        evaluated.clear()
        mutation_calls.clear()
        runtime.step()
    assert len(mutation_calls) == 3
    np.testing.assert_array_equal(evaluated, [[0.2, 0.2]] * 4)


def test_duplicate_elimination_replacements_are_rounded_by_ga_subclass(
    checked_runtime,
) -> None:
    mutation_calls: list[int] = []
    evaluated: list[np.ndarray] = []

    class GridGA(GA):
        def ask(self, population, archive, *, n_offspring, comparator):
            candidates = super().ask(
                population,
                archive,
                n_offspring=n_offspring,
                comparator=comparator,
            )
            x = np.asarray(candidates.get_array("x"), dtype=float)
            candidates.update_array("x", np.round(x / 0.5) * 0.5)
            return candidates

    def objective(x: Any) -> float:
        evaluated.append(np.asarray(x, dtype=float).copy())
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    optimizer = Optimizer(
        _problem(objective),
        strategy=Direct(
            algorithm=GridGA(
                BLXAlpha(prob=0.0, alpha=0.4),
                _batch_mutation(mutation_calls, 0.5, 0.1),
                Tournament(2),
                Truncation(),
                duplicate_elimination=DuplicateElimination(max_retries=2),
                population_size=4,
            )
        ),
        initializer=FixedInitial(),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=63) as runtime:
        runtime.step()
        evaluated.clear()
        mutation_calls.clear()
        runtime.step()
    np.testing.assert_array_equal(evaluated, np.zeros((4, 2)))


def test_duplicate_elimination_replacements_are_processed_by_column_ga_subclass(
    checked_runtime,
) -> None:
    mutation_calls: list[int] = []
    records: list[tuple[np.ndarray, np.ndarray]] = []

    class ColumnGA(GA):
        def get_required_attrs(self, problem):
            return [PopulationAttribute("sum_x", np.float64, (), default=0.0)]

        def ask(self, population, archive, *, n_offspring, comparator):
            candidates = super().ask(
                population,
                archive,
                n_offspring=n_offspring,
                comparator=comparator,
            )
            x = np.asarray(candidates.get_array("x"), dtype=float)
            candidates.update_array("sum_x", x.sum(axis=1))
            return candidates

    class RecordingPlanner(EvaluateAll):
        def plan(self, candidates, acquisition):
            records.append(
                (
                    np.asarray(candidates.get_array("x"), dtype=float).copy(),
                    np.asarray(candidates.get_array("sum_x"), dtype=float).copy(),
                )
            )
            return super().plan(candidates, acquisition)

    optimizer = Optimizer(
        sphere_problem_bounded_by_five(),
        strategy=Direct(
            algorithm=ColumnGA(
                BLXAlpha(prob=0.0, alpha=0.4),
                _batch_mutation(mutation_calls, 0.5, 0.2),
                Tournament(2),
                Truncation(),
                duplicate_elimination=DuplicateElimination(max_retries=2),
                population_size=4,
            ),
            evaluation_planner=RecordingPlanner(),
        ),
        initializer=FixedInitial(),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=65) as runtime:
        runtime.step()
        records.clear()
        mutation_calls.clear()
        runtime.step()
    x, sums = records[-1]
    np.testing.assert_array_equal(x, np.tile([0.2, 0.2], (4, 1)))
    np.testing.assert_allclose(sums, x.sum(axis=1))


class GridRepair(Repair):
    def __init__(self, step: float) -> None:
        self.step = step

    def repair(self, x, *, constraints, lb, ub):
        del constraints, lb, ub
        values = np.asarray(x, dtype=float)
        return np.round(values / self.step) * self.step


def test_duplicate_elimination_compares_grid_snapping_repair(
    checked_runtime,
) -> None:
    mutation_calls: list[int] = []
    evaluated: list[np.ndarray] = []

    def objective(x: Any) -> float:
        row = np.asarray(x, dtype=float)
        evaluated.append(row.copy())
        return float(np.sum(row**2))

    optimizer = Optimizer(
        _problem(objective),
        strategy=Direct(
            n_offspring=4,
            algorithm=GA(
                BLXAlpha(prob=0.0, alpha=0.4),
                _batch_mutation(mutation_calls, 0.1, 0.3),
                Tournament(2),
                Truncation(),
                duplicate_elimination=DuplicateElimination(max_retries=2),
                population_size=4,
            ),
        ),
        initializer=FixedInitial(np.zeros((4, 2))),
        termination=max_gen(2),
        repair=GridRepair(0.25),
    )
    with checked_runtime(optimizer, seed=67) as runtime:
        runtime.step()
        evaluated.clear()
        mutation_calls.clear()
        runtime.step()
    assert len(mutation_calls) == 2
    np.testing.assert_array_equal(evaluated, np.tile([0.25, 0.25], (4, 1)))


def test_duplicate_elimination_compares_repaired_integer_and_categorical_rows(
    checked_runtime,
) -> None:
    calls: list[str] = []
    evaluated: list[np.ndarray] = []

    class ConstantMutation(Mutation):
        def __init__(self, label: str, first: float, later: float) -> None:
            self.prob = 1.0
            self.prob_var = 1.0
            self.label = label
            self.values = (first, later)

        def mutate_batch(self, candidates_batch, mutate_range, rng=None):
            del mutate_range, rng
            calls.append(self.label)
            index = min(calls.count(self.label) - 1, 1)
            return np.full_like(candidates_batch, self.values[index], dtype=float)

    class ClampRepair(Repair):
        def repair(self, x, *, constraints, lb, ub):
            del constraints, lb, ub
            return np.minimum(np.asarray(x, dtype=float), 1.4)

    def objective(x: Any) -> float:
        row = np.asarray(x, dtype=float)
        evaluated.append(row.copy())
        return float(np.sum(row**2))

    problem = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[IntegerVariable(-3, 3), CategoricalVariable([0, 1, 2])],
    )
    optimizer = Optimizer(
        problem,
        strategy=Direct(
            n_offspring=4,
            algorithm=GA(
                BLXAlpha(prob=0.0, alpha=0.4),
                Polynomial(eta=20.0),
                Tournament(2),
                Truncation(),
                duplicate_elimination=DuplicateElimination(max_retries=2),
                population_size=4,
                integer_mutation=ConstantMutation("integer", 2.4, 0.4),
                categorical_mutation=ConstantMutation("categorical", 2.4, 0.4),
            ),
        ),
        initializer=FixedInitial(np.tile([1.0, 1.0], (4, 1))),
        termination=max_gen(2),
        repair=ClampRepair(),
    )
    with checked_runtime(optimizer, seed=69) as runtime:
        runtime.step()
        evaluated.clear()
        calls.clear()
        runtime.step()
    assert calls == ["integer", "categorical", "integer", "categorical"]
    np.testing.assert_array_equal(evaluated, np.zeros((4, 2)))


def test_duplicate_elimination_repairs_only_regenerated_rows_on_retry(
    checked_runtime,
) -> None:
    repair_inputs: list[np.ndarray] = []

    class IdentityRepair(Repair):
        def repair(self, x, *, constraints, lb, ub):
            del constraints, lb, ub
            values = np.asarray(x, dtype=float)
            repair_inputs.append(values.copy())
            return values

    class FixedBatchMutation(Mutation):
        def __init__(self) -> None:
            self.prob = 1.0
            self.prob_var = 1.0
            self.batches = [
                np.array([[0.0, 0.0], [0.2, 0.2], [1.0, 1.0], [0.4, 0.4]]),
                np.array([[0.6, 0.6], [0.8, 0.8]]),
            ]
            self.index = 0

        def mutate_batch(self, candidates_batch, mutate_range, rng=None):
            del mutate_range, rng
            batch = self.batches[self.index]
            self.index += 1
            return batch[: len(candidates_batch)].copy()

    optimizer = Optimizer(
        _problem(),
        strategy=Direct(
            n_offspring=4,
            algorithm=GA(
                BLXAlpha(prob=0.0, alpha=0.4),
                FixedBatchMutation(),
                Tournament(2),
                Truncation(),
                duplicate_elimination=DuplicateElimination(max_retries=2),
                population_size=4,
            ),
        ),
        initializer=FixedInitial(
            np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
        ),
        termination=max_gen(2),
        repair=IdentityRepair(),
    )
    with checked_runtime(optimizer, seed=71) as runtime:
        runtime.step()
        repair_inputs.clear()
        runtime.step()
    assert len(repair_inputs) == 10


def test_duplicate_elimination_keeps_returned_rows_unrepaired_until_exit(
    checked_runtime,
) -> None:
    mutation_calls: list[int] = []
    evaluated: list[np.ndarray] = []

    class HalfRepair(Repair):
        def repair(self, x, *, constraints, lb, ub):
            del constraints, lb, ub
            return 0.5 * np.asarray(x, dtype=float)

    def objective(x: Any) -> float:
        row = np.asarray(x, dtype=float)
        evaluated.append(row.copy())
        return float(np.sum(row**2))

    optimizer = Optimizer(
        _problem(objective),
        strategy=Direct(
            n_offspring=4,
            algorithm=GA(
                BLXAlpha(prob=0.0, alpha=0.4),
                _batch_mutation(mutation_calls, 1.0, 1.0),
                Tournament(2),
                Truncation(),
                duplicate_elimination=DuplicateElimination(max_retries=2),
                population_size=4,
            ),
        ),
        initializer=FixedInitial(np.zeros((4, 2))),
        termination=max_gen(2),
        repair=HalfRepair(),
    )
    with checked_runtime(optimizer, seed=73) as runtime:
        runtime.step()
        evaluated.clear()
        mutation_calls.clear()
        runtime.step()
    np.testing.assert_array_equal(evaluated, np.tile([0.5, 0.5], (4, 1)))
