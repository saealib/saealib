"""Candidate repair and projection at the algorithm ask boundary."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.component_fixtures import FixedRows
from _support.problems import sphere_problem_bounded_by_five

from saealib import (
    GA,
    Algorithm,
    ContinuousVariable,
    Crossover,
    CrossoverBLXAlpha,
    DirectStrategy,
    EvaluateAll,
    IntegerVariable,
    LHSInitializer,
    Mutation,
    MutationGaussian,
    MutationUniform,
    Optimizer,
    Problem,
    RandomInitializer,
    Repair,
    SequentialSelection,
    SingleObjectiveComparator,
    TournamentSelection,
    TruncationSelection,
    max_gen,
    standalone,
)
from saealib.execution.driving import Proposal, StepStatus
from saealib.population import Population, PopulationAttribute


def _continuous_problem() -> Problem:
    return sphere_problem_bounded_by_five()


def _ga(
    *,
    crossover: Any = None,
    mutation: Any = None,
    population_size: int | None = None,
) -> GA:
    return GA(
        CrossoverBLXAlpha(prob=0.9, alpha=0.4) if crossover is None else crossover,
        MutationUniform(prob_var=0.3) if mutation is None else mutation,
        SequentialSelection(),
        TruncationSelection(),
        population_size=population_size,
    )


def test_repairs_run_once_per_candidate_after_variation_and_before_projection(
    checked_runtime,
) -> None:
    events: list[Any] = []
    evaluated: list[np.ndarray] = []

    class RecordingCrossover(Crossover):
        def __init__(self) -> None:
            self.prob = 1.0

        def crossover_batch(self, parents_batch, bounds=None, rng=None):
            del bounds, rng
            events.append(("crossover", len(parents_batch)))
            return np.full_like(parents_batch, 5.0)

    class RecordingMutation(Mutation):
        def __init__(self) -> None:
            self.prob = 1.0
            self.prob_var = 1.0

        def mutate_batch(self, candidates_batch, mutate_range, rng=None):
            del mutate_range, rng
            events.append(("mutation", len(candidates_batch)))
            return np.asarray(candidates_batch, dtype=float) + 0.25

    class RecordingRepair(Repair):
        def repair(self, x, *, constraints, lb, ub):
            del constraints, lb, ub
            events.append(("repair", tuple(float(v) for v in np.round(x, 2))))
            return np.array([9.0, -9.0])

    def objective(x: Any) -> float:
        values = np.asarray(x, dtype=float)
        evaluated.append(values.copy())
        return float(np.sum(values**2))

    problem = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    )
    algorithm = _ga(
        crossover=RecordingCrossover(),
        mutation=RecordingMutation(),
        population_size=2,
    )
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(n_offspring=2, algorithm=algorithm),
        initializer=LHSInitializer(2, 2),
        termination=max_gen(2),
        repair=RecordingRepair(),
    )
    with checked_runtime(optimizer, seed=3) as runtime:
        runtime.step()
        events.clear()
        evaluated.clear()
        runtime.step()
    assert events == [
        ("crossover", 1),
        ("mutation", 2),
        ("repair", (5.25, 5.25)),
        ("repair", (5.25, 5.25)),
    ]
    np.testing.assert_array_equal(evaluated, [[1.0, -1.0], [1.0, -1.0]])


def test_custom_algorithm_candidates_are_clipped_at_the_ask_exit(
    checked_runtime,
) -> None:
    class RawProposal(Algorithm):
        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, comparator
            count = 2 if n_offspring is None else n_offspring
            candidates = population.empty_like(capacity=count)
            candidates.extend({"x": np.tile([3.0, -3.0], (count, 1))})
            return candidates

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    calls: list[np.ndarray] = []

    def objective(x: Any) -> float:
        values = np.asarray(x, dtype=float)
        calls.append(values.copy())
        return float(np.sum(values**2))

    problem = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    )

    class RecordingPlanner(EvaluateAll):
        def plan(self, candidates, acquisition):
            np.testing.assert_array_equal(
                np.asarray(candidates.get_array("x"), dtype=float),
                [[1.0, -1.0], [1.0, -1.0]],
            )
            return super().plan(candidates, acquisition)

    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(
            n_offspring=2,
            algorithm=RawProposal(),
            evaluation_planner=RecordingPlanner(),
        ),
        initializer=LHSInitializer(2, 2),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=5) as runtime:
        runtime.step()
        calls.clear()
        runtime.step()
    np.testing.assert_array_equal(calls, [[1.0, -1.0], [1.0, -1.0]])


def test_exit_projection_rounds_integer_variables_after_repair(checked_runtime) -> None:
    evaluated: list[np.ndarray] = []

    class RawProposal(Algorithm):
        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, comparator
            count = 2 if n_offspring is None else n_offspring
            candidates = population.empty_like(capacity=count)
            candidates.extend({"x": np.tile([3.4, -3.4], (count, 1))})
            return candidates

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    def objective(x: Any) -> float:
        values = np.asarray(x, dtype=float)
        evaluated.append(values.copy())
        return float(np.sum(values**2))

    problem = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[IntegerVariable(0, 2), ContinuousVariable(-1.0, 1.0)],
    )

    class RecordingPlanner(EvaluateAll):
        def plan(self, candidates, acquisition):
            np.testing.assert_array_equal(
                np.asarray(candidates.get_array("x"), dtype=float),
                [[2.0, -1.0], [2.0, -1.0]],
            )
            return super().plan(candidates, acquisition)

    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(
            n_offspring=2,
            algorithm=RawProposal(),
            evaluation_planner=RecordingPlanner(),
        ),
        initializer=LHSInitializer(2, 2),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=6) as runtime:
        runtime.step()
        evaluated.clear()
        runtime.step()
    np.testing.assert_array_equal(evaluated, [[2.0, -1.0], [2.0, -1.0]])


def test_optimizer_repair_part_sees_out_of_bounds_custom_proposal_once(
    checked_runtime,
) -> None:
    class RawProposal(Algorithm):
        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, comparator
            count = 2 if n_offspring is None else n_offspring
            candidates = population.empty_like(capacity=count)
            candidates.extend({"x": np.tile([3.0, -3.0], (count, 1))})
            return candidates

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    seen: list[tuple[float, float]] = []

    class CountingRepair(Repair):
        def repair(self, x, *, constraints, lb, ub):
            del constraints, lb, ub
            seen.append((float(x[0]), float(x[1])))
            return np.asarray(x, dtype=float)

    optimizer = Optimizer(
        _continuous_problem(),
        strategy=DirectStrategy(n_offspring=2, algorithm=RawProposal()),
        initializer=LHSInitializer(2, 2),
        termination=max_gen(2),
        repair=CountingRepair(),
    )
    with checked_runtime(optimizer, seed=7) as runtime:
        runtime.step()
        seen.clear()
        runtime.step()
    assert seen == [(3.0, -3.0), (3.0, -3.0)]


def test_nested_algorithm_ask_repairs_once_at_outermost_exit(
    checked_runtime,
) -> None:
    records: list[np.ndarray] = []
    repair_inputs: list[np.ndarray] = []

    class HalfRepair(Repair):
        def repair(self, x, *, constraints, lb, ub):
            del constraints, lb, ub
            values = np.asarray(x, dtype=float)
            repair_inputs.append(values.copy())
            return 0.5 * values

    class RecordingPlanner(EvaluateAll):
        def plan(self, candidates, acquisition):
            records.append(np.asarray(candidates.get_array("x"), dtype=float).copy())
            return super().plan(candidates, acquisition)

    class InnerAlgorithm(Algorithm):
        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, comparator
            count = 2 if n_offspring is None else n_offspring
            candidates = population.empty_like(capacity=count)
            candidates.extend({"x": np.array([[4.0, 4.0], [2.0, 2.0]])[:count]})
            return candidates

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    class OuterAlgorithm(Algorithm):
        def __init__(self) -> None:
            super().__init__()
            self.inner = InnerAlgorithm()

        def ask(self, population, archive, *, n_offspring, comparator):
            return self.inner.ask(
                population,
                archive,
                n_offspring=n_offspring,
                comparator=comparator,
            )

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-10.0, -10.0],
        ub=[10.0, 10.0],
    )
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(
            n_offspring=2,
            algorithm=OuterAlgorithm(),
            evaluation_planner=RecordingPlanner(),
        ),
        initializer=LHSInitializer(2, 2),
        termination=max_gen(3),
        repair=HalfRepair(),
    )
    with checked_runtime(optimizer, seed=11) as runtime:
        runtime.step()
        records.clear()
        repair_inputs.clear()
        runtime.step()
    np.testing.assert_array_equal(records[-1], [[2.0, 2.0], [1.0, 1.0]])
    assert len(repair_inputs) == 2


def test_nested_solve_repairs_once_at_each_independent_ask(checked_runtime) -> None:
    repair_inputs: list[np.ndarray] = []
    planner_inputs: list[np.ndarray] = []

    class HalfRepair(Repair):
        def repair(self, x, *, constraints, lb, ub):
            del constraints, lb, ub
            values = np.asarray(x, dtype=float)
            repair_inputs.append(values.copy())
            return 0.5 * values

    class RecordingPlanner(EvaluateAll):
        def plan(self, candidates, acquisition):
            planner_inputs.append(
                np.asarray(candidates.get_array("x"), dtype=float).copy()
            )
            return super().plan(candidates, acquisition)

    class RawProposal(Algorithm):
        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            candidates = population.empty_like(capacity=1)
            candidates.extend({"x": np.tile([4.0, 4.0], (1, 1))})
            return candidates

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    class SolvingAlgorithm(Algorithm):
        def __init__(self, template: Optimizer) -> None:
            super().__init__()
            self.template = template

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            self.solve(self.template, key="inner")
            candidates = population.empty_like(capacity=1)
            candidates.extend({"x": np.tile([4.0, 4.0], (1, 1))})
            return candidates

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-10.0, -10.0],
        ub=[10.0, 10.0],
    )
    template = Optimizer(
        strategy=DirectStrategy(
            n_offspring=1,
            algorithm=RawProposal(),
            evaluation_planner=RecordingPlanner(),
        ),
        initializer=FixedRows([[0.0, 0.0]]),
        termination=max_gen(1),
        repair=HalfRepair(),
    )
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(
            n_offspring=1,
            algorithm=SolvingAlgorithm(template),
            evaluation_planner=RecordingPlanner(),
        ),
        initializer=FixedRows([[0.0, 0.0]]),
        termination=max_gen(1),
        repair=HalfRepair(),
    )
    with checked_runtime(optimizer, seed=11) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        repair_inputs.clear()
        planner_inputs.clear()
        assert runtime.step() is StepStatus.ADVANCED
    assert [record.tolist() for record in planner_inputs] == [
        [[2.0, 2.0]],
        [[2.0, 2.0]],
    ]
    assert [row.tolist() for row in repair_inputs] == [
        [0.0, 0.0],
        [4.0, 4.0],
        [4.0, 4.0],
    ]


def test_ask_exit_repair_skips_rows_carrying_objectives(checked_runtime) -> None:
    rows: list[tuple[np.ndarray, np.ndarray]] = []
    repair_inputs: list[np.ndarray] = []

    class HalfRepair(Repair):
        def repair(self, x, *, constraints, lb, ub):
            del constraints, lb, ub
            values = np.asarray(x, dtype=float)
            repair_inputs.append(values.copy())
            return 0.5 * values

    class RecordingPlanner(EvaluateAll):
        def plan(self, candidates, acquisition):
            rows.append(
                (
                    np.asarray(candidates.get_array("x"), dtype=float).copy(),
                    np.asarray(candidates.get_array("f"), dtype=float).copy(),
                )
            )
            return super().plan(candidates, acquisition)

    class StoredAndNewRows(Algorithm):
        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            x = np.array([[0.2, 0.2]])
            candidates = population.empty_like(capacity=2)
            candidates.extend(
                {
                    "x": np.vstack([x, x]),
                    "f": np.array([[float(np.sum(x**2))], [np.nan]]),
                }
            )
            return candidates

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    )
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(
            n_offspring=2,
            algorithm=StoredAndNewRows(),
            evaluation_planner=RecordingPlanner(),
        ),
        initializer=LHSInitializer(2, 2),
        termination=max_gen(3),
        repair=HalfRepair(),
    )
    with checked_runtime(optimizer, seed=13) as runtime:
        runtime.step()
        rows.clear()
        repair_inputs.clear()
        runtime.step()
    x, f = rows[-1]
    np.testing.assert_array_equal(x[0], [0.2, 0.2])
    assert f[0, 0] == pytest.approx(float(np.sum(x[0] ** 2)))
    np.testing.assert_array_equal(x[1], [0.1, 0.1])
    assert np.isnan(f[1, 0])
    assert len(repair_inputs) == 1


def test_standalone_ask_projects_and_rounds_candidates() -> None:
    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    )
    ga = GA(
        CrossoverBLXAlpha(prob=1.0, alpha=0.4),
        MutationGaussian(prob=1.0, prob_var=1.0, sigma=2.0),
        TournamentSelection(2),
        TruncationSelection(),
    )
    out_of_bounds = 0
    for seed in range(10):
        population = _standalone_population(problem, np.zeros((4, 2)))
        with standalone(ga, problem=problem, rng=np.random.default_rng(seed)):
            candidates = ga.ask(
                population,
                None,
                n_offspring=4,
                comparator=SingleObjectiveComparator(),
            )
            x = np.asarray(candidates.get_array("x"), dtype=float)
            out_of_bounds += int(np.sum(np.any((x < -1.0) | (x > 1.0), axis=1)))
    assert out_of_bounds == 0

    class RawIntegerProposal(Algorithm):
        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, comparator, n_offspring
            candidates = population.empty_like(capacity=1)
            candidates.extend({"x": np.array([[1.6, 0.2]])})
            return candidates

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    mixed = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[IntegerVariable(0, 2), ContinuousVariable(-1.0, 1.0)],
    )
    proposal = RawIntegerProposal()
    population = _standalone_population(mixed, np.array([[1.0, 0.0]]))
    with standalone(proposal, problem=mixed, rng=np.random.default_rng(1)):
        candidates = proposal.ask(
            population,
            None,
            n_offspring=1,
            comparator=SingleObjectiveComparator(),
        )
    np.testing.assert_array_equal(
        np.asarray(candidates.get_array("x"), dtype=float), [[2.0, 0.2]]
    )


def _standalone_population(problem: Problem, x: np.ndarray) -> Population:
    attributes = [
        PopulationAttribute("id", np.int64, (), default=-1),
        PopulationAttribute("x", np.float64, (problem.dim,)),
        PopulationAttribute("f", np.float64, (problem.n_obj,)),
        PopulationAttribute("g", np.float64, (problem.n_constraints,), default=np.nan),
        PopulationAttribute("cv", np.float64, (), default=0.0),
    ]
    population = Population(attributes, init_capacity=len(x))
    population.extend(
        {
            "x": np.asarray(x, dtype=float),
            "f": np.full((len(x), problem.n_obj), np.nan),
            "g": np.zeros((len(x), problem.n_constraints)),
            "cv": np.zeros(len(x)),
        }
    )
    population._data["id"][: len(x)] = np.arange(len(x), dtype=np.int64)
    population._load_present_ids()
    return population


def test_ga_subclass_column_from_repair_candidate_matches_exit_repaired_x(
    checked_runtime,
) -> None:
    records: list[tuple[np.ndarray, np.ndarray]] = []

    class HalfRepair(Repair):
        def repair(self, x, *, constraints, lb, ub):
            del constraints, lb, ub
            return 0.5 * np.asarray(x, dtype=float)

    class ConstantMutation(Mutation):
        def __init__(self) -> None:
            self.prob = 1.0
            self.prob_var = 1.0

        def mutate_batch(self, candidates_batch, mutate_range, rng=None):
            del mutate_range, rng
            return np.ones_like(candidates_batch, dtype=float)

    class ColumnGA(GA):
        def get_required_attrs(self, problem):
            del problem
            return [PopulationAttribute("sum_x", np.float64, (), default=0.0)]

        def ask(self, population, archive, *, n_offspring, comparator):
            candidates = super().ask(
                population,
                archive,
                n_offspring=n_offspring,
                comparator=comparator,
            )
            x = np.asarray(candidates.get_array("x"), dtype=float)
            repaired = np.asarray(self.repair_candidate(x), dtype=float)
            candidates.update_array("sum_x", repaired.sum(axis=1))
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
        _continuous_problem(),
        strategy=DirectStrategy(
            algorithm=ColumnGA(
                CrossoverBLXAlpha(prob=0.0, alpha=0.4),
                ConstantMutation(),
                SequentialSelection(),
                TruncationSelection(),
                population_size=2,
            ),
            evaluation_planner=RecordingPlanner(),
        ),
        initializer=FixedRows([[0.0, 0.0], [0.0, 0.0]]),
        termination=max_gen(2),
        repair=HalfRepair(),
    )
    with checked_runtime(optimizer, seed=12) as runtime:
        runtime.step()
        records.clear()
        runtime.step()
    x, sums = records[-1]
    np.testing.assert_array_equal(x, np.full((2, 2), 0.5))
    np.testing.assert_allclose(sums, x.sum(axis=1))


def test_custom_strategy_calls_see_repaired_candidates_before_planning(
    checked_runtime,
) -> None:
    repaired_inputs: list[np.ndarray] = []
    planner_inputs: list[np.ndarray] = []
    evaluated: list[np.ndarray] = []

    class ClampRepair(Repair):
        def repair(self, x, *, constraints, lb, ub):
            del constraints, lb, ub
            values = np.asarray(x, dtype=float)
            repaired_inputs.append(values.copy())
            return np.full_like(values, 3.0)

    class RecordingPlanner(EvaluateAll):
        def plan(self, candidates, acquisition):
            planner_inputs.append(
                np.asarray(candidates.get_array("x"), dtype=float).copy()
            )
            return super().plan(candidates, acquisition)

    class RawAskStrategy(DirectStrategy):
        def propose(self, population, archive, *, limit, comparator=None):
            del limit
            candidates = self.algorithm.ask(
                population,
                archive,
                n_offspring=2,
                comparator=comparator,
            )
            plan = self.evaluation_planner.plan(candidates, None)
            return Proposal(candidates=candidates, plan=plan, generations=1)

    def objective(x: Any) -> float:
        row = np.asarray(x, dtype=float)
        evaluated.append(row.copy())
        return float(np.sum(row**2))

    problem = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    )
    optimizer = Optimizer(
        problem,
        strategy=RawAskStrategy(
            n_offspring=2,
            algorithm=_ga(population_size=2),
            evaluation_planner=RecordingPlanner(),
        ),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(3),
        repair=ClampRepair(),
    )
    with checked_runtime(optimizer, seed=17) as runtime:
        runtime.step()
        repaired_inputs.clear()
        planner_inputs.clear()
        evaluated.clear()
        runtime.step()
    assert len(repaired_inputs) == 2
    assert len(planner_inputs) == 1
    np.testing.assert_array_equal(planner_inputs[0], [[1.0, 1.0], [1.0, 1.0]])
    np.testing.assert_array_equal(evaluated, [[1.0, 1.0], [1.0, 1.0]])
