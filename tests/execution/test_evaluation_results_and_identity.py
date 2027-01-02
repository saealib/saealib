"""Evaluation results, retry recovery, and candidate identity."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import numpy as np
import pytest
from _evaluator_limits import attach_limits
from _support.component_fixtures import FixedInitializer
from _support.composite_optimizers import (
    ParentOptimizer,
    RelayOptimizer,
    child_optimizer_and_strategy,
    island_optimizer,
)
from _support.driven_runtimes import open_relay_runtime
from _support.problems import islands_sphere_problem, long_sequence_problem
from _support.scripted_evaluators import ScriptedEvaluator
from _support.sticky import StickyList
from _support.strategy_builders import baseline_ga, sequence_genome_algorithm
from _support.strategy_nodes import FixedStrategy
from _support.warnings import allows_skipped_evaluation

from saealib import (
    InequalityConstraint,
    Islands,
    Optimizer,
    Problem,
    ReplaceInPopulation,
    max_gen,
    maximize,
    minimize,
)
from saealib.algorithm import GA
from saealib.algorithm.base import Algorithm
from saealib.crossover import SBX
from saealib.evaluation_planner import EvaluationPlan, Fidelity, FidelityPromotion
from saealib.evaluator import Serial
from saealib.exceptions import EvaluationProtocolError, ValidationError
from saealib.execution._archive_rows import rows_for
from saealib.execution.step_status import StepStatus
from saealib.initializer import (
    Genome,
    Initializer,
    Random,
)
from saealib.mutation import Polynomial
from saealib.parent_selection import Tournament
from saealib.population import (
    ObjectBatch,
    Population,
    PopulationAttribute,
    VariableLengthBatch,
)
from saealib.space import ObjectSpace
from saealib.space._space import RepresentationSpec
from saealib.strategy import Direct, OptimizationStrategy, Proposal
from saealib.survivor_selection import Truncation


def _sphere_problem(*, hard_max_fe: int | None = None) -> Problem:
    return Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0, 0.0],
        ub=[1.0, 1.0],
        hard_max_fe=hard_max_fe,
    )


def test_unknown_candidate_id_is_refused_instead_of_using_the_first_row() -> None:
    class Owner:
        def get_array(self, name: str) -> np.ndarray:
            assert name == "id"
            return np.array([17, 23], dtype=np.int64)

    with pytest.raises(
        EvaluationProtocolError,
        match="evaluated candidate is not in the owner",
    ):
        rows_for(Owner(), np.array([999], dtype=np.int64))


def _alternating_optimizer(
    objective: Any,
    *,
    fail: list[bool],
    tells: list[dict[str, Any]],
    first_rows: list[list[float]] | None = None,
    retry_rows: list[list[float]] | None = None,
    hard_max_fe: int | None = None,
) -> tuple[Optimizer, dict[str, int]]:
    selection = {"value": 0}
    initial_rows = [[0.2, 0.3], [0.4, 0.5]] if first_rows is None else first_rows
    next_rows = [[0.2, 0.3], [0.7, 0.8]] if retry_rows is None else retry_rows

    class AlternatingAlgorithm(Algorithm):
        def ask(
            self,
            population: Any,
            archive: Any,
            *,
            n_offspring: int | None,
            comparator: Any,
        ) -> Any:
            del archive, n_offspring, comparator
            rows = initial_rows if selection["value"] == 0 else next_rows
            candidates = population.empty_like(capacity=2)
            candidates._extend_internal(
                {"x": np.asarray(rows, dtype=float)}, preserve_ids=False
            )
            return candidates

        def tell(
            self,
            population: Any,
            offspring: Any,
            feedback: Any,
            *,
            comparator: Any,
        ) -> Population:
            del feedback, comparator
            tells.append(
                {
                    "ids": np.asarray(
                        offspring.get_array("id"), dtype=np.int64
                    ).tolist(),
                    "x": np.asarray(offspring.get_array("x"), dtype=float)
                    .round(6)
                    .tolist(),
                    "f": np.asarray(offspring.get_array("f"), dtype=float)
                    .ravel()
                    .tolist(),
                }
            )
            return population

    class FailingApply(Direct):
        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Population:
            if fail[0]:
                fail[0] = False
                raise RuntimeError("the application failed")
            population = super().apply_results(
                results, population, archive, comparator=comparator
            )
            return population

    optimizer = Optimizer(
        Problem(
            objective,
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[0.0, 0.0],
            ub=[1.0, 1.0],
            hard_max_fe=hard_max_fe,
        ),
        strategy=FailingApply(2, algorithm=AlternatingAlgorithm()),
        initializer=Random(2, 2),
        termination=max_gen(2),
    )
    return optimizer, selection


def test_failed_step_rows_recover_with_fresh_ids_keep_first_value_and_tell_current(
    checked_runtime: Any,
) -> None:
    fail = [False]
    tells: list[dict[str, Any]] = []
    calls: dict[tuple[float, ...], int] = {}

    def objective(x: Any) -> float:
        values = np.asarray(x, dtype=float)
        key = tuple(values.round(6).tolist())
        calls[key] = calls.get(key, 0) + 1
        return float(np.sum(values**2) + (2.0 if calls[key] > 1 else 0.0))

    optimizer, selection = _alternating_optimizer(objective, fail=fail, tells=tells)
    with checked_runtime(optimizer, seed=1, record=("evaluation",)) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        fail[0] = True
        with pytest.raises(RuntimeError, match="application failed"):
            runtime.step()
        selection["value"] = 1
        with pytest.warns(
            RuntimeWarning, match=r"archive and result\(\) keep the first value"
        ) as recorded:
            assert runtime.step() is StepStatus.ADVANCED
        observation = runtime.optimizer.observation
        archive = observation.archive
        assert len(recorded) == 1
        assert observation.fe == runtime.result().fe == 6
        archived_ids = archive.get_array("id")[: len(archive)].tolist()
        archived_x = archive.get_array("x")[: len(archive)].round(6).tolist()
        archived_f = archive.get_array("f")[: len(archive)].ravel().tolist()
        repeated = archived_x.index([0.2, 0.3])
        assert archived_ids[repeated] in {4, 5}
        assert archived_f[repeated] == pytest.approx(0.13)
        assert [0.4, 0.5] in archived_x
        assert [0.7, 0.8] in archived_x
        assert len(tells) == 1
        assert tells[0]["x"] == [[0.2, 0.3], [0.7, 0.8]]
        assert tells[0]["f"][0] == pytest.approx(2.13)
        assert tells[0]["f"][1] == pytest.approx(1.13)
        resolved = archive.resolve(tells[0]["ids"]).tolist()
        assert set(resolved) <= set(archived_ids)
        old_ids = set(archived_ids) - {0, 1, tells[0]["ids"][1]}
        assert old_ids
        assert set(tells[0]["ids"]).isdisjoint(old_ids)
        assert archive.resolve([tells[0]["ids"][0]]).tolist() == [
            archived_ids[repeated]
        ]
        history = runtime.result().history
        assert history is not None
        records = list(history.records("evaluation"))
        assert len(records) == 3
        assert [int(record["charged"]) for record in records] == [2, 2, 2]
        assert all(int(record["status_code"]) == 3 for record in records)


@allows_skipped_evaluation
def test_failed_evaluation_is_retained_only_in_evaluation_history(
    checked_runtime: Any,
) -> None:
    rows = [[0.2, 0.2], [0.7, 0.7]]

    def objective(x: Any) -> float:
        values = np.asarray(x, dtype=float)
        if values[0] == 0.2:
            raise ValueError("the first row failed")
        return float(np.sum(values**2))

    problem = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0, 0.0],
        ub=[1.0, 1.0],
    )
    optimizer = Optimizer(
        problem,
        strategy=Direct(
            1,
            algorithm=GA(
                SBX(prob=0.9, eta=15),
                Polynomial(eta=20),
                Tournament(2),
                Truncation(),
            ),
        ),
        initializer=FixedInitializer(rows),
        termination=max_gen(0),
    )
    with checked_runtime(
        optimizer,
        seed=1,
        evaluator=Serial(on_failure="skip"),
        record=("evaluation",),
    ) as runtime:
        runtime.run()
        result = runtime.result()
        observation = runtime.optimizer.observation
        archive = observation.archive
        archived_ids = archive.get_array("id")[: len(archive)].tolist()
        archived_x = archive.get_array("x")[: len(archive)].tolist()
        assert archived_x == [[0.7, 0.7]]
        assert np.isfinite(archive.get_array("f")[: len(archive)]).all()
        assert result.x is not None
        np.testing.assert_array_equal(result.x, [0.7, 0.7])
        history = runtime.result().history
        assert history is not None
        records = list(history.records("evaluation"))
        failed = [record for record in records if int(record["status_code"]) == 4]
        assert failed
        failed_candidate_ids: set[int] = set()
        for record in failed:
            values = np.asarray(record["f"], dtype=float)
            identifiers = np.asarray(record["candidate_ids"]).reshape(len(values), -1)
            for row in np.flatnonzero(np.isnan(values).any(axis=1)):
                failed_candidate_ids.add(int(identifiers[row, 0]))
        assert failed_candidate_ids
        assert failed_candidate_ids.isdisjoint(archived_ids)
        for record in records:
            assert int(record["charged"]) == 2


class _FixedCountAlgorithm(Algorithm):
    def __init__(self, count: int) -> None:
        self.count = count
        self.asks: list[int] = StickyList()
        self.tells: list[int] = StickyList()

    def ask(
        self, population: Any, archive: Any, *, n_offspring: int | None, comparator: Any
    ) -> Population:
        del archive, comparator
        assert n_offspring is not None
        self.asks.append(int(n_offspring))
        candidates = population.empty_like(capacity=self.count)
        values = np.column_stack(
            [np.arange(self.count, dtype=float) / 10.0 + 0.2, np.full(self.count, 0.3)]
        )
        candidates._extend_internal({"x": values}, preserve_ids=False)
        return candidates

    def tell(
        self, population: Any, offspring: Any, feedback: Any, *, comparator: Any
    ) -> Population:
        del feedback, comparator
        self.tells.append(len(offspring))
        return population


def test_exact_budget_evaluates_the_whole_plan(checked_runtime: Any) -> None:
    evaluator = ScriptedEvaluator()
    optimizer = Optimizer(
        _sphere_problem(hard_max_fe=4),
        strategy=Direct(2, algorithm=_FixedCountAlgorithm(3)),
        initializer=Random(1, 1),
        termination=max_gen(10),
    )
    with checked_runtime(optimizer, seed=1, evaluator=evaluator) as runtime:
        state = runtime.run()
        algorithm = runtime.optimizer.strategy.algorithm
        assert state.fe == 4
        assert state.finish_reason == "hard_max_fe"
        assert len(state.archive) == 4
        assert algorithm.asks == [2]
        assert algorithm.tells == [3]
        assert [len(request.candidate_ids) for request in evaluator.submitted] == [1, 3]


def test_over_budget_plan_stops_before_evaluating_without_truncating(
    checked_runtime: Any,
) -> None:
    evaluator = ScriptedEvaluator()
    optimizer = Optimizer(
        _sphere_problem(hard_max_fe=3),
        strategy=Direct(2, algorithm=_FixedCountAlgorithm(3)),
        initializer=Random(1, 1),
        termination=max_gen(10),
    )
    with checked_runtime(optimizer, seed=1, evaluator=evaluator) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.FINISHED
        state = runtime.optimizer.observation
        algorithm = runtime.optimizer.strategy.algorithm
        assert state.finish_reason == "hard_max_fe"
        assert state.fe == 1
        assert len(state.archive) == 1
        assert algorithm.asks == [2]
        assert algorithm.tells == []
        assert [len(request.candidate_ids) for request in evaluator.submitted] == [1]


def test_migration_of_external_prediction_gets_fresh_id_and_stays_out_of_main(
    checked_runtime: Any,
) -> None:
    problem = _sphere_problem()
    child = Optimizer(
        problem.derive(),
        strategy=Direct(1, algorithm=baseline_ga(problem)),
        initializer=Random(2, 2),
        termination=max_gen(4),
    )
    seen: dict[str, Any] = {}

    def action(target: Optimizer, step: int) -> None:
        if step != 2:
            return
        population = target.observation.population
        row = population.extract([0])
        row.update_array("x", np.array([[0.55, 0.66]]))
        row.update_array("f", np.array([[4.0]]))
        row.update_array("objective_source", np.array([1], dtype=np.uint8))
        row._data["id"][0] = 999
        row._run_token = None
        target_id = int(population.get_array("id")[1])
        seen["before"] = population.get_array("id").tolist()
        archive_before = target.observation.archive
        seen["archive_before"] = archive_before.get_array("id")[
            : len(archive_before)
        ].tolist()
        target.request(ReplaceInPopulation(ids=[target_id], rows=row))
        updated = target.observation.population
        seen["ids"] = updated.get_array("id").tolist()
        seen["x"] = updated.get_array("x").tolist()
        seen["sources"] = updated.get_array("objective_source").tolist()
        archive = target.observation.archive
        seen["archive_ids"] = archive.get_array("id")[: len(archive)].tolist()

    root = RelayOptimizer(child, action=action)
    with open_relay_runtime(root, problem, ScriptedEvaluator(), seed=1) as runtime:
        runtime.step()
        runtime.step()
        runtime.step()
    assert seen["before"] == [0, 1]
    assert seen["ids"][0] == 0
    assert seen["ids"][1] not in {0, 1, 999}
    assert seen["x"][1] == pytest.approx([0.55, 0.66])
    assert seen["sources"][1] == 1
    assert seen["archive_ids"] == seen["archive_before"]


def test_migration_rejects_an_existing_id_for_another_point(
    checked_runtime: Any,
) -> None:
    problem = _sphere_problem()
    child = Optimizer(
        problem.derive(),
        strategy=Direct(1, algorithm=baseline_ga(problem)),
        initializer=Random(2, 2),
        termination=max_gen(4),
    )
    seen: dict[str, Any] = {}

    def action(target: Optimizer, step: int) -> None:
        if step != 2:
            return
        population = target.observation.population
        row = population.extract([0])
        row.update_array("x", np.array([[0.55, 0.66]]))
        seen["before"] = population.get_array("id").tolist()
        try:
            target.request(
                ReplaceInPopulation(ids=[int(population.get_array("id")[1])], rows=row)
            )
        except ValidationError as error:
            seen["error"] = str(error)
        seen["after"] = target.observation.population.get_array("id").tolist()

    with open_relay_runtime(
        RelayOptimizer(child, action=action), problem, ScriptedEvaluator(), seed=1
    ) as runtime:
        runtime.step()
        runtime.step()
        runtime.step()
    assert "already names another point in the target population" in seen["error"]
    assert seen["after"] == seen["before"]


def test_migration_keeps_receiver_row_and_resolves_source_id(
    checked_runtime: Any,
) -> None:
    base = islands_sphere_problem()
    source = island_optimizer(base.derive(), [[0.2, 0.2], [0.5, 0.5]], generations=1)
    target = island_optimizer(base.derive(), [[0.2, 0.2], [0.8, 0.8]], generations=1)
    root = Islands(
        [source, target],
        problem=base,
        topology=[[0, 1], [0, 0]],
        migration_interval=1,
        migration_size=1,
    )
    with checked_runtime(root, seed=3) as runtime:
        runtime.run()
        target_observation = runtime.optimizer.islands[1].observation
        source_observation = runtime.optimizer.islands[0].observation
        source_id = int(source_observation.population.get_array("id")[0])
        target_ids = target_observation.population.get_array("id").tolist()
        assert target_ids == [2, 3]
        assert target_observation.population.get_array("x").round(6).tolist() == [
            [0.2, 0.2],
            [0.8, 0.8],
        ]
        assert target_observation.population.resolve([source_id]).tolist() == [2]
        assert target_observation.archive.resolve([source_id]).tolist() == [2]


def test_migration_recomputes_in_bounds_under_receiver_problem(
    checked_runtime: Any,
) -> None:
    base = islands_sphere_problem(lb=-5.0, ub=5.0)
    wide = base.derive(lb=[0.0, 0.0], ub=[5.0, 5.0])
    narrow = base.derive(lb=[0.0, 0.0], ub=[1.0, 1.0])
    source = island_optimizer(wide, [[1.5, 0.5], [1.2, 0.4]], generations=1)
    target = island_optimizer(narrow, [[0.8, 0.8], [0.3, 0.3]], generations=1)
    root = Islands(
        [source, target],
        problem=base,
        topology=[[0, 1], [0, 0]],
        migration_interval=1,
        migration_size=1,
    )
    with checked_runtime(root, seed=3) as runtime:
        runtime.run()
        island = runtime.optimizer.islands[1]
        observation = island.observation
        population_x = observation.population.get_array("x")
        population_inside = observation.population.get_array("in_bounds")
        outside = np.flatnonzero(~population_inside)
        assert len(outside) == 1
        assert np.any(population_x[outside] > 1.0, axis=1).all()
        archive_inside = observation.archive.get_array("in_bounds")
        assert not archive_inside.all()
        assert np.all(
            observation.pareto_archive.get_array("x") <= 1.0,
            axis=None,
        )
        result = runtime.result(island)
        assert result.x is not None and np.all(result.x <= 1.0)


@pytest.mark.parametrize(
    "action",
    [
        lambda problem: minimize(
            lambda x: float(x[0]),
            dim=1,
            lb=[0.0],
            ub=[1.0],
            fidelity=1,
            verbose=False,
        ),
        lambda problem: maximize(
            lambda x: float(x[0]),
            dim=1,
            lb=[0.0],
            ub=[1.0],
            fidelity=1,
            verbose=False,
        ),
        lambda problem: Problem(
            lambda x: float(x[0]),
            dim=1,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[0.0],
            ub=[1.0],
            fidelity=1,
        ),
        lambda problem: problem.derive(fidelity=1),
        lambda problem: EvaluationPlan.of([1], fidelity=1),
    ],
    ids=[
        "minimize",
        "maximize",
        "problem",
        "derive",
        "plan",
    ],
)
def test_fidelity_keyword_is_rejected_explicitly(action: Any) -> None:
    problem = _sphere_problem()
    with pytest.raises(ValidationError, match="fidelity"):
        action(problem)


def test_child_shortfall_keeps_received_row_evaluated_before_over_budget_plan(
    checked_runtime: Any,
) -> None:
    problem = _sphere_problem(hard_max_fe=4)
    child, _ = child_optimizer_and_strategy(problem)
    evaluator = ScriptedEvaluator()

    def action(target: Optimizer, step: int) -> None:
        if step == 2:
            target.receive([[0.4, 0.6]], target="population")

    root = RelayOptimizer(child, action=action, problem=_sphere_problem())
    with checked_runtime(root, seed=1, evaluator=evaluator) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        observation = runtime.optimizer.child.observation
    assert observation.finish_reason == "hard_max_fe"
    assert observation.step == 1
    assert observation.fe == 3
    archive_x = (
        observation.archive.get_array("x")[: len(observation.archive)].round(6).tolist()
    )
    population_x = (
        observation.population.get_array("x")[: len(observation.population)]
        .round(6)
        .tolist()
    )
    assert [0.4, 0.6] in archive_x
    assert [0.4, 0.6] in population_x
    assert [len(request.candidate_ids) for request in evaluator.submitted] == [2, 1]


def test_migration_duplicate_protects_receiver_row_and_merged_archive_keeps_alias(
    checked_runtime: Any,
) -> None:
    problem = _sphere_problem()
    child = Optimizer(
        problem.derive(),
        strategy=Direct(1, algorithm=baseline_ga(problem)),
        initializer=FixedInitializer([[0.2, 0.2], [0.8, 0.8]]),
        termination=max_gen(4),
    )
    seen: dict[str, Any] = {}

    def action(target: Optimizer, step: int) -> None:
        if step != 2:
            return
        population = target.observation.population
        assert population.get_array("x").round(6).tolist() == [
            [0.2, 0.2],
            [0.8, 0.8],
        ]
        source = population.extract([0, 1])
        source.update_array("x", np.array([[0.8, 0.8], [0.5, 0.5]]))
        source.update_array("f", np.array([[0.68], [0.5]]))
        source._run_token = None
        ids = population.get_array("id")[:2].tolist()
        target.request(ReplaceInPopulation(ids=ids, rows=source))
        updated = target.observation.population
        x = updated.get_array("x").round(6).tolist()
        assert x == [[0.5, 0.5], [0.8, 0.8]]
        updated_ids = updated.get_array("id").tolist()
        new_id = int(updated_ids[x.index([0.5, 0.5])])
        duplicate_source_id = new_id - 1
        receiver_id = int(updated_ids[x.index([0.8, 0.8])])
        assert receiver_id == ids[1]
        assert updated.resolve([duplicate_source_id]).tolist() == [receiver_id]
        archive = target.observation.archive
        assert archive.resolve([duplicate_source_id]).tolist() == [receiver_id]
        extracted = archive.extract(np.arange(len(archive), dtype=np.intp))
        assert extracted.resolve([duplicate_source_id]).tolist() == [receiver_id]
        empty = extracted.empty_like(capacity=len(archive))
        empty._extend_internal(extracted, preserve_ids=True)
        assert empty.resolve([duplicate_source_id]).tolist() == [receiver_id]
        seen["duplicate_source_id"] = duplicate_source_id
        seen["receiver_id"] = receiver_id

    first = Optimizer(
        problem.derive(),
        strategy=Direct(1, algorithm=baseline_ga(problem)),
        initializer=FixedInitializer([[0.1, 0.1], [0.9, 0.9]]),
        termination=max_gen(1),
    )
    root = ParentOptimizer(first, RelayOptimizer(child, action=action), problem=problem)
    with checked_runtime(root, seed=1, evaluator=ScriptedEvaluator()) as runtime:
        runtime.run()
        assert runtime.result().archive.resolve(
            [seen["duplicate_source_id"]]
        ).tolist() == [seen["receiver_id"]]


def test_migration_rejects_rows_from_another_run(checked_runtime: Any) -> None:
    problem = _sphere_problem()
    child = Optimizer(
        problem.derive(),
        strategy=Direct(1, algorithm=baseline_ga(problem)),
        initializer=FixedInitializer([[0.2, 0.2], [0.8, 0.8]]),
        termination=max_gen(4),
    )
    seen: dict[str, Any] = {}

    def action(target: Optimizer, step: int) -> None:
        if step != 2:
            return
        population = target.observation.population
        source = population.extract([0])
        source.update_array("x", np.array([[0.5, 0.5]]))
        source._run_token = object()
        seen["before"] = population.get_array("id").tolist()
        try:
            target.request(
                ReplaceInPopulation(
                    ids=[int(population.get_array("id")[0])], rows=source
                )
            )
        except ValidationError as error:
            seen["error"] = str(error)
        seen["after"] = target.observation.population.get_array("id").tolist()

    root = RelayOptimizer(child, action=action, problem=problem)
    with checked_runtime(root, seed=1, evaluator=ScriptedEvaluator()) as runtime:
        runtime.run()
    assert "another run" in seen["error"]
    assert seen["after"] == seen["before"]


def test_repeated_migration_rebinds_the_source_alias_to_the_current_row(
    checked_runtime: Any,
) -> None:
    problem = _sphere_problem()
    child = Optimizer(
        problem.derive(),
        strategy=Direct(1, algorithm=baseline_ga(problem)),
        initializer=FixedInitializer([[0.2, 0.2], [0.8, 0.8]]),
        termination=max_gen(4),
    )
    seen: dict[str, Any] = {}

    def migrated(
        population: Any, row: int, x: list[float], value: float, identifier: int
    ) -> Any:
        source = population.extract([row])
        source.update_array("x", np.array([x], dtype=float))
        source.update_array("f", np.array([[value]]))
        source.update_array("objective_source", np.array([0], dtype=np.uint8))
        source._data["id"][0] = identifier
        return source

    def action(target: Optimizer, step: int) -> None:
        if step != 2:
            return
        population = target.observation.population
        ids = population.get_array("id").tolist()
        target.request(
            ReplaceInPopulation(
                ids=[ids[0]], rows=migrated(population, 0, [0.2, 0.2], 0.08, 50)
            )
        )
        population = target.observation.population
        target.request(
            ReplaceInPopulation(
                ids=[ids[0]], rows=migrated(population, 0, [0.6, 0.6], 0.72, 60)
            )
        )
        population = target.observation.population
        target.request(
            ReplaceInPopulation(
                ids=[ids[1]], rows=migrated(population, 1, [0.2, 0.2], 0.08, 70)
            )
        )
        population = target.observation.population
        target.request(
            ReplaceInPopulation(
                ids=[int(population.get_array("id")[1])],
                rows=migrated(population, 1, [0.2, 0.2], 0.08, 50),
            )
        )
        updated = target.observation.population
        seen["ids"] = updated.get_array("id").tolist()
        seen["population_resolved"] = updated.resolve([50]).tolist()
        seen["archive_resolved"] = target.observation.archive.resolve([50]).tolist()

    root = RelayOptimizer(child, action=action, problem=problem)
    with checked_runtime(root, seed=1, evaluator=ScriptedEvaluator()) as runtime:
        for _ in range(3):
            runtime.step()
    assert seen["ids"] == [60, 70]
    assert seen["population_resolved"] == [70]
    assert seen["archive_resolved"] == [0]


def test_two_migrated_rows_with_one_point_keep_the_archived_row_and_both_aliases(
    checked_runtime: Any,
) -> None:
    problem = _sphere_problem()
    child = Optimizer(
        problem.derive(),
        strategy=Direct(1, algorithm=baseline_ga(problem)),
        initializer=FixedInitializer([[0.2, 0.2], [0.8, 0.8]]),
        termination=max_gen(4),
    )
    seen: dict[str, Any] = {}

    def migrated(
        population: Any, row: int, x: list[float], value: float, identifier: int
    ) -> Any:
        source = population.extract([row])
        source.update_array("x", np.array([x], dtype=float))
        source.update_array("f", np.array([[value]]))
        source.update_array("objective_source", np.array([0], dtype=np.uint8))
        source._data["id"][0] = identifier
        return source

    def action(target: Optimizer, step: int) -> None:
        if step != 2:
            return
        population = target.observation.population
        ids = population.get_array("id").tolist()
        target.request(
            ReplaceInPopulation(
                ids=[ids[0]], rows=migrated(population, 0, [0.6, 0.6], 0.72, 60)
            )
        )
        population = target.observation.population
        source = population.extract([0, 1])
        source.update_array("x", np.array([[0.2, 0.2], [0.2, 0.2]]))
        source.update_array("f", np.array([[0.08], [0.08]]))
        source.update_array("objective_source", np.array([0, 0], dtype=np.uint8))
        source._data["id"][:] = np.array([50, 51], dtype=np.int64)
        target.request(
            ReplaceInPopulation(
                ids=population.get_array("id").tolist(),
                rows=source,
            )
        )
        updated = target.observation.population
        archive = target.observation.archive
        seen["archive_ids"] = archive.get_array("id")[: len(archive)].tolist()
        seen["archive_resolved"] = archive.resolve([50, 51]).tolist()
        seen["population_resolved"] = updated.resolve([50, 51]).tolist()

    root = RelayOptimizer(child, action=action, problem=problem)
    with checked_runtime(root, seed=1, evaluator=ScriptedEvaluator()) as runtime:
        for _ in range(3):
            runtime.step()
    assert seen["archive_ids"] == [0, 1, 60]
    assert seen["archive_resolved"] == [0, 0]
    assert seen["population_resolved"] == [50, 50]


@pytest.mark.parametrize(
    "near_x", [-0.0, 1e-17], ids=["signed-zero", "within-tolerance"]
)
def test_migration_uses_archive_same_point_for_repeated_alias(
    near_x: float, checked_runtime: Any
) -> None:
    problem = _sphere_problem()
    child = Optimizer(
        problem.derive(),
        strategy=Direct(1, algorithm=baseline_ga(problem)),
        initializer=FixedInitializer([[0.0, 0.5], [0.8, 0.8]]),
        termination=max_gen(4),
    )
    seen: dict[str, Any] = {}

    def migrated(
        population: Any, row: int, x: list[float], value: float, identifier: int
    ) -> Any:
        source = population.extract([row])
        source.update_array("x", np.array([x], dtype=float))
        source.update_array("f", np.array([[value]]))
        source.update_array("objective_source", np.array([0], dtype=np.uint8))
        source._data["id"][0] = identifier
        return source

    def action(target: Optimizer, step: int) -> None:
        if step != 2:
            return
        population = target.observation.population
        ids = population.get_array("id").tolist()
        target.request(
            ReplaceInPopulation(
                ids=[ids[0]],
                rows=migrated(population, 0, [0.9, 0.9], 0.81, 70),
            )
        )
        population = target.observation.population
        target.request(
            ReplaceInPopulation(
                ids=[int(population.get_array("id")[1])],
                rows=migrated(population, 0, [near_x, 0.5], 0.25, 50),
            )
        )
        population = target.observation.population
        row = population.get_array("id").tolist().index(50)
        target.request(
            ReplaceInPopulation(
                ids=[50],
                rows=migrated(population, row, [near_x, 0.5], 0.25, 50),
            )
        )
        archive = target.observation.archive
        seen["archive"] = archive.resolve([50]).tolist()
        seen["archive_ids"] = archive.get_array("id")[: len(archive)].tolist()
        seen["population"] = target.observation.population.resolve([50]).tolist()

    root = RelayOptimizer(child, action=action, problem=problem)
    with checked_runtime(root, seed=1, evaluator=ScriptedEvaluator()) as runtime:
        for _ in range(3):
            runtime.step()
    assert seen["archive"] == [0]
    assert 50 not in seen["archive_ids"]
    assert seen["population"] == [50]


@pytest.mark.parametrize(
    "near_x", [-0.0, 1e-17], ids=["signed-zero", "within-tolerance"]
)
def test_migration_matches_receiver_point_within_archive_tolerance(
    near_x: float, checked_runtime: Any
) -> None:
    problem = _sphere_problem()
    child = Optimizer(
        problem.derive(),
        strategy=Direct(1, algorithm=baseline_ga(problem)),
        initializer=FixedInitializer([[0.0, 0.5], [0.8, 0.8]]),
        termination=max_gen(4),
    )
    seen: dict[str, Any] = {}

    def action(target: Optimizer, step: int) -> None:
        if step != 2:
            return
        population = target.observation.population
        ids = population.get_array("id").tolist()
        source = population.extract([0])
        source.update_array("x", np.array([[near_x, 0.5]]))
        source.update_array("f", np.array([[0.25]]))
        source.update_array("objective_source", np.array([0], dtype=np.uint8))
        source._data["id"][0] = 50
        target.request(ReplaceInPopulation(ids=[ids[1]], rows=source))
        updated = target.observation.population
        archive = target.observation.archive
        seen["population_ids"] = updated.get_array("id").tolist()
        seen["population_resolved"] = updated.resolve([50]).tolist()
        seen["archive_ids"] = archive.get_array("id")[: len(archive)].tolist()
        seen["archive_resolved"] = archive.resolve([50]).tolist()

    root = RelayOptimizer(child, action=action, problem=problem)
    with checked_runtime(root, seed=1, evaluator=ScriptedEvaluator()) as runtime:
        for _ in range(3):
            runtime.step()
    assert seen["population_ids"] == [0, 1]
    assert seen["population_resolved"] == [0]
    assert seen["archive_resolved"] == [0]
    assert 50 not in seen["archive_ids"]


def test_migration_with_duplicate_receiver_rows_replaces_the_free_row(
    checked_runtime: Any,
) -> None:
    problem = _sphere_problem()
    child = Optimizer(
        problem.derive(),
        strategy=Direct(1, algorithm=baseline_ga(problem)),
        initializer=FixedInitializer([[0.2, 0.2], [0.8, 0.8]]),
        termination=max_gen(5),
    )
    seen: dict[str, Any] = {}

    def action(target: Optimizer, step: int) -> None:
        if step == 2:
            target.receive([[0.2, 0.2]], target="population")
            return
        if step != 3:
            return
        population = target.observation.population
        ids = population.get_array("id").tolist()
        assert len(ids) == 3
        duplicate_ids = [
            int(cid)
            for cid in ids
            if np.allclose(population.get_array("x")[ids.index(int(cid))], [0.2, 0.2])
        ]
        assert len(duplicate_ids) == 2
        first, second = duplicate_ids
        source = population.extract([ids.index(first), ids.index(second)])
        source.update_array("x", np.array([[0.2, 0.2], [0.5, 0.5]]))
        source.update_array("f", np.array([[0.08], [0.25]]))
        source.update_array("objective_source", np.array([0, 0], dtype=np.uint8))
        source._data["id"][:] = np.array([second, 60], dtype=np.int64)
        target.request(ReplaceInPopulation(ids=[first, second], rows=source))
        updated = target.observation.population
        seen["ids"] = updated.get_array("id").tolist()
        seen["x"] = updated.get_array("x").round(6).tolist()

    root = RelayOptimizer(child, action=action, problem=problem)
    with checked_runtime(root, seed=1, evaluator=ScriptedEvaluator()) as runtime:
        for _ in range(4):
            runtime.step()
    assert seen["ids"][0] == 60
    assert 0 not in seen["ids"]
    assert seen["ids"].count(seen["ids"][1]) == 1
    assert [0.5, 0.5] in seen["x"]
    assert seen["x"].count([0.2, 0.2]) == 1


def test_fidelity_planners_take_positional_and_keyword_levels() -> None:
    candidates = Population(
        [
            PopulationAttribute("x", np.float64, (1,), np.nan),
            PopulationAttribute("f", np.float64, (1,), np.nan),
            PopulationAttribute("id", np.int64, (), -1),
        ],
        2,
    )
    candidates._extend_internal(
        {
            "x": np.array([[0.1], [0.2]]),
            "f": np.ones((2, 1)),
            "id": np.array([3, 5], dtype=np.int64),
        },
        preserve_ids=True,
    )
    plan = Fidelity(1).plan(candidates, None)
    assert plan.requests[0].fidelity == 1
    keyword_plan = Fidelity(fidelity=1).plan(candidates, None)
    assert keyword_plan.requests[0].fidelity == 1
    promotion = FidelityPromotion(0, 1, promotion_count=1).plan(candidates, None)
    assert promotion.completion_rule == "fidelity_promotion"
    assert promotion.requests[0].fidelity == 0
    assert promotion.requests[0].metadata["next_fidelity"] == 1
    keyword_promotion = FidelityPromotion(
        fidelity=0, next_fidelity=1, promotion_count=1
    ).plan(candidates, None)
    assert keyword_promotion.completion_rule == "fidelity_promotion"
    assert keyword_promotion.requests[0].fidelity == 0
    assert keyword_promotion.requests[0].metadata["next_fidelity"] == 1


@contextmanager
def _failed_alternating_run(
    checked_runtime: Any,
    *,
    hard_max_fe: int,
    retry_rows: list[list[float]],
    max_pending: int = 2,
):
    fail = [False]
    tells: list[dict[str, Any]] = []
    calls = {"n": 0}

    def objective(x: Any) -> float:
        calls["n"] += 1
        return float(np.sum(np.asarray(x, dtype=float) ** 2) + calls["n"] * 1e-3)

    optimizer, selection = _alternating_optimizer(
        objective,
        fail=fail,
        tells=tells,
        retry_rows=retry_rows,
        hard_max_fe=hard_max_fe,
    )
    evaluator = attach_limits(ScriptedEvaluator(), max_pending=max_pending)
    with checked_runtime(optimizer, seed=1, evaluator=evaluator) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        fail[0] = True
        with pytest.raises(RuntimeError, match="application failed"):
            runtime.step()
        selection["value"] = 1
        yield runtime, tells, evaluator


def test_changed_retry_over_budget_stops_before_issuing_chunks_without_telling(
    checked_runtime: Any,
) -> None:
    with _failed_alternating_run(
        checked_runtime,
        hard_max_fe=5,
        retry_rows=[[0.9, 0.9], [0.7, 0.8]],
    ) as (runtime, tells, evaluator):
        submitted = len(evaluator.submitted)
        status = runtime.step()
        assert status is StepStatus.FINISHED
        observation = runtime.optimizer.observation
        assert observation.finish_reason == "hard_max_fe"
        assert observation.fe == 4
        assert len(evaluator.submitted) == submitted
        assert tells == []
        archive_x = (
            observation.archive.get_array("x")[: len(observation.archive)]
            .round(6)
            .tolist()
        )
        assert [0.2, 0.3] in archive_x
        assert [0.4, 0.5] in archive_x
        assert [0.9, 0.9] not in archive_x


def test_changed_retry_with_room_evaluates_both_and_tells_both(
    checked_runtime: Any,
) -> None:
    with _failed_alternating_run(
        checked_runtime,
        hard_max_fe=6,
        retry_rows=[[0.9, 0.9], [0.7, 0.8]],
    ) as (runtime, tells, _):
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimizer.observation.fe == 6
        assert len(tells) == 1
        assert tells[0]["x"] == [[0.9, 0.9], [0.7, 0.8]]


def test_partial_adoption_with_no_remaining_budget_recovers_without_telling(
    checked_runtime: Any,
) -> None:
    with _failed_alternating_run(
        checked_runtime,
        hard_max_fe=4,
        retry_rows=[[0.2, 0.3], [0.7, 0.8]],
    ) as (runtime, tells, evaluator):
        submitted = len(evaluator.submitted)
        status = runtime.step()
        assert status is StepStatus.FINISHED
        observation = runtime.optimizer.observation
        assert observation.finish_reason == "hard_max_fe"
        assert observation.fe == 4
        assert len(evaluator.submitted) == submitted
        assert tells == []
        archive_x = (
            observation.archive.get_array("x")[: len(observation.archive)]
            .round(6)
            .tolist()
        )
        assert [0.2, 0.3] in archive_x
        assert [0.4, 0.5] in archive_x


@pytest.mark.parametrize("action", ["returned", "written"])
def test_initializer_prediction_cannot_enter_the_main_archive(
    action: str, checked_runtime: Any
) -> None:
    entries = {"x": np.array([[0.2, 0.2]]), "f": np.array([[-99.0]])}
    code = np.array([1], dtype=np.uint8)

    class ReturningPrediction(FixedInitializer):
        def initial_candidates(
            self, population: Any, archive: Any, *, limit: int | None
        ) -> Any:
            candidates = super().initial_candidates(population, archive, limit=limit)
            candidates.update_array("x", np.array([[0.2, 0.2]]))
            candidates.update_array("f", np.array([[-99.0]]))
            candidates.update_array("objective_source", code)
            return candidates

    class WritingPrediction(FixedInitializer):
        def initial_candidates(
            self, population: Any, archive: Any, *, limit: int | None
        ) -> Any:
            del limit
            archive.extend({**entries, "objective_source": code})
            return population.empty_like()

    initializer = (
        ReturningPrediction([[0.2, 0.2]])
        if action == "returned"
        else WritingPrediction([[0.2, 0.2]])
    )
    problem = _sphere_problem()
    optimizer = Optimizer(
        problem,
        strategy=Direct(1, algorithm=baseline_ga(problem)),
        initializer=initializer,
        termination=max_gen(0),
    )
    with checked_runtime(optimizer, seed=1) as runtime:
        with pytest.raises(ValidationError, match="true evaluations"):
            runtime.step()
        assert len(runtime.optimizer.observation.archive) == 0


def test_identical_points_keep_the_first_delivered_request_value(
    checked_runtime: Any,
) -> None:
    problem = _sphere_problem()
    calls = {"n": 0}

    def objective(x: Any) -> float:
        calls["n"] += 1
        return float(np.sum(np.asarray(x, dtype=float) ** 2) + calls["n"] * 1e-3)

    problem = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0, 0.0],
        ub=[1.0, 1.0],
    )
    optimizer = Optimizer(
        problem,
        strategy=Direct(1, algorithm=baseline_ga(problem)),
        initializer=FixedInitializer([[0.2, 0.2], [0.2, 0.2]]),
        termination=max_gen(0),
    )
    evaluator = attach_limits(ScriptedEvaluator(), max_pending=2)
    evaluator.delays = {1: 2}
    with (
        pytest.warns(
            RuntimeWarning, match=r"archive and result\(\) keep the first value"
        ),
        checked_runtime(optimizer, seed=1, evaluator=evaluator) as runtime,
    ):
        runtime.run()
        archive = runtime.optimizer.observation.archive
        values = archive.get_array("f")[: len(archive)].ravel().tolist()
        assert len(values) == 1
        assert values[0] == pytest.approx(0.08 + 1e-3)
        result = runtime.result()
        assert result.f == pytest.approx([0.08 + 1e-3])


def test_migrated_rows_recompute_violation_under_the_receiver(
    checked_runtime: Any,
) -> None:
    constraint = InequalityConstraint(lambda x: float(x[0] - 0.5))

    def objective(x: Any) -> float:
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    problem = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0, 0.0],
        ub=[1.0, 1.0],
        constraints=[constraint],
    )

    def source_aggregator(violations: Any, x: Any, g: Any) -> Any:
        return 5.0 * np.sum(violations, axis=1)

    def receiver_aggregator(violations: Any, x: Any, g: Any) -> Any:
        return 2.0 * np.sum(violations, axis=1)

    source = Optimizer(
        problem.derive(),
        strategy=FixedStrategy(n=1),
        initializer=FixedInitializer([[0.8, 0.2], [0.9, 0.4]]),
        termination=max_gen(1),
        violation_aggregator=source_aggregator,
    )
    target = Optimizer(
        problem.derive(),
        strategy=FixedStrategy(n=1),
        initializer=FixedInitializer([[0.1, 0.2], [0.2, 0.3]]),
        termination=max_gen(1),
        violation_aggregator=receiver_aggregator,
    )
    root = Islands(
        [source, target],
        problem=problem,
        topology=[[0, 1], [0, 0]],
        migration_interval=1,
        migration_size=1,
    )
    with checked_runtime(root, seed=3) as runtime:
        runtime.run()
        observation = runtime.optimizer.islands[1].observation
        found = 0
        for collection in (observation.population, observation.archive):
            x = collection.get_array("x").round(6).tolist()
            if [0.8, 0.2] not in x:
                continue
            found += 1
            row = x.index([0.8, 0.2])
            cv = float(collection.get_array("cv")[row])
            g = float(collection.get_array("g")[row][0])
            assert cv == pytest.approx(2.0 * max(g, 0.0))
        assert found >= 1


@pytest.mark.parametrize(
    "near_x", [-0.0, 1e-17], ids=["signed-zero", "within-tolerance"]
)
def test_merged_result_uses_archive_tolerance_for_points_from_different_islands(
    near_x: float, checked_runtime: Any
) -> None:
    problem = islands_sphere_problem()
    first = island_optimizer(problem.derive(), [[0.0, 0.5]], generations=0)
    other_rows = [[near_x, 0.5]] + [[0.1 + 0.02 * index, 0.5] for index in range(31)]
    second = island_optimizer(problem.derive(), other_rows, generations=0)
    root = Islands([first, second], problem=problem, migration_interval=0)
    with checked_runtime(root, seed=1) as runtime:
        runtime.run()
        result = runtime.result()
    assert len(result.archive) == 32
    np.testing.assert_array_equal(
        result.archive.get_array("x")[: len(result.archive)][0], [0.0, 0.5]
    )
    assert float(result.archive.get_array("f")[0][0]) == pytest.approx(0.25)


@pytest.mark.parametrize(
    ("first_x", "near_x", "direction"),
    [(-1e-33, 1e-16, 1.0), (1e-33, -1e-16, -1.0)],
    ids=["positive-side", "negative-side"],
)
def test_merged_result_keeps_tolerance_match_after_subtraction_cancellation(
    first_x: float, near_x: float, direction: float, checked_runtime: Any
) -> None:
    problem = islands_sphere_problem()
    first = island_optimizer(problem.derive(), [[first_x, 0.5]], generations=0)
    other_rows = [[near_x, 0.5]] + [
        [direction * (0.1 + 0.02 * index), 0.5] for index in range(31)
    ]
    second = island_optimizer(problem.derive(), other_rows, generations=0)
    root = Islands([first, second], problem=problem, migration_interval=0)
    with checked_runtime(root, seed=1) as runtime:
        runtime.run()
        result = runtime.result()
    assert len(result.archive) == 32
    np.testing.assert_array_equal(
        result.archive.get_array("x")[: len(result.archive)][0], [first_x, 0.5]
    )
    assert result.archive.resolve([1]).tolist() == [0]


def test_migrated_duplicate_keeps_its_alias_in_the_pareto_archive(
    checked_runtime: Any,
) -> None:
    problem = _sphere_problem()
    child = Optimizer(
        problem.derive(),
        strategy=Direct(1, algorithm=baseline_ga(problem)),
        initializer=FixedInitializer([[0.2, 0.2], [0.8, 0.8]]),
        termination=max_gen(4),
    )
    seen: dict[str, Any] = {}

    def action(target: Optimizer, step: int) -> None:
        if step != 2:
            return
        population = target.observation.population
        source = population.extract([0])
        source.update_array("f", np.array([[0.08]]))
        source.update_array("objective_source", np.array([0], dtype=np.uint8))
        source._data["id"][0] = 50
        target.request(
            ReplaceInPopulation(ids=[int(population.get_array("id")[1])], rows=source)
        )
        observation = target.observation
        seen["archive_ids"] = observation.archive.get_array("id")[
            : len(observation.archive)
        ].tolist()
        seen["archive_resolved"] = observation.archive.resolve([50]).tolist()
        seen["pareto_ids"] = observation.pareto_archive.get_array("id")[
            : len(observation.pareto_archive)
        ].tolist()
        seen["pareto_resolved"] = observation.pareto_archive.resolve([50]).tolist()

    root = RelayOptimizer(child, action=action, problem=problem)
    with checked_runtime(root, seed=1, evaluator=ScriptedEvaluator()) as runtime:
        for _ in range(3):
            runtime.step()
    assert 50 not in seen["archive_ids"]
    assert 50 not in seen["pareto_ids"]
    assert seen["archive_resolved"] == [0]
    assert seen["pareto_resolved"] == [0]


def test_migration_refreshes_present_ids_of_a_row_after_archive_id_rewrite(
    monkeypatch: pytest.MonkeyPatch, checked_runtime: Any
) -> None:
    problem = _sphere_problem()
    child = Optimizer(
        problem.derive(),
        strategy=Direct(1, algorithm=baseline_ga(problem)),
        initializer=FixedInitializer([[0.2, 0.2], [0.8, 0.8]]),
        termination=max_gen(4),
    )
    original = Population._load_present_ids
    recordings: list[tuple[int, frozenset[int]]] = []
    active = [False]

    def record_load(population: Population) -> None:
        original(population)
        if active[0] and len(population) == 1 and "id" in population.schema:
            identifier = int(population.get_array("id")[0])
            recordings.append((identifier, frozenset(population._present_ids)))

    monkeypatch.setattr(Population, "_load_present_ids", record_load)

    def action(target: Optimizer, step: int) -> None:
        if step != 2:
            return
        population = target.observation.population
        source = population.extract([0])
        source.update_array("f", np.array([[0.08]]))
        source.update_array("objective_source", np.array([0], dtype=np.uint8))
        source._data["id"][0] = 50
        active[0] = True
        try:
            target.request(
                ReplaceInPopulation(
                    ids=[int(population.get_array("id")[1])], rows=source
                )
            )
        finally:
            active[0] = False

    root = RelayOptimizer(child, action=action, problem=problem)
    with checked_runtime(root, seed=1, evaluator=ScriptedEvaluator()) as runtime:
        for _ in range(3):
            runtime.step()
    assert (0, frozenset({0})) in recordings
    assert recordings[-1] == (0, frozenset({0}))


def test_merged_result_deduplicates_points_and_keeps_aliases(
    checked_runtime: Any,
) -> None:
    calls = {"n": 0}

    def objective(x: Any) -> float:
        calls["n"] += 1
        return float(np.sum(np.asarray(x, dtype=float) ** 2)) + calls["n"] * 1e-3

    problem = islands_sphere_problem(func=objective)
    source = island_optimizer(problem.derive(), [[0.2, 0.2], [0.5, 0.5]], generations=1)
    target = island_optimizer(problem.derive(), [[0.2, 0.2], [0.8, 0.8]], generations=1)
    root = Islands(
        [source, target],
        problem=problem,
        topology=[[0, 1], [0, 0]],
        migration_interval=1,
        migration_size=1,
    )
    with checked_runtime(root, seed=3) as runtime:
        runtime.run()
        source_archive = runtime.optimizer.islands[0].observation.archive
        target_archive = runtime.optimizer.islands[1].observation.archive
        source_x = source_archive.get_array("x").round(6).tolist()
        target_x = target_archive.get_array("x").round(6).tolist()
        source_id = int(source_archive.get_array("id")[source_x.index([0.2, 0.2])])
        target_id = int(target_archive.get_array("id")[target_x.index([0.2, 0.2])])
        source_f = float(source_archive.get_array("f")[source_x.index([0.2, 0.2])][0])
        target_f = float(target_archive.get_array("f")[target_x.index([0.2, 0.2])][0])
        assert source_f != target_f
        result = runtime.result()
        archived_x = result.archive.get_array("x").round(6).tolist()
        assert archived_x.count([0.2, 0.2]) == 1
        resolved = result.archive.resolve([source_id, target_id]).tolist()
        assert resolved[0] == resolved[1]
        assert resolved[0] in result.archive.get_array("id").tolist()
        assert result.archive.get_array("f")[archived_x.index([0.2, 0.2])][
            0
        ] == pytest.approx(source_f)


def test_mixed_retry_orders_recovered_and_adopted_rows_by_receipt(
    checked_runtime: Any,
) -> None:
    fail = [False]
    tells: list[dict[str, Any]] = []

    def objective(x: Any) -> float:
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    class DelayedSecondChunk(ScriptedEvaluator):
        def submit(self, request: Any, problem: Any) -> Any:
            handle = super().submit(request, problem)
            if len(self.submitted) == 4:
                self.delays[int(request.request_id)] = 4
            return handle

    optimizer, selection = _alternating_optimizer(
        objective,
        fail=fail,
        tells=tells,
        first_rows=[[0.2, 0.3], [0.2, 0.3]],
        retry_rows=[[0.2, 0.3], [0.7, 0.8]],
    )
    evaluator = attach_limits(DelayedSecondChunk(), max_pending=2)
    with checked_runtime(optimizer, seed=1, evaluator=evaluator) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        fail[0] = True
        for _ in range(20):
            try:
                status = runtime.step()
            except RuntimeError as error:
                assert "application failed" in str(error)
                break
            assert status is StepStatus.WAITING
        else:
            pytest.fail("the failed application did not occur")
        selection["value"] = 1
        for _ in range(20):
            if runtime.step() is StepStatus.ADVANCED:
                break
        else:
            pytest.fail("the retry did not advance")
        assert len(tells) == 1
        told = tells[0]
        assert told["x"] == [[0.2, 0.3], [0.7, 0.8]]
        archive = runtime.optimizer.observation.archive
        archive_x = archive.get_array("x")[: len(archive)].round(6).tolist()
        archive_ids = archive.get_array("id")[: len(archive)].tolist()
        first_received = archive_ids[archive_x.index([0.2, 0.3])]
        assert first_received == told["ids"][0]


def test_initializer_predicted_constraint_cannot_enter_the_main_archive(
    checked_runtime: Any,
) -> None:
    class WritingPredictedConstraint(FixedInitializer):
        def initial_candidates(
            self, population: Any, archive: Any, *, limit: int | None
        ) -> Any:
            del limit
            archive.extend(
                {
                    "x": np.array([[0.2, 0.2]]),
                    "f": np.array([[1.0]]),
                    "g": np.array([[0.0]]),
                    "cv": np.array([0.0]),
                    "_constraint_source": np.array([1], dtype=np.uint8),
                }
            )
            return population.empty_like()

    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0, 0.0],
        ub=[1.0, 1.0],
        constraints=[InequalityConstraint(lambda x: float(x[0]))],
    )
    optimizer = Optimizer(
        problem,
        strategy=Direct(1, algorithm=baseline_ga(problem)),
        initializer=WritingPredictedConstraint([[0.2, 0.2]]),
        termination=max_gen(0),
    )
    with checked_runtime(optimizer, seed=1) as runtime:
        with pytest.raises(
            ValidationError, match="constraint values must come from true evaluations"
        ):
            runtime.step()
        assert len(runtime.optimizer.observation.archive) == 0


def test_migration_assigns_fresh_id_to_same_run_row_with_unassigned_id(
    checked_runtime: Any,
) -> None:
    problem = _sphere_problem()
    child = Optimizer(
        problem.derive(),
        strategy=Direct(1, algorithm=baseline_ga(problem)),
        initializer=Random(2, 2),
        termination=max_gen(4),
    )
    seen: dict[str, Any] = {}

    def action(target: Optimizer, step: int) -> None:
        if step != 2:
            return
        population = target.observation.population
        seen["old_ids"] = population.get_array("id").tolist()
        source = population.extract([0])
        source.update_array("x", np.array([[0.55, 0.66]]))
        source.update_array("f", np.array([[4.0]]))
        source.update_array("objective_source", np.array([0], dtype=np.uint8))
        source._data["id"][0] = -1
        target_id = int(population.get_array("id")[1])
        target.request(ReplaceInPopulation(ids=[target_id], rows=source))
        updated = target.observation.population
        archive = target.observation.archive
        seen["ids"] = updated.get_array("id").tolist()
        seen["archive_ids"] = archive.get_array("id")[: len(archive)].tolist()
        seen["archive_x"] = archive.get_array("x")[: len(archive)].round(6).tolist()

    root = RelayOptimizer(child, action=action)
    with open_relay_runtime(root, problem, ScriptedEvaluator(), seed=1) as runtime:
        runtime.step()
        runtime.step()
        runtime.step()

    assert -1 not in seen["ids"]
    assert len(set(seen["ids"])) == len(seen["ids"])
    fresh = [
        identifier for identifier in seen["ids"] if identifier not in seen["old_ids"]
    ]
    assert len(fresh) == 1
    assert fresh[0] in seen["archive_ids"]
    archived_row = seen["archive_ids"].index(fresh[0])
    assert seen["archive_x"][archived_row] == pytest.approx([0.55, 0.66])


def test_migration_compares_sequence_elements_and_unhashable_objects(
    checked_runtime: Any,
) -> None:
    problem = long_sequence_problem()
    child = Optimizer(
        problem.derive(),
        strategy=Direct(1, algorithm=sequence_genome_algorithm(problem)),
        initializer=Genome(2, 2),
        termination=max_gen(4),
    )
    seen: dict[str, Any] = {}

    def action(target: Optimizer, step: int) -> None:
        if step != 2:
            return
        population = target.observation.population
        source = population.extract(np.empty(0, dtype=np.intp))
        source._extend_internal(
            {
                "genomes": VariableLengthBatch(
                    [
                        (np.int64(1), np.int64(2)),
                        (np.int64(3), {"marker": 1}),
                    ]
                ),
                "f": np.array([[1.0], [2.0]]),
                "g": np.empty((2, 0)),
                "cv": np.array([0.0, 0.0]),
                "id": np.array([100, 101], dtype=np.int64),
                "objective_source": np.array([1, 1], dtype=np.uint8),
            },
            preserve_ids=True,
        )
        ids = population.get_array("id").tolist()
        target.request(ReplaceInPopulation(ids=ids, rows=source))
        updated = target.observation.population
        seen["ids"] = updated.get_array("id").tolist()
        rows = updated.extract(np.arange(len(updated), dtype=np.intp))
        seen["sequences"] = list(rows.genomes.sequences)

    class MigratingRelay(RelayOptimizer):
        def propose(self, population, archive, pareto_archive, *, limit):
            if self.progress.step == 2:
                action(self.child, self.progress.step)
                return Proposal(candidates=population.empty_like())
            return super().propose(population, archive, pareto_archive, limit=limit)

    root = MigratingRelay(child, action=action)
    with open_relay_runtime(root, problem, ScriptedEvaluator(), seed=1) as runtime:
        runtime.step()
        runtime.step()
        runtime.step()

    assert seen["ids"] == [100, 101]
    assert seen["sequences"][0] == (np.int64(1), np.int64(2))
    assert seen["sequences"][1] == (np.int64(3), {"marker": 1})


def test_migration_rejects_reusing_an_archived_id_for_another_point(
    checked_runtime: Any,
) -> None:
    problem = _sphere_problem()
    child = Optimizer(
        problem.derive(),
        strategy=Direct(1, algorithm=baseline_ga(problem)),
        initializer=Random(2, 2),
        termination=max_gen(4),
    )
    seen: dict[str, Any] = {}

    def migrated_row(
        population: Any, row: int, x: list[float], value: float, identifier: int
    ) -> Any:
        source = population.extract([row])
        source.update_array("x", np.array([x], dtype=float))
        source.update_array("f", np.array([[value]]))
        source.update_array("objective_source", np.array([0], dtype=np.uint8))
        source._data["id"][0] = identifier
        return source

    def action(target: Optimizer, step: int) -> None:
        if step != 2:
            return
        population = target.observation.population
        ids = population.get_array("id").tolist()
        target.request(
            ReplaceInPopulation(
                ids=[ids[1]],
                rows=migrated_row(population, 0, [0.55, 0.66], 4.0, 50),
            )
        )
        population = target.observation.population
        target.request(
            ReplaceInPopulation(
                ids=[50],
                rows=migrated_row(population, 0, [0.6, 0.7], 5.0, 60),
            )
        )
        population = target.observation.population
        try:
            target.request(
                ReplaceInPopulation(
                    ids=[ids[0]],
                    rows=migrated_row(population, 1, [0.77, 0.88], 6.0, 50),
                )
            )
        except ValidationError as error:
            seen["error"] = str(error)
        seen["ids"] = target.observation.population.get_array("id").tolist()

    root = RelayOptimizer(child, action=action)
    with open_relay_runtime(root, problem, ScriptedEvaluator(), seed=1) as runtime:
        runtime.step()
        runtime.step()
        runtime.step()

    assert "already names another point in the target archive" in seen["error"]
    assert 50 not in seen["ids"]


@pytest.mark.parametrize(
    ("source_code", "archived"),
    [
        pytest.param(None, False, id="missing-source"),
        pytest.param(1, False, id="predicted-source"),
        pytest.param(0, True, id="true-values"),
    ],
)
def test_migration_archives_only_true_external_rows(
    checked_runtime: Any, source_code: int | None, archived: bool
) -> None:
    problem = _sphere_problem()
    child = Optimizer(
        problem.derive(),
        strategy=Direct(1, algorithm=baseline_ga(problem)),
        initializer=FixedInitializer([[0.1, 0.1], [0.9, 0.9]]),
        termination=max_gen(4),
    )
    attrs = [
        PopulationAttribute("x", np.float64, (2,)),
        PopulationAttribute("f", np.float64, (1,)),
        PopulationAttribute("g", np.float64, (0,)),
        PopulationAttribute("cv", np.float64, ()),
        PopulationAttribute("id", np.int64, (), default=-1),
    ]
    if source_code is not None:
        attrs.append(PopulationAttribute("objective_source", np.uint8, (), default=255))
    source = Population(attrs, 2)
    row = {
        "x": np.array([0.55, 0.66]),
        "f": np.array([4.0]),
        "g": np.array([]),
        "cv": 0.0,
    }
    if source_code is not None:
        row["objective_source"] = source_code
    source.append(row)
    seen: dict[str, Any] = {}

    def action(target: Optimizer, step: int) -> None:
        if step != 2:
            return
        population = target.observation.population
        archive = target.observation.archive
        before = archive.get_array("id")[: len(archive)].tolist()
        target_id = int(population.get_array("id")[1])
        target.request(ReplaceInPopulation(ids=[target_id], rows=source))
        updated = target.observation.population
        updated_archive = target.observation.archive
        seen["population_x"] = updated.get_array("x").round(6).tolist()
        seen["before"] = before
        seen["after"] = updated_archive.get_array("id")[: len(updated_archive)].tolist()
        seen["archive_x"] = (
            updated_archive.get_array("x")[: len(updated_archive)].round(6).tolist()
        )

    with open_relay_runtime(
        RelayOptimizer(child, action=action), problem, ScriptedEvaluator(), seed=1
    ) as runtime:
        runtime.step()
        runtime.step()
        runtime.step()

    assert [0.55, 0.66] in seen["population_x"]
    if archived:
        assert [0.55, 0.66] in seen["archive_x"]
        assert seen["after"] != seen["before"]
    else:
        assert [0.55, 0.66] not in seen["archive_x"]
        assert seen["after"] == seen["before"]


def test_merged_result_compares_object_genomes_and_tolerates_stale_aliases(
    checked_runtime: Any,
) -> None:
    class ObjectItemsSpace(ObjectSpace):
        def __init__(self) -> None:
            super().__init__(RepresentationSpec(kind="sequence"))

            class Fingerprints:
                def fingerprint(self, genomes: Any) -> tuple[str, ...]:
                    return tuple(repr(item) for item in genomes.items)

                def create_index(self) -> dict[str, int]:
                    return {}

                def add_to_index(self, index: dict[str, int], genomes: Any) -> None:
                    offset = max(index.values(), default=-1) + 1
                    for row, value in enumerate(self.fingerprint(genomes)):
                        index.setdefault(value, offset + row)

                def find_matches(self, index: dict[str, int], genomes: Any) -> Any:
                    return np.asarray(
                        [index.get(value, -1) for value in self.fingerprint(genomes)],
                        dtype=np.intp,
                    )

            self.services.register("FingerprintService", Fingerprints())

        @property
        def dim(self) -> int:
            return 1

    class Adapter:
        def transform(self, genomes: Any, request: Any) -> list[float]:
            del request
            values = []
            for item in genomes.items:
                if isinstance(item, tuple):
                    values.append(float(item[0]))
                elif isinstance(item, dict):
                    values.append(3.0)
                elif isinstance(item, str):
                    values.append(4.0)
                else:
                    values.append(float(item))
            return values

    class Rows(Initializer):
        def __init__(self, items: list[Any]) -> None:
            self.items = items

        def initial_candidates(
            self, population: Any, archive: Any, *, limit: Any
        ) -> Any:
            del archive, limit
            candidates = population.empty_like(capacity=len(self.items))
            candidates._extend_internal(
                {"genomes": ObjectBatch(self.items)}, preserve_ids=True
            )
            return candidates

    class EmptyAfterInitial(OptimizationStrategy):
        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Proposal:
            del archive, limit, comparator
            return Proposal(candidates=population.empty_like())

        def apply_results(
            self,
            results: Any,
            population: Any,
            archive: Any,
            *,
            comparator: Any = None,
        ) -> Population:
            del results, archive, comparator
            return population

    problem = Problem(
        func=lambda x: np.asarray([float(x)]),
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        space=ObjectItemsSpace(),
        evaluation_adapter=Adapter(),
    )
    first = Optimizer(
        problem.derive(),
        strategy=EmptyAfterInitial(),
        initializer=Rows(
            [np.float64(1.0), {"kind": "dict"}, (np.float64(2.0),), "label"]
        ),
        termination=max_gen(0),
    )
    second = Optimizer(
        problem.derive(),
        strategy=EmptyAfterInitial(),
        initializer=Rows([np.float64(1.0)]),
        termination=max_gen(0),
    )
    root = Islands([first, second], problem=problem, migration_interval=0)
    with checked_runtime(root, seed=1) as runtime:
        runtime.run()
        for optimization in runtime._runtime._tables.optimizations.values():
            if len(optimization.published.archive) == 4:
                optimization.published.archive._record_alias(4242, 9999)
        result = runtime.result()
        with pytest.raises(ValidationError, match="not in the collection"):
            result.archive.resolve([4242])

    assert result.f is not None
    assert len(result.archive) == 4
    values = sorted(result.archive.get_array("f")[: len(result.archive), 0].tolist())
    assert values == [1.0, 2.0, 3.0, 4.0]


@allows_skipped_evaluation
def test_retry_budget_exhaustion_keeps_the_evaluated_population(
    checked_runtime: Any,
) -> None:
    calls = {"n": 0, "failed": False}

    def objective(x: Any) -> float:
        calls["n"] += 1
        if not calls["failed"] and calls["n"] == 1:
            calls["failed"] = True
            raise ValueError("first evaluation failed")
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    problem = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0, 0.0],
        ub=[1.0, 1.0],
        hard_max_fe=8,
    )
    optimizer = Optimizer(
        problem,
        strategy=Direct(),
        initializer=Random(8, 8),
        termination=max_gen(2),
    )
    evaluator = Serial(on_failure="skip", retry_limit=1)
    with checked_runtime(optimizer, seed=0, evaluator=evaluator) as runtime:
        runtime.run()
        observation = runtime.optimizer.observation
        assert observation.finish_reason == "hard_max_fe"
        assert observation.fe == 8
        assert len(observation.archive) == 7
        assert len(observation.population) == 7
        assert runtime.result().f is not None
