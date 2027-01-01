"""Named archives, alias lookup, evaluation records, and writer versions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from _support.component_fixtures import Drawer
from _support.composite_optimizers import (
    RelayOptimizer,
    child_optimizer_and_strategy,
)
from _support.driven_runtimes import ScriptedOptimizer, scripted_runtime
from _support.problems import callable_sphere_problem, sphere_problem_bounded_by_five
from _support.runtime_control import (
    MetadataAskingTransition,
    request_transition_replacement,
    settle_runtime,
)
from _support.scripted_evaluators import ScriptedEvaluator
from _support.state_checks import mark_predicted_rows
from _support.strategy_nodes import ScriptedStrategy
from _support.warnings import allows_skipped_evaluation

from saealib import (
    Islands,
    Optimizer,
    Problem,
    ReplaceComponent,
    SetParameter,
    max_gen,
)
from saealib.algorithm import GA
from saealib.algorithm.base import Algorithm
from saealib.component import Component
from saealib.crossover import SBX
from saealib.evaluator import Serial
from saealib.exceptions import (
    ConfigurationError,
    ReplacementRejectedError,
    ValidationError,
)
from saealib.execution.driving import StepStatus
from saealib.initializer import Initializer
from saealib.mutation import Polynomial
from saealib.parent_selection import Tournament
from saealib.population import Population, PopulationAttribute
from saealib.strategy import Direct
from saealib.survivor_selection import Truncation


def _problem(*, n_obj: int = 1) -> Problem:
    if n_obj == 1:
        return Problem(
            lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[0.0, 0.0],
            ub=[1.0, 1.0],
        )
    return Problem(
        lambda x: np.array([float(x[0]), float(1.0 - x[0])]),
        dim=2,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[0.0, 0.0],
        ub=[1.0, 1.0],
    )


def _candidate(population: Population, x: list[list[float]]) -> Population:
    n_obj = population.schema["f"].shape[0]
    n_constraints = population.schema["g"].shape[0]
    candidates = population.empty_like(capacity=len(x))
    candidates._extend_internal(
        {
            "x": np.asarray(x, dtype=float),
            "f": np.full((len(x), n_obj), np.nan),
            "g": np.zeros((len(x), n_constraints)),
            "cv": np.zeros(len(x)),
        },
        preserve_ids=False,
    )
    return candidates


def _direct(algorithm: Algorithm) -> Direct:
    return Direct(1, algorithm=algorithm)


class _EmptyInitializer(Initializer):
    def __init__(self) -> None:
        self.n_init_archive = 0
        self.n_init_population = 0

    def initial_candidates(self, population, archive, *, limit):
        del archive, limit
        return population.empty_like(capacity=0)


class _RowsInitializer(Initializer):
    def __init__(self, rows: list[list[float]], **columns: Any) -> None:
        self.rows = rows
        self.columns = columns
        self.n_init_archive = len(rows)
        self.n_init_population = len(rows)

    def initial_candidates(self, population, archive, *, limit):
        del archive, limit
        n_obj = population.schema["f"].shape[0]
        n_constraints = population.schema["g"].shape[0]
        candidates = population.empty_like(capacity=len(self.rows))
        candidates._extend_internal(
            {
                "x": np.asarray(self.rows, dtype=float),
                "f": np.full((len(self.rows), n_obj), np.nan),
                "g": np.zeros((len(self.rows), n_constraints)),
                "cv": np.zeros(len(self.rows)),
            },
            preserve_ids=False,
        )
        for name, value in self.columns.items():
            candidates.update_array(name, np.asarray(value))
        return candidates


@pytest.mark.parametrize("target", ["archive", "population"])
def test_receive_rows_are_recorded_in_evaluations_and_history(
    checked_runtime: Any, target: str
) -> None:
    child, _ = child_optimizer_and_strategy(callable_sphere_problem(2))
    received = [[1.0, 2.0], [3.0, 4.0]]

    def action(target_optimizer: Optimizer, step: int) -> None:
        if step == 2:
            target_optimizer.receive(received, target=target)

    root = RelayOptimizer(child, problem=callable_sphere_problem(1), action=action)
    with checked_runtime(
        root,
        seed=0,
        evaluator=ScriptedEvaluator(),
        history_channels={"child": ("evaluation",)},
    ) as runtime:
        for _ in range(4):
            assert runtime.step() is StepStatus.ADVANCED
        child_run = runtime.optimizer.child
        observation = child_run.observation
        evaluations = observation.archives["evaluations"]
        assert evaluations.get_array("id").tolist() == list(range(8))
        evaluation_x = evaluations.get_array("x")
        for point in ([1.0, 2.0], [3.0, 4.0]):
            rows = np.flatnonzero(np.all(np.isclose(evaluation_x, point), axis=1))
            assert len(rows) == 1
            assert not bool(evaluations.get_array("failed")[rows[0]])
        history = runtime.result(child_run).history
        assert history is not None
        assert history.channel("evaluation")["origin_kind"].tolist() == [0, 2, 0, 0]


def test_named_archives_start_empty_and_expose_library_and_method_names(
    checked_runtime: Any,
) -> None:
    seen: dict[str, Any] = {}

    class Inspector(Algorithm):
        reads = (
            "archives.main",
            "archives.pareto",
            "archives.evaluations",
            "archives.elite",
        )
        writes = ("archives.elite",)

        def __init__(self) -> None:
            self.calls = 0

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            self.calls += 1
            if self.calls == 1:
                seen["initial"] = {
                    name: len(self.archives[name])
                    for name in (
                        "main",
                        "pareto",
                        "evaluations",
                        "elite",
                    )
                }
                seen["declared"] = sorted(self.archives)
            return _candidate(population, [[0.25, 0.35]])

        def tell(self, population, offspring, feedback, *, comparator):
            del feedback, comparator
            self.archives["elite"] = offspring
            seen["elite"] = self.archives["elite"]
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=_direct(Inspector()),
        initializer=_RowsInitializer([[0.2, 0.3]]),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
        observation = runtime.optimizer.observation
        archives = observation.archives
        assert list(archives) == ["main", "pareto", "evaluations", "elite"]
        assert archives["main"] is observation.archive
        assert archives["pareto"] is observation.pareto_archive
        assert len(archives["evaluations"]) == 2
        assert len(archives["elite"]) == 1
        assert len(seen["elite"]) == 1

    assert seen["initial"] == {
        "main": 1,
        "pareto": 1,
        "evaluations": 1,
        "elite": 0,
    }
    assert seen["declared"] == ["elite", "evaluations", "main", "pareto"]


def test_reserved_library_writes_and_missing_writers_are_rejected() -> None:
    class WritesLibrary(Algorithm):
        writes = ("archives.main",)

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            return population.empty_like(capacity=0)

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=_direct(WritesLibrary()),
        initializer=_EmptyInitializer(),
        termination=max_gen(1),
    )
    diagnostics = optimizer.diagnose()
    assert any(
        item.code == "reserved_archive_name"
        and "archives.main" in item.message
        and item.severity.value == "error"
        for item in diagnostics
    )
    with pytest.raises(ConfigurationError) as refused:
        optimizer.create_runtime(seed=0)
    assert refused.value.code == "reserved_archive_name"

    class ReadsWithoutWriter(Component):
        reads = ("archives.orphan",)

    optimizer = Optimizer(
        _problem(),
        strategy=_direct(
            GA(
                SBX(prob=0.9, eta=15),
                Polynomial(eta=20),
                Tournament(2),
                Truncation(),
            )
        ),
        initializer=_EmptyInitializer(),
        termination=max_gen(1),
    )
    optimizer.reader = ReadsWithoutWriter()
    assert any(
        item.code == "missing_archive_writer"
        and "archives.orphan" in item.message
        and item.severity.value == "error"
        for item in optimizer.diagnose()
    )
    with pytest.raises(ConfigurationError) as missing:
        optimizer.create_runtime(seed=0)
    assert missing.value.code == "missing_archive_writer"


def test_multiple_writers_are_allowed_and_diagnose_lists_access() -> None:
    class Writer(Component):
        writes = ("archives.elite",)

    class Reader(Component):
        reads = ("archives.elite", "archives.main")

    class SharedWriter(Component):
        writes = ("shared.v",)

    class SharedReader(Component):
        reads = ("shared.v",)

    optimizer = Optimizer(
        _problem(),
        strategy=_direct(
            GA(
                SBX(prob=0.9, eta=15),
                Polynomial(eta=20),
                Tournament(2),
                Truncation(),
            )
        ),
        initializer=_EmptyInitializer(),
        termination=max_gen(1),
        shared={"v": 0},
    )
    optimizer.first = Writer()
    optimizer.second = Writer()
    optimizer.reader = Reader()
    optimizer.shared_writer = SharedWriter()
    optimizer.shared_reader = SharedReader()
    diagnostics = optimizer.diagnose()
    assert not [item for item in diagnostics if item.severity.value == "error"]
    access = [
        (str(item.path), item.message)
        for item in diagnostics
        if item.code == "archive_access"
    ]
    assert any(
        path == "first" and "writes 'archives.elite'" in message
        for path, message in access
    )
    assert any(
        path == "second" and "writes 'archives.elite'" in message
        for path, message in access
    )
    assert any(
        path == "reader"
        and "reads" in message
        and "'archives.elite'" in message
        and "'archives.main'" in message
        for path, message in access
    )
    shared = [
        (str(item.path), item.message)
        for item in diagnostics
        if item.code == "shared_access"
    ]
    assert any(
        path == "shared_writer" and "writes 'shared.v'" in message
        for path, message in shared
    )
    assert any(
        path == "shared_reader" and "reads 'shared.v'" in message
        for path, message in shared
    )
    stale = _shared_optimizer("blind").diagnose()
    shared_writers = {
        (str(item.path), item.message)
        for item in stale
        if item.code == "shared_access" and "writes 'shared.v'" in item.message
    }
    assert len(shared_writers) == 2


def test_dynamic_archive_declarations_create_and_validate_names(
    checked_runtime: Any,
) -> None:
    seen: dict[str, Any] = {}

    class DynamicArchives(Algorithm):
        @property
        def writes(self) -> tuple[str, ...]:
            return tuple(
                f"archives.c_{index}"
                for index in range(int(self.problem.n_constraints))
            )

        @property
        def reads(self) -> tuple[str, ...]:
            return tuple(
                f"archives.c_{index}"
                for index in range(int(self.problem.n_constraints))
            )

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            seen["names"] = list(self.archives)
            seen["sizes"] = [len(self.archives[name]) for name in self.archives]
            return _candidate(population, [[0.2, 0.7]])

        def tell(self, population, offspring, feedback, *, comparator):
            del population, feedback, comparator
            self.archives["c_0"] = offspring
            return offspring

    # A dynamic name needs constraints; use an inequality constraint count of 2.
    from saealib import InequalityConstraint

    problem = Problem(
        lambda x: float(np.sum(np.asarray(x) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0, 0.0],
        ub=[1.0, 1.0],
        constraints=[
            InequalityConstraint(lambda x: float(x[0] - 0.5)),
            InequalityConstraint(lambda x: float(x[1] - 0.5)),
        ],
    )
    optimizer = Optimizer(
        problem,
        strategy=_direct(DynamicArchives()),
        initializer=_RowsInitializer([[0.2, 0.7]]),
        termination=max_gen(1),
    )
    diagnostics = optimizer.diagnose()
    assert not [item for item in diagnostics if item.severity.value == "error"]
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
        observation = runtime.optimizer.observation
        assert {"main", "pareto", "evaluations", "c_0", "c_1"} <= set(
            observation.archives
        )
        assert len(observation.archives["c_0"]) == 1
        assert len(observation.archives["c_1"]) == 0

    assert seen["names"] == ["c_0", "c_1"]
    assert seen["sizes"] == [0, 0]


def test_alias_lookup_works_for_published_and_method_archives(
    checked_runtime: Any,
) -> None:
    calls = {"count": 0}

    def objective(x: Any) -> float:
        calls["count"] += 1
        return float(np.sum(np.asarray(x, dtype=float) ** 2)) + calls["count"] * 1e-3

    seen: dict[str, list[int]] = {}

    class Elite(Algorithm):
        reads = ("archives.main", "archives.pareto")
        writes = ("archives.elite",)

        def ask(self, population, archive, *, n_offspring, comparator):
            del n_offspring, comparator
            if len(archive):
                self.archives["elite"] = archive.extract(
                    np.arange(len(archive), dtype=np.intp)
                )
                seen["elite"] = self.archives["elite"].resolve([0, 1]).tolist()
                seen["main"] = self.archives["main"].resolve([0, 1]).tolist()
                seen["pareto"] = self.archives["pareto"].resolve([0, 1]).tolist()
            return _candidate(population, [[0.6, 0.6]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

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
        strategy=_direct(Elite()),
        initializer=_RowsInitializer([[0.2, 0.2], [0.2, 0.2]]),
        termination=max_gen(1),
    )
    with (
        pytest.warns(RuntimeWarning, match="keep the first value"),
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.run()
        observation = runtime.optimizer.observation
        assert observation.archive.get_array("id").tolist() == [0, 2]
        assert observation.pareto_archive.get_array("id").tolist() == [0]
        assert observation.archive.resolve([0, 1]).tolist() == [0, 0]
        assert observation.pareto_archive.resolve([0, 1]).tolist() == [0, 0]
        assert observation.archives["elite"].resolve([0, 1]).tolist() == [0, 0]
        evaluations = observation.archives["evaluations"]
        assert evaluations.resolve([0, 1]).tolist() == [0, 1]

    assert seen == {"elite": [0, 0], "main": [0, 0], "pareto": [0, 0]}


def test_initial_rows_with_values_copy_custom_columns_into_archives(
    checked_runtime: Any,
) -> None:
    class Tagged(Algorithm):
        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [PopulationAttribute("tag", np.int64, (), default=-1)]

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            return _candidate(population, [[0.2, 0.3]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    class StoredRows(_RowsInitializer):
        def initial_candidates(self, population, archive, *, limit):
            candidates = super().initial_candidates(population, archive, limit=limit)
            candidates.update_array(
                "f", np.array([[0.26, 0.74], [0.76, 0.24]], dtype=float)
            )
            return candidates

    optimizer = Optimizer(
        _problem(n_obj=2),
        strategy=_direct(Tagged()),
        initializer=StoredRows([[0.26, 0.1], [0.76, 0.2]], tag=[17, 23]),
        termination=max_gen(0),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
        observation = runtime.optimizer.observation
        assert observation.archives["main"].get_array("tag").tolist() == [17, 23]
        assert observation.archives["pareto"].get_array("tag").tolist() == [17, 23]


@allows_skipped_evaluation
def test_evaluations_archive_records_failed_rows_and_all_receipts(
    checked_runtime: Any,
) -> None:
    def objective(x: Any) -> float:
        if abs(float(x[0]) - 0.2) < 1e-9:
            raise ValueError("first point failed")
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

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
        strategy=_direct(
            GA(
                SBX(prob=0.9, eta=15),
                Polynomial(eta=20),
                Tournament(2),
                Truncation(),
            )
        ),
        initializer=_RowsInitializer([[0.2, 0.2], [0.7, 0.7]]),
        termination=max_gen(0),
    )
    with checked_runtime(
        optimizer, seed=0, evaluator=Serial(on_failure="skip")
    ) as runtime:
        runtime.run()
        observation = runtime.optimizer.observation
        evaluations = observation.archives["evaluations"]
        assert observation.archive.get_array("id").tolist() == [1]
        assert evaluations.get_array("id").tolist() == [1, 0]
        assert evaluations.get_array("failed").tolist() == [False, True]
        failed = int(np.flatnonzero(evaluations.get_array("failed"))[0])
        assert np.isnan(evaluations.get_array("f")[failed]).all()
        assert int(evaluations.get_array("id")[failed]) == 0
        assert int(evaluations.get_array("request_id")[failed]) >= 0
        assert evaluations.get_array("function").tolist() == ["main", "main"]


def test_evaluation_time_custom_columns_and_first_receipt_are_preserved(
    checked_runtime: Any,
) -> None:
    seen: dict[str, Any] = {}

    class Tagged(Algorithm):
        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [PopulationAttribute("tag", np.int64, (), default=-1)]

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            candidates = _candidate(population, [[0.25, 0.35]])
            candidates.update_array("tag", np.array([7], dtype=np.int64))
            return candidates

        def tell(self, population, offspring, feedback, *, comparator):
            del population, feedback, comparator
            offspring.update_array("tag", np.array([99], dtype=np.int64))
            return offspring

    class Initializer(_RowsInitializer):
        def initial_candidates(self, population, archive, *, limit):
            candidates = super().initial_candidates(population, archive, limit=limit)
            candidates.update_array(
                "tag", np.asarray(self.columns["tag"], dtype=np.int64)
            )
            return candidates

    optimizer = Optimizer(
        _problem(),
        strategy=_direct(Tagged()),
        initializer=Initializer([[0.2, 0.3]], tag=[3]),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
        observation = runtime.optimizer.observation
        archive = observation.archive
        archive_x = archive.get_array("x").round(6).tolist()
        archive_tag = archive.get_array("tag").tolist()
        assert archive_x == [[0.2, 0.3], [0.25, 0.35]]
        assert archive_tag == [3, 7]
        population = observation.population
        assert population.get_array("tag").tolist() == [99]
        evaluations = observation.archives["evaluations"]
        assert evaluations.get_array("tag").tolist() == [3, 7]
        seen["archive_tag"] = archive_tag

    assert seen["archive_tag"] == [3, 7]


def test_repeated_receipt_keeps_first_value_and_custom_columns(
    checked_runtime: Any,
) -> None:
    calls = {"count": 0}

    def objective(x: Any) -> float:
        calls["count"] += 1
        return float(np.sum(np.asarray(x, dtype=float) ** 2)) + calls["count"] * 0.1

    class Tagged(Algorithm):
        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [PopulationAttribute("tag", np.int64, (), default=-1)]

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            return _candidate(population, [[0.9, 0.9]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    class TaggedInitializer(_RowsInitializer):
        def initial_candidates(self, population, archive, *, limit):
            candidates = super().initial_candidates(population, archive, limit=limit)
            candidates.update_array("tag", np.array([11, 22], dtype=np.int64))
            return candidates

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
        strategy=_direct(Tagged()),
        initializer=TaggedInitializer([[0.4, 0.4], [0.4, 0.4]]),
        termination=max_gen(0),
    )
    with (
        pytest.warns(RuntimeWarning, match="keep the first value"),
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.run()
        observation = runtime.optimizer.observation
        assert observation.archive.get_array("id").tolist() == [0]
        assert observation.archive.get_array("tag").tolist() == [11]
        assert observation.archive.get_array("f")[0, 0] == pytest.approx(0.32 + 0.1)
        evaluations = observation.archives["evaluations"]
        assert evaluations.get_array("tag").tolist() == [11, 22]
        assert evaluations.get_array("id").tolist() == [0, 1]
        assert evaluations.get_array("f").ravel().tolist() == pytest.approx(
            [0.32 + 0.1, 0.32 + 0.2]
        )


def test_method_archive_keeps_predicted_rows_and_objective_source(
    checked_runtime: Any,
) -> None:
    seen: dict[str, Any] = {}

    class PredictedArchive(Algorithm):
        reads = ("archives.main",)
        writes = ("archives.predicted",)

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            candidates = _candidate(population, [[0.6, 0.7]])
            candidates.update_array("f", np.array([[0.125]]))
            candidates.update_array("objective_source", np.array([1], dtype=np.uint8))
            self.archives["predicted"] = candidates
            stored = self.archives["predicted"]
            seen["source"] = stored.get_array("objective_source").tolist()
            seen["main"] = len(self.archives["main"])
            return _candidate(population, [[0.2, 0.3]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=_direct(PredictedArchive()),
        initializer=_RowsInitializer([[0.1, 0.1]]),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
        observation = runtime.optimizer.observation
        predicted = observation.archives["predicted"]
        assert predicted.get_array("objective_source").tolist() == [1]
        assert predicted.get_array("x").round(6).tolist() == [[0.6, 0.7]]
        assert predicted.get_array("f").ravel().tolist() == pytest.approx([0.125])
        assert [0.6, 0.7] not in observation.archive.get_array("x").round(6).tolist()

    assert seen == {"source": [1], "main": 1}


def test_method_archive_snapshot_isolation_and_rollback(checked_runtime: Any) -> None:
    seen: dict[str, Any] = {}

    class ReplaceAndFail(Algorithm):
        reads = ("archives.elite",)
        writes = ("archives.elite",)

        def __init__(self) -> None:
            self.step_calls = 0

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            self.step_calls += 1
            if self.step_calls == 1:
                self.archives["elite"] = population
                seen["first_elite"] = len(self.archives["elite"])
                return _candidate(population, [[0.2, 0.3]])
            rows = self.archives["elite"]
            seen["previous_length"] = len(rows)
            seen["previous_x"] = rows.get_array("x").round(6).tolist()
            candidates = _candidate(population, [[0.8, 0.7]])
            self.archives["elite"] = candidates
            raise RuntimeError("step failed after replacement")

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=_direct(ReplaceAndFail()),
        initializer=_RowsInitializer([[0.1, 0.1]]),
        termination=max_gen(3),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert len(runtime.optimizer.observation.archives["elite"]) == 0
        assert runtime.step() is StepStatus.ADVANCED
        elite_before = runtime.optimizer.observation.archives["elite"]
        assert len(elite_before) == 1
        with pytest.raises(RuntimeError, match="step failed after replacement"):
            runtime.step()
        published = runtime.optimizer.observation.archives["elite"]
        assert len(published) == 1
        assert published.get_array("x").round(6).tolist() == [[0.1, 0.1]]
        assert runtime.optimizer.observation.archives["elite"].get_array("x").round(
            6
        ).tolist() == [[0.1, 0.1]]
    assert seen["first_elite"] == 1
    assert seen["previous_length"] == 1
    assert seen["previous_x"] == [[0.1, 0.1]]


def test_a_failed_nested_role_call_restores_a_method_archive(
    checked_runtime: Any,
) -> None:
    state: dict[str, Any] = {"fail": False, "caught": []}

    class FailingArchiveWriter(Algorithm):
        writes = ("archives.elite",)

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            candidates = _candidate(population, [[0.9, 0.9]])
            if state["fail"]:
                self.archives["elite"] = candidates
                state["fail"] = False
                raise RuntimeError("inner ask failed")
            return candidates

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    class CatchingStrategy(Direct):
        def __init__(self) -> None:
            super().__init__(1, algorithm=FailingArchiveWriter())

        def propose(self, population, archive, *, limit, comparator=None):
            try:
                return super().propose(
                    population, archive, limit=limit, comparator=comparator
                )
            except RuntimeError as error:
                state["caught"].append(str(error))
                return super().propose(
                    population, archive, limit=limit, comparator=comparator
                )

    optimizer = Optimizer(
        _problem(),
        strategy=CatchingStrategy(),
        initializer=_RowsInitializer([[0.1, 0.1]]),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert len(runtime.optimizer.observation.archives["elite"]) == 0
        state["fail"] = True
        assert runtime.step() is StepStatus.ADVANCED
        assert state["caught"] == ["inner ask failed"]
        assert len(runtime.optimizer.observation.archives["elite"]) == 0


def test_method_archive_assignment_copies_rows_from_later_changes(
    checked_runtime: Any,
) -> None:
    seen: dict[str, Any] = {}

    class Copying(Algorithm):
        writes = ("archives.elite",)

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            source = _candidate(population, [[0.4, 0.5]])
            self.archives["elite"] = source
            source.update_array("x", np.array([[0.9, 0.9]]))
            source.update_array("f", np.array([[123.0]]))
            stored = self.archives["elite"]
            seen["x"] = stored.get_array("x").round(6).tolist()
            seen["f"] = stored.get_array("f").ravel().tolist()
            return _candidate(population, [[0.1, 0.2]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=_direct(Copying()),
        initializer=_RowsInitializer([[0.1, 0.1]]),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
        stored = runtime.optimizer.observation.archives["elite"]
        assert stored.get_array("x").round(6).tolist() == [[0.4, 0.5]]
        assert np.isnan(stored.get_array("f")).all()
        held = stored.get_array("x")
        with pytest.raises(ValueError):
            held[0, 0] = 3.0

    assert seen == {"x": [[0.4, 0.5]], "f": [pytest.approx(np.nan, nan_ok=True)]}


def test_islands_keep_independent_named_archives(checked_runtime: Any) -> None:
    class IslandArchive(Algorithm):
        writes = ("archives.elite",)
        reads = ("archives.main",)

        def __init__(self, value: float) -> None:
            self.value = value
            self.seen: list[int] = []

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            candidates = _candidate(population, [[self.value, self.value]])
            self.archives["elite"] = candidates
            self.seen.append(len(self.archives["main"]))
            return candidates

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    problem = _problem()

    def island(value: float) -> Optimizer:
        return Optimizer(
            problem.derive(),
            strategy=_direct(IslandArchive(value)),
            initializer=_RowsInitializer([[value, value]]),
            termination=max_gen(1),
        )

    root = Islands(
        [island(0.2), island(0.8)],
        problem=problem,
        migration_interval=0,
    )
    with checked_runtime(root, seed=0) as runtime:
        runtime.run()
        first = runtime.optimizer.islands[0].observation
        second = runtime.optimizer.islands[1].observation
        assert first.archives["elite"].get_array("x").round(6).tolist() == [[0.2, 0.2]]
        assert second.archives["elite"].get_array("x").round(6).tolist() == [[0.8, 0.8]]
        assert first.archive.get_array("x").round(6).tolist() == [[0.2, 0.2]]
        assert second.archive.get_array("x").round(6).tolist() == [[0.8, 0.8]]
        assert len(first.archives["main"]) == 1
        assert len(second.archives["main"]) == 1


class _ReplacingProducer(Algorithm):
    writes = ("shared.v", "archives.elite")

    def ask(self, population, archive, *, n_offspring, comparator):
        del archive, n_offspring, comparator
        candidates = _candidate(population, [[0.3, 0.3]])
        self.shared["v"] = self.shared["v"] + 1
        self.archives["elite"] = candidates
        return candidates

    def tell(self, population, offspring, feedback, *, comparator):
        del offspring, feedback, comparator
        return population


_ROLLBACK_STATE = {"failed": False}


class _CoordinatedStrategy(Direct):
    reads = ("shared.v", "archives.elite", "progress.step")
    writes = ("shared.v", "archives.elite")

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.fail = False
        self.observed: list[Any] = []
        super().__init__(1, algorithm=_ReplacingProducer())

    def propose(self, population, archive, *, limit, comparator=None):
        if self.mode.startswith("failed_reread"):
            if self.progress.step == 1:
                self.shared["v"]
                self.archives["elite"]
                return super().propose(
                    population, archive, limit=limit, comparator=comparator
                )
            if self.progress.step == 2:
                if not _ROLLBACK_STATE["failed"]:
                    self.shared["v"]
                    self.archives["elite"]
                    self.fail = True
                    return super().propose(
                        population, archive, limit=limit, comparator=comparator
                    )
                if self.mode.endswith("shared"):
                    self.shared["v"] = 99
                else:
                    self.archives["elite"] = _candidate(population, [[0.4, 0.4]])
                return super().propose(
                    population, archive, limit=limit, comparator=comparator
                )
        if self.mode == "stale_shared" and self.progress.step == 1:
            saved_shared = self.shared["v"]
            proposal = super().propose(
                population, archive, limit=limit, comparator=comparator
            )
            self.shared["v"] = saved_shared + 1
            return proposal
        if self.mode == "stale_archive" and self.progress.step == 1:
            saved_archive = self.archives["elite"]
            proposal = super().propose(
                population, archive, limit=limit, comparator=comparator
            )
            self.archives["elite"] = saved_archive
            return proposal
        if self.mode == "reread" and self.progress.step == 1:
            self.shared["v"]
            self.archives["elite"]
            proposal = super().propose(
                population, archive, limit=limit, comparator=comparator
            )
            self.shared["v"] = self.shared["v"] + 1
            self.archives["elite"] = self.archives["elite"]
            self.observed.append((self.shared["v"], len(self.archives["elite"])))
            return proposal
        if self.mode == "blind" and self.progress.step == 1:
            proposal = super().propose(
                population, archive, limit=limit, comparator=comparator
            )
            self.shared["v"] = 2
            self.archives["elite"] = population
            return proposal
        if self.mode == "rollback" and self.progress.step == 1:
            proposal = super().propose(
                population, archive, limit=limit, comparator=comparator
            )
            self.shared["v"] = 7
            self.archives["elite"] = self.archives["elite"]
            if not _ROLLBACK_STATE["failed"]:
                self.fail = True
            return proposal
        return super().propose(population, archive, limit=limit, comparator=comparator)

    def apply_results(self, results, population, archive, *, comparator=None):
        if self.fail:
            self.fail = False
            _ROLLBACK_STATE["failed"] = True
            raise RuntimeError("failed after writes")
        return super().apply_results(
            results, population, archive, comparator=comparator
        )


def _shared_optimizer(
    mode: str, *, shared: dict[str, Any] | None = None, generations: int = 2
) -> Optimizer:
    _ROLLBACK_STATE["failed"] = False
    return Optimizer(
        _problem(),
        strategy=_CoordinatedStrategy(mode),
        initializer=_RowsInitializer([[0.1, 0.1]]),
        termination=max_gen(generations),
        shared={"v": 0} if shared is None else shared,
    )


def test_stale_writes_are_refused_and_rereads_or_blind_replacement_pass(
    checked_runtime: Any,
) -> None:
    with (
        pytest.raises(ConfigurationError) as stale,
        checked_runtime(_shared_optimizer("stale_shared"), seed=0) as runtime,
    ):
        runtime.step()
        runtime.step()
    assert stale.value.code == "stale_access_write"
    assert "shared.v" in str(stale.value)

    with (
        pytest.raises(ConfigurationError) as stale_archive,
        checked_runtime(_shared_optimizer("stale_archive"), seed=0) as runtime,
    ):
        runtime.step()
        runtime.step()
    assert stale_archive.value.code == "stale_access_write"
    assert "archives.elite" in str(stale_archive.value)

    with checked_runtime(_shared_optimizer("reread"), seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        strategy = runtime.optimizer.strategy
        assert strategy is not None
        assert strategy.shared["v"] == 2

    with checked_runtime(_shared_optimizer("blind"), seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        strategy = runtime.optimizer.strategy
        assert strategy is not None
        assert strategy.shared["v"] == 2


def test_stale_versions_roll_back_after_a_failed_step(checked_runtime: Any) -> None:
    with checked_runtime(_shared_optimizer("rollback"), seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        strategy = runtime.optimizer.strategy
        assert strategy is not None
        assert strategy.shared["v"] == 0
        with pytest.raises(RuntimeError, match="failed after writes"):
            runtime.step()
        assert strategy.shared["v"] == 0
        assert len(runtime.optimizer.observation.archives["elite"]) == 0
        # After rollback the failed step left no stale version behind; a plain
        # replacement is accepted on the retried step.
        assert runtime.step() is StepStatus.ADVANCED
        assert strategy.shared["v"] == 7


@pytest.mark.parametrize("target", ["shared.v", "archives.elite"])
@pytest.mark.parametrize(
    "prior_write", [False, True], ids=["first_write", "later_write"]
)
def test_stale_versions_roll_back_first_and_later_writes(
    checked_runtime: Any, target: str, prior_write: bool
) -> None:
    class RollbackStrategy(ScriptedStrategy):
        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
            "shared.v",
            "archives.elite",
        )
        writes = ("shared.v", "archives.elite")

        def _read(self) -> None:
            if target == "shared.v":
                self.shared["v"]
            else:
                self.archives["elite"]

        def _write(self, population: Population, value: int) -> None:
            if target == "shared.v":
                self.shared["v"] = value
            else:
                self.archives["elite"] = population

        def propose(self, population, archive, *, limit, comparator=None):
            if self.progress.step == 0:
                if prior_write:
                    self._write(population, 1)
                    self._read()
                else:
                    self._read()
            else:
                self._write(population, 2)
            return super().propose(
                population, archive, limit=limit, comparator=comparator
            )

    optimizer = ScriptedOptimizer(
        sphere_problem_bounded_by_five(),
        strategy=RollbackStrategy(n=2),
        termination=max_gen(2),
        shared={"v": 0},
    )
    with checked_runtime(optimizer, seed=0, evaluator=ScriptedEvaluator()) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        strategy = runtime.optimizer.strategy
        strategy.fail_apply_on[2] = RuntimeError("failed after the version write")
        with pytest.raises(RuntimeError, match="failed after the version write"):
            runtime.step()
        strategy.fail_apply_on.clear()
        stale: list[str] = []
        status = None
        try:
            status = runtime.step()
        except ConfigurationError as error:
            assert error.code is not None
            stale.append(error.code)
        assert stale == []
        assert status is StepStatus.ADVANCED
        if target == "shared.v":
            assert strategy.shared["v"] == 2
        else:
            assert len(runtime.optimizer.observation.archives["elite"]) == 2


@pytest.mark.parametrize("target", ["shared.v", "archives.elite"])
def test_a_read_recorded_in_a_failed_step_is_forgotten(
    target: str, checked_runtime: Any
) -> None:
    state = {"failed": False}

    class WriterSource(Drawer):
        writes = ("shared.v", "archives.elite")

        def fill(self, candidates):
            super().fill(candidates)
            if target == "shared.v":
                self.shared["v"] = 7
            else:
                self.archives["elite"] = candidates

    class FirstReadStrategy(ScriptedStrategy):
        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
            "shared.v",
            "archives.elite",
        )
        writes = ("shared.v", "archives.elite")

        def __init__(self) -> None:
            super().__init__(n=2)
            self.generator = WriterSource()

        def _read(self) -> None:
            if target == "shared.v":
                self.shared["v"]
            else:
                self.archives["elite"]

        def _write(self, population: Population) -> None:
            if target == "shared.v":
                self.shared["v"] = 9
            else:
                one_row = population.extract(np.asarray([0], dtype=np.intp))
                self.archives["elite"] = one_row

        def propose(self, population, archive, *, limit, comparator=None):
            if self.progress.step == 1 and not state["failed"]:
                self._read()
            proposal = super().propose(
                population, archive, limit=limit, comparator=comparator
            )
            if self.progress.step == 1 and state["failed"]:
                self._write(population)
            return proposal

        def apply_results(self, results, population, archive, *, comparator=None):
            if self.progress.step == 1 and not state["failed"]:
                state["failed"] = True
                raise RuntimeError("failed after the first read")
            return super().apply_results(
                results, population, archive, comparator=comparator
            )

    optimizer = ScriptedOptimizer(
        sphere_problem_bounded_by_five(),
        strategy=FirstReadStrategy(),
        termination=max_gen(3),
        shared={"v": 0},
    )
    with checked_runtime(optimizer, seed=0, evaluator=ScriptedEvaluator()) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(RuntimeError, match="failed after the first read"):
            runtime.step()
        assert runtime.step() is StepStatus.ADVANCED
        strategy = runtime.optimizer.strategy
        if target == "shared.v":
            assert strategy.shared["v"] == 9
        else:
            assert len(runtime.optimizer.observation.archives["elite"]) == 1


@pytest.mark.parametrize("change", ["replace", "rebuild"])
def test_replacing_or_rebuilding_forgets_read_versions(
    checked_runtime: Any, change: str
) -> None:
    class WriterSource(Drawer):
        writes = ("shared.v",)

        def fill(self, candidates):
            super().fill(candidates)
            self.shared["v"] = 7

    class ReaderWriter(ScriptedStrategy):
        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
            "shared.v",
        )
        writes = ("shared.v",)

        def __init__(self, *, n: int = 4, vary: bool = False) -> None:
            super().__init__(n=n, vary=vary)

        def propose(self, population, archive, *, limit, comparator=None):
            if self.progress.step == 0:
                self.shared["v"]
            else:
                self.shared["v"] = 9
            return super().propose(
                population, archive, limit=limit, comparator=comparator
            )

    class BlindWriter(ScriptedStrategy):
        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )
        writes = ("shared.v",)

        def propose(self, population, archive, *, limit, comparator=None):
            self.shared["v"] = 9
            return super().propose(
                population, archive, limit=limit, comparator=comparator
            )

    first = ReaderWriter(n=2)
    first.generator = WriterSource()
    optimizer = ScriptedOptimizer(
        sphere_problem_bounded_by_five(),
        strategy=first,
        termination=max_gen(2),
        shared={"v": 0},
    )
    with checked_runtime(optimizer, seed=0, evaluator=ScriptedEvaluator()) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimizer.strategy.shared["v"] == 7
        if change == "replace":
            runtime.request(ReplaceComponent("strategy", BlindWriter(n=2)))
        else:
            with pytest.warns(RuntimeWarning, match="rebuilt it and reset"):
                runtime.request(SetParameter("strategy", "vary", True))
        errors: list[str] = []
        status = None
        try:
            status = runtime.step()
        except ConfigurationError as error:
            assert error.code is not None
            errors.append(error.code)
        assert errors == []
        assert status is StepStatus.ADVANCED
        assert runtime.optimizer.strategy.shared["v"] == 9


def test_undeclared_archive_read_and_library_write_fail_at_use(
    checked_runtime: Any,
) -> None:
    class Snoop(Algorithm):
        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            self.archives["main"]
            return _candidate(population, [[0.2, 0.2]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=_direct(Snoop()),
        initializer=_RowsInitializer([[0.1, 0.1]]),
        termination=max_gen(2),
    )
    with (
        pytest.warns(RuntimeWarning, match="missing_access_declaration"),
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ConfigurationError) as undeclared:
            runtime.step()
        assert undeclared.value.code == "undeclared_access"
        assert "archives.main" in str(undeclared.value)

    class WritesLibrary(Algorithm):
        writes = ("archives.pareto",)

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            return _candidate(population, [[0.2, 0.2]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=_direct(WritesLibrary()),
        initializer=_RowsInitializer([[0.1, 0.1]]),
        termination=max_gen(2),
    )
    with pytest.raises(ConfigurationError) as reserved:
        optimizer.create_runtime(seed=0)
    assert reserved.value.code == "reserved_archive_name"


@allows_skipped_evaluation
def test_evaluations_archive_is_visible_to_tell_with_current_failures(
    checked_runtime: Any,
) -> None:
    seen: list[tuple[list[int], list[bool]]] = []

    class Inspector(Algorithm):
        reads = ("archives.evaluations",)

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            return _candidate(population, [[0.6, 0.6]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            evaluations = self.archives["evaluations"]
            seen.append(
                (
                    evaluations.get_array("id").tolist(),
                    evaluations.get_array("failed").tolist(),
                )
            )
            return population

    def objective(x: Any) -> float:
        if abs(float(x[0]) - 0.2) < 1e-9:
            raise ValueError("initial point failed")
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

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
        strategy=_direct(Inspector()),
        initializer=_RowsInitializer([[0.2, 0.2], [0.7, 0.7]]),
        termination=max_gen(1),
    )
    with checked_runtime(
        optimizer, seed=0, evaluator=Serial(on_failure="skip")
    ) as runtime:
        runtime.run()
    assert seen
    assert len(seen[-1][0]) == 3
    assert 0 in seen[-1][0]
    assert True in seen[-1][1]


def test_component_archives_reserved_and_dynamic_replacements(
    checked_runtime: Any,
) -> None:
    class ArchivesReserved(Component):
        pass

    with pytest.raises(ConfigurationError) as reserved:
        type("WithArchives", (Component,), {"archives": 1})
    assert reserved.value.code == "reserved_attribute"
    component = ArchivesReserved()
    with pytest.raises(ConfigurationError) as assigned:
        component.archives = 1
    assert assigned.value.code == "reserved_attribute"
    with pytest.raises(ConfigurationError) as deleted:
        del component.archives
    assert deleted.value.code == "reserved_attribute"

    class Dynamic(Component):
        @property
        def writes(self) -> tuple[str, ...]:
            return (f"archives.d_{self.problem.dim}",)

    class Placeholder(Component):
        pass

    class Steady(Algorithm):
        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            return _candidate(population, [[0.2, 0.2]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=_direct(Steady()),
        initializer=_RowsInitializer([[0.2, 0.2]]),
        termination=max_gen(5),
    )
    optimizer.extra = Placeholder()
    with checked_runtime(optimizer, seed=0, on_rejection="stop") as runtime:
        runtime.step()
        replacement = Dynamic()
        runtime.request(ReplaceComponent("extra", replacement))
        runtime.step()
        observation = runtime.optimizer.observation
        assert "d_2" in observation.archives
        assert len(observation.archives["d_2"]) == 0


@dataclass(frozen=True)
class _Mark:
    label: str


class _SteadyStrategy(Algorithm):
    def ask(self, population, archive, *, n_offspring, comparator):
        del archive, n_offspring, comparator
        return _candidate(population, [[0.2, 0.2]])

    def tell(self, population, offspring, feedback, *, comparator):
        del offspring, feedback, comparator
        return population


def test_evaluation_archive_column_names_are_reserved_for_custom_columns() -> None:
    names = (
        "request_id",
        "sequence",
        "attempt",
        "status_code",
        "failed",
        "cost",
        "noise",
        "function",
        "args",
    )

    def colliding_optimizer(name: str) -> Optimizer:
        class Colliding(Algorithm):
            def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
                del problem
                return [PopulationAttribute(name, np.float64, (), 0.0)]

            def ask(self, population, archive, *, n_offspring, comparator):
                del archive, n_offspring, comparator
                return _candidate(population, [[0.2, 0.3]])

            def tell(self, population, offspring, feedback, *, comparator):
                del offspring, feedback, comparator
                return population

        return Optimizer(
            _problem(),
            strategy=_direct(Colliding()),
            initializer=_RowsInitializer([[0.1, 0.1]]),
            termination=max_gen(1),
        )

    for name in names:
        optimizer = colliding_optimizer(name)
        diagnostics = optimizer.diagnose()
        assert any(
            item.code == "reserved_column_name"
            and item.severity.value == "error"
            and name in item.message
            for item in diagnostics
        )
        with pytest.raises(ConfigurationError) as raised:
            optimizer.create_runtime(seed=0)
        assert raised.value.code == "reserved_column_name"
        assert name in str(raised.value)


def test_object_custom_columns_keep_objects_in_evaluations_and_archives(
    checked_runtime: Any,
) -> None:
    class Labelled(Algorithm):
        reads = ("archives.main",)
        writes = ("archives.snapshot",)

        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [PopulationAttribute("label", object, (), default=None)]

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            return _candidate(population, [[0.6, 0.7]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            if len(self.archives["main"]):
                self.archives["snapshot"] = self.archives["main"]
            return population

    first = _Mark("first")
    second = _Mark("second")
    optimizer = Optimizer(
        _problem(),
        strategy=_direct(Labelled()),
        initializer=_RowsInitializer(
            [[0.2, 0.3], [0.7, 0.8]],
            label=np.array([first, second], dtype=object),
        ),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
        observation = runtime.optimizer.observation
        for archive in (
            observation.archive,
            observation.archives["evaluations"],
            observation.archives["snapshot"],
        ):
            values = archive.get_array("label").tolist()
            assert values[:2] == [first, second]
            assert all(
                not isinstance(value, np.ndarray)
                for value in values
                if value is not None
            )


def test_commit_point_transition_evaluations_are_published_and_migrated() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=6))
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        before = runtime.optimization.observation.archives["evaluations"]
        assert len(before) == 6
        ids = mark_predicted_rows(runtime)
        transition = MetadataAskingTransition(ids)
        request_transition_replacement(runtime, transition)
        runtime._commit_point()
        observation = runtime.optimization.observation
        evaluations = observation.archives["evaluations"]
        assert runtime.ledger.charged == 12
        assert len(evaluations) == 12
        assert evaluations.get_array("id").tolist() == [*ids.tolist(), *ids.tolist()]
        assert transition.outcomes[0].candidate_ids.tolist() == ids.tolist()
    finally:
        runtime.close()


@allows_skipped_evaluation
def test_commit_point_transition_failed_attempts_remain_in_evaluations() -> None:
    evaluator = ScriptedEvaluator()
    runtime = scripted_runtime(ScriptedStrategy(n=6), evaluator, on_failure="skip")
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = mark_predicted_rows(runtime)
        evaluator.default_script = [("fail", 0)]
        transition = MetadataAskingTransition(ids)
        request_transition_replacement(runtime, transition)
        with pytest.warns(RuntimeWarning, match="evaluation failed and was skipped"):
            runtime._commit_point()
        evaluations = runtime.optimization.observation.archives["evaluations"]
        assert len(evaluations) == 12
        failed = evaluations.get_array("failed").tolist()
        assert failed[:6] == [False] * 6
        assert failed[6:] == [True] * 6
        assert evaluations.get_array("id").tolist()[6:] == ids.tolist()
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "fail_points",
    [(0, 0), (0, 0, 0), (0, 1)],
    ids=["two_same_point_failures", "three_same_point_failures", "another_point"],
)
def test_consecutive_failed_steps_keep_every_evaluation(
    checked_runtime: Any, fail_points: tuple[int, ...]
) -> None:
    points = [[0.2, 0.2], [0.5, 0.5], [0.7, 0.7]]
    calls: list[tuple[list[float], float]] = []
    current: dict[str, int | None] = {"fail": None}

    def objective(x: Any) -> float:
        array = np.asarray(x, dtype=float)
        failing = current["fail"]
        if failing is not None and np.allclose(array, points[failing]):
            raise ValueError(f"point {failing} failed")
        value = float(np.sum(array**2))
        calls.append((array.tolist(), value))
        return value

    optimizer = Optimizer(
        Problem(
            objective,
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[0.0, 0.0],
            ub=[1.0, 1.0],
        ),
        strategy=_direct(_SteadyStrategy()),
        initializer=_RowsInitializer(points),
        termination=max_gen(0),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        for index in range(len(fail_points) + 1):
            current["fail"] = fail_points[index] if index < len(fail_points) else None
            if current["fail"] is not None:
                with pytest.raises(ValueError, match=f"point {current['fail']} failed"):
                    runtime.step()
            else:
                assert runtime.step() is StepStatus.ADVANCED
        observation = runtime.optimizer.observation
        evaluations = observation.archives["evaluations"]
        assert observation.fe == len(evaluations)
        failed = np.asarray(evaluations.get_array("failed"), dtype=bool)
        successful = np.flatnonzero(~failed)
        assert len(successful) == len(calls)
        evaluation_x = evaluations.get_array("x")
        evaluation_f = evaluations.get_array("f")
        for row, (x, value) in zip(successful, calls, strict=True):
            assert np.allclose(evaluation_x[row], x)
            assert float(evaluation_f[row, 0]) == pytest.approx(value)
        assert int(failed.sum()) == len(evaluations) - len(calls)


def test_a_failed_step_retry_keeps_both_attempts_in_evaluations(
    checked_runtime: Any,
) -> None:
    calls = {"count": 0}

    def objective(x: Any) -> float:
        calls["count"] += 1
        if calls["count"] == 1:
            raise ValueError("transient failure")
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    optimizer = Optimizer(
        Problem(
            objective,
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[0.0, 0.0],
            ub=[1.0, 1.0],
        ),
        strategy=_direct(_SteadyStrategy()),
        initializer=_RowsInitializer([[0.2, 0.2]]),
        termination=max_gen(0),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        with pytest.raises(ValueError, match="transient failure"):
            runtime.step()
        assert runtime.step() is StepStatus.ADVANCED
        evaluations = runtime.optimizer.observation.archives["evaluations"]
        assert len(evaluations) == 2
        assert evaluations.get_array("failed").tolist() == [True, False]
        assert len(set(evaluations.get_array("status_code").tolist())) == 2
        assert len(runtime.optimizer.observation.archive) == 1


def test_removing_last_method_archive_declaration_hides_the_archive(
    checked_runtime: Any,
) -> None:
    class Writer(Algorithm):
        writes = ("archives.elite",)

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            return _candidate(population, [[0.4, 0.5]])

        def tell(self, population, offspring, feedback, *, comparator):
            del feedback, comparator
            self.archives["elite"] = offspring
            return population

    class Plain(Algorithm):
        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            return _candidate(population, [[0.4, 0.5]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=_direct(Writer()),
        initializer=_RowsInitializer([[0.2, 0.2]]),
        termination=max_gen(3),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        if len(runtime.optimizer.observation.archives["elite"]) == 0:
            assert runtime.step() is StepStatus.ADVANCED
        assert len(runtime.optimizer.observation.archives["elite"]) == 1
        runtime.request(ReplaceComponent("strategy.algorithm", Plain()))
        assert runtime.step() is StepStatus.ADVANCED
        observation = runtime.optimizer.observation
        assert "elite" not in observation.archives
        assert {"main", "pareto", "evaluations"} <= set(observation.archives)


def test_dynamic_method_archive_declarations_update_and_validate_at_commit(
    checked_runtime: Any,
) -> None:
    from saealib.component.parameters import runtime_parameters

    @runtime_parameters("active", "orphan")
    class Dynamic(Component):
        def __init__(self) -> None:
            self.active = True
            self.orphan = False

        @property
        def writes(self) -> tuple[str, ...]:
            return ("archives.dynamic",) if self.active else ()

        @property
        def reads(self) -> tuple[str, ...]:
            return ("archives.orphan",) if self.orphan else ()

    dynamic = Dynamic()
    optimizer = Optimizer(
        _problem(),
        strategy=_direct(_SteadyStrategy()),
        initializer=_RowsInitializer([[0.2, 0.2]]),
        termination=max_gen(5),
    )
    optimizer.extra = dynamic
    with checked_runtime(optimizer, seed=0, on_rejection="stop") as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        runtime.request(SetParameter("extra", "active", False))
        assert runtime.step() is StepStatus.ADVANCED
        assert "dynamic" not in runtime.optimizer.observation.archives
        runtime.request(SetParameter("extra", "active", True))
        assert runtime.step() is StepStatus.ADVANCED
        assert len(runtime.optimizer.observation.archives["dynamic"]) == 0
        runtime.request(SetParameter("extra", "orphan", True))
        with pytest.raises(ReplacementRejectedError) as refused:
            runtime.step()
        assert any(
            item.code == "missing_archive_writer" for item in refused.value.diagnostics
        )


def test_method_archive_and_evaluation_columns_migrate_together() -> None:
    class MarkerColumns(Component):
        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [PopulationAttribute("marker", np.int64, (), default=-1)]

    class BothColumns(Component):
        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [
                PopulationAttribute("marker", np.int64, (), default=-1),
                PopulationAttribute("score", np.float64, (), default=7.5),
            ]

    class ArchiveStrategy(ScriptedStrategy):
        writes = ("archives.elite",)

        def _candidates(self, population: Population, attempt: int) -> Population:
            candidates = super()._candidates(population, attempt)
            markers = np.arange(len(candidates), dtype=np.int64) + attempt * 10
            candidates.update_array("marker", markers)
            return candidates

        def apply_results(self, results, population, archive, *, comparator=None):
            if len(self.archives["elite"]) == 0:
                self.archives["elite"] = results.candidates
            return super().apply_results(
                results, population, archive, comparator=comparator
            )

    strategy = ArchiveStrategy(n=4)
    columns = MarkerColumns()
    strategy.columns = columns
    runtime = scripted_runtime(strategy)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        first = runtime.optimization.observation
        assert len(first.archives["elite"]) == 4
        elite_markers = first.archives["elite"].get_array("marker").tolist()
        evaluation_markers = first.archives["evaluations"].get_array("marker").tolist()
        assert len(evaluation_markers) == 4
        runtime.request(
            ReplaceComponent(runtime.tree.position_of(columns), BothColumns())
        )
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        observation = runtime.optimization.observation
        elite = observation.archives["elite"]
        evaluations = observation.archives["evaluations"]
        assert "score" in elite.schema
        assert "score" in evaluations.schema
        assert "marker" in elite.schema
        assert "marker" in evaluations.schema
        assert len(elite) == 4
        assert elite.get_array("marker").tolist() == elite_markers
        assert elite.get_array("score").tolist() == [7.5] * 4
        assert len(evaluations) == 8
        assert evaluations.get_array("marker").tolist()[:4] == evaluation_markers
        assert evaluations.get_array("score").tolist()[:4] == [7.5] * 4
    finally:
        runtime.close()


def test_failed_step_rolls_back_published_evaluations_until_retry() -> None:
    strategy = ScriptedStrategy(n=2)
    runtime = scripted_runtime(strategy)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        published = runtime.optimization.observation.archives["evaluations"]
        assert len(published) == 2
        ids = published.get_array("id").tolist()
        strategy.fail_apply_on[2] = RuntimeError("apply failed")
        with pytest.raises(RuntimeError, match="apply failed"):
            settle_runtime(runtime)
        current = runtime.optimization.observation.archives["evaluations"]
        assert len(current) == 2
        assert current.get_array("id").tolist() == ids
        del strategy.fail_apply_on[2]
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert len(runtime.optimization.observation.archives["evaluations"]) == 4
    finally:
        runtime.close()


def test_rebuild_warning_names_other_method_archives_and_evaluations(
    checked_runtime: Any,
) -> None:
    class Declares(Component):
        writes = ("archives.elite",)

    optimizer = Optimizer(
        _problem(),
        strategy=_direct(_SteadyStrategy()),
        initializer=_RowsInitializer([[0.2, 0.2]]),
        termination=max_gen(2),
    )
    optimizer.extra = Declares()
    with checked_runtime(optimizer, seed=1, on_rejection="stop") as runtime:
        runtime.step()
        with pytest.warns(RuntimeWarning, match="rebuilt it and reset") as caught:
            runtime.request(SetParameter("strategy", "n_offspring", 2))
        runtime.step()
    message = str(caught[0].message)
    for name in ("archives.evaluations", "archives.elite"):
        assert name in message


def test_partial_and_multi_row_updates_keep_every_evaluation_row() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[0] = [("partial", 2), ("complete", 0)]
    runtime = scripted_runtime(ScriptedStrategy(n=4), evaluator)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        evaluations = runtime.optimization.observation.archives["evaluations"]
        assert len(evaluations) == 4
        assert sorted(evaluations.get_array("id").tolist()) == [0, 1, 2, 3]
        assert evaluations.get_array("failed").tolist() == [False] * 4
    finally:
        runtime.close()


def test_retry_attempts_keep_failed_and_completed_evaluation_records() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("fail", 0), ("complete", 0)]
    runtime = scripted_runtime(ScriptedStrategy(n=4), evaluator, retry_limit=1)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        evaluations = runtime.optimization.observation.archives["evaluations"]
        assert len(evaluations) == 8
        assert evaluations.get_array("failed").tolist() == [True] * 4 + [False] * 4
        assert evaluations.get_array("attempt").tolist() == [0] * 4 + [1] * 4
        assert evaluations.get_array("id").tolist()[:4] == [0, 1, 2, 3]
        assert evaluations.get_array("id").tolist()[4:] == [0, 1, 2, 3]
    finally:
        runtime.close()


@pytest.mark.parametrize(
    ("mode", "path"),
    [
        ("failed_reread_shared", "shared.v"),
        ("failed_reread_archive", "archives.elite"),
    ],
)
def test_a_failed_reread_does_not_authorize_a_stale_write(
    mode: str, path: str, checked_runtime: Any
) -> None:
    with checked_runtime(_shared_optimizer(mode, generations=3), seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(RuntimeError, match="failed after writes"):
            runtime.step()
        with pytest.raises(ConfigurationError) as stale:
            runtime.step()
        assert stale.value.code == "stale_access_write"
        assert path in str(stale.value)


def test_partial_delivery_keeps_evaluation_time_custom_columns(
    checked_runtime: Any,
) -> None:
    class TagColumns(Component):
        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [PopulationAttribute("tag", np.int64, (), default=-1)]

    finals: list[bool] = []

    class MutatingStrategy(ScriptedStrategy):
        def _candidates(self, population, attempt):
            candidates = super()._candidates(population, attempt)
            candidates.update_array(
                "tag", np.arange(len(candidates), dtype=np.int64) + 10
            )
            return candidates

        def apply_results(self, results, population, archive, *, comparator=None):
            finals.append(bool(results.final))
            if not results.final:
                results.candidates.update_array(
                    "tag", np.full(len(results.candidates), 777, dtype=np.int64)
                )
            return super().apply_results(
                results, population, archive, comparator=comparator
            )

    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("partial", 2), ("silent", 0), ("complete", 0)]
    node = MutatingStrategy(n=4, completion="partial_allowed")
    node.columns = TagColumns()
    optimizer = ScriptedOptimizer(
        sphere_problem_bounded_by_five(),
        strategy=node,
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=11, evaluator=evaluator) as runtime:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert False in finals
        observation = runtime.optimizer.observation
        main = observation.archives["main"]
        evaluations = observation.archives["evaluations"]
        assert main.get_array("tag").tolist() == [10, 11, 12, 13]
        assert evaluations.get_array("tag").tolist() == [10, 11, 12, 13]


def test_retry_evaluation_ids_resolve_to_the_retained_genomes() -> None:
    class LabelColumns(Component):
        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [PopulationAttribute("label", object, (), default=None)]

    class LabelledStrategy(ScriptedStrategy):
        def _candidates(self, population, attempt):
            candidates = super()._candidates(population, attempt)
            labels = np.empty(len(candidates), dtype=object)
            for row in range(len(candidates)):
                labels[row] = {"attempt": attempt, "row": row}
            candidates.update_array("label", labels)
            return candidates

    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("complete", 0)]
    node = LabelledStrategy(n=2, completion="partial_allowed", vary=True)
    node.columns = LabelColumns()
    node.fail_apply_on[1] = RuntimeError("the node refused")
    runtime = scripted_runtime(node, evaluator, seed=113, failed_trial_results="budget")
    try:
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert runtime.step() is StepStatus.ADVANCED
        mapping = runtime.optimization.orphan_ids(0)
        observation = runtime.optimization.observation
        main = observation.archives["main"]
        evaluations = observation.archives["evaluations"]
        main_rows = {
            int(candidate_id): row
            for row, candidate_id in enumerate(main.get_array("id").tolist())
        }
        evaluation_ids = evaluations.get_array("id").tolist()
        assert set(mapping.values()) <= set(evaluation_ids)
        for row, candidate_id in enumerate(evaluation_ids):
            assert int(candidate_id) in main_rows
            main_row = main_rows[int(candidate_id)]
            assert np.allclose(
                evaluations.get_array("x")[row], main.get_array("x")[main_row]
            )
            assert not bool(evaluations.get_array("failed")[row])
            main_label = main.get_array("label")[main_row]
            assert type(main_label) is dict
            assert evaluations.get_array("label")[row] == main_label
    finally:
        runtime.close()


def test_object_custom_columns_keep_container_cells_through_evaluation(
    checked_runtime: Any,
) -> None:
    class Containers(Algorithm):
        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [PopulationAttribute("tag", object, (), default=None)]

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            candidates = _candidate(population, [[0.9, 0.9]])
            labels = np.empty(1, dtype=object)
            labels[0] = (7, 8)
            candidates.update_array("tag", labels)
            return candidates

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    points = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8], [0.9, 0.9]]
    expected = [
        {"a": 1},
        [1, 2],
        (3, 4),
        np.array([5, 6]),
        (7, 8),
    ]
    labels = np.empty(4, dtype=object)
    for row, value in enumerate(expected[:4]):
        labels[row] = value
    optimizer = Optimizer(
        _problem(),
        strategy=_direct(Containers()),
        initializer=_RowsInitializer(points[:4], tag=labels),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
        observation = runtime.optimizer.observation
        for archive in (
            observation.archives["main"],
            observation.archives["evaluations"],
        ):
            x = archive.get_array("x")
            tags = archive.get_array("tag")
            for point, value in zip(points, expected, strict=True):
                rows = np.flatnonzero(np.all(np.isclose(x, point), axis=1))
                assert len(rows) == 1
                cell = tags[int(rows[0])]
                if isinstance(value, np.ndarray):
                    assert isinstance(cell, np.ndarray)
                    assert np.array_equal(cell, value)
                else:
                    assert type(cell) is type(value)
                    assert cell == value


def test_string_bytes_and_byte_swapped_columns_flow_through_archives_and_extract(
    checked_runtime: Any,
) -> None:
    class NamedColumns(Algorithm):
        reads = ("archives.main",)
        writes = ("archives.snapshot",)

        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [
                PopulationAttribute("operator", np.dtype("U8"), (), default=""),
                PopulationAttribute("raw", np.dtype("S8"), (), default=b""),
                PopulationAttribute("swapped", np.dtype(">f8"), (), default=0.0),
                PopulationAttribute("pair", np.dtype("U4"), (2,), default=""),
            ]

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            candidates = _candidate(population, [[0.4, 0.5]])
            candidates.update_array("operator", np.array(["c"], dtype="U8"))
            candidates.update_array("raw", np.array([b"z"], dtype="S8"))
            candidates.update_array("swapped", np.array([3.5], dtype=">f8"))
            candidates.update_array("pair", np.array([["cc", "dd"]], dtype="U4"))
            return candidates

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            if len(self.archives["main"]):
                self.archives["snapshot"] = self.archives["main"]
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=_direct(NamedColumns()),
        initializer=_RowsInitializer(
            [[0.2, 0.3], [0.7, 0.8]],
            operator=np.array(["ab", ""], dtype="U8"),
            raw=np.array([b"xy", b""], dtype="S8"),
            swapped=np.array([1.5, 2.5], dtype=">f8"),
            pair=np.array([["aa", "bb"], ["", ""]], dtype="U4"),
        ),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
        observation = runtime.optimizer.observation
        main = observation.archives["main"]
        pareto = observation.archives["pareto"]
        evaluations = observation.archives["evaluations"]
        snapshot = observation.archives["snapshot"]
        population = observation.population
        assert main.get_array("operator").dtype == np.dtype("U8")
        assert main.get_array("operator").tolist() == ["ab", "", "c"]
        assert main.get_array("raw").dtype == np.dtype("S8")
        assert main.get_array("raw").tolist() == [b"xy", b"", b"z"]
        assert main.get_array("swapped").dtype == np.dtype(">f8")
        np.testing.assert_array_equal(main.get_array("swapped"), [1.5, 2.5, 3.5])
        assert main.get_array("pair").tolist() == [
            ["aa", "bb"],
            ["", ""],
            ["cc", "dd"],
        ]
        for archive in (pareto, snapshot, population):
            assert archive.get_array("operator").dtype == np.dtype("U8")
            assert archive.get_array("raw").dtype == np.dtype("S8")
            assert archive.get_array("swapped").dtype == np.dtype(">f8")
            assert archive.get_array("pair").dtype == np.dtype("U4")
            assert len(archive) > 0
            for row in range(len(archive)):
                matches = np.flatnonzero(
                    np.all(
                        np.isclose(
                            main.get_array("x"),
                            archive.get_array("x")[row],
                        ),
                        axis=1,
                    )
                )
                assert len(matches) == 1
                main_row = int(matches[0])
                assert (
                    archive.get_array("operator")[row]
                    == main.get_array("operator")[main_row]
                )
                assert archive.get_array("raw")[row] == main.get_array("raw")[main_row]
                assert (
                    archive.get_array("swapped")[row]
                    == main.get_array("swapped")[main_row]
                )
                np.testing.assert_array_equal(
                    archive.get_array("pair")[row],
                    main.get_array("pair")[main_row],
                )
        assert evaluations.get_array("operator").dtype == np.dtype("U8")
        assert set(evaluations.get_array("operator").tolist()) == {"ab", "", "c"}
        assert evaluations.get_array("raw").dtype == np.dtype("S8")
        assert set(evaluations.get_array("raw").tolist()) == {b"xy", b"", b"z"}
        assert evaluations.get_array("swapped").dtype == np.dtype(">f8")
        assert set(evaluations.get_array("swapped").tolist()) == {1.5, 2.5, 3.5}
        assert {tuple(row) for row in evaluations.get_array("pair").tolist()} == {
            ("aa", "bb"),
            ("", ""),
            ("cc", "dd"),
        }
        for archive in (main, pareto, evaluations, snapshot):
            extracted = archive.extract(np.arange(len(archive), dtype=np.intp))
            assert extracted.get_array("operator").dtype == np.dtype("U8")
            assert extracted.get_array("raw").dtype == np.dtype("S8")
            assert extracted.get_array("swapped").dtype == np.dtype(">f8")
            assert extracted.get_array("pair").dtype == np.dtype("U4")
            assert (
                extracted.get_array("operator").tolist()
                == archive.get_array("operator").tolist()
            )
            assert (
                extracted.get_array("raw").tolist() == archive.get_array("raw").tolist()
            )
            np.testing.assert_array_equal(
                extracted.get_array("swapped"),
                archive.get_array("swapped"),
            )
            assert (
                extracted.get_array("pair").tolist()
                == archive.get_array("pair").tolist()
            )
        extracted_population = population.extract(
            np.arange(len(population), dtype=np.intp)
        )
        assert extracted_population.get_array("operator").dtype == np.dtype("U8")
        assert extracted_population.get_array("raw").dtype == np.dtype("S8")
        assert extracted_population.get_array("swapped").dtype == np.dtype(">f8")
        assert (
            extracted_population.get_array("operator").tolist()
            == population.get_array("operator").tolist()
        )
        assert (
            extracted_population.get_array("raw").tolist()
            == population.get_array("raw").tolist()
        )


def test_variable_length_string_columns_flow_through_archives(
    checked_runtime: Any,
) -> None:
    string_dtype = getattr(getattr(np, "dtypes", None), "StringDType", None)
    if string_dtype is None:
        pytest.skip("NumPy 1.x has no StringDType")

    class Named(Direct):
        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [PopulationAttribute("operator", string_dtype(), (), default="")]

    optimizer = Optimizer(
        _problem(),
        strategy=Named(2),
        initializer=_RowsInitializer([[0.1, 0.2], [0.3, 0.4]]),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
        observation = runtime.optimizer.observation
        for archive in (
            observation.archives["main"],
            observation.archives["pareto"],
            observation.archives["evaluations"],
        ):
            assert archive.get_array("operator").dtype == string_dtype()
            assert archive.get_array("operator").tolist() == [""] * len(archive)


def test_mutable_object_cells_are_isolated_on_assignment_and_reads(
    checked_runtime: Any,
) -> None:
    seen: dict[str, Any] = {}

    class Labelled(Algorithm):
        reads = (
            "archives.main",
            "archives.evaluations",
            "archives.elite",
            "progress.step",
        )
        writes = ("archives.elite",)

        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [PopulationAttribute("label", object, (), default=None)]

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            if self.progress.step == 1:
                source = population.extract(np.arange(len(population), dtype=np.intp))
                self.archives["elite"] = source
                source.get_array("label")[0]["nested"]["value"] = 99
                snapshot = self.archives["elite"]
                snapshot.get_array("label")[0]["nested"]["value"] = 42
                snapshot.label[0]["nested"]["value"] = 77
                seen["snapshot_label"] = snapshot.get_array("label")[0]["nested"][
                    "value"
                ]
                seen["source_label"] = source.get_array("label")[0]["nested"]["value"]
                seen["archive_label"] = self.archives["elite"].get_array("label")[0][
                    "nested"
                ]["value"]
            candidate = _candidate(population, [[0.4, 0.5]])
            candidate._data["label"][0] = {"nested": {"value": 5}}
            return candidate

        def tell(self, population, offspring, feedback, *, comparator):
            del feedback, comparator
            label = offspring.get_array("label")[0]
            if isinstance(label, dict):
                label["nested"]["value"] = 66
                seen["tell_label"] = label["nested"]["value"]
            return population

    initial_label = {"nested": {"value": 0}}
    optimizer = Optimizer(
        _problem(),
        strategy=_direct(Labelled()),
        initializer=_RowsInitializer(
            [[0.2, 0.3]], label=np.array([initial_label], dtype=object)
        ),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        initial = runtime.optimizer.observation
        assert initial.archives["main"].get_array("label")[0]["nested"]["value"] == 0
        initial_label["nested"]["value"] = 55
        assert initial.archives["main"].get_array("label")[0]["nested"]["value"] == 0
        initial_label["nested"]["value"] = 0
        assert runtime.step() is StepStatus.ADVANCED
        observation = runtime.optimizer.observation
        for archive in (
            observation.archives["main"],
            observation.archives["evaluations"],
            observation.archives["elite"],
        ):
            assert archive.get_array("label")[0]["nested"]["value"] == 0
        for archive in (
            observation.archives["main"],
            observation.archives["evaluations"],
        ):
            row = int(
                np.flatnonzero(
                    np.all(np.isclose(archive.get_array("x"), [0.4, 0.5]), axis=1)
                )[0]
            )
            assert archive.get_array("label")[row]["nested"]["value"] == 5
        observed = observation.archives["main"].get_array("label")[0]
        observed["nested"]["value"] = 88
        assert (
            observation.archives["main"].get_array("label")[0]["nested"]["value"] == 0
        )
        assert initial.archives["main"].get_array("label")[0]["nested"]["value"] == 0
    assert seen == {
        "source_label": 99,
        "snapshot_label": 0,
        "archive_label": 0,
        "tell_label": 66,
    }


def test_extract_from_archive_argument_isolates_object_cells(
    checked_runtime: Any,
) -> None:
    seen: dict[str, Any] = {}

    class Tagged(Algorithm):
        reads = ("archives.main", "archives.evaluations", "progress.step")

        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [PopulationAttribute("tag", object, (), default=None)]

        def ask(self, population, archive, *, n_offspring, comparator):
            del n_offspring, comparator
            if self.progress.step == 1:
                rows = archive.extract(np.arange(len(archive), dtype=np.intp))
                rows.get_array("tag")[-1]["nested"]["value"] = 99
                seen["extracted"] = rows.get_array("tag")[-1]["nested"]["value"]
            candidate = _candidate(population, [[0.4, 0.5]])
            tag = np.empty(1, dtype=object)
            tag[0] = {"nested": {"value": 5}}
            candidate.update_array("tag", tag)
            return candidate

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    initial_tag = np.empty(1, dtype=object)
    initial_tag[0] = {"nested": {"value": 0}}
    optimizer = Optimizer(
        _problem(),
        strategy=_direct(Tagged()),
        initializer=_RowsInitializer([[0.2, 0.3]], tag=initial_tag),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        observation = runtime.optimizer.observation
        for archive in (
            observation.archives["main"],
            observation.archives["evaluations"],
        ):
            x = archive.get_array("x")
            for point, expected in (([0.2, 0.3], 0), ([0.4, 0.5], 5)):
                rows = np.flatnonzero(np.all(np.isclose(x, point), axis=1))
                assert len(rows) == 1
                value = archive.get_array("tag")[int(rows[0])]["nested"]["value"]
                assert value == expected
    assert seen == {"extracted": 99}


def test_extract_from_named_archive_view_isolates_object_cells_after_failure(
    checked_runtime: Any,
) -> None:
    state = {"failed": False}

    class Tagged(Algorithm):
        reads = ("archives.evaluations", "progress.step")

        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [PopulationAttribute("tag", object, (), default=None)]

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            if self.progress.step == 1 and not state["failed"]:
                log = self.archives["evaluations"]
                rows = log.extract(np.arange(len(log), dtype=np.intp))
                rows.get_array("tag")[-1]["nested"]["value"] = "changed"
                state["failed"] = True
                raise RuntimeError("failed after changing an extracted row")
            candidate = _candidate(population, [[0.4, 0.5]])
            tag = np.empty(1, dtype=object)
            tag[0] = {"nested": {"value": 5}}
            candidate.update_array("tag", tag)
            return candidate

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    initial_tag = np.empty(1, dtype=object)
    initial_tag[0] = {"nested": {"value": 0}}
    optimizer = Optimizer(
        _problem(),
        strategy=_direct(Tagged()),
        initializer=_RowsInitializer([[0.2, 0.3]], tag=initial_tag),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        old = runtime.optimizer.observation
        assert old.archives["evaluations"].get_array("tag")[-1]["nested"]["value"] == 0
        with pytest.raises(
            RuntimeError, match="failed after changing an extracted row"
        ):
            runtime.step()
        assert runtime.optimizer.observation is old
        assert old.archives["evaluations"].get_array("tag")[-1]["nested"]["value"] == 0
        assert old.archives["main"].get_array("tag")[-1]["nested"]["value"] == 0
        assert runtime.step() is StepStatus.ADVANCED
        observation = runtime.optimizer.observation
        for archive in (
            observation.archives["main"],
            observation.archives["evaluations"],
        ):
            x = archive.get_array("x")
            for point, expected in (([0.2, 0.3], 0), ([0.4, 0.5], 5)):
                rows = np.flatnonzero(np.all(np.isclose(x, point), axis=1))
                assert len(rows) == 1
                value = archive.get_array("tag")[int(rows[0])]["nested"]["value"]
                assert value == expected
        assert old.archives["main"].get_array("tag")[0]["nested"]["value"] == 0
        assert old.archives["evaluations"].get_array("tag")[0]["nested"]["value"] == 0


def test_extract_from_published_observation_isolates_object_cells(
    checked_runtime: Any,
) -> None:
    class Tagged(Algorithm):
        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [PopulationAttribute("tag", object, (), default=None)]

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            candidate = _candidate(population, [[0.4, 0.5]])
            tag = np.empty(1, dtype=object)
            tag[0] = {"nested": {"value": 5}}
            candidate.update_array("tag", tag)
            return candidate

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    initial_tag = np.empty(1, dtype=object)
    initial_tag[0] = {"nested": {"value": 0}}
    optimizer = Optimizer(
        _problem(),
        strategy=_direct(Tagged()),
        initializer=_RowsInitializer([[0.2, 0.3]], tag=initial_tag),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        old = runtime.optimizer.observation
        for view in (
            old.archives["main"],
            old.archives["evaluations"],
            old.population,
        ):
            rows = view.extract(np.arange(len(view), dtype=np.intp))
            rows.get_array("tag")[0]["nested"]["value"] = 77
            assert old.archives["main"].get_array("tag")[0]["nested"]["value"] == 0
            assert (
                old.archives["evaluations"].get_array("tag")[0]["nested"]["value"] == 0
            )
            assert old.population.get_array("tag")[0]["nested"]["value"] == 0
        assert runtime.step() is StepStatus.ADVANCED
        observation = runtime.optimizer.observation
        assert observation.archives["main"].get_array("tag")[0]["nested"]["value"] == 0
        assert (
            observation.archives["evaluations"].get_array("tag")[0]["nested"]["value"]
            == 0
        )


def test_assigned_duplicate_point_with_different_values_warns(
    checked_runtime: Any,
) -> None:
    class AssignDuplicates(Algorithm):
        writes = ("archives.elite",)

        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [PopulationAttribute("tag", np.int64, (), default=-1)]

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            source = _candidate(population, [[0.2, 0.2], [0.2, 0.2]])
            source.update_array("tag", np.array([1, 2], dtype=np.int64))
            self.archives["elite"] = source
            return _candidate(population, [[0.4, 0.4]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=_direct(AssignDuplicates()),
        initializer=_RowsInitializer([[0.1, 0.1]]),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        with pytest.warns(RuntimeWarning, match="different values"):
            runtime.run()
        elite = runtime.optimizer.observation.archives["elite"]
        assert elite.get_array("tag").tolist() == [1]


def test_archive_assignment_keeps_one_row_per_point_and_resolves_aliases(
    checked_runtime: Any,
) -> None:
    class CopiesEvaluations(Algorithm):
        reads = ("archives.evaluations", "progress.step")
        writes = ("archives.elite",)

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            if self.progress.step == 1:
                self.archives["elite"] = self.archives["evaluations"]
            return _candidate(population, [[0.5, 0.5]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=_direct(CopiesEvaluations()),
        initializer=_RowsInitializer([[0.2, 0.3], [0.2, 0.3]]),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        elite = runtime.optimizer.observation.archives["elite"]
        assert len(elite) == 1
        assert elite.get_array("id").tolist() == [0]
        assert elite.resolve([0, 1]).tolist() == [0, 0]
        assert elite.get_array("x").round(6).tolist() == [[0.2, 0.3]]


def test_unnumbered_rows_assigned_in_ask_share_main_candidate_ids(
    checked_runtime: Any,
) -> None:
    seen: dict[str, Any] = {}

    class AssignsInAsk(Algorithm):
        reads = ("archives.main", "archives.elite", "progress.step")
        writes = ("archives.elite",)

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            if self.progress.step == 1:
                candidates = _candidate(population, [[0.4, 0.4], [0.6, 0.6]])
                self.archives["elite"] = candidates
                seen["assigned"] = self.archives["elite"].get_array("id").tolist()
                seen["candidates"] = candidates.get_array("id").tolist()
                return candidates
            return _candidate(population, [[0.2, 0.2]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=_direct(AssignsInAsk()),
        initializer=_RowsInitializer([[0.2, 0.3]]),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        observation = runtime.optimizer.observation
        main = observation.archives["main"]
        elite = observation.archives["elite"]
        assert -1 not in seen["assigned"]
        assert seen["assigned"] == seen["candidates"]
        assert elite.get_array("id").tolist() == seen["assigned"]
        for x, candidate_id in zip(
            elite.get_array("x").round(6).tolist(),
            elite.get_array("id").tolist(),
            strict=True,
        ):
            main_rows = np.flatnonzero(
                np.all(np.isclose(main.get_array("x").round(6), x), axis=1)
            )
            assert main.get_array("id")[main_rows].tolist() == [candidate_id]


def test_archive_assignment_with_fingerprint_identity_keeps_first_rows(
    checked_runtime: Any,
) -> None:
    from saealib.space import VectorSpace

    seen: dict[str, Any] = {}

    class Assigns(Algorithm):
        reads = ("progress.step",)
        writes = ("archives.elite",)

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            if self.progress.step == 1:
                source = _candidate(
                    population,
                    [[0.2, 0.2], [0.2, 0.2], [0.4, 0.4]],
                )
                self.archives["elite"] = source
                seen["source_ids"] = source.get_array("id").tolist()
            return _candidate(population, [[0.6, 0.6]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    space = VectorSpace(2, [0.0, 0.0], [1.0, 1.0], atol=0.0, rtol=0.0)
    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        space=space,
    )
    optimizer = Optimizer(
        problem,
        strategy=_direct(Assigns()),
        initializer=_RowsInitializer([[0.1, 0.1]]),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        elite = runtime.optimizer.observation.archives["elite"]
        assert len(elite) == 2
        source_ids = seen["source_ids"]
        assert len(source_ids) == 3
        resolved = elite.resolve(source_ids).tolist()
        assert resolved[0] == resolved[1]
        assert resolved[2] != resolved[0]


@pytest.mark.parametrize(
    ("rows", "ids", "duplicate"),
    [
        ([[0.2, 0.2], [0.4, 0.4]], [5, 5], 5),
        ([[0.2, 0.2], [0.4, 0.4], [0.2, 0.2]], [5, 6, 6], 6),
    ],
)
def test_archive_assignment_refuses_duplicate_candidate_ids(
    checked_runtime: Any, rows: list[list[float]], ids: list[int], duplicate: int
) -> None:
    class Assigns(Algorithm):
        reads = ("progress.step",)
        writes = ("archives.elite",)

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            if self.progress.step == 1:
                source = population.empty_like(capacity=len(rows))
                source._extend_internal(
                    {
                        "id": np.asarray(ids, dtype=np.int64),
                        "x": np.asarray(rows, dtype=float),
                        "f": np.full((len(rows), 1), np.nan),
                        "g": np.zeros((len(rows), 0)),
                        "cv": np.zeros(len(rows)),
                    },
                    preserve_ids=True,
                    allow_duplicate_ids=True,
                )
                self.archives["elite"] = source
            return _candidate(population, [[0.6, 0.6]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=_direct(Assigns()),
        initializer=_RowsInitializer([[0.1, 0.1]]),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(
            ValidationError, match=f"Duplicate candidate id {duplicate}"
        ):
            runtime.step()
        assert len(runtime.optimizer.observation.archives["elite"]) == 0


def test_archive_assignment_refuses_rows_from_another_run(checked_runtime: Any) -> None:
    with checked_runtime(_shared_optimizer("blind"), seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        foreign = runtime.optimizer.observation.population.extract(
            np.array([0], dtype=np.intp)
        )

    class ForeignWriter(Algorithm):
        writes = ("archives.elite",)

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            self.archives["elite"] = foreign
            return _candidate(population, [[0.3, 0.3]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=_direct(ForeignWriter()),
        initializer=_RowsInitializer([[0.1, 0.1]]),
        termination=max_gen(1),
    )
    with (
        pytest.raises(ValidationError, match="another run"),
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        assert runtime.step() is StepStatus.ADVANCED
        runtime.step()


def test_a_rejected_parameter_change_restores_dynamic_archive_reads(
    checked_runtime: Any,
) -> None:
    from saealib.component.parameters import runtime_parameters

    @runtime_parameters("use_orphan")
    class DynamicReader(Component):
        def __init__(self) -> None:
            self.use_orphan = False

        @property
        def reads(self) -> tuple[str, ...]:
            return ("archives.orphan",) if self.use_orphan else ("archives.main",)

    optimizer = Optimizer(
        _problem(),
        strategy=_direct(_SteadyStrategy()),
        initializer=_RowsInitializer([[0.2, 0.2]]),
        termination=max_gen(5),
    )
    optimizer.extra = DynamicReader()
    with checked_runtime(optimizer, seed=0, on_rejection="stop") as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        runtime.request(SetParameter("extra", "use_orphan", True))
        with pytest.raises(ReplacementRejectedError) as refused:
            runtime.step()
        assert any(
            item.code == "missing_archive_writer" for item in refused.value.diagnostics
        )
        placed = runtime.optimizer.extra
        assert placed.use_orphan is False
        assert list(placed.archives) == ["main"]
        assert len(placed.archives["main"]) >= 1
        assert runtime.step() is StepStatus.ADVANCED


def test_method_archive_rows_survive_an_undeclared_interval(
    checked_runtime: Any,
) -> None:
    seen: list[list[list[float]]] = []

    class Writer(Algorithm):
        writes = ("archives.elite",)

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            elite = self.archives["elite"]
            if len(elite):
                seen.append(elite.get_array("x").round(6).tolist())
            return _candidate(population, [[0.4, 0.5]])

        def tell(self, population, offspring, feedback, *, comparator):
            del feedback, comparator
            self.archives["elite"] = offspring
            return population

    class Plain(Algorithm):
        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            return _candidate(population, [[0.4, 0.5]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=_direct(Writer()),
        initializer=_RowsInitializer([[0.2, 0.2]]),
        termination=max_gen(4),
    )
    with checked_runtime(optimizer, seed=0, on_rejection="stop") as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        if len(runtime.optimizer.observation.archives["elite"]) == 0:
            assert runtime.step() is StepStatus.ADVANCED
        saved = runtime.optimizer.observation.archives["elite"]
        saved_x = saved.get_array("x").round(6).tolist()
        assert len(saved) == 1
        runtime.request(ReplaceComponent("strategy.algorithm", Plain()))
        assert runtime.step() is StepStatus.ADVANCED
        assert "elite" not in runtime.optimizer.observation.archives
        runtime.request(ReplaceComponent("strategy.algorithm", Writer()))
        assert runtime.step() is StepStatus.ADVANCED
        assert (
            runtime.optimizer.observation.archives["elite"]
            .get_array("x")
            .round(6)
            .tolist()
            == saved_x
        )
    assert seen and seen[0] == saved_x


def test_narrowing_bounds_refreshes_every_named_archive(checked_runtime: Any) -> None:
    def problem_with_bounds(lb: float, ub: float) -> Problem:
        return Problem(
            lambda x: np.array([float(x[0]), float(x[1])]),
            dim=2,
            n_obj=2,
            direction=np.array([-1.0, -1.0]),
            lb=[lb, lb],
            ub=[ub, ub],
        )

    seen: dict[str, Any] = {}

    class BoundsInspector(Algorithm):
        reads = (
            "archives.main",
            "archives.pareto",
            "archives.evaluations",
            "archives.elite",
            "progress.step",
        )
        writes = ("archives.elite",)

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            if self.progress.step == 1:
                self.archives["elite"] = self.archives["main"]
                return _candidate(population, [[0.5, 0.5]])
            if self.progress.step == 2:
                seen["before"] = {
                    name: self.archives[name].get_array("in_bounds").tolist()
                    for name in ("main", "pareto", "evaluations", "elite")
                }
                return _candidate(population, [[0.4, 0.4]])
            return _candidate(population, [[0.2, 0.2]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    problem = problem_with_bounds(0.0, 1.0)
    optimizer = Optimizer(
        problem,
        strategy=_direct(BoundsInspector()),
        initializer=_RowsInitializer([[0.8, 0.2], [0.2, 0.8]]),
        termination=max_gen(3),
    )
    from saealib.space import VectorSpace

    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        problem._space = VectorSpace(dim=2, lb=[0.0, 0.0], ub=[0.5, 0.5])
        with pytest.warns(RuntimeWarning, match="outside the bounds"):
            assert runtime.step() is StepStatus.ADVANCED
        for name in ("main", "pareto", "evaluations", "elite"):
            assert seen["before"][name][:2] == [False, False]
        observation = runtime.optimizer.observation
        for name in ("main", "pareto", "evaluations", "elite"):
            assert observation.archives[name].get_array("in_bounds").tolist()[:2] == [
                False,
                False,
            ]


def test_archive_snapshots_keep_values_after_bounds_change(
    checked_runtime: Any,
) -> None:
    def problem_with_bounds(lb: float, ub: float) -> Problem:
        return Problem(
            lambda x: np.array([float(x[0]), float(x[1])]),
            dim=2,
            n_obj=2,
            direction=np.array([-1.0, -1.0]),
            lb=[lb, lb],
            ub=[ub, ub],
        )

    saved: dict[str, Any] = {}

    class BoundsInspector(Algorithm):
        reads = (
            "archives.main",
            "archives.pareto",
            "archives.evaluations",
            "archives.elite",
            "progress.step",
        )
        writes = ("archives.elite",)

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            if self.progress.step == 1:
                self.archives["elite"] = self.archives["main"]
                saved["snapshots"] = {
                    name: self.archives[name]
                    for name in ("main", "evaluations", "elite")
                }
                return _candidate(population, [[0.5, 0.5]])
            return _candidate(population, [[0.2, 0.2]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    from saealib.space import VectorSpace

    problem = problem_with_bounds(0.0, 1.0)
    optimizer = Optimizer(
        problem,
        strategy=_direct(BoundsInspector()),
        initializer=_RowsInitializer([[0.8, 0.2], [0.2, 0.8]]),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        old_observation = runtime.optimizer.observation
        names = ("main", "evaluations", "elite")
        before_observation = {
            name: old_observation.archives[name].get_array("in_bounds").tolist()
            for name in names
        }
        before_views = {
            name: saved["snapshots"][name].get_array("in_bounds").tolist()
            for name in names
        }
        assert all(all(values) for values in before_observation.values())
        assert all(all(values) for values in before_views.values())
        problem._space = VectorSpace(dim=2, lb=[0.0, 0.0], ub=[0.5, 0.5])
        with pytest.warns(RuntimeWarning, match="outside the bounds"):
            assert runtime.step() is StepStatus.ADVANCED
        current = runtime.optimizer.observation
        for name in names:
            assert current.archives[name].get_array("in_bounds").tolist()[:2] == [
                False,
                False,
            ]
            assert (
                old_observation.archives[name].get_array("in_bounds").tolist()
                == before_observation[name]
            )
            assert (
                saved["snapshots"][name].get_array("in_bounds").tolist()
                == before_views[name]
            )
        old_evaluations = saved["snapshots"]["evaluations"]
        extracted = old_evaluations.extract(np.arange(len(old_evaluations)))
        assert extracted.get_array("in_bounds").tolist() == before_views["evaluations"]


def test_failed_steps_and_snapshot_extraction_keep_captured_bounds(
    checked_runtime: Any,
) -> None:
    def problem_with_bounds(ub: float) -> Problem:
        return Problem(
            lambda x: np.array([float(x[0]), float(x[1])]),
            dim=2,
            n_obj=2,
            direction=np.array([-1.0, -1.0]),
            lb=[0.0, 0.0],
            ub=[ub, ub],
        )

    state: dict[str, Any] = {"fail": False, "old_view": None}
    names = ("main", "pareto", "evaluations", "elite")

    class BoundsStepper(Algorithm):
        reads = (
            "archives.main",
            "archives.pareto",
            "archives.evaluations",
            "archives.elite",
            "progress.step",
        )
        writes = ("archives.elite",)

        def ask(self, population, archive, *, n_offspring, comparator):
            del n_offspring, comparator
            if self.progress.step == 1:
                self.archives["elite"] = self.archives["main"]
                return _candidate(population, [[0.3, 0.3]])
            if self.progress.step == 2:
                self.archives["elite"] = state["old_view"]
                return _candidate(population, [[0.2, 0.2]])
            if state["fail"]:
                archive.update_array("x", np.asarray(archive.get_array("x")) + 7.0)
                self.archives["elite"] = self.archives["main"]
                raise RuntimeError("failed bounds step")
            return _candidate(population, [[0.2, 0.2]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    wide = problem_with_bounds(1.0)
    old_space = wide.space
    optimizer = Optimizer(
        wide,
        strategy=_direct(BoundsStepper()),
        initializer=_RowsInitializer([[0.8, 0.2], [0.2, 0.8]]),
        termination=max_gen(4),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        old_observation = runtime.optimizer.observation
        state["old_view"] = old_observation.archives["main"]
        old_bounds = {
            name: old_observation.archives[name].get_array("in_bounds").tolist()
            for name in names
        }
        assert all(all(values) for values in old_bounds.values())
        wide._space = problem_with_bounds(0.5).space
        with pytest.warns(RuntimeWarning, match="outside the bounds"):
            assert runtime.step() is StepStatus.ADVANCED
        current = runtime.optimizer.observation
        for name in names:
            x = current.archives[name].get_array("x")
            expected = np.all((x >= 0.0) & (x <= 0.5), axis=1)
            assert current.archives[name].get_array("in_bounds").tolist() == (
                expected.tolist()
            )
            assert (
                old_observation.archives[name].get_array("in_bounds").tolist()
                == old_bounds[name]
            )
        old_evaluations = old_observation.archives["evaluations"]
        extracted = old_evaluations.extract(np.arange(len(old_evaluations)))
        assert extracted.space is old_space
        extracted.update_array("x", extracted.get_array("x").copy())
        extracted.append(x=np.array([0.2, 0.2]))
        assert extracted.get_array("in_bounds").tolist() == [True] * len(extracted)
        before_fail = {
            name: {
                "x": current.archives[name].get_array("x").copy(),
                "in_bounds": current.archives[name].get_array("in_bounds").copy(),
            }
            for name in names
        }
        state["fail"] = True
        with pytest.raises(RuntimeError, match="failed bounds step"):
            runtime.step()
        state["fail"] = False
        after_fail = runtime.optimizer.observation
        for name in names:
            np.testing.assert_array_equal(
                after_fail.archives[name].get_array("x"), before_fail[name]["x"]
            )
            np.testing.assert_array_equal(
                after_fail.archives[name].get_array("in_bounds"),
                before_fail[name]["in_bounds"],
            )
        assert runtime.step() is StepStatus.ADVANCED
        final = runtime.optimizer.observation
        for name in names:
            x = final.archives[name].get_array("x")
            expected = np.all((x >= 0.0) & (x <= 0.5), axis=1)
            assert final.archives[name].get_array("in_bounds").tolist() == (
                expected.tolist()
            )


def test_archive_snapshots_keep_genomes_after_live_genome_update(
    checked_runtime: Any,
) -> None:
    captured: dict[str, Any] = {}

    class Capture(Algorithm):
        reads = ("archives.main",)

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            if "view" not in captured:
                captured["view"] = self.archives["main"]
            return _candidate(population, [[0.2, 0.3]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=_direct(Capture()),
        initializer=_RowsInitializer([[0.2, 0.3]]),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        view = captured["view"]
        assert len(view) == 1
        old_observation = runtime.optimizer.observation
        old_observation_x = old_observation.archive.get_array("x").copy()
        old_view_x = view.genomes.array.copy()
        live = runtime._runtime.optimization.published.archive
        replacement = np.full_like(live.get_array("x"), 9.5)
        live.update_array("x", replacement)
        np.testing.assert_array_equal(view.genomes.array, old_view_x)
        np.testing.assert_array_equal(view.get_array("x"), old_view_x)
        np.testing.assert_array_equal(
            old_observation.archive.get_array("x"), old_observation_x
        )
        np.testing.assert_array_equal(live.get_array("x"), replacement)


def test_old_evaluation_views_keep_rows_after_failed_retry(
    checked_runtime: Any,
) -> None:
    state: dict[str, Any] = {"fail": False, "snapshot": None}

    class CapturingStrategy(ScriptedStrategy):
        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
            "archives.evaluations",
        )

        def apply_results(self, results, population, archive, *, comparator=None):
            if state["fail"]:
                if state["snapshot"] is None:
                    state["snapshot"] = self.archives["evaluations"]
                raise RuntimeError("apply failed")
            return super().apply_results(
                results, population, archive, comparator=comparator
            )

    optimizer = ScriptedOptimizer(
        sphere_problem_bounded_by_five(),
        strategy=CapturingStrategy(n=2, vary=True),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=11, evaluator=ScriptedEvaluator()) as runtime:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        old_observation = runtime.optimizer.observation
        old_x = old_observation.archives["evaluations"].get_array("x").copy()
        old_ids = old_observation.archives["evaluations"].get_array("id").copy()
        state["fail"] = True
        with pytest.raises(RuntimeError, match="apply failed"):
            settle_runtime(runtime)
        failed_view = state["snapshot"]
        assert failed_view is not None
        failed_x = failed_view.get_array("x").copy()
        failed_ids = failed_view.get_array("id").copy()
        assert len(failed_view) == 4
        state["fail"] = False
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        current = runtime.optimizer.observation.archives["evaluations"]
        assert len(current) == 6
        assert not np.array_equal(current.get_array("id")[:4], failed_ids)
        for view, expected_x, expected_ids in (
            (old_observation.archives["evaluations"], old_x, old_ids),
            (failed_view, failed_x, failed_ids),
        ):
            assert len(view) == len(expected_x)
            np.testing.assert_array_equal(view.get_array("x"), expected_x)
            np.testing.assert_array_equal(view.get_array("id"), expected_ids)


def test_consecutive_failed_steps_history_matches_evaluations(
    checked_runtime: Any,
) -> None:
    points = [[0.2, 0.2], [0.5, 0.5], [0.7, 0.7]]
    current: dict[str, int | None] = {"fail": None}

    def objective(x: Any) -> float:
        array = np.asarray(x, dtype=float)
        failing = current["fail"]
        if failing is not None and np.allclose(array, points[failing]):
            raise ValueError(f"point {failing} failed")
        return float(np.sum(array**2))

    class Steady(Algorithm):
        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            return _candidate(population, [[0.2, 0.2]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    fail_points = (0, 0)
    optimizer = Optimizer(
        Problem(
            objective,
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[0.0, 0.0],
            ub=[1.0, 1.0],
        ),
        strategy=_direct(Steady()),
        initializer=_RowsInitializer(points),
        termination=max_gen(0),
    )
    with checked_runtime(
        optimizer, seed=0, history_channels=("evaluation",)
    ) as runtime:
        for index in range(len(fail_points) + 1):
            current["fail"] = fail_points[index] if index < len(fail_points) else None
            if current["fail"] is not None:
                with pytest.raises(ValueError, match=f"point {current['fail']} failed"):
                    runtime.step()
            else:
                assert runtime.step() is StepStatus.ADVANCED
        history = runtime.result().history
        assert history is not None
        channel = history.channel("evaluation")
        status_codes = channel["status_code"].tolist()
        sizes = channel["size"].tolist()
        assert status_codes == [4, 4, 3]
        assert sizes == [3, 3, 3]
        blocks = history.blocks("evaluation", "candidate_ids")
        history_ids = np.concatenate([block[:, 0] for block in blocks])
        evaluations = runtime.optimizer.observation.archives["evaluations"]
        np.testing.assert_array_equal(history_ids, evaluations.get_array("id"))
        failed_from_history = [
            bool(status == 4)
            for status, size in zip(status_codes, sizes, strict=True)
            for _ in range(size)
        ]
        assert failed_from_history == evaluations.get_array("failed").tolist()


def test_failed_evaluation_records_survive_column_migration() -> None:
    class MarkerColumns(Component):
        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [PopulationAttribute("marker", np.int64, (), default=-1)]

    class BothColumns(Component):
        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [
                PopulationAttribute("marker", np.int64, (), default=-1),
                PopulationAttribute("score", np.float64, (), default=7.5),
            ]

    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("fail", 0), ("complete", 0)]
    strategy = ScriptedStrategy(n=4)
    columns = MarkerColumns()
    strategy.columns = columns
    runtime = scripted_runtime(strategy, evaluator, retry_limit=1)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        before = runtime.optimization.observation.archives["evaluations"]
        assert before.get_array("failed").tolist() == [True] * 4 + [False] * 4
        runtime.request(
            ReplaceComponent(runtime.tree.position_of(columns), BothColumns())
        )
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        evaluations = runtime.optimization.observation.archives["evaluations"]
        assert evaluations.get_array("failed").tolist()[:8] == (
            [True] * 4 + [False] * 4
        )
        assert "score" in evaluations.schema
        assert evaluations.get_array("score").tolist()[:8] == [7.5] * 8
    finally:
        runtime.close()
