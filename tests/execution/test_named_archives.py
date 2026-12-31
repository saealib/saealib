"""Named archives, alias lookup, evaluation records, and writer versions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.warnings import allows_skipped_evaluation

from saealib import (
    GA,
    CrossoverSBX,
    DirectStrategy,
    Initializer,
    Islands,
    MutationPolynomial,
    Optimizer,
    Problem,
    ReplaceComponent,
    SerialEvaluator,
    TournamentSelection,
    TruncationSelection,
    max_gen,
)
from saealib.algorithms.base import Algorithm
from saealib.component import Component
from saealib.exceptions import ConfigurationError
from saealib.execution.driving import StepStatus
from saealib.population import Population, PopulationAttribute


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


def _direct(algorithm: Algorithm) -> DirectStrategy:
    return DirectStrategy(1, algorithm=algorithm)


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


def test_named_archives_start_empty_and_expose_library_and_method_names() -> None:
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
    with optimizer.create_runtime(seed=0) as runtime:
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
                CrossoverSBX(prob=0.9, eta=15),
                MutationPolynomial(eta=20),
                TournamentSelection(2),
                TruncationSelection(),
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

    optimizer = Optimizer(
        _problem(),
        strategy=_direct(
            GA(
                CrossoverSBX(prob=0.9, eta=15),
                MutationPolynomial(eta=20),
                TournamentSelection(2),
                TruncationSelection(),
            )
        ),
        initializer=_EmptyInitializer(),
        termination=max_gen(1),
    )
    optimizer.first = Writer()
    optimizer.second = Writer()
    optimizer.reader = Reader()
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


def test_dynamic_archive_declarations_create_and_validate_names() -> None:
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

    problem = Problem(
        lambda x: float(np.sum(np.asarray(x) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0, 0.0],
        ub=[1.0, 1.0],
        constraints=[],
    )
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
    with optimizer.create_runtime(seed=0) as runtime:
        runtime.run()
        observation = runtime.optimizer.observation
        assert {"main", "pareto", "evaluations", "c_0", "c_1"} <= set(
            observation.archives
        )
        assert len(observation.archives["c_0"]) == 1
        assert len(observation.archives["c_1"]) == 0

    assert seen["names"] == ["c_0", "c_1"]
    assert seen["sizes"] == [0, 0]


def test_alias_lookup_works_for_published_and_method_archives() -> None:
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
        optimizer.create_runtime(seed=0) as runtime,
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


@allows_skipped_evaluation
def test_evaluations_archive_records_failed_rows_and_all_receipts() -> None:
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
                CrossoverSBX(prob=0.9, eta=15),
                MutationPolynomial(eta=20),
                TournamentSelection(2),
                TruncationSelection(),
            )
        ),
        initializer=_RowsInitializer([[0.2, 0.2], [0.7, 0.7]]),
        termination=max_gen(0),
    )
    with optimizer.create_runtime(
        seed=0, evaluator=SerialEvaluator(on_failure="skip")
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


def test_evaluation_time_custom_columns_and_first_receipt_are_preserved() -> None:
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
    with optimizer.create_runtime(seed=0) as runtime:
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


def test_repeated_receipt_keeps_first_value_and_custom_columns() -> None:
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
        optimizer.create_runtime(seed=0) as runtime,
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


def test_method_archive_keeps_predicted_rows_and_objective_source() -> None:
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
    with optimizer.create_runtime(seed=0) as runtime:
        runtime.run()
        observation = runtime.optimizer.observation
        predicted = observation.archives["predicted"]
        assert predicted.get_array("objective_source").tolist() == [1]
        assert predicted.get_array("x").round(6).tolist() == [[0.6, 0.7]]
        assert predicted.get_array("f").ravel().tolist() == pytest.approx([0.125])
        assert [0.6, 0.7] not in observation.archive.get_array("x").round(6).tolist()

    assert seen == {"source": [1], "main": 1}


def test_method_archive_snapshot_isolation_and_rollback() -> None:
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
    with optimizer.create_runtime(seed=0) as runtime:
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


def test_method_archive_assignment_copies_rows_from_later_changes() -> None:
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
    with optimizer.create_runtime(seed=0) as runtime:
        runtime.run()
        stored = runtime.optimizer.observation.archives["elite"]
        assert stored.get_array("x").round(6).tolist() == [[0.4, 0.5]]
        assert np.isnan(stored.get_array("f")).all()
        held = stored.get_array("x")
        with pytest.raises(ValueError):
            held[0, 0] = 3.0

    assert seen == {"x": [[0.4, 0.5]], "f": [pytest.approx(np.nan, nan_ok=True)]}


def test_islands_keep_independent_named_archives() -> None:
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
    with root.create_runtime(seed=0) as runtime:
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


class _CoordinatedStrategy(DirectStrategy):
    reads = ("shared.v", "archives.elite", "progress.step")
    writes = ("shared.v", "archives.elite")

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.fail = False
        self.observed: list[Any] = []
        super().__init__(1, algorithm=_ReplacingProducer())

    def propose(self, population, archive, *, limit, comparator=None):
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


def _shared_optimizer(mode: str, *, shared: dict[str, Any] | None = None) -> Optimizer:
    _ROLLBACK_STATE["failed"] = False
    return Optimizer(
        _problem(),
        strategy=_CoordinatedStrategy(mode),
        initializer=_RowsInitializer([[0.1, 0.1]]),
        termination=max_gen(2),
        shared={"v": 0} if shared is None else shared,
    )


def test_stale_writes_are_refused_and_rereads_or_blind_replacement_pass() -> None:
    with (
        pytest.raises(ConfigurationError) as stale,
        _shared_optimizer("stale_shared").create_runtime(seed=0) as runtime,
    ):
        runtime.step()
        runtime.step()
    assert stale.value.code == "stale_access_write"
    assert "shared.v" in str(stale.value)

    with (
        pytest.raises(ConfigurationError) as stale_archive,
        _shared_optimizer("stale_archive").create_runtime(seed=0) as runtime,
    ):
        runtime.step()
        runtime.step()
    assert stale_archive.value.code == "stale_access_write"
    assert "archives.elite" in str(stale_archive.value)

    with _shared_optimizer("reread").create_runtime(seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        strategy = runtime.optimizer.strategy
        assert strategy is not None
        assert strategy.shared["v"] == 2

    with _shared_optimizer("blind").create_runtime(seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        strategy = runtime.optimizer.strategy
        assert strategy is not None
        assert strategy.shared["v"] == 2


def test_stale_versions_roll_back_after_a_failed_step() -> None:
    with _shared_optimizer("rollback").create_runtime(seed=0) as runtime:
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


def test_undeclared_archive_read_and_library_write_fail_at_use() -> None:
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
    with optimizer.create_runtime(seed=0) as runtime:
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
def test_evaluations_archive_is_visible_to_tell_with_current_failures() -> None:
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
    with optimizer.create_runtime(
        seed=0, evaluator=SerialEvaluator(on_failure="skip")
    ) as runtime:
        runtime.run()
    assert seen
    assert len(seen[-1][0]) == 3
    assert 0 in seen[-1][0]
    assert True in seen[-1][1]


def test_component_archives_reserved_and_dynamic_replacements() -> None:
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
    with optimizer.create_runtime(seed=0, on_rejection="stop") as runtime:
        runtime.step()
        replacement = Dynamic()
        runtime.request(ReplaceComponent("extra", replacement))
        runtime.step()
        observation = runtime.optimizer.observation
        assert "d_2" in observation.archives
        assert len(observation.archives["d_2"]) == 0
