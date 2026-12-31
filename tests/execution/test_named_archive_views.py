"""Read-only named archive views, snapshot extraction, and published views."""

from __future__ import annotations

import contextlib
import copy
import pickle
from typing import Any

import numpy as np
import pytest
from _support.problems import callable_sphere_problem, weighted_permutation_problem
from _support.strategy_builders import genome_ga

from saealib import (
    DirectStrategy,
    Initializer,
    Optimizer,
    Problem,
    ReplaceComponent,
    max_gen,
)
from saealib.algorithms.base import Algorithm
from saealib.callback import PostAskEvent
from saealib.component import Component
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution.driving import StepStatus
from saealib.initializers import GenomeInitializer
from saealib.population import (
    PermutationBatch,
    Population,
    PopulationAttribute,
)


def _problem() -> Problem:
    return callable_sphere_problem(2)


def _candidate(population: Population, rows: list[list[float]]) -> Population:
    candidates = population.empty_like(capacity=len(rows))
    candidates.extend({"x": np.asarray(rows, dtype=float)})
    return candidates


class _RowsInitializer(Initializer):
    def __init__(self, rows: list[list[float]], **columns: Any) -> None:
        self.rows = rows
        self.columns = columns
        self.n_init_archive = len(rows)
        self.n_init_population = len(rows)

    def initial_candidates(self, population, archive, *, limit):
        del archive, limit
        candidates = _candidate(population, self.rows)
        for name, value in self.columns.items():
            candidates.update_array(name, np.asarray(value))
        return candidates


class _Steady(Algorithm):
    def ask(self, population, archive, *, n_offspring, comparator):
        del archive, n_offspring, comparator
        return _candidate(population, [[0.4, 0.5]])

    def tell(self, population, offspring, feedback, *, comparator):
        del offspring, feedback, comparator
        return population


def test_archive_views_expose_read_only_snapshot_reads(
    checked_runtime: Any,
) -> None:
    seen: dict[str, Any] = {}

    class Inspector(Algorithm):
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
                main = self.archives["main"]
                pareto = self.archives["pareto"]
                assert "main" in self.archives
                assert "elite" in self.archives
                missing_name = "missing"
                assert missing_name not in self.archives
                assert list(self.archives) == [
                    "main",
                    "pareto",
                    "evaluations",
                    "elite",
                ]
                assert len(self.archives) == 4

                for name in ("", 7):
                    with pytest.raises(ValidationError, match="non-empty strings"):
                        self.archives[name]  # type: ignore[index]
                    with pytest.raises(ValidationError, match="non-empty strings"):
                        self.archives[name] = population  # type: ignore[index]
                reserved_name = "main"
                with pytest.raises(ConfigurationError) as reserved:
                    self.archives[reserved_name] = population
                assert reserved.value.code == "reserved_archive_name"

                self.archives["elite"] = main
                elite = self.archives["elite"]
                assert len(main) == 2
                assert len(elite) == 2
                assert repr(main) == "<named archive view of 2 rows>"
                assert main.get("missing") is None
                assert main.get("missing", 9) == 9
                np.testing.assert_array_equal(main.get("f"), main.get_array("f"))
                with pytest.raises(KeyError):
                    main.get_array("missing")

                assert isinstance(main.schema, type(main.schema))
                assert set(main.schema) == set(main.columns) | {"x", "id"}
                with pytest.raises(TypeError):
                    main.schema["f"] = main.schema["f"]  # type: ignore[index]
                np.testing.assert_array_equal(main.f, main.get_array("f"))
                with pytest.raises(AttributeError):
                    _ = main.unknown
                with pytest.raises(AttributeError):
                    _ = main._hidden

                columns = main.columns
                for shared in (main.get_array("f"), main.f, columns["f"]):
                    assert shared.flags.writeable is False
                with pytest.raises(TypeError):
                    columns["f"] = columns["f"]  # type: ignore[index]
                np.testing.assert_array_equal(main.candidate_ids, main.get_array("id"))
                assert main.candidate_ids.flags.writeable is False
                np.testing.assert_array_equal(
                    pareto.direction, np.array([-1.0], dtype=float)
                )
                assert pareto.direction.flags.writeable is False
                with pytest.raises(AttributeError, match="no attribute 'direction'"):
                    _ = main.direction

                with pytest.raises(AttributeError, match="read-only"):
                    main.f = 1  # type: ignore[misc]
                with pytest.raises(AttributeError, match="read-only"):
                    del main.f  # type: ignore[misc]
                with pytest.raises(TypeError, match="read-only"):
                    iter(main)
                with pytest.raises(TypeError, match="read-only"):
                    main[0]
                for copier in (
                    lambda: copy.copy(main),
                    lambda: copy.deepcopy(main),
                    lambda: pickle.dumps(main),
                ):
                    with pytest.raises(TypeError, match="cannot be copied or pickled"):
                        copier()

                sliced = main.extract(slice(0, len(main), 1))
                assert len(sliced) == 2
                np.testing.assert_array_equal(sliced.get_array("x"), main.x)
                masked = main.extract(np.array([True, False]))
                assert len(masked) == 1
                np.testing.assert_array_equal(
                    masked.get_array("x"), main.get_array("x")[:1]
                )
                empty = main.extract(np.empty(0, dtype=np.intp))
                assert len(empty) == 0
                with pytest.raises(ValidationError, match="one-dimensional"):
                    main.extract(np.array([[True, False]]))
                with pytest.raises(ValidationError, match="length must match"):
                    main.extract(np.array([True]))

                fresh = main.empty_like()
                assert len(fresh) == 0
                assert set(fresh.schema) == set(main.schema)
                assert len(main.empty_like(capacity=3)) == 0
                assert len(main.genomes) == len(main)
                assert main.resolve(0).tolist() == [0]
                with pytest.raises(ValidationError, match="one-dimensional"):
                    main.resolve([[0]])
                with pytest.raises(ValidationError, match="not in the collection"):
                    main.resolve([999])
                seen["checked"] = True
            return _candidate(population, [[0.4, 0.5]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=DirectStrategy(1, algorithm=Inspector()),
        initializer=_RowsInitializer([[0.2, 0.3], [0.7, 0.8]]),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
    assert seen == {"checked": True}


def test_archive_view_extract_keeps_captured_schema_after_column_changes(
    checked_runtime: Any,
) -> None:
    class Marker(Component):
        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [PopulationAttribute("marker", np.int64, (), default=-1)]

    class Replaced(Component):
        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [PopulationAttribute("score", np.float64, (), default=7.5)]

    saved: dict[str, Any] = {}

    class Capture(Algorithm):
        reads = ("archives.main", "progress.step")
        writes = ("archives.elite",)

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            if "view" not in saved and len(self.archives["main"]) > 0:
                saved["view"] = self.archives["main"]
            return _candidate(population, [[0.4, 0.5]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=DirectStrategy(1, algorithm=Capture()),
        initializer=_RowsInitializer(
            [[0.2, 0.3]], marker=np.array([11], dtype=np.int64)
        ),
        termination=max_gen(3),
    )
    optimizer.columns = Marker()
    with checked_runtime(optimizer, seed=0, on_rejection="stop") as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        view = saved["view"]
        assert view.get_array("marker").tolist() == [11]
        assert "score" not in view.schema
        runtime.request(ReplaceComponent("columns", Replaced()))
        assert runtime.step() is StepStatus.ADVANCED
        current = runtime.optimizer.observation.archives["main"]
        assert "score" in current.schema
        assert "marker" not in current.schema
        assert view.get_array("marker").tolist() == [11]
        extracted = view.extract(np.arange(len(view), dtype=np.intp))
        assert "marker" in extracted.schema
        assert "score" not in extracted.schema
        assert extracted.get_array("marker").tolist() == [11]
        empty = view.empty_like()
        assert "marker" in empty.schema
        assert "score" not in empty.schema


def test_observation_views_expose_get_columns_and_repr(
    checked_runtime: Any,
) -> None:
    optimizer = Optimizer(
        _problem(),
        strategy=DirectStrategy(1, algorithm=_Steady()),
        initializer=_RowsInitializer([[0.2, 0.3], [0.7, 0.8]]),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
        observation = runtime.optimizer.observation
        assert (
            repr(observation.population)
            == f"read-only Population({len(observation.population)} rows)"
        )
        assert (
            repr(observation.archive)
            == f"read-only Archive({len(observation.archive)} rows)"
        )
        assert (
            repr(observation.pareto_archive)
            == f"read-only ParetoArchive({len(observation.pareto_archive)} rows)"
        )
        np.testing.assert_array_equal(
            observation.archive.get("f"), observation.archive.get_array("f")
        )
        assert observation.archive.get("missing") is None
        assert observation.archive.get("missing", 9) == 9
        columns = observation.archive.columns
        assert set(columns) == set(observation.archive.schema) - {"x", "id"}
        assert columns["f"].flags.writeable is False
        with pytest.raises(TypeError):
            columns["f"] = columns["f"]  # type: ignore[index]
        with pytest.raises(AttributeError, match="read-only"):
            observation.archive.columns = {}  # type: ignore[misc]


class _ConditionalCopy:
    blocked = False

    def __deepcopy__(self, memo: dict[int, Any]) -> _ConditionalCopy:
        del memo
        if type(self).blocked:
            raise RuntimeError("cell cannot be copied now")
        return type(self)()


class _Labelled(Algorithm):
    reads = ("archives.main", "progress.step")

    def __init__(self) -> None:
        self.reads_outside: Any = None

    def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
        del problem
        return [PopulationAttribute("label", object, (), default=None)]

    def ask(self, population, archive, *, n_offspring, comparator):
        del archive, n_offspring, comparator
        return _candidate(population, [[0.4, 0.5]])

    def tell(self, population, offspring, feedback, *, comparator):
        del offspring, feedback, comparator
        return population

    def capture_archive_view(self) -> Any:
        return self.archives["main"]


class _StoredLabels(_RowsInitializer):
    def initial_candidates(self, population, archive, *, limit):
        candidates = super().initial_candidates(population, archive, limit=limit)
        candidates.update_array("f", np.array([[0.26], [0.76]], dtype=float))
        labels = np.empty(len(candidates), dtype=object)
        labels[0] = _ConditionalCopy()
        labels[1] = _ConditionalCopy()
        candidates.update_array("label", labels)
        return candidates


@pytest.mark.parametrize("target", ["named_view", "observation", "next_step"])
def test_uncopyable_object_cells_are_refused_when_copied(
    checked_runtime: Any, target: str
) -> None:
    _ConditionalCopy.blocked = False
    saved: dict[str, Any] = {}

    class Probe(_Labelled):
        def ask(self, population, archive, *, n_offspring, comparator):
            if "captured" not in saved:
                saved["captured"] = self.archives["main"]
            return super().ask(
                population,
                archive,
                n_offspring=n_offspring,
                comparator=comparator,
            )

    optimizer = Optimizer(
        _problem(),
        strategy=DirectStrategy(1, algorithm=Probe()),
        initializer=_StoredLabels(
            [[0.2, 0.3], [0.7, 0.8]],
            label=np.array([_ConditionalCopy(), _ConditionalCopy()], dtype=object),
        ),
        termination=max_gen(2),
    )
    try:
        expectation = (
            pytest.raises(ValidationError, match="cannot be copied")
            if target == "next_step"
            else contextlib.nullcontext()
        )
        with expectation, checked_runtime(optimizer, seed=0) as runtime:
            assert runtime.step() is StepStatus.ADVANCED
            _ConditionalCopy.blocked = True
            if target == "named_view":
                view = runtime.optimizer.strategy.algorithm.capture_archive_view()
                with pytest.raises(
                    ValidationError, match="object values in a named archive"
                ):
                    view.get_array("label")
            elif target == "observation":
                with pytest.raises(
                    ValidationError,
                    match="object column values in a published collection",
                ):
                    runtime.optimizer.observation.archive.get_array("label")
            else:
                runtime.step()
    finally:
        _ConditionalCopy.blocked = False


def test_published_view_extract_keeps_permutation_genomes(
    checked_runtime: Any,
) -> None:
    problem = weighted_permutation_problem()
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(1, algorithm=genome_ga()),
        initializer=GenomeInitializer(4, 3),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        view = runtime.optimizer.observation.archives["main"]
        extracted = view.extract(np.arange(len(view), dtype=np.intp))
        assert isinstance(extracted.genomes, PermutationBatch)
        assert len(extracted) == len(view)
        np.testing.assert_array_equal(extracted.get_array("id"), view.get_array("id"))
        np.testing.assert_array_equal(extracted.get_array("f"), view.get_array("f"))


def test_role_event_outside_a_trial_lists_published_named_archives(
    checked_runtime: Any,
) -> None:
    class EventSteady(_Steady):
        reads = ("archives.main",)
        writes = ("archives.elite",)

    optimizer = Optimizer(
        _problem(),
        strategy=DirectStrategy(1, algorithm=EventSteady()),
        initializer=_RowsInitializer([[0.2, 0.3]]),
        termination=max_gen(2),
    )
    seen: list[Any] = []
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        runtime.callbacks.register(PostAskEvent, seen.append)
        observation = runtime.optimizer.observation
        population = observation.population.extract(
            np.arange(len(observation.population), dtype=np.intp)
        )
        archive = observation.archive.extract(
            np.arange(len(observation.archive), dtype=np.intp)
        )
        runtime.optimizer.strategy.algorithm.ask(
            population,
            archive,
            n_offspring=1,
            comparator=None,
        )
        assert seen
        assert set(seen[-1].ctx.archives) == {
            "main",
            "pareto",
            "evaluations",
            "elite",
        }
        assert len(seen[-1].ctx.archives["evaluations"]) >= 1


def test_archive_view_keeps_schema_after_live_columns_change(
    checked_runtime: Any,
) -> None:
    class SchemaChanging(Algorithm):
        reads = ("archives.main", "progress.step")
        writes = ("archives.elite",)

        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [PopulationAttribute("marker", np.int64, (), default=-1)]

        def ask(self, population, archive, *, n_offspring, comparator):
            del n_offspring, comparator
            if self.progress.step == 1:
                view = self.archives["main"]
                archive.drop_columns(["marker"])
                archive.add_columns(
                    [PopulationAttribute("temp", np.int64, (), default=7)]
                )
                extracted = view.extract(np.arange(len(view), dtype=np.intp))
                assert "marker" in view.schema
                assert "temp" not in view.schema
                assert "marker" in extracted.schema
                assert "temp" not in extracted.schema
                assert extracted.get_array("marker").tolist() == [5]
                empty = view.empty_like()
                assert "marker" in empty.schema
                assert "temp" not in empty.schema
                archive.drop_columns(["temp"])
                archive.add_columns(
                    [PopulationAttribute("marker", np.int64, (), default=-1)]
                )
            return _candidate(population, [[0.4, 0.5]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=DirectStrategy(1, algorithm=SchemaChanging()),
        initializer=_RowsInitializer(
            [[0.2, 0.3]], marker=np.array([5], dtype=np.int64)
        ),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert "marker" in runtime.optimizer.observation.archives["main"].schema


def test_extending_from_published_views_points_to_extract(
    checked_runtime: Any,
) -> None:
    optimizer = Optimizer(
        _problem(),
        strategy=DirectStrategy(1, algorithm=_Steady()),
        initializer=_RowsInitializer([[0.2, 0.3], [0.7, 0.8]]),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        observation = runtime.optimizer.observation
        rows = observation.population.extract([0])
        before = rows.get_array("x").copy()
        for source in (observation.archives["main"], observation.population):
            with pytest.raises(ValidationError, match=r"call extract\(\)"):
                rows.extend(source)
            assert len(rows) == 1
            np.testing.assert_array_equal(rows.get_array("x"), before)
