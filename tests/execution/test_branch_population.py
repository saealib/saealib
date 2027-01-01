"""Branch and solve starting from a caller population."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, ClassVar

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.branch_templates import Caller, branch_template, run_branch_template
from _support.component_fixtures import ColumnSource
from _support.narrowing import require
from _support.problems import (
    branch_sphere_problem,
    shifted_maximise_sphere_problem,
    weighted_permutation_problem,
)
from _support.runtime_control import drive_to_finish
from _support.strategy_builders import genome_algorithm
from _support.strategy_nodes import ScriptedStrategy

from saealib import (
    GA,
    PSO,
    EvaluateAll,
    RandomInitializer,
    SequentialSelection,
    SerialEvaluator,
    TruncationSelection,
    max_gen,
)
from saealib.acquisition import MeanPrediction
from saealib.algorithm import pso as pso_module
from saealib.comparator import SPEA2Comparator
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution._driver import _Runtime
from saealib.execution._ledger import EvaluationPlan
from saealib.execution.driving import (
    Optimizer,
    Proposal,
    StepStatus,
)
from saealib.execution.islands import Islands
from saealib.feedback import TrueOnlyFeedback
from saealib.initializer import (
    GenomeInitializer,
    Initializer,
)
from saealib.population import Population, PopulationAttribute
from saealib.problem import Problem
from saealib.strategy import (
    GenerationBasedStrategy,
    OptimizationStrategy,
)
from saealib.strategy.direct import DirectStrategy
from saealib.strategy.ib import _apply_completed_results
from saealib.surrogate import RBFSurrogate
from saealib.surrogate.manager import GlobalSurrogateManager
from saealib.surrogate.rbf_kernel import GaussianKernel


@contextmanager
def _open(runtime: _Runtime):
    try:
        yield runtime
    finally:
        runtime.close()


def _rows(collection: Any, *names: str) -> dict[str, np.ndarray]:
    size = len(collection)
    return {
        name: np.array(collection.get_array(name)[:size], copy=True) for name in names
    }


def _same_rows(left: dict[str, np.ndarray], right: dict[str, np.ndarray]) -> None:
    assert set(left) == set(right)
    for name in left:
        np.testing.assert_array_equal(left[name], right[name])


def _same_snapshot(left: tuple[Any, ...], right: tuple[Any, ...]) -> None:
    assert left[:2] == right[:2]
    for left_rows, right_rows in zip(left[3:], right[3:], strict=True):
        _same_rows(left_rows, right_rows)


class _SpyInitializer(Initializer):
    calls: ClassVar[list[str]] = []

    def initial_candidates(self, population, archive, *, limit):
        type(self).calls.append("called")
        return population.empty_like()


class _NoCopyStrategy(ScriptedStrategy):
    def __deepcopy__(self, memo: dict[int, Any]) -> Any:
        del memo
        raise AssertionError("template copied")


class _ReevaluatePopulation(OptimizationStrategy):
    requires_surrogate = False

    def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
        del archive, limit, comparator
        candidates = population.extract(np.arange(len(population), dtype=np.intp))
        ids = np.asarray(candidates.get_array("id"), dtype=np.int64)
        return Proposal(
            candidates=candidates,
            plan=EvaluationPlan.of(ids),
            generations=1,
        )

    def apply_results(
        self, results, population, archive, *, comparator=None
    ) -> Population:
        del results, archive, comparator
        return population


class _EmptyStrategy(OptimizationStrategy):
    requires_surrogate = False

    def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
        del archive, limit, comparator
        return Proposal(candidates=population.empty_like(), generations=0)

    def apply_results(
        self, results, population, archive, *, comparator=None
    ) -> Population:
        del results, archive, comparator
        return population


def _pso_template(initializer: Any = None) -> Optimizer:
    return Optimizer(
        strategy=DirectStrategy(n_offspring=2, algorithm=PSO()),
        initializer=RandomInitializer(2, 2) if initializer is None else initializer,
        termination=max_gen(2),
    )


def test_branch_population_keeps_values_columns_duplicates_and_identity() -> None:
    _SpyInitializer.calls = []
    calls = {"n": 0}

    def counted(x: Any) -> np.ndarray:
        calls["n"] += 1
        return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

    inner_problem = branch_sphere_problem(2, func=counted)
    inner = _pso_template(_SpyInitializer())
    found: list[dict[str, Any]] = []
    source_snapshots: list[dict[str, np.ndarray]] = []
    source_holder: dict[str, Any] = {}

    class Seeded(Caller):
        def propose(self, population, archive, *, limit, comparator=None):
            if self.progress.step == 1:
                source = population.extract(np.arange(len(population), dtype=np.intp))
                source.add_columns(
                    [
                        PopulationAttribute("velocity", np.float64, (2,), default=0.0),
                        PopulationAttribute("caller_only", np.float64, (), default=0.0),
                    ]
                )
                x_values = np.array([[0.5, -0.5], [0.5, -0.5], [1.0, 2.0], [1.0, 2.0]])
                f_values = np.array([[-1.0], [-2.0], [-3.0], [-4.0]])
                velocity = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
                source.update_array("x", x_values)
                source.update_array("f", f_values)
                source.update_array("velocity", velocity)
                source.update_array("caller_only", np.array([9.0, 8.0, 7.0, 6.0]))
                source_snapshots.append(_rows(source, "id", "x", "f", "velocity"))
                run = self.branch(
                    self.inner,
                    key="seeded",
                    problem=inner_problem,
                    evaluator=SerialEvaluator(),
                    population=source,
                )
                source.update_array("x", x_values + 10.0)
                source.update_array("f", f_values + 100.0)
                assert run.step_once() is StepStatus.ADVANCED
                observation = run.observation
                assert calls["n"] == 0
                found.append(
                    {
                        "observation": observation,
                        "rows": _rows(
                            observation.population, "id", "x", "f", "velocity"
                        ),
                        "caller_only": "caller_only" in observation.population.schema,
                        "pbest": np.array(
                            observation.population.get_array("pbest_x")[
                                : len(observation.population)
                            ],
                            copy=True,
                        ),
                    }
                )
                source_holder["before_step"] = _rows(source, "id", "x", "f", "velocity")
                run.step_once()
                source_holder["after_step"] = _rows(source, "id", "x", "f", "velocity")
                for name in ("id", "x", "f", "velocity"):
                    np.testing.assert_array_equal(
                        source_holder["after_step"][name],
                        source_holder["before_step"][name],
                    )
                source_holder["archive_ids"] = run.observation.archive.get_array("id")[
                    : len(run.observation.archive)
                ].tolist()
            return Proposal(candidates=population.empty_like())

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    caller = Seeded(lambda strategy, progress: None)
    caller.inner = inner
    runtime = _runtime_configured(
        Optimizer(
            strategy=caller, initializer=RandomInitializer(4, 4), termination=max_gen(1)
        ),
        branch_sphere_problem(2),
        SerialEvaluator(),
        seed=4,
    )
    with _open(runtime):
        drive_to_finish(runtime)

    assert found
    record = found[0]
    observation = record["observation"]
    assert observation.step == 0
    assert len(observation.archive) == 0
    assert observation.fe == 0
    assert _SpyInitializer.calls == []
    assert inner.initializer is not None
    np.testing.assert_array_equal(record["rows"]["id"], source_snapshots[0]["id"])
    np.testing.assert_array_equal(record["rows"]["x"], source_snapshots[0]["x"])
    np.testing.assert_array_equal(record["rows"]["f"], source_snapshots[0]["f"])
    np.testing.assert_array_equal(
        record["rows"]["velocity"], source_snapshots[0]["velocity"]
    )
    assert record["rows"]["x"].shape == (4, 2)
    np.testing.assert_array_equal(record["rows"]["x"][0], record["rows"]["x"][1])
    np.testing.assert_array_equal(record["rows"]["x"][2], record["rows"]["x"][3])
    assert record["caller_only"] is False
    assert np.isnan(record["pbest"]).all()
    assert source_holder["archive_ids"]
    assert set(source_holder["archive_ids"]).isdisjoint(set(source_snapshots[0]["id"]))


def test_branch_population_accepts_observation_population_without_sharing_rows() -> (
    None
):
    inner = branch_template(1, 2)
    first_observations: list[Any] = []
    second_observations: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            first = strategy.branch(
                strategy.inner,
                key="first",
                problem=shifted_maximise_sphere_problem(),
                evaluator=SerialEvaluator(),
            )
            first.step_once()
            first_observations.append(first.observation)
            copy = strategy.branch(
                strategy.inner,
                key="second",
                problem=shifted_maximise_sphere_problem(),
                evaluator=SerialEvaluator(),
                population=first.observation.population,
            )
            copy.step_once()
            second_observations.append(copy.observation)

    runtime, _, _, _ = run_branch_template(
        action, branch_sphere_problem(2), attrs={"inner": inner}, generations=1, seed=6
    )
    with _open(runtime):
        drive_to_finish(runtime)
    assert first_observations and second_observations
    source = first_observations[0].population
    target = second_observations[0].population
    assert len(target) == len(source)
    np.testing.assert_array_equal(
        target.get_array("x")[: len(target)], source.get_array("x")[: len(source)]
    )
    np.testing.assert_array_equal(
        target.get_array("id")[: len(target)], source.get_array("id")[: len(source)]
    )


def test_branch_population_copies_a_permutation_population() -> None:
    problem = weighted_permutation_problem()
    inner = Optimizer(
        strategy=DirectStrategy(n_offspring=2, algorithm=genome_algorithm(problem)),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(1),
    )
    found: list[Any] = []
    source_rows: list[Any] = []

    class Seeded(Caller):
        def propose(self, population, archive, *, limit, comparator=None):
            if self.progress.step == 1:
                source = population.extract(np.arange(len(population), dtype=np.intp))
                source_rows.append(_rows(source, "id", "f"))
                run = self.branch(
                    self.inner,
                    key="permutation",
                    population=source,
                )
                assert run.step_once() is StepStatus.ADVANCED
                found.append(_rows(run.observation.population, "id", "f"))
            return Proposal(candidates=population.empty_like())

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    caller = Seeded(lambda strategy, progress: None)
    caller.inner = inner
    runtime = _runtime_configured(
        Optimizer(
            strategy=caller, initializer=GenomeInitializer(4, 4), termination=max_gen(1)
        ),
        problem,
        SerialEvaluator(),
        seed=9,
    )
    with _open(runtime):
        drive_to_finish(runtime)
    assert found and source_rows
    _same_rows(found[0], source_rows[0])


@pytest.mark.parametrize("kind", ["missing", "out_of_space", "not_population"])
def test_branch_population_refuses_bad_rows_before_copying_the_template(
    kind: str,
) -> None:
    inner = Optimizer(
        strategy=_NoCopyStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )
    errors: list[Exception] = []
    copied = {"value": False}

    class Guarded(_NoCopyStrategy):
        def __deepcopy__(self, memo: dict[int, Any]) -> Any:
            copied["value"] = True
            return super().__deepcopy__(memo)

    inner.strategy = Guarded(n=1)
    branch_problem = (
        branch_sphere_problem(2, lb=[2.0, 2.0], ub=[3.0, 3.0])
        if kind == "out_of_space"
        else shifted_maximise_sphere_problem()
    )

    class Action(Caller):
        def propose(self, population, archive, *, limit, comparator=None):
            if self.progress.step == 1:
                source = population.extract(np.arange(len(population), dtype=np.intp))
                if kind == "missing":
                    source.update_array("f", np.full((len(source), 1), np.nan))
                    value: Any = source
                elif kind == "out_of_space":
                    source.update_array("x", np.zeros((len(source), 2)))
                    value = source
                else:
                    value = 42
                with pytest.raises(ValidationError) as raised:
                    self.branch(
                        self.inner,
                        key="bad",
                        problem=branch_problem,
                        evaluator=SerialEvaluator(),
                        population=value,
                    )
                errors.append(raised.value)
            return Proposal(candidates=population.empty_like())

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    caller = Action(lambda strategy, progress: None)
    caller.inner = inner
    runtime = _runtime_configured(
        Optimizer(
            strategy=caller, initializer=RandomInitializer(2, 2), termination=max_gen(1)
        ),
        branch_sphere_problem(2),
        SerialEvaluator(),
        seed=2,
    )
    with _open(runtime):
        drive_to_finish(runtime)
    assert not copied["value"]
    assert len(errors) == 1
    message = str(errors[0])
    assert "strategy.inner" in message
    expected = {
        "missing": "receive()",
        "out_of_space": "outside the space",
        "not_population": "Population",
    }
    assert expected[kind] in message


def test_branch_population_refuses_a_template_that_cannot_start_from_rows() -> None:
    island = Optimizer(
        strategy=_NoCopyStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )
    template = Islands([island])
    errors: list[ConfigurationError] = []

    class Action(Caller):
        def propose(self, population, archive, *, limit, comparator=None):
            if self.progress.step == 1:
                source = population.extract(np.arange(len(population), dtype=np.intp))
                with pytest.raises(ConfigurationError) as raised:
                    self.branch(
                        self.tmpl,
                        key="islands",
                        evaluator=SerialEvaluator(),
                        population=source,
                    )
                errors.append(raised.value)
            return Proposal(candidates=population.empty_like())

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    caller = Action(lambda strategy, progress: None)
    caller.tmpl = template
    runtime = _runtime_configured(
        Optimizer(
            strategy=caller, initializer=RandomInitializer(1, 1), termination=max_gen(1)
        ),
        branch_sphere_problem(2),
        SerialEvaluator(),
        seed=3,
    )
    with _open(runtime):
        drive_to_finish(runtime)
    assert len(errors) == 1
    assert errors[0].code == "optimization_takes_no_rows"
    assert "strategy.tmpl" in str(errors[0])


@pytest.mark.parametrize(("dtype", "shape"), [(np.float64, (1,)), (np.int64, (2,))])
def test_branch_population_refuses_a_shared_column_of_another_kind(
    dtype: Any, shape: tuple[int, ...]
) -> None:
    inner = _pso_template(ScriptedStrategy(n=1))
    errors: list[ValidationError] = []
    second_ok: list[bool] = []

    class Action(Caller):
        def propose(self, population, archive, *, limit, comparator=None):
            if self.progress.step == 1:
                source = population.extract(np.arange(len(population), dtype=np.intp))
                source.add_columns(
                    [PopulationAttribute("velocity", dtype, shape, default=0)]
                )
                source.update_array("velocity", np.ones((len(source), *shape), dtype))
                with pytest.raises(ValidationError) as raised:
                    self.branch(
                        self.inner,
                        key="bad-shape",
                        problem=shifted_maximise_sphere_problem(),
                        evaluator=SerialEvaluator(),
                        population=source,
                    )
                errors.append(raised.value)
                source.drop_columns(["velocity"])
                good = self.branch(
                    self.inner,
                    key="bad-shape",
                    problem=shifted_maximise_sphere_problem(),
                    evaluator=SerialEvaluator(),
                    population=source,
                )
                good.step_once()
                second_ok.append(good.observation.step == 0)
            return Proposal(candidates=population.empty_like())

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    caller = Action(lambda strategy, progress: None)
    caller.inner = inner
    runtime = _runtime_configured(
        Optimizer(
            strategy=caller, initializer=RandomInitializer(2, 2), termination=max_gen(1)
        ),
        branch_sphere_problem(2),
        SerialEvaluator(),
        seed=5,
    )
    with _open(runtime):
        drive_to_finish(runtime)
    assert len(errors) == 1
    assert "strategy.inner" in str(errors[0])
    assert "velocity" in str(errors[0])
    assert second_ok == [True]


def test_ordinary_start_takes_declared_columns_from_the_proposal_candidates() -> None:
    class VelocityRows(Initializer):
        def initial_candidates(self, population, archive, *, limit):
            del archive, limit
            candidates = population.empty_like(capacity=2)
            candidates.extend(
                {
                    "x": np.array([[0.0, 0.0], [0.0, 0.0]]),
                    "f": np.array([[5.0], [3.0]]),
                    "velocity": np.array([[1.5, -2.0], [9.0, 10.0]]),
                    "pbest_x": np.array([[0.5, 0.25], [0.75, 0.125]]),
                }
            )
            return candidates

    inner = Optimizer(
        strategy=DirectStrategy(n_offspring=2, algorithm=PSO()),
        initializer=VelocityRows(),
        termination=max_gen(1),
    )
    runtime = _runtime_configured(
        inner, branch_sphere_problem(2), SerialEvaluator(), seed=1
    )
    with _open(runtime):
        assert runtime.step() is StepStatus.ADVANCED
        observation = runtime.optimization.observation
        archive = observation.archive
        population = observation.population
        assert len(archive) == 1
        assert len(population) == 1
        kept_id = int(archive.get_array("id")[0])
        assert kept_id == 0
        assert float(archive.get_array("f")[0, 0]) == 5.0
        assert int(population.get_array("id")[0]) == kept_id
        assert float(population.get_array("f")[0, 0]) == 5.0
        np.testing.assert_array_equal(
            population.get_array("velocity")[:1], [[1.5, -2.0]]
        )
        np.testing.assert_array_equal(
            population.get_array("pbest_x")[:1], [[0.5, 0.25]]
        )


def test_ordinary_start_keeps_a_column_of_python_objects() -> None:
    class Labels(ColumnSource):
        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            return [PopulationAttribute("label", object, default="none")]

    class LabelledRows(Initializer):
        def initial_candidates(self, population, archive, *, limit):
            candidates = population.empty_like(capacity=2)
            candidates.extend(
                {
                    "x": np.array([[2.0, 2.0], [1.0, 1.0]]),
                    "label": np.array(["far", "near"], dtype=object),
                }
            )
            return candidates

    strategy = ScriptedStrategy(n=1)
    strategy.columns = Labels()
    root = Optimizer(
        strategy=strategy, initializer=LabelledRows(), termination=max_gen(1)
    )
    runtime = _runtime_configured(
        root, branch_sphere_problem(2), SerialEvaluator(), seed=1
    )
    with _open(runtime):
        assert runtime.step() is StepStatus.ADVANCED
        population = runtime.optimization.observation.population
        labels = population.get_array("label").tolist()
        assert sorted(labels) == ["far", "near"]
        assert labels[0] == ("near" if population.get_array("x")[0, 0] == 1 else "far")


def test_ordinary_start_keeps_declared_columns_of_rows_it_evaluates() -> None:
    class MovingRows(Initializer):
        def initial_candidates(self, population, archive, *, limit):
            candidates = population.empty_like(capacity=2)
            candidates.extend(
                {
                    "x": np.array([[2.0, 2.0], [1.0, 1.0]]),
                    "velocity": np.array([[2.0, 0.5], [1.0, 0.25]]),
                }
            )
            return candidates

    root = Optimizer(
        strategy=DirectStrategy(n_offspring=2, algorithm=PSO()),
        initializer=MovingRows(),
        termination=max_gen(1),
    )
    runtime = _runtime_configured(
        root, branch_sphere_problem(2), SerialEvaluator(), seed=1
    )
    with _open(runtime):
        assert runtime.step() is StepStatus.ADVANCED
        population = runtime.optimization.observation.population
        assert runtime.optimization.observation.fe == 2
        np.testing.assert_array_equal(
            population.get_array("velocity")[:, 0], population.get_array("x")[:, 0]
        )


def test_ordinary_start_keeps_defaults_for_archive_rows_absent_from_candidates() -> (
    None
):
    class ExtraArchiveRow(Initializer):
        def initial_candidates(self, population, archive, *, limit):
            del limit
            archive.add(
                {
                    "x": np.array([2.0, 2.0]),
                    "f": np.array([2.0]),
                    "g": np.empty((0,)),
                    "cv": 0.0,
                    "id": 99,
                }
            )
            candidates = population.empty_like(capacity=1)
            candidates.extend(
                {
                    "x": np.array([[1.0, 1.0]]),
                    "f": np.array([[1.0]]),
                    "velocity": np.array([[1.5, -2.0]]),
                }
            )
            return candidates

    inner = Optimizer(
        strategy=DirectStrategy(n_offspring=2, algorithm=PSO()),
        initializer=ExtraArchiveRow(),
        termination=max_gen(1),
    )
    runtime = _runtime_configured(
        inner, branch_sphere_problem(2), SerialEvaluator(), seed=1
    )
    with _open(runtime):
        assert runtime.step() is StepStatus.ADVANCED
        population = runtime.optimization.observation.population
        ids = np.asarray(population.get_array("id")[: len(population)]).tolist()
        assert set(ids) == {0, 99}
        absent = ids.index(99)
        present = ids.index(0)
        np.testing.assert_array_equal(
            population.get_array("velocity")[absent], [0.0, 0.0]
        )
        np.testing.assert_array_equal(
            population.get_array("velocity")[present], [1.5, -2.0]
        )


def test_ordinary_start_keeps_a_comparator_column_from_the_archive() -> None:
    comparator = SPEA2Comparator()

    def objective(x: Any) -> np.ndarray:
        values = np.asarray(x, dtype=float)
        return np.array(
            [
                float(np.sum(values**2)),
                float(np.sum((values - 1.0) ** 2)),
            ]
        )

    problem = Problem(
        func=objective,
        dim=2,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )
    root = Optimizer(
        strategy=ScriptedStrategy(n=1),
        initializer=RandomInitializer(6, 3),
        termination=max_gen(1),
        comparator=comparator,
    )
    runtime = _runtime_configured(root, problem, SerialEvaluator(), seed=5)
    with _open(runtime):
        assert runtime.step() is StepStatus.ADVANCED
        observation = runtime.optimization.observation
        archive = observation.archive
        population = observation.population
        archive_fitness = dict(
            zip(
                archive.get_array("id")[: len(archive)].tolist(),
                archive.get_array("spea2_fitness")[: len(archive)].tolist(),
            )
        )
        population_ids = population.get_array("id")[: len(population)].tolist()
        assert population_ids
        for row, candidate_id in enumerate(population_ids):
            value = float(population.get_array("spea2_fitness")[row])
            assert np.isfinite(value)
            assert value == archive_fitness[candidate_id]


@pytest.mark.parametrize("target", ["archive", "population"])
def test_rows_received_before_the_first_step_leave_the_start_rows_in_place(
    target: str,
) -> None:
    found: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step != 1:
            return
        start = strategy.start
        run = strategy.branch(
            strategy.inner,
            key="received",
            problem=shifted_maximise_sphere_problem(),
            evaluator=SerialEvaluator(),
            population=start,
        )
        run.receive([0.5, 0.5], target=target)
        assert run.step_once() is StepStatus.ADVANCED
        found.append(run.observation)

    class Starting(Caller):
        def propose(self, population, archive, *, limit, comparator=None):
            self.start = population.extract(np.arange(len(population), dtype=np.intp))
            return super().propose(
                population,
                archive,
                limit=limit,
                comparator=comparator,
            )

    caller = Starting(action)
    caller.inner = branch_template(2, 3)
    root = Optimizer(
        strategy=caller, initializer=RandomInitializer(3, 3), termination=max_gen(1)
    )
    runtime = _runtime_configured(
        root, branch_sphere_problem(2), SerialEvaluator(), seed=5
    )
    with _open(runtime):
        drive_to_finish(runtime)
    observation = found[0]
    received = 1 if target == "population" else 0
    assert observation.fe == 1
    assert len(observation.archive) == 1
    assert len(observation.population) == 3 + received
    np.testing.assert_array_equal(
        observation.population.get_array("id")[:3],
        caller.start.get_array("id"),
    )


def test_a_child_without_an_initializer_starts_from_the_rows_it_received() -> None:
    child = Optimizer(
        strategy=DirectStrategy(n_offspring=2, algorithm=_deterministic_ga()),
        initializer=None,
        termination=max_gen(2),
        problem=shifted_maximise_sphere_problem(),
    )

    class Parent(Caller):
        def __init__(self, child: Optimizer) -> None:
            super().__init__(lambda strategy, progress: None)
            self.child = child

        def propose(self, population, archive, *, limit, comparator=None):
            if self.progress.step == 1:
                self.child.receive([[0.5, 0.5], [1.0, 1.0]], target="population")
            self.child.step_once()
            return Proposal(candidates=population.empty_like())

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    root = Optimizer(
        strategy=Parent(child),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(4),
    )
    runtime = _runtime_configured(
        root, branch_sphere_problem(2), SerialEvaluator(), seed=5
    )
    with _open(runtime):
        drive_to_finish(runtime)
        assert child.observation.finish_reason == "termination"
        assert child.observation.gen == 2
        assert child.observation.fe == 2 + 2 * 2


@pytest.mark.parametrize("local", [False, True])
def test_population_start_reports_an_empty_archive_at_the_first_fit(
    local: bool,
) -> None:
    from saealib.acquisition import MeanPrediction
    from saealib.strategy import GenerationBasedStrategy
    from saealib.surrogate import RBFSurrogate
    from saealib.surrogate.manager import (
        GlobalSurrogateManager,
        LocalSurrogateManager,
    )
    from saealib.surrogate.rbf_kernel import GaussianKernel

    manager = LocalSurrogateManager if local else GlobalSurrogateManager
    algorithm = DirectStrategy(n_offspring=2, algorithm=PSO()).algorithm
    surrogate_strategy = GenerationBasedStrategy(
        1,
        algorithm=algorithm,
        surrogate_manager=manager(RBFSurrogate(GaussianKernel())),
        acquisition=MeanPrediction(),
    )
    inner = Optimizer(
        strategy=surrogate_strategy,
        initializer=RandomInitializer(2, 2),
        termination=max_gen(3),
    )

    class Action(Caller):
        def propose(self, population, archive, *, limit, comparator=None):
            if self.progress.step == 1:
                source = population.extract(np.arange(len(population), dtype=np.intp))
                self.solve(
                    self.inner,
                    key="surrogate",
                    population=source,
                )
            return Proposal(candidates=population.empty_like())

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    caller = Action(lambda strategy, progress: None)
    caller.inner = inner
    runtime = _runtime_configured(
        Optimizer(
            strategy=caller, initializer=RandomInitializer(2, 2), termination=max_gen(1)
        ),
        branch_sphere_problem(2),
        SerialEvaluator(),
        seed=8,
    )
    with _open(runtime):
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(
            ValidationError, match=r"archive holds no evaluated row.*receive"
        ):
            runtime.step()


def test_warm_start_local_search_does_not_count_start_rows_and_take_adds_new_ones() -> (
    None
):
    problem = branch_sphere_problem(2)
    inner = branch_template(1, 2)
    box: dict[str, Any] = {}

    class Warm(Caller):
        def propose(self, population, archive, *, limit, comparator=None):
            if self.progress.step == 1:
                before_charge = runtime.ledger.charged_for(problem)
                before_archive = len(archive)
                source = population.extract(np.arange(len(population), dtype=np.intp))
                result = self.solve(
                    self.inner,
                    key="local",
                    population=source,
                )
                strategy_trial = require(runtime.optimization._trial)
                strategy_take_before = len(strategy_trial.archive)
                self.take(result)
                box.update(
                    {
                        "before_charge": before_charge,
                        "after_charge": runtime.ledger.charged_for(problem),
                        "before_archive": before_archive,
                        "after_archive": len(strategy_trial.archive),
                        "strategy_take_before": strategy_take_before,
                        "source_ids": source.get_array("id").tolist(),
                        "result": result,
                        "result_archive_ids": result.archive.get_array("id")[
                            : len(result.archive)
                        ].tolist(),
                    }
                )
            return Proposal(candidates=population.empty_like())

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    caller = Warm(lambda strategy, progress: None)
    caller.inner = inner
    runtime = _runtime_configured(
        Optimizer(
            strategy=caller, initializer=RandomInitializer(4, 4), termination=max_gen(1)
        ),
        problem,
        SerialEvaluator(),
        seed=12,
    )
    with _open(runtime):
        drive_to_finish(runtime)
    result = box["result"]
    assert result.fe > 0
    assert box["result_archive_ids"]
    assert set(box["result_archive_ids"]).isdisjoint(set(box["source_ids"]))
    new_rows = len(result.archive)
    assert box["after_charge"] - box["before_charge"] == new_rows
    assert box["strategy_take_before"] == box["after_archive"] - new_rows
    assert box["before_archive"] + new_rows == box["after_archive"]


@pytest.mark.parametrize("mode", ["repeat_plan", "receive"])
def test_kept_ids_are_evaluated_again_for_the_copy_also_after_a_retry(
    mode: str,
) -> None:
    counter = {"n": 0}

    def counted(x: Any) -> np.ndarray:
        del x
        counter["n"] += 1
        return np.array([float(counter["n"])])

    problem = branch_sphere_problem(2, func=counted)
    if mode == "repeat_plan":
        inner = Optimizer(
            strategy=_ReevaluatePopulation(), initializer=None, termination=max_gen(1)
        )
    else:
        inner = Optimizer(
            strategy=_EmptyStrategy(),
            initializer=RandomInitializer(1, 1),
            termination=max_gen(3),
        )

    results: list[tuple[Any, ...]] = []
    failures: list[str] = []
    state = {"fail": True}

    class Action(Caller):
        def propose(self, population, archive, *, limit, comparator=None):
            if self.progress.step == 1:
                source = population.extract(np.arange(len(population), dtype=np.intp))
                if mode == "repeat_plan":
                    result = self.solve(
                        self.inner,
                        key="repeat",
                        population=source,
                    )
                    observation = result
                else:
                    run = self.branch(
                        self.inner,
                        key="receive",
                        population=source,
                    )
                    assert run.step_once() is StepStatus.ADVANCED
                    run.receive(source.get_array("x")[0], target="archive")
                    run.step_once()
                    observation = run.observation
                results.append(
                    (
                        observation.fe,
                        _rows(observation.archive, "id", "f"),
                    )
                )
                if state["fail"]:
                    state["fail"] = False
                    raise RuntimeError("retry the outer step")
            return Proposal(candidates=population.empty_like())

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    caller = Action(lambda strategy, progress: None)
    caller.inner = inner
    runtime = _runtime_configured(
        Optimizer(
            strategy=caller, initializer=RandomInitializer(1, 1), termination=max_gen(1)
        ),
        problem,
        SerialEvaluator(),
        seed=13,
    )
    with _open(runtime):
        assert runtime.step() is StepStatus.ADVANCED
        assert counter["n"] == 1
        for _ in range(20):
            try:
                status = runtime.step()
            except RuntimeError as error:
                failures.append(str(error))
                continue
            if status is StepStatus.FINISHED:
                break
        assert failures == ["retry the outer step"]
        assert runtime.ledger.charged_for(problem) == 2
    assert counter["n"] == 2
    assert len(results) == 2
    assert results[0][0] == results[1][0]
    _same_rows(results[0][1], results[1][1])
    archive_f = results[-1][1]["f"]
    assert archive_f.shape == (1, 1)
    assert float(archive_f[0, 0]) == 2.0


def test_a_start_with_a_given_evaluator_retries_like_the_uninterrupted_run() -> None:
    def run(fail: bool) -> tuple[Any, ...]:
        calls = {"n": 0}

        def func(x: Any) -> np.ndarray:
            calls["n"] += 1
            return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

        inner_problem = branch_sphere_problem(2, func=func)
        inner = branch_template(2, 2)
        snapshots: list[Any] = []
        state = {"fail": fail}

        class Action(Caller):
            def propose(self, population, archive, *, limit, comparator=None):
                if self.progress.step == 1:
                    source = population.extract(
                        np.arange(len(population), dtype=np.intp)
                    )
                    result = self.solve(
                        self.inner,
                        key="retry",
                        problem=inner_problem,
                        evaluator=SerialEvaluator(),
                        population=source,
                    )
                    snapshots.append(
                        (
                            result.step,
                            result.gen,
                            result.fe,
                            _rows(result.population, "id", "x", "f"),
                            _rows(result.archive, "id", "x", "f"),
                        )
                    )
                    if state["fail"]:
                        state["fail"] = False
                        raise RuntimeError("retry")
                return Proposal(candidates=population.empty_like())

            reads = (
                "progress.step",
                "progress.fe",
                "progress.gen",
                "progress.decision_count",
            )

        caller = Action(lambda strategy, progress: None)
        caller.inner = inner
        runtime = _runtime_configured(
            Optimizer(
                strategy=caller,
                initializer=RandomInitializer(2, 2),
                termination=max_gen(1),
            ),
            branch_sphere_problem(2),
            SerialEvaluator(),
            seed=14,
        )
        failures: list[str] = []
        with _open(runtime):
            for _ in range(20):
                try:
                    status = runtime.step()
                except RuntimeError as error:
                    failures.append(str(error))
                    continue
                if status is StepStatus.FINISHED:
                    break
        return snapshots[-1], calls["n"], failures

    clean = run(False)
    failed = run(True)
    assert clean[2] == []
    assert failed[2] == ["retry"]
    assert clean[1] > 0
    assert len(clean[0][4]["id"]) > 0
    _same_snapshot(failed[0], clean[0])
    # The given evaluator keeps the charges of the failed step and evaluates
    # the generation again on the retry.
    assert failed[0][2] == 2 * clean[0][2]
    assert failed[1] == 2 * clean[1]


class _SurrogateProblem(Problem):
    def __init__(self, outer: Problem, predict: Any) -> None:
        super().__init__(
            lambda x: predict(np.atleast_2d(x))[0],
            outer.dim,
            outer.n_obj,
            outer.direction,
            space=outer.space,
        )
        self._predict = predict

    def evaluate_batch(self, x: Any) -> tuple[np.ndarray, np.ndarray]:
        rows = np.asarray(x, dtype=float)
        return self._predict(rows), np.zeros((len(rows), 0))


def _deterministic_ga() -> Any:
    from _support.operator_fixtures import MeanCrossover, ShiftMutation

    return GA(
        MeanCrossover(),
        ShiftMutation(),
        SequentialSelection(),
        TruncationSelection(),
    )


def _algorithm(kind: str) -> Any:
    if kind == "ga":
        return _deterministic_ga()
    return PSO()


def _surrogate_manager() -> Any:
    return GlobalSurrogateManager(RBFSurrogate(GaussianKernel()))


class _GenerationBasedFlow(OptimizationStrategy):
    requires_surrogate = True

    def __init__(self, algorithm: Any, inner: Optimizer) -> None:
        self.algorithm = algorithm
        self.inner = inner
        self.surrogate_manager = _surrogate_manager()
        self.planner = EvaluateAll()
        self.feedback = TrueOnlyFeedback()

    def propose(self, population, archive, *, limit, comparator=None) -> Proposal:
        count = len(population)
        n = count if limit is None else min(count, limit)
        if n == 0:
            return Proposal(candidates=population.empty_like(), generations=0)
        self.surrogate_manager.fit(
            archive,
            population=population,
            comparator=comparator,
        )

        def predict(x: Any) -> np.ndarray:
            return self.surrogate_manager.predict(
                x,
                archive,
                refit=False,
                population=population,
                comparator=comparator,
            ).value

        problem = _SurrogateProblem(self.problem, predict)
        result = self.solve(
            self.inner,
            key="generations",
            problem=problem,
            evaluator=SerialEvaluator(),
            population=population,
        )
        rows = result.population
        population.clear()
        population.extend(
            {
                name: np.array(rows.get_array(name), copy=True)
                for name in population.schema
                if name != "id" and name in rows.schema
            }
        )
        candidates = self.algorithm.ask(
            population, archive, n_offspring=n, comparator=comparator
        )
        return Proposal(
            candidates=candidates,
            plan=self.planner.plan(candidates, None),
            generations=result.gen + 1,
        )

    def apply_results(
        self, results, population, archive, *, comparator=None
    ) -> Population:
        _, next_population = _apply_completed_results(
            owner="GenerationBasedFlow",
            algorithm=self.algorithm,
            feedback_builder=self.feedback,
            results=results,
            population=population,
            comparator=comparator,
        )
        return next_population


def _run_evaluated_points(
    strategy: Any, seed: int, *, generations: int, n: int = 4
) -> list[np.ndarray]:
    points: list[np.ndarray] = []

    def objective(x: Any) -> np.ndarray:
        values = np.asarray(x, dtype=float)
        points.append(values.copy())
        return np.array([float(np.sum((values - 0.25) ** 2))])

    problem = Problem(
        func=objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )
    root = Optimizer(
        strategy=strategy,
        initializer=RandomInitializer(n, n),
        termination=max_gen(generations),
    )
    runtime = _runtime_configured(root, problem, SerialEvaluator(), seed=seed)
    with _open(runtime):
        drive_to_finish(runtime)
    return points


@pytest.mark.parametrize("kind", ["ga", "pso"])
@pytest.mark.parametrize("generations", [1, 3, 7])
@pytest.mark.parametrize("seed", [1, 2])
def test_generation_based_flow_matches_the_built_in_strategy(
    kind: str,
    generations: int,
    seed: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if kind == "pso":
        original = pso_module._moved_positions
        monkeypatch.setattr(
            pso_module,
            "_moved_positions",
            lambda v, x, pbest, leader, r1, r2, **options: original(
                v,
                x,
                pbest,
                leader,
                r1 * 0.0 + 0.5,
                r2 * 0.0 + 0.3,
                **options,
            ),
        )
    inner = Optimizer(
        strategy=DirectStrategy(algorithm=_algorithm(kind)),
        initializer=None,
        termination=max_gen(generations),
    )
    flow = _GenerationBasedFlow(_algorithm(kind), inner)
    built_in = GenerationBasedStrategy(
        generations,
        algorithm=_algorithm(kind),
        surrogate_manager=_surrogate_manager(),
        acquisition=MeanPrediction(),
    )
    total = 4 * (generations + 1)
    from_flow = _run_evaluated_points(flow, seed, generations=total)
    from_built_in = _run_evaluated_points(built_in, seed, generations=total)
    assert len(from_flow) == len(from_built_in)
    assert len(from_flow) == 20
    for flow_point, built_in_point in zip(from_flow, from_built_in, strict=True):
        np.testing.assert_allclose(flow_point, built_in_point, rtol=0.0, atol=1e-12)
    if kind == "ga":
        assert any(
            np.array_equal(from_flow[i], from_flow[j])
            for i in range(len(from_flow))
            for j in range(i + 1, len(from_flow))
        )
