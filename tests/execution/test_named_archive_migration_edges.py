"""Archive column migrations, shaped object columns, and copy refusals."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
import pytest
from _support.composite_optimizers import (
    RelayOptimizer,
    child_optimizer_and_strategy,
)
from _support.problems import callable_sphere_problem
from _support.scripted_evaluators import ScriptedEvaluator
from _support.warnings import allows_skipped_evaluation

from saealib import (
    Optimizer,
    Problem,
    ReplaceComponent,
    max_gen,
)
from saealib.algorithm.base import Algorithm
from saealib.component import Component
from saealib.evaluator import Serial
from saealib.exceptions import ReplacementRejectedError, ValidationError
from saealib.execution.step_status import StepStatus
from saealib.initializer import Initializer
from saealib.population import Population, PopulationAttribute
from saealib.strategy import Direct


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


def test_changed_declaration_cannot_use_an_evaluation_column_name(
    checked_runtime: Any,
) -> None:
    class MarkerColumn(Component):
        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [PopulationAttribute("marker", np.int64, (), default=0)]

    class ReservedColumn(Component):
        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [PopulationAttribute("failed", np.bool_, (), default=False)]

    optimizer = Optimizer(
        _problem(),
        strategy=Direct(1, algorithm=_Steady()),
        initializer=_RowsInitializer([[0.2, 0.3]]),
        termination=max_gen(2),
    )
    optimizer.columns = MarkerColumn()
    with checked_runtime(optimizer, seed=0, on_rejection="stop") as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        runtime.request(ReplaceComponent("columns", ReservedColumn()))
        with pytest.raises(ReplacementRejectedError) as refused:
            runtime.step()
        diagnostic = refused.value.diagnostics[0]
        assert "evaluations archive uses the column name 'failed'" in (
            diagnostic.message
        )


def test_structured_dtype_columns_with_object_fields_are_recorded(
    checked_runtime: Any,
) -> None:
    dtype = np.dtype([("code", "U4"), ("payload", object)])

    class StructuredColumns(Component):
        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [PopulationAttribute("meta", dtype, ())]

    class StructuredStrategy(_Steady):
        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            candidates = _candidate(population, [[0.4, 0.5]])
            values = np.empty(len(candidates), dtype=dtype)
            values[0] = ("aa", {"row": 0})
            candidates.update_array("meta", values)
            return candidates

    strategy = StructuredStrategy()
    strategy.columns = StructuredColumns()
    optimizer = Optimizer(
        _problem(),
        strategy=Direct(1, algorithm=strategy),
        initializer=_RowsInitializer([[0.2, 0.3]]),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
        evaluations = runtime.optimizer.observation.archives["evaluations"]
        values = evaluations.get_array("meta")
        assert values.dtype == dtype
        assert values[1]["code"] == "aa"
        assert values[1]["payload"] == {"row": 0}


def test_object_columns_with_shape_are_recorded_in_evaluations(
    checked_runtime: Any,
) -> None:
    class Shaped(Algorithm):
        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [
                PopulationAttribute("obj", object, (2,), default=None),
            ]

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            candidates = _candidate(population, [[0.4, 0.5]])
            values = np.empty((1, 2), dtype=object)
            values[0, 0] = ("a", 1)
            values[0, 1] = {"k": 2}
            candidates.update_array("obj", values)
            return candidates

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    initial = np.empty((1, 2), dtype=object)
    initial[0, 0] = ("z", 0)
    initial[0, 1] = {"k": 1}
    optimizer = Optimizer(
        _problem(),
        strategy=Direct(1, algorithm=Shaped()),
        initializer=_RowsInitializer([[0.2, 0.3]], obj=initial),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
        evaluations = runtime.optimizer.observation.archives["evaluations"]
        values = evaluations.get_array("obj")
        assert values.shape == (len(evaluations), 2)
        assert values[1, 0] == ("a", 1)
        assert values[1, 1] == {"k": 2}


def test_uncopyable_initial_object_cell_is_refused(
    checked_runtime: Any,
) -> None:
    class Labelled(Algorithm):
        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [PopulationAttribute("label", object, (), default=None)]

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            return _candidate(population, [[0.4, 0.5]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    class LockInitializer(_RowsInitializer):
        def initial_candidates(self, population, archive, *, limit):
            candidates = super().initial_candidates(population, archive, limit=limit)
            candidates.update_array("f", np.array([[0.26]], dtype=float))
            labels = np.empty(len(candidates), dtype=object)
            labels[0] = threading.Lock()
            candidates.update_array("label", labels)
            return candidates

    optimizer = Optimizer(
        _problem(),
        strategy=Direct(1, algorithm=Labelled()),
        initializer=LockInitializer([[0.2, 0.3]]),
        termination=max_gen(2),
    )
    with (
        pytest.raises(ValidationError, match="holds a value that cannot be copied"),
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        runtime.step()


@allows_skipped_evaluation
def test_failed_evaluation_uses_an_array_column_default(
    checked_runtime: Any,
) -> None:
    def objective(x: Any) -> float:
        if np.allclose(np.asarray(x, dtype=float), [0.2, 0.3]):
            raise ValueError("initial point failed")
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    class ArrayDefault(Algorithm):
        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [
                PopulationAttribute(
                    "vec",
                    np.float64,
                    (2,),
                    default=np.array([1.5, 2.5]),
                )
            ]

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            return _candidate(population, [[0.4, 0.5]])

        def tell(self, population, offspring, feedback, *, comparator):
            del offspring, feedback, comparator
            return population

    optimizer = Optimizer(
        Problem(
            objective,
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[0.0, 0.0],
            ub=[1.0, 1.0],
        ),
        strategy=Direct(1, algorithm=ArrayDefault()),
        initializer=_RowsInitializer([[0.2, 0.3]]),
        termination=max_gen(1),
    )
    with checked_runtime(
        optimizer,
        seed=0,
        evaluator=Serial(on_failure="skip"),
    ) as runtime:
        runtime.run()
        evaluations = runtime.optimizer.observation.archives["evaluations"]
        failed = np.flatnonzero(evaluations.get_array("failed"))
        assert len(failed) == 1
        np.testing.assert_array_equal(
            evaluations.get_array("vec")[failed[0]], [1.5, 2.5]
        )


def test_received_rows_use_an_array_column_default(checked_runtime: Any) -> None:
    class ArrayDefaultColumn(Component):
        def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
            del problem
            return [
                PopulationAttribute(
                    "vec",
                    np.float64,
                    (2,),
                    default=np.array([1.5, 2.5]),
                )
            ]

    child, strategy = child_optimizer_and_strategy(callable_sphere_problem(2))
    strategy.columns = ArrayDefaultColumn()
    received = [[1.0, 2.0], [3.0, 4.0]]

    def action(target: Optimizer, step: int) -> None:
        if step == 2:
            target.receive(received, target="archive")

    root = RelayOptimizer(child, problem=callable_sphere_problem(1), action=action)
    with checked_runtime(root, seed=0, evaluator=ScriptedEvaluator()) as runtime:
        for _ in range(4):
            assert runtime.step() is StepStatus.ADVANCED
        evaluations = runtime.optimizer.child.observation.archives["evaluations"]
        rows = [
            row
            for row in range(len(evaluations))
            if np.isclose(evaluations.get_array("x")[row], received).all(axis=1).any()
        ]
        assert rows
        for row in rows:
            np.testing.assert_array_equal(evaluations.get_array("vec")[row], [1.5, 2.5])
