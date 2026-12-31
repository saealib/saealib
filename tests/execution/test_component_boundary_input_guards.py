"""Input guards around user component boundaries."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.problems import sphere_problem_bounded_by_five

from saealib import Population, PopulationAttribute, standalone
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.strategies import OptimizationStrategy


def _population(size: int = 1) -> Population:
    attrs = [
        PopulationAttribute("id", np.int64, (), default=-1),
        PopulationAttribute("x", np.float64, (2,)),
    ]
    population = Population(attrs, init_capacity=max(size, 1))
    if size:
        population.extend({"x": np.zeros((size, 2))})
    return population


def test_successful_apply_results_restores_a_mutated_array_input() -> None:
    class MutatesInput(OptimizationStrategy):
        reads = ()

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Any:
            return population

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del archive, comparator
            results[...] = results + 5.0
            return population

    values = np.array([1.0, 2.0])
    population = _population()
    strategy = MutatesInput()
    with standalone(strategy, problem=sphere_problem_bounded_by_five()):
        result = strategy.apply_results(values, population, None)
    assert result is population
    np.testing.assert_array_equal(values, [1.0, 2.0])


def test_failed_apply_results_restores_object_arrays_whose_comparison_fails() -> None:
    class ExplodingEquality:
        def __eq__(self, other: Any) -> bool:
            del other
            raise RuntimeError("comparison failed")

    original = ExplodingEquality()
    replacement = ExplodingEquality()
    values = np.empty(1, dtype=object)
    values[0] = original

    class MutatesInput(OptimizationStrategy):
        reads = ()

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Any:
            return population

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del archive, comparator
            results[0] = replacement
            raise RuntimeError("array failure")

    strategy = MutatesInput()
    with (
        pytest.raises(RuntimeError, match="array failure"),
        standalone(strategy, problem=sphere_problem_bounded_by_five()),
    ):
        strategy.apply_results(values, _population(), None)
    assert values[0] is original


def test_failed_apply_results_keeps_its_error_when_an_input_array_was_resized() -> None:
    class MutatesInput(OptimizationStrategy):
        reads = ()

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Any:
            return population

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del population, archive, comparator
            results.resize((2, 2), refcheck=False)
            raise RuntimeError("resize input failure")

    values = np.arange(4.0)
    strategy = MutatesInput()
    with (
        pytest.raises(RuntimeError, match="resize input failure"),
        standalone(strategy, problem=sphere_problem_bounded_by_five()),
    ):
        strategy.apply_results(values, _population(), None)
    assert values.shape == (2, 2)


def test_failed_apply_results_restores_an_empty_input_population() -> None:
    class MutatesInput(OptimizationStrategy):
        reads = ()

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Any:
            return population

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del results, archive, comparator
            population.extend({"x": np.ones((1, 2))})
            raise RuntimeError("empty population failure")

    population = _population(0)
    strategy = MutatesInput()
    with (
        pytest.raises(RuntimeError, match="empty population failure"),
        standalone(strategy, problem=sphere_problem_bounded_by_five()),
    ):
        strategy.apply_results(None, population, None)
    assert len(population) == 0


def test_apply_results_must_not_return_a_non_population_value() -> None:
    class ReturnsObject(OptimizationStrategy):
        reads = ()

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Any:
            return population

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del results, population, archive, comparator
            return object()

    strategy = ReturnsObject()
    with (
        pytest.raises(ConfigurationError) as raised,
        standalone(strategy, problem=sphere_problem_bounded_by_five()),
    ):
        strategy.apply_results(None, _population(), None)
    assert raised.value.code == "population_not_returned"
    assert "returned object instead of the next Population" in str(raised.value)


class _ReluctantPopulation(Population):
    def _extend_internal(
        self,
        other: Any,
        *,
        preserve_ids: bool,
        allow_duplicate_ids: bool = False,
    ) -> None:
        if preserve_ids and not allow_duplicate_ids:
            raise ValidationError("preserved extension refused")
        super()._extend_internal(
            other,
            preserve_ids=preserve_ids,
            allow_duplicate_ids=allow_duplicate_ids,
        )


def test_failed_apply_results_restores_population_through_duplicate_fallback() -> None:
    attrs = [
        PopulationAttribute("id", np.int64, (), default=-1),
        PopulationAttribute("x", np.float64, (2,)),
    ]
    population = _ReluctantPopulation(attrs, init_capacity=2)
    population.extend({"x": np.zeros((2, 2))})

    class MutatesInput(OptimizationStrategy):
        reads = ()

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Any:
            return population

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del results, archive, comparator
            population.update_array("x", np.ones((2, 2)))
            raise RuntimeError("reluctant population failure")

    strategy = MutatesInput()
    with (
        pytest.raises(RuntimeError, match="reluctant population failure"),
        standalone(strategy, problem=sphere_problem_bounded_by_five()),
    ):
        strategy.apply_results(None, population, None)
    assert len(population) == 2
    np.testing.assert_array_equal(population.get_array("x")[:2], np.zeros((2, 2)))


def test_successful_apply_results_copies_population_through_duplicate_fallback() -> (
    None
):
    attrs = [
        PopulationAttribute("id", np.int64, (), default=-1),
        PopulationAttribute("x", np.float64, (2,)),
    ]
    population = _ReluctantPopulation(attrs, init_capacity=2)
    population.extend({"x": np.zeros((2, 2))})

    class MutatesInput(OptimizationStrategy):
        reads = ()

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Any:
            return population

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del results, archive, comparator
            population.update_array("x", np.ones((2, 2)))
            return population

    strategy = MutatesInput()
    with standalone(strategy, problem=sphere_problem_bounded_by_five()):
        result = strategy.apply_results(None, population, None)
    assert result is not population
    assert len(result) == 2
    np.testing.assert_array_equal(result.get_array("x")[:2], np.ones((2, 2)))
    np.testing.assert_array_equal(population.get_array("x")[:2], np.zeros((2, 2)))


def test_repeated_returned_ids_after_input_mutation_are_refused() -> None:
    attrs = [
        PopulationAttribute("id", np.int64, (), default=-1),
        PopulationAttribute("x", np.float64, (2,)),
    ]
    population = Population(attrs, init_capacity=2)
    population.extend({"x": np.zeros((2, 2))})

    class MutatesInput(OptimizationStrategy):
        reads = ()

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Any:
            return population

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del results, archive, comparator
            population.clear()
            population._extend_internal(
                {
                    "id": np.array([5, 5], dtype=np.int64),
                    "x": np.array([[1.0, 2.0], [3.0, 4.0]]),
                },
                preserve_ids=True,
                allow_duplicate_ids=True,
            )
            return population

    strategy = MutatesInput()
    with (
        pytest.raises(ConfigurationError) as raised,
        standalone(strategy, problem=sphere_problem_bounded_by_five()),
    ):
        strategy.apply_results(None, population, None)
    assert raised.value.code == "duplicate_population_ids"
    assert len(population) == 2
    assert len(np.unique(population.get_array("id")[:2])) == 2
    np.testing.assert_array_equal(population.get_array("x")[:2], np.zeros((2, 2)))
