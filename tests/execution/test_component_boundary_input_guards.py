"""Input guards around user component boundaries."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.collection_helpers import population_with_ids
from _support.problems import sphere_problem_bounded_by_five
from _support.strategy_nodes import CallbackStrategy

from saealib import Population, PopulationAttribute, standalone
from saealib.exceptions import ConfigurationError


def _population(size: int = 1) -> Population:
    attrs = [
        PopulationAttribute("id", np.int64, (), default=-1),
        PopulationAttribute("x", np.float64, (2,)),
    ]
    population = Population(attrs, init_capacity=max(size, 1))
    if size:
        population.extend({"x": np.zeros((size, 2))})
    return population


def _column_population(default_id: int) -> Population:
    attrs = [
        PopulationAttribute("x", np.float64, (2,)),
        PopulationAttribute("vel", np.float64, (), default=1.5),
        PopulationAttribute("tag", object, (), default="a"),
    ]
    population = Population(attrs, init_capacity=2)
    population.extend({"x": np.zeros((2, 2))})
    population.add_columns(
        [PopulationAttribute("id", np.int64, (), default=default_id)]
    )
    population.update_array("vel", np.array([1.5, 2.5]))
    population.update_array("tag", np.array(["a", "b"], dtype=object))
    return population


def _duplicate_population() -> Population:
    return population_with_ids((7, 7, 8), default_id=5)


def test_successful_apply_results_restores_a_mutated_array_input() -> None:
    strategy = CallbackStrategy(
        on_apply=lambda _s, results, population, _archive: results.__setitem__(
            slice(None), results + 5.0
        )
    )
    values = np.array([1.0, 2.0])
    population = _population()
    with standalone(strategy, problem=sphere_problem_bounded_by_five()):
        result = strategy.apply_results(values, population, None)
    assert result is population
    np.testing.assert_array_equal(values, [1.0, 2.0])


def test_an_input_population_with_repeated_ids_is_refused_when_returned() -> None:
    population = _duplicate_population()
    strategy = CallbackStrategy(
        on_apply=lambda _s, _results, current, _archive: current.update_array(
            "x", np.ones((3, 2))
        ),
    )
    with (
        pytest.raises(ConfigurationError) as raised,
        standalone(strategy, problem=sphere_problem_bounded_by_five()),
    ):
        strategy.apply_results(None, population, None)
    assert raised.value.code == "duplicate_population_ids"
    np.testing.assert_array_equal(population.get_array("x")[:3], np.zeros((3, 2)))


def test_failed_apply_results_restores_object_arrays_whose_comparison_fails() -> None:
    class ExplodingEquality:
        def __eq__(self, other: Any) -> bool:
            del other
            raise RuntimeError("comparison failed")

    original = ExplodingEquality()
    replacement = ExplodingEquality()
    values = np.empty(1, dtype=object)
    values[0] = original
    strategy = CallbackStrategy(
        on_apply=lambda _s, results, _population, _archive: results.__setitem__(
            0, replacement
        ),
        error="array failure",
        raise_on="apply",
    )
    with (
        pytest.raises(RuntimeError, match="array failure"),
        standalone(strategy, problem=sphere_problem_bounded_by_five()),
    ):
        strategy.apply_results(values, _population(), None)
    assert values[0] is original


def test_failed_apply_results_restores_an_input_array_that_was_resized() -> None:
    strategy = CallbackStrategy(
        on_apply=lambda _s, results, _population, _archive: results.resize(
            (2, 2), refcheck=False
        ),
        error="resize input failure",
        raise_on="apply",
    )
    values = np.arange(4.0)
    with (
        pytest.raises(RuntimeError, match="resize input failure"),
        standalone(strategy, problem=sphere_problem_bounded_by_five()),
    ):
        strategy.apply_results(values, _population(), None)
    assert values.shape == (4,)
    np.testing.assert_array_equal(values, np.arange(4.0))


def test_failed_apply_results_restores_input_array_dtype_and_values() -> None:
    def change_dtype(
        _strategy: CallbackStrategy,
        results: Any,
        _population: Any,
        _archive: Any,
    ) -> None:
        results.dtype = np.int32
        results[...] = 0

    strategy = CallbackStrategy(
        on_apply=change_dtype,
        error="dtype input failure",
        raise_on="apply",
    )
    values = np.array([1.25, 2.75], dtype=np.float64)
    with (
        pytest.raises(RuntimeError, match="dtype input failure"),
        standalone(strategy, problem=sphere_problem_bounded_by_five()),
    ):
        strategy.apply_results(values, _population(), None)
    assert values.dtype == np.float64
    assert values.shape == (2,)
    np.testing.assert_array_equal(values, [1.25, 2.75])


def test_failed_apply_results_restores_inputs_when_array_resize_is_refused() -> None:
    class RefusingResize(np.ndarray):
        def resize(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            raise RuntimeError("resize refused")

    values = np.arange(4.0).view(RefusingResize)
    population = _population()

    def mutate_then_fail(
        _strategy: CallbackStrategy,
        results: Any,
        current: Any,
        _archive: Any,
    ) -> None:
        results.shape = (2, 2)
        results[...] = np.arange(4.0).reshape(2, 2) + 10.0
        current.update_array("x", np.ones((1, 2)))
        raise RuntimeError("original failure")

    strategy = CallbackStrategy(on_apply=mutate_then_fail)
    with (
        pytest.raises(RuntimeError, match="original failure"),
        standalone(strategy, problem=sphere_problem_bounded_by_five()),
    ):
        strategy.apply_results(values, population, None)
    assert values.shape == (4,)
    np.testing.assert_array_equal(values, np.arange(4.0))
    np.testing.assert_array_equal(population.get_array("x")[:1], np.zeros((1, 2)))


def test_failed_apply_results_continues_restoring_after_array_restore_fails() -> None:
    class RefusingRestore(np.ndarray):
        def resize(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            raise RuntimeError("resize refused")

        def __setitem__(self, key: Any, value: Any) -> None:
            del key, value
            raise RuntimeError("write refused")

    values = np.arange(4.0).view(RefusingRestore)
    population = _population()

    def mutate_then_fail(
        _strategy: CallbackStrategy,
        results: Any,
        current: Any,
        _archive: Any,
    ) -> None:
        results.shape = (2, 2)
        np.ndarray.__setitem__(results, Ellipsis, np.arange(4.0).reshape(2, 2) + 10.0)
        current.update_array("x", np.ones((1, 2)))
        raise RuntimeError("original failure")

    strategy = CallbackStrategy(on_apply=mutate_then_fail)
    with (
        pytest.raises(RuntimeError, match="original failure"),
        standalone(strategy, problem=sphere_problem_bounded_by_five()),
    ):
        strategy.apply_results(values, population, None)
    assert values.shape == (4,)
    np.testing.assert_array_equal(population.get_array("x")[:1], np.zeros((1, 2)))


def test_failed_apply_results_restores_an_empty_input_population() -> None:
    strategy = CallbackStrategy(
        on_apply=lambda _s, _results, population, _archive: population.extend(
            {"x": np.ones((1, 2))}
        ),
        error="empty population failure",
        raise_on="apply",
    )
    population = _population(0)
    with (
        pytest.raises(RuntimeError, match="empty population failure"),
        standalone(strategy, problem=sphere_problem_bounded_by_five()),
    ):
        strategy.apply_results(None, population, None)
    assert len(population) == 0


def test_apply_results_must_not_return_a_non_population_value() -> None:
    strategy = CallbackStrategy(return_value=object())
    with (
        pytest.raises(ConfigurationError) as raised,
        standalone(strategy, problem=sphere_problem_bounded_by_five()),
    ):
        strategy.apply_results(None, _population(), None)
    assert raised.value.code == "population_not_returned"
    assert "returned object instead of the next Population" in str(raised.value)


def test_failed_apply_results_restores_population_with_duplicate_ids_and_columns() -> (
    None
):
    population = _duplicate_population()
    strategy = CallbackStrategy(
        on_apply=lambda _s, _results, current, _archive: (
            current.update_array("x", np.ones((3, 2))),
            current.update_array("vel", np.full(3, 9.0)),
            current.update_array(
                "tag", np.array(["changed", "changed", "changed"], dtype=object)
            ),
        ),
        error="duplicate population failure",
        raise_on="apply",
    )
    with (
        pytest.raises(RuntimeError, match="duplicate population failure"),
        standalone(strategy, problem=sphere_problem_bounded_by_five()),
    ):
        strategy.apply_results(None, population, None)
    assert len(population) == 3
    assert population.get_array("id")[:3].tolist() == [7, 7, 8]
    np.testing.assert_array_equal(population.get_array("x")[:3], np.zeros((3, 2)))
    np.testing.assert_array_equal(population.get_array("vel")[:3], [1.5, 2.5, 3.5])
    assert list(population.get_array("tag")[:3]) == ["a", "b", "c"]


def test_successful_apply_results_copies_population_with_extra_columns() -> None:
    population = _column_population(-1)
    strategy = CallbackStrategy(
        on_apply=lambda _s, _results, current, _archive: (
            current.update_array("x", np.ones((2, 2))),
            current.update_array("vel", np.full(2, 9.0)),
            current.update_array("tag", np.array(["changed", "changed"], dtype=object)),
        )
    )
    with standalone(strategy, problem=sphere_problem_bounded_by_five()):
        result = strategy.apply_results(None, population, None)
    assert result is not population
    assert len(result) == 2
    assert len(set(result.get_array("id")[:2].tolist())) == 2
    np.testing.assert_array_equal(result.get_array("x")[:2], np.ones((2, 2)))
    np.testing.assert_array_equal(result.get_array("vel")[:2], [9.0, 9.0])
    assert list(result.get_array("tag")[:2]) == ["changed", "changed"]
    assert len(set(population.get_array("id")[:2].tolist())) == 2
    np.testing.assert_array_equal(population.get_array("x")[:2], np.zeros((2, 2)))
    np.testing.assert_array_equal(population.get_array("vel")[:2], [1.5, 2.5])
    assert list(population.get_array("tag")[:2]) == ["a", "b"]


def test_repeated_returned_ids_after_input_mutation_are_refused() -> None:
    returned = _duplicate_population()
    mutated = _population(2)
    strategy = CallbackStrategy(
        on_apply=lambda _s, _results, current, _archive: current.update_array(
            "x", np.ones((2, 2))
        ),
        return_value=returned,
    )
    with (
        pytest.raises(ConfigurationError) as raised,
        standalone(strategy, problem=sphere_problem_bounded_by_five()),
    ):
        strategy.apply_results(None, mutated, None)
    assert raised.value.code == "duplicate_population_ids"
    assert len(mutated) == 2
    np.testing.assert_array_equal(mutated.get_array("x")[:2], np.zeros((2, 2)))
