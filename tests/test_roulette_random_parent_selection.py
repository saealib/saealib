"""Tests for roulette-wheel and uniform random parent selection."""

from __future__ import annotations

import copy
import pickle
from typing import Any

import numpy as np
import pytest

from saealib import Problem, standalone
from saealib.comparator import SingleObjective
from saealib.exceptions import ValidationError
from saealib.parent_selection import (
    ParentSelection,
    Random,
    Roulette,
)
from saealib.population import Population, PopulationAttribute
from saealib.registry import build, get, to_spec


def _population(f_values: Any, cv_values: Any = None) -> Population:
    values = np.asarray(f_values, dtype=float)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    n_rows, n_obj = values.shape
    attributes = [
        PopulationAttribute("x", np.float64, (1,)),
        PopulationAttribute("f", np.float64, (n_obj,)),
        PopulationAttribute("cv", np.float64, (), default=0.0),
        PopulationAttribute("id", np.int64, (), default=-1),
    ]
    population = Population(attributes, max(n_rows, 1))
    if n_rows:
        population._extend_internal(
            {
                "x": np.zeros((n_rows, 1), dtype=float),
                "f": values,
                "cv": (
                    np.zeros(n_rows, dtype=float)
                    if cv_values is None
                    else np.asarray(cv_values, dtype=float)
                ),
                "id": np.arange(n_rows, dtype=np.int64),
            },
            preserve_ids=True,
        )
    return population


def _direction_problem(direction: float) -> Problem:
    return Problem(
        func=lambda x: 0.0,
        dim=1,
        n_obj=1,
        direction=np.array([direction]),
        lb=[-1.0],
        ub=[1.0],
    )


def test_roulette_and_random_are_registered_parent_selection() -> None:
    assert get("parent_selection.Roulette") is Roulette
    assert get("parent_selection.Random") is Random
    assert issubclass(Roulette, ParentSelection)
    assert issubclass(Random, ParentSelection)
    for selection in (Roulette(), Random()):
        rebuilt = build(to_spec(selection))
        assert type(rebuilt) is type(selection)
        for duplicate in (
            copy.copy(selection),
            copy.deepcopy(selection),
            pickle.loads(pickle.dumps(selection)),
        ):
            assert type(duplicate) is type(selection)


def test_roulette_uses_shifted_fitness_proportions_with_negative_scores() -> None:
    population = _population([[1.0], [0.0], [-1.0]])
    selection = Roulette()
    comparator = SingleObjective()
    actual = selection.select(
        population,
        n_pair=6,
        n_parents=2,
        rng=np.random.default_rng(10),
        comparator=comparator,
    )
    expected = np.random.default_rng(10).choice(
        3, size=12, replace=True, p=np.array([1.0, 2.0, 3.0]) / 6.0
    )
    assert actual.shape == (6, 2)
    assert actual.dtype.kind in "iu"
    np.testing.assert_array_equal(actual, expected.reshape(6, 2))


def test_roulette_uses_uniform_weights_when_all_scores_are_equal() -> None:
    population = _population([[2.0], [2.0], [2.0]])
    actual = Roulette().select(
        population,
        n_pair=5,
        n_parents=1,
        rng=np.random.default_rng(4),
        comparator=SingleObjective(),
    )
    expected = np.random.default_rng(4).choice(
        3, size=5, replace=True, p=np.full(3, 1.0 / 3.0)
    )
    np.testing.assert_array_equal(actual, expected.reshape(5, 1))


def test_roulette_follows_minimization_and_maximization_direction() -> None:
    population = _population([[1.0], [2.0], [3.0]])
    selection = Roulette()
    comparator = SingleObjective()
    with standalone(
        comparator,
        problem=_direction_problem(-1.0),
        rng=np.random.default_rng(0),
    ):
        chosen = selection.select(
            population,
            n_pair=2000,
            n_parents=1,
            rng=np.random.default_rng(3),
            comparator=comparator,
        )
    minimum_counts = np.bincount(chosen.reshape(-1), minlength=3)
    assert minimum_counts[0] > minimum_counts[1] > minimum_counts[2]
    comparator = SingleObjective()
    with standalone(
        comparator,
        problem=_direction_problem(1.0),
        rng=np.random.default_rng(0),
    ):
        chosen = selection.select(
            population,
            n_pair=2000,
            n_parents=1,
            rng=np.random.default_rng(3),
            comparator=comparator,
        )
    maximum_counts = np.bincount(chosen.reshape(-1), minlength=3)
    assert maximum_counts[2] > maximum_counts[1] > maximum_counts[0]


def test_roulette_rejects_empty_multi_objective_infeasible_and_nonfinite() -> None:
    comparator = SingleObjective()
    empty = _population(np.empty((0, 1)))
    with pytest.raises(ValidationError, match="non-empty"):
        Roulette().select(
            empty, 1, 1, rng=np.random.default_rng(0), comparator=comparator
        )
    multi = _population([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValidationError, match="single-objective"):
        Roulette().select(
            multi, 1, 1, rng=np.random.default_rng(0), comparator=comparator
        )
    infeasible = _population([[1.0], [2.0]], cv_values=[0.0, 0.1])
    with pytest.raises(ValidationError, match="feasible"):
        Roulette().select(
            infeasible, 1, 1, rng=np.random.default_rng(0), comparator=comparator
        )
    nonfinite = _population([[1.0], [np.nan]])
    with pytest.raises(ValidationError, match="finite"):
        Roulette().select(
            nonfinite, 1, 1, rng=np.random.default_rng(0), comparator=comparator
        )


def test_roulette_validates_counts_and_zero_counts_do_not_draw() -> None:
    population = _population([[1.0], [2.0]])
    selection = Roulette()
    comparator = SingleObjective()
    for n_pair, n_parents in ((-1, 1), (1, -1), (True, 1), (1, 1.5)):
        with pytest.raises(ValidationError):
            selection.select(
                population,
                n_pair,
                n_parents,
                rng=np.random.default_rng(0),
                comparator=comparator,
            )
    rng = np.random.default_rng(9)
    before = copy.deepcopy(rng.bit_generator.state)
    empty_pairs = selection.select(population, 0, 2, rng=rng, comparator=comparator)
    empty_parents = selection.select(population, 2, 0, rng=rng, comparator=comparator)
    assert empty_pairs.shape == (0, 2)
    assert empty_parents.shape == (2, 0)
    assert rng.bit_generator.state == before


def test_random_selection_is_uniform_with_explicit_or_bound_generator() -> None:
    population = _population([[1.0], [2.0], [4.0], [8.0]])
    selection = Random()
    comparator = SingleObjective()
    expected_rng = np.random.default_rng(17)
    expected = expected_rng.integers(0, 4, size=(5, 2))
    actual = selection.select(
        population,
        n_pair=5,
        n_parents=2,
        rng=np.random.default_rng(17),
        comparator=comparator,
    )
    assert actual.shape == (5, 2)
    assert actual.dtype.kind in "iu"
    np.testing.assert_array_equal(actual, expected)
    with standalone(selection, rng=np.random.default_rng(7)):
        bound = selection.select(population, 4, 3, comparator=comparator)
    expected_bound = np.random.default_rng(7).integers(0, 4, size=(4, 3))
    np.testing.assert_array_equal(bound, expected_bound)


def test_random_validates_empty_population_and_counts() -> None:
    comparator = SingleObjective()
    selection = Random()
    empty = _population(np.empty((0, 1)))
    with pytest.raises(ValidationError, match="non-empty"):
        selection.select(
            empty, 1, 1, rng=np.random.default_rng(0), comparator=comparator
        )
    population = _population([[1.0], [2.0]])
    for n_pair, n_parents in ((-1, 1), (1, -1), (False, 1), (1, 2.5)):
        with pytest.raises(ValidationError):
            selection.select(
                population,
                n_pair,
                n_parents,
                rng=np.random.default_rng(0),
                comparator=comparator,
            )
    rng = np.random.default_rng(21)
    before = copy.deepcopy(rng.bit_generator.state)
    assert selection.select(population, 0, 3, rng=rng, comparator=comparator).shape == (
        0,
        3,
    )
    assert selection.select(population, 3, 0, rng=rng, comparator=comparator).shape == (
        3,
        0,
    )
    assert rng.bit_generator.state == before
