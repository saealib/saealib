"""Built-in initializers and algorithms contribute driven population schemas."""

from __future__ import annotations

import numpy as np
import pytest

from saealib import (
    GA,
    CrossoverBLXAlpha,
    IndividualBasedStrategy,
    MutationUniform,
    Problem,
    SequentialSelection,
    TruncationSelection,
    max_gen,
)
from saealib.algorithms.genome_ga import GenomeGA
from saealib.algorithms.pso import PSO
from saealib.crossover import OrderCrossover
from saealib.execution.driving import Optimizer
from saealib.execution.observation import OptimizationState
from saealib.initializers import (
    GenomeInitializer,
    RandomInitializer,
)
from saealib.mutation import SwapMutation
from saealib.population import PopulationAttribute
from saealib.space import PermutationSpace


def _problem(*, genome: bool = False) -> Problem:
    space = PermutationSpace(4) if genome else None
    return Problem(
        func=lambda x: np.asarray([float(np.sum(np.asarray(x) ** 2))]),
        dim=4 if genome else 2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=None if genome else [-2.0, -2.0],
        ub=None if genome else [2.0, 2.0],
        space=space,
    )


def _run(
    checked_runtime, initializer, algorithm=None, *, genome: bool = False
) -> OptimizationState:
    problem = _problem(genome=genome)
    if algorithm is None:
        algorithm = GA(
            CrossoverBLXAlpha(0.9, 0.4),
            MutationUniform(prob=0.1),
            SequentialSelection(),
            TruncationSelection(),
        )
    strategy = IndividualBasedStrategy(0.1, algorithm=algorithm)
    optimizer = Optimizer(
        problem,
        strategy=strategy,
        initializer=initializer,
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=1) as runtime:
        return runtime.run()


def test_numeric_initializer_exposes_required_population_columns(
    checked_runtime,
) -> None:
    state = _run(checked_runtime, RandomInitializer(4, 4))

    assert set(state.population.schema) == {
        "f",
        "g",
        "cv",
        "id",
        "in_bounds",
        "objective_source",
        "x",
    }


def test_user_initializer_declares_columns_through_the_general_hook(
    checked_runtime,
) -> None:
    class UserInitializer(RandomInitializer):
        def get_required_attrs(self, problem):
            return [PopulationAttribute("user_marker", np.float64, (), default=0.0)]

    state = _run(checked_runtime, UserInitializer(4, 4))
    assert "user_marker" in state.population.schema


def test_pso_declared_columns_are_in_the_population_schema(
    checked_runtime,
) -> None:
    state = _run(checked_runtime, RandomInitializer(4, 4), PSO())

    assert {"velocity", "pbest_x", "pbest_f", "pbest_cv"} <= set(
        state.population.schema
    )


def test_genome_initializer_uses_genome_storage(
    checked_runtime,
) -> None:
    algorithm = GenomeGA(
        OrderCrossover(),
        SwapMutation(),
        SequentialSelection(),
        TruncationSelection(),
    )
    with pytest.warns(RuntimeWarning, match="feature_encoder_default_selected"):
        state = _run(checked_runtime, GenomeInitializer(4, 4), algorithm, genome=True)

    assert "x" not in state.population.schema
    assert {"f", "g", "cv", "id", "objective_source"} <= set(state.population.schema)


def test_public_initializer_supplies_the_initial_rows(checked_runtime):
    from saealib import Initializer
    from saealib.initializers import Initializer as ExecutionInitializer

    assert Initializer is ExecutionInitializer

    class FixedRows(Initializer):
        n_init_population = 4
        n_init_archive = 4

        def initial_candidates(self, population, archive, *, limit):
            rows = population.empty_like(capacity=4)
            rows.extend({"x": np.arange(8).reshape(4, 2) / 8})
            return rows

    state = _run(checked_runtime, FixedRows())
    np.testing.assert_array_equal(
        state.archive.x[np.argsort(state.archive.id)[:4]],
        np.arange(8).reshape(4, 2) / 8,
    )
