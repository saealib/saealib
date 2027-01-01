"""Built-in initializers and algorithms contribute driven population schemas."""

from __future__ import annotations

import numpy as np
import pytest

from saealib import (
    Problem,
    max_gen,
)
from saealib.algorithm import GA
from saealib.algorithm.genome_ga import GenomeGA
from saealib.algorithm.pso import PSO
from saealib.crossover import BLXAlpha, Order
from saealib.execution.driving import Optimizer
from saealib.execution.observation import OptimizationState
from saealib.initializer import (
    Genome,
    Random,
)
from saealib.mutation import Swap, Uniform
from saealib.parent_selection import Sequential
from saealib.population import PopulationAttribute
from saealib.space import PermutationSpace
from saealib.strategy import IndividualBased
from saealib.survivor_selection import Truncation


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
            BLXAlpha(0.9, 0.4),
            Uniform(prob=0.1),
            Sequential(),
            Truncation(),
        )
    strategy = IndividualBased(0.1, algorithm=algorithm)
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
    state = _run(checked_runtime, Random(4, 4))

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
    class UserInitializer(Random):
        def get_required_attrs(self, problem):
            return [PopulationAttribute("user_marker", np.float64, (), default=0.0)]

    state = _run(checked_runtime, UserInitializer(4, 4))
    assert "user_marker" in state.population.schema


def test_pso_declared_columns_are_in_the_population_schema(
    checked_runtime,
) -> None:
    state = _run(checked_runtime, Random(4, 4), PSO())

    assert {"velocity", "pbest_x", "pbest_f", "pbest_cv"} <= set(
        state.population.schema
    )


def test_genome_initializer_uses_genome_storage(
    checked_runtime,
) -> None:
    algorithm = GenomeGA(
        Order(),
        Swap(),
        Sequential(),
        Truncation(),
    )
    with pytest.warns(RuntimeWarning, match="feature_encoder_default_selected"):
        state = _run(checked_runtime, Genome(4, 4), algorithm, genome=True)

    assert "x" not in state.population.schema
    assert {"f", "g", "cv", "id", "objective_source"} <= set(state.population.schema)


def test_public_initializer_supplies_the_initial_rows(checked_runtime):
    from saealib.initializer import Initializer
    from saealib.initializer import Initializer as ExecutionInitializer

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
