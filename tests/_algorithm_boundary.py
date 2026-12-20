"""Small test helpers for exercising the canonical ask/tell boundary."""

from __future__ import annotations

from saealib.context import OptimizationState
from saealib.execution.component_streams import _standalone


def ask(algorithm, state, provider=None, *, n_offspring=None):
    with _standalone(algorithm, state.problem, seed=int(state.rng.integers(2**32))):
        return algorithm.ask(
            state.population,
            state.archive,
            n_offspring=n_offspring,
            comparator=state.comparator,
        )


def tell(algorithm, state, offspring, provider=None):
    with _standalone(algorithm, state.problem, seed=int(state.rng.integers(2**32))):
        return algorithm.tell(
            state.population, offspring, None, comparator=state.comparator
        )


def evaluated_state(problem, size, seed, extra_attrs=None):
    import numpy as np

    from saealib.population import (
        Archive,
        ParetoArchive,
        Population,
        PopulationAttribute,
    )

    attrs = [
        PopulationAttribute("x", float, (problem.dim,)),
        PopulationAttribute("f", float, (problem.n_obj,)),
        PopulationAttribute("g", float, (0,)),
        PopulationAttribute("cv", float, ()),
        PopulationAttribute("id", np.int64, (), default=-1),
    ]
    rng = np.random.default_rng(seed)
    x = rng.uniform(problem.lb, problem.ub, size=(size, problem.dim))
    population = Population(attrs + list(extra_attrs or []), init_capacity=size)
    population.extend(
        dict(
            x=x,
            f=np.sum(x**2, axis=1, keepdims=True),
            g=np.empty((size, 0)),
            cv=np.zeros(size),
        )
    )
    return OptimizationState(
        problem=problem,
        population=population,
        archive=Archive(attrs, init_capacity=size),
        pareto_archive=ParetoArchive(attrs, init_capacity=size),
        rng=rng,
    )
