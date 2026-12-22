"""Small test helpers for exercising the canonical ask/tell boundary."""

from __future__ import annotations

from typing import Any

import numpy as np

from saealib.comparators import FeasibilityFirst, default_comparator
from saealib.execution._component_streams import _standalone


class StandaloneState:
    """State fixture for calling a role component outside a run."""

    def __init__(
        self,
        problem: Any,
        population: Any = None,
        archive: Any = None,
        pareto_archive: Any = None,
        rng: np.random.Generator | None = None,
        *,
        comparator: Any = None,
        populations: dict[str, Any] | None = None,
        archives: dict[str, Any] | None = None,
        offspring: Any = None,
        history: Any = None,
        **values: Any,
    ) -> None:
        if populations is not None:
            population = populations["main"]
        if archives is not None:
            archive = archives["main"]
            pareto_archive = archives.get("pareto", pareto_archive)
        self.problem = problem
        self.population = population
        self.archive = archive
        self.pareto_archive = pareto_archive
        self.rng = rng if rng is not None else np.random.default_rng()
        self.comparator = (
            comparator
            if comparator is not None
            else default_comparator(
                problem.n_obj,
                getattr(problem, "direction", None),
                eps_obj=float(getattr(problem, "eps_obj", 1e-6)),
                constraint_rule=FeasibilityFirst(
                    eps_cv=float(getattr(problem, "eps_cv", 0.0))
                ),
            )
        )
        self.offspring = offspring
        self.history = history
        for name, value in values.items():
            setattr(self, name, value)

    def replace(self, **changes: Any) -> StandaloneState:
        clone = object.__new__(type(self))
        clone.__dict__.update(self.__dict__)
        for name, value in changes.items():
            setattr(clone, name, value)
        return clone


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
    return StandaloneState(
        problem=problem,
        population=population,
        archive=Archive(attrs, init_capacity=size),
        pareto_archive=ParetoArchive(attrs, init_capacity=size),
        rng=rng,
    )
