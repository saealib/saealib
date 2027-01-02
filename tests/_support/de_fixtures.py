"""Shared fixtures for differential-evolution unit tests."""

from __future__ import annotations

import numpy as np

from saealib import Problem
from saealib.algorithm import DE, EnsembleDE
from saealib.algorithm.de import RandomBase
from saealib.crossover import Binomial
from saealib.population import PopulationAttribute


def sphere_problem(*, direction: float = -1.0) -> Problem:
    return Problem(
        lambda x: np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([direction]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )


def population_attrs(
    problem: Problem, template: DE | EnsembleDE | None = None
) -> list[PopulationAttribute]:
    attrs = [
        PopulationAttribute("x", np.float64, (problem.dim,)),
        PopulationAttribute("f", np.float64, (problem.n_obj,)),
        PopulationAttribute("g", np.float64, (problem.n_constraints,)),
        PopulationAttribute("cv", np.float64, ()),
        PopulationAttribute("id", np.int64, (), -1),
    ]
    algorithm = DE(RandomBase(), 1, Binomial()) if template is None else template
    return attrs + algorithm.get_required_attrs(problem)
