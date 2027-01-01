"""Focused tests for compiler-resolved service bindings."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import numpy as np
from _algorithm_boundary import StandaloneState
from _algorithm_boundary import ask as algorithm_ask

from saealib.algorithm.ga import GA
from saealib.algorithm.pso import PSO
from saealib.crossover.crossover import CrossoverSBX
from saealib.mutation.mutation import MutationPolynomial
from saealib.parent_selection import TournamentSelection
from saealib.population import PopulationAttribute
from saealib.problem import Problem
from saealib.survivor_selection import TruncationSelection


def _state(extra_attrs: list[PopulationAttribute] | None = None) -> StandaloneState:
    problem = Problem(
        func=lambda x: float(np.sum(np.asarray(x) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    )
    from _algorithm_boundary import evaluated_state

    return evaluated_state(problem, 4, 7, extra_attrs)


def test_algorithms_resolve_bounds_once_per_ask() -> None:
    state = _state(
        [
            PopulationAttribute("velocity", float, (2,), default=0.0),
            PopulationAttribute("pbest_x", float, (2,), default=np.nan),
            PopulationAttribute("pbest_f", float, (1,), default=np.nan),
            PopulationAttribute("pbest_cv", float, (), default=np.nan),
            PopulationAttribute("pbest_g", float, (0,), default=np.nan),
        ]
    )
    registry = state.problem.space.services
    require = MagicMock(side_effect=registry.require)
    registry.require = require  # type: ignore[assignment]

    require.reset_mock()
    ga = GA(
        crossover=CrossoverSBX(eta=20.0, prob=0.9),
        mutation=MutationPolynomial(eta=20.0, prob=0.1),
        parent_selection=TournamentSelection(tournament_size=2),
        survivor_selection=TruncationSelection(),
    )
    algorithm_ask(
        ga,
        state,
        cast(Any, SimpleNamespace(dispatch=lambda event: None)),
    )
    require.assert_any_call("BoundsService")

    require.reset_mock()
    algorithm_ask(
        PSO(),
        state,
        cast(Any, SimpleNamespace(dispatch=lambda event: None)),
    )
    require.assert_not_called()

    state = _state()
    registry = state.problem.space.services
    require = MagicMock(side_effect=registry.require)
    registry.require = require  # type: ignore[assignment]
    from saealib.algorithm.pymoo_algorithm import _build_pymoo_problem

    _build_pymoo_problem(state.problem, (state.problem.lb, state.problem.ub))
    assert not require.called
