"""Focused tests for compiler-resolved service bindings."""

from __future__ import annotations

from dataclasses import fields
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import numpy as np
from _algorithm_boundary import ask as algorithm_ask
from pymoo.algorithms.soo.nonconvex.ga import GA as PymooGA  # noqa: N811

from saealib.algorithms.ga import GA
from saealib.algorithms.pso import PSO
from saealib.algorithms.pymoo_algorithm import PymooAlgorithm
from saealib.context import OptimizationState
from saealib.operators.crossover import CrossoverSBX
from saealib.operators.mutation import MutationPolynomial
from saealib.operators.selection import TournamentSelection, TruncationSelection
from saealib.population import PopulationAttribute
from saealib.problem import Problem


def _state(extra_attrs: list[PopulationAttribute] | None = None) -> OptimizationState:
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


def test_registry_is_not_used_by_ga_pso_or_pymoo_bound_paths() -> None:
    state = _state(
        [
            PopulationAttribute("velocity", float, (2,), default=0.0),
            PopulationAttribute("pbest_x", float, (2,), default=np.nan),
            PopulationAttribute("pbest_f", float, (1,), default=np.nan),
            PopulationAttribute("pbest_cv", float, (), default=np.nan),
        ]
    )
    registry = state.problem.space.services
    require = MagicMock(side_effect=registry.require)
    registry.require = require  # type: ignore[assignment]

    state.compiled_service("BoundsService")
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
    assert not require.called

    require.reset_mock()
    algorithm_ask(
        PSO(),
        state,
        cast(Any, SimpleNamespace(dispatch=lambda event: None)),
    )
    assert not require.called

    state = _state()
    registry = state.problem.space.services
    require = MagicMock(side_effect=registry.require)
    registry.require = require  # type: ignore[assignment]
    algorithm = PymooAlgorithm(PymooGA(pop_size=4))
    algorithm._build_pymoo_problem(state)
    assert not require.called


def test_binding_is_not_a_checkpoint_dataclass_field(tmp_path) -> None:
    state = _state()
    state.bind_compiled_services(
        {"BoundsService": state.problem.space.services.require("BoundsService")}
    )
    assert "_compiled_services" not in {item.name for item in fields(state)}
    path = tmp_path / "state.npz"
    state.save(path)
    restored = OptimizationState.load(path, state.problem)
    assert restored.compiled_service(
        "BoundsService"
    ) is state.problem.space.services.get("BoundsService")
