"""Small test helpers for exercising the canonical ask/tell boundary."""

from __future__ import annotations

from typing import Any, cast

from saealib.algorithms.base import ProposalRequest
from saealib.context import OptimizationState
from saealib.core.contracts import FeedbackBatch
from saealib.core.state import StateView


def view(
    algorithm: Any,
    state: OptimizationState,
    provider: Any | None = None,
) -> StateView:
    """Bind an optimization state and dispatch sink to a read-only view."""
    dispatch = getattr(provider, "dispatch", None)
    if not callable(dispatch):
        dispatch = None
    return state._store.view(
        algorithm.contract().state,
        context=state,
        dispatch=dispatch,
    )


def ask(
    algorithm: Any,
    state: OptimizationState,
    provider: Any | None = None,
    *,
    n_offspring: int | None = None,
) -> Any:
    """Call a proposer through the canonical request/state boundary."""
    proposal = algorithm.ask(
        ProposalRequest(n_offspring=n_offspring),
        view(algorithm, state, provider),
    )
    return proposal.candidates


def tell(
    algorithm: Any,
    state: OptimizationState,
    offspring: Any,
    provider: Any | None = None,
) -> Any:
    """Call a feedback consumer with the evaluated batch bound in state."""
    state.offspring = offspring
    return algorithm.tell(
        cast(FeedbackBatch, object()),
        view(algorithm, state, provider),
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
