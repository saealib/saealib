"""Integration tests for stable candidate IDs across a real Optimizer run."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

from saealib.comparators import SingleObjectiveComparator
from saealib.context import OptimizationState
from saealib.core.contracts import FeedbackRequirement, ProposalBatch, ProposalRelations
from saealib.core.state import StatePatch, StateView
from saealib.exceptions import ValidationError
from saealib.population import Archive, ParetoArchive, Population, PopulationAttribute
from saealib.problem import Problem
from saealib.stages import AskStage

DIM = 2
N_INIT_ARCHIVE = 10
N_INIT_POP = 6


def _sphere(x: np.ndarray) -> np.ndarray:
    return np.array([np.sum(x**2)])


def _make_problem() -> Problem:
    return Problem(
        func=_sphere,
        dim=DIM,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0] * DIM,
        ub=[5.0] * DIM,
        comparator=SingleObjectiveComparator(),
    )


class _DuplicateRealIdAlgorithm:
    def ask(self, request, state: StateView) -> ProposalBatch:
        del request
        attrs = [
            PopulationAttribute(name="x", dtype=np.float64, shape=(DIM,)),
            PopulationAttribute(name="id", dtype=np.int64, shape=(), default=-1),
        ]
        offspring = Population(attrs, init_capacity=2)
        offspring._extend_internal(
            {
                "x": np.array([[0.0, 0.0], [1.0, 1.0]]),
                "id": np.array([42, 42], dtype=np.int64),
            },
            preserve_ids=True,
        )
        return ProposalBatch.from_allocator(
            state.context.proposal_id_allocator,
            candidates=offspring,
            relations=ProposalRelations(row_count=len(offspring)),
            requirements=FeedbackRequirement(quantities=()),
        )

    def tell(self, feedback, state: StateView) -> StatePatch:
        del feedback, state
        return StatePatch(writes={})


def test_ask_stage_rejects_all_real_duplicate_id_batch():
    problem = _make_problem()
    attrs = [
        PopulationAttribute(name="x", dtype=np.float64, shape=(DIM,)),
        PopulationAttribute(name="id", dtype=np.int64, shape=(), default=-1),
    ]
    pop = Population(attrs, init_capacity=1)
    archive = Archive(attrs, init_capacity=1)
    pareto = ParetoArchive(attrs, init_capacity=1, direction=problem.direction)
    state = OptimizationState(
        problem=problem,
        population=pop,
        archive=archive,
        pareto_archive=pareto,
        rng=np.random.default_rng(0),
    )
    stage = AskStage(cast(Any, _DuplicateRealIdAlgorithm()), cbmanager=None)
    with pytest.raises(ValidationError):
        stage.execute(state)
