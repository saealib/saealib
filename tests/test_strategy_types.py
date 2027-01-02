"""Public strategy value types keep their paths through copies and pickles."""

from __future__ import annotations

import copy
import pickle

import numpy as np

from saealib.population import Population, PopulationAttribute
from saealib.strategy import Progress, Proposal, ProposalResults


def _population() -> Population:
    return Population([PopulationAttribute("id", np.int64, (), -1)], 0)


def test_strategy_value_types_round_trip_copy_and_pickle() -> None:
    population = _population()
    progress = Progress(step=1, fe=2, decision_count=3, gen=4)
    proposal = Proposal(candidates=population, generations=5, scores=[0.5])
    results = ProposalResults(
        candidates=population,
        predictions=["prediction"],
        plan_state={"plan": 1},
        evaluated=np.array([], dtype=bool),
        arrived=np.array([], dtype=bool),
        final=True,
    )
    for clone in (
        copy.copy(progress),
        copy.deepcopy(progress),
        pickle.loads(pickle.dumps(progress)),
    ):
        assert type(clone) is Progress
        assert clone == progress
    for clone in (
        copy.copy(proposal),
        copy.deepcopy(proposal),
        pickle.loads(pickle.dumps(proposal)),
    ):
        assert type(clone) is Proposal
        assert clone.generations == 5
        assert clone.scores == [0.5]
        assert len(clone.candidates) == 0
    for clone in (
        copy.copy(results),
        copy.deepcopy(results),
        pickle.loads(pickle.dumps(results)),
    ):
        assert type(clone) is ProposalResults
        assert clone.final is True
        assert clone.predictions == ["prediction"]
        assert clone.plan_state == {"plan": 1}
        assert len(clone.evaluated) == 0
        assert len(clone.arrived) == 0
        assert len(clone.candidates) == 0
