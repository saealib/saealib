"""Metadata defaults for Algorithm and the algorithm-slot duck typing.

The base ``Algorithm`` provides standard ``get_required_attrs``,
``population_class``, and ``archive_class`` defaults, so a minimal algorithm
implements only ``ask``/``tell``.  The algorithm slot is duck-typed: no
execution path requires ``Algorithm`` inheritance or ``ask``/``tell``.
"""

from __future__ import annotations

import numpy as np

from saealib import (
    CrossoverBLXAlpha,
    MutationUniform,
    Population,
    Problem,
    SequentialSelection,
    SingleObjectiveComparator,
    TruncationSelection,
)
from saealib.algorithms.base import Algorithm, algorithm_context
from saealib.algorithms.deap_algorithm import DeapGenerateUpdateAlgorithm
from saealib.algorithms.ga import GA
from saealib.algorithms.genome_ga import GenomeGA
from saealib.algorithms.pso import PSO
from saealib.algorithms.pymoo_algorithm import PymooAlgorithm
from saealib.core.contracts import (
    FeedbackBatch,
    FeedbackRequirement,
    ProposalBatch,
    ProposalRelations,
)
from saealib.core.state import StatePatch
from saealib.population import Archive


def _problem() -> Problem:
    return Problem(
        func=lambda x: np.array([np.sum(np.asarray(x) ** 2)]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0] * 2,
        ub=[2.0] * 2,
        comparator=SingleObjectiveComparator(),
    )


class _KeepPopulationAlgorithm(Algorithm):
    """Minimal ask/tell-only algorithm that keeps the population as-is."""

    def ask(self, request, state) -> ProposalBatch:
        ctx = algorithm_context(state)
        candidates = ctx.population.empty_like(capacity=0)
        return ProposalBatch.from_allocator(
            ctx.proposal_id_allocator,
            candidates=candidates,
            relations=ProposalRelations(row_count=0),
            requirements=FeedbackRequirement(quantities=()),
        )

    def tell(self, feedback: FeedbackBatch, state) -> StatePatch:
        del feedback, state
        return StatePatch(writes={})


def test_builtin_metadata_overrides_restate_the_defaults() -> None:
    for algorithm_class in (GA, GenomeGA):
        assert "get_required_attrs" not in vars(algorithm_class)
        assert "population_class" not in vars(algorithm_class)
        assert "archive_class" not in vars(algorithm_class)

    for algorithm_class in (PSO, PymooAlgorithm, DeapGenerateUpdateAlgorithm):
        assert "get_required_attrs" in vars(algorithm_class)
        assert "population_class" not in vars(algorithm_class)
        assert "archive_class" not in vars(algorithm_class)


def test_base_defaults_match_the_documented_contract() -> None:
    algorithm = _KeepPopulationAlgorithm()
    assert Algorithm.get_required_attrs(algorithm, _problem()) == []
    assert Algorithm.population_class.fget(algorithm) is Population
    assert Algorithm.archive_class.fget(algorithm) is Archive


def test_ga_declares_every_held_child_component() -> None:
    ga = GA(
        crossover=CrossoverBLXAlpha(0.9, 0.5),
        mutation=MutationUniform(0.1),
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
    )
    declared = {part.name for part in ga.contract().parts}
    for name, value in vars(ga).items():
        child_contract = getattr(value, "contract", None)
        if not callable(child_contract):
            continue
        assert name in declared, f"GA holds undeclared child component {name!r}"
