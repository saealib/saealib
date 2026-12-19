"""Representation-agnostic genetic algorithm profile."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from saealib.algorithms.base import (
    AskTellAlgorithm,
    ProposalRequest,
    _AlgorithmComponent,
    _require_role,
    algorithm_context,
    algorithm_state,
)
from saealib.algorithms.ga import _select_survivors
from saealib.core.contracts import (
    FeedbackBatch,
    FeedbackRequirement,
    PartSpec,
    ProposalBatch,
    ProposalRelations,
)
from saealib.core.state import POPULATIONS_MAIN, StatePatch, StateView
from saealib.diagnostics import Diagnostic
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.population.genome import GenomeBatch

if TYPE_CHECKING:
    from saealib.comparators import Comparator
    from saealib.operators.selection import ParentSelection, SurvivorSelection
    from saealib.policies.feedback import FeedbackResult
    from saealib.population import Archive, Population
    from saealib.problem import Problem
    from saealib.problem.view import ProblemView

__all__ = ["GenomeGA"]

_OWNER = "a driven GenomeGA"


def _crossover_genomes(
    operator: object,
    parents: GenomeBatch,
    *,
    n_pair: int,
    n_parents: int,
    rng: np.random.Generator | None,
) -> GenomeBatch:
    method = getattr(operator, "crossover_genomes", None)
    if method is None:
        method = getattr(operator, "apply", None)
    if not callable(method):
        raise TypeError("crossover must provide crossover_genomes()")
    if getattr(operator, "crossover_genomes", None) is not None:
        return method(parents, n_pair=n_pair, n_parents=n_parents, rng=rng)
    return method(parents, rng=rng)


def _mutate_genomes(
    operator: object,
    candidates: GenomeBatch,
    *,
    rng: np.random.Generator | None,
    space: object,
) -> GenomeBatch:
    method = getattr(operator, "mutate_genomes", None)
    if method is None:
        method = getattr(operator, "apply", None)
    if not callable(method):
        raise TypeError("mutation must provide mutate_genomes()")
    if getattr(operator, "mutate_genomes", None) is not None:
        return method(candidates, rng=rng, space=space)
    return method(candidates, rng=rng)


def _offspring_batch(
    population: Population,
    *,
    target: int,
    n_parents: int,
    n_children: int,
    parent_selection: ParentSelection,
    crossover: object,
    mutation: object,
    selection_rng: np.random.Generator | None,
    crossover_rng: np.random.Generator | None,
    mutation_rng: np.random.Generator | None,
    space: object,
    comparator: Comparator,
) -> GenomeBatch:
    """Return ``target`` offspring genomes of ``population``.

    Selects the parents, crosses them, mutates every row the crossover
    produced, and keeps the first ``target`` rows.
    """
    n_pair = math.ceil(target / n_children)
    parent_indices = parent_selection.select(
        population,
        n_pair=n_pair,
        n_parents=n_parents,
        rng=selection_rng,
        comparator=comparator,
    )
    parents = population.genomes.take(
        np.asarray(parent_indices).reshape(-1) % len(population)
    )
    offspring = _crossover_genomes(
        crossover, parents, n_pair=n_pair, n_parents=n_parents, rng=crossover_rng
    )
    offspring = _mutate_genomes(mutation, offspring, rng=mutation_rng, space=space)
    return offspring.take(np.arange(target, dtype=np.intp))


def _candidate_rows(
    population: Population, genomes: GenomeBatch, problem: Problem
) -> Population:
    """Return a candidate population of ``genomes`` awaiting evaluation."""
    count = len(genomes)
    candidates = population.empty_like(capacity=count)
    candidates.extend(
        {
            "f": np.full((count, problem.n_obj), np.nan),
            "g": np.zeros((count, problem.n_constraints)),
            "cv": np.zeros(count),
            "genome": genomes,
        }
    )
    return candidates


def _require_genome_codec(problem: Problem | ProblemView) -> None:
    """Refuse a bound problem whose search space has no usable genome codec."""
    codec = problem.space.services.require("GenomeCodec")
    if not callable(getattr(codec, "encode", None)):
        raise ConfigurationError(
            "a driven GenomeGA reuses the rows of a retried plan, so the "
            f"GenomeCodec of the problem's search space must encode genomes, "
            f"and {type(codec).__name__} offers no encode method",
            code="missing_genome_codec",
        )


class GenomeGA(AskTellAlgorithm):
    """A small ``ask``/``tell`` GA that only uses the GenomeBatch protocol."""

    def __init__(
        self,
        crossover: object,
        mutation: object,
        parent_selection: ParentSelection,
        survivor_selection: SurvivorSelection,
    ) -> None:
        self.crossover = crossover
        self.mutation = mutation
        self.parent_selection = parent_selection
        self.survivor_selection = survivor_selection
        self.n_parents = int(getattr(crossover, "n_parents", 2))
        self.n_children = int(getattr(crossover, "n_children", 2))
        if self.n_parents < 1 or self.n_children < 1:
            raise ValidationError("crossover parent and child counts must be positive")

    def contract(self):
        """Return the component contract for this genetic algorithm."""
        base = super().contract()
        proposer = base.ports["proposer"]
        output = proposer.outputs[0]
        output = replace(output, required_services=())
        return replace(
            base,
            ports={
                "proposer": replace(proposer, outputs=(output,)),
                **{
                    key: value for key, value in base.ports.items() if key != "proposer"
                },
            },
            parts=(
                PartSpec(
                    name="crossover", contract=cast(Any, self.crossover).contract()
                ),
                PartSpec(name="mutation", contract=cast(Any, self.mutation).contract()),
                PartSpec(
                    name="parent_selection", contract=self.parent_selection.contract()
                ),
                PartSpec(
                    name="survivor_selection",
                    contract=self.survivor_selection.contract(),
                ),
            ),
        )

    def ask(
        self,
        request: ProposalRequest,
        state: StateView,
    ) -> ProposalBatch:
        """Generate offspring from the current optimization state."""
        ctx = algorithm_context(state)
        selection_ctx = algorithm_state(ctx)
        n_offspring = request.n_offspring
        popsize = len(ctx.population)
        target = popsize if n_offspring is None else n_offspring
        if target < 0:
            raise ValidationError("n_offspring must be non-negative")
        if target == 0:
            candidates = ctx.population.empty_like(capacity=0)
            return ProposalBatch.from_allocator(
                ctx.proposal_id_allocator,
                candidates=candidates,
                relations=ProposalRelations(row_count=0),
                requirements=FeedbackRequirement(quantities=()),
            )
        offspring = _offspring_batch(
            ctx.population,
            target=target,
            n_parents=self.n_parents,
            n_children=self.n_children,
            parent_selection=self.parent_selection,
            crossover=self.crossover,
            mutation=self.mutation,
            selection_rng=ctx.rng,
            crossover_rng=ctx.rng,
            mutation_rng=ctx.rng,
            space=ctx.problem.space,
            comparator=selection_ctx.comparator,
        )
        candidates = _candidate_rows(ctx.population, offspring, ctx.problem)
        return ProposalBatch.from_allocator(
            ctx.proposal_id_allocator,
            candidates=candidates,
            relations=ProposalRelations(row_count=len(candidates)),
            requirements=FeedbackRequirement(quantities=()),
        )

    def tell(
        self,
        feedback: FeedbackBatch,
        state: StateView,
    ) -> StatePatch:
        """Update the population with evaluated offspring."""
        del feedback
        ctx = algorithm_context(state)
        offspring = ctx.offspring
        if offspring is None:
            raise ConfigurationError("GenomeGA.tell() requires an offspring population")
        population = ctx.population
        survivor_state = algorithm_state(ctx)
        _select_survivors(
            population,
            offspring,
            self.survivor_selection,
            rng=survivor_state.rng,
            comparator=survivor_state.comparator,
        )
        return StatePatch(writes={POPULATIONS_MAIN: population})

    def _for_driver(self) -> _GenomeGAComponent:
        """Return this algorithm's operators as a driven-run algorithm component."""
        _require_genome_operator(self.crossover, "crossover", "crossover_genomes")
        _require_genome_operator(self.mutation, "mutation", "mutate_genomes")
        _require_role(self.parent_selection, "parent_selection", owner=_OWNER)
        _require_role(self.survivor_selection, "survivor_selection", owner=_OWNER)
        return _GenomeGAComponent(
            crossover=self.crossover,
            mutation=self.mutation,
            parent_selection=self.parent_selection,
            survivor_selection=self.survivor_selection,
        )


def _require_genome_operator(
    operator: object, role_name: str, genome_method: str
) -> None:
    """Refuse an operator a driven GenomeGA cannot vary genomes with.

    Raises
    ------
    ConfigurationError
        If ``operator`` does not carry ``role_name``, or carries neither
        ``genome_method`` nor ``apply``.
    """
    _require_role(operator, role_name, owner=_OWNER)
    if callable(getattr(operator, genome_method, None)) or callable(
        getattr(operator, "apply", None)
    ):
        return
    raise ConfigurationError(
        f"a driven GenomeGA varies genomes with {genome_method}() or apply(), and "
        f"{type(operator).__name__} offers neither"
    )


class _GenomeGAComponent(_AlgorithmComponent):
    """The built-in genome algorithm as a driven-run algorithm component.

    Holds one configuration's operators, each at one attribute, and reads the
    parent and child counts of the crossover it varies with.  Parent selection
    draws from the stream bound to its own position, and the genome variation
    from the stream bound to the operator that runs it.
    """

    def __init__(
        self,
        *,
        crossover: Any,
        mutation: Any,
        parent_selection: ParentSelection,
        survivor_selection: SurvivorSelection,
    ) -> None:
        self.crossover = crossover
        self.mutation = mutation
        self.parent_selection = parent_selection
        self.survivor_selection = survivor_selection

    def check_problem(
        self, problem: ProblemView, population_size: int | None
    ) -> tuple[Diagnostic, ...]:
        """Refuse a bound problem whose search space has no usable genome codec."""
        del population_size
        _require_genome_codec(problem)
        return ()

    def ask(
        self,
        population: Population,
        archive: Archive,
        *,
        n_offspring: int | None,
        comparator: Comparator,
    ) -> Population:
        """Return one generation of offspring for the working population."""
        del archive
        n_parents = self.crossover.n_parents
        n_children = self.crossover.n_children
        if n_parents < 1 or n_children < 1:
            raise ValidationError("crossover parent and child counts must be positive")
        target = len(population) if n_offspring is None else n_offspring
        genomes = _offspring_batch(
            population,
            target=target,
            n_parents=n_parents,
            n_children=n_children,
            parent_selection=self.parent_selection,
            crossover=self.crossover,
            mutation=self.mutation,
            selection_rng=None,
            crossover_rng=self.crossover.rng,
            mutation_rng=self.mutation.rng,
            space=self.problem.space,
            comparator=comparator,
        )
        validation = self.problem.space.validate(genomes)
        if not validation.valid:
            raise ValidationError(
                "the genome variation produced invalid genomes: "
                + "; ".join(validation.errors)
            )
        return _candidate_rows(population, genomes, self.problem)

    def tell(
        self,
        population: Population,
        offspring: Population,
        feedback: FeedbackResult,
        *,
        comparator: Comparator,
    ) -> None:
        """Select the (mu+lambda) survivors of the working population."""
        del feedback
        _select_survivors(
            population,
            offspring,
            self.survivor_selection,
            rng=None,
            comparator=comparator,
        )
