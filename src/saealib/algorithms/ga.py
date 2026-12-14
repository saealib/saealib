"""Genetic Algorithm module."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from saealib.algorithms.base import (
    AskTellAlgorithm,
    ProposalRequest,
    _AlgorithmComponent,
    algorithm_context,
    algorithm_state,
)
from saealib.callback import PostAskEvent, PostCrossoverEvent, PostMutationEvent
from saealib.core.contracts import (
    ComponentContract,
    FeedbackBatch,
    FeedbackRequirement,
    PartSpec,
    ProposalBatch,
    ProposalRelations,
)
from saealib.core.state import (
    POPULATIONS_MAIN,
    ExecutionContext,
    StatePatch,
    StateView,
)
from saealib.exceptions import ConfigurationError
from saealib.operators.crossover import (
    Crossover,
    CrossoverCategorical,
    CrossoverIntegerSBX,
)
from saealib.operators.dedup import DuplicateElimination
from saealib.operators.mutation import (
    Mutation,
    MutationCategorical,
    MutationIntegerUniform,
)
from saealib.population import Archive, Population
from saealib.population.genome import DenseVectorBatch
from saealib.problem import Problem
from saealib.registry import register
from saealib.space import BoundsService

if TYPE_CHECKING:
    from saealib.comparators import Comparator
    from saealib.operators.selection import ParentSelection, SurvivorSelection


def _resolve_variation_execution(
    variation_execution: (
        Literal["batch", "sequential"] | dict[str, Literal["batch", "sequential"]]
    ),
    kind: Literal["crossover", "mutation"],
) -> Literal["batch", "sequential"]:
    valid_modes = ("batch", "sequential")
    if isinstance(variation_execution, str):
        if variation_execution not in valid_modes:
            raise ConfigurationError(
                "variation_execution must be 'batch', 'sequential', or a dict "
                "mapping 'crossover' and/or 'mutation' to one of those modes"
            )
        return variation_execution

    if not isinstance(variation_execution, dict):
        raise ConfigurationError(
            "variation_execution must be 'batch', 'sequential', or a dict "
            "mapping 'crossover' and/or 'mutation' to one of those modes"
        )

    unknown_keys = set(variation_execution) - {"crossover", "mutation"}
    invalid_values = [
        value
        for value in variation_execution.values()
        if not isinstance(value, str) or value not in valid_modes
    ]
    if unknown_keys or invalid_values:
        raise ConfigurationError(
            "variation_execution must be 'batch', 'sequential', or a dict "
            "mapping 'crossover' and/or 'mutation' to one of those modes"
        )
    return variation_execution.get(kind, "batch")


def _canonical_merge_pool(
    population: Population, offspring: Population, capacity: int
) -> Population | None:
    """Allocate the private dense pool used only by :meth:`GA.tell`.

    The two callers immediately append populations with the same schema, so
    every live cell is overwritten before the pool is observed.  Keep this
    deliberately narrower than ``Population.empty_like``: exact built-in
    populations, the normal ``get_array`` implementation, and canonical
    identity-backed dense genomes are required.  Any customisation returns
    ``None`` and the caller uses the public-compatible factory.
    """
    if (
        type(population) is not Population
        or type(offspring) is not Population
        or type(population).get_array is not Population.get_array
        or type(offspring).get_array is not Population.get_array
        or population._schema != offspring._schema
        or not isinstance(population._genome_batch, DenseVectorBatch)
        or not isinstance(offspring._genome_batch, DenseVectorBatch)
        or getattr(population._dense_numeric_view, "_canonical_identity_backing", False)
        is not True
        or getattr(offspring._dense_numeric_view, "_canonical_identity_backing", False)
        is not True
        or population._legacy_scalar_x
        or offspring._legacy_scalar_x
        or population._genome_items is not None
        or offspring._genome_items is not None
    ):
        return None

    pool = Population.__new__(Population)
    pool._capacity = capacity
    pool.space = population.space
    pool._size = 0
    pool._structure_version = 0
    pool._value_version = 0
    pool._data = {
        attr.name: np.empty((capacity, *attr.shape), dtype=attr.dtype, order="C")
        for attr in population.attrs
    }
    pool._schema = dict(population._schema)
    pool._cache = {}
    pool._dense_genomes_view_cache = None
    pool._dense_numeric_view = population._dense_numeric_view
    pool._genome_items = None
    pool._legacy_scalar_x = False
    pool._genome_batch = DenseVectorBatch._from_borrowed_view(pool._data["x"])
    return pool


def _route_crossover(
    parent: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    rng: np.random.Generator | None,
    problem: Problem,
    cont_op: Crossover,
    int_op: Crossover,
    cat_op: Crossover,
) -> np.ndarray:
    i_mask = problem.integer_mask
    cat_mask = problem.categorical_mask
    if not i_mask.any() and not cat_mask.any():
        return cont_op.crossover(parent, (lb, ub), rng=rng)

    n_children = cont_op.n_children
    dim = parent.shape[1]
    offspring = np.empty((n_children, dim))
    c_mask = problem.continuous_mask

    if c_mask.any():
        offspring[:, c_mask] = cont_op.crossover(
            parent[:, c_mask], (lb[c_mask], ub[c_mask]), rng=rng
        )
    if i_mask.any():
        offspring[:, i_mask] = int_op.crossover(
            parent[:, i_mask], (lb[i_mask], ub[i_mask]), rng=rng
        )
    if cat_mask.any():
        offspring[:, cat_mask] = cat_op.crossover(
            parent[:, cat_mask], (lb[cat_mask], ub[cat_mask]), rng=rng
        )

    return offspring


def _route_mutation(
    p: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    rng: np.random.Generator | None,
    problem: Problem,
    cont_op: Mutation,
    int_op: Mutation,
    cat_op: Mutation,
) -> np.ndarray:
    i_mask = problem.integer_mask
    cat_mask = problem.categorical_mask
    if not i_mask.any() and not cat_mask.any():
        return cont_op.mutate(p, (lb, ub), rng=rng)

    result = p.copy()
    c_mask = problem.continuous_mask

    if c_mask.any():
        result[c_mask] = cont_op.mutate(p[c_mask], (lb[c_mask], ub[c_mask]), rng=rng)
    if i_mask.any():
        result[i_mask] = int_op.mutate(p[i_mask], (lb[i_mask], ub[i_mask]), rng=rng)
    if cat_mask.any():
        result[cat_mask] = cat_op.mutate(
            p[cat_mask], (lb[cat_mask], ub[cat_mask]), rng=rng
        )

    return result


def _require_typed_crossover(
    crossover: Crossover,
    integer_crossover: Crossover,
    categorical_crossover: Crossover,
) -> None:
    """Refuse typed crossovers that cannot route the configured parent groups."""
    for _name, _op in (
        ("integer_crossover", integer_crossover),
        ("categorical_crossover", categorical_crossover),
    ):
        if _op.n_children != crossover.n_children:
            raise ConfigurationError(
                f"{_name}.n_children={_op.n_children} must equal "
                f"crossover.n_children={crossover.n_children} "
                "for mixed-variable routing"
            )
        if _op.n_parents != crossover.n_parents:
            raise ConfigurationError(
                f"{_name}.n_parents={_op.n_parents} must equal "
                f"crossover.n_parents={crossover.n_parents} "
                "for mixed-variable routing"
            )


def _applied_crossover(
    crossover: Crossover,
    cand: np.ndarray,
    parents: np.ndarray,
    rng: np.random.Generator | None,
    context: Any,
    *,
    batch: bool,
) -> np.ndarray:
    """Apply the crossover post hooks when a context is present."""
    if context is None:
        return cand
    assert rng is not None
    if batch:
        return crossover.post_crossover_batch(cand, parents, rng, context)
    return crossover.post_crossover(cand, parents, rng, context)


def _applied_mutation(
    mutation: Mutation,
    cand: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    rng: np.random.Generator | None,
    context: Any,
    *,
    batch: bool,
) -> np.ndarray:
    """Apply the mutation post hooks when a context is present."""
    if context is None:
        return cand
    assert rng is not None
    if batch:
        return mutation.post_mutation_batch(cand, bounds, rng, context)
    return mutation.post_mutation(cand, bounds, rng, context)


def _crossover_pairs(
    problem: Problem,
    parents_batch: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    *,
    mixed: bool,
    variation_execution: (
        Literal["batch", "sequential"] | dict[str, Literal["batch", "sequential"]]
    ),
    crossover: Callable[[], Crossover],
    integer_crossover: Callable[[], Crossover],
    categorical_crossover: Callable[[], Crossover],
    gate_rng: Callable[[], np.random.Generator],
    operator_rng: Callable[[], np.random.Generator | None],
    context: Any,
) -> np.ndarray:
    """Return post-crossover offspring for a batch of parent groups.

    The pair gate draws from ``gate_rng``; the operators and their post hooks
    draw from the generator returned by ``operator_rng()`` or from the operator's
    bound stream if it returns ``None``.  Mixed problems in batch mode do not
    reproduce the per-pair random-number sequence.
    """
    n_pair = parents_batch.shape[0]
    lb, ub = bounds
    n_children = crossover().n_children
    dim = problem.dim
    mode = _resolve_variation_execution(variation_execution, "crossover")
    use_batch = (not mixed) and (mode == "batch")

    if use_batch:
        gate = gate_rng().random(n_pair) < crossover().prob
        if gate.any():
            batch_offspring = crossover().crossover_batch(
                parents_batch[gate], (lb, ub), rng=operator_rng()
            )
        else:
            batch_offspring = np.empty((0, n_children, dim))
        cand = parents_batch[:, :n_children].copy()
        cand[gate] = batch_offspring
        cand = _applied_crossover(
            crossover(), cand, parents_batch, operator_rng(), context, batch=True
        )
        return cand.reshape(n_pair * n_children, dim)

    if mixed and mode == "batch":
        gate = gate_rng().random(n_pair) < crossover().prob
        cand = parents_batch[:, :n_children].copy()
        if gate.any():
            gated_parents = parents_batch[gate]
            gated_offspring = np.empty((int(gate.sum()), n_children, dim))
            c_mask = problem.continuous_mask
            i_mask = problem.integer_mask
            cat_mask = problem.categorical_mask
            if c_mask.any():
                gated_offspring[:, :, c_mask] = crossover().crossover_batch(
                    gated_parents[:, :, c_mask],
                    (lb[c_mask], ub[c_mask]),
                    rng=operator_rng(),
                )
            if i_mask.any():
                gated_offspring[:, :, i_mask] = integer_crossover().crossover_batch(
                    gated_parents[:, :, i_mask],
                    (lb[i_mask], ub[i_mask]),
                    rng=operator_rng(),
                )
            if cat_mask.any():
                gated_offspring[:, :, cat_mask] = (
                    categorical_crossover().crossover_batch(
                        gated_parents[:, :, cat_mask],
                        (lb[cat_mask], ub[cat_mask]),
                        rng=operator_rng(),
                    )
                )
            cand[gate] = gated_offspring
        cand = _applied_crossover(
            crossover(), cand, parents_batch, operator_rng(), context, batch=True
        )
        return cand.reshape(n_pair * n_children, dim)

    cand = np.empty((n_pair * n_children, dim))
    for i in range(n_pair):
        parent = parents_batch[i]
        if gate_rng().random() < crossover().prob:
            c = _route_crossover(
                parent,
                lb,
                ub,
                operator_rng(),
                problem,
                crossover(),
                integer_crossover(),
                categorical_crossover(),
            )
        else:
            c = parent[:n_children].copy()
        cand[i * n_children : (i + 1) * n_children] = _applied_crossover(
            crossover(), c, parent, operator_rng(), context, batch=False
        )
    return cand


def _mutate_candidates(
    problem: Problem,
    cand: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    *,
    mixed: bool,
    variation_execution: (
        Literal["batch", "sequential"] | dict[str, Literal["batch", "sequential"]]
    ),
    mutation: Callable[[], Mutation],
    integer_mutation: Callable[[], Mutation],
    categorical_mutation: Callable[[], Mutation],
    operator_rng: Callable[[], np.random.Generator | None],
    context: Any,
) -> np.ndarray:
    """Return post-mutation offspring for a batch of candidates.

    The mutations and their post hooks draw from ``operator_rng``, or from the
    generator bound to each operator's bound stream if it returns ``None``.
    """
    lb, ub = bounds
    mode = _resolve_variation_execution(variation_execution, "mutation")
    use_batch = (not mixed) and (mode == "batch")

    if use_batch:
        cand = mutation().mutate_batch(cand, (lb, ub), rng=operator_rng())
        return _applied_mutation(
            mutation(), cand, (lb, ub), operator_rng(), context, batch=True
        )

    if mixed and mode == "batch":
        result = cand.copy()
        c_mask = problem.continuous_mask
        i_mask = problem.integer_mask
        cat_mask = problem.categorical_mask
        if c_mask.any():
            result[:, c_mask] = mutation().mutate_batch(
                cand[:, c_mask], (lb[c_mask], ub[c_mask]), rng=operator_rng()
            )
        if i_mask.any():
            result[:, i_mask] = integer_mutation().mutate_batch(
                cand[:, i_mask], (lb[i_mask], ub[i_mask]), rng=operator_rng()
            )
        if cat_mask.any():
            result[:, cat_mask] = categorical_mutation().mutate_batch(
                cand[:, cat_mask], (lb[cat_mask], ub[cat_mask]), rng=operator_rng()
            )
        return _applied_mutation(
            mutation(), result, (lb, ub), operator_rng(), context, batch=True
        )

    for i in range(len(cand)):
        cand[i] = _route_mutation(
            cand[i],
            lb,
            ub,
            operator_rng(),
            problem,
            mutation(),
            integer_mutation(),
            categorical_mutation(),
        )
        cand[i] = _applied_mutation(
            mutation(), cand[i], (lb, ub), operator_rng(), context, batch=False
        )

    return cand


def _repair(
    problem: Problem,
    cand: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    handler: Any,
    constraints: Any,
) -> np.ndarray:
    """Repair ``cand`` row by row through ``handler``, then through the problem."""
    lb, ub = bounds
    for i in range(len(cand)):
        cand[i] = handler.repair(cand[i], constraints, lb, ub)
    return problem.repair(cand)


def _variation(
    parents: np.ndarray,
    *,
    crossover: Callable[[np.ndarray], np.ndarray],
    mutation: Callable[[np.ndarray], np.ndarray],
    repair: Callable[[np.ndarray], np.ndarray],
    emit: Callable[
        [type[PostCrossoverEvent] | type[PostMutationEvent], np.ndarray], None
    ]
    | None = None,
) -> np.ndarray:
    """Return crossover, repair, mutation and repair; events only with ``emit``."""
    cand = repair(crossover(parents))
    if emit is not None:
        emit(PostCrossoverEvent, cand)
    cand = repair(mutation(cand))
    if emit is not None:
        emit(PostMutationEvent, cand)
    return cand


def _regenerate_duplicates(
    candidates: np.ndarray,
    target: int,
    parents: np.ndarray,
    elimination: DuplicateElimination,
    regenerate: Callable[[int], np.ndarray],
) -> None:
    """Replace the duplicate rows of ``candidates[:target]``."""
    for _ in range(elimination.max_retries):
        duplicate = elimination.find_duplicates(candidates[:target], parents)
        if not duplicate.any():
            break
        indices = np.where(duplicate)[0]
        candidates[indices] = regenerate(len(indices))[: len(indices)]


def _offspring_genomes(
    problem: Problem,
    bounds: tuple[np.ndarray, np.ndarray],
    population: Population,
    comparator: Comparator,
    *,
    target: int,
    variation_execution: (
        Literal["batch", "sequential"] | dict[str, Literal["batch", "sequential"]]
    ),
    crossover: Crossover,
    mutation: Mutation,
    parent_selection: ParentSelection,
    integer_crossover: Crossover,
    integer_mutation: Mutation,
    categorical_crossover: Crossover,
    categorical_mutation: Mutation,
    duplicate_elimination: DuplicateElimination | None,
    gate_rng: np.random.Generator,
) -> np.ndarray:
    """Return the driven offspring genomes, before truncation."""
    pop = population.get_array("x")
    popsize = len(pop)
    mixed = bool(problem.integer_mask.any() or problem.categorical_mask.any())
    if mixed:
        _require_typed_crossover(crossover, integer_crossover, categorical_crossover)
    handler = problem.handler
    constraints = problem.constraints

    def generate(count: int) -> np.ndarray:
        n_pair = math.ceil(count / crossover.n_children)
        indices = (
            parent_selection.select(
                population,
                n_pair=n_pair,
                n_parents=crossover.n_parents,
                rng=None,
                comparator=comparator,
            )
            % popsize
        )
        return _variation(
            pop[indices],
            crossover=lambda parents: _crossover_pairs(
                problem,
                parents,
                bounds,
                mixed=mixed,
                variation_execution=variation_execution,
                crossover=lambda: crossover,
                integer_crossover=lambda: integer_crossover,
                categorical_crossover=lambda: categorical_crossover,
                gate_rng=lambda: gate_rng,
                operator_rng=lambda: None,
                context=None,
            ),
            mutation=lambda cand: _mutate_candidates(
                problem,
                cand,
                bounds,
                mixed=mixed,
                variation_execution=variation_execution,
                mutation=lambda: mutation,
                integer_mutation=lambda: integer_mutation,
                categorical_mutation=lambda: categorical_mutation,
                operator_rng=lambda: None,
                context=None,
            ),
            repair=lambda cand: _repair(problem, cand, bounds, handler, constraints),
        )

    cand = generate(target)
    if duplicate_elimination is not None:
        pop_x = population.get_array("x")
        _regenerate_duplicates(cand, target, pop_x, duplicate_elimination, generate)

    return cand


def _select_survivors(
    population: Population,
    offspring: Population,
    survivor_selection: SurvivorSelection,
    *,
    rng: np.random.Generator | None,
    comparator: Comparator,
) -> None:
    """Write the (mu+lambda) survivors of ``population`` and ``offspring``."""
    popsize = len(population)
    pool = _canonical_merge_pool(population, offspring, popsize + len(offspring))
    if pool is None:
        pool = population.empty_like(capacity=popsize + len(offspring))
    pool._extend_internal(population, preserve_ids=True)
    pool._extend_internal(offspring, preserve_ids=True)

    survivor_idx = survivor_selection.select(
        pool,
        popsize,
        rng=rng,
        comparator=comparator,
    )

    if not population._replace_from_population(pool, survivor_idx, preserve_ids=True):
        population.clear()
        population._extend_internal(pool.extract(survivor_idx), preserve_ids=True)


@register()
class GA(AskTellAlgorithm):
    """
    Genetic Algorithm class.

    Attributes
    ----------
    crossover : Crossover
        Crossover operator for continuous dimensions.
    mutation : Mutation
        Mutation operator for continuous dimensions.
    parent_selection : ParentSelection
        Parent selection operator.
    survivor_selection : SurvivorSelection
        Survivor selection operator.
    integer_crossover : Crossover
        Crossover operator for integer dimensions.
    integer_mutation : Mutation
        Mutation operator for integer dimensions.
    categorical_crossover : Crossover
        Crossover operator for categorical dimensions.
    categorical_mutation : Mutation
        Mutation operator for categorical dimensions.
    duplicate_elimination : DuplicateElimination or None
        When set, offspring that duplicate any member of the current population
        are replaced by re-generated candidates (up to ``max_retries`` attempts).
        ``None`` disables duplicate elimination (default behaviour).
    variation_execution : {"batch", "sequential"} or dict
        Execution mode for crossover and mutation. A string applies to both;
        a dict may set ``"crossover"`` and ``"mutation"`` independently, with
        omitted keys defaulting to ``"batch"``. In batch mode, all gate
        decisions and operations complete before any post-operation hook runs,
        so a stateful hook cannot influence a later individual's operation.
        Sequential mode completes each individual's operation and hook before
        starting the next, preserving the pre-batching behavior byte-for-byte.
        Mixed-variable problems now use per-type batch operations by default,
        which changes their historical random-number sequence; select
        sequential mode to preserve it. This is a semantic choice, not only a
        performance setting.
    """

    def __init__(
        self,
        crossover: Crossover,
        mutation: Mutation,
        parent_selection: ParentSelection,
        survivor_selection: SurvivorSelection,
        *,
        duplicate_elimination: DuplicateElimination | None = None,
        variation_execution: (
            Literal["batch", "sequential"] | dict[str, Literal["batch", "sequential"]]
        ) = "batch",
        integer_crossover: Crossover | None = None,
        integer_mutation: Mutation | None = None,
        categorical_crossover: Crossover | None = None,
        categorical_mutation: Mutation | None = None,
    ):
        """
        Initialize GA (Genetic Algorithm) class.

        Parameters
        ----------
        crossover : Crossover
            Crossover operator for continuous dimensions.
        mutation : Mutation
            Mutation operator for continuous dimensions.
        parent_selection : ParentSelection
            Parent selection operator.
        survivor_selection : SurvivorSelection
            Survivor selection operator.
        duplicate_elimination : DuplicateElimination, optional
            When provided, offspring that duplicate any member of the current
            population are replaced by re-generated candidates.  ``None``
            (default) disables duplicate elimination.
        variation_execution : {"batch", "sequential"} or dict, optional
            Execution mode for crossover and mutation. A string applies to
            both operators. A dict may contain ``"crossover"`` and
            ``"mutation"`` independently; an omitted key defaults to
            ``"batch"``. In batch mode, every individual's gate decision and
            operation is computed before any ``post_crossover`` or
            ``post_mutation`` hook runs for any individual in that call. A
            stateful hook may observe earlier hooks in the subsequent
            post-processing pass, but cannot influence a later individual's
            operation. In sequential mode, each individual's complete
            operation-then-hook cycle finishes before the next begins,
            matching the library's pre-batching behavior byte-for-byte. This
            is a semantic choice, not only a performance setting.
            Mixed-variable problems use per-type batch operations by default,
            changing their historical random-number sequence; use sequential
            mode to preserve it.
        integer_crossover : Crossover, optional
            Crossover operator for integer dimensions.
            Defaults to ``CrossoverIntegerSBX`` with the same rate as *crossover*.
        integer_mutation : Mutation, optional
            Mutation operator for integer dimensions.
            Defaults to ``MutationIntegerUniform`` with the same rate as *mutation*.
        categorical_crossover : Crossover, optional
            Crossover operator for categorical dimensions.
            Defaults to ``CrossoverCategorical`` with the same rate as *crossover*.
        categorical_mutation : Mutation, optional
            Mutation operator for categorical dimensions.
            Defaults to ``MutationCategorical`` with the same rate as *mutation*.
        """
        super().__init__()
        self.crossover = crossover
        self.mutation = mutation
        self.parent_selection = parent_selection
        self.survivor_selection = survivor_selection
        self.duplicate_elimination = duplicate_elimination
        self.variation_execution = variation_execution
        _resolve_variation_execution(self.variation_execution, "crossover")

        _cr = getattr(crossover, "prob", 1.0)
        _pv = getattr(mutation, "prob_var", None)
        self.integer_crossover: Crossover = (
            integer_crossover
            if integer_crossover is not None
            else CrossoverIntegerSBX(_cr, eta=20.0)
        )
        self.integer_mutation: Mutation = (
            integer_mutation
            if integer_mutation is not None
            else MutationIntegerUniform(prob_var=_pv)
        )
        self.categorical_crossover: Crossover = (
            categorical_crossover
            if categorical_crossover is not None
            else CrossoverCategorical(_cr)
        )
        self.categorical_mutation: Mutation = (
            categorical_mutation
            if categorical_mutation is not None
            else MutationCategorical(prob_var=_pv)
        )

        _require_typed_crossover(
            self.crossover, self.integer_crossover, self.categorical_crossover
        )

    def contract(self) -> ComponentContract:
        """Return the genetic-algorithm contract."""
        return replace(
            super().contract(),
            parts=(
                PartSpec(name="crossover", contract=self.crossover.contract()),
                PartSpec(name="mutation", contract=self.mutation.contract()),
                PartSpec(
                    name="parent_selection", contract=self.parent_selection.contract()
                ),
                PartSpec(
                    name="survivor_selection",
                    contract=self.survivor_selection.contract(),
                ),
                PartSpec(
                    name="integer_crossover",
                    contract=self.integer_crossover.contract(),
                ),
                PartSpec(
                    name="integer_mutation", contract=self.integer_mutation.contract()
                ),
                PartSpec(
                    name="categorical_crossover",
                    contract=self.categorical_crossover.contract(),
                ),
                PartSpec(
                    name="categorical_mutation",
                    contract=self.categorical_mutation.contract(),
                ),
            ),
        )

    @property
    def ask_notation(self) -> list[str]:
        """LaTeX notation lines for GA.ask(): select → crossover → mutate."""
        return [
            r"$I_m \leftarrow \mathrm{select}(P,\, n_{pair})$",
            r"$\mathcal{Q} \leftarrow \mathrm{crossover}(P[I_m])$",
            r"$\mathcal{Q} \leftarrow \mathrm{mutate}(\mathcal{Q})$",
        ]

    @property
    def tell_notation(self) -> list[str]:
        r"""LaTeX notation lines for GA.tell(): $(\mu + \lambda)$ survivor selection."""
        return [
            r"$P \leftarrow \mathrm{select}_{(\mu+\lambda)}"
            r"(P \cup \mathcal{Q},\, \mu)$",
        ]

    def ask(
        self,
        request: ProposalRequest,
        state: StateView,
    ) -> ProposalBatch:
        """
        Generate offspring via crossover and mutation.

        Parameters
        ----------
        request : ProposalRequest
            Request-specific offspring count.
        state : StateView
            Read-only algorithm state view.

        Returns
        -------
        ProposalBatch
        """
        ctx = algorithm_context(state)
        selection_ctx = algorithm_state(ctx)
        n_offspring = request.n_offspring
        # Re-validate per-type crossover consistency here because operators may be
        # replaced or mutated after __init__, bypassing constructor checks.
        if ctx.problem.integer_mask.any() or ctx.problem.categorical_mask.any():
            _require_typed_crossover(
                self.crossover, self.integer_crossover, self.categorical_crossover
            )

        mixed = bool(
            ctx.problem.integer_mask.any() or ctx.problem.categorical_mask.any()
        )

        pop = ctx.population.get_array("x")
        popsize = len(pop)
        target = n_offspring if n_offspring is not None else popsize
        bounds_srv = cast(BoundsService, ctx.compiled_service("BoundsService"))
        lb, ub = bounds_srv.bounds
        n_children = self.crossover.n_children
        n_pair = math.ceil(target / n_children)
        parent_idx_m = (
            self.parent_selection.select(
                ctx.population,
                n_pair=n_pair,
                n_parents=self.crossover.n_parents,
                rng=ctx.rng,
                comparator=selection_ctx.comparator,
            )
            % popsize
        )
        handler = ctx.problem.handler
        constraints = ctx.problem.constraints

        parents_batch = pop[parent_idx_m]
        cand = _variation(
            parents_batch,
            crossover=lambda parents: self._crossover_pairs(
                ctx, parents, lb, ub, mixed
            ),
            mutation=lambda cand: self._mutate_candidates(ctx, cand, lb, ub, mixed),
            repair=lambda cand: self._repair_batch(
                ctx, cand, handler, constraints, lb, ub
            ),
            emit=lambda kind, rows: state.dispatch(kind(ctx=ctx, candidates=rows)),
        )

        if self.duplicate_elimination is not None:
            pop_x = ctx.population.get_array("x")
            de = self.duplicate_elimination
            _regenerate_duplicates(
                cand,
                target,
                pop_x,
                de,
                lambda count: self._make_offspring(
                    ctx, count, pop, popsize, lb, ub, handler, constraints
                ),
            )

        state.dispatch(PostAskEvent(ctx=ctx, candidates=cand))

        cand_pop = ctx.population.empty_like(capacity=target)
        cand_pop.extend({"x": cand[:target]})
        return ProposalBatch.from_allocator(
            ctx.proposal_id_allocator,
            candidates=cand_pop,
            relations=ProposalRelations(row_count=len(cand_pop)),
            requirements=FeedbackRequirement(quantities=()),
        )

    def _crossover_pairs(
        self,
        ctx: ExecutionContext,
        parents_batch: np.ndarray,
        lb: np.ndarray,
        ub: np.ndarray,
        mixed: bool,
    ) -> np.ndarray:
        """Return post-crossover offspring for a batch of parent groups."""
        return _crossover_pairs(
            ctx.problem,
            parents_batch,
            (lb, ub),
            mixed=mixed,
            variation_execution=self.variation_execution,
            crossover=lambda: self.crossover,
            integer_crossover=lambda: self.integer_crossover,
            categorical_crossover=lambda: self.categorical_crossover,
            gate_rng=lambda: ctx.rng,
            operator_rng=lambda: ctx.rng,
            context=ctx,
        )

    def _mutate_candidates(
        self,
        ctx: ExecutionContext,
        cand: np.ndarray,
        lb: np.ndarray,
        ub: np.ndarray,
        mixed: bool,
    ) -> np.ndarray:
        """Return post-mutation offspring for a batch of candidates."""
        return _mutate_candidates(
            ctx.problem,
            cand,
            (lb, ub),
            mixed=mixed,
            variation_execution=self.variation_execution,
            mutation=lambda: self.mutation,
            integer_mutation=lambda: self.integer_mutation,
            categorical_mutation=lambda: self.categorical_mutation,
            operator_rng=lambda: ctx.rng,
            context=ctx,
        )

    def _repair_batch(
        self,
        ctx: ExecutionContext,
        cand: np.ndarray,
        handler: Any,
        constraints: Any,
        lb: np.ndarray,
        ub: np.ndarray,
    ) -> np.ndarray:
        """Repair ``cand`` through ``handler``, then through the problem."""
        return _repair(ctx.problem, cand, (lb, ub), handler, constraints)

    def _make_offspring(
        self,
        ctx: ExecutionContext,
        n_target: int,
        pop: np.ndarray,
        popsize: int,
        lb: np.ndarray,
        ub: np.ndarray,
        handler: Any,
        constraints: Any,
    ) -> np.ndarray:
        """Generate ``n_target`` offspring without dispatching events."""
        mixed = bool(
            ctx.problem.integer_mask.any() or ctx.problem.categorical_mask.any()
        )
        n_children = self.crossover.n_children
        n_pair = math.ceil(n_target / n_children)
        parent_idx = (
            self.parent_selection.select(
                ctx.population,
                n_pair=n_pair,
                n_parents=self.crossover.n_parents,
                rng=ctx.rng,
                comparator=algorithm_state(ctx).comparator,
            )
            % popsize
        )
        return _variation(
            pop[parent_idx],
            crossover=lambda parents: self._crossover_pairs(
                ctx, parents, lb, ub, mixed
            ),
            mutation=lambda cand: self._mutate_candidates(ctx, cand, lb, ub, mixed),
            repair=lambda cand: self._repair_batch(
                ctx, cand, handler, constraints, lb, ub
            ),
        )

    def tell(
        self,
        feedback: FeedbackBatch,
        state: StateView,
    ) -> StatePatch:
        """
        Update the population using (μ+λ) survivor selection.

        Parameters
        ----------
        feedback : FeedbackBatch
            Feedback delivered for the current proposal.
        state : StateView
            Read-only algorithm state view.
        """
        del feedback
        ctx = algorithm_context(state)
        offspring = ctx.offspring
        if offspring is None:
            raise ConfigurationError("GA.tell() requires an offspring population")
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

    def _for_driver(self, *, problem: Problem) -> _GAComponent:
        """Return this algorithm's settings as a driven-run algorithm component.

        ``problem`` is the problem the component is prepared for; its named
        bounds service and dense numeric view are resolved and checked here,
        before the run evaluates anything.
        """
        return _GAComponent(
            bounds=_driver_bounds(problem),
            crossover=self.crossover,
            mutation=self.mutation,
            parent_selection=self.parent_selection,
            survivor_selection=self.survivor_selection,
            integer_crossover=self.integer_crossover,
            integer_mutation=self.integer_mutation,
            categorical_crossover=self.categorical_crossover,
            categorical_mutation=self.categorical_mutation,
            duplicate_elimination=self.duplicate_elimination,
            variation_execution=self.variation_execution,
        )


def _driver_bounds(problem: Problem) -> BoundsService:
    """Return the bounds service a driven GA varies against for ``problem``.

    Resolves the problem's named ``BoundsService`` and ``DenseNumericView`` and
    checks one bound per variable and the dense view contract.

    Raises
    ------
    ValidationError
        If the problem's search space offers no bounds service or no dense
        numeric view; ``ServiceRegistry.require`` raises it.
    ConfigurationError
        If the bounds service does not report a ``(problem.dim,)`` pair, or the
        dense numeric view does not provide ``get_view``.
    """
    services = problem.space.services
    bounds = cast(BoundsService, services.require("BoundsService"))
    dense = services.require("DenseNumericView")
    lb, ub = (np.asarray(value) for value in bounds.bounds)
    if lb.shape != (problem.dim,) or ub.shape != (problem.dim,):
        raise ConfigurationError(
            "the bounds service must report one lower bound and one upper bound "
            f"for each of the {problem.dim} variables, and it reports "
            f"{lb.shape} and {ub.shape}"
        )
    if not callable(getattr(dense, "get_view", None)):
        raise ConfigurationError(
            "the dense numeric view must provide a get_view(genomes) method"
        )
    return bounds


class _GAComponent(_AlgorithmComponent):
    """The built-in genetic algorithm as a driven-run algorithm component.

    Holds one GA configuration's operators, each at one attribute, and the
    bounds service of the problem it was prepared for.  The crossover gate
    draws from this component's position stream and every operator and
    selection from the stream bound to its own position.
    """

    def __init__(
        self,
        *,
        bounds: BoundsService,
        crossover: Crossover,
        mutation: Mutation,
        parent_selection: ParentSelection,
        survivor_selection: SurvivorSelection,
        integer_crossover: Crossover,
        integer_mutation: Mutation,
        categorical_crossover: Crossover,
        categorical_mutation: Mutation,
        duplicate_elimination: DuplicateElimination | None = None,
        variation_execution: (
            Literal["batch", "sequential"] | dict[str, Literal["batch", "sequential"]]
        ) = "batch",
    ) -> None:
        self.bounds = bounds
        self.crossover = crossover
        self.mutation = mutation
        self.parent_selection = parent_selection
        self.survivor_selection = survivor_selection
        self.integer_crossover = integer_crossover
        self.integer_mutation = integer_mutation
        self.categorical_crossover = categorical_crossover
        self.categorical_mutation = categorical_mutation
        self.duplicate_elimination = duplicate_elimination
        self.variation_execution = variation_execution
        _resolve_variation_execution(self.variation_execution, "crossover")
        _require_typed_crossover(crossover, integer_crossover, categorical_crossover)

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
        target = n_offspring if n_offspring is not None else len(population)
        cand = _offspring_genomes(
            self.problem,
            self.bounds.bounds,
            population,
            comparator,
            target=target,
            variation_execution=self.variation_execution,
            crossover=self.crossover,
            mutation=self.mutation,
            parent_selection=self.parent_selection,
            integer_crossover=self.integer_crossover,
            integer_mutation=self.integer_mutation,
            categorical_crossover=self.categorical_crossover,
            categorical_mutation=self.categorical_mutation,
            duplicate_elimination=self.duplicate_elimination,
            gate_rng=self.rng,
        )
        candidates = population.empty_like(capacity=target)
        candidates.extend({"x": cand[:target]})
        return candidates

    def tell(
        self,
        population: Population,
        offspring: Population,
        feedback: Any,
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
