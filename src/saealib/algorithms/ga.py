"""Genetic Algorithm module."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from saealib._followed_rate import (
    UnrepresentableFollowedDefaultError,
    _follows_default,
    _freeze_followed_copy,
    _mark_following,
)
from saealib._rng import _operator_rng
from saealib.algorithms.base import (
    Algorithm,
    _driver_bounds,
)
from saealib.callback import PostCrossoverEvent, PostMutationEvent
from saealib.crossover.crossover import (
    Crossover,
    CrossoverCategorical,
    CrossoverIntegerSBX,
)
from saealib.diagnostics import Diagnostic
from saealib.exceptions import ConfigurationError
from saealib.mutation.mutation import (
    Mutation,
    MutationCategorical,
    MutationIntegerUniform,
)
from saealib.population import Archive, Population
from saealib.population.genome import DenseVectorBatch
from saealib.problem import Problem, ProblemView
from saealib.registry import register
from saealib.selection.dedup import DuplicateElimination
from saealib.space.representation import RepresentationSpec

if TYPE_CHECKING:
    from saealib.comparators import Comparator
    from saealib.selection.selection import (
        ParentSelection,
        SurvivorSelection,
    )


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
    pool._run_token = population._run_token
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
    context: Any = None,
) -> np.ndarray:
    batch = parent.ndim == 3
    offspring = np.empty((*parent.shape[:-2], cont_op.n_children, parent.shape[-1]))
    for mask, op in (
        (problem.continuous_mask, cont_op),
        (problem.integer_mask, int_op),
        (problem.categorical_mask, cat_op),
    ):
        if mask.any():
            parents = parent[..., mask]
            cross = op.crossover_batch if batch else op.crossover
            values = cross(parents, (lb[mask], ub[mask]), rng=rng)
            offspring[..., mask] = _applied_crossover(
                op, values, parents, rng, context, batch=batch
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
    context: Any = None,
) -> np.ndarray:
    batch = p.ndim == 2
    result = p.copy()
    for mask, op in (
        (problem.continuous_mask, cont_op),
        (problem.integer_mask, int_op),
        (problem.categorical_mask, cat_op),
    ):
        if mask.any():
            bounds = (lb[mask], ub[mask])
            mutate = op.mutate_batch if batch else op.mutate
            values = mutate(p[..., mask], bounds, rng=rng)
            result[..., mask] = _applied_mutation(
                op, values, bounds, rng, context, batch=batch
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
    """Apply the crossover post hooks."""
    rng = _operator_rng(crossover, rng)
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
    """Apply the mutation post hooks."""
    rng = _operator_rng(mutation, rng)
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
            cand[gate] = _route_crossover(
                parents_batch[gate],
                lb,
                ub,
                operator_rng(),
                problem,
                crossover(),
                integer_crossover(),
                categorical_crossover(),
                context,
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
                context,
            )
        else:
            c = parent[:n_children].copy()
            if not mixed:
                c = _applied_crossover(
                    crossover(), c, parent, operator_rng(), context, batch=False
                )
        cand[i * n_children : (i + 1) * n_children] = c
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

    def mutate(rows: np.ndarray) -> np.ndarray:
        return _route_mutation(
            rows,
            lb,
            ub,
            operator_rng(),
            problem,
            mutation(),
            integer_mutation(),
            categorical_mutation(),
            context,
        )

    if mode == "batch":
        return mutate(cand)
    for i in range(len(cand)):
        cand[i] = mutate(cand[i])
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


_TYPED_FOLLOW: dict[str, tuple[str, str, dict[str, float]]] = {
    "integer_crossover": (
        "crossover",
        "prob",
        {"eta": 20.0, "prob_var": 0.5},
    ),
    "categorical_crossover": ("crossover", "prob", {}),
    "integer_mutation": ("mutation", "prob_var", {"prob": 1.0}),
    "categorical_mutation": ("mutation", "prob_var", {"prob": 1.0}),
}


@register()
class GA(Algorithm):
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
            Defaults to ``CrossoverIntegerSBX`` following the current rate of
            *crossover*; an explicit operator keeps its own rate.
        integer_mutation : Mutation, optional
            Mutation operator for integer dimensions.
            Defaults to ``MutationIntegerUniform`` following the current rate of
            *mutation*; an explicit operator keeps its own rate.
        categorical_crossover : Crossover, optional
            Crossover operator for categorical dimensions.
            Defaults to ``CrossoverCategorical`` following the current rate of
            *crossover*; an explicit operator keeps its own rate.
        categorical_mutation : Mutation, optional
            Mutation operator for categorical dimensions.
            Defaults to ``MutationCategorical`` following the current rate of
            *mutation*; an explicit operator keeps its own rate.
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
        if integer_crossover is None:
            integer_crossover = _mark_following(CrossoverIntegerSBX(_cr, eta=20.0))
        else:
            integer_crossover = _freeze_followed_copy(integer_crossover)
        if integer_mutation is None:
            integer_mutation = _mark_following(MutationIntegerUniform(prob_var=_pv))
        else:
            integer_mutation = _freeze_followed_copy(integer_mutation)
        if categorical_crossover is None:
            categorical_crossover = _mark_following(CrossoverCategorical(_cr))
        else:
            categorical_crossover = _freeze_followed_copy(categorical_crossover)
        if categorical_mutation is None:
            categorical_mutation = _mark_following(MutationCategorical(prob_var=_pv))
        else:
            categorical_mutation = _freeze_followed_copy(categorical_mutation)
        self.__dict__["integer_crossover"] = integer_crossover
        self.__dict__["integer_mutation"] = integer_mutation
        self.__dict__["categorical_crossover"] = categorical_crossover
        self.__dict__["categorical_mutation"] = categorical_mutation

        _require_typed_crossover(
            self.crossover, integer_crossover, categorical_crossover
        )

    def _sync_typed_operator(self, name: str) -> Any:
        operator = self.__dict__[name]
        if _follows_default(operator):
            source_name, attribute, _defaults = _TYPED_FOLLOW[name]
            source = getattr(self, source_name)
            vars(operator)[attribute] = getattr(source, attribute)
        return operator

    def _set_typed_operator(self, name: str, operator: Any) -> None:
        if operator is not None:
            operator = _freeze_followed_copy(operator)
        self.__dict__[name] = operator

    @property
    def integer_crossover(self) -> Crossover:
        """Return the integer crossover, following the current rate by default."""
        return cast(Crossover, self._sync_typed_operator("integer_crossover"))

    @integer_crossover.setter
    def integer_crossover(self, operator: Crossover) -> None:
        self._set_typed_operator("integer_crossover", operator)

    @property
    def integer_mutation(self) -> Mutation:
        """Return the integer mutation, following the current rate by default."""
        return cast(Mutation, self._sync_typed_operator("integer_mutation"))

    @integer_mutation.setter
    def integer_mutation(self, operator: Mutation) -> None:
        self._set_typed_operator("integer_mutation", operator)

    @property
    def categorical_crossover(self) -> Crossover:
        """Return the categorical crossover, following the current rate by default."""
        return cast(Crossover, self._sync_typed_operator("categorical_crossover"))

    @categorical_crossover.setter
    def categorical_crossover(self, operator: Crossover) -> None:
        self._set_typed_operator("categorical_crossover", operator)

    @property
    def categorical_mutation(self) -> Mutation:
        """Return the categorical mutation, following the current rate by default."""
        return cast(Mutation, self._sync_typed_operator("categorical_mutation"))

    @categorical_mutation.setter
    def categorical_mutation(self, operator: Mutation) -> None:
        self._set_typed_operator("categorical_mutation", operator)

    def _registry_skip_parameter(self, name: str) -> bool:
        """Omit an untouched default typed operator or refuse changed settings."""
        if name not in _TYPED_FOLLOW:
            return False
        operator = self.__dict__[name]
        if not _follows_default(operator):
            return False
        _source, _attribute, defaults = _TYPED_FOLLOW[name]
        if all(
            getattr(operator, attribute, None) == value
            for attribute, value in defaults.items()
        ):
            return True
        raise UnrepresentableFollowedDefaultError(
            f"Cannot serialize GA parameter {name!r}: its default operator follows "
            "the current rate and has other changed settings. Restore those "
            "settings or give the parameter an explicit operator."
        )

    _representation_requirement = RepresentationSpec(kind="vector")

    def check_problem(
        self, problem: ProblemView, population_size: int | None
    ) -> tuple[Diagnostic, ...]:
        """Check the bound problem's bounds before the component enters."""
        del population_size
        _driver_bounds(cast(Any, problem))
        for prefix, mask in (
            ("", problem.continuous_mask),
            ("integer_", problem.integer_mask),
            ("categorical_", problem.categorical_mask),
        ):
            if mask.any():
                continue
            for role in ("crossover", "mutation"):
                name = prefix + role
                operator = getattr(self, name)
                if f"post_{role}" in vars(operator) or getattr(operator, "hooks", ()):
                    raise ConfigurationError(
                        f"{name} has post hooks but no matching variables"
                    )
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
        target = n_offspring if n_offspring is not None else len(population)
        cand = _offspring_genomes(
            self.problem,
            _driver_bounds(self.problem).bounds,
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
