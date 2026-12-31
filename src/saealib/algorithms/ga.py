"""Genetic Algorithm module."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

import numpy as np

from saealib._argument_checks import _positive_int, _probability, _variable_probability
from saealib._rng import _operator_rng
from saealib.algorithms.base import (
    Algorithm,
    _copy_population_rows,
    _driver_bounds,
    _require_role,
)
from saealib.callback import PostCrossoverEvent, PostMutationEvent
from saealib.component.parameters import updates
from saealib.crossover.crossover import (
    Crossover,
    CrossoverCategorical,
    CrossoverIntegerSBX,
)
from saealib.diagnostics import Diagnostic
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.mutation.mutation import (
    Mutation,
    MutationCategorical,
    MutationIntegerUniform,
)
from saealib.population import Archive, Population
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


def _accepted_probability(value: Any) -> tuple[bool, float]:
    """Return whether the bundled crossovers accept ``value`` and its default."""
    try:
        return True, _probability("prob", value)
    except ValidationError:
        return False, 1.0


def _accepted_prob_var(value: Any) -> tuple[bool, float | np.ndarray | None]:
    """Return whether the typed mutations accept ``value`` and its default."""
    if value is None:
        return True, None
    try:
        return True, _variable_probability("prob_var", value)
    except ValidationError:
        return False, None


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
    *,
    integer: bool = True,
    categorical: bool = True,
) -> None:
    """Refuse typed crossovers that cannot route the active parent groups."""
    for _name, _op, _used in (
        ("integer_crossover", integer_crossover, integer),
        ("categorical_crossover", categorical_crossover, categorical),
    ):
        if not _used:
            continue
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


def _variation(
    parents: np.ndarray,
    *,
    crossover: Callable[[np.ndarray], np.ndarray],
    mutation: Callable[[np.ndarray], np.ndarray],
    emit: Callable[
        [type[PostCrossoverEvent] | type[PostMutationEvent], np.ndarray], None
    ]
    | None = None,
) -> np.ndarray:
    """Return crossover then mutation; events only with ``emit``."""
    cand = crossover(parents)
    if emit is not None:
        emit(PostCrossoverEvent, cand)
    cand = mutation(cand)
    if emit is not None:
        emit(PostMutationEvent, cand)
    return cand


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
    gate_rng: np.random.Generator,
) -> np.ndarray:
    """Return the driven offspring genomes, before truncation."""
    pop = population.get_array("x")
    popsize = len(pop)
    mixed = bool(problem.integer_mask.any() or problem.categorical_mask.any())
    if mixed:
        _require_typed_crossover(
            crossover,
            integer_crossover,
            categorical_crossover,
            integer=bool(problem.integer_mask.any()),
            categorical=bool(problem.categorical_mask.any()),
        )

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
        )

    return generate(target)


def _select_survivors(
    population: Population,
    offspring: Population,
    survivor_selection: SurvivorSelection,
    *,
    rng: np.random.Generator | None,
    comparator: Comparator,
    n_survivors: int | None = None,
) -> None:
    """Write the survivors of ``population`` and ``offspring``."""
    popsize = len(population)
    pool = population.empty_like(capacity=popsize + len(offspring))
    pool._extend_internal(population, preserve_ids=True)
    pool._extend_internal(offspring, preserve_ids=True)

    asked = min(popsize if n_survivors is None else n_survivors, len(pool))
    survivor_idx = survivor_selection.select(
        pool,
        asked,
        rng=rng,
        first_child=popsize,
        comparator=comparator,
    )
    returned = len(survivor_idx)
    if returned != asked:
        raise ValidationError(
            f"{type(survivor_selection).__name__} returned {returned} survivor(s) "
            f"for {asked} asked"
        )

    if not population._replace_from_population(pool, survivor_idx, preserve_ids=True):
        population.clear()
        population._extend_internal(pool.extract(survivor_idx), preserve_ids=True)


def _checked_population_size(value: int | None) -> int | None:
    """Return a positive integer population size, or ``None`` when omitted."""
    return None if value is None else _positive_int("population_size", value)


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
    population_size : int or None
        Optional runtime population size. When set, it sets the number of
        candidates requested per generation and the number of survivors, unless
        the strategy requests another offspring count. ``None`` follows the
        current population size. It is separate from the initializer's
        ``n_init_population`` and can be changed with ``SetParameter`` or
        :class:`~saealib.ParameterSchedule`.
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

    _child_roles: ClassVar[Mapping[str, str]] = {
        "crossover": "crossover",
        "mutation": "mutation",
        "parent_selection": "parent_selection",
        "survivor_selection": "survivor_selection",
        "duplicate_elimination": "duplicate_elimination",
        "integer_crossover": "crossover",
        "integer_mutation": "mutation",
        "categorical_crossover": "crossover",
        "categorical_mutation": "mutation",
    }
    _optional_children: ClassVar[tuple[str, ...]] = ("duplicate_elimination",)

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
        population_size: int | None = None,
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
        population_size : int or None, optional
            Runtime population size.  A positive integer sets the number of
            candidates requested per generation and the number of survivors;
            ``None`` follows the current population size.  It is separate from
            the initializer's ``n_init_population`` and can be changed with
            ``SetParameter`` or a ``ParameterSchedule``.
        integer_crossover : Crossover, optional
            Crossover operator for integer dimensions.
            Defaults to ``CrossoverIntegerSBX`` with
            ``crossover.prob`` copied at construction.
        integer_mutation : Mutation, optional
            Mutation operator for integer dimensions.
            Defaults to ``MutationIntegerUniform`` with
            ``mutation.prob_var`` copied at construction.
        categorical_crossover : Crossover, optional
            Crossover operator for categorical dimensions.
            Defaults to ``CrossoverCategorical`` with
            ``crossover.prob`` copied at construction.
        categorical_mutation : Mutation, optional
            Mutation operator for categorical dimensions.
            Defaults to ``MutationCategorical`` with
            ``mutation.prob_var`` copied at construction.

        Notes
        -----
        The bundled default integer and categorical operators receive
        ``crossover.prob`` and ``mutation.prob_var`` only when those values
        pass their own checks; otherwise they use ``prob=1.0`` and
        ``prob_var=None``. Later assignments and ``SetParameter`` calls leave
        the copied attributes unchanged.

        For each parent pair, ``GA`` uses the current ``crossover.prob`` to
        decide whether to cross over all variable types together. The
        built-in integer and categorical crossovers ignore their own
        ``prob`` for this decision. Pass explicit operators to set per-type
        mutation rates or the integer crossover's ``prob_var``.
        """
        super().__init__()
        owner = f"a driven {type(self).__name__}"
        self.crossover = cast(
            Crossover, _require_role(crossover, "crossover", owner=owner)
        )
        self.mutation = cast(Mutation, _require_role(mutation, "mutation", owner=owner))
        self.parent_selection = cast(
            Any,
            _require_role(parent_selection, "parent_selection", owner=owner),
        )
        self.survivor_selection = cast(
            Any,
            _require_role(survivor_selection, "survivor_selection", owner=owner),
        )
        self.duplicate_elimination = (
            None
            if duplicate_elimination is None
            else cast(
                DuplicateElimination,
                _require_role(
                    duplicate_elimination, "duplicate_elimination", owner=owner
                ),
            )
        )
        self.variation_execution = variation_execution
        _resolve_variation_execution(self.variation_execution, "crossover")
        self.population_size = _checked_population_size(population_size)

        prob_ok, prob = _accepted_probability(getattr(crossover, "prob", 1.0))
        prob_var_ok, prob_var = _accepted_prob_var(getattr(mutation, "prob_var", None))
        typed_prob = prob if prob_ok else 1.0
        typed_prob_var = prob_var if prob_var_ok else None
        self.integer_crossover: Crossover = (
            integer_crossover
            if integer_crossover is not None
            else CrossoverIntegerSBX(typed_prob, eta=20.0)
        )
        self.integer_mutation: Mutation = (
            integer_mutation
            if integer_mutation is not None
            else MutationIntegerUniform(prob_var=typed_prob_var)
        )
        self.categorical_crossover: Crossover = (
            categorical_crossover
            if categorical_crossover is not None
            else CrossoverCategorical(typed_prob)
        )
        self.categorical_mutation: Mutation = (
            categorical_mutation
            if categorical_mutation is not None
            else MutationCategorical(prob_var=typed_prob_var)
        )

        self.integer_crossover = cast(
            Crossover,
            _require_role(self.integer_crossover, "crossover", owner=owner),
        )
        self.integer_mutation = cast(
            Mutation,
            _require_role(self.integer_mutation, "mutation", owner=owner),
        )
        self.categorical_crossover = cast(
            Crossover,
            _require_role(self.categorical_crossover, "crossover", owner=owner),
        )
        self.categorical_mutation = cast(
            Mutation,
            _require_role(self.categorical_mutation, "mutation", owner=owner),
        )
        _require_typed_crossover(
            self.crossover, self.integer_crossover, self.categorical_crossover
        )

    @updates("population_size")
    def _change_population_size(self, population_size: int | None) -> None:
        self.population_size = _checked_population_size(population_size)

    _representation_requirement = RepresentationSpec(kind="vector")

    def check_problem(
        self, problem: ProblemView, population_size: int | None
    ) -> tuple[Diagnostic, ...]:
        """Check the bound problem's bounds and active typed crossovers."""
        del population_size
        _driver_bounds(cast(Any, problem))
        _require_typed_crossover(
            self.crossover,
            self.integer_crossover,
            self.categorical_crossover,
            integer=bool(problem.integer_mask.any()),
            categorical=bool(problem.categorical_mask.any()),
        )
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
        affected: list[tuple[str, type[Mutation]]] = []
        for mask, typed, option, bundled in (
            (
                problem.integer_mask,
                self.integer_mutation,
                "integer_mutation",
                MutationIntegerUniform,
            ),
            (
                problem.categorical_mask,
                self.categorical_mutation,
                "categorical_mutation",
                MutationCategorical,
            ),
        ):
            if mask.any() and type(typed) is bundled and typed.prob_var is None:
                affected.append((option, bundled))
        if affected:
            accepted, _ = _accepted_prob_var(self.mutation.prob_var)
            if not accepted:
                value = self.mutation.prob_var
                targets = ", ".join(
                    f"{option} ({cls.__name__})" for option, cls in affected
                )
                warnings.warn(
                    f"{type(self.mutation).__name__}.prob_var={value!r} could not be "
                    f"passed to the default {targets}, which use prob_var=None; set "
                    "integer_mutation= or categorical_mutation= on GA to set the "
                    "per-variable mutation rate",
                    RuntimeWarning,
                    stacklevel=2,
                )
        return ()

    def _raw_offspring(
        self,
        population: Population,
        comparator: Comparator,
        *,
        target: int,
    ) -> np.ndarray:
        """Return unprojected offspring genomes for ``target`` candidates."""
        return _offspring_genomes(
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
            gate_rng=self.rng,
        )

    def _after_ask_repair(
        self, candidates: Any, population: Any, comparator: Any
    ) -> Any:
        """Replace duplicates of parent rows after repair and projection."""
        elimination = self.duplicate_elimination
        if (
            elimination is None
            or population is None
            or comparator is None
            or not len(candidates)
        ):
            return candidates
        x = np.asarray(candidates.get_array("x"), dtype=float).copy()
        original = x.copy()
        parent_x = np.asarray(population.get_array("x"), dtype=float)
        for _ in range(elimination.max_retries):
            duplicate = np.asarray(elimination.find_duplicates(x, parent_x), dtype=bool)
            if duplicate.shape != (len(x),):
                raise ValidationError(
                    f"{type(elimination).__name__}.find_duplicates() returned shape "
                    f"{duplicate.shape}; expected ({len(x)},)"
                )
            indices = np.flatnonzero(duplicate)
            if not len(indices):
                break
            raw = self._raw_offspring(population, comparator, target=len(indices))
            repaired = np.asarray(
                self.repair_candidate(raw[: len(indices)]), dtype=float
            )
            if repaired.shape != (len(indices), x.shape[1]):
                raise ValidationError(
                    "repair_candidate() returned a wrong shape while replacing "
                    "duplicate offspring"
                )
            x[indices] = repaired
        if np.array_equal(x, original, equal_nan=True):
            return candidates
        updated = candidates.extract(np.arange(len(candidates), dtype=np.intp))
        if "x" in updated.schema:
            updated.update_rows(np.arange(len(updated), dtype=np.intp), {"x": x})
        else:
            from saealib.population.genome import DenseVectorBatch

            updated.update_rows(
                np.arange(len(updated), dtype=np.intp),
                {},
                genome=DenseVectorBatch(x),
            )
        return updated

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
        if n_offspring is not None:
            target = n_offspring
        elif self.population_size is not None:
            target = self.population_size
        else:
            target = len(population)
        cand = self._raw_offspring(population, comparator, target=target)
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
    ) -> Population:
        """Return the (mu+lambda) survivors, leaving the given population unchanged."""
        del feedback
        next_population = _copy_population_rows(population)
        _select_survivors(
            next_population,
            offspring,
            self.survivor_selection,
            rng=None,
            comparator=comparator,
            n_survivors=self.population_size,
        )
        return next_population
