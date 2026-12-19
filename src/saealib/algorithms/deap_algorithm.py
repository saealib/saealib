"""Adapter exposing a DEAP generate/update strategy as an Algorithm."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import Any, ClassVar, Protocol

import numpy as np

from saealib._external import (
    _deepcopy_or_none,
    _external_settings,
    _pristine_copy_diagnostic,
)
from saealib.algorithms.base import (
    Algorithm,
    ProposalRequest,
    _AlgorithmComponent,
    _ColumnDeclarer,
    algorithm_context,
)
from saealib.callback import PostAskEvent
from saealib.core.contracts import (
    AssumptionSet,
    ComponentContract,
    FeedbackBatch,
    FeedbackRequirement,
    ProposalBatch,
    ProposalRelations,
)
from saealib.core.state import POPULATIONS_MAIN, StatePatch, StateView
from saealib.diagnostics import Diagnostic
from saealib.exceptions import ConfigurationError
from saealib.operators._deap_rng import seeded_global_numpy_random
from saealib.population import Population, PopulationAttribute
from saealib.problem import Problem, ProblemView
from saealib.space.representation import RepresentationSpec
from saealib.surrogate.training_set import _require_own_for_driver


class _DeapGenerateUpdateLike(Protocol):
    def generate(
        self, ind_init: Callable[[np.ndarray], _DeapIndividual]
    ) -> list[_DeapIndividual]:
        """Generate individuals using ``ind_init``."""

    def update(self, population: list[_DeapIndividual]) -> None:
        """Update strategy state from evaluated individuals."""


class _DeapIndividual(np.ndarray):
    fitness: Any

    def __array_finalize__(self, obj: object) -> None:
        self.fitness = getattr(obj, "fitness", None)

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> _DeapIndividual:
        copied = self.copy()
        if memo is None:
            memo = {}
        memo[id(self)] = copied
        copied.fitness = copy.deepcopy(self.fitness, memo)
        return copied


def _check_problem(problem: Problem | ProblemView) -> None:
    if problem.n_constraints:
        raise ConfigurationError(
            "DeapGenerateUpdateAlgorithm supports unconstrained problems only"
        )
    if problem.n_obj != 1:
        raise ConfigurationError(
            "DeapGenerateUpdateAlgorithm supports single-objective problems only"
        )


def _new_fitness_class(owner: object, problem: Problem) -> type:
    from deap import base

    return type(
        f"_SaealibDeapFitness_{id(owner)}",
        (base.Fitness,),
        {"weights": tuple(problem.direction)},
    )


def _ind_init(row: np.ndarray, fitness_class: type) -> _DeapIndividual:
    individual = np.asarray(row, dtype=float).view(_DeapIndividual)
    individual.fitness = fitness_class()
    return individual


def _prepared_individuals(
    problem: Problem, individuals: list[_DeapIndividual]
) -> np.ndarray:
    if not individuals:
        raise ConfigurationError("The DEAP strategy generated no individuals")
    try:
        x = np.stack([np.asarray(ind, dtype=float) for ind in individuals])
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(
            "The DEAP strategy generated invalid individuals"
        ) from exc
    if x.ndim != 2 or x.shape[1] != problem.dim:
        raise ConfigurationError(
            f"The DEAP strategy generated shape {x.shape}; expected (n, {problem.dim})"
        )
    for i in range(len(x)):
        x[i] = problem.handler.repair(x[i], problem.constraints, problem.lb, problem.ub)
    x = problem.repair(x)
    for individual, row in zip(individuals, x, strict=True):
        individual[:] = row
    return x


def _generate(
    strategy: _DeapGenerateUpdateLike,
    ind_init: Callable[[np.ndarray], _DeapIndividual],
    rng: np.random.Generator,
) -> list[_DeapIndividual]:
    with seeded_global_numpy_random(rng):
        return list(strategy.generate(ind_init))


def _told_individuals(
    last_individuals: list[_DeapIndividual],
    offspring: Population,
    allow_partial_tell: bool,
) -> list[_DeapIndividual]:
    idx = offspring.get_array("deap_idx").astype(np.int64, copy=False)
    if idx.ndim != 1 or np.any(idx < 0) or np.any(idx >= len(last_individuals)):
        raise ConfigurationError("deap_idx is outside the generated population")
    if len(np.unique(idx)) != len(idx):
        raise ConfigurationError("deap_idx contains duplicate positions")
    if len(idx) != len(last_individuals) and not allow_partial_tell:
        raise ConfigurationError(
            f"DeapGenerateUpdateAlgorithm.tell() received {len(idx)} of "
            f"{len(last_individuals)} generated candidates"
        )
    f = offspring.get_array("f")
    told: list[_DeapIndividual] = []
    for row, position in enumerate(idx):
        individual = last_individuals[int(position)]
        individual.fitness.values = tuple(float(value) for value in f[row])
        told.append(individual)
    return told


def _adopt_offspring(
    population: Population,
    offspring: Population,
    told: list[_DeapIndividual],
    strategy: _DeapGenerateUpdateLike,
) -> None:
    strategy.update(told)
    population.clear()
    population._extend_internal(offspring, preserve_ids=True)


class DeapGenerateUpdateAlgorithm(Algorithm):
    """Wrap a DEAP ``generate``/``update`` strategy.

    The wrapped strategy owns its evolving state; this adapter does not mirror
    a strategy population. Generated individuals are repaired before evaluation
    and the told offspring becomes saealib's main population.

    Supported: synchronous and asynchronous flows.  An instance that has
    already run is rebuilt from a copy taken when it was constructed whenever
    it is put back into a run, so it restarts from the construction-time
    centroid and covariance instead of continuing from the values it reached in
    an earlier binding.
    An instance that has never run is inserted as it is.  If the
    construction-time copy was unavailable, the first insertion still runs and
    a re-insertion is rejected at the commit point.

    Notes
    -----
    Tested with DEAP 1.4.x. The wrapped strategy cannot be written to a
    component spec. The adapter supports unconstrained single-objective
    continuous vectors only, and process-global RNG patching is not safe for
    concurrent use. There is no population-size contract: the strategy's
    generated count does not have to match the running population.
    """

    def __init__(
        self,
        strategy: _DeapGenerateUpdateLike,
        *,
        allow_partial_tell: bool = False,
    ) -> None:
        try:
            import deap  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "DeapGenerateUpdateAlgorithm requires DEAP; install it with "
                "pip install 'saealib[deap]'"
            ) from exc
        self.strategy = strategy
        self.allow_partial_tell = allow_partial_tell
        self._pristine = _deepcopy_or_none(strategy)
        self._used = False
        self._fitness_class: type | None = None
        self._last_individuals: list[_DeapIndividual] | None = None

    def contract(self) -> ComponentContract:
        """Return the contract, rejecting portable checkpoints.

        The DEAP strategy owns evolving centroid, sigma, and related state
        that this adapter cannot export to a portable checkpoint.
        """
        return replace(
            super().contract(),
            assumptions=AssumptionSet({"state.checkpointable": False}),
        )

    def _ensure_setup(self, problem: Problem) -> None:
        _check_problem(problem)
        self._fitness_class = (
            _new_fitness_class(self, problem)
            if self._fitness_class is None
            else self._fitness_class
        )

    def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
        """Return the ask-order tracking attribute required by the adapter.

        The declaration checks that the problem is unconstrained and
        single-objective; the fitness and individual types are created when the
        algorithm first asks for candidates.
        """
        _check_problem(problem)
        return [PopulationAttribute("deap_idx", np.int64, (), default=-1)]

    def _replacement_transition(self) -> Any:
        """Return a transition that restores the construction-time strategy."""
        from saealib.transition import Transition

        def restore(tctx: Any) -> Any:
            del tctx
            if getattr(self, "_used", False):
                self._rebuild_from_pristine()
            yield from ()

        return Transition.from_function(restore)

    def check_problem(
        self, problem: Problem, population_size: int
    ) -> tuple[Diagnostic, ...]:
        """Check that a re-inserted strategy can be rebuilt before publication."""
        del problem, population_size
        if getattr(self, "_used", False) and getattr(self, "_pristine", None) is None:
            return (
                _pristine_copy_diagnostic(
                    f"{type(self).__name__} cannot restore its "
                    "construction-time strategy because no copy was "
                    "available when it was constructed.",
                    (
                        "Construct the adapter with a strategy that can be "
                        "copied, or insert a fresh instance.",
                    ),
                ),
            )
        return ()

    def _rebuild_from_pristine(self) -> None:
        pristine = getattr(self, "_pristine", None)
        if pristine is None:
            raise ConfigurationError(
                f"{type(self).__name__} cannot restore its construction-time "
                "strategy because no copy was available when it was constructed."
            )
        self.strategy = copy.deepcopy(pristine)
        self._fitness_class = None
        self._last_individuals = None

    @property
    def ask_notation(self) -> list[str]:
        """Describe strategy generation."""
        return [r"$\mathcal{Q} \leftarrow \text{strategy.generate(ind\_init)}$"]

    @property
    def tell_notation(self) -> list[str]:
        """Describe strategy update and population adoption."""
        return [r"$\text{strategy.update}(\mathcal{Q})$", r"$P \leftarrow \mathcal{Q}$"]

    def ask(self, request: ProposalRequest, state: StateView) -> ProposalBatch:
        """Generate, repair, and return the strategy's next individuals."""
        del request
        self._used = True
        ctx = algorithm_context(state)
        self._ensure_setup(ctx.problem)
        assert self._fitness_class is not None
        individuals = _generate(
            self.strategy,
            partial(_ind_init, fitness_class=self._fitness_class),
            ctx.rng,
        )
        self._last_individuals = individuals
        x = _prepared_individuals(ctx.problem, individuals)
        state.dispatch(PostAskEvent(ctx=ctx, candidates=x))
        candidates = ctx.population.empty_like(capacity=len(x))
        candidates.extend({"x": x, "deap_idx": np.arange(len(x), dtype=np.int64)})
        return ProposalBatch.from_allocator(
            ctx.proposal_id_allocator,
            candidates=candidates,
            relations=ProposalRelations(row_count=len(candidates)),
            requirements=FeedbackRequirement(quantities=()),
        )

    def tell(self, feedback: FeedbackBatch, state: StateView) -> StatePatch:
        """Set fitness values, update the strategy, and adopt told offspring."""
        del feedback
        ctx = algorithm_context(state)
        offspring = ctx.offspring
        if offspring is None:
            raise ConfigurationError(
                "DeapGenerateUpdateAlgorithm.tell() requires an offspring population"
            )
        if self._last_individuals is None:
            raise ConfigurationError(
                "DeapGenerateUpdateAlgorithm.tell() called before ask()"
            )
        told = _told_individuals(
            self._last_individuals, offspring, self.allow_partial_tell
        )
        _adopt_offspring(ctx.population, offspring, told, self.strategy)
        return StatePatch(writes={POPULATIONS_MAIN: ctx.population})

    def _for_driver(self) -> _DeapComponent:
        """Return this adapter's settings as a driven-run algorithm component."""
        _require_own_for_driver(self)
        return _DeapComponent(
            strategy=self.strategy,
            allow_partial_tell=self.allow_partial_tell,
        )


class _DeapComponent(_AlgorithmComponent, _ColumnDeclarer):
    """The DEAP generate/update adapter as a driven-run algorithm component.

    ``ask`` generates, repairs, and returns one batch of the wrapped
    strategy's individuals in generation order; ``tell`` sets the fitness of
    those individuals and adopts the told offspring as the working population.

    Tested with DEAP 1.4.x. The component keeps a private working copy of the
    passed strategy and copies it before ``ask`` and ``tell`` mutate it;
    reinsertion drops the working copy, so the next use starts from the
    strategy passed to the component. The wrapped strategy cannot be written
    to a component spec. On binding, every generation draws one seed from the
    component's position stream and restores only the global NumPy random
    state after the call.

    A strategy that cannot be deep-copied is refused at construction, at
    preparation and as a replacement. Injected population rows are refused at
    acceptance, and portable checkpointing is refused at construction and
    replacement. The adapter requires unconstrained single-objective
    continuous vectors; process-global RNG patching is not safe for concurrent
    use, and there is no population-size contract.
    """

    _allows_concurrent_asks = False
    _representation_requirement = RepresentationSpec(kind="vector")
    _assumptions: ClassVar[dict[str, bool]] = {
        "state.checkpointable": False,
        "population.accepts_injected_rows": False,
    }

    def __init__(self, *, strategy: Any, allow_partial_tell: bool) -> None:
        self.strategy = strategy
        self.allow_partial_tell = bool(allow_partial_tell)
        self._working_strategy: _DeapGenerateUpdateLike | None = None
        self._fitness_class: type | None = None
        self._last_individuals: list[_DeapIndividual] | None = None

    def check_problem(
        self, problem: ProblemView, population_size: int | None
    ) -> tuple[Diagnostic, ...]:
        """Refuse an unsupported problem or a strategy that cannot be copied."""
        del population_size
        _check_problem(problem)
        if _deepcopy_or_none(self.strategy) is None:
            return (
                _pristine_copy_diagnostic(
                    f"{type(self).__name__} cannot keep a private working "
                    "copy of its strategy because the strategy cannot be "
                    "deep-copied.",
                    ("Construct the adapter with a strategy that can be copied.",),
                ),
            )
        return ()

    @classmethod
    def _external_configuration(cls, name: str, value: Any) -> tuple[Any, Any] | None:
        if name != "strategy":
            return None
        return _external_settings(value), None

    def _restore_construction_state(self) -> None:
        """Drop the working strategy and run-derived state on reinsertion."""
        self._working_strategy = None
        self._fitness_class = None
        self._last_individuals = None

    def _working_copy(self) -> _DeapGenerateUpdateLike:
        """Return a fresh working copy of the current strategy."""
        source: Any = (
            self._working_strategy
            if self._working_strategy is not None
            else self.strategy
        )
        working: _DeapGenerateUpdateLike = copy.deepcopy(source)
        self._working_strategy = working
        return working

    def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
        """Return the generation-order column this component consumes."""
        del problem
        return [PopulationAttribute("deap_idx", np.int64, (), default=-1)]

    def ask(
        self,
        population: Population,
        archive: Any,
        *,
        n_offspring: int | None,
        comparator: Any,
    ) -> Population:
        """Return the strategy's next generated individuals, repaired."""
        del archive, n_offspring, comparator
        problem = self.problem
        if self._fitness_class is None:
            self._fitness_class = _new_fitness_class(self, problem)
        assert self._fitness_class is not None
        individuals = _generate(
            self._working_copy(),
            partial(_ind_init, fitness_class=self._fitness_class),
            self.rng,
        )
        self._last_individuals = individuals
        x = _prepared_individuals(problem, individuals)
        candidates = population.empty_like(capacity=len(x))
        candidates.extend({"x": x, "deap_idx": np.arange(len(x), dtype=np.int64)})
        return candidates

    def tell(
        self,
        population: Population,
        offspring: Population,
        feedback: Any,
        *,
        comparator: Any,
    ) -> None:
        """Set fitness by generation index, update the strategy, adopt offspring."""
        del feedback, comparator
        if self._last_individuals is None:
            raise ConfigurationError(
                "DeapGenerateUpdateAlgorithm.tell() called before ask()"
            )
        source: Any = (
            self._working_strategy
            if self._working_strategy is not None
            else self.strategy
        )
        self._working_strategy, self._last_individuals = copy.deepcopy(
            (source, self._last_individuals)
        )
        told = _told_individuals(
            self._last_individuals, offspring, self.allow_partial_tell
        )
        _adopt_offspring(population, offspring, told, self._working_strategy)
