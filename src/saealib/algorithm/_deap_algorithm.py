"""Adapter exposing a DEAP generate/update strategy as an Algorithm."""

from __future__ import annotations

import copy
from collections.abc import Callable
from functools import partial
from typing import Any, ClassVar, Protocol

import numpy as np

from saealib._component_names import _component_name
from saealib._external import (
    _deepcopy_or_none,
    _external_settings,
    _pristine_copy_diagnostic,
)
from saealib._public_module import _publish_public_module
from saealib._rng import seeded_global_numpy_random, seeded_global_random
from saealib.algorithm.base import Algorithm
from saealib.diagnostics import Diagnostic
from saealib.exceptions import ConfigurationError
from saealib.population import Population, PopulationAttribute
from saealib.problem import Problem
from saealib.problem._view import ProblemView
from saealib.space._representation import RepresentationSpec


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
            "algorithm.DeapGenerateUpdate supports unconstrained problems only"
        )
    if problem.n_obj != 1:
        raise ConfigurationError(
            "algorithm.DeapGenerateUpdate supports single-objective problems only"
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
    problem: Problem,
    individuals: list[_DeapIndividual],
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
    return x


def _generate(
    strategy: _DeapGenerateUpdateLike,
    ind_init: Callable[[np.ndarray], _DeapIndividual],
    rng: np.random.Generator,
) -> list[_DeapIndividual]:
    with seeded_global_numpy_random(rng), seeded_global_random(rng):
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
            f"algorithm.DeapGenerateUpdate.tell() received {len(idx)} of "
            f"{len(last_individuals)} generated candidates"
        )
    f = offspring.get_array("f")
    told: list[_DeapIndividual] = []
    x = offspring.get_array("x")
    for row, position in enumerate(idx):
        individual = last_individuals[int(position)]
        individual[:] = x[row]
        individual.fitness.values = tuple(float(value) for value in f[row])
        told.append(individual)
    return told


def _adopt_offspring(
    population: Population,
    offspring: Population,
    told: list[_DeapIndividual],
    strategy: _DeapGenerateUpdateLike,
    rng: np.random.Generator,
) -> None:
    with seeded_global_numpy_random(rng), seeded_global_random(rng):
        strategy.update(told)
    population.clear()
    population._extend_internal(offspring, preserve_ids=True)


class DeapGenerateUpdate(Algorithm):
    """Wrap a DEAP ``generate``/``update`` strategy.

    The wrapped strategy owns its evolving state; this adapter does not mirror
    a strategy population. Generated individuals become candidates, the run
    repairs them once at the ask exit before evaluation, and the told offspring
    with their repaired values becomes saealib's main population.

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
    continuous vectors only. It seeds Python's ``random`` and NumPy's legacy
    process-global generators from the component's stream around ``generate``
    (including iteration) and ``update``, restoring both even when the strategy
    raises; this process-global patching is not safe for concurrent use. There
    is no population-size contract: the strategy's generated count does not
    have to match the running population.
    """

    _allows_concurrent_asks = False
    _representation_requirement = RepresentationSpec(kind="vector")
    _assumptions: ClassVar[dict[str, bool]] = {
        "state.checkpointable": False,
        "population.accepts_injected_rows": False,
    }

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
                "algorithm.DeapGenerateUpdate requires DEAP; install it with "
                "pip install 'saealib[deap]'"
            ) from exc
        self.strategy = strategy
        self.allow_partial_tell = bool(allow_partial_tell)
        self._working_strategy: _DeapGenerateUpdateLike | None = None
        self._fitness_class: type | None = None
        self._last_individuals: list[_DeapIndividual] | None = None

    def _fixed_candidate_count(self) -> int | None:
        """Return the size of every proposal when the strategy fixes it."""
        from deap import cma

        if type(self.strategy) in (cma.Strategy, cma.StrategyOnePlusLambda):
            return int(getattr(self.strategy, "lambda_"))
        return None

    def check_problem(
        self, problem: ProblemView, population_size: int | None
    ) -> tuple[Diagnostic, ...]:
        """Refuse an unsupported problem or a strategy that cannot be copied."""
        del population_size
        _check_problem(problem)
        if _deepcopy_or_none(self.strategy) is None:
            return (
                _pristine_copy_diagnostic(
                    f"{_component_name(self)} cannot keep a private working "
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
        """Return the strategy's next generated individuals as candidates."""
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
    ) -> Population:
        """Set fitness by generation index, update the strategy, adopt offspring."""
        del feedback, comparator
        if self._last_individuals is None:
            raise ConfigurationError(
                "algorithm.DeapGenerateUpdate.tell() called before ask()"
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
        next_population = population.empty_like(capacity=len(offspring))
        _adopt_offspring(
            next_population, offspring, told, self._working_strategy, self.rng
        )
        return next_population


_publish_public_module("saealib.algorithm", [DeapGenerateUpdate])
