"""Generate initial candidates for evaluation."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import scipy.stats

from saealib.exceptions import ValidationError
from saealib.initializers.base import Initializer
from saealib.population import Population
from saealib.problem import Problem
from saealib.space import BoundsService
from saealib.space.representation import (
    RepresentationSpec,
)
from saealib.space.vector import _require_finite_bounds

_MAX_QMC_SEED = int(np.iinfo(np.int64).max)


def _validate_size(name: str, value: Any) -> int:
    """Return one initializer size as a non-negative integer."""
    if isinstance(value, (bool, np.bool_)):
        raise ValidationError(
            f"{name} must be a non-negative integer >= 0, got {value!r}"
        )
    if isinstance(value, (int, np.integer)):
        count = int(value)
    elif isinstance(value, (float, np.floating)):
        number = float(value)
        if not np.isfinite(number) or not number.is_integer():
            raise ValidationError(
                f"{name} must be a non-negative integer >= 0, got {value!r}"
            )
        count = int(number)
    else:
        raise ValidationError(
            f"{name} must be a non-negative integer >= 0, got {value!r}"
        )
    if count < 0:
        raise ValidationError(
            f"{name} must be a non-negative integer >= 0, got {value!r}"
        )
    return count


def _qmc_seed(rng: np.random.Generator) -> int:
    """Return one integer seed for a quasi-random sequence from ``rng``."""
    return int(rng.integers(_MAX_QMC_SEED, dtype=np.int64))


def _candidate_count(initializer: Any, limit: int | None) -> int:
    """Return how many candidates one driven step draws for its archive sample."""
    return (
        initializer.n_init_archive
        if limit is None
        else min(initializer.n_init_archive, limit)
    )


def _lhs_samples(problem: Problem, source: Any, count: int) -> np.ndarray:
    """Return ``count`` Latin-hypercube samples scaled to the bounds."""
    from saealib.execution._random_streams import _qmc_latin_hypercube

    bounds_srv = cast(BoundsService, problem.space.services.require("BoundsService"))
    lb, ub = bounds_srv.bounds
    _require_finite_bounds(lb, ub)
    samples = _qmc_latin_hypercube(problem.dim, source, count)
    return scipy.stats.qmc.scale(samples, lb, ub)


def _uniform_samples(
    problem: Problem, rng: np.random.Generator, count: int
) -> np.ndarray:
    """Return ``count`` uniform random samples within the bounds."""
    bounds_srv = cast(BoundsService, problem.space.services.require("BoundsService"))
    lb, ub = bounds_srv.bounds
    _require_finite_bounds(lb, ub)
    return rng.uniform(lb, ub, size=(count, problem.dim))


def _sobol_samples(problem: Problem, source: Any, count: int) -> np.ndarray:
    """Return ``count`` scrambled Sobol samples scaled to the bounds."""
    from saealib.execution._random_streams import _qmc_sobol_samples

    bounds_srv = cast(BoundsService, problem.space.services.require("BoundsService"))
    lb, ub = bounds_srv.bounds
    _require_finite_bounds(lb, ub)
    samples = _qmc_sobol_samples(problem.dim, source, count)
    return scipy.stats.qmc.scale(samples, lb, ub)


def _sampled_genomes(problem: Problem, rng: np.random.Generator, count: int) -> Any:
    """Return ``count`` genome rows sampled from the problem's space."""
    genomes = problem.space.sample(count, rng)
    validation = problem.space.validate(genomes)
    if not validation.valid:
        raise ValidationError(
            "SearchSpace.sample returned invalid genomes: "
            + "; ".join(validation.errors)
        )
    return genomes


class GenomeInitializer(Initializer):
    """Initialize a population by sampling the problem's ``SearchSpace``."""

    def __init__(
        self, n_init_archive: int, n_init_population: int, seed: int | None = None
    ) -> None:
        archive = _validate_size("n_init_archive", n_init_archive)
        population = _validate_size("n_init_population", n_init_population)
        if population > archive:
            raise ValidationError("n_init_population cannot exceed n_init_archive")
        self.n_init_archive = archive
        self.n_init_population = population
        self.seed = seed

    def initial_candidates(
        self,
        population: Population,
        archive: Any,
        *,
        progress: Any,
        limit: int | None,
    ) -> Population:
        """Return the sampled genomes a driven run starts from."""
        count = _candidate_count(self, limit)
        candidates = population.empty_like(capacity=count)
        if count:
            genomes = _sampled_genomes(self.problem, self.rng, count)
            for i in range(count):
                candidates.append({"genome": genomes.take([i])})
        return candidates


class LHSInitializer(Initializer):
    """
    Latin Hypercube Sampling Initializer.

    Attributes
    ----------
    n_init_archive : int
        The number of individuals to initialize in the archive.
    n_init_population : int
        The number of individuals to initialize in the population.
    seed : int | None
        The seed for the random number generator.
    """

    _representation_requirement = RepresentationSpec(kind="vector")

    def __init__(
        self, n_init_archive: int, n_init_population: int, seed: int | None = None
    ):
        archive = _validate_size("n_init_archive", n_init_archive)
        population = _validate_size("n_init_population", n_init_population)
        if population > archive:
            raise ValidationError("n_init_population cannot exceed n_init_archive")
        self.n_init_archive = archive
        self.n_init_population = population
        self.seed = seed

    def initial_candidates(
        self,
        population: Population,
        archive: Any,
        *,
        progress: Any,
        limit: int | None,
    ) -> Population:
        """Return the Latin-hypercube samples a driven run starts from."""
        count = _candidate_count(self, limit)
        candidates = population.empty_like(capacity=count)
        if count:
            source = _qmc_seed(self.rng)
            candidates.extend({"x": _lhs_samples(self.problem, source, count)})
        return candidates


class RandomInitializer(Initializer):
    """
    Random uniform sampling initializer.

    Attributes
    ----------
    n_init_archive : int
        The number of individuals to initialize in the archive.
    n_init_population : int
        The number of individuals to initialize in the population.
    seed : int | None
        The seed for the random number generator.
    """

    _representation_requirement = RepresentationSpec(kind="vector")

    def __init__(
        self, n_init_archive: int, n_init_population: int, seed: int | None = None
    ):
        archive = _validate_size("n_init_archive", n_init_archive)
        population = _validate_size("n_init_population", n_init_population)
        if population > archive:
            raise ValidationError("n_init_population cannot exceed n_init_archive")
        self.n_init_archive = archive
        self.n_init_population = population
        self.seed = seed

    def initial_candidates(
        self,
        population: Population,
        archive: Any,
        *,
        progress: Any,
        limit: int | None,
    ) -> Population:
        """Return the uniform random samples a driven run starts from."""
        count = _candidate_count(self, limit)
        candidates = population.empty_like(capacity=count)
        if count:
            candidates.extend({"x": _uniform_samples(self.problem, self.rng, count)})
        return candidates


class SobolInitializer(Initializer):
    """
    Sobol quasi-random sequence initializer.

    Attributes
    ----------
    n_init_archive : int
        The number of individuals to initialize in the archive.
    n_init_population : int
        The number of individuals to initialize in the population.
    seed : int | None
        The seed for the random number generator.
    """

    _representation_requirement = RepresentationSpec(kind="vector")

    def __init__(
        self, n_init_archive: int, n_init_population: int, seed: int | None = None
    ):
        archive = _validate_size("n_init_archive", n_init_archive)
        population = _validate_size("n_init_population", n_init_population)
        if population > archive:
            raise ValidationError("n_init_population cannot exceed n_init_archive")
        self.n_init_archive = archive
        self.n_init_population = population
        self.seed = seed

    def initial_candidates(
        self,
        population: Population,
        archive: Any,
        *,
        progress: Any,
        limit: int | None,
    ) -> Population:
        """Return the scrambled Sobol samples a driven run starts from."""
        count = _candidate_count(self, limit)
        candidates = population.empty_like(capacity=count)
        if count:
            source = _qmc_seed(self.rng)
            candidates.extend({"x": _sobol_samples(self.problem, source, count)})
        return candidates
