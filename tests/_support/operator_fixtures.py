"""Variation, repair, and selection fixtures shared by runtime tests."""

from __future__ import annotations

from typing import Any

import numpy as np

from _support.sticky import StickyList
from saealib.comparator import SingleObjectiveComparator
from saealib.crossover import OrderCrossover
from saealib.crossover.crossover import Crossover
from saealib.mutation.mutation import Mutation
from saealib.parent_selection import SequentialSelection
from saealib.repair import Repair
from saealib.survivor_selection import TruncationSelection


class MeanCrossover(Crossover):
    """Cross each parent group into the mean of its parents without drawing."""

    def crossover_batch(self, parents_batch, bounds=None, rng=None):
        del bounds, rng
        mean = parents_batch.mean(axis=1, keepdims=True)
        return np.repeat(mean, self.n_children, axis=1)


class ShiftMutation(Mutation):
    """Shift every candidate by a fixed offset without drawing."""

    def mutate_batch(self, candidates_batch, mutate_range, rng=None):
        del mutate_range, rng
        return candidates_batch + 0.25


class PairSwapCrossover(OrderCrossover):
    """Return the parents of each group in swapped order."""

    def apply(self, parents: Any, rng: Any = None) -> Any:
        del rng
        swapped = np.arange(len(parents)).reshape(-1, 2)[:, ::-1]
        return parents.take(swapped.reshape(-1))


class ClampRepair(Repair):
    """Count the repairs and clamp to 0.5 after the first ``unchanged`` of them."""

    def __init__(self, unchanged: int = 0) -> None:
        self.unchanged = unchanged
        self.repairs = 0

    def repair(self, x, *, constraints, lb, ub):
        del constraints, lb, ub
        self.repairs += 1
        limit = 0.5 if self.repairs > self.unchanged else np.inf
        return np.minimum(np.asarray(x, dtype=float), limit)


class UnbatchedMutation(Mutation):
    """Mutation dummy used by the GA fallback-loop interleaving test.

    ``mutate()`` draws exactly one ``rng.random()`` value per call (gated on
    ``prob`` like every real Mutation, though the outcome is always
    ``p.copy()`` either way) so that RNG-consumption ordering is
    observable to callers -- a version that drew zero values from ``rng``
    would make any test relying on interleaving/reordering of RNG draws
    vacuously pass regardless of correctness.
    """

    def __init__(self, prob: float = 1.0):
        super().__init__()
        self.prob = prob
        self.batch_calls = 0

    def mutate(
        self,
        p: np.ndarray,
        mutate_range: tuple,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        del mutate_range
        assert rng is not None
        # Both branches return p.copy(): the gate draw exists solely so this
        # dummy consumes exactly one rng value per call, making RNG-ordering
        # bugs observable to callers (see class docstring).
        if rng.random() >= self.prob:
            return p.copy()
        return p.copy()

    def mutate_batch(
        self,
        candidates_batch: np.ndarray,
        mutate_range: tuple,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        del mutate_range, rng
        self.batch_calls += 1
        return candidates_batch.copy()


class WatchingParentSelection(SequentialSelection):
    """Record the comparator each parent selection receives."""

    def __init__(self) -> None:
        super().__init__()
        self.comparators: list[Any] = StickyList()

    def select(self, population, n_pair, n_parents, rng=None, *, comparator):
        self.comparators.append(comparator)
        return super().select(
            population, n_pair, n_parents, rng=rng, comparator=comparator
        )


class WatchingSurvivorSelection(TruncationSelection):
    """Record the comparator each survivor selection receives."""

    def __init__(self) -> None:
        super().__init__()
        self.comparators: list[Any] = StickyList()

    def select(  # ty: ignore[incompatible-method-override]
        self, pool, n_survivors, rng=None, *, comparator
    ):
        self.comparators.append(comparator)
        return super().select(pool, n_survivors, rng=rng, comparator=comparator)


DIM = 6


def single_objective_comparator() -> SingleObjectiveComparator:
    return SingleObjectiveComparator()


def two_parent_rows(rng: np.random.Generator) -> np.ndarray:
    """Two parent individuals, shape=(2, DIM)."""
    return rng.uniform(-1.0, 1.0, size=(2, DIM))


def identity_operator(individual: Any, eta: int = 15) -> Any:
    return individual, eta
