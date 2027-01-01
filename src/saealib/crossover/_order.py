"""Crossover operator for fixed-length permutation representations."""

from __future__ import annotations

import numpy as np

from saealib._argument_checks import _probability
from saealib._public_module import _publish_public_module
from saealib._rng import _operator_rng
from saealib.crossover._crossover import _CheckedProbabilityCrossover
from saealib.exceptions import ValidationError
from saealib.population.genome import GenomeBatch, PermutationBatch
from saealib.registry import register
from saealib.space._representation import RepresentationSpec

__all__ = ["Order"]


@register("crossover.Order")
class Order(_CheckedProbabilityCrossover):
    """Order crossover (OX) for fixed-length permutations.

    ``crossover_batch`` accepts the usual NumPy shape ``(n, 2, length)`` and
    returns that shape.  It also accepts a ``PermutationBatch`` containing
    parent rows in consecutive pairs and returns a ``PermutationBatch``.
    """

    _representation_requirement = RepresentationSpec(kind="permutation")

    def __init__(self, prob: float = 1.0) -> None:
        self.prob = _probability("prob", prob)

    def crossover_batch(self, parents_batch, bounds=None, rng=None):
        """Apply order crossover to a batch of parent permutations."""
        rng = _operator_rng(self, rng)
        as_batch = isinstance(parents_batch, PermutationBatch)
        if as_batch:
            parents = parents_batch.array
            if len(parents) % 2:
                raise ValidationError("Order requires an even number of parent rows")
            parents = parents.reshape(-1, 2, parents.shape[1])
        else:
            parents = np.asarray(parents_batch)
            if parents.ndim != 3 or parents.shape[1] != 2:
                raise ValidationError("Order parents must have shape (n, 2, length)")
        n_pairs, _, length = parents.shape
        children = np.empty((n_pairs, 2, length), dtype=np.int64)
        for pair in range(n_pairs):
            left, right = sorted(rng.choice(length + 1, size=2, replace=False))
            p1, p2 = parents[pair]
            c1, c2 = p2.copy(), p1.copy()
            c1[left:right] = p1[left:right]
            c2[left:right] = p2[left:right]
            used1 = set(c1[left:right].tolist())
            used2 = set(c2[left:right].tolist())
            positions = list(range(right, length)) + list(range(0, left))
            values1 = [value for value in p2 if value not in used1]
            values2 = [value for value in p1 if value not in used2]
            for position, value1, value2 in zip(positions, values1, values2):
                c1[position] = value1
                c2[position] = value2
            children[pair] = (c1, c2)
        if as_batch:
            return PermutationBatch(children.reshape(-1, length), length=length)
        return children

    def apply(self, parents: GenomeBatch, rng=None) -> PermutationBatch:
        """Apply OX to consecutive parent pairs and return a permutation batch."""
        return self.crossover_batch(parents, rng=rng)


_publish_public_module("saealib.crossover", [Order])
