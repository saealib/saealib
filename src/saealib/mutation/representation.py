"""Mutation operators for permutation and variable-length representations."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import cast

import numpy as np

from saealib._argument_checks import _non_negative_int, _probability
from saealib._rng import _operator_rng
from saealib.exceptions import ValidationError
from saealib.mutation.mutation import Mutation
from saealib.population.genome import (
    GenomeBatch,
    PermutationBatch,
    VariableLengthBatch,
)
from saealib.registry import register
from saealib.space.representation import (
    Contained,
    Fixed,
    ParameterSpec,
    RepresentationSpec,
)

__all__ = ["SequenceMutation", "SwapMutation"]


@register()
class SwapMutation(Mutation):
    """Mutation that swaps two positions in selected permutation rows."""

    _representation_requirement = RepresentationSpec(kind="permutation")

    def __init__(self, prob: float = 1.0) -> None:
        self.prob = _probability("prob", prob)
        self.prob_var = None

    def mutate_batch(self, candidates_batch, mutate_range=None, rng=None):
        """Mutate a batch of permutations by swapping positions."""
        rng = _operator_rng(self, rng)
        as_batch = isinstance(candidates_batch, PermutationBatch)
        values = (
            candidates_batch.array.copy()
            if as_batch
            else np.asarray(candidates_batch, dtype=np.int64).copy()
        )
        if values.ndim != 2:
            raise ValidationError("SwapMutation candidates must have shape (n, length)")
        for row in range(len(values)):
            if rng.random() < self.prob and values.shape[1] >= 2:
                first, second = rng.choice(values.shape[1], size=2, replace=False)
                values[row, first], values[row, second] = (
                    values[row, second],
                    values[row, first],
                )
        return (
            PermutationBatch(values, length=candidates_batch.length)
            if as_batch
            else values
        )

    def apply(self, candidates: GenomeBatch, rng=None) -> PermutationBatch:
        """Mutate candidate genomes and return permutation sequences."""
        return self.mutate_batch(candidates, rng=rng)


@register()
class SequenceMutation(Mutation):
    """Point, insertion, deletion, or swap mutation for finite sequences.

    ``alphabet`` enables point and insertion mutations.  Without it, the
    operator still provides a useful order-preserving swap mutation.
    """

    def __init__(
        self,
        prob: float = 1.0,
        *,
        alphabet: Sequence[Hashable] | None = None,
        min_length: int = 0,
        max_length: int | None = None,
    ) -> None:
        self.prob = _probability("prob", prob)
        self.prob_var = None
        self.alphabet = tuple(alphabet) if alphabet is not None else None
        self.min_length = _non_negative_int("min_length", min_length)
        self.max_length = (
            None if max_length is None else _non_negative_int("max_length", max_length)
        )
        if self.max_length is not None and self.max_length < self.min_length:
            raise ValidationError(
                f"max_length must be >= min_length ({self.min_length}), "
                f"got {self.max_length!r}"
            )
        parameters: list[ParameterSpec] = []
        if self.alphabet is not None:
            parameters.append(
                ParameterSpec(
                    name="alphabet",
                    value=Contained(values=frozenset(self.alphabet)),
                )
            )
        if self.max_length is not None:
            parameters.extend(
                (
                    ParameterSpec(
                        name="min_length", value=Fixed(value=self.min_length)
                    ),
                    ParameterSpec(
                        name="max_length", value=Fixed(value=self.max_length)
                    ),
                )
            )
        self._representation_requirement = RepresentationSpec(
            kind="sequence", parameters=tuple(parameters)
        )

    def mutate_batch(self, candidates_batch, mutate_range=None, rng=None):
        """Apply a random sequence mutation to each selected row."""
        rng = _operator_rng(self, rng)
        as_batch = isinstance(candidates_batch, VariableLengthBatch)
        if not as_batch:
            raise ValidationError("SequenceMutation requires VariableLengthBatch")
        rows = [list(row) for row in candidates_batch.sequences]
        max_length = self.max_length
        alphabet = cast(tuple[Hashable, ...], self.alphabet)
        for row in rows:
            if rng.random() >= self.prob:
                continue
            can_delete = len(row) > self.min_length
            can_insert = alphabet is not None and (
                max_length is None or len(row) < max_length
            )
            operations = ["swap"] if len(row) >= 2 else []
            if alphabet is not None and row:
                operations.append("replace")
            if can_insert:
                operations.append("insert")
            if can_delete:
                operations.append("delete")
            if not operations:
                continue
            operation = operations[int(rng.integers(len(operations)))]
            if operation == "swap":
                i, j = rng.choice(len(row), size=2, replace=False)
                row[i], row[j] = row[j], row[i]
            elif operation == "replace":
                row[int(rng.integers(len(row)))] = alphabet[
                    int(rng.integers(len(alphabet)))
                ]
            elif operation == "insert":
                row.insert(
                    int(rng.integers(len(row) + 1)),
                    alphabet[int(rng.integers(len(alphabet)))],
                )
            else:
                del row[int(rng.integers(len(row)))]
        return VariableLengthBatch(rows)

    def apply(self, candidates: GenomeBatch, rng=None) -> VariableLengthBatch:
        """Mutate candidate genomes and return variable-length sequences."""
        return self.mutate_batch(candidates, rng=rng)
