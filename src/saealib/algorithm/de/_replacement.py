"""Differential-evolution replacement policies."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from saealib.algorithm.base import _copy_population_rows
from saealib.component._bindings import _binding_of
from saealib.component.base import Component
from saealib.component.roles import (
    ParameterKind,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.exceptions import ValidationError
from saealib.population import Population
from saealib.registry import register

if TYPE_CHECKING:
    from saealib.comparator import Comparator


def _checked_parent_indices(
    parent_indices: object, offspring: Population, population: Population
) -> np.ndarray:
    values = np.asarray(parent_indices)
    if values.ndim != 1 or values.dtype.kind not in "iu":
        raise ValidationError(
            "parent_indices must be a one-dimensional integer array with one "
            "entry per offspring row"
        )
    indices = values.astype(np.intp, copy=False)
    if len(indices) != len(offspring):
        raise ValidationError(
            "parent_indices must hold one target index per offspring row; got "
            f"{len(indices)} for {len(offspring)} offspring"
        )
    if len(indices):
        if indices.min() < 0 or indices.max() >= len(population):
            raise ValidationError(f"parent_indices must lie in [0, {len(population)})")
        if len(np.unique(indices)) != len(indices):
            raise ValidationError("parent_indices must not name a target twice")
    return indices


def _direction_of(component: Component, comparator: Comparator) -> np.ndarray | None:
    binding = _binding_of(component)
    if binding is not None and binding.problem is not None:
        direction = getattr(binding.problem, "direction", None)
        if direction is not None:
            return np.asarray(direction, dtype=float)
    direction = getattr(comparator, "direction", None)
    return None if direction is None else np.asarray(direction, dtype=float)


def _compare_rows(
    first: Population,
    first_row: int,
    second: Population,
    second_row: int,
    comparator: Comparator,
    direction: np.ndarray | None,
) -> int:
    if set(first.schema) != set(second.schema):
        raise ValidationError("replacement requires matching population schemas")
    pair = first.empty_like(capacity=2)
    pair._extend_internal(
        first.extract([first_row]), preserve_ids=True, allow_duplicate_ids=True
    )
    pair._extend_internal(
        second.extract([second_row]), preserve_ids=True, allow_duplicate_ids=True
    )
    if direction is None:
        return int(comparator.compare_population(pair, 0, 1))
    return int(comparator.compare_population(pair, 0, 1, direction=direction))


def _dominance_relation(
    child: Population,
    child_row: int,
    parent: Population,
    parent_row: int,
    comparator: Comparator,
    component: Component,
) -> str:
    if set(child.schema) != set(parent.schema):
        raise ValidationError("replacement requires matching population schemas")
    pair = parent.empty_like(capacity=2)
    pair._extend_internal(
        child.extract([child_row]), preserve_ids=True, allow_duplicate_ids=True
    )
    pair._extend_internal(
        parent.extract([parent_row]), preserve_ids=True, allow_duplicate_ids=True
    )
    ranking = comparator._ranking(pair)
    if ranking.tier[0] < ranking.tier[1]:
        return "child"
    if ranking.tier[0] > ranking.tier[1]:
        return "parent"
    values = np.asarray(ranking.values, dtype=float)
    f = pair.get_array("f")
    n_obj = int(f.shape[1]) if f.ndim == 2 else values.shape[1]
    child_values = values[0, :n_obj]
    parent_values = values[1, :n_obj]
    if np.isnan(child_values).any() or np.isnan(parent_values).any():
        return "neither"
    direction = _direction_of(component, comparator)
    if direction is None:
        direction = np.full(n_obj, -1.0)
    factor = -np.asarray(direction, dtype=float)
    left = child_values * factor
    right = parent_values * factor
    if np.all(left <= right) and np.any(left < right):
        return "child"
    if np.all(right <= left) and np.any(right < left):
        return "parent"
    return "neither"


class Replacement(Component):
    """Base class for differential-evolution replacement policies.

    A replacement policy maps target parents and evaluated trial children to
    the population that enters survivor selection.  A winning child occupies
    its target parent's position.
    """

    @abstractmethod
    def replace(
        self,
        population: Population,
        offspring: Population,
        *,
        parent_indices: np.ndarray,
        comparator: Comparator,
    ) -> Population:
        """Return the population after comparing parents with trial children.

        Parameters
        ----------
        population : Population
            Working parent population.
        offspring : Population
            Evaluated trial children.
        parent_indices : np.ndarray
            Target parent row index for each offspring row, shape ``(k,)``.
        comparator : Comparator
            Comparator of the optimization run.

        Returns
        -------
        Population
            Population after replacement, before survivor selection.
        """


register_role(
    Replacement,
    Role(
        name="replacement",
        methods=(
            RoleMethod(
                name="replace",
                parameters=(
                    ParameterSpec("population"),
                    ParameterSpec("offspring"),
                    ParameterSpec("parent_indices", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("comparator", kind=ParameterKind.KEYWORD_ONLY),
                ),
                returns="the population after replacement",
            ),
        ),
    ),
)


@register("algorithm.de.OneToOneReplacement")
class OneToOneReplacement(Replacement):
    """Replace each target with its child when the child is no worse.

    Equality counts as acceptance, matching the greedy criterion of standard
    differential evolution.  Rows without a child remain unchanged.
    """

    def __init__(self) -> None:
        pass

    def replace(
        self,
        population: Population,
        offspring: Population,
        *,
        parent_indices: np.ndarray,
        comparator: Comparator,
    ) -> Population:
        """Return the parent population with accepted children in target rows."""
        indices = _checked_parent_indices(parent_indices, offspring, population)
        if not len(offspring):
            return _copy_population_rows(population)
        count = len(population)
        pool = population.empty_like(capacity=count + len(offspring))
        pool._extend_internal(population, preserve_ids=True)
        pool._extend_internal(offspring, preserve_ids=True)
        chosen = np.arange(count, dtype=np.intp)
        direction = _direction_of(self, comparator)
        for row, target in enumerate(indices):
            sign = _compare_rows(
                offspring,
                row,
                population,
                int(target),
                comparator,
                direction,
            )
            if sign <= 0:
                chosen[int(target)] = count + row
        return pool.extract(chosen)


@register("algorithm.de.DominanceReplacement")
class DominanceReplacement(Replacement):
    """GDE3 replacement: keep the dominating row, or keep both if incomparable.

    A child that Pareto-dominates its target replaces it, a dominated child is
    discarded, and a non-dominated pair keeps both rows.  The extra children
    are appended after the parent positions for survivor selection.
    """

    def __init__(self) -> None:
        pass

    def replace(
        self,
        population: Population,
        offspring: Population,
        *,
        parent_indices: np.ndarray,
        comparator: Comparator,
    ) -> Population:
        """Return parent positions plus non-dominated extra children."""
        indices = _checked_parent_indices(parent_indices, offspring, population)
        if not len(offspring):
            return _copy_population_rows(population)
        count = len(population)
        pool = population.empty_like(capacity=count + len(offspring))
        pool._extend_internal(population, preserve_ids=True)
        pool._extend_internal(offspring, preserve_ids=True)
        chosen = np.arange(count, dtype=np.intp)
        extra: list[int] = []
        for row, target in enumerate(indices):
            relation = _dominance_relation(
                offspring,
                row,
                population,
                int(target),
                comparator,
                self,
            )
            if relation == "child":
                chosen[int(target)] = count + row
            elif relation == "neither":
                extra.append(count + row)
        order = np.concatenate([chosen, np.asarray(extra, dtype=np.intp)])
        return pool.extract(order)


__all__ = [
    "DominanceReplacement",
    "OneToOneReplacement",
    "Replacement",
]
