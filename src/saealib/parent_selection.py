"""Selection operators for evolutionary algorithms."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, cast

import numpy as np

from saealib._argument_checks import _positive_int
from saealib._rng import _operator_rng
from saealib.component.base import Component
from saealib.component.parameters import updates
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


class ParentSelection(Component):
    """Base class for parent selection operators."""

    @abstractmethod
    def select(
        self,
        population: Population,
        n_pair: int,
        n_parents: int,
        rng: np.random.Generator | None = None,
        *,
        comparator: Comparator,
    ) -> np.ndarray:
        """
        Select parents for reproduction.

        Parameters
        ----------
        population : Population
            Population to select from.
        n_pair : int
            Number of pairs to select.
        n_parents : int
            Number of parents per pair.
        rng : np.random.Generator or None, optional
            Random number generator. ``None`` draws from the generator the
            run bound to the operator.
        comparator : Comparator
            Comparator the selection compares candidates with.

        Returns
        -------
        np.ndarray
            Selected parent indices. shape = (n_pair, n_parents)
        """
        pass


register_role(
    ParentSelection,
    Role(
        name="parent_selection",
        methods=(
            RoleMethod(
                name="select",
                parameters=(
                    ParameterSpec("population"),
                    ParameterSpec("n_pair"),
                    ParameterSpec("n_parents"),
                    ParameterSpec("rng", default=None),
                    ParameterSpec("comparator", kind=ParameterKind.KEYWORD_ONLY),
                ),
                returns="the indices of the selected parent groups",
            ),
        ),
    ),
)


class Tournament(ParentSelection):
    """
    Tournament selection operator.

    References
    ----------
    :cite:`miller1995tournament`: Miller, B. L., & Goldberg, D. E. (1995).
    Genetic algorithms, tournament selection, and the effects of noise.
    *Complex Systems*, 9(3), 193-212.

    :cite:`blickle1996selection`: Blickle, T., & Thiele, L. (1996). A
    comparison of selection schemes used in evolutionary algorithms.
    *Evolutionary Computation*, 4(4), 361-394. (Basis for the
    ``tournament_size`` design.)
    """

    def __init__(self, tournament_size: int):
        super().__init__()
        self.tournament_size = _positive_int("tournament_size", tournament_size)

    @updates("tournament_size")
    def _change_tournament_size(self, tournament_size: int) -> None:
        self.tournament_size = _positive_int("tournament_size", tournament_size)

    def select(
        self,
        population: Population,
        n_pair: int,
        n_parents: int,
        rng: np.random.Generator | None = None,
        *,
        comparator: Comparator,
    ) -> np.ndarray:
        """
        Execute tournament selection.

        Parameters
        ----------
        population : Population
            Population to select from.
        n_pair : int
            Number of pairs to select.
        n_parents : int
            Number of parents per pair.
        rng : np.random.Generator or None, optional
            Random number generator. ``None`` draws from the generator the
            run bound to the operator.
        comparator : Comparator
            Comparator the selection compares candidates with.

        Returns
        -------
        np.ndarray
            Selected parent indices. shape = (n_pair, n_parents)
        """
        rng = _operator_rng(self, rng)
        n_pop = len(population)
        if n_pop < self.tournament_size:
            raise ValidationError(
                f"parent_selection.Tournament(tournament_size={self.tournament_size}) "
                f"needs at least {self.tournament_size} candidates, but the "
                f"population has {n_pop}; lower tournament_size to at most {n_pop}"
            )
        cmp = comparator
        selected_idx = np.zeros((n_pair, n_parents), dtype=int)
        for i in range(n_pair):
            for j in range(n_parents):
                tournament_idx = rng.choice(
                    n_pop, size=self.tournament_size, replace=False
                )
                best_idx = tournament_idx[0]
                for idx in tournament_idx[1:]:
                    if (
                        cmp.compare_population(
                            population,
                            cast(int, idx),
                            cast(int, best_idx),
                        )
                        < 0
                    ):
                        best_idx = idx
                selected_idx[i, j] = best_idx
        return selected_idx


@register("parent_selection.Sequential")
class Sequential(ParentSelection):
    """Sequential selection operator."""

    def __init__(self):
        super().__init__()

    def select(
        self,
        population: Population,
        n_pair: int,
        n_parents: int,
        rng: np.random.Generator | None = None,
        *,
        comparator: Comparator,
    ) -> np.ndarray:
        """
        Execute sequential selection.

        Assign parents sequentially without any fitness-based comparison.

        Parameters
        ----------
        population : Population
            Population to select from.
        n_pair : int
            Number of pairs to select.
        n_parents : int
            Number of parents per pair.
        rng : np.random.Generator or None, optional
            Random number generator, unused; sequential selection draws
            nothing.
        comparator : Comparator
            Comparator of the run, unused; sequential selection performs no
            comparison.

        Returns
        -------
        np.ndarray
            Selected parent indices. shape = (n_pair, n_parents)
        """
        selected_idx = np.zeros((n_pair, n_parents), dtype=int)
        i_grid, j_grid = np.meshgrid(
            np.arange(n_pair), np.arange(n_parents), indexing="ij"
        )
        selected_idx = i_grid * n_parents + j_grid
        return selected_idx


class LinearRank(ParentSelection):
    """
    Parent selection using linear rank-based probabilities.

    Selection probability is proportional to rank: the best individual has
    the highest probability and the worst has the lowest. This avoids
    numerical issues with raw fitness values (negative values, scale
    sensitivity) while preserving a fitness-proportionate behaviour.
    """

    def __init__(self):
        super().__init__()

    def select(
        self,
        population: Population,
        n_pair: int,
        n_parents: int,
        rng: np.random.Generator | None = None,
        *,
        comparator: Comparator,
    ) -> np.ndarray:
        """
        Execute linear rank selection.

        Parameters
        ----------
        population : Population
            Population to select from.
        n_pair : int
            Number of pairs to select.
        n_parents : int
            Number of parents per pair.
        rng : np.random.Generator or None, optional
            Random number generator. ``None`` draws from the generator the
            run bound to the operator.
        comparator : Comparator
            Comparator the selection ranks candidates with.

        Returns
        -------
        np.ndarray
            Selected parent indices. shape = (n_pair, n_parents)
        """
        rng = _operator_rng(self, rng)
        n_pop = len(population)
        sorted_idx = comparator.sort_population(population)
        weights = np.arange(n_pop, 0, -1, dtype=float)
        probs = weights / weights.sum()
        rank_probs = np.empty(n_pop)
        rank_probs[sorted_idx] = probs
        chosen = rng.choice(n_pop, size=n_pair * n_parents, p=rank_probs)
        return chosen.reshape(n_pair, n_parents)


__all__ = [
    "LinearRank",
    "ParentSelection",
    "Sequential",
    "Tournament",
]
