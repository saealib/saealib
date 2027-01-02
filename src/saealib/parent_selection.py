"""Selection operators for evolutionary algorithms."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from saealib._argument_checks import _non_negative_int, _positive_int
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


@register("parent_selection.Roulette")
class Roulette(ParentSelection):
    """Fitness-proportionate roulette-wheel selection for one objective.

    Selection probabilities are proportional to shifted scores that are higher
    for better candidates under the comparator's objective direction. Raw single
    objective values are multiplied by the direction (``-1`` minimizes, ``+1``
    maximizes), then shifted by subtracting their minimum and adding ``1`` so
    every weight is strictly positive. When every candidate has the same score,
    the weights are all ``1`` (uniform selection).

    The population must have one finite objective column per row. Infeasible
    populations (any ``cv > 0``) are refused: constraint handling is not
    supported by this operator. Multi-objective populations and empty
    populations are also refused.

    References
    ----------
    :cite:`blickle1996selection`: Blickle, T., & Thiele, L. (1996). A
    comparison of selection schemes used in evolutionary algorithms.
    *Evolutionary Computation*, 4(4), 361-394.
    """

    def __init__(self):
        super().__init__()

    def check_problem(
        self, problem: Any, population_size: int | None
    ) -> tuple[Any, ...]:
        """Refuse multi-objective or constrained problems before evaluation."""
        del population_size
        n_obj = int(getattr(problem, "n_obj"))
        if n_obj > 1:
            raise ValidationError(
                "parent_selection.Roulette supports single-objective populations "
                f"only; the problem has {n_obj} objectives"
            )
        constraints = getattr(problem, "constraints", None)
        n_constraints = getattr(problem, "n_constraints", None)
        if n_constraints is None:
            n_constraints = getattr(problem, "n_constr", None)
        if n_constraints is None:
            n_constraints = len(constraints) if constraints else 0
        if int(n_constraints) > 0 or bool(constraints):
            raise ValidationError(
                "parent_selection.Roulette supports unconstrained problems only; "
                "the problem has constraints"
            )
        return ()

    def select(
        self,
        population: Population,
        n_pair: int,
        n_parents: int,
        rng: np.random.Generator | None = None,
        *,
        comparator: Comparator,
    ) -> np.ndarray:
        """Select parents in proportion to direction-aware single-objective fitness.

        Parameters
        ----------
        population : Population
            Single-objective, feasible population to select from.
        n_pair : int
            Number of pairs to select.
        n_parents : int
            Number of parents per pair.
        rng : numpy.random.Generator or None, optional
            Random number generator. ``None`` draws from the generator the
            run bound to the operator. No draws are consumed when ``n_pair``
            or ``n_parents`` is zero.
        comparator : Comparator
            Comparator whose objective direction sets what counts as higher
            fitness.

        Returns
        -------
        np.ndarray
            Selected parent indices, shape ``(n_pair, n_parents)``.

        Raises
        ------
        ValidationError
            If the population is empty, multi-objective, infeasible, has
            non-finite values, or a count is negative.
        """
        rng = _operator_rng(self, rng)
        pair_count = _non_negative_int("n_pair", n_pair)
        parents_per_pair = _non_negative_int("n_parents", n_parents)
        n_pop = len(population)
        if n_pop == 0:
            raise ValidationError(
                "parent_selection.Roulette needs a non-empty population"
            )
        try:
            f = np.asarray(population.get_array("f"), dtype=float)
        except KeyError as error:
            raise ValidationError(
                "parent_selection.Roulette needs a population with an 'f' column"
            ) from error
        if f.ndim != 2 or f.shape[0] != n_pop:
            raise ValidationError(
                "parent_selection.Roulette needs an objective matrix with one "
                "row per population row"
            )
        if f.shape[1] != 1:
            raise ValidationError(
                "parent_selection.Roulette supports single-objective populations "
                f"only; got {f.shape[1]} objectives"
            )
        scores_column = np.asarray(f[:, 0], dtype=float)
        if not np.all(np.isfinite(scores_column)):
            raise ValidationError(
                "parent_selection.Roulette needs finite objective values"
            )
        if "cv" in population.schema:
            cv = np.asarray(population.get_array("cv"), dtype=float)
            if cv.shape != (n_pop,) or not np.all(np.isfinite(cv)):
                raise ValidationError(
                    "parent_selection.Roulette needs finite constraint violations"
                )
            if np.any(cv > 0.0):
                raise ValidationError(
                    "parent_selection.Roulette supports feasible populations only; "
                    "got a row with constraint violation greater than 0"
                )
        if pair_count == 0 or parents_per_pair == 0:
            return np.empty((pair_count, parents_per_pair), dtype=int)
        direction = getattr(comparator, "direction", None)
        if direction is None:
            direction_value = -1.0
        else:
            direction_array = np.asarray(direction, dtype=float).reshape(-1)
            if direction_array.shape != (1,) or direction_array[0] not in (-1.0, 1.0):
                raise ValidationError(
                    "parent_selection.Roulette needs a single valid objective "
                    "direction (-1 or +1)"
                )
            direction_value = float(direction_array[0])
        scores = scores_column * direction_value
        shifted = scores - np.min(scores)
        if not np.any(shifted > 0.0):
            weights = np.ones(n_pop, dtype=float)
        else:
            weights = shifted + 1.0
        probabilities = weights / np.sum(weights)
        chosen = rng.choice(
            n_pop,
            size=pair_count * parents_per_pair,
            replace=True,
            p=probabilities,
        )
        return np.asarray(chosen, dtype=int).reshape(pair_count, parents_per_pair)


@register("parent_selection.Random")
class Random(ParentSelection):
    """Uniform random parent selection with replacement."""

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
        """Select parent indices uniformly at random.

        Parameters
        ----------
        population : Population
            Non-empty population to select from.
        n_pair : int
            Number of pairs to select.
        n_parents : int
            Number of parents per pair.
        rng : numpy.random.Generator or None, optional
            Random number generator. ``None`` draws from the generator the
            run bound to the operator. No draws are consumed when ``n_pair``
            or ``n_parents`` is zero.
        comparator : Comparator
            Comparator of the run, unused by uniform selection.

        Returns
        -------
        np.ndarray
            Selected parent indices, shape ``(n_pair, n_parents)``.

        Raises
        ------
        ValidationError
            If the population is empty or a count is negative.
        """
        rng = _operator_rng(self, rng)
        del comparator
        pair_count = _non_negative_int("n_pair", n_pair)
        parents_per_pair = _non_negative_int("n_parents", n_parents)
        n_pop = len(population)
        if n_pop == 0:
            raise ValidationError(
                "parent_selection.Random needs a non-empty population"
            )
        if pair_count == 0 or parents_per_pair == 0:
            return np.empty((pair_count, parents_per_pair), dtype=int)
        chosen = rng.integers(0, n_pop, size=(pair_count, parents_per_pair))
        return np.asarray(chosen, dtype=int)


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
    "Random",
    "Roulette",
    "Sequential",
    "Tournament",
]
