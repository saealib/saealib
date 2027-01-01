"""Survivor selection operators for evolutionary algorithms."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from saealib._rng import _operator_rng
from saealib.component.base import Component
from saealib.component.roles import (
    ParameterKind,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.population import Population
from saealib.registry import register

if TYPE_CHECKING:
    from saealib.comparator import Comparator


class SurvivorSelection(Component):
    """Base class for survivor selection operators."""

    @abstractmethod
    def select(
        self,
        pool: Population,
        n_survivors: int,
        rng: np.random.Generator | None = None,
        *,
        first_child: int | None = None,
        comparator: Comparator,
    ) -> np.ndarray:
        """
        Select survivors from the selection pool.

        The pool is a merged Population (e.g., parents + offspring) constructed
        by the Algorithm. The replacement strategy (μ+λ or μ,λ) is determined
        by the Algorithm, not by this class.

        Parameters
        ----------
        pool : Population
            Selection pool to choose survivors from.
        n_survivors : int
            Number of survivors to select.
        rng : np.random.Generator or None, optional
            Random number generator. ``None`` draws from the generator the
            run bound to the operator.
        first_child : int or None, optional
            Row index in ``pool`` where offspring begin, when the pool orders
            parents before offspring. ``None`` when the algorithm does not
            distinguish them.
        comparator : Comparator
            Comparator the selection ranks candidates with.

        Returns
        -------
        np.ndarray
            Indices of selected survivors in the pool.
        """
        pass


register_role(
    SurvivorSelection,
    Role(
        name="survivor_selection",
        methods=(
            RoleMethod(
                name="select",
                parameters=(
                    ParameterSpec("pool"),
                    ParameterSpec("n_survivors"),
                    ParameterSpec("rng", default=None),
                    ParameterSpec(
                        "first_child", kind=ParameterKind.KEYWORD_ONLY, default=None
                    ),
                    ParameterSpec("comparator", kind=ParameterKind.KEYWORD_ONLY),
                ),
                returns="the indices of the selected survivors",
            ),
        ),
    ),
)


@register("survivor_selection.Truncation")
class Truncation(SurvivorSelection):
    """
    Truncation selection operator.

    Attributes
    ----------
    randomize_ties : bool
        When True, individuals tied at the truncation boundary (equal under
        ``comparator.compare_population``) are shuffled before truncating,
        matching pymoo's ``randomized_argsort`` treatment of the splitting
        front. When False (default), ties keep the order returned by
        ``comparator.rank_population`` (deterministic).
    """

    def __init__(self, randomize_ties: bool = False):
        """
        Initialize truncation selection operator.

        Parameters
        ----------
        randomize_ties : bool, optional
            Randomize the order of individuals tied at the truncation
            boundary, by default False.
        """
        self.randomize_ties = randomize_ties

    def select(
        self,
        pool: Population,
        n_survivors: int,
        rng: np.random.Generator | None = None,
        *,
        first_child: int | None = None,
        comparator: Comparator,
    ) -> np.ndarray:
        """
        Select survivors by truncating the sorted pool.

        Parameters
        ----------
        pool : Population
            Selection pool to choose survivors from.
        n_survivors : int
            Number of survivors to select.
        rng : np.random.Generator or None, optional
            Random number generator, read only when the order of individuals
            tied at the truncation boundary is randomized.
        first_child : int or None, optional
            Row index where offspring begin. Truncation ranks the whole pool,
            so the value does not change its selection.
        comparator : Comparator
            Comparator the selection ranks candidates with.

        Returns
        -------
        np.ndarray
            Indices of selected survivors in the pool.
        """
        cmp = comparator
        sorted_idx = cmp.rank_population(pool)
        if not self.randomize_ties or n_survivors >= len(sorted_idx):
            return sorted_idx[:n_survivors]

        boundary = sorted_idx[n_survivors - 1]
        lo = n_survivors - 1
        while (
            lo > 0 and cmp.compare_population(pool, sorted_idx[lo - 1], boundary) == 0
        ):
            lo -= 1
        hi = n_survivors
        while (
            hi < len(sorted_idx)
            and cmp.compare_population(pool, sorted_idx[hi], boundary) == 0
        ):
            hi += 1
        if hi - lo <= 1:
            return sorted_idx[:n_survivors]

        tie_block = sorted_idx[lo:hi].copy()
        _operator_rng(self, rng).shuffle(tie_block)
        result = sorted_idx.copy()
        result[lo:hi] = tie_block
        return result[:n_survivors]


__all__ = [
    "SurvivorSelection",
    "Truncation",
]
