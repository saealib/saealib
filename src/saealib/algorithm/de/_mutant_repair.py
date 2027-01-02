"""Repair policies applied to differential-evolution donor vectors."""

from __future__ import annotations

from abc import abstractmethod

import numpy as np

from saealib.component.base import Component
from saealib.component.roles import (
    ParameterKind,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.registry import register


class MutantRepair(Component):
    """Base class for bounds repair of a donor before crossover."""

    @abstractmethod
    def repair(
        self,
        mutant: np.ndarray,
        *,
        parent: np.ndarray,
        lb: np.ndarray,
        ub: np.ndarray,
    ) -> np.ndarray:
        """Return a repaired donor vector.

        Parameters
        ----------
        mutant : np.ndarray
            Donor vector, shape ``(dim,)``.
        parent : np.ndarray
            Target parent vector, shape ``(dim,)``.
        lb : np.ndarray
            Lower bounds, shape ``(dim,)``.
        ub : np.ndarray
            Upper bounds, shape ``(dim,)``.

        Returns
        -------
        np.ndarray
            Repaired donor vector, shape ``(dim,)``.
        """


register_role(
    MutantRepair,
    Role(
        name="mutant_repair",
        methods=(
            RoleMethod(
                name="repair",
                parameters=(
                    ParameterSpec("mutant"),
                    ParameterSpec("parent", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("lb", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("ub", kind=ParameterKind.KEYWORD_ONLY),
                ),
                returns="the repaired donor vector",
            ),
        ),
    ),
)


@register("algorithm.de.MidpointToParentMutantRepair")
class MidpointToParentMutantRepair(MutantRepair):
    """Move an out-of-bounds donor coordinate to the midpoint of parent and bound.

    Values already inside the bounds are left unchanged.
    """

    def __init__(self) -> None:
        pass

    def repair(
        self,
        mutant: np.ndarray,
        *,
        parent: np.ndarray,
        lb: np.ndarray,
        ub: np.ndarray,
    ) -> np.ndarray:
        """Return the repaired donor vector for one parent."""
        values = np.array(mutant, dtype=float, copy=True)
        target = np.asarray(parent, dtype=float)
        low = np.broadcast_to(np.asarray(lb, dtype=float), values.shape)
        high = np.broadcast_to(np.asarray(ub, dtype=float), values.shape)
        inside_parent = np.clip(target, low, high)
        below = (values < low) & np.isfinite(low)
        above = (values > high) & np.isfinite(high)
        values[below] = 0.5 * (low[below] + inside_parent[below])
        values[above] = 0.5 * (high[above] + inside_parent[above])
        return values


__all__ = ["MidpointToParentMutantRepair", "MutantRepair"]
