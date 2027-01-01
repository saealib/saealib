"""Parameter-control role for differential evolution."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from saealib.component.base import Component
from saealib.component.roles import (
    ParameterKind,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)

if TYPE_CHECKING:
    from saealib.comparator import Comparator
    from saealib.population import Population


class Control(Component):
    """Base class for a differential-evolution parameter controller.

    A control part samples a mutation scale and crossover rate for each child
    and learns from the evaluated children of one generation.  Values travel
    with the candidate rows in the ``F`` and ``CR`` population columns, so a
    partial feedback delivery keeps each child's values beside its candidate.
    """

    @abstractmethod
    def sample(
        self,
        population: Population,
        parent_indices: np.ndarray,
        *,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return per-child scale factors and crossover rates.

        Parameters
        ----------
        population : Population
            Working parent population.
        parent_indices : np.ndarray
            Target parent row index for each child, shape ``(m,)``.
        rng : np.random.Generator
            Random stream of the differential-evolution run.

        Returns
        -------
        tuple of np.ndarray
            ``F`` and ``CR`` arrays, each of shape ``(m,)``.
        """

    @abstractmethod
    def learn(
        self,
        population: Population,
        offspring: Population,
        *,
        parent_indices: np.ndarray,
        F: np.ndarray,  # noqa: N803
        CR: np.ndarray,  # noqa: N803
        accepted: np.ndarray,
        comparator: Comparator,
    ) -> None:
        """Update the controller from the children of one generation.

        Parameters
        ----------
        population : Population
            Parent population used to propose the children.
        offspring : Population
            Evaluated children received from feedback, in feedback order.
        parent_indices : np.ndarray
            Target parent row index for each child row.
        F : np.ndarray
            Scale factor carried by each child.
        CR : np.ndarray
            Crossover rate carried by each child.
        accepted : np.ndarray
            Boolean mask marking children present in the returned population.
        comparator : Comparator
            Comparator of the optimization run.
        """


register_role(
    Control,
    Role(
        name="control",
        methods=(
            RoleMethod(
                name="sample",
                parameters=(
                    ParameterSpec("population"),
                    ParameterSpec("parent_indices"),
                    ParameterSpec("rng", kind=ParameterKind.KEYWORD_ONLY),
                ),
                returns="the F and CR arrays, one value per child",
            ),
            RoleMethod(
                name="learn",
                parameters=(
                    ParameterSpec("population"),
                    ParameterSpec("offspring"),
                    ParameterSpec("parent_indices", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("F", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("CR", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("accepted", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("comparator", kind=ParameterKind.KEYWORD_ONLY),
                ),
                returns="nothing; the controller updates its own attributes",
            ),
        ),
    ),
)


__all__ = ["Control"]
