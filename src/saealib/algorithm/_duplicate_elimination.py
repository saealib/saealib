"""Duplicate elimination operator for offspring filtering."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from saealib._public_module import _publish_public_module
from saealib.component.base import Component
from saealib.component.roles import (
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.space._representation import (
    RepresentationSpec,
)


@dataclass
class DuplicateElimination(Component):
    """Filter offspring that duplicate any member of the current population.

    Parameters
    ----------
    atol : float
        Absolute tolerance passed to ``numpy.isclose``.
        Matches the ``atol`` semantics of
        :class:`~saealib.core.ArchiveMixin`.
    rtol : float
        Relative tolerance passed to ``numpy.isclose``.
        Matches the ``rtol`` semantics of
        :class:`~saealib.core.ArchiveMixin`.
    max_retries : int
        Maximum number of regeneration attempts per
        :meth:`~saealib.algorithm.GA.ask` call.
    """

    atol: float = 1e-16
    rtol: float = 0.0
    max_retries: int = 100
    _representation_requirement = RepresentationSpec(kind="vector")

    def find_duplicates(self, off_x: np.ndarray, pop_x: np.ndarray) -> np.ndarray:
        """Return a boolean mask of offspring that duplicate the population.

        Parameters
        ----------
        off_x : numpy.ndarray of shape (N, dim)
            Offspring decision vectors.
        pop_x : numpy.ndarray of shape (M, dim)
            Current population decision vectors.

        Returns
        -------
        numpy.ndarray of shape (N,), dtype bool
            ``True`` where ``off_x[i]`` is element-wise close to any row of
            ``pop_x``, using the same ``atol`` / ``rtol`` as
            :meth:`~saealib.core.ArchiveMixin._find_idx`.
        """
        close = np.all(
            np.isclose(pop_x[None], off_x[:, None], atol=self.atol, rtol=self.rtol),
            axis=2,
        )
        return np.any(close, axis=1)


register_role(
    DuplicateElimination,
    Role(
        name="duplicate_elimination",
        methods=(
            RoleMethod(
                name="find_duplicates",
                parameters=(ParameterSpec("off_x"), ParameterSpec("pop_x")),
                returns="a boolean mask of the offspring that duplicate the population",
            ),
        ),
    ),
)

_publish_public_module("saealib.algorithm", [DuplicateElimination])
