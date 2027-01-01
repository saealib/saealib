"""The base component of step 0 candidate generation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from saealib.component.base import Component
from saealib.component.roles import (
    ParameterKind,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)

if TYPE_CHECKING:
    from saealib.population import Population

__all__ = ["Initializer"]


class Initializer(Component):
    """The candidates of step 0 of a run.

    An initializer produces candidate rows only: it evaluates nothing and
    charges nothing, and the optimizer decides what the run evaluates.
    """

    def initial_candidates(
        self,
        population: Population,
        archive: Any,
        *,
        limit: int | None,
    ) -> Population:
        """Return the candidate rows the run starts from.

        A row whose ``f`` is missing (NaN) is repaired once and evaluated.  A
        row with ``f`` is stored without an evaluation; it needs values its
        variables can take and, for a constrained problem, ``g``.  Stored rows
        outside the bounds train surrogates but are never a solution.

        Parameters
        ----------
        population : Population
            Working population of the step.
        archive : Archive
            Working archive of the step.
        limit : int or None
            Rows the step may add to the evaluation budget, or ``None`` when
            the run has no hard budget.  It is divided by the replicates of a
            ``Repeated`` planner.
        """
        cls = type(self)
        for base in cls.__mro__:
            if base is Initializer:
                break
            if "initialize" in base.__dict__:
                raise NotImplementedError(
                    f"{cls.__name__} defines initialize(), the removed 0.1.0 "
                    "initializer hook; implement initial_candidates(population, "
                    "archive, *, limit) -> Population instead"
                )
        raise NotImplementedError(
            f"{cls.__name__} must implement initial_candidates(population, "
            "archive, *, limit) -> Population"
        )


register_role(
    Initializer,
    Role(
        name="initialization",
        methods=(
            RoleMethod(
                name="initial_candidates",
                parameters=(
                    ParameterSpec("population"),
                    ParameterSpec("archive"),
                    ParameterSpec("limit", kind=ParameterKind.KEYWORD_ONLY),
                ),
                returns="the candidate rows of step 0",
            ),
        ),
    ),
)
