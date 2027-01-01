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


def _removed_initialize_message(cls: type) -> str:
    return (
        f"{cls.__name__} defines initialize(), the removed 0.1.0 "
        "initializer hook; implement initial_candidates(population, "
        "archive, *, limit) -> Population instead"
    )


def _initialize_hook_removed(
    self: Initializer,
    population: Population,
    archive: Any,
    *,
    limit: int | None,
) -> Population:
    del population, archive, limit
    raise NotImplementedError(_removed_initialize_message(type(self)))


class Initializer(Component):
    """The candidates of step 0 of a run.

    An initializer produces candidate rows only: it evaluates nothing and
    charges nothing, and the optimizer decides what the run evaluates.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "initial_candidates" in cls.__dict__:
            return
        mro = cls.__mro__
        initialize_at = next(
            (index for index, base in enumerate(mro) if "initialize" in base.__dict__),
            None,
        )
        if initialize_at is None:
            return
        candidates_at = next(
            index
            for index, base in enumerate(mro)
            if "initial_candidates" in base.__dict__
        )
        if initialize_at < candidates_at:
            setattr(cls, "initial_candidates", _initialize_hook_removed)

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
        if any("initialize" in base.__dict__ for base in cls.__mro__):
            raise NotImplementedError(_removed_initialize_message(cls))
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
