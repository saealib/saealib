"""The comparison role of a driven run.

A driven run places one comparator at a position of its own and lets the root
rank a working collection through it.  The public comparators stay ordinary
objects: the component here delegates every role method to one of them, so a
comparator written for the public API keeps working unchanged, and the
component holds the comparison settings of the one run that bound it.

The module is internal to the runtime.
"""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from saealib.comparators.comparators import (
    Comparator,
    NSGA3Comparator,
    _ranked_nsga3,
)
from saealib.component.base import Component
from saealib.component.parameters import updates
from saealib.component.roles import (
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)

if TYPE_CHECKING:
    from saealib.identity import PopulationAttribute
    from saealib.population import Population
    from saealib.problem import Problem

__all__ = ["_comparator_component"]

_FRAMEWORK_DEFAULT_MARK = "_framework_default_comparator"


def _is_framework_default_comparator(component: Any) -> bool:
    """Return whether the framework chose the comparator component."""
    return getattr(component, _FRAMEWORK_DEFAULT_MARK, False) is True


def _mark_framework_default_comparator(component: Any) -> None:
    """Mark a comparator component as chosen by the framework."""
    setattr(component, _FRAMEWORK_DEFAULT_MARK, True)


class _ComparatorComponent(Component):
    """Rank a working collection with a conventional comparator.

    Parameters
    ----------
    comparator : Comparator
        Comparator the role methods delegate to.
    seed : int or None, optional
        Explicit seed of the comparison's random stream, which a run binds to
        the position of this component.  A comparator that breaks ties randomly
        carries its own seed here, ``0`` included.

    Attributes
    ----------
    comparator : Comparator
        Comparison settings this component ranks with.  A tolerance write
        replaces them with a shallow copy, so a change made by one run never
        reaches a comparator that another run holds.
    eps_cv : float
        Constraint-violation tolerance of the current comparison settings.
    eps_obj : float
        Objective-value tolerance of the current comparison settings.
    """

    def __init__(self, comparator: Comparator, *, seed: Any = None) -> None:
        self.comparator = comparator
        self.seed = seed
        self._written_parameters: tuple[str, ...] = ()

    def set_params(self, /, **changes: Any) -> None:
        """Apply declared parameter changes and remember the names written."""
        super().set_params(**changes)
        recorded = self.__dict__.get("_written_parameters", ())
        added = tuple(name for name in changes if name not in recorded)
        if added:
            self.__dict__["_written_parameters"] = (*recorded, *added)

    @property
    def eps_cv(self) -> float:
        """Constraint-violation tolerance of the current comparison settings."""
        return self.comparator.eps_cv

    @property
    def eps_obj(self) -> float:
        """Objective-value tolerance of the current comparison settings."""
        return self.comparator.eps_obj

    @updates("eps_cv", "eps_obj")
    def _retune(self, eps_cv: float, eps_obj: float) -> None:
        """Write both tolerances into a copy of the comparison settings."""
        settings = copy(self.comparator)
        settings.eps_cv = float(eps_cv)
        settings.eps_obj = float(eps_obj)
        self.comparator = settings

    def rank_population(self, population: Population) -> np.ndarray:
        """Prepare the ranking state of ``population``, then order its rows."""
        return self.comparator.rank_population(population)

    def prepare_population(self, population: Population) -> None:
        """Materialize the columns the ranking of ``population`` needs."""
        self.comparator.prepare_population(population)

    def sort_population(self, population: Population) -> np.ndarray:
        """Order the rows of ``population`` without preparing them first."""
        return self.comparator.sort_population(population)

    def compare_population(self, population: Population, idx_a: int, idx_b: int) -> int:
        """Compare two rows of ``population`` by their comparison settings."""
        return self.comparator.compare_population(population, idx_a, idx_b)

    def compare(self, fa: np.ndarray, cv_a: float, fb: np.ndarray, cv_b: float) -> int:
        """Compare two objective values directly by the comparison settings."""
        return self.comparator.compare(fa, cv_a, fb, cv_b)

    def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
        """Return the columns the ranking needs to persist."""
        return self.comparator.get_required_attrs(problem)


register_role(
    _ComparatorComponent,
    Role(
        name="comparator",
        methods=(
            RoleMethod(
                name="rank_population",
                parameters=(ParameterSpec("population"),),
                returns="the row indices in ranked order",
            ),
            RoleMethod(
                name="prepare_population",
                parameters=(ParameterSpec("population"),),
                returns="nothing; the arguments hold the materialized state",
            ),
            RoleMethod(
                name="sort_population",
                parameters=(ParameterSpec("population"),),
                returns="the row indices in ranked order",
            ),
            RoleMethod(
                name="compare_population",
                parameters=(
                    ParameterSpec("population"),
                    ParameterSpec("idx_a"),
                    ParameterSpec("idx_b"),
                ),
                returns="the sign of the comparison",
            ),
            RoleMethod(
                name="compare",
                parameters=(
                    ParameterSpec("fa"),
                    ParameterSpec("cv_a"),
                    ParameterSpec("fb"),
                    ParameterSpec("cv_b"),
                ),
                returns="the sign of the comparison",
            ),
            RoleMethod(
                name="get_required_attrs",
                parameters=(ParameterSpec("problem"),),
                returns="the columns the ranking declares",
            ),
        ),
    ),
)


class _NSGA3ComparatorComponent(_ComparatorComponent):
    """Break an NSGA-III niche tie with the stream of its own position."""

    def rank_population(self, population: Population) -> np.ndarray:
        """Prepare the ranking state of ``population``, then order its rows."""
        self.prepare_population(population)
        return self.sort_population(population)

    def sort_population(self, population: Population) -> np.ndarray:
        """Order the rows of ``population``, drawing ties from this position."""
        comparator = cast(NSGA3Comparator, self.comparator)
        return _ranked_nsga3(
            comparator,
            population,
            ("pareto_sort", comparator._criterion_key(), self.rng),
            lambda: self.rng,
        )


def _comparator_component(
    comparator: Comparator, problem: Problem
) -> _ComparatorComponent:
    """Return the component that ranks a driven run with ``comparator``.

    Parameters
    ----------
    comparator : Comparator
        Comparator the run compares with.
    problem : Problem
        Problem the run evaluates.  A comparator that names no direction takes
        the problem's direction in the run's copy of the comparison settings,
        so the object the caller passed keeps its own.

    Returns
    -------
    _ComparatorComponent
        Component holding the comparison settings of this run.
    """
    settings = copy(comparator)
    if getattr(settings, "direction", None) is None:
        problem_direction = getattr(problem, "direction", None)
        if problem_direction is not None:
            settings.direction = problem_direction
    if isinstance(settings, NSGA3Comparator):
        return _NSGA3ComparatorComponent(settings, seed=settings.seed)
    return _ComparatorComponent(settings)
