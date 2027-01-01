"""Abstract base class for evolutionary algorithms."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np

from saealib._component_names import _component_name
from saealib._public_module import _publish_public_module
from saealib.component.base import Component
from saealib.component.roles import (
    ParameterKind,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
    roles_of,
)
from saealib.exceptions import ConfigurationError
from saealib.population import Archive, Population
from saealib.problem import Problem
from saealib.space._services import BoundsService

if TYPE_CHECKING:
    from saealib.comparator import Comparator
    from saealib.feedback import FeedbackResult


def _population_size_of(algorithm: Any) -> int | None:
    """Return a declared positive integer runtime population size, or ``None``."""
    from saealib.component.parameters import settable_parameters

    try:
        declared = settable_parameters(type(algorithm))
    except Exception:
        return None
    if "population_size" not in declared:
        return None
    value = getattr(algorithm, "population_size", None)
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, np.integer):
        value = int(value)
    if isinstance(value, int) and value > 0:
        return value
    return None


def _copy_population_rows(population: Any, *, preserve_ids: bool = True) -> Any:
    """Return an independent copy of ``population`` without asking it to extract."""
    copied = population.empty_like(capacity=len(population))
    copied._extend_internal(population, preserve_ids=preserve_ids)
    return copied


class Algorithm(Component):
    """The candidate generation and survivor selection of a driven run.

    ``ask`` borrows the parent population and the archive for reading and
    returns new candidates; ``tell`` returns the next population and leaves the
    population it receives unchanged.
    ``_allows_concurrent_asks`` says whether a second ``ask`` may run while an
    earlier proposal is still in flight.
    """

    _allows_concurrent_asks: bool = True

    def ask(
        self,
        population: Population,
        archive: Archive,
        *,
        n_offspring: int | None,
        comparator: Comparator,
    ) -> Population:
        """Return the new candidates of one generation.

        ``n_offspring`` is the count the run asks for, or ``None`` for the
        component's own count.  The returned rows carry the schema of the
        parent population and no candidate IDs; the role boundary assigns them.
        A parent row without a value holds NaN in ``f`` and an infinite ``cv``;
        ``comparator`` ranks it last.
        """
        raise NotImplementedError

    def tell(
        self,
        population: Population,
        offspring: Population,
        feedback: FeedbackResult,
        *,
        comparator: Comparator,
    ) -> Population:
        """Return the next population without changing the given one.

        ``offspring`` holds the evaluated rows in the order the feedback
        builder returned them, and ``feedback`` the values fed back with the
        same candidate IDs.  Most algorithms receive only rows that have a
        value.  `PSO` receives every candidate; one without a value holds NaN in
        ``f`` and ``g`` and an infinite ``cv``, and is not marked as evaluated.
        Returning ``None`` is refused.
        """
        raise NotImplementedError

    def repair_candidate(self, x: Any) -> np.ndarray:
        """Repair one solution or a batch with the run's repair parts.

        The parts configured on the enclosing optimization run in order; the
        result is then clipped to the bounds and integer and categorical
        variables are rounded.  A run already applies this once to returned rows
        at the exit of the outermost ``ask()`` call, including candidates from
        standalone requests; an algorithm does not need to call it, and returning
        the repaired result from ``ask()`` applies the parts twice.  Comparing
        rows with the repaired values does not replace the exit repair.  Rows
        that already carry objective values are skipped.  Outside a run the
        projection alone is applied.
        """
        from saealib.execution._active_optimization import _current_optimization
        from saealib.repair import repair_candidates

        optimization = _current_optimization()
        repair = (
            None if optimization is None else getattr(optimization.root, "repair", None)
        )
        return repair_candidates(x, problem=self.problem, repair=repair)


register_role(
    Algorithm,
    Role(
        name="algorithm",
        methods=(
            RoleMethod(
                name="ask",
                parameters=(
                    ParameterSpec("population"),
                    ParameterSpec("archive"),
                    ParameterSpec("n_offspring", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("comparator", kind=ParameterKind.KEYWORD_ONLY),
                ),
                returns="the new candidates of one generation",
            ),
            RoleMethod(
                name="tell",
                parameters=(
                    ParameterSpec("population"),
                    ParameterSpec("offspring"),
                    ParameterSpec("feedback"),
                    ParameterSpec("comparator", kind=ParameterKind.KEYWORD_ONLY),
                ),
                returns="the next population, leaving the given one unchanged",
            ),
        ),
    ),
)


def _require_role(component: object, name: str, *, owner: str) -> object:
    """Return ``component`` when it carries the role ``name``.

    Raises
    ------
    ConfigurationError
        If ``component`` does not carry that role.  ``owner`` names the position
        family in the message, for example ``"a driven GenomeGA"``.
    """
    if not any(role.name == name for role in roles_of(type(component))):
        raise ConfigurationError(
            f"{_component_name(component)} cannot take the {name!r} position of "
            f"{owner}: it does not carry that role"
        )
    return component


def _driver_bounds(problem: Problem) -> BoundsService:
    """Return the bounds service a driven algorithm varies against.

    Resolves the problem's named ``BoundsService`` and ``DenseNumericView`` and
    checks one bound per variable and the dense view contract.

    Raises
    ------
    ValidationError
        If the problem's search space offers no bounds service or no dense
        numeric view; ``ServiceRegistry.require`` raises it.
    ConfigurationError
        If the bounds service does not report a ``(problem.dim,)`` pair, or the
        dense numeric view does not provide ``get_view``.
    """
    services = problem.space.services
    bounds = cast(BoundsService, services.require("BoundsService"))
    dense = services.require("DenseNumericView")
    lb, ub = (np.asarray(value) for value in bounds.bounds)
    if lb.shape != (problem.dim,) or ub.shape != (problem.dim,):
        raise ConfigurationError(
            "the bounds service must report one lower bound and one upper bound "
            f"for each of the {problem.dim} variables, and it reports "
            f"{lb.shape} and {ub.shape}"
        )
    if not callable(getattr(dense, "get_view", None)):
        raise ConfigurationError(
            "the dense numeric view must provide a get_view(genomes) method"
        )
    return bounds


_publish_public_module("saealib.algorithm", [Algorithm])
