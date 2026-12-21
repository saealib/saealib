"""Base class for optimization strategies."""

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
    from saealib.execution.driving import (
        Progress,
        Proposal,
        ProposalResults,
    )
    from saealib.population.population import Population


class OptimizationStrategy(Component):
    """One generation's flow of a driven run.

    A subclass writes ``propose`` and ``apply_results`` and declares how it
    consumes results through :attr:`completion` and whether it can let a plan
    outlive its step through :attr:`supports_async_refill`.

    Attributes
    ----------
    completion : str
        ``"complete_batch"`` when the strategy wants one ``apply_results`` call
        per plan, ``"partial_allowed"`` when a single-request plan may be
        delivered as its rows arrive.
    supports_async_refill : bool
        Whether the strategy lets an issued plan outlive the step that proposed
        it and receives its results in a later step.  A run refills only when
        this is true and it limits the submitted requests; a strategy that
        leaves it ``False`` waits for its own plan inside the step.
    """

    completion: Any = "complete_batch"
    supports_async_refill: Any = False

    def propose(
        self,
        population: Population,
        archive: Any,
        *,
        progress: Progress,
        limit: int | None,
        comparator: Any = None,
    ) -> Proposal:
        """Return the proposal of one step.

        Parameters
        ----------
        population : Population
            Working population of the step.
        archive : Archive
            Working archive of the step.
        progress : Progress
            Step counters of the run.
        limit : int or None
            Rows the step may add to the evaluation budget, or ``None`` when
            the run has no hard budget.
        comparator : Component or None
            Comparator held by the root and lent to the strategy.
        """
        raise NotImplementedError

    def apply_results(
        self,
        results: ProposalResults,
        population: Population,
        archive: Any,
        *,
        progress: Progress,
        comparator: Any = None,
    ) -> None:
        """Consume the evaluated proposal of one step.

        Parameters
        ----------
        results : ProposalResults
            The proposal with the true values that arrived.
        population : Population
            Working population of the step.
        archive : Archive
            Working archive of the step.
        progress : Progress
            Step counters of the run.
        comparator : Component or None
            Comparator held by the root and lent to the strategy.
        """
        raise NotImplementedError


register_role(
    OptimizationStrategy,
    Role(
        name="strategy",
        methods=(
            RoleMethod(
                name="propose",
                parameters=(
                    ParameterSpec("population"),
                    ParameterSpec("archive"),
                    ParameterSpec("progress", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("limit", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec(
                        "comparator",
                        kind=ParameterKind.KEYWORD_ONLY,
                        default=None,
                    ),
                ),
                returns="the Proposal of one step",
            ),
            RoleMethod(
                name="apply_results",
                parameters=(
                    ParameterSpec("results"),
                    ParameterSpec("population"),
                    ParameterSpec("archive"),
                    ParameterSpec("progress", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec(
                        "comparator",
                        kind=ParameterKind.KEYWORD_ONLY,
                        default=None,
                    ),
                ),
                returns="nothing",
            ),
        ),
    ),
)
