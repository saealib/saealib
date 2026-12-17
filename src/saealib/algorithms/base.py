"""Abstract base class for evolutionary algorithms."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable

import numpy as np

from saealib._observations import TRUE
from saealib.component.base import Component
from saealib.component.roles import (
    ParameterKind,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
    roles_of,
)
from saealib.context import OptimizationState
from saealib.core.contracts import (
    MANY,
    ComponentContract,
    DataSpec,
    FeedbackBatch,
    FeedbackContract,
    LifecycleContract,
    PortContract,
    PortDirection,
    PortSpec,
    ProposalBatch,
    ServiceRequirement,
    StateContract,
)
from saealib.core.state import (
    POPULATIONS_MAIN,
    PROPOSALS_ID_ALLOCATOR,
    PROPOSALS_OFFSPRING,
    RUNTIME_RNG,
    ExecutionContext,
    StatePatch,
    StateView,
)
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.population import Archive, ParetoArchive, Population, PopulationAttribute
from saealib.problem import Problem
from saealib.space import BoundsService, DenseNumericView

if TYPE_CHECKING:
    from saealib.comparators import Comparator
    from saealib.policies.feedback import FeedbackResult
    from saealib.transition import Transition


class Algorithm(ABC):
    """Base class for evolutionary algorithms."""

    def contract(self) -> ComponentContract:
        """Return the evolutionary-algorithm family contract."""
        return ComponentContract(
            ports={
                "proposer": PortContract(
                    outputs=(
                        PortSpec(
                            name="genomes",
                            direction=PortDirection.OUTPUT,
                            data=DataSpec(kind="Population"),
                            cardinality=MANY,
                            required_services=(
                                ServiceRequirement(name="BoundsService"),
                            ),
                        ),
                    ),
                ),
                "feedback_consumer": PortContract(
                    inputs=(
                        PortSpec(
                            name="feedback",
                            direction=PortDirection.INPUT,
                            data=DataSpec(kind="FeedbackBatch"),
                            cardinality=MANY,
                        ),
                    ),
                ),
            },
            state=StateContract(
                reads=(
                    POPULATIONS_MAIN,
                    PROPOSALS_OFFSPRING,
                    PROPOSALS_ID_ALLOCATOR,
                    RUNTIME_RNG,
                ),
                writes=(
                    POPULATIONS_MAIN,
                    PROPOSALS_ID_ALLOCATOR,
                    RUNTIME_RNG,
                ),
            ),
            lifecycle=LifecycleContract(
                feedback=FeedbackContract(accepted_channels=frozenset({TRUE}))
            ),
        )

    def _replacement_transition(self) -> Transition | None:
        """Return the transition that restores this component's construction state.

        Returns
        -------
        Transition or None
            A transition the commit point runs after the default column
            alignment when this component enters its slot, or ``None`` when
            the component keeps no construction-time state to restore.
        """
        return None

    def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
        """
        Return population attributes required beyond the standard schema.

        The initializer builds the standard ``x``/``f``/``g``/``cv``/``id``
        schema itself; return additional attributes only when the algorithm
        stores algorithm-specific state in the population.

        Parameters
        ----------
        problem : Problem
            The problem the population is initialized for.

        Returns
        -------
        list[PopulationAttribute]
            Algorithm-specific attributes; empty by default.
        """
        return []

    @property
    def population_class(self) -> type[Population]:
        """Return the population collection used for the main population."""
        return Population

    @property
    def archive_class(self) -> type[Archive]:
        """Return the population collection used for the archive."""
        return Archive

    @property
    def pareto_archive_class(self) -> type[ParetoArchive]:
        """Return the Pareto archive class."""
        return ParetoArchive

    def create_pareto_archive(
        self,
        attrs: list[PopulationAttribute],
        init_capacity: int,
        problem: Problem,
    ) -> ParetoArchive:
        """Create a ParetoArchive with the correct direction for the problem."""
        kwargs: dict[str, Any] = {
            "attrs": attrs,
            "init_capacity": init_capacity,
            "direction": problem.direction,
        }
        if not any(attr.name == "x" for attr in attrs):
            kwargs.update(
                {
                    "key_attr": "id",
                    "space": problem.space,
                    "genomes": problem.space.sample(0),
                    "dense_numeric_view": cast(
                        DenseNumericView | None,
                        problem.space.services.get("DenseNumericView"),
                    ),
                }
            )
        archive = self.pareto_archive_class(
            **kwargs,
        )
        bind = getattr(archive, "_rebind_constraints", None)
        if callable(bind):
            bind(problem.constraints)
        else:
            archive.constraints = (
                list(problem.constraints) if problem.constraints else None
            )
        return archive

    @property
    def ask_notation(self) -> list[str] | None:
        r"""LaTeX notation lines describing the internal steps of :meth:`ask`.

        Returns ``None`` by default; :class:`~saealib.stages.AskStage` then
        renders a single collapsed ``\\State`` line.  Override to return a list
        of LaTeX math strings (one per logical step) so that
        ``AskStage.to_pseudocode(expand=True)`` expands them inside a
        ``\\Comment`` block.

        Example (GA)::

            return [
                r"$I_m \\leftarrow \\mathrm{select}(P,\\, n_{pair})$",
                r"$\\mathcal{Q} \\leftarrow \\mathrm{crossover}(P[I_m])$",
                r"$\\mathcal{Q} \\leftarrow \\mathrm{mutate}(\\mathcal{Q})$",
            ]
        """
        return None

    @abstractmethod
    def ask(
        self,
        request: ProposalRequest,
        state: StateView,
    ) -> ProposalBatch:
        """Generate one proposal batch from a read-only state view."""
        pass

    @property
    def tell_notation(self) -> list[str] | None:
        r"""LaTeX notation lines describing the internal steps of :meth:`tell`.

        Returns ``None`` by default; :class:`~saealib.stages.TellStage` then
        renders a single collapsed ``\State`` line.  Override to return a list
        of LaTeX math strings so that ``TellStage.to_pseudocode(expand=True)``
        expands them inside a ``\Comment`` block.
        """
        return None

    @abstractmethod
    def tell(
        self,
        feedback: FeedbackBatch,
        state: StateView,
    ) -> StatePatch:
        """Consume feedback and return the state changes it produced."""
        pass


@dataclass(frozen=True, kw_only=True)
class ProposalRequest:
    """The request-specific part of the proposer interface."""

    n_offspring: int | None = None

    def __post_init__(self) -> None:
        if self.n_offspring is None:
            return
        if isinstance(self.n_offspring, (bool, np.bool_)) or not isinstance(
            self.n_offspring, (int, np.integer)
        ):
            raise ValidationError("n_offspring must be a non-negative integer or None")
        n_offspring = int(self.n_offspring)
        if n_offspring < 0:
            raise ValidationError("n_offspring must be a non-negative integer or None")
        object.__setattr__(self, "n_offspring", n_offspring)


@runtime_checkable
class Proposer(Protocol):
    """Generate proposals without owning the feedback lifecycle."""

    def ask(self, request: ProposalRequest, state: StateView) -> ProposalBatch:
        """Return a batch of candidates and its feedback requirement."""
        ...


@runtime_checkable
class FeedbackConsumer(Protocol):
    """Consume feedback independently from proposal generation."""

    def tell(self, feedback: FeedbackBatch, state: StateView) -> StatePatch:
        """Return state changes caused by a feedback batch."""
        ...


class AskTellAlgorithm(Algorithm):
    """Stable combined proposer and feedback-consumer API."""


class _AlgorithmComponent(Component):
    """The candidate generation and survivor selection of a driven run.

    ``ask`` borrows the parent population and the archive for reading and
    returns new candidates; ``tell`` rewrites the working population in place.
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
        """
        raise NotImplementedError

    def tell(
        self,
        population: Population,
        offspring: Population,
        feedback: FeedbackResult,
        *,
        comparator: Comparator,
    ) -> None:
        """Write the next population into the working population.

        ``offspring`` holds the evaluated rows in the order the feedback
        builder returned them, and ``feedback`` the values fed back with the
        same candidate IDs.
        """
        raise NotImplementedError


class _ColumnDeclarer(Component):
    """Declare the columns a driven run's collections carry.

    A component that keeps state in the population columns declares them here;
    the run walks the positions of its tree, calls ``get_required_attrs`` of
    every role that offers it, and builds the schemas of its collections from
    the result before it initializes anything.
    """

    def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
        """Return the columns this component declares for ``problem``."""
        raise NotImplementedError


register_role(
    _ColumnDeclarer,
    Role(
        name="column_declaration",
        methods=(
            RoleMethod(
                name="get_required_attrs",
                parameters=(ParameterSpec("problem"),),
                returns="the columns the component declares",
            ),
        ),
    ),
)


register_role(
    _AlgorithmComponent,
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
                returns="nothing; the working population holds the survivors",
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
            f"{type(component).__name__} cannot take the {name!r} position of "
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


def algorithm_context(state: StateView) -> ExecutionContext:
    """Return the execution context bound to a built-in algorithm call."""
    return state.context


def algorithm_state(ctx: ExecutionContext) -> OptimizationState:
    """Return the optimization state behind a built-in algorithm context."""
    state = getattr(ctx, "_state", None)
    if isinstance(state, OptimizationState):
        return state
    return cast(OptimizationState, ctx)
