"""The contract between the runtime and a driven optimization node.

A driven run has one root component, an :class:`OptimizationStrategy`, and the
runtime calls it once per step: ``initialize`` for step 0 and ``propose`` for
every later step, and ``apply_results`` with what the step's evaluations
returned.  The node keeps its population and archive in the arguments the
runtime passes, and returns the candidates it wants evaluated together with the
plan that selects them.

The values here are plain frozen data: the runtime reads them and the node
builds them.  They are internal to the runtime and are not exported from the
package.
"""

from __future__ import annotations

import enum
import numbers
from dataclasses import dataclass, field
from typing import Any

from saealib.component.base import Component
from saealib.component.roles import (
    ParameterKind,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.exceptions import ValidationError
from saealib.execution.ledger import EvaluationPlan
from saealib.population import Population

__all__ = [
    "OptimizationStrategy",
    "Progress",
    "Proposal",
    "ProposalResults",
    "StepStatus",
    "StopRequest",
]


class OptimizationStrategy(Component):
    """Base of a driven optimization node.

    A subclass implements the three role methods and declares how it consumes
    results through :attr:`completion`.

    Attributes
    ----------
    completion : str
        ``"complete_batch"`` when the node wants one ``apply_results`` call per
        plan, ``"partial_allowed"`` when a single-request plan may be delivered
        as its rows arrive.
    refill : bool
        Whether the node lets an issued plan outlive the step that proposed it
        and receives its results in a later step, so long as the run limits the
        submitted requests.  A node that leaves it ``False`` waits for its own
        plan inside the step.
    """

    completion: Any = "complete_batch"
    refill: Any = False

    def initialize(
        self,
        population: Population,
        archive: Any,
        *,
        progress: Progress,
        limit: int | None,
    ) -> Proposal:
        """Return the first proposal of a run.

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
        """
        raise NotImplementedError

    def propose(
        self,
        population: Population,
        archive: Any,
        *,
        progress: Progress,
        limit: int | None,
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
        """
        raise NotImplementedError

    def apply_results(
        self,
        results: ProposalResults,
        population: Population,
        archive: Any,
        *,
        progress: Progress,
    ) -> StopRequest | None:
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

        Returns
        -------
        StopRequest or None
            A request to finish the run, or ``None`` to continue.
        """
        raise NotImplementedError


register_role(
    OptimizationStrategy,
    Role(
        name="optimization",
        methods=(
            RoleMethod(
                name="initialize",
                parameters=(
                    ParameterSpec("population"),
                    ParameterSpec("archive"),
                    ParameterSpec("progress", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("limit", kind=ParameterKind.KEYWORD_ONLY),
                ),
                returns="the first Proposal of the run",
            ),
            RoleMethod(
                name="propose",
                parameters=(
                    ParameterSpec("population"),
                    ParameterSpec("archive"),
                    ParameterSpec("progress", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("limit", kind=ParameterKind.KEYWORD_ONLY),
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
                ),
                returns="a StopRequest or None",
            ),
        ),
    ),
)


@dataclass(frozen=True, kw_only=True)
class Proposal:
    """The work one step asks the runtime to do.

    Attributes
    ----------
    candidates : Population
        Candidates the step produced; the plan refers to their candidate IDs.
    plan : EvaluationPlan
        Evaluation requests of the step, empty when nothing is evaluated.
    predictions : object
        Value the node returns unchanged with the results.
    plan_state : object
        Portable plan state the node returns unchanged with the results.
    generations : int
        Generations the step advances the run by.  A node that runs several
        generations inside one step reports all of them: a strategy that runs
        ``gen_ctrl`` surrogate generations and one true generation per step
        returns ``gen_ctrl + 1``.  Step 0 counts nothing.
    """

    candidates: Population
    plan: EvaluationPlan = field(default_factory=EvaluationPlan)
    predictions: Any = None
    plan_state: Any = None
    generations: int = 1

    def __post_init__(self) -> None:
        value = self.generations
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise ValidationError(
                f"the proposal's generations must be a non-negative integer, not "
                f"{value!r}"
            )
        if value < 0:
            raise ValidationError(
                f"the proposal's generations must be non-negative, not {value!r}"
            )
        object.__setattr__(self, "generations", int(value))


@dataclass(frozen=True, kw_only=True)
class Progress:
    """Counters of a step, fixed when the first attempt of the step begins.

    Attributes
    ----------
    step : int
        Step number; step 0 runs ``initialize``.
    fe : int
        Rows the ledger charged when the step's first attempt began.
    decision_count : int
        Evaluated plans the run published before this step.
    gen : int
        Generations the run counted when the step's first attempt began.
    """

    step: int
    fe: int
    decision_count: int
    gen: int


@dataclass(frozen=True, kw_only=True)
class ProposalResults:
    """What the runtime delivers to ``apply_results``.

    Attributes
    ----------
    candidates : Population
        The proposal's population with the true values that arrived written
        into its rows.
    predictions : object
        Predictions the proposal carried.
    plan_state : object
        Plan state the proposal carried.
    evaluated : numpy.ndarray
        One bool per candidate row, true when the row holds a valid true value.
    arrived : numpy.ndarray
        One bool per candidate row, true when the row's value came in this
        delivery.
    final : bool
        Whether this delivery is the last one of the plan.
    """

    candidates: Population
    predictions: Any
    plan_state: Any
    evaluated: Any
    arrived: Any
    final: bool


@dataclass(frozen=True, kw_only=True)
class StopRequest:
    """A node's request to finish the run after the current step.

    Attributes
    ----------
    reason : str
        Short reason the run records.
    """

    reason: str = ""


class StepStatus(enum.Enum):
    """Outcome of one :meth:`_Runtime.step` call.

    Attributes
    ----------
    ADVANCED : str
        A step was published and the next step can run.
    WAITING : str
        The trial stays open; the next call continues collecting its results.
    FINISHED : str
        The run published its last step or has nothing left to do.
    """

    ADVANCED = "advanced"
    WAITING = "waiting"
    FINISHED = "finished"
