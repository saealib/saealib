"""Values passed between a strategy, an optimizer, and the runtime."""

# ruff: noqa: E402

from __future__ import annotations

import numbers
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from saealib.evaluation_planner import EvaluationPlan
from saealib.exceptions import ConfigurationError, ValidationError

if TYPE_CHECKING:
    from saealib.population._population import Population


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
        Value the component returns unchanged with the results.
    plan_state : object
        Portable plan state the component returns unchanged with the results.
    generations : int
        Generations the step advances the run by.  A component that runs
        several generations inside one step reports all of them: a strategy
        that runs ``gen_ctrl`` surrogate generations and one true generation
        per step returns ``gen_ctrl + 1``.  Step 0 counts nothing.
    scores : object
        Acquisition scores the proposal's candidates were ranked by, or
        ``None`` when no acquisition scored them.
    """

    candidates: Population
    plan: EvaluationPlan = field(default_factory=EvaluationPlan)
    predictions: Any = None
    plan_state: Any = None
    generations: int = 1
    scores: Any = None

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
    """Counters of an optimization.

    ``Component.progress`` builds a fresh value on every read, with the
    counters as they stand at that moment.

    Attributes
    ----------
    step : int
        Step number; step 0 runs the optimizer's ``initialize``.
    fe : int
        Rows charged for submitted evaluations, including rows still in flight
        with asynchronous evaluation and rows that arrived earlier in the same
        step when the run refills.
    decision_count : int
        Evaluated plans the run published.
    gen : int
        Finished generations.
    max_fe : int
        Smallest evaluation bound known from the termination and the problem
        chain.  Reading it raises ``ConfigurationError`` with code
        ``unknown_max_fe`` when the bound is unknown.
    ratio : float
        ``min(1, fe / max_fe)``, or ``1`` when ``max_fe`` is 0.  Reading it
        raises ``unknown_max_fe`` when the bound is unknown.
    """

    step: int
    fe: int
    decision_count: int
    gen: int
    _max_fe: int | None = None
    _access_component: Any = field(default=None, compare=False, repr=False)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_access_component"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def __getattribute__(self, name: str) -> Any:
        if name in (
            "step",
            "fe",
            "gen",
            "decision_count",
            "max_fe",
            "ratio",
        ):
            component = object.__getattribute__(self, "_access_component")
            if component is not None:
                from saealib.component.base import _ACTIVE_ROLE

                frame = _ACTIVE_ROLE.get()
                if frame is not None and frame.owns(component):
                    from saealib.component._access import require_read

                    require_read(component, f"progress.{name}")
        return object.__getattribute__(self, name)

    @property
    def max_fe(self) -> int:
        """Return the known evaluation bound, or refuse an unknown one."""
        value = object.__getattribute__(self, "_max_fe")
        if value is None:
            raise ConfigurationError(
                "max_fe is unknown: add max_fe(...) to the termination, set "
                "hard_max_fe on the problem, or pass max_fe= to standalone(...); "
                "declare reads = ('progress.max_fe',) on the component to have "
                "this checked before the run",
                code="unknown_max_fe",
            )
        return value

    @property
    def ratio(self) -> float:
        """Return the share of the evaluation bound already charged."""
        total = object.__getattribute__(self, "_max_fe")
        if total is None:
            raise ConfigurationError(
                "max_fe is unknown: add max_fe(...) to the termination, set "
                "hard_max_fe on the problem, or pass max_fe= to standalone(...); "
                "declare reads = ('progress.max_fe',) on the component to have "
                "this checked before the run",
                code="unknown_max_fe",
            )
        if total == 0:
            return 1.0
        return min(1.0, object.__getattribute__(self, "fe") / total)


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


from saealib.strategy._direct import (
    Direct,
    SteadyState,
)
from saealib.strategy._gb import GenerationBased
from saealib.strategy._ib import IndividualBased
from saealib.strategy._ps import PreSelection
from saealib.strategy.base import OptimizationStrategy

__all__ = [
    "Direct",
    "GenerationBased",
    "IndividualBased",
    "OptimizationStrategy",
    "PreSelection",
    "Progress",
    "Proposal",
    "ProposalResults",
    "SteadyState",
]
