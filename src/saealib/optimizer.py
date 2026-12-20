"""Component provider protocol for strategy declarations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from saealib.acquisition.base import AcquisitionFunction
    from saealib.algorithms.base import Algorithm
    from saealib.callback import CallbackManager, Event
    from saealib.execution.evaluator import Evaluator
    from saealib.policies.evaluation import EvaluationPlanner
    from saealib.policies.feedback import FeedbackBuilder
    from saealib.strategies.base import OptimizationStrategy
    from saealib.surrogate.manager import SurrogateManager
    from saealib.termination import Termination


class ComponentProvider(Protocol):
    """Components and run settings consumed by strategy declarations."""

    @property
    def seed(self) -> int | None:
        """Return the master random seed."""

    @property
    def algorithm(self) -> Algorithm:
        """Return the algorithm instance."""

    @property
    def strategy(self) -> OptimizationStrategy:
        """Return the optimization strategy instance."""

    @property
    def surrogate_manager(self) -> SurrogateManager:
        """Return the surrogate manager instance."""

    @property
    def acquisition(self) -> AcquisitionFunction:
        """Return the configured acquisition function."""

    @property
    def evaluation_planner(self) -> EvaluationPlanner | None:
        """Return the evaluation planner."""

    @property
    def feedback_builder(self) -> FeedbackBuilder | None:
        """Return the feedback builder."""

    @property
    def history_channels(self) -> Sequence[str]:
        """Return enabled history channels."""

    @property
    def feedback_builder_explicit(self) -> bool:
        """Return whether the feedback builder was set explicitly."""

    @property
    def history_channels_explicit(self) -> bool:
        """Return whether history channels were set explicitly."""

    @property
    def evaluator(self) -> Evaluator:
        """Return the evaluator instance."""

    @property
    def termination(self) -> Termination:
        """Return the termination condition."""

    @property
    def cbmanager(self) -> CallbackManager:
        """Return the callback manager."""

    def dispatch(self, event: Event) -> None:
        """Dispatch a callback event."""
