"""Pre-selection surrogate-assisted optimization strategy."""

from __future__ import annotations

from typing import Any

from saealib._argument_checks import _positive_int
from saealib._public_module import _publish_public_module
from saealib.component.parameters import updates
from saealib.evaluation_planner import _StrategyTopKPlanner
from saealib.feedback import TrueOnly
from saealib.registry import register
from saealib.strategy._ib import _ScoredStrategyComponent

_OWNER = "a driven strategy.PreSelection"


@register("strategy.PreSelection")
class PreSelection(_ScoredStrategyComponent):
    """Generate a candidate pool and truly evaluate its top-scoring members.

    Parameters
    ----------
    n_candidates : int
        Number of candidates to generate and score with the surrogate.
    n_select : int
        Number of top-scoring candidates to evaluate with the true objective.
    """

    _owner = _OWNER
    requires_surrogate: bool = True
    _node_namespace = ""
    reads = ("progress.gen",)

    def __init__(
        self,
        n_candidates: int,
        n_select: int,
        *,
        algorithm: Any = None,
        surrogate_manager: Any = None,
        acquisition: Any = None,
        evaluation_planner: Any = None,
        feedback: Any = None,
        feature_encoder: Any = None,
    ) -> None:
        self.n_candidates = _positive_int("n_candidates", n_candidates)
        self.n_select = _positive_int("n_select", n_select)
        provenance: list[tuple[str, str, str, int]] = []
        if evaluation_planner is None:
            evaluation_planner = _StrategyTopKPlanner(
                min(self.n_select, self.n_candidates), sanitize_nonfinite=True
            )
            provenance.append(
                (
                    "evaluation_planner",
                    "framework default",
                    "evaluation_planner.TopK "
                    "is the default evaluation planner for strategy.PreSelection.",
                    id(evaluation_planner),
                )
            )
        if feedback is None:
            feedback = TrueOnly()
            provenance.append(
                (
                    "feedback",
                    "framework default",
                    "feedback.TrueOnly "
                    "is the default feedback builder for strategy.PreSelection.",
                    id(feedback),
                )
            )
        super().__init__(
            algorithm=algorithm,
            surrogate_manager=surrogate_manager,
            acquisition=acquisition,
            evaluation_planner=evaluation_planner,
            feedback=feedback,
            feature_encoder=feature_encoder,
        )
        if provenance:
            self._default_component_provenance = tuple(provenance)

    @updates("n_candidates", "n_select")
    def _change_counts(self, n_candidates: int, n_select: int) -> None:
        candidates = _positive_int("n_candidates", n_candidates)
        selected = _positive_int("n_select", n_select)
        self.n_candidates = candidates
        self.n_select = selected

    def _candidate_count(self, population: Any) -> int:
        del population
        return self.n_candidates

    def _plan(self, candidates: Any, acquisition_result: Any) -> Any:
        planner = self.evaluation_planner
        if isinstance(planner, _StrategyTopKPlanner):
            return planner.plan(
                candidates,
                acquisition_result,
                k=min(self.n_select, len(candidates)),
            )
        return planner.plan(candidates, acquisition_result)


_publish_public_module("saealib.strategy", [PreSelection])
