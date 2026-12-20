"""Pre-selection surrogate-assisted optimization strategy."""

from __future__ import annotations

from typing import Any

import numpy as np

from saealib.component.parameters import updates
from saealib.exceptions import ValidationError
from saealib.policies.evaluation import _StrategyTopKPlanner
from saealib.policies.feedback import TrueOnlyFeedback
from saealib.registry import register
from saealib.strategies.ib import _ScoredStrategyComponent

_OWNER = "a driven PreSelectionStrategy"


def _validate_positive_int(value: Any, name: str) -> int:
    """Return ``value`` as a positive integer count."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValidationError(f"{name} must be a positive integer")
    count = int(value)
    if count < 1:
        raise ValidationError(f"{name} must be a positive integer")
    return count


@register()
class PreSelectionStrategy(_ScoredStrategyComponent):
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

    def __init__(
        self,
        n_candidates: int,
        n_select: int,
        *,
        algorithm: Any = None,
        surrogate_manager: Any = None,
        acquisition: Any = None,
        evaluation_planner: Any = None,
        feedback_builder: Any = None,
        feature_encoder: Any = None,
    ) -> None:
        self.n_candidates = _validate_positive_int(n_candidates, "n_candidates")
        self.n_select = _validate_positive_int(n_select, "n_select")
        provenance: list[tuple[str, str, str, int]] = []
        if evaluation_planner is None:
            evaluation_planner = _StrategyTopKPlanner(
                min(self.n_select, self.n_candidates), sanitize_nonfinite=True
            )
            provenance.append(
                (
                    "evaluation_planner",
                    "framework default",
                    "TopKEvaluation is the default evaluation planner for "
                    "PreSelectionStrategy.",
                    id(evaluation_planner),
                )
            )
        if feedback_builder is None:
            feedback_builder = TrueOnlyFeedback()
            provenance.append(
                (
                    "feedback_builder",
                    "framework default",
                    "TrueOnlyFeedback is the default feedback builder for "
                    "PreSelectionStrategy.",
                    id(feedback_builder),
                )
            )
        super().__init__(
            algorithm=algorithm,
            surrogate_manager=surrogate_manager,
            acquisition=acquisition,
            evaluation_planner=evaluation_planner,
            feedback_builder=feedback_builder,
            feature_encoder=feature_encoder,
        )
        if provenance:
            self._default_component_provenance = tuple(provenance)

    @updates("n_candidates", "n_select")
    def _change_counts(self, n_candidates: int, n_select: int) -> None:
        candidates = _validate_positive_int(n_candidates, "n_candidates")
        selected = _validate_positive_int(n_select, "n_select")
        self.n_candidates = candidates
        self.n_select = selected

    def _candidate_count(self, population: Any) -> int:
        del population
        return self.n_candidates

    def _plan(self, candidates: Any, acquisition_result: Any, limit: int | None) -> Any:
        if isinstance(self.evaluation_planner, _StrategyTopKPlanner):
            return self.evaluation_planner.plan(
                candidates,
                acquisition_result,
                k=min(self.n_select, len(candidates)),
                limit=limit,
            )
        return self.evaluation_planner.plan(candidates, acquisition_result)
