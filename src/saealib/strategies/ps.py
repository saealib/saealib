"""Pre-selection surrogate-assisted optimization strategy."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from saealib.component.parameters import updates
from saealib.exceptions import ValidationError
from saealib.execution.driving import _OMITTED
from saealib.pipeline import ComponentRef, Pipeline
from saealib.policies.evaluation import TopKEvaluation, _StrategyTopKPlanner
from saealib.policies.feedback import TrueOnlyFeedback
from saealib.registry import register
from saealib.stages import (
    AcquisitionStage,
    ArchiveUpdateStage,
    AskStage,
    CountGenerationStage,
    EvaluationAcknowledgeStage,
    EvaluationApplyStage,
    EvaluationCollectStage,
    EvaluationPlanStage,
    EvaluationSubmitStage,
    FeedbackStage,
    SurrogatePredictStage,
    TellStage,
)
from saealib.strategies.base import (
    TemplateStrategy,
    _driver_children,
    _driver_kwargs,
)
from saealib.strategies.ib import _ScoredStrategyComponent
from saealib.surrogate.training_set import _require_own_for_driver

if TYPE_CHECKING:
    from saealib.context import OptimizationState
    from saealib.optimizer import ComponentProvider


def build_ps_template(n_candidates: int) -> Pipeline:
    """Build the pre-selection flow declaration for *n_candidates*."""
    steps = [
        CountGenerationStage(),
        AskStage(ComponentRef("proposer"), n_offspring=n_candidates),
        SurrogatePredictStage(ComponentRef("predictor")),
        AcquisitionStage(ComponentRef("acquisition")),
        EvaluationPlanStage(ComponentRef("evaluation_planner")),
        EvaluationSubmitStage(ComponentRef("evaluator")),
        EvaluationCollectStage(ComponentRef("evaluator")),
        EvaluationApplyStage(),
        ArchiveUpdateStage(),
        FeedbackStage(ComponentRef("feedback_builder")),
        TellStage(ComponentRef("feedback_consumer")),
        EvaluationAcknowledgeStage(ComponentRef("evaluator")),
    ]
    for stage in steps:
        stage.execution_boundary = "state"
    return Pipeline(name="pre_selection", steps=steps)


@register()
class PreSelectionStrategy(TemplateStrategy):
    """Generate a candidate pool and truly evaluate its top-scoring members.

    Parameters
    ----------
    n_candidates : int
        Number of candidates to generate and score with the surrogate.
    n_select : int
        Number of top-scoring candidates to evaluate with the true objective.
    """

    requires_surrogate: bool = True  # ty: ignore[incompatible-mutable-override]
    feedback_builder = TrueOnlyFeedback()
    _node_namespace = ""

    def __init__(self, n_candidates: int, n_select: int, **children: Any) -> None:
        self.n_candidates = n_candidates
        self.n_select = n_select
        self.children = _driver_children(
            type(self).__name__, self._DRIVER_CHILD_NAMES, children
        )
        super().__init__(build_ps_template(n_candidates))
        self._generated_ask = self.declaration.find("ask")

    def _restore_missing_declaration(self) -> Pipeline:
        return build_ps_template(int(getattr(self, "n_candidates")))

    def _restore_generated_node_references(self, declaration: Pipeline) -> None:
        self.__dict__.setdefault("_generated_ask", declaration.find("ask"))

    @property
    def evaluation_planner(self) -> TopKEvaluation:  # ty: ignore[incompatible-property-override]
        """Return the top-k planner for the current candidate counts."""
        return TopKEvaluation(
            min(self.n_select, self.n_candidates), sanitize_nonfinite=True
        )

    def _default_components(self) -> Mapping[str, object]:
        """Return policy components used when their Optimizer slots are empty."""
        return {
            "evaluation_planner": self.evaluation_planner,
            "feedback_builder": self.feedback_builder,
        }

    def _for_driver(
        self,
        *,
        algorithm: Any = _OMITTED,
        surrogate_manager: Any = _OMITTED,
        acquisition: Any = _OMITTED,
        evaluation_planner: Any = _OMITTED,
        feedback_builder: Any = _OMITTED,
        feature_encoder: Any = _OMITTED,
    ) -> _PreSelectionStrategyComponent:
        """Return this strategy's settings as a driven-run strategy component."""
        _require_own_for_driver(self)
        values = _driver_kwargs(
            self.children,
            {
                "algorithm": algorithm,
                "surrogate_manager": surrogate_manager,
                "acquisition": acquisition,
                "evaluation_planner": evaluation_planner,
                "feedback_builder": feedback_builder,
                "feature_encoder": feature_encoder,
            },
            _OMITTED,
        )
        return _PreSelectionStrategyComponent(
            n_candidates=self.n_candidates,
            n_select=self.n_select,
            **values,
        )

    def build_template(self) -> Pipeline:
        """Return the declaration with the current candidate count."""
        if isinstance(self._generated_ask, AskStage):
            self._generated_ask._set_n_offspring(self.n_candidates)
        return self.declaration

    def step(
        self, ctx: OptimizationState, provider: ComponentProvider
    ) -> OptimizationState:
        """Generate a candidate pool, then evaluate its selected members truly.

        Parameters
        ----------
        ctx : OptimizationState
            Current optimization context.
        provider : ComponentProvider
            Component provider.

        Returns
        -------
        OptimizationState
            Updated state after one generation step.
        """
        return super().step(ctx, provider)


_OWNER = "a driven PreSelectionStrategy"


def _validate_positive_int(value: Any, name: str) -> int:
    """Return ``value`` as a positive integer count."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValidationError(f"{name} must be a positive integer")
    count = int(value)
    if count < 1:
        raise ValidationError(f"{name} must be a positive integer")
    return count


class _PreSelectionStrategyComponent(_ScoredStrategyComponent):
    """Pre-selection strategy of a driven run: screen candidates, evaluate top."""

    _owner = _OWNER

    def __init__(
        self,
        *,
        n_candidates: int,
        n_select: int,
        algorithm: Any,
        surrogate_manager: Any,
        acquisition: Any,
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
