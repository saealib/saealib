"""Individual-based surrogate-assisted optimization strategy."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from saealib.acquisition.base import CompositeAcquisition
from saealib.algorithms.base import _require_role
from saealib.component.parameters import updates
from saealib.diagnostics import ContractPath, Diagnostic
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution.bindings import (
    _feature_encoder_default,
    _feature_encoder_default_diagnostic,
)
from saealib.execution.driving import OptimizationStrategy, Proposal
from saealib.execution.evaluator import EvaluationResult
from saealib.pipeline import ComponentRef, Pipeline
from saealib.policies.evaluation import (
    RatioEvaluation,
    _StrategyRatioPlanner,
    _validate_ratio,
)
from saealib.policies.feedback import MixedFeedback
from saealib.registry import register
from saealib.space.space import _encode_features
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
from saealib.strategies.base import TemplateStrategy
from saealib.strategies.direct import (
    _offspring_for_feedback,
    _require_plan,
    _requires_full_population,
)
from saealib.surrogate.training_set import _require_own_for_driver

if TYPE_CHECKING:
    from saealib.context import OptimizationState
    from saealib.optimizer import ComponentProvider
    from saealib.problem import Problem


def build_ib_template() -> Pipeline:
    """Build the individual-based flow declaration."""
    steps = [
        CountGenerationStage(),
        AskStage(ComponentRef("proposer")),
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
    return Pipeline(name="individual_based", steps=steps)


@register()
class IndividualBasedStrategy(TemplateStrategy):
    """Individual-based strategy with surrogate scoring of every offspring.

    Parameters
    ----------
    evaluation_ratio : float, optional
        Fraction of offspring selected for true objective evaluation.
        Every offspring is passed to ``algorithm.tell()``; candidates without
        true evaluations use their surrogate-predicted objective values.

    Notes
    -----
    Use ``state.archive`` or ``state.pareto_archive`` when only truly
    evaluated solutions are needed. Local surrogate fitting size is
    configured on the :class:`~saealib.surrogate.manager.SurrogateManager`.
    """

    requires_surrogate: bool = True
    feedback_builder = MixedFeedback()
    _node_namespace = ""

    def __init__(self, evaluation_ratio: float = 0.1) -> None:
        self.evaluation_ratio = evaluation_ratio
        super().__init__(build_ib_template())

    def _restore_missing_declaration(self) -> Pipeline:
        return build_ib_template()

    def _restore_generated_node_references(self, declaration: Pipeline) -> None:
        """Individual-based declarations do not cache generated nodes."""
        return None

    @property
    def evaluation_planner(self) -> RatioEvaluation:
        """Return the ratio planner for the current evaluation ratio."""
        return RatioEvaluation(self.evaluation_ratio, sanitize_nonfinite=True)

    def _default_components(self) -> Mapping[str, object]:
        """Return policy components used when their Optimizer slots are empty."""
        return {
            "evaluation_planner": self.evaluation_planner,
            "feedback_builder": self.feedback_builder,
        }

    def _for_driver(
        self,
        *,
        problem: Problem,
        algorithm: Any,
        surrogate_manager: Any,
        acquisition: Any,
        evaluation_planner: Any = None,
        feedback_builder: Any = None,
        feature_encoder: Any = None,
    ) -> _IndividualBasedStrategyComponent:
        """Return this strategy's settings as a driven-run strategy component."""
        _require_own_for_driver(self)
        return _IndividualBasedStrategyComponent(
            evaluation_ratio=self.evaluation_ratio,
            problem=problem,
            algorithm=algorithm,
            surrogate_manager=surrogate_manager,
            acquisition=acquisition,
            evaluation_planner=evaluation_planner,
            feedback_builder=feedback_builder,
            feature_encoder=feature_encoder,
        )

    def build_template(self) -> Pipeline:
        """Return the declaration used to prepare the current flow."""
        return self.declaration

    def step(
        self, ctx: OptimizationState, provider: ComponentProvider
    ) -> OptimizationState:
        """Score each offspring, then evaluate the selected fraction truly.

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


_OWNER = "a driven IndividualBasedStrategy"


def _require_feature_encoder(encoder: Any, owner: str) -> None:
    """Refuse a feature encoder that offers no callable ``encode`` method."""
    if not callable(getattr(encoder, "encode", None)):
        raise ConfigurationError(f"{owner} must provide a callable encode() method")


def _prepare_feature_encoder(
    problem: Problem, feature_encoder: Any
) -> tuple[Any, str | None, str | None, tuple[Diagnostic, ...]]:
    """Return the strategy's feature encoder with provenance and diagnostics."""
    if feature_encoder is not None:
        _require_feature_encoder(feature_encoder, "the strategy feature_encoder")
        return feature_encoder, None, None, ()
    space = problem.space
    service = space.services.get("FeatureEncoder")
    if service is not None:
        _require_feature_encoder(service, "the SearchSpace FeatureEncoder")
        return service, None, None, ()
    default = _feature_encoder_default(space)
    if default is None:
        raise ConfigurationError(
            f"no FeatureEncoder is configured for {type(space).__name__} and "
            "the space has no framework default; provide a FeatureEncoder on "
            "the strategy or the search space"
        )
    encoder, reason = default
    source = "framework default"
    diagnostic = _feature_encoder_default_diagnostic(
        space,
        encoder,
        source=source,
        reason=reason,
        path=ContractPath(components=("strategy", "feature_encoder")),
    )
    return encoder, source, reason, (diagnostic,)


def _with_problem_direction(acquisition: Any, problem: Problem) -> Any:
    """Return ``acquisition`` with the problem direction filled, on a copy."""
    if isinstance(acquisition, CompositeAcquisition):
        children = {
            name: _with_problem_direction(child, problem)
            for name, child in acquisition.acquisitions.items()
        }
        if all(
            children[name] is child for name, child in acquisition.acquisitions.items()
        ):
            return acquisition
        copied = copy.copy(acquisition)
        copied.acquisitions = children
        return copied
    if (
        getattr(acquisition, "direction_sensitive", True)
        and getattr(acquisition, "direction", None) is None
    ):
        copied = copy.copy(acquisition)
        copied.direction = problem.direction
        return copied
    return acquisition


def _apply_completed_results(
    *,
    owner: str,
    algorithm: Any,
    feedback_builder: Any,
    results: Any,
    population: Any,
    comparator: Any,
) -> bool:
    """Apply a final delivery's feedback to ``population``; return ``results.final``."""
    if comparator is None:
        raise ConfigurationError(
            f"{owner} selects its survivors with the root's comparator, "
            "and the run holds none"
        )
    if not results.final:
        return False
    candidates = results.candidates
    ids = np.asarray(candidates.get_array("id"), dtype=np.int64)
    rows = np.flatnonzero(np.asarray(results.evaluated, dtype=bool))
    evaluation = None
    if len(rows):
        evaluation = EvaluationResult(
            candidates.get_array("f")[rows],
            candidates.get_array("g")[rows],
            candidates.get_array("cv")[rows],
            candidate_ids=ids[rows],
        )
    feedback = feedback_builder.build(
        candidates,
        results.predictions,
        evaluation,
        ids[rows],
        population=population,
        comparator=comparator,
    )
    if len(feedback.candidate_ids):
        offspring = _offspring_for_feedback(
            candidates, ids, np.arange(len(ids)), feedback
        )
        if not (
            _requires_full_population(algorithm)
            and len(feedback.candidate_ids) != len(candidates)
        ):
            algorithm.tell(population, offspring, feedback, comparator=comparator)
    return True


class _ScoredStrategyComponent(OptimizationStrategy):
    """Shared predict-plan-tell base for scored driven strategies."""

    _owner: str = ""
    requires_surrogate: bool = True
    _required_children: tuple[str, ...] = (
        "algorithm",
        "surrogate_manager",
        "acquisition",
        "evaluation_planner",
        "feedback_builder",
    )

    def __init__(
        self,
        *,
        problem: Problem,
        algorithm: Any,
        surrogate_manager: Any,
        acquisition: Any,
        evaluation_planner: Any,
        feedback_builder: Any,
        feature_encoder: Any = None,
    ) -> None:
        owner = self._owner
        self.algorithm: Any = _require_role(algorithm, "algorithm", owner=owner)
        self.surrogate_manager: Any = _require_role(
            surrogate_manager, "surrogate_manager", owner=owner
        )
        self.acquisition: Any = _with_problem_direction(
            _require_role(acquisition, "acquisition", owner=owner), problem
        )
        self.evaluation_planner: Any = _require_role(
            evaluation_planner, "evaluation_planner", owner=owner
        )
        self.feedback_builder: Any = _require_role(
            feedback_builder, "feedback", owner=owner
        )
        (
            self.feature_encoder,
            self.feature_encoder_source,
            self.feature_encoder_reason,
            self.preparation_diagnostics,
        ) = _prepare_feature_encoder(problem, feature_encoder)

    def _candidate_count(self, population: Any) -> int:
        raise NotImplementedError

    def _plan(self, candidates: Any, acquisition_result: Any, limit: int | None) -> Any:
        raise NotImplementedError

    def propose(
        self,
        population: Any,
        archive: Any,
        *,
        progress: Any,
        limit: int | None,
        comparator: Any = None,
    ) -> Proposal:
        if comparator is None:
            raise ConfigurationError(
                f"{self._owner} ranks its survivors with the root's comparator, "
                "and the run holds none"
            )
        if not len(population):
            return Proposal(candidates=population.empty_like(capacity=0), generations=0)
        target = self._candidate_count(population)
        candidates = self.algorithm.ask(
            population, archive, n_offspring=target, comparator=comparator
        )
        if not len(candidates):
            return Proposal(candidates=candidates, generations=0)
        if _requires_full_population(self.algorithm) and len(candidates) != len(
            population
        ):
            raise ValidationError(
                "an algorithm that updates every row of the working population "
                "needs one candidate per row, and its proposal carries "
                f"{len(candidates)} for {len(population)} rows"
            )
        candidates_x = _encode_features(
            self.problem.space, candidates.genomes, self.feature_encoder
        )
        prediction = self.surrogate_manager.predict(
            candidates_x,
            archive,
            refit=True,
            population=population,
            comparator=comparator,
            feature_encoder=self.feature_encoder,
            progress=progress,
        )
        acquisition_result = self.acquisition.evaluate(
            candidates_x, prediction, archive, progress=progress
        )
        plan = self._plan(candidates, acquisition_result, limit)
        _require_plan(plan, limit)
        return Proposal(
            candidates=candidates,
            plan=plan,
            predictions=prediction,
            generations=1,
            scores=acquisition_result.scores,
        )

    def apply_results(
        self,
        results: Any,
        population: Any,
        archive: Any,
        *,
        progress: Any,
        comparator: Any = None,
    ) -> None:
        if _apply_completed_results(
            owner=self._owner,
            algorithm=self.algorithm,
            feedback_builder=self.feedback_builder,
            results=results,
            population=population,
            comparator=comparator,
        ):
            self.surrogate_manager.on_generation_end(progress.gen + 1, archive)


class _IndividualBasedStrategyComponent(_ScoredStrategyComponent):
    """Individual-based strategy of a driven run: predict, plan, tell."""

    _owner = _OWNER

    def __init__(
        self,
        *,
        evaluation_ratio: float,
        problem: Problem,
        algorithm: Any,
        surrogate_manager: Any,
        acquisition: Any,
        evaluation_planner: Any = None,
        feedback_builder: Any = None,
        feature_encoder: Any = None,
    ) -> None:
        self.evaluation_ratio = _validate_ratio(evaluation_ratio)
        provenance: list[tuple[str, str, str, int]] = []
        if evaluation_planner is None:
            evaluation_planner = _StrategyRatioPlanner(
                self.evaluation_ratio, sanitize_nonfinite=True
            )
            provenance.append(
                (
                    "evaluation_planner",
                    "framework default",
                    "RatioEvaluation is the default evaluation planner for "
                    "IndividualBasedStrategy.",
                    id(evaluation_planner),
                )
            )
        if feedback_builder is None:
            feedback_builder = MixedFeedback()
            provenance.append(
                (
                    "feedback_builder",
                    "framework default",
                    "MixedFeedback is the default feedback builder for "
                    "IndividualBasedStrategy.",
                    id(feedback_builder),
                )
            )
        super().__init__(
            problem=problem,
            algorithm=algorithm,
            surrogate_manager=surrogate_manager,
            acquisition=acquisition,
            evaluation_planner=evaluation_planner,
            feedback_builder=feedback_builder,
            feature_encoder=feature_encoder,
        )
        if provenance:
            self._default_component_provenance = tuple(provenance)

    @updates("evaluation_ratio")
    def _change_evaluation_ratio(self, evaluation_ratio: float) -> None:
        self.evaluation_ratio = _validate_ratio(evaluation_ratio)

    def _candidate_count(self, population: Any) -> int:
        return len(population)

    def _plan(self, candidates: Any, acquisition_result: Any, limit: int | None) -> Any:
        if isinstance(self.evaluation_planner, _StrategyRatioPlanner):
            return self.evaluation_planner.plan(
                candidates,
                acquisition_result,
                ratio=self.evaluation_ratio,
                limit=limit,
            )
        return self.evaluation_planner.plan(candidates, acquisition_result)
