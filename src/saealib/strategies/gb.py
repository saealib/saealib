"""Generation-based strategy expressed as a flow template.

Each call to ``step`` runs ``gen_ctrl`` surrogate-only generations followed
by one generation of true objective evaluations.  The strategy's flow is a
declaration whose Stages reference components by ``(slot, role)``; only the
inner-loop feedback builder stays a Stage-local explicit component, so it
never competes with the shared ``feedback_builder`` slot.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from saealib._observations import SURROGATE
from saealib.algorithms.base import _require_role
from saealib.component.parameters import updates
from saealib.diagnostics import Diagnostic
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution.driving import _OMITTED, OptimizationStrategy, Proposal
from saealib.pipeline import ComponentRef, Pipeline, PipelineEntry, Repeat
from saealib.policies.evaluation import EvaluateAll, _validate_non_negative_int
from saealib.policies.feedback import (
    MixedFeedback,
    PredictedFeedback,
    TrueOnlyFeedback,
)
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
    SurrogateFitStage,
    SurrogatePredictStage,
    TellStage,
)
from saealib.strategies.base import (
    TemplateStrategy,
    _driver_children,
    _driver_kwargs,
)
from saealib.strategies.direct import (
    _offspring_for_feedback,
    _require_plan,
    _requires_full_population,
)
from saealib.strategies.ib import (
    _apply_completed_results,
    _feature_encoder_diagnostics,
    _select_feature_encoder,
)
from saealib.surrogate.training_set import _require_own_for_driver

if TYPE_CHECKING:
    from saealib.context import OptimizationState
    from saealib.optimizer import ComponentProvider
    from saealib.problem.view import ProblemView


def build_gb_template(gen_ctrl: int) -> Pipeline:
    """Build the generation-based flow declaration for ``gen_ctrl``.

    The declaration holds :class:`~saealib.pipeline.ComponentRef` references
    only.  The ``PredictedFeedback`` of the surrogate-only inner loop is a
    Stage-local explicit component; it never competes with the shared
    ``feedback_builder`` slot.
    """
    surrogate_generation = Pipeline(
        name="surrogate_generation",
        steps=[
            CountGenerationStage(),
            AskStage(ComponentRef("proposer")),
            SurrogatePredictStage(ComponentRef("predictor"), refit=False),
            AcquisitionStage(ComponentRef("acquisition")),
            FeedbackStage(PredictedFeedback()),
            TellStage(ComponentRef("feedback_consumer"), channel=SURROGATE),
        ],
    )
    true_generation = Pipeline(
        name="true_generation",
        steps=[
            CountGenerationStage(),
            AskStage(ComponentRef("proposer")),
            EvaluationPlanStage(ComponentRef("evaluation_planner")),
            EvaluationSubmitStage(ComponentRef("evaluator")),
            EvaluationCollectStage(ComponentRef("evaluator")),
            EvaluationApplyStage(),
            ArchiveUpdateStage(),
            FeedbackStage(ComponentRef("feedback_builder")),
            TellStage(ComponentRef("feedback_consumer")),
            EvaluationAcknowledgeStage(ComponentRef("evaluator")),
        ],
    )
    steps: list[PipelineEntry] = []
    if gen_ctrl:
        steps.extend(
            (
                SurrogateFitStage(ComponentRef("fitter")),
                Repeat(
                    surrogate_generation,
                    count=gen_ctrl,
                    name="surrogate_generations",
                ),
            )
        )
    steps.append(true_generation)
    return Pipeline(name="generation_based", steps=steps)


@register()
class GenerationBasedStrategy(TemplateStrategy):
    """Generation-based strategy.

    Parameters
    ----------
    gen_ctrl : int
        Number of surrogate-only generations executed inside each :meth:`step`
        call before one generation of true objective evaluation.
    """

    feedback_builder = MixedFeedback()
    true_feedback_builder = TrueOnlyFeedback()

    def _for_driver(
        self,
        *,
        algorithm: Any = _OMITTED,
        surrogate_manager: Any = _OMITTED,
        acquisition: Any = _OMITTED,
        evaluation_planner: Any = _OMITTED,
        feedback_builder: Any = _OMITTED,
        feature_encoder: Any = _OMITTED,
    ) -> _GenerationBasedStrategyComponent:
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
        return _GenerationBasedStrategyComponent(
            gen_ctrl=self.gen_ctrl,
            **values,
        )

    def _default_components(self) -> Mapping[str, object]:
        """Slot defaults when the Optimizer leaves them empty.

        The shared true-generation flow resolves ``feedback_builder`` from
        ``true_feedback_builder``; the strategy's ``feedback_builder`` stays
        a bundled class default and the inner loop's ``PredictedFeedback``
        remains a Stage-local explicit component.
        """
        return {
            "evaluation_planner": self.evaluation_planner,
            "feedback_builder": self.true_feedback_builder,
        }

    def snapshot_bindings(self, provider: ComponentProvider) -> dict[str, object]:
        """Keep the true-generation policy for compatibility providers."""
        bindings = super().snapshot_bindings(provider)
        if getattr(provider, "_component_resolution", None) is None and not getattr(
            provider, "feedback_builder_explicit", False
        ):
            bindings["feedback_builder"] = self.true_feedback_builder
        return bindings

    def __init__(self, gen_ctrl: int, **children: Any) -> None:
        self.gen_ctrl = gen_ctrl
        self.children = _driver_children(
            type(self).__name__, self._DRIVER_CHILD_NAMES, children
        )
        super().__init__(build_gb_template(gen_ctrl))
        self._built_with_surrogate_generations = gen_ctrl > 0
        self._generated_repeat = (
            self.declaration.find("surrogate_generations")
            if self._built_with_surrogate_generations
            else None
        )

    def _restore_missing_declaration(self) -> Pipeline:
        return build_gb_template(int(getattr(self, "gen_ctrl")))

    def _restore_generated_node_references(self, declaration: Pipeline) -> None:
        try:
            generated_repeat = declaration.find("surrogate_generations")
        except KeyError:
            generated_repeat = None
        self.__dict__.setdefault(
            "_built_with_surrogate_generations", generated_repeat is not None
        )
        self.__dict__.setdefault("_generated_repeat", generated_repeat)

    def build_template(self) -> Pipeline:
        """Return the declaration with the current surrogate loop count."""
        wants_surrogates = self.gen_ctrl > 0
        if wants_surrogates == self._built_with_surrogate_generations:
            if wants_surrogates and isinstance(self._generated_repeat, Repeat):
                self._generated_repeat.count = self.gen_ctrl
            return self.declaration

        true_generation = self.declaration.steps[-1]
        if wants_surrogates:
            declaration = build_gb_template(self.gen_ctrl)
            declaration.replace("true_generation", true_generation)
            self.declaration = declaration
            self._generated_repeat = self.declaration.find("surrogate_generations")
        else:
            self.declaration.steps[:] = [true_generation]
            self._generated_repeat = None
        self._built_with_surrogate_generations = wants_surrogates
        return self.declaration

    def step(
        self, ctx: OptimizationState, provider: ComponentProvider
    ) -> OptimizationState:
        """Run ``gen_ctrl`` surrogate-only generations, then one true-evaluation step.

        Rebuilds the pipeline each call so component/parameter changes take
        effect immediately.

        Parameters
        ----------
        ctx : OptimizationState
            Current optimization context.
        provider : ComponentProvider
            Component provider.
        """
        return super().step(ctx, provider)


_OWNER = "a driven GenerationBasedStrategy"
_EMPTY_IDS = np.empty(0, dtype=np.int64)


class _GenerationBasedStrategyComponent(OptimizationStrategy):
    """Generation-based strategy of a driven run with surrogate inner generations."""

    _required_children: tuple[str, ...] = (
        "algorithm",
        "evaluation_planner",
        "feedback_builder",
    )

    def __init__(
        self,
        *,
        gen_ctrl: int,
        algorithm: Any,
        surrogate_manager: Any = None,
        acquisition: Any = None,
        evaluation_planner: Any = None,
        feedback_builder: Any = None,
        feature_encoder: Any = None,
    ) -> None:
        self.gen_ctrl = _validate_non_negative_int(gen_ctrl, "gen_ctrl")
        self.requires_surrogate = self.gen_ctrl > 0
        self.algorithm: Any = _require_role(algorithm, "algorithm", owner=_OWNER)
        self.surrogate_manager: Any = (
            None
            if surrogate_manager is None
            else _require_role(surrogate_manager, "surrogate_manager", owner=_OWNER)
        )
        self.acquisition: Any = (
            None
            if acquisition is None
            else _require_role(acquisition, "acquisition", owner=_OWNER)
        )
        provenance: list[tuple[str, str, str, int]] = []
        if evaluation_planner is None:
            evaluation_planner = EvaluateAll()._for_driver()
            provenance.append(
                (
                    "evaluation_planner",
                    "framework default",
                    "EvaluateAll is the default evaluation planner for "
                    "GenerationBasedStrategy.",
                    id(evaluation_planner),
                )
            )
        else:
            evaluation_planner = _require_role(
                evaluation_planner, "evaluation_planner", owner=_OWNER
            )
        if feedback_builder is None:
            feedback_builder = TrueOnlyFeedback()
            provenance.append(
                (
                    "feedback_builder",
                    "framework default",
                    "TrueOnlyFeedback is the default feedback builder for "
                    "GenerationBasedStrategy.",
                    id(feedback_builder),
                )
            )
        else:
            feedback_builder = _require_role(feedback_builder, "feedback", owner=_OWNER)
        self.evaluation_planner: Any = evaluation_planner
        self.feedback_builder: Any = feedback_builder
        if provenance:
            self._default_component_provenance = tuple(provenance)
        self.feature_encoder = feature_encoder
        if self.gen_ctrl > 0:
            self._require_surrogate_ready()

    def check_problem(
        self, problem: ProblemView, population_size: int | None
    ) -> tuple[Diagnostic, ...]:
        """Return the feature-encoder diagnostics for ``problem``."""
        del population_size
        if self.surrogate_manager is None and self.feature_encoder is None:
            return ()
        return _feature_encoder_diagnostics(problem, self.feature_encoder)

    def _require_surrogate_ready(self) -> None:
        if self.surrogate_manager is None:
            raise ConfigurationError(
                f"{_OWNER} with gen_ctrl > 0 requires a surrogate_manager"
            )
        if self.acquisition is None:
            raise ConfigurationError(
                f"{_OWNER} with gen_ctrl > 0 requires an acquisition"
            )

    @updates("gen_ctrl")
    def _change_gen_ctrl(self, gen_ctrl: int) -> None:
        count = _validate_non_negative_int(gen_ctrl, "gen_ctrl")
        if count > 0:
            self._require_surrogate_ready()
        self.gen_ctrl = count
        self.requires_surrogate = count > 0

    def propose(
        self,
        population: Any,
        archive: Any,
        *,
        progress: Any,
        limit: int | None,
        comparator: Any = None,
    ) -> Proposal:
        """Run the surrogate-only generations, then propose the true generation."""
        if comparator is None:
            raise ConfigurationError(
                f"{_OWNER} ranks its survivors with the root's comparator, "
                "and the run holds none"
            )
        full = _requires_full_population(self.algorithm)
        target = len(population) if limit is None else min(len(population), limit)
        if full and limit is not None and limit < len(population):
            target = 0
        if target == 0:
            return Proposal(candidates=population.empty_like(capacity=0), generations=0)

        if self.gen_ctrl > 0:
            self._require_surrogate_ready()
            feature_encoder, _ = _select_feature_encoder(
                self.problem.space, self.feature_encoder
            )
            self.surrogate_manager.fit(
                archive,
                population=population,
                comparator=comparator,
                feature_encoder=feature_encoder,
                progress=progress,
            )
            inner_builder = PredictedFeedback()
            for offset in range(1, self.gen_ctrl + 1):
                inner_progress = replace(progress, gen=progress.gen + offset)
                inner_candidates = self.algorithm.ask(
                    population,
                    archive,
                    n_offspring=len(population),
                    comparator=comparator,
                )
                if not len(inner_candidates):
                    continue
                if full and len(inner_candidates) != len(population):
                    raise ValidationError(
                        "an algorithm that updates every row of the working "
                        "population needs one candidate per row, and its proposal "
                        f"carries {len(inner_candidates)} for {len(population)} rows"
                    )
                inner_x = _encode_features(
                    self.problem.space, inner_candidates.genomes, feature_encoder
                )
                inner_pred = self.surrogate_manager.predict(
                    inner_x,
                    archive,
                    refit=False,
                    population=population,
                    comparator=comparator,
                    feature_encoder=feature_encoder,
                    progress=inner_progress,
                )
                self.acquisition.evaluate(
                    inner_x, inner_pred, archive, progress=inner_progress
                )
                inner_feedback = inner_builder.build(
                    inner_candidates,
                    inner_pred,
                    None,
                    _EMPTY_IDS,
                    population=population,
                    comparator=comparator,
                )
                inner_ids = np.asarray(inner_candidates.get_array("id"), dtype=np.int64)
                inner_offspring = _offspring_for_feedback(
                    inner_candidates,
                    inner_ids,
                    np.arange(len(inner_ids)),
                    inner_feedback,
                )
                self.algorithm.tell(
                    population, inner_offspring, inner_feedback, comparator=comparator
                )

        candidates = self.algorithm.ask(
            population, archive, n_offspring=target, comparator=comparator
        )
        if not len(candidates):
            return Proposal(candidates=candidates, generations=0)
        if full and len(candidates) != len(population):
            raise ValidationError(
                "an algorithm that updates every row of the working population "
                "needs one candidate per row, and its proposal carries "
                f"{len(candidates)} for {len(population)} rows"
            )
        plan = self.evaluation_planner.plan(candidates, None)
        _require_plan(
            plan,
            limit,
            ids=np.asarray(candidates.get_array("id"), dtype=np.int64)
            if full
            else None,
        )
        return Proposal(
            candidates=candidates,
            plan=plan,
            predictions=None,
            generations=self.gen_ctrl + 1,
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
        """Feed the final true-generation delivery back and close the generation."""
        if (
            _apply_completed_results(
                owner=_OWNER,
                algorithm=self.algorithm,
                feedback_builder=self.feedback_builder,
                results=results,
                population=population,
                comparator=comparator,
            )
            and self.surrogate_manager is not None
        ):
            self.surrogate_manager.on_generation_end(
                progress.gen + self.gen_ctrl + 1, archive
            )
