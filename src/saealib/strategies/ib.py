"""Individual-based surrogate-assisted optimization strategy."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from saealib._argument_checks import _probability
from saealib.acquisition.base import _reading
from saealib.algorithms.base import _require_role
from saealib.component.parameters import updates
from saealib.diagnostics import ContractPath, Diagnostic
from saealib.evaluators import EvaluationResult
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution._bindings import (
    _feature_encoder_default,
    _feature_encoder_default_diagnostic,
)
from saealib.execution.driving import Proposal
from saealib.feedback import (
    ComparatorWorstFallback,
    FeedbackResult,
    MixedFeedback,
    TrueOnlyFeedback,
)
from saealib.planning import (
    RatioEvaluation,
    TopKEvaluation,
    _bounded_bundled_planner,
    _StrategyRatioPlanner,
    select_ratio,
)
from saealib.registry import register
from saealib.space.space import _encode_features
from saealib.strategies._predicted_constraints import _with_predicted_constraints
from saealib.strategies.base import OptimizationStrategy
from saealib.strategies.direct import (
    _require_plan,
    _requires_full_population,
    _tell_algorithm,
    _with_candidate_cv,
)
from saealib.surrogate._prediction_meaning import _channel_read
from saealib.surrogate.manager import _predicted
from saealib.surrogate.prediction import _objective_values_only, _reading_channel
from saealib.surrogate.training_set import _archive_like_candidates

if TYPE_CHECKING:
    from saealib.problem import Problem
    from saealib.problem.view import ProblemView

_OWNER = "a driven IndividualBasedStrategy"


def _require_feature_encoder(encoder: Any, owner: str) -> None:
    """Refuse a feature encoder that offers no callable ``encode`` method."""
    if not callable(getattr(encoder, "encode", None)):
        raise ConfigurationError(
            f"{owner} must provide a callable encode() method",
            code="component_protocol_mismatch",
        )


def _select_feature_encoder(space: Any, feature_encoder: Any) -> tuple[Any, str | None]:
    """Return the feature encoder and the framework-default reason, if any."""
    if feature_encoder is not None:
        _require_feature_encoder(feature_encoder, "the strategy feature_encoder")
        return feature_encoder, None
    service = space.services.get("FeatureEncoder")
    if service is not None:
        _require_feature_encoder(service, "the SearchSpace FeatureEncoder")
        return service, None
    default = _feature_encoder_default(space)
    if default is None:
        raise ConfigurationError(
            f"no FeatureEncoder is configured for {type(space).__name__} and "
            "the space has no framework default; provide a FeatureEncoder on "
            "the strategy or the search space",
            code="unresolved_service",
        )
    encoder, reason = default
    return encoder, reason


def _feature_encoder_diagnostics(
    problem: Problem | ProblemView, feature_encoder: Any
) -> tuple[Diagnostic, ...]:
    """Return the default-encoder diagnostic for ``problem``."""
    encoder, reason = _select_feature_encoder(problem.space, feature_encoder)
    if reason is None:
        return ()
    return (
        _feature_encoder_default_diagnostic(
            problem.space,
            encoder,
            source="framework default",
            reason=reason,
            path=ContractPath(components=("feature_encoder",)),
        ),
    )


def _without_valueless_rows(feedback: FeedbackResult) -> FeedbackResult:
    """Drop the rows that were not evaluated and hold no finite objective."""
    keep = feedback.evaluated_mask | np.isfinite(feedback.f).all(axis=1)
    if keep.all():
        return feedback
    return FeedbackResult(
        feedback.candidate_ids[keep],
        feedback.f[keep],
        None if feedback.g is None else feedback.g[keep],
        None if feedback.cv is None else feedback.cv[keep],
        feedback.evaluated_mask[keep],
        feedback.source[keep],
        {name: values[keep] for name, values in feedback.artifacts.items()},
    )


def _drops_unevaluated_rows(feedback_builder: Any) -> bool:
    """Return whether rows without a value are known not to reach the algorithm."""
    if type(feedback_builder) is ComparatorWorstFallback:
        return type(feedback_builder.inner) is TrueOnlyFeedback
    return type(feedback_builder) in (MixedFeedback, TrueOnlyFeedback)


def _needs_every_candidate(strategy: Any) -> bool:
    """Return whether ``strategy`` withholds rows that its algorithm insists on."""
    return getattr(
        strategy.algorithm, "allow_partial_tell", True
    ) is False and _drops_unevaluated_rows(strategy.feedback_builder)


def _unevaluated_rows_message(algorithm: Any) -> str:
    name = type(algorithm).__name__
    return (
        f"{name} needs a value for every candidate, but candidates that are not "
        "evaluated get none when the surrogate predicts no objective values. "
        "Evaluate every candidate (evaluation_ratio=1.0 without an evaluation "
        "planner of your own, or EvaluateAll()), pass "
        f"allow_partial_tell=True to {name}, or use "
        "feedback_builder=ComparatorWorstFallback()."
    )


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
            candidate_ids=ids[rows],
        )
    prediction = _objective_values_only(results.predictions)
    feedback = feedback_builder.build(
        candidates,
        prediction,
        evaluation,
        ids[rows],
        population=population,
        comparator=comparator,
    )
    if (
        prediction is not None
        and "objective" not in prediction.channels
        and not _requires_full_population(algorithm)
    ):
        feedback = _without_valueless_rows(feedback)
    feedback = _with_predicted_constraints(
        feedback,
        candidates,
        results.predictions,
        algorithm.problem,
        evaluated_ids=ids[rows],
        population=population,
    )
    feedback = _with_candidate_cv(feedback, candidates)
    _tell_algorithm(
        algorithm,
        population,
        candidates,
        np.arange(len(ids)),
        feedback,
        comparator=comparator,
    )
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
    _single_children: tuple[str, ...] = _required_children
    algorithm: Any
    surrogate_manager: Any
    acquisition: Any
    evaluation_planner: Any
    feedback_builder: Any
    feature_encoder: Any

    def __init__(
        self,
        *,
        algorithm: Any = None,
        surrogate_manager: Any = None,
        acquisition: Any = None,
        evaluation_planner: Any = None,
        feedback_builder: Any = None,
        feature_encoder: Any = None,
    ) -> None:
        owner = self._owner
        self.algorithm = (
            None
            if algorithm is None
            else _require_role(algorithm, "algorithm", owner=owner)
        )
        self.surrogate_manager = (
            None
            if surrogate_manager is None
            else _require_role(surrogate_manager, "surrogate_manager", owner=owner)
        )
        self.acquisition = (
            None
            if acquisition is None
            else _require_role(acquisition, "acquisition", owner=owner)
        )
        self.evaluation_planner = (
            None
            if evaluation_planner is None
            else _require_role(evaluation_planner, "evaluation_planner", owner=owner)
        )
        self.feedback_builder = (
            None
            if feedback_builder is None
            else _require_role(feedback_builder, "feedback", owner=owner)
        )
        self.feature_encoder = feature_encoder

    def check_problem(
        self, problem: ProblemView, population_size: int | None
    ) -> tuple[Diagnostic, ...]:
        """Return the feature-encoder diagnostics for ``problem``."""
        del population_size
        return _feature_encoder_diagnostics(problem, self.feature_encoder)

    def _candidate_count(self, population: Any) -> int:
        raise NotImplementedError

    def _plan(self, candidates: Any, acquisition_result: Any, limit: int | None) -> Any:
        raise NotImplementedError

    def propose(
        self,
        population: Any,
        archive: Any,
        *,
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
        feature_encoder, _ = _select_feature_encoder(
            self.problem.space, self.feature_encoder
        )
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
            self.problem.space, candidates.genomes, feature_encoder
        )
        prediction = _predicted(
            self.surrogate_manager,
            candidates_x,
            archive,
            refit=True,
            population=population,
            comparator=comparator,
            feature_encoder=feature_encoder,
        )
        read = _reading_channel(prediction, _channel_read(self.acquisition))
        with _reading(self.acquisition, read):
            acquisition_result = self.acquisition.evaluate(
                candidates_x,
                read,
                _archive_like_candidates(archive, self.problem.space, feature_encoder),
            )
        plan = self._plan(candidates, acquisition_result, limit)
        _require_plan(plan, limit, owner=f"a driven {type(self).__name__}")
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
            self.surrogate_manager.on_generation_end(self.progress.gen + 1, archive)


@register()
class IndividualBasedStrategy(_ScoredStrategyComponent):
    """Individual-based strategy with surrogate scoring of every offspring.

    Parameters
    ----------
    evaluation_ratio : float, optional
        Fraction of offspring selected for true objective evaluation.
        Every offspring is passed to ``algorithm.tell()``; candidates without
        true evaluations use their surrogate-predicted objective values. A
        surrogate that predicts labels, ranks, or constraint values only
        chooses which offspring to evaluate, and the others are discarded.

    Notes
    -----
    Use ``state.archive`` or ``state.pareto_archive`` when only truly
    evaluated solutions are needed. Local surrogate fitting size is
    configured on the :class:`~saealib.surrogate.manager.SurrogateManager`.
    """

    _owner = _OWNER
    requires_surrogate: bool = True
    _node_namespace = ""

    def __init__(
        self,
        evaluation_ratio: float = 0.1,
        *,
        algorithm: Any = None,
        surrogate_manager: Any = None,
        acquisition: Any = None,
        evaluation_planner: Any = None,
        feedback_builder: Any = None,
        feature_encoder: Any = None,
    ) -> None:
        self.evaluation_ratio = _probability("evaluation_ratio", evaluation_ratio)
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
        self.evaluation_ratio = _probability("evaluation_ratio", evaluation_ratio)

    def propose(
        self,
        population: Any,
        archive: Any,
        *,
        limit: int | None,
        comparator: Any = None,
    ) -> Proposal:
        """Refuse a plan that withholds rows from an algorithm that needs them."""
        proposal = super().propose(
            population, archive, limit=limit, comparator=comparator
        )
        prediction = _objective_values_only(proposal.predictions)
        if (
            prediction is None
            or "objective" in prediction.channels
            or not _needs_every_candidate(self)
        ):
            return proposal
        ids = np.asarray(proposal.candidates.get_array("id")).tolist()
        planned = {
            int(value)
            for request in proposal.plan.requests
            for value in request.candidate_ids
        }
        if planned.issuperset(ids):
            return proposal
        if (
            limit is not None
            and isinstance(self.evaluation_planner, _StrategyRatioPlanner)
            and self._planned_count(len(ids)) == len(ids)
        ):
            # Only the budget keeps the plan from covering every candidate.
            return Proposal(candidates=population.empty_like(capacity=0), generations=0)
        raise ConfigurationError(
            _unevaluated_rows_message(self.algorithm), code="prediction_kind_mismatch"
        )

    def _planned_count(self, n: int) -> int | None:
        """Return how many of ``n`` candidates a bundled planner evaluates."""
        planner = self.evaluation_planner
        if type(planner) is TopKEvaluation:
            return min(planner.k, n)
        if isinstance(planner, _StrategyRatioPlanner):
            ratio = self.evaluation_ratio
        elif type(planner) is RatioEvaluation:
            ratio = planner.ratio
        else:
            return None
        return len(select_ratio(np.zeros(n), ratio))

    def _leaves_candidates_unevaluated(self) -> bool:
        """Return whether the configuration is certain to skip a candidate."""
        fixed_count = getattr(self.algorithm, "_fixed_candidate_count", None)
        count: int | None = None if fixed_count is None else fixed_count()
        if count is None:
            return False
        planned = self._planned_count(count)
        return planned is not None and planned < count

    def _candidate_count(self, population: Any) -> int:
        return len(population)

    def _plan(self, candidates: Any, acquisition_result: Any, limit: int | None) -> Any:
        planner = self.evaluation_planner
        if isinstance(planner, _StrategyRatioPlanner):
            return planner.plan(
                candidates,
                acquisition_result,
                ratio=self.evaluation_ratio,
                limit=limit,
            )
        if _bounded_bundled_planner(planner):
            return planner.plan(candidates, acquisition_result, limit=limit)
        return planner.plan(candidates, acquisition_result)
