"""Run surrogate-only generations followed by a true evaluation generation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from saealib._argument_checks import _non_negative_int
from saealib._component_names import _component_name
from saealib._public_module import _publish_public_module
from saealib.acquisition.base import _reading
from saealib.algorithm.base import (
    _population_size_of,
    _require_role,
)
from saealib.component.parameters import updates
from saealib.diagnostics import Diagnostic
from saealib.evaluation_planner import EvaluateAll
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.feedback import (
    Predicted,
    TrueOnly,
)
from saealib.registry import register
from saealib.space._space import _encode_features
from saealib.strategy import Proposal
from saealib.strategy._direct import (
    _needs_every_value,
    _require_plan,
    _requires_full_population,
    _tell_algorithm,
)
from saealib.strategy._ib import (
    _apply_completed_results,
    _feature_encoder_diagnostics,
    _select_feature_encoder,
)
from saealib.strategy._predicted_constraints import (
    _score_candidates,
    _with_predicted_constraints,
)
from saealib.strategy.base import OptimizationStrategy
from saealib.surrogate._manager import _predicted_for_candidates
from saealib.surrogate._prediction import _objective_values_only, _reading_quantity
from saealib.surrogate._prediction_meaning import _quantity_read
from saealib.surrogate.training_set import _archive_like_candidates

if TYPE_CHECKING:
    from saealib.problem._view import ProblemView

_OWNER = "a driven strategy.GenerationBased"
_EMPTY_IDS = np.empty(0, dtype=np.int64)


def _measures_accuracy(manager: Any) -> bool:
    """Return whether fitting ``manager`` reports a surrogate accuracy."""
    if manager is None:
        return False
    if getattr(manager, "last_accuracy", None) is not None:
        return True
    if getattr(manager, "accuracy_evaluator", None) is not None:
        return True
    managers = getattr(manager, "managers", None)
    return isinstance(managers, dict) and any(
        _measures_accuracy(child) for child in managers.values()
    )


def _finished_inner_generations(component: Any, count: int) -> None:
    """Report the finished inner generations of one running trial."""
    from saealib.component._bindings import _binding_of

    binding = _binding_of(component)
    if binding is None or binding.hooks is None or binding.position is None:
        return
    report = binding.hooks.finished_inner_generations_at
    if report is not None:
        report(binding.position, count)


@register("strategy.GenerationBased")
class GenerationBased(OptimizationStrategy):
    """Generation-based strategy with surrogate inner generations.

    Parameters
    ----------
    gen_ctrl : int
        Number of surrogate-only generations executed inside each :meth:`step`
        call before one generation of true objective evaluation.

    Notes
    -----
    The candidates of the evaluated generation are predicted and scored when
    the evaluation planner needs acquisition scores or the feedback builder
    needs predictions.  With ``gen_ctrl=0`` a surrogate manager that measures
    its accuracy is still fitted every step, so a controller that lowered
    ``gen_ctrl`` to 0 sees a current accuracy and can raise it again.
    """

    #: The acquisition scores come from a prediction of the surrogate manager.
    _scores_from_surrogate = True
    reads = ("progress.gen",)
    _required_children: tuple[str, ...] = (
        "algorithm",
        "evaluation_planner",
        "feedback",
    )
    _single_children: tuple[str, ...] = (
        *_required_children,
        "surrogate_manager",
        "acquisition",
    )
    algorithm: Any
    surrogate_manager: Any
    acquisition: Any
    evaluation_planner: Any
    feedback: Any
    feature_encoder: Any

    def __init__(
        self,
        gen_ctrl: int,
        *,
        algorithm: Any = None,
        surrogate_manager: Any = None,
        acquisition: Any = None,
        evaluation_planner: Any = None,
        feedback: Any = None,
        feature_encoder: Any = None,
    ) -> None:
        self.gen_ctrl = _non_negative_int("gen_ctrl", gen_ctrl)
        self.requires_surrogate = self.gen_ctrl > 0
        self.algorithm = (
            None
            if algorithm is None
            else _require_role(algorithm, "algorithm", owner=_OWNER)
        )
        self.surrogate_manager = (
            None
            if surrogate_manager is None
            else _require_role(surrogate_manager, "surrogate_manager", owner=_OWNER)
        )
        self.acquisition = (
            None
            if acquisition is None
            else _require_role(acquisition, "acquisition", owner=_OWNER)
        )
        provenance: list[tuple[str, str, str, int]] = []
        if evaluation_planner is None:
            evaluation_planner = EvaluateAll()
            provenance.append(
                (
                    "evaluation_planner",
                    "framework default",
                    "evaluation_planner.EvaluateAll "
                    "is the default evaluation planner for "
                    "strategy.GenerationBased.",
                    id(evaluation_planner),
                )
            )
        else:
            evaluation_planner = _require_role(
                evaluation_planner, "evaluation_planner", owner=_OWNER
            )
        if feedback is None:
            feedback = TrueOnly()
            provenance.append(
                (
                    "feedback",
                    "framework default",
                    "feedback.TrueOnly "
                    "is the default feedback builder for strategy.GenerationBased.",
                    id(feedback),
                )
            )
        else:
            feedback = _require_role(feedback, "feedback", owner=_OWNER)
        self.evaluation_planner = evaluation_planner
        self.feedback = feedback
        if provenance:
            self._default_component_provenance = tuple(provenance)
        self.feature_encoder = feature_encoder

    def check_problem(
        self, problem: ProblemView, population_size: int | None
    ) -> tuple[Diagnostic, ...]:
        """Return the feature-encoder diagnostics for ``problem``."""
        del population_size
        if self.surrogate_manager is None and self.feature_encoder is None:
            return ()
        return _feature_encoder_diagnostics(problem, self.feature_encoder)

    def _needs_scores(self) -> bool:
        planner = self.evaluation_planner
        return getattr(planner, "_requires_acquisition_scores", False) is True

    def _needs_predictions(self) -> bool:
        return (
            self._needs_scores()
            or getattr(self.feedback, "_requires_predictions", False) is True
        )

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
        count = _non_negative_int("gen_ctrl", gen_ctrl)
        if count > 0:
            self._require_surrogate_ready()
        self.gen_ctrl = count
        self.requires_surrogate = count > 0

    def propose(
        self,
        population: Any,
        archive: Any,
        *,
        limit: int | None,
        comparator: Any = None,
    ) -> Proposal:
        """Run the surrogate-only generations, then propose the true generation."""
        if comparator is None:
            raise ConfigurationError(
                f"{_OWNER} ranks its survivors with the root's comparator, "
                "and the run holds none"
            )
        _finished_inner_generations(self, 0)
        full = _requires_full_population(self.algorithm)
        target = _population_size_of(self.algorithm) or len(population)
        if not len(population):
            return Proposal(candidates=population.empty_like(capacity=0), generations=0)

        predicts = self._needs_predictions()
        feature_encoder = None
        if self.gen_ctrl > 0:
            self._require_surrogate_ready()
        if (
            self.gen_ctrl > 0
            or predicts
            or (len(archive) and _measures_accuracy(self.surrogate_manager))
        ):
            feature_encoder, _ = _select_feature_encoder(
                self.problem.space, self.feature_encoder
            )
            self.surrogate_manager.fit(
                archive,
                population=population,
                comparator=comparator,
                feature_encoder=feature_encoder,
            )
        known = archive
        if feature_encoder is not None:
            known = _archive_like_candidates(
                archive, self.problem.space, feature_encoder
            )
        working = population
        if self.gen_ctrl > 0:
            inner_builder = Predicted()
            for offset in range(1, self.gen_ctrl + 1):
                _finished_inner_generations(self, offset - 1)
                inner_candidates = self.algorithm.ask(
                    working,
                    archive,
                    n_offspring=_population_size_of(self.algorithm) or len(working),
                    comparator=comparator,
                )
                if not len(inner_candidates):
                    continue
                if full and len(inner_candidates) != len(working):
                    raise ValidationError(
                        "an algorithm that updates every row of the working "
                        "population needs one candidate per row, and its proposal "
                        f"carries {len(inner_candidates)} for {len(working)} rows"
                    )
                inner_x = _encode_features(
                    self.problem.space, inner_candidates.genomes, feature_encoder
                )
                inner_pred = _predicted_for_candidates(
                    self.surrogate_manager,
                    self.problem,
                    inner_candidates,
                    inner_x,
                    archive,
                    refit=False,
                    population=working,
                    comparator=comparator,
                    feature_encoder=feature_encoder,
                )
                read = _reading_quantity(inner_pred, _quantity_read(self.acquisition))
                with _reading(self.acquisition, read):
                    self.acquisition.evaluate(inner_x, read, known)
                inner_feedback = inner_builder.build(
                    inner_candidates,
                    _objective_values_only(inner_pred),
                    None,
                    _EMPTY_IDS,
                    population=working,
                    comparator=comparator,
                )
                inner_feedback = _with_predicted_constraints(
                    inner_feedback,
                    inner_candidates,
                    inner_pred,
                    self.problem,
                    population=working,
                )
                working = _tell_algorithm(
                    self.algorithm,
                    working,
                    inner_candidates,
                    np.arange(len(inner_candidates)),
                    inner_feedback,
                    comparator=comparator,
                )
        if self.gen_ctrl > 0:
            self._proposed_population = population
            self._working_population = working

        _finished_inner_generations(self, self.gen_ctrl)
        candidates = self.algorithm.ask(
            working,
            archive,
            n_offspring=target,
            comparator=comparator,
        )
        if not len(candidates):
            return Proposal(candidates=candidates, generations=0)
        if full and len(candidates) != len(working):
            raise ValidationError(
                "an algorithm that updates every row of the working population "
                "needs one candidate per row, and its proposal carries "
                f"{len(candidates)} for {len(working)} rows"
            )
        prediction = scored = None
        if predicts:
            final_x = _encode_features(
                self.problem.space, candidates.genomes, feature_encoder
            )
            prediction = _predicted_for_candidates(
                self.surrogate_manager,
                self.problem,
                candidates,
                final_x,
                archive,
                refit=False,
                population=working,
                comparator=comparator,
                feature_encoder=feature_encoder,
            )
            if self._needs_scores():
                scored = _score_candidates(
                    self.acquisition,
                    candidates,
                    final_x,
                    prediction,
                    known,
                    comparator=comparator,
                    problem=self.problem,
                )
        plan = self.evaluation_planner.plan(candidates, scored)
        _require_plan(
            plan,
            ids=np.asarray(candidates.get_array("id"), dtype=np.int64)
            if _needs_every_value(self.algorithm)
            else None,
            owner=f"a driven {_component_name(self)}",
        )
        return Proposal(
            candidates=candidates,
            plan=plan,
            predictions=prediction,
            generations=self.gen_ctrl + 1,
            scores=None if scored is None else scored.scores,
        )

    def apply_results(
        self,
        results: Any,
        population: Any,
        archive: Any,
        *,
        comparator: Any = None,
    ) -> Any:
        """Feed the final true-generation delivery back and close the generation."""
        working = getattr(self, "_working_population", None)
        proposed_from = getattr(self, "_proposed_population", None)
        base = (
            working
            if working is not None and population is proposed_from
            else population
        )
        try:
            applied, next_population = _apply_completed_results(
                owner=_OWNER,
                algorithm=self.algorithm,
                feedback=self.feedback,
                results=results,
                population=base,
                comparator=comparator,
            )
        finally:
            if hasattr(self, "_working_population"):
                del self._working_population
            if hasattr(self, "_proposed_population"):
                del self._proposed_population
        if applied and self.surrogate_manager is not None:
            self.surrogate_manager.on_generation_end(self.progress.gen + 1, archive)
        return next_population


_publish_public_module("saealib.strategy", [GenerationBased])
