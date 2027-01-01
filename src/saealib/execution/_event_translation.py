"""Translation of role boundaries into callback events for driven runs.

The translation table maps role method calls to callback events.  Each
optimization owns one translator; the trial, generation counter, and candidates
returned by the most recent algorithm ask stay on that optimization.  Builders
registered in the table are stateless delegates to the active optimization's
translator.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import numpy as np

from saealib.callback import (
    AcquisitionEndEvent,
    AcquisitionStartEvent,
    InitialEvaluationEndEvent,
    InitialEvaluationStartEvent,
    PostAskEvent,
    PostCrossoverEvent,
    PostMutationEvent,
    PostSurrogateFitEvent,
    SurrogateEndEvent,
    SurrogateStartEvent,
)
from saealib.execution._event_delivery import borrow_array
from saealib.execution.observation import OptimizationState
from saealib.population import Population

if TYPE_CHECKING:
    from saealib.component.position import Position


class _RoleEventContext(OptimizationState):
    """Read-only role-event context with the run's root comparator."""

    def __init__(
        self,
        observation: OptimizationState,
        *,
        position: Any,
        gen: int,
        fe: int,
        remaining_fe: int | None,
        population: Any,
        archive: Any,
        pareto_archive: Any,
        comparator: Any,
        archives: Any = None,
    ) -> None:
        super().__init__(
            step=observation.step,
            gen=gen,
            fe=fe,
            remaining_fe=remaining_fe,
            decision_count=observation.decision_count,
            population=population,
            archive=archive,
            pareto_archive=pareto_archive,
            archives=archives,
            problem=observation.problem,
            direction=observation.direction,
            n_obj=observation.n_obj,
            entropy=observation.entropy,
            seed=observation.seed,
            derivation_version=observation.derivation_version,
            explicit_seeds=(
                {"position": name, "seed": seed}
                for name, seed in observation.explicit_seeds.items()
            ),
            data=observation.data,
            position=position,
            comparator=comparator,
            tree=observation.tree,
        )


class _EventTranslator:
    """State behind the role-event builders for one optimization."""

    def __init__(self, optimization: Any) -> None:
        self._optimization = optimization
        self._runtime = optimization._run
        self._tables = optimization.tables

    def set_trial(self, trial: Any) -> None:
        """Record the trial whose role calls the builders translate."""
        self._optimization._generation = trial.start_gen
        self._optimization._candidates = None

    def clear_trial(self) -> None:
        """Forget the closed or rolled-back trial."""
        self._optimization._candidates = None

    def observe_role_call(self, event: Any) -> None:
        """Update translator state for one role call before translation."""
        if event.role != "algorithm" or event.method != "ask":
            return
        if event._role_nested:
            return
        if event.phase == "before":
            self._optimization._candidates = None
            self._optimization._generation += 1
        else:
            self._optimization._candidates = (
                event.output if isinstance(event.output, Population) else None
            )

    def _context(self, observation: OptimizationState) -> _RoleEventContext:
        optimization = self._optimization
        trial = optimization._trial
        if trial is None:
            population = observation.population
            archive = observation.archive
            pareto_archive = observation.pareto_archive
            source = optimization.published
        else:
            from saealib.execution._step_execution import _copy_collection

            population = _copy_collection(trial.population)
            archive = _copy_collection(trial.archive)
            pareto_archive = _copy_collection(trial.pareto_archive)
            source = trial
        archives = {
            "main": archive,
            "pareto": pareto_archive,
            "evaluations": source.evaluations,
            **source.method_archives,
        }
        return _RoleEventContext(
            observation,
            position=optimization.position,
            gen=optimization._generation,
            fe=self._tables.ledger.attempt_charged(optimization.problem),
            remaining_fe=self._tables.ledger.attempt_remaining_fe(optimization.problem),
            population=population,
            archive=archive,
            pareto_archive=pareto_archive,
            comparator=getattr(optimization.root, "comparator", None),
            archives=archives,
        )

    def _root_comparator_position(self) -> Position | None:
        comparator = getattr(self._optimization.root, "comparator", None)
        if comparator is None:
            return None
        try:
            return self._tables.tree.position_of(comparator)
        except KeyError:
            return None

    def ask_after(
        self, observation: Any, inputs: Any, output: Any, position: Any, receiver: Any
    ) -> Any:
        """Remember and publish the candidates the algorithm returned."""
        del inputs, output, position, receiver
        candidates = self._optimization._candidates
        if candidates is None or "x" not in candidates.schema:
            return None
        x = np.asarray(candidates.get_array("x")[: len(candidates)])
        return PostAskEvent(
            ctx=self._context(observation),
            candidates=borrow_array(x),
        )

    def _variation_after(
        self,
        observation: Any,
        output: Any,
        event_type: Any,
    ) -> Any:
        if not isinstance(output, np.ndarray):
            return None
        values = np.asarray(output)
        if values.ndim == 3:
            values = values.reshape(-1, values.shape[-1])
        return event_type(
            ctx=self._context(observation),
            candidates=borrow_array(values),
        )

    def crossover_after(
        self, observation: Any, inputs: Any, output: Any, position: Any, receiver: Any
    ) -> Any:
        """Publish crossover offspring, flattening a batch result."""
        del inputs, position, receiver
        return self._variation_after(observation, output, PostCrossoverEvent)

    def mutation_after(
        self, observation: Any, inputs: Any, output: Any, position: Any, receiver: Any
    ) -> Any:
        """Publish mutated candidates."""
        del inputs, position, receiver
        return self._variation_after(observation, output, PostMutationEvent)

    def initial_candidates_after(
        self, observation: Any, inputs: Any, output: Any, position: Any, receiver: Any
    ) -> Any:
        del inputs, position, receiver
        if not isinstance(output, Population) or "x" not in output.schema:
            return None
        x = np.asarray(output.get_array("x")[: len(output)])
        return InitialEvaluationStartEvent(
            ctx=self._context(observation),
            candidates_x=borrow_array(x),
        )

    def rank_population_before(
        self, observation: Any, inputs: Any, output: Any, position: Any, receiver: Any
    ) -> Any:
        del inputs, output, receiver
        trial = self._optimization._trial
        if trial is None or trial.step != 0:
            return None
        if position != self._root_comparator_position():
            return None
        context = self._context(observation)
        return InitialEvaluationEndEvent(ctx=context, archive=context.archive)

    def surrogate_manager_fit_after(
        self, observation: Any, inputs: Any, output: Any, position: Any, receiver: Any
    ) -> Any:
        del inputs, output, position
        return PostSurrogateFitEvent(
            ctx=self._context(observation),
            surrogate=getattr(receiver, "surrogate", None),
        )

    def surrogate_manager_predict_before(
        self, observation: Any, inputs: Any, output: Any, position: Any, receiver: Any
    ) -> Any:
        del inputs, output, position, receiver
        return SurrogateStartEvent(
            ctx=self._context(observation),
            offspring=self._optimization._candidates,
        )

    def surrogate_manager_predict_after(
        self, observation: Any, inputs: Any, output: Any, position: Any, receiver: Any
    ) -> Any:
        del output, position
        events: list[Any] = []
        if bool(inputs.get("refit", True)) and self._runtime._has_handlers(
            PostSurrogateFitEvent
        ):
            events.append(
                PostSurrogateFitEvent(
                    ctx=self._context(observation),
                    surrogate=getattr(receiver, "surrogate", None),
                )
            )
        if self._runtime._has_handlers(SurrogateEndEvent):
            events.append(
                SurrogateEndEvent(
                    ctx=self._context(observation),
                    offspring=self._optimization._candidates,
                )
            )
        return tuple(events)

    def acquisition_evaluate_before(
        self, observation: Any, inputs: Any, output: Any, position: Any, receiver: Any
    ) -> Any:
        del inputs, output, position, receiver
        return AcquisitionStartEvent(
            ctx=self._context(observation),
            offspring=self._optimization._candidates,
        )

    def acquisition_evaluate_after(
        self, observation: Any, inputs: Any, output: Any, position: Any, receiver: Any
    ) -> Any:
        del inputs, position, receiver
        return AcquisitionEndEvent(
            ctx=self._context(observation),
            offspring=self._optimization._candidates,
            result=output,
        )


_ACTIVE_TRANSLATOR: ContextVar[_EventTranslator | None] = ContextVar(
    "saealib_role_event_translator", default=None
)


def _delegate(name: str) -> Any:
    def build(
        observation: Any,
        inputs: Any,
        output: Any,
        position: Any,
        receiver: Any,
    ) -> Any:
        translator = _ACTIVE_TRANSLATOR.get()
        if translator is None:
            return None
        return getattr(translator, name)(
            observation, inputs, output, position, receiver
        )

    return build


_TRANSLATIONS: dict[tuple[str, str, str], tuple[Any, tuple[type, ...]]] = {
    ("initialization", "initial_candidates", "after"): (
        _delegate("initial_candidates_after"),
        (InitialEvaluationStartEvent,),
    ),
    ("comparator", "rank_population", "before"): (
        _delegate("rank_population_before"),
        (InitialEvaluationEndEvent,),
    ),
    ("surrogate_manager", "fit", "after"): (
        _delegate("surrogate_manager_fit_after"),
        (PostSurrogateFitEvent,),
    ),
    ("surrogate_manager", "predict", "before"): (
        _delegate("surrogate_manager_predict_before"),
        (SurrogateStartEvent,),
    ),
    ("surrogate_manager", "predict", "after"): (
        _delegate("surrogate_manager_predict_after"),
        (PostSurrogateFitEvent, SurrogateEndEvent),
    ),
    ("acquisition", "evaluate", "before"): (
        _delegate("acquisition_evaluate_before"),
        (AcquisitionStartEvent,),
    ),
    ("acquisition", "evaluate", "after"): (
        _delegate("acquisition_evaluate_after"),
        (AcquisitionEndEvent,),
    ),
    ("algorithm", "ask", "after"): (
        _delegate("ask_after"),
        (PostAskEvent,),
    ),
    ("crossover", "crossover_batch", "after"): (
        _delegate("crossover_after"),
        (PostCrossoverEvent,),
    ),
    ("crossover", "crossover", "after"): (
        _delegate("crossover_after"),
        (PostCrossoverEvent,),
    ),
    ("mutation", "mutate_batch", "after"): (
        _delegate("mutation_after"),
        (PostMutationEvent,),
    ),
    ("mutation", "mutate", "after"): (
        _delegate("mutation_after"),
        (PostMutationEvent,),
    ),
}


def _translation_roles() -> tuple[str, ...]:
    """Return the roles the permanent translations mention, without repeats."""
    return tuple(dict.fromkeys(role for role, _, _ in _TRANSLATIONS))


def _translation_entry(role: str, method: str, phase: str) -> Any:
    """Return the permanent translation builder and event types, or None."""
    return _TRANSLATIONS.get((role, method, phase))
