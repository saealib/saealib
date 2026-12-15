"""Translation of role boundaries into callback events for driven runs.

The translation table maps role method calls to callback events.  Each driven
run owns one translator that keeps the trial state the translation needs: the
current trial, the generation counter, and the candidates returned by the most
recent algorithm ask.  Builders registered in the table are stateless delegates
to the active run's translator.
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
from saealib.execution.events import borrow_array
from saealib.execution.observation import OptimizationState
from saealib.population import Population

if TYPE_CHECKING:
    from saealib.component.position import Position


class _RoleEventContext(OptimizationState):
    """Read-only role-event context with the run's root comparator."""

    __slots__ = ("_comparator",)

    _comparator: Any

    def __init__(
        self,
        observation: OptimizationState,
        *,
        gen: int,
        fe: int,
        population: Any,
        archive: Any,
        pareto_archive: Any,
        comparator: Any,
    ) -> None:
        super().__init__(
            step=observation.step,
            gen=gen,
            fe=fe,
            decision_count=observation.decision_count,
            population=population,
            archive=archive,
            pareto_archive=pareto_archive,
            problem=observation.problem,
            direction=observation.direction,
            n_obj=observation.n_obj,
            entropy=observation.entropy,
            seed=observation.seed,
            data=observation.data,
        )
        object.__setattr__(self, "_comparator", comparator)

    @property
    def comparator(self) -> Any:
        """Return the run's root comparator."""
        return self._comparator


class _EventTranslator:
    """Per-run state behind the role-event builders."""

    def __init__(self, runtime: Any) -> None:
        self._runtime = runtime
        self._trial: Any = None
        self._generation = 0
        self._candidates: Population | None = None
        self._variation_depth = 0

    def set_trial(self, trial: Any) -> None:
        """Record the trial whose role calls the builders translate."""
        self._trial = trial
        self._generation = trial.progress.gen
        self._candidates = None
        self._variation_depth = 0

    def clear_trial(self) -> None:
        """Forget the closed or rolled-back trial."""
        self._trial = None
        self._candidates = None
        self._variation_depth = 0

    def track_variation(self, phase: str) -> bool:
        """Count one variation call; report whether an after call is outermost."""
        if phase == "before":
            self._variation_depth += 1
            return True
        depth = self._variation_depth
        if depth:
            self._variation_depth = depth - 1
        return depth <= 1

    def _context(self, observation: OptimizationState) -> _RoleEventContext:
        trial = self._trial
        if trial is None:
            population = observation.population
            archive = observation.archive
            pareto_archive = observation.pareto_archive
        else:
            from saealib.execution.driver import _copy_collection

            population = _copy_collection(trial.population)
            archive = _copy_collection(trial.archive)
            pareto_archive = _copy_collection(trial.pareto_archive)
        return _RoleEventContext(
            observation,
            gen=self._generation,
            fe=self._runtime.ledger.charged,
            population=population,
            archive=archive,
            pareto_archive=pareto_archive,
            comparator=getattr(self._runtime.root, "comparator", None),
        )

    def _root_comparator_position(self) -> Position | None:
        comparator = getattr(self._runtime.root, "comparator", None)
        if comparator is None:
            return None
        try:
            return self._runtime.tree.position_of(comparator)
        except KeyError:
            return None

    def ask_before(
        self, observation: Any, inputs: Any, output: Any, position: Any, receiver: Any
    ) -> None:
        """Clear the candidate slot and advance the generation counter."""
        del observation, inputs, output, position, receiver
        self._candidates = None
        self._generation += 1

    def ask_after(
        self, observation: Any, inputs: Any, output: Any, position: Any, receiver: Any
    ) -> Any:
        """Remember and publish the candidates the algorithm returned."""
        del inputs, position, receiver
        self._candidates = output if isinstance(output, Population) else None
        if self._candidates is None or "x" not in output.schema:
            return None
        if not self._runtime._has_handlers(PostAskEvent):
            return None
        x = np.asarray(output.get_array("x")[: len(output)])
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
        if not self._runtime._has_handlers(event_type):
            return None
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
        if not self._runtime._has_handlers(InitialEvaluationStartEvent):
            return None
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
        del output, receiver
        trial = self._trial
        if trial is None or trial.step != 0:
            return None
        if position != self._root_comparator_position():
            return None
        del inputs
        if not self._runtime._has_handlers(InitialEvaluationEndEvent):
            return None
        context = self._context(observation)
        return InitialEvaluationEndEvent(ctx=context, archive=context.archive)

    def surrogate_manager_fit_after(
        self, observation: Any, inputs: Any, output: Any, position: Any, receiver: Any
    ) -> Any:
        del inputs, output, position
        if not self._runtime._has_handlers(PostSurrogateFitEvent):
            return None
        return PostSurrogateFitEvent(
            ctx=self._context(observation),
            surrogate=getattr(receiver, "surrogate", None),
        )

    def surrogate_manager_predict_before(
        self, observation: Any, inputs: Any, output: Any, position: Any, receiver: Any
    ) -> Any:
        del inputs, output, position, receiver
        if not self._runtime._has_handlers(SurrogateStartEvent):
            return None
        return SurrogateStartEvent(
            ctx=self._context(observation),
            offspring=self._candidates,
        )

    def surrogate_manager_predict_after(
        self, observation: Any, inputs: Any, output: Any, position: Any, receiver: Any
    ) -> Any:
        del inputs, output, position, receiver
        if not self._runtime._has_handlers(SurrogateEndEvent):
            return None
        return SurrogateEndEvent(
            ctx=self._context(observation),
            offspring=self._candidates,
        )

    def acquisition_evaluate_before(
        self, observation: Any, inputs: Any, output: Any, position: Any, receiver: Any
    ) -> Any:
        del inputs, output, position, receiver
        if not self._runtime._has_handlers(AcquisitionStartEvent):
            return None
        return AcquisitionStartEvent(
            ctx=self._context(observation),
            offspring=self._candidates,
        )

    def acquisition_evaluate_after(
        self, observation: Any, inputs: Any, output: Any, position: Any, receiver: Any
    ) -> Any:
        del inputs, position, receiver
        if not self._runtime._has_handlers(AcquisitionEndEvent):
            return None
        return AcquisitionEndEvent(
            ctx=self._context(observation),
            offspring=self._candidates,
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


_TRANSLATIONS: dict[tuple[str, str, str], Any] = {
    ("initialization", "initial_candidates", "after"): _delegate(
        "initial_candidates_after"
    ),
    ("comparator", "rank_population", "before"): _delegate("rank_population_before"),
    ("surrogate_manager", "fit", "after"): _delegate("surrogate_manager_fit_after"),
    ("surrogate_manager", "predict", "before"): _delegate(
        "surrogate_manager_predict_before"
    ),
    ("surrogate_manager", "predict", "after"): _delegate(
        "surrogate_manager_predict_after"
    ),
    ("acquisition", "evaluate", "before"): _delegate("acquisition_evaluate_before"),
    ("acquisition", "evaluate", "after"): _delegate("acquisition_evaluate_after"),
    ("algorithm", "ask", "before"): _delegate("ask_before"),
    ("algorithm", "ask", "after"): _delegate("ask_after"),
    ("crossover", "crossover_batch", "after"): _delegate("crossover_after"),
    ("crossover", "crossover", "after"): _delegate("crossover_after"),
    ("mutation", "mutate_batch", "after"): _delegate("mutation_after"),
    ("mutation", "mutate", "after"): _delegate("mutation_after"),
}


def _translation_roles() -> tuple[str, ...]:
    """Return the roles the permanent translations mention, without repeats."""
    return tuple(dict.fromkeys(role for role, _, _ in _TRANSLATIONS))


def _translation_builder(role: str, method: str, phase: str) -> Any:
    """Return the permanent translation builder of one role call, or None."""
    return _TRANSLATIONS.get((role, method, phase))
