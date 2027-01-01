"""Event classes for the optimization lifecycle."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from saealib._public_module import _publish_public_module

if TYPE_CHECKING:
    from saealib.acquisition.base import AcquisitionResult
    from saealib.evaluator import EvaluationStatus
    from saealib.population import Archive, Population
    from saealib.problem import Problem
    from saealib.surrogate.base import Surrogate


class _EventContext(Protocol):
    """Read-only context shared by lifecycle state and graph runtime events."""

    @property
    def archive(self) -> Any: ...

    @property
    def comparator(self) -> Any: ...

    @property
    def n_obj(self) -> int: ...

    @property
    def gen(self) -> int: ...

    @property
    def fe(self) -> int: ...

    @property
    def problem(self) -> Problem: ...

    @property
    def population(self) -> Population: ...

    @property
    def entropy(self) -> Any: ...

    @property
    def seed(self) -> Any: ...

    @property
    def derivation_version(self) -> int: ...

    @property
    def explicit_seeds(self) -> Mapping[str, Any]: ...


@dataclass
class Event:
    """
    Base class for all callback events.

    Attributes
    ----------
    ctx : _EventContext
        Read-only context for the lifecycle boundary that emitted the event.
    """

    ctx: _EventContext


# --- Optimizer.run events ---


@dataclass
class RunStartEvent(Event):
    """Fired once when the optimization run starts."""


@dataclass
class RunEndEvent(Event):
    """Fired once when the optimization run ends."""


@dataclass
class GenerationStartEvent(Event):
    """Fired at the beginning of each generation."""


@dataclass
class GenerationEndEvent(Event):
    """Fired at the end of each generation, before yielding the context."""


# --- Surrogate events ---


@dataclass
class SurrogateStartEvent(Event):
    """Fired before surrogate-based candidate scoring."""

    offspring: Population | None = None


@dataclass
class SurrogateEndEvent(Event):
    """Fired after surrogate-based candidate scoring."""

    offspring: Population | None = None


# --- Acquisition events ---


@dataclass
class AcquisitionStartEvent(Event):
    """Fired before acquisition scoring of a proposal.

    Attributes
    ----------
    offspring : Population or None
        Candidates about to be scored. Mirrors ``SurrogateStartEvent``'s
        shape for consistency; carries candidate ids indirectly via
        ``offspring.get_array("id")`` when the offspring schema has one.
    """

    offspring: Population | None = None


@dataclass
class AcquisitionEndEvent(Event):
    """Fired after acquisition scoring succeeds.

    Not dispatched if ``AcquisitionFunction.evaluate()`` raises.

    Attributes
    ----------
    offspring : Population or None
        Candidates that were scored.
    result : AcquisitionResult or None
        The validated acquisition result.
    """

    offspring: Population | None = None
    result: AcquisitionResult | None = None


# --- Algorithm.ask events ---


@dataclass
class PostCrossoverEvent(Event):
    """
    Fired after crossover and before repair.

    ``candidates`` is exposed for observation only; reassigning it does not
    change the algorithm's output (algorithms keep using their own local
    array reference after dispatch). To actually alter crossover output, use
    ``with_post(fn)`` on the ``Crossover`` instance instead.
    """

    candidates: np.ndarray | None = None


@dataclass
class PostMutationEvent(Event):
    """
    Fired after mutation and before repair.

    ``candidates`` is exposed for observation only; reassigning it does not
    change the algorithm's output (algorithms keep using their own local
    array reference after dispatch). To actually alter mutation output, use
    ``with_post(fn)`` on the ``Mutation`` instance instead.
    """

    candidates: np.ndarray | None = None


@dataclass
class PostAskEvent(Event):
    """
    Fired after the full ask step (post crossover and mutation).

    ``candidates`` is exposed for observation only; reassigning it does not
    change the algorithm's output. Whether an in-place edit is picked up
    depends on the algorithm: some (e.g. ``PSO``) dispatch this event after
    the candidates have already been copied into the offspring population,
    so even in-place changes have no effect. Do not rely on either form of
    mutation here; to actually alter ask output, use ``with_post(fn)`` on
    the relevant ``Crossover``/``Mutation`` instance instead.
    """

    candidates: np.ndarray | None = None


# --- Model events ---


@dataclass
class PostSurrogateFitEvent(Event):
    """Fired after the surrogate model is fitted.

    Attributes
    ----------
    surrogate : Surrogate or None
        The surrogate model that was just fitted.
    train_x : np.ndarray or None
        Design variable matrix used for fitting, shape (n_train, dim).
    train_f : np.ndarray or None
        Objective value matrix used for fitting, shape (n_train, n_obj).
    """

    surrogate: Surrogate | None = None
    train_x: np.ndarray | None = None
    train_f: np.ndarray | None = None


@dataclass(frozen=True, kw_only=True)
class ConfigurationChange:
    """One slot or place a published configuration replaced.

    Attributes
    ----------
    slot : str
        Binding slot whose component changed, or the text form of ``position``.
    previous : object or None
        Component the slot held in the previously published version, or the
        value a place record replaced when it was applied.
    current : object or None
        Component the slot holds in the published version, or the value a place
        record wrote.
    source : str or None
        Where the write came from: an origin of the optimizer's origin
        vocabulary such as ``"setter"`` or ``"direct assignment"`` for a
        binding slot, the controller that asked for a place change, or ``None``
        when no origin was recorded.
    position : Position or None
        Typed absolute position a place record replaced; ``None`` for a binding
        slot of a compiled publication.
    """

    slot: str
    previous: object | None
    current: object | None
    source: str | None = None
    position: Any = None


@dataclass
class ConfigurationCommittedEvent(Event):
    """Fired once per publication that raises the binding version.

    A commit point that leaves the configuration unchanged publishes nothing
    and fires nothing, so an ordinary run produces no event however many
    times it enters a commit point.

    Both runtimes fire it after their publication completed; the receiver
    differs:

    - The optimizer environment dispatches it to the callback manager of the
      published configuration, which is the one in effect from this point: a
      handler that the replacement registered on its own manager observes the
      configuration that now runs, and a manager the replacement replaced does
      not receive the event.
    - A driven run's commit point dispatches it to the run's callback manager.
      The commit point reports each evaluation request it issued before it
      reports the publication, so a handler of both sees every
      ``PostEvaluationRequestEvent`` of that commit point before its
      ``ConfigurationCommittedEvent``.  A commit point whose only work was
      evaluating rows, or applying parameter values, does not raise the binding
      version and fires no event.

    The event is an observer notification sent after the publication completed.
    A handler that raises propagates to the caller, but it cannot veto the
    publication: the new binding version, the published snapshot, the bound
    slots, and the binding version the run keeps all describe the new
    configuration.

    Supported: every publication, on synchronous and asynchronous flows and on
    sequential and structured plans.
    Extensible toward: parameter changes, which the event does not carry.
    Out of scope: a History table for configuration changes.

    Attributes
    ----------
    version : int
        Binding version the publication created.  The optimizer environment
        records the same value on the run state as ``_binding_version``; a
        driven run counts the commit points that raised the version.
    changes : tuple of ConfigurationChange
        Slots the publication replaced.  The optimizer environment reports the
        binding slots in ``BINDING_SLOTS`` order, and reports nothing when the
        publication replaced no binding slot, for example when a part inside a
        published component changed in place; a driven run reports each applied
        place record in arrival order.
    """

    version: int
    changes: tuple[ConfigurationChange, ...]


@dataclass
class PostEvaluationEvent(Event):
    """Fired after true evaluation of selected candidates.

    One event is fired per plan, not per evaluation request, and an evaluation
    that a transition requested at a commit point does not fire it; use
    :class:`PostEvaluationRequestEvent` to observe each evaluation request,
    including the ones a transition requests.

    Attributes
    ----------
    offspring : Population or None
        The candidates that were evaluated with the true objective function.
        All individuals in this population have true objective values assigned.
    """

    offspring: Population | None = None
    request_id: np.int64 | None = None
    candidate_ids: np.ndarray | None = None
    status: EvaluationStatus | None = None


@dataclass
class PostEvaluationRequestEvent(Event):
    """Fired once for every evaluation request whose results are counted.

    The event reports the request as a whole, whatever value the neighbouring
    :class:`PostEvaluationEvent` aggregates for its plan.  It fires on every
    evaluation path:

    - the initial evaluation of an initializer, with the request ID the
      reporting runtime gives it (see ``request_id``);
    - each evaluation request of a driven plan, including the remaining
      requests of a multi-request plan;
    - the asynchronous evaluator's commit of a request;
    - an evaluation a transition requested at a component replacement's commit
      point, with ``origin_kind = 1``;
    - the evaluation of rows that a row request added without values, with
      ``origin_kind = 2``.

    Attributes
    ----------
    request_id : numpy.int64 or None
        Evaluation request the event reports.  The optimizer environment's
        initializer reports ``-1`` because no planner issued its initial
        evaluation; a driven run reports the ledger's request ID, also for
        step 0.
    candidate_ids : numpy.ndarray or None
        Candidate IDs whose results this request counted.
    size : int
        Number of those candidate IDs.
    status : EvaluationStatus or None
        Status the request was confirmed with.
    origin_kind : int
        Who requested the evaluation: ``0`` for a request of the flow, ``1``
        for a request of a transition at a commit point, and ``2`` for a
        request that evaluates the rows a row request added without values;
        ``-1`` when an in-memory origin record is unavailable after a resume
        from a portable checkpoint.
    """

    request_id: np.int64 | None = None
    candidate_ids: np.ndarray | None = None
    size: int = 0
    status: EvaluationStatus | None = None
    origin_kind: int = 0


# --- Initializer events ---


@dataclass
class InitialEvaluationStartEvent(Event):
    """Fired after initial sampling, before initial archive evaluation.

    Attributes
    ----------
    candidates_x : np.ndarray or None
        Design vectors after repair, shape (n_init_archive, dim).
    """

    candidates_x: np.ndarray | None = None


@dataclass
class InitialEvaluationEndEvent(Event):
    """Fired after initial archive evaluation, before archive sorting.

    Attributes
    ----------
    archive : Archive or None
        The archive populated with initial evaluation results.
    """

    archive: Archive | None = None


_publish_public_module(
    "saealib",
    [
        AcquisitionEndEvent,
        AcquisitionStartEvent,
        ConfigurationChange,
        ConfigurationCommittedEvent,
        Event,
        GenerationEndEvent,
        GenerationStartEvent,
        InitialEvaluationEndEvent,
        InitialEvaluationStartEvent,
        PostAskEvent,
        PostCrossoverEvent,
        PostEvaluationEvent,
        PostEvaluationRequestEvent,
        PostMutationEvent,
        PostSurrogateFitEvent,
        RunEndEvent,
        RunStartEvent,
        SurrogateEndEvent,
        SurrogateStartEvent,
    ],
)
